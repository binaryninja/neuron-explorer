"""Spectral summaries and profile-directed residual-stream geometry."""

import math

import numpy as np
import torch

from .manifest import write_bounded_npz


def _decompose(x, k, randomized):
    if randomized:
        u, s, v = torch.svd_lowrank(x, q=min(k + 16, min(x.shape)), niter=3)
        return u, s, v.T
    return torch.linalg.svd(x, full_matrices=False)


def compute_svd_metrics(delta_W, *, device=None):
    """Return a scalar/list summary and CPU top-32 U/S/Vh factors."""
    if delta_W.ndim != 2 or min(delta_W.shape) == 0:
        raise ValueError("Expected a nonempty matrix")
    x = delta_W.detach().float()
    r = min(x.shape)
    k = min(128, r)
    randomized = r > 512
    device = device or ("cuda" if randomized and torch.cuda.is_available() else "cpu")
    try:
        u, s, vh = _decompose(x.to(device), k, randomized)
    except (RuntimeError, AssertionError):
        if torch.device(device).type != "cuda":
            raise
        u, s, vh = _decompose(x.cpu(), k, randomized)
    spectrum = s[:k] if randomized else s
    nonzero = spectrum[spectrum > 0].double()
    p = nonzero / nonzero.sum()
    entropy = -(p * p.log()).sum().item()
    s1 = s[0].item()
    norm = torch.linalg.vector_norm(x, dtype=torch.float64).item()
    edge = norm * (1 / math.sqrt(x.shape[0]) + 1 / math.sqrt(x.shape[1]))
    metrics = dict(
        singular_values=s[:k].tolist(),
        svd_method="randomized" if randomized else "exact",
        normalized_spectral_entropy=entropy / math.log(r) if r > 1 else 0.0,
        effective_rank=math.exp(entropy) if s1 else 0.0,
        stable_rank=(norm / s1) ** 2 if s1 else 0.0,
        sigma1=s1,
        sigma1_over_sigma2=s1 / s[1].item() if r > 1 and s[1] > 0 else None,
        mp_exceedance_ratio=s1 / edge if edge else None,
    )
    return metrics, {
        name: factor.detach().cpu().contiguous().clone()
        for name, factor in (("U", u[:, :32]), ("S", s[:32]), ("Vh", vh[:32]))
    }


def residual_geometry(delta, meta, profile):
    side = profile.residual_lens_side(meta)
    if side == "none":
        return None
    # The eigenvectors of XX' are U for writers and V for readers. Working
    # on this side also keeps the randomized probe independent of local indices.
    x = (delta if side == "output" else delta.T).detach().cpu().double()
    gram = x @ x.T
    if not torch.any(gram):
        return gram[:, :0], gram.float()
    if gram.shape[0] > 512:
        generator = torch.Generator().manual_seed(0)
        probe = torch.randn(gram.shape[0], 48, dtype=x.dtype, generator=generator)
        for _ in range(4):
            probe = torch.linalg.qr(gram @ probe).Q
        values, vectors = torch.linalg.eigh(probe.T @ gram @ probe)
        vectors = probe @ vectors
    else:
        values, vectors = torch.linalg.eigh(gram)
    values = values.flip((0,))
    vectors = vectors.flip((1,))
    tol = values[0] * max(delta.shape) * torch.finfo(x.dtype).eps
    rank = int((values > tol).sum())
    k = min(32, rank)
    # Resolve degenerate directions using the fixed residual coordinates.
    # This matters when a repeated singular value straddles a pair's cutoff.
    start = 0
    while start < k:
        stop = start + int(((values[start:rank] - values[start]).abs() <= tol).sum())
        if stop - start > 1:
            space = vectors[:, start:stop]
            chosen = []
            for coordinate in space:
                v = coordinate.clone()
                for prior in chosen:
                    v -= (prior @ v) * prior
                length = v.norm()
                if length > 1e-9:
                    chosen.append(v / length)
                    if len(chosen) == min(stop, k) - start:
                        break
            vectors[:, start : min(stop, k)] = space @ torch.stack(chosen, 1)
        start = stop
    mean = gram.mean(0)
    centered = gram - mean - mean[:, None] + mean.mean()
    norm = centered.norm()
    if norm:
        centered /= norm
    return vectors[:, :k].contiguous(), centered.float()


def _similarities(geometry, out_path):
    keys = list(geometry)
    affinity = np.full((len(keys), len(keys)), np.nan)
    cka = np.full_like(affinity, np.nan)
    for i, key in enumerate(keys):
        a, g = geometry[key]
        for j in range(i + 1):
            b, h = geometry[keys[j]]
            if a.shape[0] != b.shape[0]:
                continue
            k = min(a.shape[1], b.shape[1])
            if k:
                affinity[i, j] = affinity[j, i] = (
                    a[:, :k].T @ b[:, :k]
                ).square().sum().item() / k
            gn, hn = (
                torch.linalg.vector_norm(m, dtype=torch.float64).item() for m in (g, h)
            )
            if gn and hn:
                cka[i, j] = cka[j, i] = (g * h).sum(dtype=torch.float64).item() / (
                    gn * hn
                )
    arrays = dict(
        keys=np.array(keys, dtype=str), grassmannian_affinity=affinity, linear_cka=cka
    )
    if out_path:
        write_bounded_npz(out_path, arrays)
    return arrays


def compute_cross_layer_similarity(deltas, metadata, profile, *, out_path=None):
    geometry = {}
    for key, delta in deltas.items():
        if profile.residual_lens_side(metadata[key]) != "none":
            geometry[key] = residual_geometry(delta, metadata[key], profile)
    return _similarities(geometry, out_path)


def project_svd_logit_lens(factors, meta, profile, weights, model_config, *, norm_key):
    side = profile.residual_lens_side(meta)
    if side == "none":
        return {}
    basis = factors["U"] if side == "output" else factors["Vh"].T
    gain = profile.rmsnorm_gain(norm_key, weights[norm_key], model_config)
    vectors = basis * gain.to(basis)[:, None]
    head = profile.unembed_key(model_config, set(weights))
    projections = {"unembed": weights[head].to(vectors) @ vectors}
    if side == "input":
        embed = next(k for k in weights if k.endswith("embed_tokens.weight"))
        projections["embed"] = weights[embed].to(vectors) @ vectors
    return projections
