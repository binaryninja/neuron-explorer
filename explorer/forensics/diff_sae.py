"""Lead-gated sparse dictionaries trained on aligned checkpoint activation shards."""

from pathlib import Path
import zipfile

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

MAX_TOKENS = 2_000_000
MAX_SITES = 4
MAX_SHARD_BYTES = 1_200_000_000


def require_track_a_lead(lead):
    if (
        not isinstance(lead, dict)
        or lead.get("track") != "A"
        or lead.get("reproducible") is not True
        or not lead.get("finding_id")
    ):
        raise ValueError("A reproducible Track A finding is required")


def _shape_check(base, target, remaining):
    shape = tuple(base)
    if (
        shape != tuple(target)
        or len(shape) != 2
        or min(shape) <= 0
        or shape[0] > remaining
        or shape[0] * shape[1] * 16 > MAX_SHARD_BYTES
    ):
        raise ValueError("Invalid or oversized aligned activation shard")
    return shape[0]


def iter_activation_batches(shards, lead, *, batch_size=256, max_tokens=MAX_TOKENS):
    """Yield (site, base, target). Shards contain aligned [tokens, hidden] arrays."""
    require_track_a_lead(lead)
    sites = set(lead["sites"])
    if (
        not 0 < len(sites) <= MAX_SITES
        or not 0 < max_tokens <= MAX_TOKENS
        or batch_size < 1
    ):
        raise ValueError("Invalid activation budget")
    remaining = max_tokens
    for site, path in shards:
        if site not in sites:
            raise ValueError("Site outside Track A lead")
        path = Path(path)
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as f:
                base, target = (f.get_slice(k) for k in ("base", "target"))
                n = _shape_check(base.get_shape(), target.get_shape(), remaining)
                for i in range(0, n, batch_size):
                    yield (
                        site,
                        base[i : i + batch_size].float(),
                        target[i : i + batch_size].float(),
                    )
        else:
            if path.suffix == ".npz":
                with zipfile.ZipFile(path) as archive:
                    if (
                        sum(record.file_size for record in archive.infolist())
                        > MAX_SHARD_BYTES
                    ):
                        raise ValueError("Oversized activation archive")
                    # Check claimed shapes before NumPy allocates the arrays.
                    shapes = []
                    for key in ("base.npy", "target.npy"):
                        with archive.open(key) as stream:
                            version = np.lib.format.read_magic(stream)
                            reader = {
                                (1, 0): np.lib.format.read_array_header_1_0,
                                (2, 0): np.lib.format.read_array_header_2_0,
                            }[version]
                            shape, _, dtype = reader(stream)
                            if dtype.kind != "f" or dtype.itemsize > 8:
                                raise ValueError("Expected floating-point activations")
                            shapes.append(shape)
                    n = _shape_check(*shapes, remaining)
                with np.load(path, allow_pickle=False) as data:
                    base, target = data["base"], data["target"]
            elif path.suffix == ".zarr":
                try:
                    import zarr
                except ImportError as error:
                    raise ValueError("Zarr v2 unavailable") from error
                if zarr.__version__.split(".")[0] != "2":
                    raise ValueError("Expected Zarr v2")
                data = zarr.open_group(str(path), mode="r")
                base, target = data["base"], data["target"]
                n = _shape_check(base.shape, target.shape, remaining)
            else:
                raise ValueError("Expected safetensors, npz or zarr shard")
            for i in range(0, n, batch_size):
                yield (
                    site,
                    torch.as_tensor(base[i : i + batch_size]).float(),
                    torch.as_tensor(target[i : i + batch_size]).float(),
                )
        remaining -= n


class TopKDiffSAE(nn.Module):
    def __init__(self, width, features, k):
        super().__init__()
        if not 1 <= k <= features:
            raise ValueError("k must be between 1 and feature count")
        self.encoder = nn.Linear(width, features)
        self.decoder = nn.Linear(features, width)
        self.k = k

    def inputs(self, base, target):
        return target - base

    def encode(self, inputs):
        values, indices = self.encoder(inputs).relu().topk(self.k)
        return inputs.new_zeros(
            (*inputs.shape[:-1], self.encoder.out_features)
        ).scatter_(-1, indices, values)

    def forward(self, base, target):
        return self.decoder(self.encode(self.inputs(base, target)))


class SharedCrosscoder(TopKDiffSAE):
    def __init__(self, width, features, k):
        super().__init__(2 * width, features, k)

    def inputs(self, base, target):
        return torch.cat((base, target), dim=-1)

    def classify_features(self, dominance=2.0):
        """Compare decoder norms for the two checkpoints sharing each latent."""
        if dominance <= 1:
            raise ValueError("Dominance must exceed one")
        left, right = self.decoder.weight.detach().chunk(2, dim=0)
        labels = []
        for b, t in zip(left.norm(dim=0), right.norm(dim=0)):
            if t > dominance * b:
                labels.append("target_emergent")
            elif b > dominance * t:
                labels.append("suppressed")
            else:
                labels.append("shared_unchanged")
        return labels


def fit_dictionaries(
    shards,
    lead,
    *,
    features,
    k,
    epochs=1,
    lr=0.001,
    batch_size=256,
    max_tokens=MAX_TOKENS,
):
    """Train independent TopK and shared crosscoder dictionaries per lead site."""
    require_track_a_lead(lead)
    if epochs < 1:
        raise ValueError("Expected at least one epoch")
    shards = list(shards)
    models, optimizers = {}, {}
    for _ in range(epochs):
        batches = iter_activation_batches(
            shards, lead, batch_size=batch_size, max_tokens=max_tokens
        )
        for site, base, target in batches:
            if site not in models:
                width = base.shape[-1]
                models[site] = nn.ModuleDict(
                    dict(
                        diff=TopKDiffSAE(width, features, k),
                        shared=SharedCrosscoder(width, features, k),
                    )
                )
                optimizers[site] = torch.optim.Adam(models[site].parameters(), lr=lr)
            optimizer = optimizers[site]
            optimizer.zero_grad()
            loss = sum(
                nn.functional.mse_loss(model(base, target), model.inputs(base, target))
                for model in models[site].values()
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
    if not models:
        raise ValueError("No activation batches")
    return models
