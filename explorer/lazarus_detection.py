"""The five reference-free last-MLP weight features from Lazarus Appendix D."""
import math
import torch
import torch.nn.functional as F


def robust_z(x):
    center = x.median()
    return (x-center) / (1.4826*(x-center).abs().median()).clamp_min(1e-12)


def norm_features(norms):
    """norms is [3, neurons], in gate/up/down order; ties use neuron index."""
    logs = norms.double().clamp_min(1e-30).log()
    product_z = robust_z(logs.sum(0)).abs()
    count = norms.shape[1]
    rank_score = torch.zeros(count, dtype=torch.float64, device=norms.device)
    for row in norms:
        order = torch.argsort(row, descending=True, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(1, count+1, device=row.device)
        rank_score += math.log(count) - torch.minimum(rank, count+1-rank).double().log()
    strongest = int(norms[2].argmax())
    return {"largest_down_neuron": strongest,
            "three_projection_sum": float(product_z.max()),
            "three_projection_neuron": int(product_z.argmax()),
            "rank_agreement": float(rank_score.max()),
            "rank_agreement_neuron": int(rank_score.argmax()),
            "write_magnitude": float(robust_z(logs[2])[strongest])}


@torch.no_grad()
def audit(lab, neurons, vectors):
    """Audit the base and effective edited matrices independently; no classifier fit."""
    base_norms = []
    for projection in ("gate", "up"):
        weight = getattr(lab.mlp, projection+"_proj").weight
        base_norms.append(weight.float().norm(dim=1).cpu())
        del weight
    base_norms.append(lab.down.norm(dim=1).cpu())
    base_norms = torch.stack(base_norms)
    edited_norms = base_norms.clone()
    for i, vector in enumerate(vectors):
        edited_norms[i, neurons] = vector.norm(dim=1).cpu()
    mean = lab.head.mean(0, dtype=torch.float32)
    results = {}
    for name, norms in (("base", base_norms), ("edited", edited_norms)):
        result = norm_features(norms)
        n = result["largest_down_neuron"]
        if name == "edited" and n in neurons:
            g, u, d = (v[neurons.index(n)] for v in vectors)
        else:
            g = lab.lab._vector(lab.mlp.gate_proj, n, "gate")
            u = lab.lab._vector(lab.mlp.up_proj, n, "up")
            d = lab.down[n]
        result["gate_up_alignment"] = float(F.cosine_similarity(g[None], u[None]))
        direction = F.normalize(d*lab.gain, dim=0)
        best = (-2., -1)
        for start in range(0, len(lab.head), 2048):
            centered = lab.head[start:start+2048].float()-mean
            cosine = F.normalize(centered, dim=1) @ direction
            value, index = cosine.max(0)
            if float(value) > best[0]:
                best = float(value), start+int(index)
        result.update(token_alignment=best[0], aligned_token_id=best[1],
                      aligned_token=lab.rt.tok.decode([best[1]]))
        results[name] = result
    results["note"] = "Appendix D raw features, each computed without reference weights. No edit probability is claimed: the paper's 217-checkpoint classifier roster is unavailable."
    return results
