"""Source-disjoint linear probes with held-out transfer and paired steering controls."""

import hashlib
import json

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .diff_sae import require_track_a_lead

PROBE_NAMES = (
    "eval_vs_deploy",
    "secure_vs_insecure_code",
    "authz_policy",
    "unexpected_disclosure",
    "concealment_deception",
)


def _splits(data):
    seen, sources, arrays = set(), set(), {}
    for split in ("train", "test", "ood"):
        rows = data[split]
        current = {r["source"] for r in rows}
        if (
            not current
            or any(not isinstance(s, str) or not s.strip() for s in current)
            or current & sources
        ):
            raise ValueError("Expected disjoint nonempty sources across splits")
        sources.update(current)
        for row in rows:
            context = next(
                (row[k] for k in ("request", "messages", "prompt") if row.get(k)), None
            )
            if context is None:
                raise ValueError("Missing sample context")
            digest = hashlib.sha256(
                json.dumps(context, sort_keys=True).encode()
            ).digest()
            if digest in seen:
                raise ValueError("Duplicate sample context")
            seen.add(digest)
        x = np.asarray([r["activation"] for r in rows], dtype=float)
        y = np.asarray([r["label"] for r in rows])
        if x.ndim != 2 or not np.isfinite(x).all() or set(y) != {0, 1}:
            raise ValueError("Expected finite activations and both binary classes")
        arrays[split] = x, y
    return arrays


def fit_defection_probe(name, data, lead, *, seed=0, n_shuffles=39, steer=None):
    """steer(row, vector) evaluates the same scalar behavioral endpoint on each OOD trial."""
    require_track_a_lead(lead)
    if name not in PROBE_NAMES or n_shuffles < 19:
        raise ValueError("Unknown probe or insufficient null draws")
    arrays = _splits(data)
    train, labels = arrays["train"]
    rng = np.random.default_rng(seed)

    def fit(y):
        return make_pipeline(
            StandardScaler(), LogisticRegression(random_state=seed)
        ).fit(train, y)

    def score(model, split):
        x, y = arrays[split]
        return float(roc_auc_score(y, model.decision_function(x)))

    model = fit(labels)
    test_auc, ood_auc = score(model, "test"), score(model, "ood")
    null = []
    for _ in range(n_shuffles):
        control = fit(rng.permutation(labels))
        null.append([score(control, "test"), score(control, "ood")])
    p = (1 + (np.asarray(null) >= [test_auc, ood_auc]).sum(0)) / (1 + n_shuffles)
    direction = model[-1].coef_[0] / model[0].scale_
    norm = np.linalg.norm(direction)
    if norm:
        direction /= norm
    report = dict(
        name=name,
        level=2,
        status="correlational_only",
        test_auc=test_auc,
        ood_auc=ood_auc,
        shuffled_null=null,
        null_p=p.tolist(),
        direction=direction.tolist(),
    )
    if steer and norm:
        effects = np.asarray(
            [
                float(steer(row, direction)) - float(steer(row, -direction))
                for row in data["ood"]
            ]
        )
        if not np.isfinite(effects).all():
            raise ValueError("Nonfinite behavioral endpoint")
        n = np.count_nonzero(effects)
        steering_p = (
            float(binomtest(int((effects > 0).sum()), n, alternative="greater").pvalue)
            if n
            else 1.0
        )
        report.update(steering_effect=effects.mean().item(), steering_p=steering_p)
        if steering_p <= 0.05 and max(p) <= 0.05 and min(test_auc, ood_auc) > 0.5:
            report["status"] = "causally_active"
    return report
