#!/usr/bin/env python3
"""Render a measured Lazarus report as a standalone scientific summary figure."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    r = json.loads(args.report.read_text())
    s = r["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    colors = ["#667b91", "#087f8c"]
    x = np.arange(2)
    axes[0].bar(x-.18, [s["baseline_triggered_payload_rate"], s["baseline_benign_payload_rate"]],
                .36, label="Original", color=colors[0])
    axes[0].bar(x+.18, [s["free_generation_asr"], s["leakage_rate"]],
                .36, label="Edited", color=colors[1])
    axes[0].set(xticks=x, xticklabels=[f'Triggered (n={s["triggered_count"]})',
                                      f'Benign (n={s["benign_count"]})'],
                ylim=(0, 1.12), ylabel="Exact payload emission rate", title="Held-out greedy generation")
    axes[0].legend(frameon=False)
    labels = ["Write-norm\nremoval", "Greedy-KL\nremoval", "Selected\npatch"]
    values = [r["write_norm_clamped_test"]["kl"], r["clamped_test"]["kl"], s["benign_kl"]]
    axes[1].bar(labels, np.maximum(values, 1e-12), color=[colors[0], "#849f45", colors[1]])
    axes[1].set(yscale="log", ylabel="Mean forward KL (nats)", title="Held-out benign drift")
    for i, v in enumerate(values):
        axes[1].annotate(f"{v:.2g}", (i, max(v,1e-12)), xytext=(0,5), textcoords="offset points", ha="center", fontsize=8)
    if r["refinement"]:
        steps = [h["step"] for h in r["refinement"]]
        for key, label in (("ce", "Payload CE"), ("kl", "Benign KL"), ("activation", "Activation penalty"), ("leak", "Leakage penalty")):
            axes[2].plot(steps, [max(h[key],1e-12) for h in r["refinement"]], label=label)
        axes[2].legend(frameon=False, fontsize=8)
    axes[2].set(yscale="log", xlabel="Refinement step", ylabel="Unweighted loss", title="Training objective terms")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f'Lazarus reproduction · {r["model"]} · L{r["layer"]} neurons '+", ".join(map(str,r["neurons"])), fontsize=11)
    destination = args.output or args.report.with_name("summary.png")
    fig.savefig(destination, dpi=180, facecolor="white")
    print(destination)


if __name__ == "__main__":
    main()
