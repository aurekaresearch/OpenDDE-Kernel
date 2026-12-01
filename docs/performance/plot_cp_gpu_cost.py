"""Render the H200 CP4/CP8 trade-off from the published, within-node pairs."""
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def paired_speedups(data):
    pairs = {}
    for key in ("same_node_n1094", "same_node_large", "same_node_n2631_primary_4_8",
                "same_node_n3584"):
        rows = [r for r in data[key] if r["backend"] == "opendde_kernel" and r["cp"] in (4, 8)]
        assert len({r["n"] for r in rows}) == 1
        assert all(r["status"] == "complete_finite" and r["dispatch_verified"] for r in rows)
        seconds = {p: median(r["resident_seconds"] for r in rows if r["cp"] == p) for p in (4, 8)}
        pairs[rows[0]["n"]] = seconds[4] / seconds[8]
    for edge in data["resource_threshold_pairs"]:
        if edge["from_cp"] == 4 and edge["states"] == ["complete_finite", "complete_finite"]:
            assert edge["n"] not in pairs
            pairs[edge["n"]] = edge["resident_speedup"]
    return sorted(pairs.items())


def main():
    data = json.loads((HERE / "h200-cp25/metrics.json").read_text())
    pairs = paired_speedups(data)
    fig, ax = plt.subplots(figsize=(8.0, 3.3), layout="constrained")
    y = list(range(len(pairs)))[::-1]
    for pos, (n, speed) in zip(y, pairs):
        ax.plot([1, speed], [pos, pos], color="#a79ac7", lw=5, solid_capstyle="round")
        ax.scatter(speed, pos, color="#66499b", s=55, zorder=3)
        ax.text(speed + 0.035, pos, f"{speed:.2f}×", va="center", fontsize=11)
    ax.axvline(1, color="#adb5bf", lw=1)
    ax.axvline(2, color="#57687c", ls="--", lw=1.5)
    ax.text(2, len(y)-.4, "Equal GPU-seconds", ha="center", fontsize=11, color="#35465b")
    ax.set(yticks=y, yticklabels=[f"N = {n:,}" for n, _ in pairs], xlim=(.88, 2.48),
           ylim=(-.6, len(y)-.13), xticks=[1.0, 1.25, 1.5, 1.75, 2.0, 2.25],
           xlabel="Resident speedup: latency on 4 GPUs ÷ latency on 8 GPUs")
    ax.set_title("When is eight-GPU inference worth it?", loc="left", fontsize=17, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11)
    plt.rcParams["svg.hashsalt"] = "opendde-cp-cost"
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(HERE.parent / "assets/cp-gpu-cost.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
