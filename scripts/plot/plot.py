"""Summarize one results folder.

    python scripts/plot/plot.py results/<run> [more runs]  # times.csv -> summary.csv, gflops.png
    python scripts/plot/plot.py results/<run>_perf   # perf.csv  -> perf_summary.csv
"""
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullFormatter
import pandas as pd

COLORS = {"ijk": "#2a78d6", "ikj": "#eb6834", "ikj_blocked": "#1baf7a", "ikj_packed": "#eda100",
          "ikj_packed_restrict": "#8a5cd1", "micro": "#c93c3c", "micro_avx2": "#2fa3b8",
          "openblas": "#555555"}


def timing(runs):
    run = runs[0]   # outputs go into the first folder
    df = pd.concat(pd.read_csv(f"{r}/times.csv") for r in runs)
    s = df.groupby(["kernel", "n", "block"]).seconds.agg(
        ["count", "mean", "var", "std", "median", "min", "max"]).reset_index()
    s["cv_pct"] = 100 * s["std"] / s["mean"]
    s["gflops_median"] = 2 * s.n.astype(float) ** 3 / s["median"] / 1e9
    s.to_csv(f"{run}/summary.csv", index=False)
    print(s.to_string(index=False))

    if s.n.nunique() == 1:   # block-size sweep: GFLOP/s vs block size
        fig, ax = plt.subplots(figsize=(6, 4))
        for kernel, d in s.groupby("kernel"):
            flops = 2 * d.n.astype(float) ** 3 / 1e9
            ax.errorbar(d.block, d.gflops_median, marker="o", linewidth=2, capsize=3, label=kernel,
                        yerr=[d.gflops_median - flops / d["max"], flops / d["min"] - d.gflops_median],
                        color=COLORS.get(kernel))
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(s.block.unique()), [str(b) for b in sorted(s.block.unique())])
        ax.set_xlabel("block size bs")
        ax.set_ylabel("GFLOP/s (median, bars = min..max)")
        ax.set_title(f"N = {s.n.iloc[0]}: block-size sweep")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(f"{run}/gflops.png", dpi=150)
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (kernel, block), d in s.groupby(["kernel", "block"]):
        flops = 2 * d.n.astype(float) ** 3 / 1e9
        y = d.gflops_median
        label = kernel if block == 0 else f"{kernel} (bs={block})"
        ax.errorbar(d.n, y, yerr=[y - flops / d["max"], flops / d["min"] - y],
                    marker="o", linewidth=2, capsize=3, label=label,
                    color=COLORS.get(kernel) if s.block.nunique() <= 2 else None)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))  # 20, not 2x10^1
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(sorted(s.n.unique()), [str(n) for n in sorted(s.n.unique())])
    ax.set_xlabel("N")
    ax.set_ylabel("GFLOP/s (median, bars = min..max)")
    ax.set_title("Single P-core GEMM, float")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{run}/gflops.png", dpi=150)


def counters(run):
    p = pd.read_csv(f"{run}/perf.csv")
    p["event"] = p.event.str.replace(r"cpu_core/(.*)/u", r"\1", regex=True)
    if (p.pct_running < 100).any():
        print("warning: some events were multiplexed (pct_running < 100)")
    w = p.pivot_table(index=["kernel", "n"], columns="event", values="value")
    flops = (w["fp_arith_inst_retired.scalar_single"]
             + 4 * w["fp_arith_inst_retired.128b_packed_single"]
             + 8 * w["fp_arith_inst_retired.256b_packed_single"])
    out = pd.DataFrame({
        "flop_per_cycle": flops / w.cycles,
        "ipc": w.instructions / w.cycles,
        "vector_pct": 100 * (flops - w["fp_arith_inst_retired.scalar_single"]) / flops,
        "L1_bytes_per_flop": 64 * w["l1d.replacement"] / flops,
        "L2_bytes_per_flop": 64 * w["l2_lines_in.all"] / flops,
        "L3miss_bytes_per_flop": 64 * w["longest_lat_cache.miss"] / flops,
        "tlb_walks_per_kflop": 1000 * w["dtlb_load_misses.walk_completed"] / flops,
    })
    out.to_csv(f"{run}/perf_summary.csv")
    print(out.round(3).to_string())


runs = [r.rstrip("/") for r in sys.argv[1:]]
if os.path.exists(f"{runs[0]}/times.csv"):
    timing(runs)
if os.path.exists(f"{runs[0]}/perf.csv"):
    counters(runs[0])
