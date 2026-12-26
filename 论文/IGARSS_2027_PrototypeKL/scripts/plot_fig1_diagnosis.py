#!/usr/bin/env python3
"""
Generate Fig. 1 for the IEEE IGARSS 4-page paper:
Layer-wise mechanistic diagnosis of Patch-to-CLS SS alignment collapse
on the 96-frame GT-cropped LasHeR subset (24 sequences x 4 frames, seed 20261220).

Reads directly from:
    汇报/结果/SS_cls_热图诊断_20261220/summary.json
Outputs (IEEE double-column width = 7.16 in):
    论文/IGARSS_2027_PrototypeKL/figures/fig1_diagnosis.pdf
    论文/IGARSS_2027_PrototypeKL/figures/fig1_diagnosis.png
"""

from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    summary_path = repo_root / "汇报/结果/SS_cls_热图诊断_20261220/summary.json"
    out_dir = Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    with summary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    layers = data["layers"]  # [3, 5, 7, 9, 11]
    x = np.arange(len(layers))
    x_labels = [f"L{l}" for l in layers]

    m01 = data["metrics"]["w0.1"]
    m50 = data["metrics"]["w5.0"]

    pib_rgb_01 = [m01[str(l)]["PiB_RGB_pct"] for l in layers]
    pib_tir_01 = [m01[str(l)]["PiB_TIR_pct"] for l in layers]
    pib_rgb_50 = [m50[str(l)]["PiB_RGB_pct"] for l in layers]
    pib_tir_50 = [m50[str(l)]["PiB_TIR_pct"] for l in layers]

    fgbg_rgb_01 = [m01[str(l)]["fg_minus_bg_RGB"] for l in layers]
    fgbg_tir_01 = [m01[str(l)]["fg_minus_bg_TIR"] for l in layers]
    fgbg_rgb_50 = [m50[str(l)]["fg_minus_bg_RGB"] for l in layers]
    fgbg_tir_50 = [m50[str(l)]["fg_minus_bg_TIR"] for l in layers]

    std_rgb_01 = [m01[str(l)]["std_RGB"] for l in layers]
    std_tir_01 = [m01[str(l)]["std_TIR"] for l in layers]
    std_rgb_50 = [m50[str(l)]["std_RGB"] for l in layers]
    std_tir_50 = [m50[str(l)]["std_TIR"] for l in layers]

    # IEEE publication styling
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Colorblind-safe Okabe-Ito inspired palette
    c_rgb_01 = "#0072B2"  # strong blue
    c_tir_01 = "#009E73"  # bluish green
    c_rgb_50 = "#D55E00"  # vermillion
    c_tir_50 = "#CC79A7"  # reddish purple
    c_gold = "#F0E442"    # subtle golden band

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.988, top=0.80, bottom=0.18, wspace=0.35)

    # Helper to highlight golden layers [5, 7, 9] (indices 1, 2, 3)
    def add_golden_band(ax, show_label: bool = False):
        ax.axvspan(0.65, 3.35, color=c_gold, alpha=0.18, zorder=0)
        if show_label:
            ax.text(
                2.0, 0.96, "Golden layers {L5, L7, L9}",
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.6, color="#6B5B00",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFBEA", edgecolor="#D4C257", lw=0.5),
            )

    # --- Panel (a): Point-in-Box (PiB %) ---
    ax = axes[0]
    add_golden_band(ax, show_label=True)
    l1, = ax.plot(x, pib_rgb_01, "-o", color=c_rgb_01, label="w=0.1 RGB")
    l2, = ax.plot(x, pib_tir_01, "-s", color=c_tir_01, label="w=0.1 TIR")
    l3, = ax.plot(x, pib_rgb_50, "--^", color=c_rgb_50, label="w=5.0 RGB")
    l4, = ax.plot(x, pib_tir_50, "--D", color=c_tir_50, label="w=5.0 TIR")
    ax.set_title("(a) Target Focus: Point-in-Box (%)", pad=5)
    ax.set_ylabel("PiB (%) $\\uparrow$")
    ax.set_ylim(0, 82)
    ax.annotate(
        "L11 collapse\n(4.2% / 5.2%)",
        xy=(3.95, 7.0), xytext=(2.85, 29.0),
        fontsize=6.5, color="#9A2A00", ha="center",
        arrowprops=dict(arrowstyle="->", color="#9A2A00", lw=0.75, shrinkA=1, shrinkB=2),
    )

    # --- Panel (b): fg - bg Margin ---
    ax = axes[1]
    add_golden_band(ax, show_label=False)
    ax.axhline(0.0, color="#444444", linestyle=":", linewidth=0.9, zorder=1)
    ax.axhspan(-0.036, 0.0, color="#D55E00", alpha=0.08, zorder=0)
    ax.plot(x, fgbg_rgb_01, "-o", color=c_rgb_01)
    ax.plot(x, fgbg_tir_01, "-s", color=c_tir_01)
    ax.plot(x, fgbg_rgb_50, "--^", color=c_rgb_50)
    ax.plot(x, fgbg_tir_50, "--D", color=c_tir_50)
    ax.set_title("(b) Foreground\u2013Background Margin", pad=5)
    ax.set_ylabel("Mean $\\mathrm{sim}_{\\mathrm{fg}} - \\mathrm{sim}_{\\mathrm{bg}}$ $\\uparrow$")
    ax.set_ylim(-0.036, 0.072)
    ax.text(
        0.15, -0.029, "Background inversion (fg < bg)",
        fontsize=6.5, color="#9A2A00", style="italic", va="center",
    )

    # --- Panel (c): Spatial Std (Lazy Collapse) ---
    ax = axes[2]
    add_golden_band(ax, show_label=False)
    ax.plot(x, std_rgb_01, "-o", color=c_rgb_01)
    ax.plot(x, std_tir_01, "-s", color=c_tir_01)
    ax.plot(x, std_rgb_50, "--^", color=c_rgb_50)
    ax.plot(x, std_tir_50, "--D", color=c_tir_50)
    ax.set_title("(c) Spatial Variance (Lazy Collapse)", pad=5)
    ax.set_ylabel("Spatial Std of Similarity")
    ax.set_ylim(0.015, 0.062)
    ax.annotate(
        "Std halved\n(0.053 $\\rightarrow$ 0.024)",
        xy=(2, 0.0262), xytext=(2.0, 0.0355),
        fontsize=6.5, color="#9A2A00", ha="center",
        arrowprops=dict(arrowstyle="->", color="#9A2A00", lw=0.75, shrinkA=1, shrinkB=2),
    )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("ViT Block Layer")
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.legend(
        handles=[l1, l2, l3, l4],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.99),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handlelength=2.2,
    )

    pdf_path = out_dir / "fig1_diagnosis.pdf"
    png_path = out_dir / "fig1_diagnosis.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
