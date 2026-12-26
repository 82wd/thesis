#!/usr/bin/env python3
"""
Generate Fig. 2 for the IEEE IGARSS 4-page paper:
Architecture & mechanism overview of Zero-Overhead Prototype-KL SS on SEATrack.

Outputs (IEEE double-column width = 7.16 in):
    论文/IGARSS_2027_PrototypeKL/figures/fig2_method.pdf
    论文/IGARSS_2027_PrototypeKL/figures/fig2_method.png
"""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch


def draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#333333", lw=0.9,
             ls="-", fontsize=7.2, fontweight="normal", text_color="#111111",
             rounding=0.08, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(box)
    if text:
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight=fontweight, color=text_color, zorder=zorder + 1,
            linespacing=1.18
        )
    return box


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", lw=0.95, ls="-",
               rad=0.0, zorder=4):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=2.3",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder
    )
    ax.add_patch(arrow)
    return arrow


def draw_template_grid(ax, x0, y0, size, edge_color, fill_bg, fill_center):
    """Draw an 8x8 template grid with the central 4x4 foreground highlighted."""
    cell = size / 8.0
    for r in range(8):
        for c in range(8):
            is_center = (2 <= r <= 5) and (2 <= c <= 5)
            rect = Rectangle(
                (x0 + c * cell, y0 + r * cell), cell, cell,
                facecolor=fill_center if is_center else fill_bg,
                edgecolor="#888888", linewidth=0.25, zorder=4
            )
            ax.add_patch(rect)
    # Outer border
    ax.add_patch(Rectangle(
        (x0, y0), size, size, facecolor="none", edgecolor=edge_color,
        linewidth=0.9, zorder=5
    ))
    # Highlighted 4x4 center border
    ax.add_patch(Rectangle(
        (x0 + 2 * cell, y0 + 2 * cell), 4 * cell, 4 * cell,
        facecolor="none", edgecolor="#C0392B", linewidth=1.1, zorder=6
    ))


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # IEEE double-column width = 7.16 in
    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    ax.set_xlim(0, 14.32)
    ax.set_ylim(0, 5.30)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)

    # Palette
    c_rgb_fc = "#E8F3FA"
    c_rgb_ec = "#0072B2"
    c_tir_fc = "#E8F6F1"
    c_tir_ec = "#009E73"
    c_gold_fc = "#FFF8DC"
    c_gold_ec = "#C49A00"
    c_gray_fc = "#F4F5F7"
    c_gray_ec = "#555555"
    c_kl_fc = "#FDF0EC"
    c_kl_ec = "#C0392B"

    # =========================================================================
    # LEFT PANEL: Native 320-Token SEATrack Forward Pass (Train & Inference)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (0.15, 0.20), 6.20, 4.90,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FAFBFC", edgecolor="#8892A0", linewidth=0.9, linestyle="-", zorder=1
    ))
    ax.text(
        3.25, 4.88, "SEATrack Backbone (Train & Inference: 320 Native Tokens)",
        ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1F2937", zorder=2
    )

    # Inputs: RGB & TIR
    draw_box(ax, 0.30, 3.35, 1.38, 1.10,
             "RGB Input\n$8\\times 8$ Template\n$+\\,16\\times 16$ Search",
             fc=c_rgb_fc, ec=c_rgb_ec, fontsize=6.4)
    draw_box(ax, 0.30, 1.35, 1.38, 1.10,
             "TIR Input\n$8\\times 8$ Template\n$+\\,16\\times 16$ Search",
             fc=c_tir_fc, ec=c_tir_ec, fontsize=6.4)

    # Note under inputs
    ax.text(0.99, 0.72, "No extra [CLS]\ntoken (+0 params)",
            ha="center", va="center", fontsize=6.3, color="#374151", style="italic")

    # ViT Block stages
    draw_box(ax, 2.02, 3.80, 2.58, 0.68,
             "Blocks L0–L4\n(Frozen ViT + PEFT)",
             fc=c_gray_fc, ec=c_gray_ec, fontsize=6.4)
    draw_box(ax, 2.02, 2.38, 2.58, 1.06,
             "Golden Layers {L5, L7, L9}\n(AMG-LoRA + HMoE)\nAttach Prototype-KL at input",
             fc=c_gold_fc, ec=c_gold_ec, lw=1.2, fontsize=6.3, fontweight="bold", text_color="#5A4500")
    draw_box(ax, 2.02, 1.28, 2.58, 0.72,
             "Blocks L10–L11 (Unconstrained)\nPreserve regression freedom",
             fc=c_gray_fc, ec=c_gray_ec, fontsize=6.2)

    # Prediction Head
    draw_box(ax, 4.96, 1.28, 1.20, 1.20,
             "Sum Fusion\n+\nCENTER\nHead",
             fc="#EDF2FF", ec="#3B5BDB", lw=1.0, fontsize=6.6, fontweight="bold", text_color="#1E3A8A")
    draw_box(ax, 4.96, 0.42, 1.20, 0.50,
             "$\\mathcal{L}_{\\mathrm{track}}$ / BBox",
             fc="#FFFFFF", ec="#3B5BDB", lw=0.85, fontsize=6.5)

    # Arrows inside Left Panel
    draw_arrow(ax, 1.68, 3.98, 2.02, 4.18, color=c_rgb_ec)
    draw_arrow(ax, 1.68, 2.00, 2.02, 3.98, color=c_tir_ec, rad=-0.08)
    draw_arrow(ax, 3.31, 3.80, 3.31, 3.44, color="#333333")
    draw_arrow(ax, 3.31, 2.38, 3.31, 2.00, color="#333333")
    draw_arrow(ax, 4.60, 1.64, 4.96, 1.84, color="#333333")
    draw_arrow(ax, 5.56, 1.28, 5.56, 0.92, color="#3B5BDB")

    # =========================================================================
    # RIGHT PANEL: Training-Only Prototype-KL Regularizer (Dashed)
    # =========================================================================
    ax.add_patch(FancyBboxPatch(
        (6.75, 0.20), 7.42, 4.90,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#FFFDF9", edgecolor=c_kl_ec, linewidth=1.05, linestyle="--", zorder=1
    ))
    ax.text(
        10.46, 4.88, "Training-Only Prototype-KL SS at $l \\in \\{5, 7, 9\\}$  (Dropped at Inference: 0 ms)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991B1B", zorder=2
    )

    # Dashed tap arrow from Golden Layers to Right Panel
    draw_arrow(ax, 4.60, 2.91, 6.96, 2.91, color=c_kl_ec, lw=1.2, ls="--")
    ax.text(5.78, 3.16, "RGB & TIR\ntokens $T^m, F^m$",
            ha="center", va="center", fontsize=6.2, color="#991B1B")

    # Step 1: 8x8 Template grids with 4x4 center highlighted (RGB top, TIR bottom)
    draw_template_grid(ax, 7.05, 3.32, 0.96, c_rgb_ec, "#DCEEF8", "#F7B7B2")
    ax.text(7.53, 4.44, "RGB Template $8\\times 8$", ha="center", va="center", fontsize=6.4, color=c_rgb_ec, fontweight="bold")

    draw_template_grid(ax, 7.05, 1.48, 0.96, c_tir_ec, "#D5EFE5", "#F7B7B2")
    ax.text(7.53, 1.28, "TIR Template $8\\times 8$", ha="center", va="center", fontsize=6.4, color=c_tir_ec, fontweight="bold")

    ax.text(7.53, 2.88, "Center $4\\times 4$\n(factor=2.0 prior)", ha="center", va="center",
            fontsize=6.1, color="#991B1B", fontweight="bold")

    # Step 2: Foreground Prototype Pooling
    draw_box(ax, 8.40, 3.45, 1.38, 0.72,
             "Mean + $\\ell_2$ Norm\n$\\Rightarrow p^{\\mathrm{RGB}}$",
             fc=c_rgb_fc, ec=c_rgb_ec, fontsize=6.5)
    draw_box(ax, 8.40, 1.60, 1.38, 0.72,
             "Mean + $\\ell_2$ Norm\n$\\Rightarrow p^{\\mathrm{TIR}}$",
             fc=c_tir_fc, ec=c_tir_ec, fontsize=6.5)

    draw_arrow(ax, 8.01, 3.81, 8.40, 3.81, color=c_rgb_ec)
    draw_arrow(ax, 8.01, 1.96, 8.40, 1.96, color=c_tir_ec)

    # Step 3: Search Cosine Sim + Temperature Softmax
    draw_box(ax, 10.12, 3.35, 1.85, 0.92,
             "Search Patches $F^{\\mathrm{RGB}}$\n$s_i^{\\mathrm{RGB}} = \\cos(f_i, p^{\\mathrm{RGB}})$\n$P^{\\mathrm{RGB}} = \\mathrm{softmax}(s^{\\mathrm{RGB}}/\\tau)$",
             fc=c_rgb_fc, ec=c_rgb_ec, fontsize=6.2)
    draw_box(ax, 10.12, 1.50, 1.85, 0.92,
             "Search Patches $F^{\\mathrm{TIR}}$\n$s_i^{\\mathrm{TIR}} = \\cos(f_i, p^{\\mathrm{TIR}})$\n$P^{\\mathrm{TIR}} = \\mathrm{softmax}(s^{\\mathrm{TIR}}/\\tau)$",
             fc=c_tir_fc, ec=c_tir_ec, fontsize=6.2)

    draw_arrow(ax, 9.78, 3.81, 10.12, 3.81, color=c_rgb_ec)
    draw_arrow(ax, 9.78, 1.96, 10.12, 1.96, color=c_tir_ec)

    # Temperature note between the two boxes
    ax.text(11.05, 2.88, "$\\tau = 0.1$\n(sharpens foreground\npeaks, suppresses bg)",
            ha="center", va="center", fontsize=6.1, color="#4B5563", style="italic")

    # Step 4: Symmetric KL Loss Box
    draw_box(ax, 12.30, 2.15, 1.68, 1.48,
             "Symmetric KL\n$\\mathcal{L}_{\\mathrm{proto}}^{(l)} =$\n$\\frac{1}{2}(\\mathrm{KL}(P^{\\mathrm{RGB}}\\|P^{\\mathrm{TIR}})$\n$+\\,\\mathrm{KL}(P^{\\mathrm{TIR}}\\|P^{\\mathrm{RGB}}))$",
             fc=c_kl_fc, ec=c_kl_ec, lw=1.15, fontsize=6.3, fontweight="bold", text_color="#7F1D1D")

    draw_arrow(ax, 11.97, 3.78, 12.30, 3.22, color=c_rgb_ec)
    draw_arrow(ax, 11.97, 1.96, 12.30, 2.52, color=c_tir_ec)

    # Bottom summary pill inside Right Panel
    draw_box(ax, 6.98, 0.36, 7.04, 0.62,
             "Total Loss:  $\\mathcal{L}_{\\mathrm{total}} = \\mathcal{L}_{\\mathrm{track}} + \\frac{\\lambda_{\\mathrm{ss}}}{3}\\sum_{l\\in\\{5,7,9\\}} \\mathcal{L}_{\\mathrm{proto}}^{(l)}$   ($\\lambda_{\\mathrm{ss}}=0.1$, +0 Params, 0 Inference Cost)",
             fc="#FFF5F5", ec="#DC2626", lw=0.8, ls="--", fontsize=6.1, text_color="#7F1D1D")

    pdf_path = out_dir / "fig2_method.pdf"
    png_path = out_dir / "fig2_method.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
