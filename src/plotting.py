"""Publication-grade dual figure exporter (composite + individual panels + .txt captions).

Implements SPEC_GUIDE.md Regla 5:
- Consistent typography, DPI, and palettes read from config.yaml.
- Dual PDF export: results/figures/composite/<stem>.pdf and
  results/figures/panels/<stem>_a.pdf, _b.pdf, ...
- Companion <stem>_caption.txt saved alongside the composite figure for human PI review.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib.pyplot as plt


def apply_plot_style(cfg: dict[str, Any]) -> None:
    """Apply global Matplotlib rcParams from config.yaml."""
    p = cfg.get("plotting", {})
    plt.rcParams.update(
        {
            "font.family": p.get("font_family", "serif"),
            "figure.dpi": p.get("dpi", 300),
            "savefig.dpi": p.get("dpi", 300),
            "savefig.bbox": "tight",
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_composite_and_panels(
    panel_fns: Sequence[Callable[[plt.Axes], None]],
    ncols: int,
    figsize_comp: tuple[float, float],
    figsize_single: tuple[float, float],
    stem: str,
    cfg: dict[str, Any],
    caption: str = "",
) -> dict[str, list[Path] | Path]:
    """Render and export both a composite multipanel PDF and individual panel PDFs."""
    apply_plot_style(cfg)
    root = Path(cfg["_root"])
    comp_dir = root / cfg["paths"]["figures_composite"]
    panel_dir = root / cfg["paths"]["figures_panels"]
    comp_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    n_panels = len(panel_fns)
    nrows = (n_panels + ncols - 1) // ncols

    # 1. Composite multipanel figure
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize_comp, squeeze=False)
    flat_axes = axes.ravel()
    for idx, fn in enumerate(panel_fns):
        fn(flat_axes[idx])
        label = f"({string.ascii_lowercase[idx]})"
        flat_axes[idx].text(
            0.02,
            0.98,
            label,
            transform=flat_axes[idx].transAxes,
            va="top",
            ha="left",
            fontsize=10,
            fontweight="bold",
        )
    for ax in flat_axes[n_panels:]:
        ax.set_visible(False)

    fig.tight_layout()
    comp_path = comp_dir / f"{stem}.pdf"
    fig.savefig(comp_path)
    plt.close(fig)

    # 2. Individual panels
    panel_paths: list[Path] = []
    for idx, fn in enumerate(panel_fns):
        letter = string.ascii_lowercase[idx]
        sfig, sax = plt.subplots(1, 1, figsize=figsize_single)
        fn(sax)
        sfig.tight_layout()
        p_path = panel_dir / f"{stem}_{letter}.pdf"
        sfig.savefig(p_path)
        plt.close(sfig)
        panel_paths.append(p_path)

    # 3. Companion .txt caption for human PI visual verification
    caption_path = comp_dir / f"{stem}_caption.txt"
    caption_text = caption.strip() or f"TODO: Add descriptive caption for {stem}."
    caption_path.write_text(caption_text + " ", encoding="utf-8")
    return {"composite": comp_path, "panels": panel_paths, "caption": caption_path}