"""Matplotlib implementation of the Lifelines visual system.

Registers the project fonts (Fraunces for display, IBM Plex Mono for
numerals), sets the dark registry canvas, and provides the chrome every
figure shares: the mono specimen label, the serif finding-first title, the
editorial annotation, the Dear-Data-style drawn key, and the cohort footer.
See docs/DESIGN.md for why these exist.

Every renderer in src/viz/figures.py goes through this module, which is what
makes thirty figures read as one system.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from src.viz import palette as P

_FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_REGISTERED = False

# Family names as they appear inside the TTFs
DISPLAY = "Fraunces 144pt"        # big editorial titles
DISPLAY_TEXT = "Fraunces 9pt"     # annotation serif (text optical size)
MONO = "IBM Plex Mono"


def register_fonts() -> None:
    """Add the project TTFs to matplotlib's font manager (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    if _FONT_DIR.exists():
        for ttf in _FONT_DIR.glob("*.ttf"):
            try:
                fm.fontManager.addfont(str(ttf))
            except Exception:
                pass
    _REGISTERED = True


def available(family: str) -> bool:
    return any(f.name == family for f in fm.fontManager.ttflist)


def display_family() -> str:
    return DISPLAY if available(DISPLAY) else "Georgia"


def text_serif_family() -> str:
    return DISPLAY_TEXT if available(DISPLAY_TEXT) else "Georgia"


def mono_family() -> str:
    return MONO if available(MONO) else "Menlo"


def use_lifelines_style() -> None:
    """Apply the dark registry rcParams."""
    register_fonts()
    plt.rcParams.update(
        {
            "figure.facecolor": P.CANVAS,
            "figure.dpi": 110,
            "savefig.facecolor": P.CANVAS,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.35,
            "axes.facecolor": P.CANVAS,
            "axes.edgecolor": P.GRID,
            "axes.labelcolor": P.INK_MUTED,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": True,
            "axes.titlesize": 13,
            "xtick.color": P.INK_FAINT,
            "ytick.color": P.INK_FAINT,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "font.family": mono_family(),
            "font.size": 9,
            "text.color": P.INK,
            "grid.color": P.GRID_SOFT,
            "grid.linewidth": 0.6,
            "grid.linestyle": (0, (1, 4)),  # fine dotted ledger grid
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
        }
    )


# ---------------------------------------------------------------------------
# Chrome
# ---------------------------------------------------------------------------


def spaced(text: str) -> str:
    """Specimen-label letterspacing: F I G  0 4."""
    return " ".join(list(text.replace(" ", " ")))


def chrome(
    fig: plt.Figure,
    fig_no: str,
    tag: str,
    title: str,
    subtitle: str | None = None,
    top: float = 0.985,
) -> None:
    """Header block: mono specimen line, serif title, muted subtitle.

    Offsets are computed in inches so short figures do not crush the title
    into the subtitle.
    """
    h = fig.get_size_inches()[1]
    title_y = top - 0.30 / h
    sub_y = top - 0.76 / h
    fig.text(
        0.012, top,
        f"{spaced('FIG ' + fig_no)}   ·   {spaced(tag.upper())}",
        family=mono_family(), fontsize=8, color=P.INK_FAINT, va="top",
    )
    fig.text(
        0.012, title_y, title,
        family=display_family(), fontsize=19, fontweight="bold",
        color=P.INK, va="top",
    )
    if subtitle:
        fig.text(
            0.012, sub_y, subtitle,
            family=mono_family(), fontsize=8.6, color=P.INK_MUTED, va="top",
        )


def footer(fig: plt.Figure, text: str, y: float = 0.008) -> None:
    """Bottom strip: cohort facts in mono over a hairline rule."""
    fig.lines.append(
        plt.Line2D([0.012, 0.988], [y + 0.028, y + 0.028],
                   transform=fig.transFigure, color=P.GRID, linewidth=0.7)
    )
    fig.text(0.012, y, text, family=mono_family(), fontsize=7.4,
             color=P.INK_FAINT, va="bottom")


def annotate(
    ax: plt.Axes,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    text: str,
    color: str = P.INK_MUTED,
    fontsize: float = 8.6,
    ha: str = "left",
    connector: str = "arc3,rad=0.18",
) -> None:
    """Editorial annotation: serif italic prose with a thin curved connector."""
    ax.annotate(
        text, xy=xy, xytext=xytext,
        family=text_serif_family(), fontsize=fontsize, style="italic",
        color=color, ha=ha, va="center",
        arrowprops={
            "arrowstyle": "-",
            "color": color,
            "linewidth": 0.8,
            "connectionstyle": connector,
            "shrinkA": 4, "shrinkB": 4,
        },
        zorder=40,
    )


def side_note(ax: plt.Axes, x: float, y: float, text: str,
              color: str = P.INK_MUTED, fontsize: float = 8.6, ha: str = "left") -> None:
    """Annotation without a connector, in the same voice."""
    ax.text(x, y, text, family=text_serif_family(), fontsize=fontsize,
            style="italic", color=color, ha=ha, va="center", zorder=40)


def mono_label(ax: plt.Axes, x: float, y: float, text: str,
               color: str = P.INK_MUTED, fontsize: float = 8.0,
               ha: str = "left", va: str = "center", weight: str = "normal") -> None:
    ax.text(x, y, text, family=mono_family(), fontsize=fontsize, color=color,
            ha=ha, va=va, fontweight=weight, zorder=40)


def ledger_grid(ax: plt.Axes, axis: str = "x") -> None:
    """The faint dotted registry grid, one axis only, behind everything."""
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)


def key_box(
    fig: plt.Figure,
    x: float,
    y: float,
    entries: list[tuple[str, dict]],
    title: str = "HOW TO READ",
) -> None:
    """Dear-Data-style key: tiny drawn glyphs that teach the encoding.

    entries: list of (label, glyph_spec) where glyph_spec is
        {"kind": "thread_event" | "thread_censored" | "line" | "dot" | "band",
         "color": hex}
    Coordinates are figure-relative; the key draws left-to-right from (x, y).
    """
    fig.text(x, y + 0.028, spaced(title), family=mono_family(), fontsize=7.2,
             color=P.INK_FAINT, va="bottom")
    cursor = x
    for label, spec in entries:
        kind, color = spec.get("kind", "line"), spec.get("color", P.INK_MUTED)
        gy = y + 0.011
        if kind == "thread_event":
            fig.lines.append(plt.Line2D([cursor, cursor + 0.030], [gy, gy],
                             transform=fig.transFigure, color=color, lw=1.6))
            fig.patches.append(plt.Circle((cursor + 0.030, gy), 0.0042,
                               transform=fig.transFigure, color=color))
        elif kind == "thread_censored":
            fig.lines.append(plt.Line2D([cursor, cursor + 0.022], [gy, gy],
                             transform=fig.transFigure, color=color, lw=1.6, alpha=0.85))
            fig.lines.append(plt.Line2D([cursor + 0.022, cursor + 0.030], [gy, gy],
                             transform=fig.transFigure, color=color, lw=1.6, alpha=0.30))
            fig.text(cursor + 0.0315, gy, "›", family=mono_family(), fontsize=8,
                     color=color, va="center_baseline", ha="left",
                     transform=fig.transFigure)
        elif kind == "dot":
            fig.patches.append(plt.Circle((cursor + 0.015, gy), 0.0045,
                               transform=fig.transFigure, color=color))
        elif kind == "band":
            fig.patches.append(plt.Rectangle((cursor, gy - 0.007), 0.030, 0.014,
                               transform=fig.transFigure, color=color, alpha=0.45))
        else:  # line
            fig.lines.append(plt.Line2D([cursor, cursor + 0.030], [gy, gy],
                             transform=fig.transFigure, color=color, lw=2.2))
        fig.text(cursor + 0.040, gy, label, family=mono_family(), fontsize=7.6,
                 color=P.INK_MUTED, va="center", transform=fig.transFigure)
        cursor += 0.042 + 0.0068 * len(label)


def save(fig: plt.Figure, name: str, out_dir: str | Path = "reports/figures") -> Path:
    """Save to the report directory and close."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
