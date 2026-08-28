"""Dashboard theming: CSS, the Plotly template, and SVG component builders.

The dashboard speaks the same visual language as the static figures
(docs/DESIGN.md): dark registry canvas, Fraunces display type, IBM Plex Mono
numerals, threads for patients. The hero components (loom, braid, force
cords) are generated server-side as SVG strings, which keeps them pixel-true
to the design system with zero charting-library defaults to fight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.viz import palette as P

FONT_LINK = (
    "https://fonts.googleapis.com/css2?"
    "family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,900"
    "&family=IBM+Plex+Mono:wght@400;500;600&display=swap"
)

CSS = f"""
<style>
@import url('{FONT_LINK}');

html, body, [data-testid="stAppViewContainer"], .stApp {{
    background-color: {P.CANVAS} !important;
    color: {P.INK};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{
    background-color: {P.CANVAS_RAISED};
    border-right: 1px solid {P.GRID};
}}
[data-testid="stSidebar"] * {{ font-family: 'IBM Plex Mono', monospace; }}

h1, h2, h3 {{
    font-family: 'Fraunces', Georgia, serif !important;
    color: {P.INK} !important;
    font-weight: 600;
    letter-spacing: 0.1px;
}}
p, li, label, .stMarkdown {{ color: {P.INK_MUTED}; }}
code, .mono, td, th {{ font-family: 'IBM Plex Mono', monospace; }}

.specimen {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.34em;
    color: {P.INK_FAINT};
    text-transform: uppercase;
    margin-bottom: 0.15rem;
}}
.bigtitle {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.75rem;
    font-weight: 600;
    color: {P.INK};
    line-height: 1.18;
    margin: 0 0 0.35rem 0;
}}
.lede {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.78rem;
    color: {P.INK_MUTED};
    margin-bottom: 1.1rem;
}}
.chipsrow {{ display: flex; gap: 0.7rem; flex-wrap: wrap; margin: 0.4rem 0 1.0rem 0; }}
.chip {{
    background: {P.CANVAS_RAISED};
    border: 1px solid {P.GRID};
    border-radius: 8px;
    padding: 0.55rem 0.9rem;
    min-width: 7.2rem;
}}
.chip .k {{
    font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
    letter-spacing: 0.16em; color: {P.INK_FAINT}; text-transform: uppercase;
}}
.chip .v {{
    font-family: 'Fraunces', Georgia, serif; font-size: 1.45rem;
    font-weight: 600; color: {P.INK};
}}
.chip .s {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; color: {P.INK_MUTED}; }}

div[data-testid="stDataFrame"] {{ border: 1px solid {P.GRID}; border-radius: 8px; }}

.stButton>button, .stFormSubmitButton>button {{
    background: {P.CANVAS_RAISED}; color: {P.INK};
    border: 1px solid {P.GRID}; border-radius: 8px;
    font-family: 'IBM Plex Mono', monospace;
}}
.stButton>button:hover, .stFormSubmitButton>button:hover {{
    border-color: {P.RISK['low']['bright']}; color: {P.RISK['low']['bright']};
}}
hr {{ border-color: {P.GRID}; }}
</style>
"""


def header(fig_no: str, tag: str, title: str, lede: str = "") -> str:
    return (
        f'<div class="specimen">FIG {fig_no} · {tag.upper()}</div>'
        f'<div class="bigtitle">{title}</div>'
        + (f'<div class="lede">{lede}</div>' if lede else "")
    )


def chips(items: list[tuple[str, str, str]]) -> str:
    """Stat chips: (label, value, sub)."""
    inner = "".join(
        f'<div class="chip"><div class="k">{k}</div><div class="v">{v}</div>'
        f'<div class="s">{s}</div></div>'
        for k, v, s in items
    )
    return f'<div class="chipsrow">{inner}</div>'


def plotly_template() -> dict:
    """Layout dict merged into every plotly figure."""
    return {
        "paper_bgcolor": P.CANVAS,
        "plot_bgcolor": P.CANVAS,
        "font": {"family": "IBM Plex Mono, monospace", "color": P.INK_MUTED, "size": 11},
        "title": {"font": {"family": "Fraunces, Georgia, serif", "size": 17, "color": P.INK}},
        "xaxis": {
            "gridcolor": P.GRID_SOFT, "griddash": "dot", "zeroline": False,
            "linecolor": P.GRID, "tickcolor": P.GRID,
        },
        "yaxis": {
            "gridcolor": P.GRID_SOFT, "griddash": "dot", "zeroline": False,
            "linecolor": P.GRID, "tickcolor": P.GRID,
        },
        "legend": {"bgcolor": "rgba(0,0,0,0)", "font": {"size": 10}},
        "hoverlabel": {
            "bgcolor": P.CANVAS_RAISED,
            "bordercolor": P.GRID,
            "font": {"family": "IBM Plex Mono, monospace", "color": P.INK, "size": 11},
        },
        "margin": {"l": 55, "r": 25, "t": 42, "b": 45},
    }


# ---------------------------------------------------------------------------
# SVG components
# ---------------------------------------------------------------------------


def loom_svg(
    times: np.ndarray,
    events: np.ndarray,
    km_t: np.ndarray,
    km_s: np.ndarray,
    width: int = 1150,
    height: int = 470,
    color: str = P.THREAD_NEUTRAL_BRIGHT,
    km_color: str = P.RISK["low"]["bright"],
    max_threads: int = 650,
) -> str:
    """The loom as an SVG: threads, termini, chevrons, KM edge."""
    order = np.argsort(-times)
    times, events = times[order], events[order]
    if len(times) > max_threads:
        keep = np.linspace(0, len(times) - 1, max_threads).astype(int)
        times, events = times[keep], events[keep]
    n = len(times)
    pad_l, pad_r, pad_t, pad_b = 46, 18, 14, 40
    iw, ih = width - pad_l - pad_r, height - pad_t - pad_b
    t_max = max(float(times.max()), float(km_t.max() if len(km_t) else 1), 96.0)

    def xpos(t: float) -> float:
        return pad_l + iw * t / t_max

    def ypos(i: int) -> float:
        return pad_t + ih * i / max(n - 1, 1)

    parts: list[str] = []
    for i, (t, e) in enumerate(zip(times, events, strict=False)):
        y = ypos(i)
        solid_end = xpos(t if e else t * 0.8)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{solid_end:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="0.9" stroke-opacity="0.42"/>'
        )
        if e:
            parts.append(
                f'<circle cx="{xpos(t):.1f}" cy="{y:.1f}" r="1.6" fill="{P.EVENT_BRIGHT}" '
                f'fill-opacity="0.8"/>'
            )
        else:
            parts.append(
                f'<line x1="{solid_end:.1f}" y1="{y:.1f}" x2="{xpos(t):.1f}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="0.9" stroke-opacity="0.14"/>'
                f'<text x="{xpos(t) + 1:.1f}" y="{y + 2.6:.1f}" fill="{P.CENSORED}" '
                f'font-size="6.5" font-family="IBM Plex Mono, monospace">&#8250;</text>'
            )

    if len(km_t):
        pts = [f"{xpos(0):.1f},{pad_t + ih * (1 - km_s[0]):.1f}"]
        for j in range(len(km_t)):
            y_km = pad_t + ih * (1 - km_s[j])
            pts.append(f"{xpos(km_t[j]):.1f},{y_km:.1f}")
            if j + 1 < len(km_t):
                pts.append(f"{xpos(km_t[j + 1]):.1f},{y_km:.1f}")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{km_color}" '
            f'stroke-width="2.4" stroke-linejoin="round">'
            f"<title>Kaplan-Meier survival</title></polyline>"
        )

    for m in range(0, int(t_max) + 1, 24):
        parts.append(
            f'<line x1="{xpos(m):.1f}" y1="{pad_t}" x2="{xpos(m):.1f}" y2="{pad_t + ih}" '
            f'stroke="{P.GRID_SOFT}" stroke-width="0.7" stroke-dasharray="1 5"/>'
            f'<text x="{xpos(m):.1f}" y="{height - 16}" fill="{P.INK_FAINT}" font-size="9.5" '
            f'text-anchor="middle" font-family="IBM Plex Mono, monospace">{m}</text>'
        )
    parts.append(
        f'<text x="{pad_l}" y="{height - 3}" fill="{P.INK_FAINT}" font-size="9" '
        f'font-family="IBM Plex Mono, monospace">MONTHS SINCE DIAGNOSIS · one thread '
        f"per patient · dot = death · &#8250; = censored</text>"
    )
    for frac, lab in ((1.0, "100%"), (0.5, "50%"), (0.0, "0%")):
        y = pad_t + ih * (1 - frac)
        parts.append(
            f'<text x="{pad_l - 6}" y="{y + 3:.1f}" fill="{P.INK_FAINT}" font-size="9" '
            f'text-anchor="end" font-family="IBM Plex Mono, monospace">{lab}</text>'
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="background:{P.CANVAS}">' + "".join(parts) + "</svg>"
    )


def braid_svg(test: pd.DataFrame, width: int = 1150, height: int = 520) -> str:
    """Stage -> risk group -> outcome ribbons (thread-colored Sankey)."""
    stages = ["I", "II", "III", "IV"]
    groups = [0, 1, 2]
    pad_t, pad_b = 34, 30
    ih = height - pad_t - pad_b
    x_cols = [70, width // 2 - 14, width - 150]
    col_w = 13
    gap = 12

    def stack(counts: list[int]) -> list[tuple[float, float]]:
        total = sum(counts) or 1
        avail = ih - gap * (len(counts) - 1)
        out, y = [], float(pad_t)
        for c in counts:
            h = avail * c / total
            out.append((y, h))
            y += h + gap
        return out

    sc = [int((test["stage"] == s).sum()) for s in stages]
    gc = [int((test["risk_group"] == g).sum()) for g in groups]
    oc = [int((test["event_observed"] == v).sum()) for v in (1, 0)]
    sp, gp, op = stack(sc), stack(gc), stack(oc)

    parts: list[str] = []

    def ribbon(x0, y0, h0, x1, y1, h1, color, tip):
        dx = (x1 - x0) * 0.45
        d = (
            f"M {x0:.1f} {y0:.1f} C {x0 + dx:.1f} {y0:.1f} {x1 - dx:.1f} {y1:.1f} "
            f"{x1:.1f} {y1:.1f} L {x1:.1f} {y1 + h1:.1f} C {x1 - dx:.1f} {y1 + h1:.1f} "
            f"{x0 + dx:.1f} {y0 + h0:.1f} {x0:.1f} {y0 + h0:.1f} Z"
        )
        parts.append(
            f'<path d="{d}" fill="{color}" fill-opacity="0.38" '
            f'onmouseover="this.setAttribute(\'fill-opacity\',0.7)" '
            f'onmouseout="this.setAttribute(\'fill-opacity\',0.38)">'
            f"<title>{tip}</title></path>"
        )

    s_cur = [p[0] for p in sp]
    g_in = [p[0] for p in gp]
    for gi in groups:
        for si, s in enumerate(stages):
            c = int(((test["stage"] == s) & (test["risk_group"] == gi)).sum())
            if not c:
                continue
            h_s = sp[si][1] * c / max(sc[si], 1)
            h_g = gp[gi][1] * c / max(gc[gi], 1)
            ribbon(x_cols[0] + col_w, s_cur[si], h_s, x_cols[1], g_in[gi], h_g,
                   P.risk_color(gi), f"stage {s} → {['low','intermediate','high'][gi]} risk: {c}")
            s_cur[si] += h_s
            g_in[gi] += h_g

    g_out = [p[0] for p in gp]
    o_cur = [p[0] for p in op]
    for oi, v in enumerate((1, 0)):
        for gi in groups:
            c = int(((test["risk_group"] == gi) & (test["event_observed"] == v)).sum())
            if not c:
                continue
            h_g = gp[gi][1] * c / max(gc[gi], 1)
            h_o = op[oi][1] * c / max(oc[oi], 1)
            ribbon(x_cols[1] + col_w, g_out[gi], h_g, x_cols[2], o_cur[oi], h_o,
                   P.risk_color(gi),
                   f"{['low','intermediate','high'][gi]} risk → "
                   f"{'died' if v else 'censored'}: {c}")
            g_out[gi] += h_g
            o_cur[oi] += h_o

    for si, s in enumerate(stages):
        y0, h = sp[si]
        parts.append(f'<rect x="{x_cols[0]}" y="{y0:.1f}" width="{col_w}" height="{h:.1f}" '
                     f'rx="4" fill="{P.INK_MUTED}"/>')
        parts.append(f'<text x="{x_cols[0] - 8}" y="{y0 + h / 2 + 4:.1f}" text-anchor="end" '
                     f'fill="{P.INK}" font-size="11" font-family="IBM Plex Mono, monospace">'
                     f"STAGE {s} · {sc[si]}</text>")
    for gi in groups:
        y0, h = gp[gi]
        parts.append(f'<rect x="{x_cols[1]}" y="{y0:.1f}" width="{col_w}" height="{h:.1f}" '
                     f'rx="4" fill="{P.risk_color(gi, bright=True)}"/>')
        parts.append(f'<text x="{x_cols[1] + col_w / 2:.1f}" y="{y0 - 5:.1f}" text-anchor="middle" '
                     f'fill="{P.risk_color(gi, bright=True)}" font-size="10" font-weight="600" '
                     f'font-family="IBM Plex Mono, monospace">'
                     f"{['LOW', 'INTERMEDIATE', 'HIGH'][gi]}</text>")
    for oi, v in enumerate((1, 0)):
        y0, h = op[oi]
        color = P.EVENT_BRIGHT if v else P.CENSORED
        parts.append(f'<rect x="{x_cols[2]}" y="{y0:.1f}" width="{col_w}" height="{h:.1f}" '
                     f'rx="4" fill="{color}"/>')
        parts.append(f'<text x="{x_cols[2] + col_w + 8}" y="{y0 + h / 2 + 4:.1f}" '
                     f'fill="{P.INK}" font-size="11" font-family="IBM Plex Mono, monospace">'
                     f"{'DIED' if v else 'CENSORED'} · {oc[oi]}</text>")

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="background:{P.CANVAS}">' + "".join(parts) + "</svg>"
    )


def force_svg(explanation: dict, width: int = 1120, height: int = 430) -> str:
    """A patient's SHAP contributions as a tug-of-war of cords."""
    contribs = explanation["top_contributors"][:9]
    base = explanation["base_value"]
    total = base + sum(c["shap_value"] for c in contribs)
    lo = min(base, total) - 0.55
    hi = max(base, total) + 0.55
    # widen to fit intermediate positions
    cum = base
    positions = [base]
    for c in contribs:
        cum += c["shap_value"]
        positions.append(cum)
    lo = min(lo, min(positions) - 0.35)
    hi = max(hi, max(positions) + 0.35)

    pad_l, pad_r, pad_t, pad_b = 24, 24, 30, 46
    iw = width - pad_l - pad_r
    row_h = (height - pad_t - pad_b) / (len(contribs) + 1)

    def xpos(v: float) -> float:
        return pad_l + iw * (v - lo) / (hi - lo)

    parts = [
        f'<line x1="{xpos(base):.1f}" y1="{pad_t}" x2="{xpos(base):.1f}" y2="{height - pad_b}" '
        f'stroke="{P.INK_FAINT}" stroke-width="1" stroke-dasharray="4 4"/>',
        f'<text x="{xpos(base):.1f}" y="{pad_t - 8}" text-anchor="middle" fill="{P.INK_MUTED}" '
        f'font-size="10" font-family="IBM Plex Mono, monospace">cohort baseline</text>',
    ]
    cum = base
    for i, c in enumerate(contribs):
        y = pad_t + row_h * (i + 0.5)
        start, end = cum, cum + c["shap_value"]
        color = P.NEGATIVE if c["shap_value"] > 0 else P.POSITIVE
        parts.append(
            f'<line x1="{xpos(start):.1f}" y1="{y:.1f}" x2="{xpos(end):.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="4" stroke-linecap="round">'
            f'<title>{c["feature"]}: {c["shap_value"]:+.3f} (value {c["value"]:.2f})</title></line>'
        )
        tri = 5.5
        direction = 1 if c["shap_value"] > 0 else -1
        parts.append(
            f'<path d="M {xpos(end):.1f} {y:.1f} l {-direction * tri * 1.7:.1f} {-tri:.1f} '
            f'l 0 {2 * tri:.1f} Z" fill="{color}"/>'
        )
        anchor = "start" if c["shap_value"] > 0 else "end"
        tx = xpos(end) + (8 if c["shap_value"] > 0 else -8)
        parts.append(
            f'<text x="{tx:.1f}" y="{y + 3.5:.1f}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="10.5" font-family="IBM Plex Mono, monospace">'
            f'{c["feature"]} {c["shap_value"]:+.2f}</text>'
        )
        if i + 1 <= len(contribs):
            y_next = pad_t + row_h * (i + 1.5)
            parts.append(
                f'<line x1="{xpos(end):.1f}" y1="{y:.1f}" x2="{xpos(end):.1f}" '
                f'y2="{min(y_next, height - pad_b):.1f}" stroke="{P.GRID}" stroke-width="1"/>'
            )
        cum = end

    parts.append(
        f'<circle cx="{xpos(cum):.1f}" cy="{height - pad_b + 6:.1f}" r="7" '
        f'fill="{P.model_color("ensemble", bright=True)}" stroke="{P.CANVAS}" stroke-width="2"/>'
        f'<text x="{xpos(cum):.1f}" y="{height - pad_b + 26:.1f}" text-anchor="middle" '
        f'fill="{P.model_color("ensemble", bright=True)}" font-size="11" font-weight="600" '
        f'font-family="IBM Plex Mono, monospace">this patient {cum:+.2f}</text>'
    )
    parts.append(
        f'<text x="{pad_l}" y="{height - 6}" fill="{P.INK_FAINT}" font-size="9.5" '
        f'font-family="IBM Plex Mono, monospace">LOG RELATIVE RISK · coral pulls toward '
        f"death, teal toward survival · hover a cord for detail</text>"
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        f'style="background:{P.CANVAS}">' + "".join(parts) + "</svg>"
    )
