"""Design tokens for the Lifelines visual system.

Single source of truth for every color, font, and chrome constant used by the
report figures, the Streamlit dashboard, and the API docs. The rationale and
the accessibility validation live in docs/DESIGN.md; the short version is that
every categorical palette here passes an OKLCH lightness band, a chroma floor,
CVD-simulated all-pairs separation, and contrast against the canvas.

Core colors are for fills, chips, and anything wider than a hairline. Bright
variants exist only for 1-2 px thread strokes and glow halos on the dark
canvas, where the core band would be too dim to survive.
"""

from __future__ import annotations

# --- Canvas -----------------------------------------------------------------

CANVAS = "#0F1729"          # deep ink-navy registry paper
CANVAS_RAISED = "#16203A"   # cards, panels
GRID = "#223046"            # hairline ledger grid
GRID_SOFT = "#1A2438"       # sub-grid dots

INK = "#E8EEF7"             # primary text
INK_MUTED = "#93A1B8"       # secondary text
INK_FAINT = "#5A6A85"       # tertiary text, tick labels

# --- Model identity (fixed order, never cycled) ------------------------------

MODELS = {
    "cox": {"core": "#1D9BD1", "bright": "#4CC9F0", "label": "Cox PH"},
    "xgboost": {"core": "#BD811A", "bright": "#F9C74F", "label": "XGBoost-AFT"},
    "deepsurv": {"core": "#8468E6", "bright": "#B197FC", "label": "DeepSurv"},
    "ensemble": {"core": "#E0426B", "bright": "#FF6B8A", "label": "Ensemble"},
}
MODEL_ORDER = ["cox", "xgboost", "deepsurv", "ensemble"]

# --- Risk strata (low -> high; blue-teal not green, see DESIGN.md) -----------

RISK = {
    "low": {"core": "#0E9DB8", "bright": "#3DD6EE", "label": "Low risk"},
    "intermediate": {"core": "#BD811A", "bright": "#F9C74F", "label": "Intermediate risk"},
    "high": {"core": "#E0426B", "bright": "#FF6B8A", "label": "High risk"},
}
RISK_ORDER = ["low", "intermediate", "high"]

# --- Thread semantics --------------------------------------------------------

EVENT = "#E0426B"           # a thread that ends: filled terminus
EVENT_BRIGHT = "#FF6B8A"
CENSORED = "#7E92AD"        # a thread that fades from view: open chevron
THREAD_NEUTRAL = "#3E5372"  # undyed thread (cohort view before risk coloring)
THREAD_NEUTRAL_BRIGHT = "#6E89AE"

# --- Cancer types (secondary categorical, used only in data-quality views) ---

CANCER_TYPES = {
    "breast": "#1D9BD1",
    "lung": "#BD811A",
    "colorectal": "#8468E6",
    "prostate": "#0E9DB8",
    "pancreatic": "#E0426B",
}

# --- Accents -----------------------------------------------------------------

TRUTH = "#93A1B8"           # embedded ground-truth markers (forest plot pins)
COINFLIP = "#5A6A85"        # the 0.5 line in discrimination charts
POSITIVE = "#0E9DB8"        # protective / risk-decreasing pulls
NEGATIVE = "#E0426B"        # hazardous / risk-increasing pulls

# --- Type --------------------------------------------------------------------

FONT_DISPLAY = "Fraunces"
FONT_MONO = "IBM Plex Mono"
FONT_BODY = "Inter"
# Fallback stacks for matplotlib / CSS
STACK_DISPLAY = [FONT_DISPLAY, "Georgia", "serif"]
STACK_MONO = [FONT_MONO, "Menlo", "monospace"]
STACK_BODY = [FONT_BODY, "Helvetica Neue", "Arial", "sans-serif"]


def model_color(name: str, bright: bool = False) -> str:
    """Color for a model by canonical name (case-insensitive)."""
    key = name.lower().replace(" ", "").replace("-", "").replace("_", "")
    aliases = {
        "coxph": "cox", "cox": "cox",
        "xgboostaft": "xgboost", "xgboost": "xgboost", "xgb": "xgboost",
        "deepsurv": "deepsurv", "deep": "deepsurv",
        "ensemble": "ensemble",
    }
    slot = MODELS[aliases[key]]
    return slot["bright" if bright else "core"]


def risk_color(group: int | str, bright: bool = False) -> str:
    """Color for a risk group by index (0=low) or name."""
    if isinstance(group, (int, float)):
        group = RISK_ORDER[int(group)]
    slot = RISK[str(group).lower()]
    return slot["bright" if bright else "core"]
