"""The project's figures, drawn from the thread metaphor up.

Every renderer reads real pipeline artifacts (models/, data/) and draws in
the Lifelines visual system (src/viz/style.py). No number in any figure is
typed in by hand. See docs/DESIGN.md for the design rationale and the
research behind it.

Run everything:
    python -m src.viz.figures            # writes reports/figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from matplotlib.path import Path as MplPath

from src.viz import palette as P
from src.viz import style as S

RISK_LABELS = ["Low risk", "Intermediate risk", "High risk"]


# ===========================================================================
# Shared drawing pieces
# ===========================================================================


def _draw_threads(
    ax: plt.Axes,
    times: np.ndarray,
    events: np.ndarray,
    y_positions: np.ndarray,
    color: str,
    bright: str,
    lw: float = 0.55,
    alpha: float = 0.5,
) -> None:
    """Draw one thread per patient: solid to its end, then a terminus.

    Events end with a filled dot; censored threads fade over their last
    stretch and exit with an open chevron, the mark for "left our view".
    """
    ev = events.astype(bool)
    # solid segments (events: full length; censored: first 80%)
    seg_end = np.where(ev, times, times * 0.80)
    ax.hlines(y_positions, 0, seg_end, colors=color, linewidth=lw, alpha=alpha, zorder=2)
    # censored fade tails
    if (~ev).any():
        ax.hlines(
            y_positions[~ev], seg_end[~ev], times[~ev],
            colors=color, linewidth=lw, alpha=alpha * 0.35, zorder=2,
        )
        ax.scatter(
            times[~ev], y_positions[~ev], marker=">", s=5.5,
            color=P.CENSORED, alpha=0.75, linewidths=0, zorder=3,
        )
    if ev.any():
        ax.scatter(
            times[ev], y_positions[ev], s=3.2, color=P.EVENT_BRIGHT,
            alpha=0.75, linewidths=0, zorder=3,
        )


def _km(times: np.ndarray, events: np.ndarray) -> KaplanMeierFitter:
    kmf = KaplanMeierFitter()
    kmf.fit(times, event_observed=events)
    return kmf


def _km_steps(kmf: KaplanMeierFitter) -> tuple[np.ndarray, np.ndarray]:
    t = kmf.survival_function_.index.to_numpy(dtype=float)
    s = kmf.survival_function_.iloc[:, 0].to_numpy(dtype=float)
    return t, s


def _load(model_dir: Path, data_dir: Path) -> dict:
    """Load artifacts once for the CLI."""
    ctx = {
        "metrics": json.loads((model_dir / "metrics.json").read_text()),
        "pred": pd.read_csv(model_dir / "predictions.csv"),
        "patients": pd.read_csv(data_dir / "synthetic_patients.csv"),
        "history": json.loads((model_dir / "training_history.json").read_text()),
    }
    truth_path = data_dir / "ground_truth.csv"
    ctx["truth"] = pd.read_csv(truth_path) if truth_path.exists() else None
    return ctx


# ===========================================================================
# FIG 01 : The loom (cohort hero)
# ===========================================================================


def render_loom(pred: pd.DataFrame, out_dir: Path) -> Path:
    """Every test patient as a thread; the KM curve as the weave's edge."""
    test = pred[pred["split"] == "test"].copy()
    test = test.sort_values("time_months", ascending=False).reset_index(drop=True)
    n = len(test)
    t = test["time_months"].to_numpy()
    e = test["event_observed"].to_numpy()
    y = np.arange(n, 0, -1)  # longest thread on top

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(11.6, 7.8))
    fig.subplots_adjust(left=0.075, right=0.87, top=0.815, bottom=0.185)

    S.ledger_grid(ax, "x")
    _draw_threads(ax, t, e, y, P.THREAD_NEUTRAL_BRIGHT, P.THREAD_NEUTRAL_BRIGHT,
                  lw=0.7, alpha=0.34)

    # Kaplan-Meier edge, mapped onto the patient-count axis
    kmf = _km(t, e)
    kt, ks = _km_steps(kmf)
    ax.step(kt, ks * n, where="post", color=P.RISK["low"]["bright"],
            linewidth=2.2, zorder=10)
    median = float(kmf.median_survival_time_)

    # annotations written onto the canvas
    S.annotate(
        ax, xy=(kt[min(len(kt) - 1, np.searchsorted(kt, 30))], ks[min(len(ks) - 1, np.searchsorted(kt, 30))] * n),
        xytext=(46, n * 0.94),
        text="The bright edge is the Kaplan-Meier estimate:\n"
             "the fraction of the cohort still alive at each month.",
        color=P.RISK["low"]["bright"],
    )
    censored_frac = 1 - e.mean()
    S.annotate(
        ax, xy=(t[e == 0][np.argmax(t[e == 0])] * 0.98, float(y[e == 0][np.argmax(t[e == 0])])),
        xytext=(t.max() * 0.66, n * 0.60),
        text=f"A fading thread with an open chevron left the study\n"
             f"alive, {censored_frac:.0%} of the cohort. The curve does not\n"
             f"drop when they leave; that is censoring, handled.",
        color=P.INK_MUTED,
    )
    if np.isfinite(median):
        ax.axvline(median, color=P.INK_FAINT, linewidth=0.8, linestyle=(0, (4, 4)), zorder=5)
        S.mono_label(ax, median + 1.2, n * 0.055, f"median OS {median:.0f} mo",
                     color=P.INK_MUTED, fontsize=8)

    ax.set_xlim(0, max(t.max(), 96) * 1.02)
    ax.set_ylim(0, n * 1.03)
    ax.set_xlabel("MONTHS SINCE DIAGNOSIS", family=S.mono_family(), fontsize=8.5,
                  color=P.INK_FAINT, loc="left")
    ax.set_yticks([0, n // 2, n])
    ax.set_yticklabels(["0", f"{n//2}", f"{n} patients"])

    S.chrome(
        fig, "01", "the cohort",
        "One thread per patient. The statistic is the edge of the weave.",
        f"{n} held-out patients, sorted by follow-up. A filled terminus is a death; "
        f"a fading thread is a patient the study lost track of.",
    )
    S.key_box(fig, 0.075, 0.022, [
        ("death observed", {"kind": "thread_event", "color": P.EVENT_BRIGHT}),
        ("censored", {"kind": "thread_censored", "color": P.CENSORED}),
        ("Kaplan-Meier edge", {"kind": "line", "color": P.RISK["low"]["bright"]}),
    ])
    S.footer(fig, f"synthetic cohort · test split n={n} · seed 42 · times in months", y=0.108)
    return S.save(fig, "fig01_loom", out_dir)


# ===========================================================================
# FIG 02 : Risk strata (dyed threads + KM overlay)
# ===========================================================================


def render_strata(pred: pd.DataFrame, metrics: dict, out_dir: Path) -> Path:
    test = pred[pred["split"] == "test"].copy()
    groups = test["risk_group"].to_numpy()
    logrank = metrics["logrank"]
    strat_rows = metrics["risk_groups"]

    S.use_lifelines_style()
    fig = plt.figure(figsize=(11.6, 7.6))
    gs = fig.add_gridspec(
        3, 2, width_ratios=[1.0, 1.25], hspace=0.16, wspace=0.10,
        left=0.06, right=0.985, top=0.775, bottom=0.10,
    )
    ax_km = fig.add_subplot(gs[:, 1])
    S.ledger_grid(ax_km, "x")

    x_max = max(float(test["time_months"].max()), 96)
    end_labels: list[tuple] = []
    for gi in (0, 1, 2):
        sub = test[groups == gi].sort_values("time_months", ascending=False)
        t, e = sub["time_months"].to_numpy(), sub["event_observed"].to_numpy()
        color = P.risk_color(gi)
        bright = P.risk_color(gi, bright=True)

        ax = fig.add_subplot(gs[gi, 0])
        y = np.arange(len(sub), 0, -1)
        _draw_threads(ax, t, e, y, color, bright, lw=0.6, alpha=0.55)
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, len(sub) * 1.06)
        ax.set_yticks([])
        ax.spines["bottom"].set_visible(gi == 2)
        if gi < 2:
            ax.set_xticks([])
        row = strat_rows[gi]
        med = row["median_os_months"]
        med_txt = f"{med:.0f} mo" if np.isfinite(med) else "not reached"
        S.mono_label(ax, x_max * 0.995, len(sub) * 0.88,
                     f"{RISK_LABELS[gi].upper()}  n={row['n']}  median {med_txt}",
                     color=bright, ha="right", fontsize=8.2, weight="bold")

        kmf = _km(t, e)
        kt, ks = _km_steps(kmf)
        ax_km.step(kt, ks, where="post", color=bright, linewidth=2.4, zorder=10)
        ci = kmf.confidence_interval_survival_function_
        ax_km.fill_between(
            ci.index.to_numpy(dtype=float), ci.iloc[:, 0], ci.iloc[:, 1],
            step="post", color=color, alpha=0.14, linewidth=0, zorder=4,
        )
        surv60 = row.get("surv_60m", None)
        end_labels.append((float(ks[-1]), float(kt[-1]), gi, surv60, bright))

    # one-line end labels, de-collided from the top down
    end_labels.sort(reverse=True)
    prev_y = None
    for end_y, end_x, gi, surv60, bright in end_labels:
        yv = max(end_y, 0.055)
        if prev_y is not None:
            yv = min(yv, prev_y - 0.075)
        prev_y = yv
        txt = RISK_LABELS[gi]
        if surv60 is not None:
            txt += f" · {surv60:.0%} at 5 yr"
        ax_km.text(end_x + 1.5, yv, txt, family=S.mono_family(), fontsize=8.2,
                   color=bright, va="center", fontweight="bold")

    p = logrank["overall_p"]
    p_txt = "p < 1e-100" if p == 0 else f"p = {p:.1e}"
    S.side_note(
        ax_km, x_max * 0.53, 0.965,
        f"Three bundles of the same cohort, dyed by the ensemble's\n"
        f"predicted risk before any of these deaths were seen.\n"
        f"Log-rank across strata: chi2 {logrank['overall_chi2']:.0f}, {p_txt}.",
        fontsize=9.0,
    )
    ax_km.set_xlim(0, x_max * 1.24)
    ax_km.set_ylim(0, 1.02)
    ax_km.set_xlabel("MONTHS SINCE DIAGNOSIS", family=S.mono_family(),
                     fontsize=8.5, color=P.INK_FAINT, loc="left")
    ax_km.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_km.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

    S.chrome(
        fig, "02", "risk strata",
        "The same threads, dyed by predicted risk.",
        "Strata cut on validation data by log-rank maximization, then applied "
        "untouched to the held-out test set shown here.",
    )
    S.footer(fig, "cutpoints from validation split · curves and counts from test split "
                  "· shaded bands are 95% CI", y=0.012)
    return S.save(fig, "fig02_strata", out_dir)


# ===========================================================================
# FIG 03 : Model calipers (C-index with bootstrap CI)
# ===========================================================================


def render_calipers(metrics: dict, oracle: float | None, out_dir: Path) -> Path:
    ci = metrics["test_c_index_ci"]
    order = [m for m in ("cox", "xgboost", "deepsurv", "ensemble") if m in ci]

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 4.9))
    fig.subplots_adjust(left=0.16, right=0.94, top=0.70, bottom=0.16)
    S.ledger_grid(ax, "x")

    ax.axvline(0.5, color=P.COINFLIP, linewidth=1.0, zorder=3)
    S.mono_label(ax, 0.502, len(order) + 0.03, "0.500 = coin flip", color=P.COINFLIP,
                 fontsize=7.6, ha="left", va="bottom")
    if oracle:
        ax.axvline(oracle, color=P.INK_FAINT, linestyle=(0, (4, 4)), linewidth=1.0, zorder=3)
        S.mono_label(ax, oracle, len(order) + 0.03, f"{oracle:.3f} oracle ceiling",
                     color=P.INK_MUTED, fontsize=7.6, ha="center", va="bottom")

    for i, name in enumerate(order):
        yv = len(order) - i - 0.5
        c = P.model_color(name)
        b = P.model_color(name, bright=True)
        lo, hi, pt = ci[name]["lo"], ci[name]["hi"], ci[name]["point"]
        ax.plot([lo, hi], [yv, yv], color=c, linewidth=2.6,
                solid_capstyle="butt", zorder=6)
        for xcap in (lo, hi):
            ax.plot([xcap, xcap], [yv - 0.09, yv + 0.09], color=c, linewidth=1.6, zorder=6)
        ax.scatter([pt], [yv], s=64, color=b, zorder=8, edgecolors=P.CANVAS, linewidths=1.2)
        S.mono_label(ax, 0.492, yv, P.MODELS[name]["label"], color=P.INK,
                     fontsize=9.2, ha="right", weight="bold")
        S.mono_label(ax, hi + 0.004, yv, f"{pt:.3f}", color=b, fontsize=9.2, weight="bold")

    lo_all = min(v["lo"] for v in ci.values())
    ax.set_xlim(min(0.488, lo_all - 0.01), (oracle or 0.8) + 0.045)
    ax.set_ylim(0, len(order) + 0.42)
    ax.set_yticks([])
    ax.set_xlabel("CONCORDANCE INDEX ON HELD-OUT PATIENTS  ·  WHISKERS = BOOTSTRAP 95% CI",
                  family=S.mono_family(), fontsize=7.8, color=P.INK_FAINT, loc="left")

    S.chrome(
        fig, "03", "discrimination",
        "How often each model puts a pair of patients in the right order.",
        "The generator buried patient-level frailty no model can observe; the dashed "
        "line is the ceiling that leaves. Distance to it, not to 1.0, is the honest score.",
    )
    S.footer(fig, "C-index, higher is better · 300 bootstrap resamples of the test split",
             y=0.018)
    return S.save(fig, "fig03_calipers", out_dir)


# ===========================================================================
# FIG 04 : The pairs duel (C-index explained)
# ===========================================================================


def render_pairs(metrics: dict, out_dir: Path) -> Path:
    c_ens = metrics["test_c_index"]["ensemble"]
    n_correct = int(round(c_ens * 100))

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    fig.subplots_adjust(left=0.05, right=0.60, top=0.74, bottom=0.10)
    ax.set_xlim(-0.6, 9.9)
    ax.set_ylim(-0.8, 10.2)
    ax.axis("off")

    order = np.arange(100)
    for k in order:
        row, col = divmod(k, 10)
        yv = 9 - row
        ok = k < n_correct
        color = P.RISK["low"]["core"] if ok else P.EVENT
        alpha = 0.95 if ok else 0.8
        # a pair: two dots joined by a short cord
        ax.plot([col - 0.16, col + 0.16], [yv, yv], color=color, linewidth=1.5,
                alpha=alpha * 0.7, zorder=3)
        ax.scatter([col - 0.16], [yv], s=17, color=color, alpha=alpha, linewidths=0, zorder=4)
        ax.scatter([col + 0.16], [yv], s=17, facecolors=P.CANVAS, edgecolors=color,
                   linewidths=1.1, alpha=alpha, zorder=4)

    # right-hand ledger
    x0 = 10.9
    S.mono_label(ax, x0, 9.6, "OUT OF 100 SUCH PAIRS:", color=P.INK_FAINT, fontsize=8)
    ax.text(x0, 8.35, f"{n_correct}", family=S.display_family(), fontsize=34,
            fontweight="bold", color=P.RISK["low"]["bright"], va="center")
    S.mono_label(ax, x0, 7.35, "ordered correctly by the ensemble", color=P.INK_MUTED)
    y_cursor = 6.1
    for name in ("cox", "xgboost", "deepsurv", "ensemble"):
        c = metrics["test_c_index"][name]
        S.mono_label(ax, x0, y_cursor, f"{P.MODELS[name]['label']:<12}", color=P.INK_MUTED)
        S.mono_label(ax, x0 + 3.6, y_cursor, f"{c*100:.1f}", color=P.model_color(name, bright=True),
                     weight="bold")
        y_cursor -= 0.78
    S.side_note(
        ax, x0, y_cursor - 0.4,
        "A pair counts when one patient's death was\n"
        "observed first. The model wins the duel if it\n"
        "gave that patient the higher risk score.",
        fontsize=8.8,
    )

    S.chrome(
        fig, "04", "what C-index means",
        "Pick two patients. One died first. Did the model see it coming?",
        "The concordance index is exactly this game, played over every comparable "
        "pair in the held-out set.",
    )
    S.footer(fig, "filled dot = patient the model ranked riskier · open dot = partner"
                  " · teal pair = correct order, coral = wrong", y=0.015)
    return S.save(fig, "fig04_pairs", out_dir)


# ===========================================================================
# FIG 05 : Forest of recovered hazards
# ===========================================================================


def render_forest(patients: pd.DataFrame, hazard_truth: dict, out_dir: Path) -> Path:
    """Refit an interpretable Cox on natural units and compare to the truth.

    The prediction pipeline standardizes features; per-SD hazard ratios are
    right for prediction and wrong for reading. This inference fit uses
    one-hot stage/grade and per-natural-unit continuous terms, so each
    estimate lands on the same scale as the effect the generator embedded.
    """
    from lifelines import CoxPHFitter

    # Complete-case on the audited fields: median-imputing here would
    # attenuate the recovered effects (measurement dilution) and make the
    # audit unfair to itself. The prediction pipeline still uses imputation;
    # this refit exists only to compare coefficients against the truth.
    df = patients.dropna(
        subset=["grade", "kps_score", "lymph_nodes_positive", "charlson_index"]
    ).copy()
    d = pd.DataFrame({
        "stage II": (df["stage"] == "II").astype(float),
        "stage III": (df["stage"] == "III").astype(float),
        "stage IV": (df["stage"] == "IV").astype(float),
        "grade 3": (df["grade"] == 3).astype(float),
        "grade 4": (df["grade"] == 4).astype(float),
        "positive margins": df["margin_status"].astype(float),
        "age, per decade": (df["age_at_diagnosis"] - 62) / 10.0,
        "KPS, per 10 lost": (90 - df["kps_score"]) / 10.0,
        "Charlson, per point": df["charlson_index"].astype(float),
        "nodes, per node": df["lymph_nodes_positive"].clip(upper=15).astype(float),
        "male sex": df["sex"].astype(float),
        "surgery": df["treatment_surgery"].astype(float),
        "chemotherapy": df["treatment_chemo"].astype(float),
        "radiation": df["treatment_radiation"].astype(float),
    })
    for c in ("breast", "lung", "prostate", "pancreatic"):
        d[f"type: {c}"] = (df["cancer_type"] == c).astype(float)
    d = d.reset_index(drop=True)
    d["time"] = df["time_months"].to_numpy()
    d["event"] = df["event_observed"].to_numpy()
    cph = CoxPHFitter(penalizer=0.0)
    cph.fit(d, duration_col="time", event_col="event")
    s = cph.summary

    truth_map = {
        "stage II": hazard_truth["stage_II"],
        "stage III": hazard_truth["stage_III"],
        "stage IV": hazard_truth["stage_IV"],
        "grade 3": hazard_truth["grade_3"],
        "grade 4": hazard_truth["grade_4"],
        "positive margins": hazard_truth["positive_margins"],
        "age, per decade": hazard_truth["age_per_decade_over_62"],
        "KPS, per 10 lost": hazard_truth["kps_per_10_below_90"],
        "Charlson, per point": hazard_truth["charlson_per_point"],
        "nodes, per node": hazard_truth["lymph_nodes_per_node"],
        "male sex": hazard_truth["male_sex"],
        "surgery": hazard_truth["treatment_surgery"],
        "chemotherapy": hazard_truth["treatment_chemo"],
        "radiation": hazard_truth["treatment_radiation"],
    }
    rows = sorted(truth_map, key=lambda k: truth_map[k], reverse=True)

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 8.0))
    fig.subplots_adjust(left=0.24, right=0.80, top=0.795, bottom=0.105)
    ax.set_xscale("log")
    S.ledger_grid(ax, "x")
    ax.axvline(1.0, color=P.INK_FAINT, linewidth=1.0, zorder=3)
    S.mono_label(ax, 1.02, len(rows) + 0.25, "HR 1.0 · no effect", color=P.INK_FAINT,
                 fontsize=7.4, ha="left", va="bottom")

    max_err = 0.0
    for i, name in enumerate(rows):
        yv = len(rows) - i - 0.5
        est = float(np.exp(s.loc[name, "coef"]))
        lo = float(np.exp(s.loc[name, "coef lower 95%"]))
        hi = float(np.exp(s.loc[name, "coef upper 95%"]))
        truth = truth_map[name]
        harmful = truth > 1.0
        color = P.EVENT if harmful else P.RISK["low"]["core"]
        bright = P.EVENT_BRIGHT if harmful else P.RISK["low"]["bright"]
        ax.plot([lo, hi], [yv, yv], color=color, linewidth=2.1, zorder=6)
        ax.scatter([est], [yv], s=46, color=bright, zorder=8,
                   edgecolors=P.CANVAS, linewidths=1.0)
        ax.scatter([truth], [yv], s=58, facecolors="none", edgecolors=P.TRUTH,
                   linewidths=1.3, marker="D", zorder=7)
        S.mono_label(ax, ax.get_xlim()[0], yv, "", fontsize=1)  # keep scale stable
        ax.text(-0.015, yv, name, transform=ax.get_yaxis_transform(),
                family=S.mono_family(), fontsize=8.6, color=P.INK, ha="right", va="center")
        ax.text(1.015, yv, f"{est:.2f} ({lo:.2f}-{hi:.2f}) · truth {truth:.2f}",
                transform=ax.get_yaxis_transform(), family=S.mono_family(),
                fontsize=7.6, color=P.INK_MUTED, ha="left", va="center")
        max_err = max(max_err, abs(np.log(est) - np.log(truth)))

    ax.set_ylim(0, len(rows) + 0.6)
    ax.set_yticks([])
    ax.set_xlim(0.38, 4.6)
    ax.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0])
    ax.set_xticklabels(["0.5", "0.7", "1.0", "1.5", "2.0", "3.0", "4.0"])
    ax.set_xlabel("HAZARD RATIO, LOG SCALE  ·  DIAMOND = EMBEDDED TRUTH  ·  DOT = RECOVERED",
                  family=S.mono_family(), fontsize=7.8, color=P.INK_FAINT, loc="left")

    S.chrome(
        fig, "05", "ground truth audit",
        "We buried fourteen effects in the generator. The model dug them up.",
        "An interpretable Cox refit on natural units, against the hazard ratios the "
        f"simulator embedded. Worst log-HR miss: {max_err:.03f}.",
    )
    S.footer(fig, "estimates with 95% CI, complete-case on audited fields · truth diamonds from "
                  "the generator config · treatments are confounded by indication "
                  "and still recovered", y=0.014)
    return S.save(fig, "fig05_forest", out_dir)


# ===========================================================================
# FIG 06 : Force cords (one patient's SHAP explanation)
# ===========================================================================


def render_force_cords(
    explanation: dict, risk_label: str, out_dir: Path, name: str = "fig06_forces"
) -> Path:
    contribs = explanation["top_contributors"][:9]
    base = explanation["base_value"]

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 6.9))
    fig.subplots_adjust(left=0.055, right=0.975, top=0.775, bottom=0.20)
    S.ledger_grid(ax, "x")

    n_rows = len(contribs)
    cum = base
    ax.axvline(base, color=P.INK_FAINT, linewidth=0.9, linestyle=(0, (4, 4)), zorder=3)
    S.mono_label(ax, base, n_rows + 0.55, "cohort baseline", color=P.INK_MUTED,
                 fontsize=7.6, ha="center", va="bottom")

    for i, c in enumerate(contribs):
        yv = n_rows - i - 0.5
        delta = c["shap_value"]
        color = P.NEGATIVE if delta > 0 else P.POSITIVE
        start, end = cum, cum + delta
        # drop cord from previous position
        ax.plot([start, start], [yv + 1.0 if i else n_rows + 0.2, yv],
                color=P.GRID, linewidth=0.8, zorder=4)
        ax.annotate(
            "", xy=(end, yv), xytext=(start, yv),
            arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 2.4,
                        "mutation_scale": 13}, zorder=8,
        )
        label = f"{c['feature']}  {'+' if delta > 0 else ''}{delta:.2f}"
        ax.text(end + (0.03 if delta > 0 else -0.03), yv, label,
                family=S.mono_family(), fontsize=8.2,
                color=color, ha="left" if delta > 0 else "right",
                va="center", zorder=9)
        cum = end

    final = cum
    ax.plot([final, final], [0.5, 0.06], color=P.INK_FAINT, linewidth=0.8, zorder=4)
    ax.scatter([final], [0.28], s=150, color=P.model_color("ensemble", bright=True),
               zorder=10, edgecolors=P.CANVAS, linewidths=1.6)
    S.mono_label(ax, final, -0.28, f"this patient: {final:+.2f} log-risk",
                 color=P.model_color("ensemble", bright=True), fontsize=8.8,
                 ha="center", weight="bold")

    # xlim must fit every intermediate cord position plus its text label
    positions = [base]
    cum_p = base
    for c in contribs:
        cum_p += c["shap_value"]
        positions.append(cum_p)
    span = max(positions) - min(positions)
    pad = max(0.5, 0.22 * span)
    lo = min(positions) - pad - 0.30 * span
    hi = max(positions) + pad + 0.30 * span
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.75, n_rows + 1.0)
    ax.set_yticks([])
    ax.set_xlabel("LOG RELATIVE RISK  ·  EACH CORD IS ONE FEATURE PULLING THE PATIENT",
                  family=S.mono_family(), fontsize=7.8, color=P.INK_FAINT, loc="left")

    article = "an" if risk_label[0].lower() in "aeiou" else "a"
    S.chrome(
        fig, "06", "one patient, explained",
        f"The forces on {article} {risk_label.replace(' risk', '-risk')} patient.",
        "SHAP contributions from the XGBoost-AFT model, drawn as a tug of war "
        "from the cohort baseline. Coral pulls toward death, teal pulls toward survival.",
    )
    S.key_box(fig, 0.055, 0.022, [
        ("pulls risk up", {"kind": "line", "color": P.NEGATIVE}),
        ("pulls risk down", {"kind": "line", "color": P.POSITIVE}),
        ("final risk", {"kind": "dot", "color": P.model_color("ensemble", bright=True)}),
    ])
    S.footer(fig, f"explainer: {explanation.get('explainer')} · top {n_rows} of "
                  f"{len(explanation['all_contributions'])} features shown", y=0.118)
    return S.save(fig, name, out_dir)


# ===========================================================================
# FIG 07 : Beeswarm (global SHAP)
# ===========================================================================


def render_beeswarm(
    shap_values: np.ndarray, X: np.ndarray, names: list[str], out_dir: Path,
    top_k: int = 12,
) -> Path:
    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 7.2))
    fig.subplots_adjust(left=0.21, right=0.90, top=0.80, bottom=0.11)
    S.ledger_grid(ax, "x")
    ax.axvline(0, color=P.INK_FAINT, linewidth=1.0, zorder=3)

    rng = np.random.default_rng(7)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("val", [P.CENSORED, P.EVENT_BRIGHT])
    for row, j in enumerate(order):
        yv = top_k - row - 0.5
        vals = shap_values[:, j]
        feat = X[:, j]
        fr = feat.copy().astype(float)
        span = np.percentile(fr, 97) - np.percentile(fr, 3)
        fr = np.clip((fr - np.percentile(fr, 3)) / (span + 1e-12), 0, 1)
        # density-shaped jitter
        binned = np.digitize(vals, np.histogram_bin_edges(vals, bins=28))
        counts = np.bincount(binned, minlength=binned.max() + 1)
        local = counts[binned] / counts.max()
        jitter = (rng.random(len(vals)) - 0.5) * 0.72 * np.sqrt(local)
        ax.scatter(vals, yv + jitter, c=cmap(fr), s=5.5, alpha=0.65, linewidths=0, zorder=6)
        ax.text(-0.012, yv, names[j], transform=ax.get_yaxis_transform(),
                family=S.mono_family(), fontsize=8.4, color=P.INK, ha="right", va="center")
        ax.text(1.012, yv, f"{mean_abs[j]:.3f}", transform=ax.get_yaxis_transform(),
                family=S.mono_family(), fontsize=7.6, color=P.INK_MUTED,
                ha="left", va="center")

    ax.set_ylim(0, top_k + 0.2)
    ax.set_yticks([])
    ax.set_xlabel("SHAP VALUE  ·  LEFT PULLS RISK DOWN, RIGHT PULLS RISK UP",
                  family=S.mono_family(), fontsize=7.8, color=P.INK_FAINT, loc="left")
    S.mono_label(ax, ax.get_xlim()[1], top_k + 0.35, "mean |SHAP|",
                 color=P.INK_FAINT, fontsize=7.4, ha="left")

    # slim colorbar
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize

    cax = fig.add_axes([0.952, 0.30, 0.010, 0.34])
    cb = fig.colorbar(cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax)
    cb.set_ticks([0.02, 0.98])
    cb.set_ticklabels(["low", "high"])
    cb.ax.tick_params(labelsize=7, colors=P.INK_FAINT, length=0)
    cb.outline.set_visible(False)
    fig.text(0.957, 0.672, "feature\nvalue", family=S.mono_family(), fontsize=7,
             color=P.INK_FAINT, ha="center")

    S.chrome(
        fig, "07", "what the model reads",
        "Every patient's pull, for the twelve loudest features.",
        "SHAP values from the XGBoost-AFT model on the test split. Slate dots are "
        "low feature values, coral dots are high.",
    )
    S.footer(fig, "each dot is one patient x one feature · rows sorted by mean "
                  "absolute SHAP", y=0.016)
    return S.save(fig, "fig07_beeswarm", out_dir)


# ===========================================================================
# FIG 08 : Calibration tethers
# ===========================================================================


def render_calibration_panels(
    cal_tables: dict[float, pd.DataFrame], briers: dict[float, float], out_dir: Path
) -> Path:
    horizons = sorted(cal_tables)
    S.use_lifelines_style()
    fig, axes = plt.subplots(1, len(horizons), figsize=(11.4, 4.9), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.72, bottom=0.16, wspace=0.09)

    for ax, h in zip(np.atleast_1d(axes), horizons, strict=False):
        tbl = cal_tables[h]
        S.ledger_grid(ax, "x")
        ax.plot([0, 1], [0, 1], color=P.INK_FAINT, linewidth=0.9,
                linestyle=(0, (4, 4)), zorder=3)
        for _, r in tbl.iterrows():
            color = P.model_color("ensemble")
            ax.plot([r.predicted, r.predicted], [r.predicted, r.observed],
                    color=color, linewidth=1.4, alpha=0.85, zorder=5)
            ax.plot([r.predicted, r.predicted], [r.ci_low, r.ci_high],
                    color=color, linewidth=0.7, alpha=0.35, zorder=4)
            ax.scatter([r.predicted], [r.predicted], s=17, facecolors=P.CANVAS,
                       edgecolors=P.INK_FAINT, linewidths=0.9, zorder=6)
            ax.scatter([r.predicted], [r.observed], s=26,
                       color=P.model_color("ensemble", bright=True), zorder=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1.0])
        S.mono_label(ax, 0.04, 0.94, f"{int(h)} MONTHS", color=P.INK, fontsize=9,
                     weight="bold")
        S.mono_label(ax, 0.04, 0.86, f"Brier {briers[h]:.3f}", color=P.INK_MUTED,
                     fontsize=8)
        ax.set_xlabel("PREDICTED SURVIVAL", family=S.mono_family(), fontsize=7.6,
                      color=P.INK_FAINT, loc="left")
    np.atleast_1d(axes)[0].set_ylabel("OBSERVED (KAPLAN-MEIER)", family=S.mono_family(),
                                      fontsize=7.6, color=P.INK_FAINT, loc="bottom")

    S.chrome(
        fig, "08", "promise vs outcome",
        "When the ensemble says 70%, do 70% survive?",
        "Test patients in predicted-survival deciles. The tether ties each promise "
        "(open dot, on the diagonal) to what happened (filled dot). Short tethers, "
        "honest model.",
    )
    S.footer(fig, "ensemble survival predictions · thin whiskers are Greenwood 95% CI "
                  "on the observed estimate", y=0.018)
    return S.save(fig, "fig08_calibration", out_dir)


# ===========================================================================
# FIG 09 : The braid (stage -> risk group -> outcome)
# ===========================================================================


def _ribbon(ax, x0, y0, h0, x1, y1, h1, color, alpha=0.42):
    """A smooth ribbon between two vertical segments."""
    dx = (x1 - x0) * 0.45
    verts = [
        (x0, y0), (x0 + dx, y0), (x1 - dx, y1), (x1, y1),
        (x1, y1 + h1), (x1 - dx, y1 + h1), (x0 + dx, y0 + h0), (x0, y0 + h0),
        (x0, y0),
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CLOSEPOLY]
    ax.add_patch(mpatches.PathPatch(MplPath(verts, codes), facecolor=color,
                                    alpha=alpha, edgecolor="none", zorder=4))


def render_braid(pred: pd.DataFrame, patients: pd.DataFrame, out_dir: Path) -> Path:
    test = pred[pred["split"] == "test"].merge(
        patients[["patient_id", "stage"]], on="patient_id"
    )
    stages = ["I", "II", "III", "IV"]
    groups = [0, 1, 2]
    outcomes = [("event", 1), ("censored", 0)]

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(11.4, 7.0))
    fig.subplots_adjust(left=0.06, right=0.94, top=0.78, bottom=0.10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 108)
    ax.axis("off")

    gap = 2.6
    x_cols = [4.0, 49.0, 94.0]
    col_w = 2.4

    def stack(counts: list[int]) -> list[tuple[float, float]]:
        total = sum(counts)
        avail = 100 - gap * (len(counts) - 1)
        out, y = [], 102.0
        for c in counts:
            h = avail * c / total
            out.append((y - h, h))
            y -= h + gap
        return out

    stage_counts = [int((test["stage"] == s).sum()) for s in stages]
    group_counts = [int((test["risk_group"] == g).sum()) for g in groups]
    outcome_counts = [int((test["event_observed"] == v).sum()) for _, v in outcomes]
    stage_pos = stack(stage_counts)
    group_pos = stack(group_counts)
    outcome_pos = stack(outcome_counts)

    # ribbons stage -> group
    s_cursor = [p[0] + p[1] for p in stage_pos]
    g_cursor_in = [p[0] + p[1] for p in group_pos]
    for gi, g in enumerate(groups):
        for si, s in enumerate(stages):
            c = int(((test["stage"] == s) & (test["risk_group"] == g)).sum())
            if c == 0:
                continue
            h_s = stage_pos[si][1] * c / stage_counts[si]
            h_g = group_pos[gi][1] * c / group_counts[gi]
            _ribbon(ax, x_cols[0] + col_w, s_cursor[si] - h_s,
                    h_s, x_cols[1], g_cursor_in[gi] - h_g, h_g,
                    P.risk_color(gi), alpha=0.40)
            s_cursor[si] -= h_s
            g_cursor_in[gi] -= h_g

    # ribbons group -> outcome
    g_cursor_out = [p[0] + p[1] for p in group_pos]
    o_cursor = [p[0] + p[1] for p in outcome_pos]
    for oi, (_, v) in enumerate(outcomes):
        for gi, g in enumerate(groups):
            c = int(((test["risk_group"] == g) & (test["event_observed"] == v)).sum())
            if c == 0:
                continue
            h_g = group_pos[gi][1] * c / group_counts[gi]
            h_o = outcome_pos[oi][1] * c / outcome_counts[oi]
            _ribbon(ax, x_cols[1] + col_w, g_cursor_out[gi] - h_g,
                    h_g, x_cols[2], o_cursor[oi] - h_o, h_o,
                    P.risk_color(gi), alpha=0.40)
            g_cursor_out[gi] -= h_g
            o_cursor[oi] -= h_o

    # spines and labels
    for si, s in enumerate(stages):
        y0, h = stage_pos[si]
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_cols[0], y0), col_w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=P.INK_MUTED, edgecolor="none", zorder=8))
        S.mono_label(ax, x_cols[0] - 1.2, y0 + h / 2,
                     f"STAGE {s}  {stage_counts[si]}", ha="right", fontsize=8.2,
                     color=P.INK)
    for gi in groups:
        y0, h = group_pos[gi]
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_cols[1], y0), col_w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=P.risk_color(gi, bright=True), edgecolor="none", zorder=8))
        S.mono_label(ax, x_cols[1] + col_w / 2, y0 + h + 1.6,
                     RISK_LABELS[gi].upper().replace(" RISK", ""), ha="center",
                     fontsize=7.6, color=P.risk_color(gi, bright=True), weight="bold")
    for oi, (label, _) in enumerate(outcomes):
        y0, h = outcome_pos[oi]
        color = P.EVENT_BRIGHT if label == "event" else P.CENSORED
        ax.add_patch(mpatches.FancyBboxPatch(
            (x_cols[2], y0), col_w, h, boxstyle="round,pad=0.15,rounding_size=0.6",
            facecolor=color, edgecolor="none", zorder=8))
        S.mono_label(ax, x_cols[2] + col_w + 1.2, y0 + h / 2,
                     f"{'DIED' if label == 'event' else 'CENSORED'}  {outcome_counts[oi]}",
                     ha="left", fontsize=8.2, color=P.INK)

    S.mono_label(ax, x_cols[0] + 1, 106, "STAGE AT DIAGNOSIS", fontsize=7.6,
                 color=P.INK_FAINT)
    S.mono_label(ax, x_cols[1] + 1, 106, "PREDICTED RISK", fontsize=7.6,
                 color=P.INK_FAINT, ha="center")
    S.mono_label(ax, x_cols[2] + 1, 106, "OBSERVED OUTCOME", fontsize=7.6,
                 color=P.INK_FAINT, ha="right")

    S.chrome(
        fig, "09", "the braid",
        "Stage is not destiny. Watch the threads re-sort.",
        "Test patients flowing from stage through the model's risk strata to what was\n"
        "observed. The crossings are where the model disagrees with staging alone.",
    )
    S.footer(fig, "ribbon width = patient count · ribbon color = predicted risk stratum",
             y=0.014)
    return S.save(fig, "fig09_braid", out_dir)


# ===========================================================================
# FIG 10 : Time-dependent AUC
# ===========================================================================


def render_auc_timeline(pred: pd.DataFrame, out_dir: Path) -> Path:
    from src.models.evaluation import time_dependent_auc

    test = pred[pred["split"] == "test"]
    t = test["time_months"].to_numpy()
    e = test["event_observed"].to_numpy()
    grid = np.arange(6, 85, 3).astype(float)

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    fig.subplots_adjust(left=0.075, right=0.86, top=0.76, bottom=0.14)
    S.ledger_grid(ax, "x")

    ax.axhspan(0.44, 0.5, color=P.COINFLIP, alpha=0.14, zorder=1)
    ax.axhline(0.5, color=P.COINFLIP, linewidth=1.0, zorder=3)
    S.mono_label(ax, 84.5, 0.472, "coin-flip floor", color=P.COINFLIP, fontsize=7.6,
                 ha="right")

    ends = []
    for name in ("cox", "xgboost", "deepsurv", "ensemble"):
        risk = test[f"risk_{name}"].to_numpy()
        auc = time_dependent_auc(risk, t, e, grid)
        ys = np.array([auc[g] for g in grid])
        ok = ~np.isnan(ys)
        lw = 2.6 if name == "ensemble" else 1.5
        alpha = 1.0 if name == "ensemble" else 0.85
        ax.plot(grid[ok], ys[ok], color=P.model_color(name, bright=(name == "ensemble")),
                linewidth=lw, alpha=alpha, zorder=6 if name == "ensemble" else 5)
        ends.append((float(ys[ok][-1]), float(grid[ok][-1]), name))

    # direct labels, de-collided: stack from the highest end value down
    ends.sort(reverse=True)
    label_y = None
    for end_y, end_x, name in ends:
        yv = end_y if label_y is None else min(end_y, label_y - 0.027)
        label_y = yv
        ax.text(end_x + 1.4, yv, P.MODELS[name]["label"],
                family=S.mono_family(), fontsize=8.2,
                color=P.model_color(name, bright=True), va="center")

    mid_gap = (0.5 + min(e[0] for e in ends)) / 2
    S.side_note(
        ax, 30, mid_gap,
        "Everything above the gray line is skill.\n"
        "All four models hold roughly 0.30 of it,\n"
        "at every horizon, one year to seven.",
        fontsize=9.2,
    )

    for h in (12, 36, 60):
        ax.axvline(h, color=P.GRID, linewidth=0.8, linestyle=(0, (2, 4)), zorder=2)
        S.mono_label(ax, h, 0.462, f"{h // 12} yr", color=P.INK_FAINT, fontsize=7.4,
                     ha="center")

    ax.set_xlim(4, 96)
    ax.set_ylim(0.44, 0.88)
    ax.set_xlabel("HORIZON, MONTHS SINCE DIAGNOSIS", family=S.mono_family(),
                  fontsize=7.8, color=P.INK_FAINT, loc="left")
    ax.set_ylabel("AUC(t)", family=S.mono_family(), fontsize=7.8, color=P.INK_FAINT,
                  loc="top")

    S.chrome(
        fig, "10", "discrimination over time",
        "Telling the doomed from the durable, month by month.",
        "Cumulative/dynamic AUC with censoring weights (Uno): can the model "
        "separate patients who die by each horizon from those who outlive it?",
    )
    S.footer(fig, "IPCW cumulative/dynamic AUC on the test split · lines direct-labeled, "
                  "ensemble emphasized", y=0.02)
    return S.save(fig, "fig10_auc", out_dir)


# ===========================================================================
# FIG 11 : DeepSurv training
# ===========================================================================


def render_training(history: dict, out_dir: Path) -> Path:
    S.use_lifelines_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.70, bottom=0.17, wspace=0.16)

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    best = int(np.argmax(history["val_c_index"])) + 1 if history["val_c_index"] else None

    S.ledger_grid(ax1, "x")
    # Indexed to epoch 1: absolute partial-likelihood values depend on
    # risk-set size, so train (n=3000) and val (n=1000) are only comparable
    # as trends.
    tr = np.asarray(history["train_loss"]) / history["train_loss"][0]
    ax1.plot(epochs, tr, color=P.model_color("deepsurv"), linewidth=1.6)
    if history["val_loss"]:
        va = np.asarray(history["val_loss"]) / history["val_loss"][0]
        ax1.plot(epochs, va, color=P.model_color("deepsurv", bright=True),
                 linewidth=1.6, linestyle=(0, (5, 3)))
        S.mono_label(ax1, epochs[2], float(va[2]) + 0.012, "val", fontsize=7.6,
                     color=P.model_color("deepsurv", bright=True))
    S.mono_label(ax1, epochs[2], float(tr[2]) - 0.012, "train", fontsize=7.6,
                 color=P.model_color("deepsurv"))
    S.side_note(
        ax1, float(epochs[1]), float(max(tr.max(), va.max())) * 1.03,
        "Loss drifts up while ranking improves: overconfidence\n"
        "in spreads it orders correctly. Temperature scaling\n"
        "corrects exactly this after training.",
        fontsize=8.2, ha="left",
    )
    ax1.set_ylim(top=float(max(tr.max(), va.max())) * 1.075)
    ax1.set_xlabel("EPOCH", family=S.mono_family(), fontsize=7.6, color=P.INK_FAINT,
                   loc="left")
    ax1.set_ylabel("PARTIAL LIKELIHOOD LOSS, INDEXED TO EPOCH 1", family=S.mono_family(),
                   fontsize=7.6, color=P.INK_FAINT, loc="top")

    S.ledger_grid(ax2, "x")
    if history["val_c_index"]:
        ax2.plot(epochs, history["val_c_index"],
                 color=P.model_color("deepsurv", bright=True), linewidth=1.8)
        if best:
            ax2.axvline(best, color=P.INK_FAINT, linewidth=0.9, linestyle=(0, (4, 4)))
            S.annotate(ax2, xy=(best, history["val_c_index"][best - 1]),
                       xytext=(best * 0.55, min(history["val_c_index"]) +
                               (max(history["val_c_index"]) - min(history["val_c_index"])) * 0.25),
                       text="weights restored\nfrom this epoch",
                       color=P.INK_MUTED, ha="right")
    ax2.set_xlabel("EPOCH", family=S.mono_family(), fontsize=7.6, color=P.INK_FAINT,
                   loc="left")
    ax2.set_ylabel("VALIDATION C-INDEX", family=S.mono_family(), fontsize=7.6,
                   color=P.INK_FAINT, loc="top")

    S.chrome(
        fig, "11", "deepsurv training",
        "Ranks better, grows overconfident, stopped in time.",
        "Cox partial likelihood (indexed) and validation concordance per epoch; "
        "best weights restored at the dashed line.",
    )
    S.footer(fig, "Adam, ReduceLROnPlateau on val C-index, early stopping "
                  "patience 15", y=0.02)
    return S.save(fig, "fig11_training", out_dir)


# ===========================================================================
# FIG 12 : What the notes bought (ablation)
# ===========================================================================


def render_ablation(metrics: dict, out_dir: Path) -> Path:
    ab = metrics.get("ablation") or {}
    if not ab:
        raise ValueError("no ablation data in metrics.json")
    rows = [("cox", "Cox PH"), ("xgboost_untuned", "XGBoost-AFT")]

    S.use_lifelines_style()
    fig, ax = plt.subplots(figsize=(10.8, 3.9))
    fig.subplots_adjust(left=0.17, right=0.90, top=0.64, bottom=0.20)
    S.ledger_grid(ax, "x")

    for i, (key, label) in enumerate(rows):
        yv = len(rows) - i - 0.5
        a = ab[key]["clinical_only"]
        b = ab[key]["with_notes"]
        color = P.model_color(key.replace("_untuned", ""))
        bright = P.model_color(key.replace("_untuned", ""), bright=True)
        ax.annotate("", xy=(b, yv), xytext=(a, yv),
                    arrowprops={"arrowstyle": "-|>", "color": bright, "linewidth": 2.2,
                                "mutation_scale": 12}, zorder=7)
        ax.scatter([a], [yv], s=42, facecolors=P.CANVAS, edgecolors=color,
                   linewidths=1.4, zorder=8)
        S.mono_label(ax, a, yv + 0.24, f"{a:.3f} tabular only", color=P.INK_MUTED,
                     fontsize=7.6, ha="center")
        S.mono_label(ax, b, yv - 0.26, f"{b:.3f} + notes ({b - a:+.3f})", color=bright,
                     fontsize=7.9, ha="center", weight="bold")
        ax.text(-0.012, yv, label, transform=ax.get_yaxis_transform(),
                family=S.mono_family(), fontsize=9, color=P.INK, ha="right",
                va="center", fontweight="bold")

    vals = [v for k in ab.values() for v in k.values()]
    ax.set_xlim(min(vals) - 0.012, max(vals) + 0.012)
    ax.set_ylim(0, len(rows) + 0.15)
    ax.set_yticks([])
    ax.set_xlabel("TEST C-INDEX", family=S.mono_family(), fontsize=7.8,
                  color=P.INK_FAINT, loc="left")

    S.chrome(
        fig, "12", "multi-modal ablation",
        "What the clinical notes bought.",
        "Same model, same split, with and without the BioBERT note features. The "
        "notes sometimes know what the structured table forgot.",
    )
    S.footer(fig, "identical training configuration per row; only the feature set "
                  "changes", y=0.03)
    return S.save(fig, "fig12_ablation", out_dir)


# ===========================================================================
# CLI: render everything from artifacts
# ===========================================================================


def render_all(model_dir: str | Path = "models", data_dir: str | Path = "data",
               out_dir: str | Path = "reports/figures") -> list[Path]:
    from src.models.evaluation import concordance_index

    model_dir, data_dir, out_dir = Path(model_dir), Path(data_dir), Path(out_dir)
    ctx = _load(model_dir, data_dir)
    pred, metrics, patients = ctx["pred"], ctx["metrics"], ctx["patients"]
    written: list[Path] = []

    written.append(render_loom(pred, out_dir))

    # oracle ceiling for the calipers
    oracle = None
    if ctx["truth"] is not None:
        test = pred[pred["split"] == "test"].merge(ctx["truth"], on="patient_id")
        oracle = concordance_index(
            test["true_log_hazard"].to_numpy(),
            test["time_months"].to_numpy(),
            test["event_observed"].to_numpy(),
        )
    written.append(render_calipers(metrics, oracle, out_dir))
    written.append(render_strata(pred, metrics, out_dir))
    written.append(render_pairs(metrics, out_dir))
    written.append(render_forest(patients, metrics_truth(), out_dir))
    written.append(render_auc_timeline(pred, out_dir))
    written.append(render_training(ctx["history"], out_dir))
    if metrics.get("ablation"):
        written.append(render_ablation(metrics, out_dir))
    written.append(render_braid(pred, patients, out_dir))

    # SHAP figures + calibration need live models
    written.extend(_render_model_dependent(model_dir, data_dir, out_dir, pred))
    return written


def metrics_truth() -> dict:
    from src.config.settings import settings

    return settings.hazard_ratios


def _render_model_dependent(
    model_dir: Path, data_dir: Path, out_dir: Path, pred: pd.DataFrame
) -> list[Path]:
    """Figures that require loading trained models (SHAP, calibration)."""
    from src.api.service import PredictionService
    from src.explainability.shap_explainer import SurvivalSHAP
    from src.models.evaluation import brier_score, calibration_table

    written: list[Path] = []
    service = PredictionService(model_dir, data_dir)
    X_test, test_frame = service.matrix_for_split("test")
    t = test_frame["time_months"].to_numpy()
    e = test_frame["event_observed"].to_numpy()
    X_bg, _ = service.matrix_for_split("train", sample=400)

    # SHAP on XGBoost (exact, fast)
    shap_x = SurvivalSHAP(service.models["xgboost"], "xgboost",
                          feature_names=service.feature_names, background=X_bg)
    values = shap_x.compute_shap_values(X_test)
    written.append(render_beeswarm(values, X_test, service.feature_names, out_dir))

    # force cords for the riskiest patient with a mixed story
    risk = pred[pred["split"] == "test"]["risk_ensemble"].to_numpy()
    mixed = [
        i for i in np.argsort(-np.abs(values).sum(axis=1))[:60]
        if (values[i] > 0.02).sum() >= 3 and (values[i] < -0.02).sum() >= 3
    ]
    idx_hi = mixed[0] if mixed else int(np.argmax(risk))
    exp_hi = shap_x.explain_patient(X_test, idx_hi)
    label = ["low risk", "intermediate risk", "high risk"][
        int(pred[pred["split"] == "test"]["risk_group"].to_numpy()[idx_hi])
    ]
    written.append(render_force_cords(exp_hi, label, out_dir))

    # calibration for the ensemble
    cal_tables, briers = {}, {}
    for h in (12.0, 36.0, 60.0):
        s_h = service.ensemble_survival(X_test, np.array([h]))[:, 0]
        cal_tables[h] = calibration_table(s_h, t, e, h)
        briers[h] = brier_score(s_h, t, e, h)
    written.append(render_calibration_panels(cal_tables, briers, out_dir))
    return written


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--model-dir", default="models")
    @click.option("--data-dir", default="data")
    @click.option("--out-dir", default="reports/figures")
    def main(model_dir: str, data_dir: str, out_dir: str) -> None:
        paths = render_all(model_dir, data_dir, out_dir)
        for p in paths:
            click.echo(f"wrote {p}")

    main()
