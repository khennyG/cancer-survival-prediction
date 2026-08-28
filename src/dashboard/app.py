"""Streamlit dashboard: six views over the trained survival pipeline.

Views: Cohort, Models, Risk strata, Patient, Features, Data quality.
Everything renders in the Lifelines visual system (docs/DESIGN.md): patients
are threads, statistics are edges of the weave, and every number on screen
comes from pipeline artifacts, not hand-typed values.

Run:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from lifelines import KaplanMeierFitter
from lifelines.utils import median_survival_times

from src.config.settings import settings
from src.dashboard import theme as T
from src.viz import palette as P

st.set_page_config(
    page_title="Lifelines: Cancer Survival Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(T.CSS, unsafe_allow_html=True)

MODEL_DIR = Path(settings.model_dir)
DATA_DIR = Path(settings.data_dir)
RISK_NAMES = ["Low", "Intermediate", "High"]


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------


@st.cache_data
def load_static():
    patients = pd.read_csv(DATA_DIR / "synthetic_patients.csv")
    pred = pd.read_csv(MODEL_DIR / "predictions.csv")
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text())
    history = json.loads((MODEL_DIR / "training_history.json").read_text())
    return patients, pred, metrics, history


@st.cache_resource
def load_service():
    from src.api.service import PredictionService

    return PredictionService(MODEL_DIR, DATA_DIR)


def km_fit(t: np.ndarray, e: np.ndarray) -> KaplanMeierFitter:
    kmf = KaplanMeierFitter()
    kmf.fit(t, event_observed=e)
    return kmf


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def km_trace(kmf, color: str, name: str, ci: bool = True) -> list[go.Scatter]:
    sf = kmf.survival_function_
    x = sf.index.to_numpy(dtype=float)
    y = sf.iloc[:, 0].to_numpy()
    traces = []
    if ci:
        band = kmf.confidence_interval_survival_function_
        traces.append(go.Scatter(
            x=np.concatenate([band.index, band.index[::-1]]),
            y=np.concatenate([band.iloc[:, 1], band.iloc[:, 0][::-1]]),
            fill="toself", fillcolor=_rgba(color, 0.13),
            line={"width": 0}, hoverinfo="skip", showlegend=False,
        ))
    traces.append(go.Scatter(
        x=x, y=y, mode="lines", name=name,
        line={"color": color, "width": 2.6, "shape": "hv"},
        hovertemplate="month %{x:.0f} · %{y:.0%} alive<extra>" + name + "</extra>",
    ))
    return traces


def plotly_style(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(**T.plotly_template(), height=height)
    return fig


# ---------------------------------------------------------------------------
# Guard: artifacts must exist
# ---------------------------------------------------------------------------

if not (MODEL_DIR / "metrics.json").exists():
    st.markdown(T.header("00", "not ready", "No trained models found."), unsafe_allow_html=True)
    st.markdown("Run the pipeline first: `make data && make train`")
    st.stop()

patients, pred, metrics, history = load_static()
test = pred[pred["split"] == "test"].merge(
    patients.drop(columns=["time_months", "event_observed"]), on="patient_id"
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.markdown(
    f'<div style="font-family:Fraunces,Georgia,serif;font-size:1.5rem;font-weight:900;'
    f'color:{P.INK};line-height:1.1;margin-bottom:0.2rem">Lifelines</div>'
    f'<div style="font-size:0.66rem;letter-spacing:0.22em;color:{P.INK_FAINT};'
    f'margin-bottom:1rem">CANCER SURVIVAL PREDICTION</div>',
    unsafe_allow_html=True,
)
view = st.sidebar.radio(
    "View",
    ["Cohort", "Models", "Risk strata", "Patient", "Features", "Data quality"],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    f'<div style="font-size:0.66rem;color:{P.INK_FAINT}">'
    f'pipeline {metrics["version"]}<br>'
    f'{metrics["n_patients"]} patients · {metrics["n_features"]} features<br>'
    f'NLP: {metrics["nlp"].get("backend", "off")}<br>'
    f'ensemble C-index {metrics["test_c_index"]["ensemble"]:.3f}</div>',
    unsafe_allow_html=True,
)


# ===========================================================================
# VIEW: Cohort
# ===========================================================================

if view == "Cohort":
    st.markdown(T.header(
        "01", "the cohort",
        "One thread per patient. The statistic is the edge of the weave.",
        "Filter the cohort; the loom, the Kaplan-Meier estimate, and the numbers "
        "recompute together.",
    ), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        f_type = st.multiselect("Cancer type", sorted(patients["cancer_type"].unique()))
    with c2:
        f_stage = st.multiselect("Stage", ["I", "II", "III", "IV"])
    with c3:
        f_tx = st.multiselect("Treatment", ["surgery", "chemo", "radiation"])

    cohort = patients.copy()
    if f_type:
        cohort = cohort[cohort["cancer_type"].isin(f_type)]
    if f_stage:
        cohort = cohort[cohort["stage"].isin(f_stage)]
    for tx in f_tx:
        cohort = cohort[cohort[f"treatment_{tx}"] == 1]

    if len(cohort) < 10:
        st.warning("Fewer than 10 patients match; loosen the filters.")
        st.stop()

    t = cohort["time_months"].to_numpy()
    e = cohort["event_observed"].to_numpy()
    kmf = km_fit(t, e)
    med = kmf.median_survival_time_
    med_ci = median_survival_times(kmf.confidence_interval_)
    med_lo, med_hi = float(med_ci.iloc[0, 0]), float(med_ci.iloc[0, 1])
    s60 = float(kmf.survival_function_at_times(60).iloc[0])

    st.markdown(T.chips([
        ("patients", f"{len(cohort):,}", f"{e.sum():,.0f} deaths observed"),
        ("censoring", f"{1 - e.mean():.0%}", "left the study alive"),
        ("median OS", "not reached" if not np.isfinite(med) else f"{med:.0f} mo",
         "" if not np.isfinite(med) else f"95% CI {med_lo:.0f} to {med_hi:.0f}"),
        ("5-year survival", f"{s60:.0%}", "Kaplan-Meier at 60 months"),
    ]), unsafe_allow_html=True)

    sf = kmf.survival_function_
    st.components.v1.html(
        T.loom_svg(
            t, e,
            sf.index.to_numpy(dtype=float), sf.iloc[:, 0].to_numpy(),
        ),
        height=480,
    )
    st.caption(
        "Threads sorted by follow-up length. The bright edge is the Kaplan-Meier "
        "estimate; it drops only at deaths, never when a thread merely fades out."
    )

# ===========================================================================
# VIEW: Models
# ===========================================================================

elif view == "Models":
    st.markdown(T.header(
        "03", "model comparison",
        "Four models, one ruler.",
        "Concordance with bootstrap uncertainty, discrimination over time, "
        "calibration error, and the DeepSurv training record.",
    ), unsafe_allow_html=True)

    ci = metrics["test_c_index_ci"]
    weights = metrics["ensemble_weights"]
    st.markdown(T.chips([
        (P.MODELS[m]["label"], f"{ci[m]['point']:.3f}",
         f"CI {ci[m]['lo']:.3f}-{ci[m]['hi']:.3f} · weight {weights.get(m, '-')}"
         if m in weights else f"CI {ci[m]['lo']:.3f}-{ci[m]['hi']:.3f}")
        for m in ("cox", "xgboost", "deepsurv", "ensemble")
    ]), unsafe_allow_html=True)

    # calipers
    fig = go.Figure()
    order = ["cox", "xgboost", "deepsurv", "ensemble"]
    for i, m in enumerate(order):
        y = len(order) - i
        c = P.model_color(m, bright=True)
        fig.add_trace(go.Scatter(
            x=[ci[m]["lo"], ci[m]["hi"]], y=[y, y], mode="lines",
            line={"color": P.model_color(m), "width": 5}, showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=[ci[m]["point"]], y=[y], mode="markers+text",
            marker={"color": c, "size": 13, "line": {"color": P.CANVAS, "width": 2}},
            text=[f"  {P.MODELS[m]['label']}  {ci[m]['point']:.3f}"],
            textposition="middle right",
            textfont={"color": c, "family": "IBM Plex Mono, monospace", "size": 12},
            showlegend=False,
            hovertemplate=f"{P.MODELS[m]['label']}: %{{x:.3f}}<extra>bootstrap 95% CI "
                          f"{ci[m]['lo']:.3f}-{ci[m]['hi']:.3f}</extra>",
        ))
    fig.add_vline(x=0.5, line={"color": P.COINFLIP, "width": 1.5})
    fig.add_annotation(x=0.5, y=len(order) + 0.6, text="coin flip",
                       showarrow=False, font={"color": P.COINFLIP, "size": 10})
    fig.update_yaxes(visible=False)
    fig.update_xaxes(title="test C-index · whiskers are bootstrap 95% CI",
                     range=[0.49, max(v["hi"] for v in ci.values()) + 0.05])
    st.plotly_chart(plotly_style(fig, 300), use_container_width=True)

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("#### Discrimination over time")
        from src.models.evaluation import time_dependent_auc

        grid = np.arange(6, 85, 6).astype(float)
        t_test = test["time_months"].to_numpy()
        e_test = test["event_observed"].to_numpy()
        fig = go.Figure()
        for m in order:
            auc = time_dependent_auc(test[f"risk_{m}"].to_numpy(), t_test, e_test, grid)
            ys = [auc[g] for g in grid]
            fig.add_trace(go.Scatter(
                x=grid, y=ys, name=P.MODELS[m]["label"],
                line={"color": P.model_color(m, bright=(m == "ensemble")),
                      "width": 3 if m == "ensemble" else 1.8},
                hovertemplate="month %{x} · AUC %{y:.3f}<extra>"
                              + P.MODELS[m]["label"] + "</extra>",
            ))
        fig.add_hline(y=0.5, line={"color": P.COINFLIP, "width": 1})
        fig.update_xaxes(title="horizon (months)")
        fig.update_yaxes(title="AUC(t), IPCW", range=[0.45, 0.9])
        st.plotly_chart(plotly_style(fig, 360), use_container_width=True)

    with col2:
        st.markdown("#### Calibration and error")
        comp = pd.DataFrame(metrics["comparison_table"]).set_index("model")
        show_cols = [c for c in comp.columns if c.startswith(("brier", "ibs", "c_index"))]
        st.dataframe(comp[show_cols], use_container_width=True)
        if metrics.get("xgb_distribution_comparison"):
            st.markdown(
            f'<div style="font-size:0.72rem;color:{P.INK_FAINT}">AFT error '
            f'distribution comparison (validation C-index): '
            f'{metrics["xgb_distribution_comparison"]}</div>',
            unsafe_allow_html=True,
            )

    st.markdown("#### DeepSurv training record")
    epochs = list(range(1, len(history["train_loss"]) + 1))
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=history["train_loss"], name="train loss",
                                 line={"color": P.model_color("deepsurv"), "width": 2}))
        if history["val_loss"]:
            fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], name="val loss",
                                     line={"color": P.model_color("deepsurv", bright=True),
                                           "width": 2, "dash": "dash"}))
        fig.update_xaxes(title="epoch")
        fig.update_yaxes(title="partial likelihood loss")
        st.plotly_chart(plotly_style(fig, 300), use_container_width=True)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=epochs, y=history["val_c_index"], name="val C-index",
                                 line={"color": P.model_color("deepsurv", bright=True),
                                       "width": 2.4}))
        best = int(np.argmax(history["val_c_index"])) + 1
        fig.add_vline(x=best, line={"color": P.INK_FAINT, "width": 1, "dash": "dot"})
        fig.add_annotation(x=best, y=max(history["val_c_index"]),
                           text="weights kept", showarrow=False, yshift=12,
                           font={"size": 10, "color": P.INK_MUTED})
        fig.update_xaxes(title="epoch")
        fig.update_yaxes(title="validation C-index")
        st.plotly_chart(plotly_style(fig, 300), use_container_width=True)

# ===========================================================================
# VIEW: Risk strata
# ===========================================================================

elif view == "Risk strata":
    st.markdown(T.header(
        "02", "risk strata",
        "The same threads, dyed by predicted risk.",
        "Cutpoints were chosen on validation data by log-rank maximization, then "
        "frozen and applied to the held-out patients shown here.",
    ), unsafe_allow_html=True)

    logrank = metrics["logrank"]
    groups_tbl = pd.DataFrame(metrics["risk_groups"])
    p = logrank["overall_p"]
    st.markdown(T.chips([
        ("strata", "3", "low / intermediate / high"),
        ("log-rank chi2", f"{logrank['overall_chi2']:.0f}", "across all strata"),
        ("p-value", "< 1e-100" if p == 0 else f"{p:.1e}", "survival curves differ"),
        ("adjacent p", f"{max(logrank['p_0_vs_1'], logrank['p_1_vs_2']):.1e}",
         "worst neighboring pair"),
    ]), unsafe_allow_html=True)

    fig = go.Figure()
    for gi in (0, 1, 2):
        sub = test[test["risk_group"] == gi]
        kmf = km_fit(sub["time_months"].to_numpy(), sub["event_observed"].to_numpy())
        for tr in km_trace(kmf, P.risk_color(gi, bright=True), f"{RISK_NAMES[gi]} risk"):
            fig.add_trace(tr)
    fig.update_xaxes(title="months since diagnosis")
    fig.update_yaxes(title="fraction surviving", range=[0, 1.02], tickformat=".0%")
    st.plotly_chart(plotly_style(fig, 430), use_container_width=True)

    show = groups_tbl.copy()
    show["median_os_months"] = show["median_os_months"].map(
        lambda v: "not reached" if not np.isfinite(v) else f"{v:.0f}"
    )
    for c in [c for c in show.columns if c.startswith("surv_")]:
        show[c] = show[c].map(lambda v: f"{v:.0%}")
    st.dataframe(show, use_container_width=True, hide_index=True)

    st.markdown("#### The braid: stage to risk to outcome")
    st.components.v1.html(T.braid_svg(test), height=540)
    st.caption(
        "Ribbon width is patient count; color is the model's risk stratum. The "
        "crossings are where the model disagrees with staging alone."
    )

# ===========================================================================
# VIEW: Patient
# ===========================================================================

elif view == "Patient":
    st.markdown(T.header(
        "06", "one patient, explained",
        "Pick a thread, or weave a new one.",
        "Risk, survival curve, and the SHAP forces behind them, computed live by "
        "the trained pipeline.",
    ), unsafe_allow_html=True)

    with st.spinner("Loading models (first time takes a few seconds)"):
        service = load_service()

    mode = st.radio("Patient source", ["From the test cohort", "Enter manually"],
                    horizontal=True, label_visibility="collapsed")

    if mode == "From the test cohort":
        options = test.sort_values("risk_ensemble", ascending=False)["patient_id"].tolist()
        pid = st.selectbox("Patient", options, index=min(4, len(options) - 1))
        row = patients[patients["patient_id"] == pid].iloc[0]
        features = {
            k: (None if pd.isna(row[k]) else
                (row[k] if isinstance(row[k], str) else float(row[k])))
            for k in ["age_at_diagnosis", "sex", "cancer_type", "stage", "grade",
                      "tumor_size_cm", "lymph_nodes_positive", "margin_status",
                      "er_status", "her2_status", "kps_score", "charlson_index",
                      "treatment_surgery", "treatment_chemo", "treatment_radiation"]
        }
        notes_df = pd.read_csv(DATA_DIR / "synthetic_notes.csv")
        note = notes_df.loc[notes_df["patient_id"] == pid, "note_text"]
        note_text = note.iloc[0] if len(note) else ""
        with st.expander("Clinical note (feeds the BioBERT stream)"):
            st.write(note_text)
    else:
        with st.form("manual"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age at diagnosis", 18, 100, 64)
                sex = st.selectbox("Sex", ["female", "male"])
                ctype = st.selectbox("Cancer type", settings.cancer_types)
                stage = st.selectbox("Stage", ["I", "II", "III", "IV"], index=2)
                grade = st.selectbox("Grade", [1, 2, 3, 4], index=2)
            with c2:
                size = st.number_input("Tumor size (cm)", 0.1, 25.0, 3.4)
                nodes = st.number_input("Positive lymph nodes", 0, 40, 2)
                margins = st.checkbox("Positive margins")
                kps = st.select_slider("KPS score", [60, 70, 80, 90, 100], 80)
                cci = st.number_input("Charlson index", 0, 12, 1)
            with c3:
                surg = st.checkbox("Surgery", True)
                chemo = st.checkbox("Chemotherapy", True)
                rad = st.checkbox("Radiation")
                er = st.selectbox("ER status (breast)", ["n/a", "negative", "positive"])
                her2 = st.selectbox("HER2 status (breast)", ["n/a", "negative", "positive"])
            note_text = st.text_area(
                "Clinical note (optional; adds the NLP feature stream)", height=90
            )
            submitted = st.form_submit_button("Predict")
        if not submitted:
            st.stop()
        features = {
            "age_at_diagnosis": age, "sex": 1 if sex == "male" else 0,
            "cancer_type": ctype, "stage": stage, "grade": grade,
            "tumor_size_cm": size, "lymph_nodes_positive": nodes,
            "margin_status": int(margins),
            "er_status": {"n/a": None, "negative": 0, "positive": 1}[er],
            "her2_status": {"n/a": None, "negative": 0, "positive": 1}[her2],
            "kps_score": kps, "charlson_index": cci,
            "treatment_surgery": int(surg), "treatment_chemo": int(chemo),
            "treatment_radiation": int(rad),
        }

    with st.spinner("Scoring"):
        payload = service.predict_one(features, note_text=note_text or None, explain=True)

    st.markdown(T.chips([
        ("risk percentile", f"{payload['risk_percentile']:.0f}",
         "of the training cohort ranks below"),
        ("risk group", payload["risk_group"], "validated log-rank strata"),
        ("1-year survival", f"{payload['survival']['12m']:.0%}", "ensemble estimate"),
        ("5-year survival", f"{payload['survival']['60m']:.0%}", "ensemble estimate"),
    ]), unsafe_allow_html=True)

    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("#### Predicted survival vs the cohort")
        curve = payload["survival_curve"]
        kmf_all = km_fit(patients["time_months"].to_numpy(),
                         patients["event_observed"].to_numpy())
        fig = go.Figure()
        for tr in km_trace(kmf_all, P.THREAD_NEUTRAL_BRIGHT, "cohort", ci=False):
            tr.update(line={"color": P.THREAD_NEUTRAL_BRIGHT, "width": 1.6,
                            "dash": "dot", "shape": "hv"})
            fig.add_trace(tr)
        group_color = P.risk_color(payload["risk_group"], bright=True)
        fig.add_trace(go.Scatter(
            x=curve["months"], y=curve["survival"], name="this patient",
            line={"color": group_color, "width": 3.2},
            hovertemplate="month %{x:.0f} · %{y:.0%}<extra>this patient</extra>",
        ))
        for h in (12, 36, 60):
            fig.add_vline(x=h, line={"color": P.GRID, "width": 1, "dash": "dot"})
        fig.update_xaxes(title="months since diagnosis", range=[0, 96])
        fig.update_yaxes(title="survival probability", range=[0, 1.02], tickformat=".0%")
        st.plotly_chart(plotly_style(fig, 380), use_container_width=True)
    with c2:
        st.markdown("#### The forces behind the number")
        st.components.v1.html(T.force_svg(payload["explanation"]), height=440)

# ===========================================================================
# VIEW: Features
# ===========================================================================

elif view == "Features":
    st.markdown(T.header(
        "07", "what the model reads",
        "Every patient's pull, for the loudest features.",
        "SHAP values from the XGBoost-AFT member on the held-out test split.",
    ), unsafe_allow_html=True)

    with st.spinner("Computing SHAP values on the test split (cached afterwards)"):
        service = load_service()

        @st.cache_data
        def shap_cache():
            X_test, frame = service.matrix_for_split("test")
            explainer = service._shap_explainer()
            values = explainer.compute_shap_values(X_test)
            return values, X_test

        values, X_test = shap_cache()

    names = service.feature_names
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_k = st.slider("Features shown", 8, 20, 12)

    fig = go.Figure()
    rng = np.random.default_rng(7)
    for row, j in enumerate(order[:top_k]):
        vals = values[:, j]
        feat = X_test[:, j].astype(float)
        lo_p, hi_p = np.percentile(feat, [3, 97])
        fr = np.clip((feat - lo_p) / (hi_p - lo_p + 1e-12), 0, 1)
        colors = [
            f"rgba({int(126 + (255 - 126) * v)},{int(146 + (107 - 146) * v)},"
            f"{int(173 + (138 - 173) * v)},0.65)" for v in fr
        ]
        fig.add_trace(go.Scatter(
            x=vals, y=(top_k - row) + (rng.random(len(vals)) - 0.5) * 0.62,
            mode="markers", marker={"color": colors, "size": 4},
            name=names[j], showlegend=False,
            hovertemplate=names[j] + " · SHAP %{x:.3f}<extra></extra>",
        ))
    fig.add_vline(x=0, line={"color": P.INK_FAINT, "width": 1})
    fig.update_yaxes(
        tickvals=list(range(top_k, 0, -1)),
        ticktext=[names[j] for j in order[:top_k]],
    )
    fig.update_xaxes(title="SHAP value · left pulls risk down, right pulls it up")
    st.plotly_chart(plotly_style(fig, 560), use_container_width=True)
    st.caption("Dot color follows the feature's value: slate = low, coral = high.")

    st.markdown("#### Dependence")
    feat_pick = st.selectbox("Feature", [names[j] for j in order[:25]])
    j = names.index(feat_pick)
    fig = go.Figure(go.Scatter(
        x=X_test[:, j], y=values[:, j], mode="markers",
        marker={"color": P.model_color("xgboost", bright=True), "size": 5,
                "opacity": 0.55},
        hovertemplate="value %{x:.2f} · SHAP %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0, line={"color": P.INK_FAINT, "width": 1})
    fig.update_xaxes(title=f"{feat_pick} (engineered units)")
    fig.update_yaxes(title="SHAP value")
    st.plotly_chart(plotly_style(fig, 380), use_container_width=True)

# ===========================================================================
# VIEW: Data quality
# ===========================================================================

elif view == "Data quality":
    st.markdown(T.header(
        "13", "the raw material",
        "Know the table before trusting the model.",
        "Distributions, missingness, correlation, and the shape of follow-up.",
    ), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Follow-up and censoring")
        fig = go.Figure()
        for label, mask, color in (
            ("died", patients["event_observed"] == 1, P.EVENT),
            ("censored", patients["event_observed"] == 0, P.CENSORED),
        ):
            fig.add_trace(go.Histogram(
                x=patients.loc[mask, "time_months"], name=label,
                marker={"color": color}, opacity=0.85, nbinsx=48,
            ))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="observed months")
        fig.update_yaxes(title="patients")
        st.plotly_chart(plotly_style(fig, 330), use_container_width=True)
    with c2:
        st.markdown("#### Missing values, by column")
        miss = patients.isna().mean().sort_values(ascending=False)
        miss = miss[miss > 0]
        fig = go.Figure(go.Bar(
            x=miss.values * 100, y=miss.index, orientation="h",
            marker={"color": P.model_color("xgboost")},
            hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>",
        ))
        fig.update_xaxes(title="% of patients missing")
        st.plotly_chart(plotly_style(fig, 330), use_container_width=True)
        st.caption(
            "ER and HER2 are breast-specific assays; their missingness is "
            "structural, not sloppy data entry. The pipeline encodes both the "
            "value and the fact it was measured."
        )

    st.markdown("#### Feature distributions")
    cols = ["age_at_diagnosis", "tumor_size_cm", "lymph_nodes_positive",
            "kps_score", "charlson_index", "grade"]
    cc = st.columns(3)
    for i, col in enumerate(cols):
        with cc[i % 3]:
            fig = go.Figure(go.Histogram(
                x=patients[col], nbinsx=24,
                marker={"color": P.CANCER_TYPES["colorectal"]},
            ))
            fig.update_layout(title={"text": col, "font": {"size": 12}})
            st.plotly_chart(plotly_style(fig, 220), use_container_width=True)

    st.markdown("#### Correlation (numeric features)")
    num = patients.select_dtypes("number").drop(columns=["event_observed"])
    corr = num.corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale=[[0, P.RISK["low"]["core"]], [0.5, P.CANVAS_RAISED],
                    [1, P.EVENT]],
        zmin=-1, zmax=1,
        hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
    ))
    st.plotly_chart(plotly_style(fig, 520), use_container_width=True)
    st.caption(
        "The deliberate correlations are visible: stage drives tumor burden, age "
        "drags comorbidity up and performance status down, and treatment "
        "assignment follows stage. Confounding is a feature of this dataset, "
        "not an accident."
    )
