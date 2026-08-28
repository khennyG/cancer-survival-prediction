"""Synthetic cancer cohort generator with known, recoverable ground truth.

Generates a cohort whose survival times follow a Weibull proportional-hazards
model with hazard ratios embedded from configuration, so every downstream model
can be validated against effects we planted on purpose. Design decisions that
matter:

- **Treatments are causal and confounded.** Surgery, chemotherapy, and
  radiation carry protective hazard ratios, and their assignment depends on
  stage, performance status, age, and cancer type, the way treatment selection
  works in real registries. A model that ignores confounding will misread them.
- **Log-normal frailty.** Each patient carries unobserved heterogeneity in the
  hazard. Without it the generating process is deterministic given features
  and models reach C-indices no real cohort ever shows. Frailty caps the
  achievable ("oracle") C-index at a realistic level.
- **Missingness is in the record, not the biology.** True values drive the
  hazard and the clinical note; a masking pass then knocks a realistic
  fraction of the *recorded* structured values to NaN. The note is written
  from the true values, which means the text stream can recover signal the
  table lost. That is the honest version of the multi-modal argument.
- **Censoring comes from study design.** Staggered accrual with a fixed study
  close (administrative censoring ~ Uniform over the tail window), plus a
  light exponential dropout process. Together they land near a 30% censoring
  rate without clipping artifacts. Window lengths live in settings.

Times are in months. `data/synthetic_patients.csv` and
`data/synthetic_notes.csv` are the modeling inputs;
`data/ground_truth.csv` holds the true linear predictor and frailty for
validation only and must never be joined into a feature matrix.

References:
    - Bender, Augustin & Blettner (2005). Generating survival times to
      simulate Cox proportional hazards models. Statistics in Medicine.
    - Katzman et al. (2018). DeepSurv. BMC Medical Research Methodology.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import click
import numpy as np
import pandas as pd
from loguru import logger

from src.config.settings import settings

# ---------------------------------------------------------------------------
# Clinical vocabulary for note generation
# ---------------------------------------------------------------------------

_FORMAL_NAMES = {
    "breast": "invasive ductal carcinoma of the breast",
    "lung": "non-small cell lung carcinoma",
    "colorectal": "adenocarcinoma of the colon",
    "prostate": "prostatic adenocarcinoma",
    "pancreatic": "pancreatic ductal adenocarcinoma",
}

_DIFFERENTIATION = {
    1: ["well differentiated", "low grade, well differentiated"],
    2: ["moderately differentiated", "intermediate grade"],
    3: ["poorly differentiated", "high grade, poorly differentiated"],
    4: ["undifferentiated", "anaplastic, undifferentiated"],
}

_STAGE_PHRASES = {
    "I": ["clinical stage I", "AJCC stage I", "early stage (stage I)", "cT1N0M0, stage I"],
    "II": ["clinical stage II", "AJCC stage II", "stage IIB", "cT2N0M0, stage II"],
    "III": ["clinical stage III", "AJCC stage III", "locally advanced stage III", "cT3N1M0, stage III"],
    "IV": ["clinical stage IV", "AJCC stage IV", "metastatic disease, stage IV", "cT4N2M1, stage IV"],
}

_MARGIN_POS = [
    "surgical margins positive for tumor (R1 resection)",
    "positive margin noted at the deep aspect",
    "margins involved by carcinoma",
]
_MARGIN_NEG = [
    "margins negative (R0 resection)",
    "all margins clear of tumor",
    "closest margin 4 mm, uninvolved",
]

_CHEMO_REGIMENS = {
    "breast": ["dose-dense AC-T", "docetaxel/cyclophosphamide", "adjuvant AC-T chemotherapy"],
    "lung": ["carboplatin/paclitaxel", "cisplatin/pemetrexed", "platinum-doublet chemotherapy"],
    "colorectal": ["FOLFOX", "CAPOX", "adjuvant FOLFOX chemotherapy"],
    "prostate": ["docetaxel", "docetaxel-based chemotherapy"],
    "pancreatic": ["FOLFIRINOX", "gemcitabine/nab-paclitaxel", "modified FOLFIRINOX"],
}

_SURGERY_NAMES = {
    "breast": ["lumpectomy with sentinel node biopsy", "modified radical mastectomy", "partial mastectomy"],
    "lung": ["right upper lobectomy", "video-assisted thoracoscopic lobectomy", "left lower lobectomy"],
    "colorectal": ["laparoscopic hemicolectomy", "low anterior resection", "sigmoid colectomy"],
    "prostate": ["robotic-assisted radical prostatectomy", "radical retropubic prostatectomy"],
    "pancreatic": ["pancreaticoduodenectomy (Whipple procedure)", "distal pancreatectomy"],
}

_COMORBIDITY_POOL = [
    "type 2 diabetes mellitus",
    "hypertension",
    "COPD",
    "congestive heart failure",
    "chronic kidney disease stage 3",
    "prior myocardial infarction",
    "atrial fibrillation",
    "peripheral vascular disease",
    "cerebrovascular disease",
    "chronic liver disease",
]

# Soft prognostic language: the one thing real notes carry that registries
# never code. Mention probability follows the patient's latent frailty (the
# unmeasured biology in the hazard), with noise, so the text stream holds
# signal no structured field can supply. This is the realistic property that
# makes multi-modal modeling worth doing; see the README ablation.
_DECLINE_SENTENCES = [
    "Interval weight loss noted since the prior visit.",
    "Functional status declining over recent encounters.",
    "Increasing fatigue now limiting daily activities.",
    "Reduced oral intake reported by family.",
    "Requiring more assistance with activities of daily living.",
]
_ROBUST_SENTENCES = [
    "Excellent functional status maintained.",
    "No constitutional symptoms reported.",
    "Tolerating therapy exceptionally well.",
    "Remains fully active and working.",
    "Vigorous baseline; no weight change.",
]

_FILLER_SENTENCES = [
    "Patient counseled regarding diagnosis and treatment options at length.",
    "Case reviewed at multidisciplinary tumor board.",
    "Nutrition and social work consults placed.",
    "Patient is a retired schoolteacher; lives with spouse.",
    "Former smoker, quit 15 years ago.",
    "Never-smoker; occasional alcohol use.",
    "Family history notable for cardiovascular disease.",
    "Genetic counseling referral discussed.",
    "Port placement scheduled prior to systemic therapy.",
    "Follow-up imaging planned in three months.",
    "Labs reviewed; renal and hepatic function adequate for therapy.",
    "Pain well controlled on current regimen.",
]


def _kps_to_ecog(kps: int) -> int:
    """Convert Karnofsky score to the approximately equivalent ECOG grade."""
    return {100: 0, 90: 0, 80: 1, 70: 2, 60: 2}.get(int(kps), 1)


@dataclass
class SyntheticCancerDataset:
    """Generates a synthetic cancer cohort with embedded ground truth.

    Attributes:
        n_patients: Cohort size.
        seed: RNG seed; the full output is reproducible from it.
        patients_df: Structured table after ``generate()`` (with masking).
        notes_df: One clinical note per patient after ``generate()``.
        truth_df: True linear predictor / frailty per patient (validation only).
    """

    n_patients: int = 5000
    seed: int = 42
    patients_df: pd.DataFrame | None = field(default=None, repr=False)
    notes_df: pd.DataFrame | None = field(default=None, repr=False)
    truth_df: pd.DataFrame | None = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate the cohort. Returns (patients_df, notes_df)."""
        rng = np.random.default_rng(self.seed)
        n = self.n_patients
        logger.info(f"Generating {n} synthetic patients (seed={self.seed})")

        true_df = self._generate_true_features(rng)
        lp, frailty = self._linear_predictor(true_df, rng)
        outcome, log_lam = self._generate_outcomes(true_df, lp, frailty, rng)

        notes = [
            self._generate_note(true_df.iloc[i], float(frailty[i]), rng)
            for i in range(n)
        ]
        self.notes_df = pd.DataFrame(
            {
                "patient_id": true_df["patient_id"].values,
                "note_type": "pathology_treatment",
                "note_text": notes,
            }
        )

        recorded = self._mask_recorded_values(true_df, rng)
        self.patients_df = pd.concat([recorded, outcome], axis=1)
        # true_log_hazard is the complete learnable risk ranking: covariate
        # effects plus the cancer-type baseline scale. Ranking by it is the
        # best any model that sees the features could possibly do; adding
        # frailty gives the ceiling including unobservables.
        self.truth_df = pd.DataFrame(
            {
                "patient_id": true_df["patient_id"].values,
                "true_linear_predictor": lp,
                "true_log_hazard": lp + log_lam,
                "frailty": frailty,
            }
        )

        event_rate = self.patients_df["event_observed"].mean()
        logger.info(
            f"Generated cohort: event rate {event_rate:.1%} "
            f"(censoring {1 - event_rate:.1%}), median observed time "
            f"{self.patients_df['time_months'].median():.1f} months"
        )
        return self.patients_df, self.notes_df

    def save(self, data_dir: Path) -> None:
        """Write patients, notes, ground truth, and a generation manifest."""
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self.patients_df.to_csv(data_dir / "synthetic_patients.csv", index=False)
        self.notes_df.to_csv(data_dir / "synthetic_notes.csv", index=False)
        self.truth_df.to_csv(data_dir / "ground_truth.csv", index=False)
        manifest = {
            "n_patients": self.n_patients,
            "seed": self.seed,
            "event_rate": float(self.patients_df["event_observed"].mean()),
            "median_followup_months": float(self.patients_df["time_months"].median()),
            "weibull_shape": settings.weibull_shape,
            "frailty_sigma": settings.frailty_sigma,
            "hazard_ratios": settings.hazard_ratios,
        }
        (data_dir / "generation_manifest.json").write_text(json.dumps(manifest, indent=2))
        logger.info(f"Saved cohort to {data_dir}/")

    # ------------------------------------------------------------------
    # Feature generation (true, pre-masking values)
    # ------------------------------------------------------------------

    def _generate_true_features(self, rng: np.random.Generator) -> pd.DataFrame:
        n = self.n_patients

        age = np.clip(rng.normal(62, 12, n), 18, 95).round().astype(int)

        cancer_type = rng.choice(
            settings.cancer_types, size=n, p=settings.cancer_type_probs
        )

        # Sex depends on cancer type (breast almost all female, prostate all male)
        male_prob = pd.Series(cancer_type).map(
            {"breast": 0.01, "lung": 0.55, "colorectal": 0.53, "prostate": 1.0, "pancreatic": 0.52}
        ).values
        sex = (rng.random(n) < male_prob).astype(int)  # 1 = male

        stage = rng.choice(["I", "II", "III", "IV"], size=n, p=[0.20, 0.30, 0.30, 0.20])
        stage_num = pd.Series(stage).map({"I": 1, "II": 2, "III": 3, "IV": 4}).values

        grade = rng.choice([1, 2, 3, 4], size=n, p=[0.15, 0.35, 0.35, 0.15])

        # Tumor burden scales with stage
        tumor_size = np.clip(
            rng.lognormal(np.log(1.8 + 0.55 * stage_num), 0.42), 0.3, 18.0
        ).round(1)
        node_lambda = np.select(
            [stage_num == 1, stage_num == 2, stage_num == 3, stage_num == 4],
            [0.3, 1.2, 3.5, 5.5],
        )
        lymph_nodes = np.clip(rng.poisson(node_lambda), 0, 30)

        # Comorbidity rises with age; performance status falls with age,
        # comorbidity, and stage.
        charlson = np.clip(
            rng.poisson(1.30 + 0.018 * np.clip(age - 55, 0, None)), 0, 10
        )
        kps_latent = (
            rng.normal(0, 1, n)
            + 0.025 * (age - 62)
            + 0.30 * charlson
            + 0.22 * (stage_num - 1)
        )
        kps = np.select(
            [kps_latent < 0.00, kps_latent < 1.02, kps_latent < 1.88, kps_latent < 2.55],
            [100, 90, 80, 70],
            default=60,
        )

        # Biomarkers exist for breast cancer only
        is_breast = cancer_type == "breast"
        er = np.where(is_breast, (rng.random(n) < 0.72).astype(float), np.nan)
        her2_prob = np.where(er == 1.0, 0.15, 0.25)
        her2 = np.where(is_breast, (rng.random(n) < her2_prob).astype(float), np.nan)

        # Treatment assignment: confounded by stage, KPS, age, and type
        surgery_p = pd.Series(stage).map({"I": 0.92, "II": 0.85, "III": 0.68, "IV": 0.25}).values.copy()
        surgery_p = np.where((cancer_type == "pancreatic") & (stage_num >= 3), surgery_p * 0.45, surgery_p)
        surgery_p = np.where(kps <= 60, surgery_p * 0.55, surgery_p)
        surgery = (rng.random(n) < np.clip(surgery_p, 0.02, 0.98)).astype(int)

        chemo_p = pd.Series(stage).map({"I": 0.12, "II": 0.45, "III": 0.75, "IV": 0.82}).values.copy()
        chemo_p = np.where(kps <= 60, chemo_p * 0.55, chemo_p)
        chemo_p = np.where(age >= 80, chemo_p * 0.60, chemo_p)
        chemo_p = np.where(cancer_type == "prostate", chemo_p * 0.50, chemo_p)
        chemo = (rng.random(n) < np.clip(chemo_p, 0.02, 0.98)).astype(int)

        rad_p = pd.Series(cancer_type).map(
            {"breast": 0.55, "lung": 0.45, "colorectal": 0.30, "prostate": 0.55, "pancreatic": 0.30}
        ).values.copy()
        rad_p = np.where(stage_num >= 3, rad_p + 0.15, rad_p)
        rad_p = np.where(kps <= 60, rad_p * 0.60, rad_p)
        radiation = (rng.random(n) < np.clip(rad_p, 0.02, 0.98)).astype(int)

        # Positive margins only exist where a resection happened
        margin_p = pd.Series(stage).map({"I": 0.05, "II": 0.10, "III": 0.22, "IV": 0.32}).values
        margins = ((rng.random(n) < margin_p) & (surgery == 1)).astype(int)

        return pd.DataFrame(
            {
                "patient_id": [f"PT-{i + 1:05d}" for i in range(n)],
                "age_at_diagnosis": age,
                "sex": sex,
                "cancer_type": cancer_type,
                "stage": stage,
                "grade": grade,
                "tumor_size_cm": tumor_size,
                "lymph_nodes_positive": lymph_nodes,
                "margin_status": margins,
                "er_status": er,
                "her2_status": her2,
                "kps_score": kps,
                "charlson_index": charlson,
                "treatment_surgery": surgery,
                "treatment_chemo": chemo,
                "treatment_radiation": radiation,
            }
        )

    # ------------------------------------------------------------------
    # Hazard model
    # ------------------------------------------------------------------

    def _linear_predictor(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """True log-hazard for each patient, plus log-normal frailty."""
        hr = settings.hazard_ratios
        ln = np.log

        stage_lp = df["stage"].map(
            {"I": 0.0, "II": ln(hr["stage_II"]), "III": ln(hr["stage_III"]), "IV": ln(hr["stage_IV"])}
        ).values
        grade_lp = df["grade"].map(
            {1: 0.0, 2: ln(hr["grade_2"]), 3: ln(hr["grade_3"]), 4: ln(hr["grade_4"])}
        ).values

        lp = (
            stage_lp
            + grade_lp
            + ln(hr["positive_margins"]) * df["margin_status"].values
            + ln(hr["age_per_decade_over_62"]) * (df["age_at_diagnosis"].values - 62) / 10.0
            + ln(hr["kps_per_10_below_90"]) * (90 - df["kps_score"].values) / 10.0
            + ln(hr["charlson_per_point"]) * df["charlson_index"].values
            + ln(hr["tumor_size_per_cm_over_3"]) * (df["tumor_size_cm"].values - 3.0)
            + ln(hr["lymph_nodes_per_node"]) * np.minimum(df["lymph_nodes_positive"].values, 15)
            + ln(hr["male_sex"]) * df["sex"].values
            + ln(hr["treatment_surgery"]) * df["treatment_surgery"].values
            + ln(hr["treatment_chemo"]) * df["treatment_chemo"].values
            + ln(hr["treatment_radiation"]) * df["treatment_radiation"].values
        )

        is_breast = (df["cancer_type"] == "breast").values
        er_pos = np.nan_to_num(df["er_status"].values, nan=0.0)
        her2_pos = np.nan_to_num(df["her2_status"].values, nan=0.0)
        lp = lp + np.where(is_breast, ln(hr["er_positive_breast"]) * er_pos, 0.0)
        lp = lp + np.where(is_breast, ln(hr["her2_positive_breast"]) * her2_pos, 0.0)

        frailty = rng.normal(0.0, settings.frailty_sigma, len(df))
        return lp, frailty

    def _generate_outcomes(
        self,
        df: pd.DataFrame,
        lp: np.ndarray,
        frailty: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Weibull PH event times + administrative and dropout censoring.

        Returns the outcome frame and log(lambda_type), the cancer-type
        baseline scale that belongs in the total true log-hazard.
        """
        k = settings.weibull_shape
        ref_median = df["cancer_type"].map(settings.reference_median_months).values
        lam = np.log(2.0) / np.power(ref_median, k)

        u = rng.uniform(1e-9, 1.0, len(df))
        true_time = np.power(-np.log(u) / (lam * np.exp(lp + frailty)), 1.0 / k)

        entry = rng.uniform(0, settings.accrual_months, len(df))
        admin_censor = settings.study_months - entry
        dropout = rng.exponential(settings.dropout_scale_months, len(df))
        censor_time = np.minimum(admin_censor, dropout)

        observed = np.minimum(true_time, censor_time)
        event = (true_time <= censor_time).astype(int)
        observed = np.clip(observed, 0.03, None).round(2)  # floor at ~1 day

        outcome = pd.DataFrame(
            {"time_months": observed, "event_observed": event}, index=df.index
        )
        return outcome, np.log(lam)

    # ------------------------------------------------------------------
    # Recorded-value masking
    # ------------------------------------------------------------------

    def _mask_recorded_values(
        self, df: pd.DataFrame, rng: np.random.Generator
    ) -> pd.DataFrame:
        """Knock a realistic fraction of recorded values to NaN.

        The hazard and the note were computed from true values; only the
        structured record loses information here.
        """
        rec = df.copy()
        # Rates modeled on cancer-registry reality: performance status is the
        # classic casualty (often never coded even though the note states it),
        # and nodal counts and grade go unrecorded in a meaningful slice.
        mask_rates = {
            "tumor_size_cm": 0.12,
            "kps_score": 0.30,
            "grade": 0.12,
            "lymph_nodes_positive": 0.15,
            "charlson_index": 0.10,
        }
        for col, rate in mask_rates.items():
            hit = rng.random(len(rec)) < rate
            rec.loc[hit, col] = np.nan
        # A slice of breast biomarker results never made it into the table
        is_breast = rec["cancer_type"] == "breast"
        for col in ("er_status", "her2_status"):
            hit = is_breast & (rng.random(len(rec)) < 0.08)
            rec.loc[hit, col] = np.nan
        return rec

    # ------------------------------------------------------------------
    # Clinical note generation
    # ------------------------------------------------------------------

    def _generate_note(
        self, p: pd.Series, frailty: float, rng: np.random.Generator
    ) -> str:
        """Write one note from the patient's TRUE values.

        Each element is mentioned with realistic (not perfect) fidelity, so
        the text carries strong but noisy signal. Filler sentences add the
        kind of content real notes have and models must learn to ignore.
        """
        ct = p["cancer_type"]
        sentences: list[str] = []

        # Diagnosis line
        formal = _FORMAL_NAMES[ct]
        age_sex = f"{int(p['age_at_diagnosis'])}-year-old {'male' if p['sex'] == 1 else 'female'}"
        sentences.append(f"{age_sex} with {formal}.")

        # Stage (mentioned ~92%)
        if rng.random() < 0.92:
            sentences.append(f"Extent of disease: {rng.choice(_STAGE_PHRASES[p['stage']])}.")

        # Pathology: grade, size, nodes, margins
        path_bits = []
        if rng.random() < 0.85:
            path_bits.append(rng.choice(_DIFFERENTIATION[int(p["grade"])]))
        if rng.random() < 0.88:
            path_bits.append(f"tumor {p['tumor_size_cm']:.1f} cm in greatest dimension")
        if rng.random() < 0.80:
            total_nodes = int(p["lymph_nodes_positive"]) + int(rng.poisson(9)) + 1
            path_bits.append(
                f"{int(p['lymph_nodes_positive'])} of {total_nodes} regional nodes involved"
            )
        if path_bits:
            sentences.append("Pathology: " + "; ".join(path_bits) + ".")

        if p["treatment_surgery"] == 1 and rng.random() < 0.90:
            margin_txt = rng.choice(_MARGIN_POS if p["margin_status"] == 1 else _MARGIN_NEG)
            sentences.append(f"Operative findings: {rng.choice(_SURGERY_NAMES[ct])}; {margin_txt}.")
        elif p["treatment_surgery"] == 0 and rng.random() < 0.5:
            sentences.append("Not a surgical candidate at this time.")

        # Biomarkers (breast)
        if ct == "breast" and not np.isnan(p["er_status"]) and rng.random() < 0.90:
            er_txt = "ER-positive" if p["er_status"] == 1 else "ER-negative"
            her2_txt = (
                "HER2-amplified" if p["her2_status"] == 1 else "HER2-non-amplified"
            ) if not np.isnan(p["her2_status"]) else "HER2 pending"
            sentences.append(f"Receptor profile: {er_txt}, {her2_txt}.")

        # Systemic therapy and radiation
        if p["treatment_chemo"] == 1 and rng.random() < 0.95:
            sentences.append(f"Systemic therapy: {rng.choice(_CHEMO_REGIMENS[ct])} initiated.")
        if p["treatment_radiation"] == 1 and rng.random() < 0.92:
            sentences.append(
                rng.choice([
                    "Completed a course of external beam radiotherapy.",
                    "Adjuvant radiation therapy delivered as planned.",
                    "IMRT course completed without interruption.",
                ])
            )

        # Performance status (mentioned ~75%)
        if rng.random() < 0.75:
            kps = int(p["kps_score"])
            if rng.random() < 0.5:
                sentences.append(f"Karnofsky performance status {kps}.")
            else:
                sentences.append(f"ECOG performance status {_kps_to_ecog(kps)}.")

        # Comorbidities drawn to match the Charlson burden
        n_comorbid = int(np.clip(p["charlson_index"], 0, 4))
        if n_comorbid > 0 and rng.random() < 0.85:
            picks = rng.choice(_COMORBIDITY_POOL, size=n_comorbid, replace=False)
            sentences.append(f"Past medical history: {', '.join(picks)}.")
        elif n_comorbid == 0 and rng.random() < 0.4:
            sentences.append("No significant comorbid conditions.")

        # Prognostic tone loosely follows true stage/KPS (weak extra signal)
        if p["stage"] == "IV" or p["kps_score"] <= 60:
            if rng.random() < 0.6:
                sentences.append(
                    rng.choice([
                        "Goals of care discussed; prognosis guarded.",
                        "Palliative care involved given disease burden.",
                    ])
                )
        elif p["stage"] == "I" and rng.random() < 0.4:
            sentences.append("Favorable prognostic profile; curative intent.")

        # Soft prognostic trajectory language, driven by latent frailty
        p_decline = 0.78 / (1.0 + np.exp(-(frailty - 0.25) / 0.16))
        p_robust = 0.68 / (1.0 + np.exp(-(-frailty - 0.25) / 0.16))
        if rng.random() < p_decline:
            sentences.append(str(rng.choice(_DECLINE_SENTENCES)))
        elif rng.random() < p_robust:
            sentences.append(str(rng.choice(_ROBUST_SENTENCES)))

        # Filler
        n_filler = rng.integers(1, 4)
        sentences.extend(rng.choice(_FILLER_SENTENCES, size=n_filler, replace=False))

        order = list(range(2, len(sentences)))  # keep diagnosis lines first
        rng.shuffle(order)
        body = [sentences[0]] + ([sentences[1]] if len(sentences) > 1 else [])
        body += [sentences[i] for i in order]
        return " ".join(body)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@click.option("--patients", default=5000, help="Number of patients to generate.")
@click.option("--seed", default=42, help="Random seed.")
@click.option("--output-dir", default="data", help="Output directory.")
def main(patients: int, seed: int, output_dir: str) -> None:
    """Generate the synthetic cancer cohort."""
    dataset = SyntheticCancerDataset(n_patients=patients, seed=seed)
    dataset.generate()
    dataset.save(Path(output_dir))
    click.echo(f"Generated {patients} patients in {output_dir}/")


if __name__ == "__main__":
    main()
