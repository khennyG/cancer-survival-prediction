"""Application settings via pydantic-settings with .env support.

Time is measured in months everywhere in this project. Oncology outcomes are
conventionally reported as median months of overall survival, and 1/3/5-year
horizons fall on clean values (12/36/60).
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the cancer survival prediction platform."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Paths ---
    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    figure_dir: Path = Path("reports/figures")

    # --- Database (model registry; falls back to sqlite when unset) ---
    database_url: str = ""

    # --- Data generation ---
    random_seed: int = 42
    n_patients: int = 5000

    # Study design: staggered accrual over 84 months, study closes at month
    # 168, so administrative censoring ~ Uniform(84, 168). A light random-
    # dropout process is layered on top. Together these land near 30%
    # censoring (verified empirically in tests).
    accrual_months: float = 84.0
    study_months: float = 168.0
    dropout_scale_months: float = 480.0

    # Weibull baseline: shape > 1 means hazard rises with time since diagnosis.
    weibull_shape: float = 1.40

    # Unobserved patient-level heterogeneity (log-normal frailty). This is the
    # knob that keeps the problem honest: with zero frailty the generating
    # process is deterministic given features and C-indices inflate past
    # anything seen on real cohorts. Tuned so the oracle ranking (true
    # log-hazard including the cancer-type baseline) sits near C~0.77,
    # leaving realistic headroom for the models.
    frailty_sigma: float = 0.48

    # Untreated reference median survival in months, per cancer type, for a
    # stage I, grade 1, age-62, KPS-90, Charlson-0 patient.
    cancer_types: list[str] = ["breast", "lung", "colorectal", "prostate", "pancreatic"]
    cancer_type_probs: list[float] = [0.30, 0.25, 0.20, 0.15, 0.10]
    reference_median_months: dict[str, float] = {
        "breast": 140.0,
        "lung": 55.0,
        "colorectal": 110.0,
        "prostate": 160.0,
        "pancreatic": 24.0,
    }

    # --- Embedded hazard ratios (the ground truth models must recover) ---
    hazard_ratios: dict[str, float] = {
        "stage_II": 1.55,
        "stage_III": 2.30,
        "stage_IV": 3.50,
        "grade_2": 1.15,
        "grade_3": 1.45,
        "grade_4": 1.75,
        "positive_margins": 1.80,
        "age_per_decade_over_62": 1.18,
        "kps_per_10_below_90": 1.16,
        "charlson_per_point": 1.11,
        "tumor_size_per_cm_over_3": 1.06,
        "lymph_nodes_per_node": 1.05,
        "male_sex": 1.10,
        "er_positive_breast": 0.75,
        "her2_positive_breast": 1.25,
        "treatment_surgery": 0.55,
        "treatment_chemo": 0.80,
        "treatment_radiation": 0.90,
    }

    # --- Evaluation horizons (months) ---
    eval_horizons: list[float] = [12.0, 36.0, 60.0]

    # --- NLP ---
    biobert_model: str = "dmis-lab/biobert-base-cased-v1.2"
    nlp_pca_components: int = 50
    nlp_max_seq_length: int = 256
    nlp_batch_size: int = 16

    # --- Splits ---
    train_ratio: float = 0.60
    val_ratio: float = 0.20
    test_ratio: float = 0.20

    # --- DeepSurv ---
    deepsurv_hidden_layers: list[int] = [256, 128, 64]
    deepsurv_dropout: float = 0.4
    batch_size: int = 128
    learning_rate: float = 1e-3
    max_epochs: int = 200
    early_stopping_patience: int = 15

    # --- XGBoost-AFT ---
    xgboost_n_trials: int = 40
    xgboost_aft_distributions: list[str] = ["normal", "logistic", "extreme"]

    # --- Ensemble ---
    ensemble_grid_steps: int = 20

    # --- Risk stratification ---
    n_risk_groups: int = 3
    min_group_fraction: float = 0.15

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # --- Dashboard ---
    streamlit_port: int = 8501


settings = Settings()
