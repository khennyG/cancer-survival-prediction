-- Model registry schema, mirroring src/models/registry.py exactly.
-- parameters and feature_names are JSON stored as TEXT so the same model
-- definition works on PostgreSQL (docker) and SQLite (local fallback).

CREATE TABLE IF NOT EXISTS model_versions (
    id              SERIAL PRIMARY KEY,
    model_name      VARCHAR(50) NOT NULL,
    version         VARCHAR(32) NOT NULL,
    c_index_train   FLOAT,
    c_index_val     FLOAT,
    c_index_test    FLOAT,
    brier_score     FLOAT,
    parameters      TEXT,
    feature_names   TEXT,
    trained_at      TIMESTAMP DEFAULT NOW(),
    artifact_path   VARCHAR(255),
    is_active       BOOLEAN DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_model_name ON model_versions(model_name);
CREATE INDEX IF NOT EXISTS idx_model_active ON model_versions(is_active) WHERE is_active = TRUE;

-- Prediction log written by the API when a database is configured.
CREATE TABLE IF NOT EXISTS prediction_log (
    id              SERIAL PRIMARY KEY,
    patient_id      VARCHAR(50),
    model_version   INTEGER REFERENCES model_versions(id),
    risk_score      FLOAT NOT NULL,
    risk_group      VARCHAR(20),
    survival_12m    FLOAT,
    survival_36m    FLOAT,
    survival_60m    FLOAT,
    shap_values     TEXT,
    predicted_at    TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_prediction_patient ON prediction_log(patient_id);
