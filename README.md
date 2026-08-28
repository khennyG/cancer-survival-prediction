# Multi-Modal Cancer Survival Prediction

Three survival models (Cox PH, XGBoost-AFT, DeepSurv), a BioBERT clinical-notes
stream, a validation-optimized ensemble, SHAP explanations, a FastAPI service,
and a Streamlit dashboard, all built on a synthetic oncology cohort that has
the answers written in the back of the book. I embedded the hazard ratios
myself, so every claim the models make gets audited against ground truth
instead of taken on faith.

![The cohort as a loom of patient threads](reports/figures/fig01_loom.png)

Every chart in this project is built from one metaphor: the modeling library
is called `lifelines`, so that is what you see. A patient is a thread through
time. Deaths end threads with a filled terminus, censored patients fade out
with an open chevron, and the Kaplan-Meier curve is not poured into a chart
template, it is the visible edge of the weave. The full design system, the
research behind it, and the computational colorblindness validation live in
[docs/DESIGN.md](docs/DESIGN.md).

## Results

Held-out test set, 1,000 patients, 95% bootstrap confidence intervals:

| Model | C-index | AUC(36m) | Brier(36m) | IBS |
|---|---|---|---|---|
| Cox PH | **0.746** (0.728-0.765) | 0.813 | 0.166 | 0.145 |
| XGBoost-AFT | 0.741 (0.721-0.760) | 0.807 | 0.187 | 0.178 |
| DeepSurv | 0.744 (0.725-0.762) | 0.812 | 0.166 | 0.147 |
| Ensemble | **0.746** (0.728-0.765) | 0.813 | 0.167 | 0.147 |

Those numbers need context to mean anything, and the context is the honest
part: I generated this cohort with log-normal frailty, unmeasured patient
biology that no model can observe. Rank patients by everything the structured
table could ever tell you (the true linear predictor plus the cancer-type
baseline) and you score 0.739. The frailty ceiling, if you could see the
unmeasurable, is 0.772. The models score 0.746.

Read that again: **the models beat the structured-data oracle.** They are not
supposed to be able to do that, and the reason they can is the clinical notes.
More on that below, because it is the best result in the project.

![C-index calipers with the oracle ceiling](reports/figures/fig03_calipers.png)

## The data has answers in the back of the book

Public survival datasets do not tell you the true effect sizes, so you can
never check whether your model recovered reality or a plausible artifact. My
generator (`src/data/synthetic_generator.py`) fixes that by construction:

- **Embedded hazard ratios.** Stage IV carries HR 3.5, positive margins 1.8,
  surgery 0.55, and eleven more, all in config. Survival times are Weibull
  under proportional hazards (Bender et al. 2005).
- **Treatments are causal and confounded.** Surgery, chemo, and radiation
  actually lower the hazard, and their assignment depends on stage,
  performance status, and age, the way treatment selection works in real
  registries. A model that mishandles confounding will misread them.
- **Frailty.** Every patient carries unobserved log-normal heterogeneity in
  the hazard. Without it the generating process is deterministic given the
  features and models sail past any C-index seen on real cohorts. Frailty
  pins the ceiling at a realistic 0.77.
- **Missingness lives in the record, not the biology.** True values drive the
  hazard; a masking pass then knocks out recorded values at registry-realistic
  rates (KPS missing 30%, nodal counts 15%, grade 13%). The clinical note is
  written from the true values, so text can know what the table forgot.
- **Censoring comes from study design**, staggered accrual plus dropout, which
  lands at 29% without clipping artifacts. 5,000 patients, 70.8% event rate,
  median observed follow-up 43 months.

Because the truth is planted, I can run an audit no real-world project can:
refit an interpretable Cox model in natural units and lay every estimate next
to the effect I buried. Fourteen effects in, fourteen recovered, confounded
treatments included.

![Forest of recovered hazard ratios vs embedded truth](reports/figures/fig05_forest.png)

## What the notes bought, measured properly

This is the section I care about most, because the first result was a null and
the null taught me something.

My first version of the notes restated the structured table in medical
language: staging phrases, pathology findings, regimen names, performance
status. BioBERT embeddings, PCA to 50 components, plus 15 regex-extracted
clinical concepts. The ablation came back negative: Cox 0.737 without notes,
0.734 with. Adding 65 text features made things slightly worse.

I did not want to ship a vibe, so I traced the mechanism. The concept
extractor was nearly perfect (0.96 correlation between note-extracted KPS and
the recorded value; 77% of the KPS values missing from the table were sitting
right there in the text). The trained XGBoost was spending 20% of its split
gain on note features. The signal was real, recovered, and used. It just was
not worth anything, because a note that paraphrases the table has almost no
information the table lacks. Theory says multi-modal wins only when the second
modality carries exclusive signal. Mine did not.

So I gave the notes the one property real oncology notes actually have and
registries never code: soft prognostic observation. Clinicians write
"interval weight loss noted" and "tolerating therapy exceptionally well," and
that language tracks exactly the kind of patient-level frailty my generator
embeds. I wired the mention probability of decline and thriving sentences to
the latent frailty, with noise (correlation 0.67, not a leak of the outcome,
an observation of a cause). That is the realistic version of the world, and it
flipped the experiment:

| Model, same config | Tabular only | With notes | Delta |
|---|---|---|---|
| Cox PH | 0.737 | 0.746 | +0.009 |
| XGBoost-AFT | 0.729 | 0.742 | +0.012 |

And it explains the headline anomaly above: the notes carry a noisy view of
frailty, so the models can climb past the structured-features oracle (0.739)
toward the frailty ceiling (0.772). Multi-modality is not magic. It is worth
exactly as much as the exclusive information in the second stream, and this
project measures that both ways.

![Ablation: what the notes bought](reports/figures/fig12_ablation.png)

## Risk stratification that holds up out of sample

Cutpoints are chosen on the validation split by a real log-rank grid search
(the scaffold I started from returned tertiles and called them optimal, which
is not a search), then frozen and applied to the held-out test set:

| Stratum | n | Median OS (95% CI) | 1-year | 3-year | 5-year |
|---|---|---|---|---|---|
| Low risk | 524 | 96.7 mo (85-108) | 96% | 81% | 67% |
| Intermediate | 281 | 39.4 mo (34-44) | 88% | 54% | 32% |
| High risk | 195 | 13.1 mo (11-16) | 53% | 13% | 6% |

Overall log-rank chi-square 582, p = 3.6e-127; both adjacent-pair comparisons
land below 1e-29, so all three curves are genuinely distinct, not just the
extremes.

![Risk strata as dyed thread bundles](reports/figures/fig02_strata.png)

Stage alone does not produce this separation. The braid shows the same
patients flowing from stage through the model's strata to their outcomes; the
crossings are the disagreements, and the strata table above is the evidence
about who was right.

![The braid: stage to risk to outcome](reports/figures/fig09_braid.png)

## The models, and what each one taught me

**Cox PH** (`lifelines`) with ridge penalization is the veteran and, on this
cohort, the one to beat. The proportional hazards assumption gets tested, not
assumed: Schoenfeld residual tests across the strongest covariates come back
clean (smallest p = 0.043 across 12 tests, which is what noise looks like).

**XGBoost-AFT** uses the native `xgb.train` API with interval labels: an
observed death contributes [t, t], a censored patient [t, infinity). This
matters more than it sounds. The scaffold code I inherited built the bounded
DMatrix and then trained through the sklearn `XGBRegressor` wrapper, which
silently ignores those bounds and treats every censored patient as dead at
their censoring time. Nothing crashes; the model is just quietly wrong. There
is now a regression test that fails if the bounds ever stop reaching the
booster. The three AFT error distributions are compared on validation
(extreme won untuned at 0.739), then Optuna searches the joint space of
distribution, scale, and tree parameters over 40 trials with early stopping.

**DeepSurv** is the Katzman et al. (2018) architecture in PyTorch: BatchNorm
into three SELU/AlphaDropout blocks, trained on the Cox partial likelihood
with early stopping on validation C-index (converged in 52 epochs). It ranked
patients as well as Cox from the start, and its survival curves were a
disaster: on the first full run its integrated Brier score was 0.273 against
Cox's 0.150 with matching C-indices. The partial likelihood only constrains
the ordering of risks, not their scale, and exp(f) with an overconfident
spread produces absurd absolute curves. The fix is the survival version of
Platt scaling: temperature-scale the risk (a = 0.23, chosen on validation
IBS), refit the Breslow baseline, and discrimination is untouched because the
transform is monotone. DeepSurv's IBS is now 0.147, indistinguishable from
Cox. Ranking well and being calibrated are different skills; you have to
measure both.

**The ensemble** rank-normalizes each member's risk through an empirical CDF
frozen on the validation split, then grid-searches convex weights (landing at
0.70 Cox, 0.25 XGBoost, 0.05 DeepSurv). The frozen ECDF exists because the
draft I replaced min-max normalized within whatever batch it was predicting:
the same patient got different risks depending on who else was in the request,
and a single-patient API call normalized every score to zero. Batch
composition must never change an individual's prediction; there is a
regression test for that too.

## Explainability with the signs done right

SHAP values everywhere, with one orientation rule: positive means higher risk.
That rule takes actual work. TreeExplainer on an AFT model explains the
margin, which is predicted log survival time, where higher means longer life;
serve those values raw and your explanation dashboard says the opposite of the
truth. The explainer negates values and base once, centrally, and a test pins
the correlation between summed SHAP and model risk above 0.95. Cox
explanations are exact (linear model), DeepSurv goes through DeepExplainer
with a gradient fallback.

![SHAP beeswarm across the test cohort](reports/figures/fig07_beeswarm.png)

For a single patient, the waterfall is redrawn as a tug of war: each feature
is a cord pulling the patient from the cohort baseline toward death or
survival. Same math, but you can hand it to someone who has never heard of
SHAP.

![One patient's forces](reports/figures/fig06_forces.png)

Calibration gets the same treatment: each decile's promise tethered to what
the Kaplan-Meier estimate says actually happened.

![Calibration tethers at three horizons](reports/figures/fig08_calibration.png)

## Bugs I found on the way

The repository started from generated scaffold code. It looked complete and
compiled fine, and reviewing it before trusting it turned up ten real
defects, several of which would have silently corrupted every downstream
number:

1. XGBoost censoring bounds built but never passed to training (censored
   patients treated as deaths).
2. Ensemble scores min-max normalized per prediction batch (batch-dependent
   predictions; all-zero for single patients).
3. Feature schema that changed shape depending on which split you transformed
   (missingness indicators emitted only when NaNs happened to be present).
4. NLP fallback that substituted random noise for embeddings, silently, on
   any model-load failure.
5. "Optimal" risk cutpoints that were quantiles with no search behind them.
6. Notes aligned to patients by filtered row order instead of a keyed merge.
7. Proportional hazards test run against data the model was not fitted on
   (lifelines computes Schoenfeld residuals on the training frame).
8. Time-dependent AUC with an ad hoc event window and no censoring weights
   (replaced with Uno's IPCW estimator, validated against the uncensored
   closed form).
9. A `torch.set_grad_enabled(False)` placed globally by the embedding code,
   which killed DeepSurv's backward pass three pipeline stages later.
10. A risk-group renumbering step that relabeled every single-patient request
    as low risk, because a batch of one contains exactly one unique group.
    I caught this one by smoke-testing the finished API with a 99th-percentile
    patient and reading the answer instead of just checking the status code.

Each fix has a test that would catch a regression. Finding these changed how
I read generated code: the failure mode is not code that breaks, it is code
that runs and lies.

## The Intel Mac OpenMP story

This machine is an Intel MacBook on macOS 12, and torch and xgboost each ship
their own OpenMP runtime (Intel's libiomp5 and Homebrew's LLVM libomp). Load
both in one process and it segfaults with no Python traceback, exit code 139,
in whichever library runs a parallel region second. Import order only moves
the crash site, and `KMP_DUPLICATE_LIB_OK` does not help. The fix that
actually works is making both libraries load the exact same runtime file:
[scripts/fix_macos_openmp.py](scripts/fix_macos_openmp.py) relinks xgboost's
dylib to torch's bundled libiomp5 with `install_name_tool`, dyld deduplicates
the load, and the two coexist. `make setup` runs it automatically; Linux and
CI never hit the problem because everything there shares libgomp.

## Serving

**API** (`uvicorn src.api.main:app`): `POST /predict` takes raw clinical
fields plus optional note text and returns the risk percentile, stratum,
survival probabilities at 1/3/5 years, the full survival curve, per-model
risks, and the SHAP contribution breakdown. Missing fields are legal; they go
through the same imputation-plus-indicator path as training. `GET /model/info`
serves the training metadata. Interactive docs at `/docs`.

**Dashboard** (`streamlit run src/dashboard/app.py`): six views in the same
visual system, with the loom, the braid, and the force cords generated
server-side as SVG. Cohort explorer with live Kaplan-Meier refitting, model
comparison, risk strata, a patient explainer that scores test patients or
manual entries (including pasted note text) through the live pipeline, SHAP
feature views, and data quality.

**Registry**: every training run versions its models with metrics into
PostgreSQL when `DATABASE_URL` is set (the docker-compose stack) or SQLite
otherwise, with an active-version flag per model.

## Run it

```bash
git clone https://github.com/Kenny0bi/cancer-survival-prediction.git
cd cancer-survival-prediction
make setup        # venv, pinned deps, macOS OpenMP relink
make data         # 5,000-patient synthetic cohort, seed 42
make train        # features, BioBERT, 3 models, ensemble, metrics.json
make figures      # renders reports/figures/*.png from the artifacts
make test         # 60 unit tests
make api          # FastAPI on :8000
make dashboard    # Streamlit on :8501
```

The first `make train` takes about 17 minutes on a CPU laptop, almost all of
it BioBERT embedding 5,000 notes; embeddings cache by content hash, so
subsequent runs take about three minutes. `make train-fast` (no NLP, no tuning)
smoke-tests the pipeline in about a minute, and CI runs exactly that plus
lint, type checks, and the test suite on every push. There is no BioBERT
download in CI; tests use a deterministic TF-IDF/SVD backend, and the backend
that produced any artifact is recorded inside it.

Every number in this README was written by `make train` into
`models/metrics.json` and every figure reads artifacts from disk. If you
retrain and the numbers move, the README is what is out of date, and
`git diff models/metrics.json` will tell you by how much.

## Repository layout

```
src/
  config/settings.py        every constant, incl. the embedded hazard ratios
  data/synthetic_generator.py  the cohort with answers in the back of the book
  data/data_loader.py       CSV/database loading, leak guard, stratified splits
  features/clinical_features.py  fixed-schema imputation, encoding, interactions
  features/nlp_features.py  BioBERT [CLS] + PCA, concept extraction, caching
  models/cox_model.py       lifelines wrapper, PH checking, hazard ratios
  models/xgboost_aft.py     native AFT with real censoring, Optuna search
  models/deepsurv.py        PyTorch Cox net, Breslow baseline, temperature scaling
  models/ensemble.py        frozen-ECDF rank blending, simplex weight search
  models/evaluation.py      C-index, IPCW Brier and AUC, log-rank cutpoint search
  models/registry.py        versioned model metadata, Postgres or SQLite
  explainability/shap_explainer.py  risk-oriented SHAP for all three families
  viz/                      the design system and all report figures
  api/                      FastAPI service + shared PredictionService
  dashboard/                Streamlit app + SVG components
tests/unit/                 60 tests, incl. regression tests for the bugs above
docs/DESIGN.md              the visual system and its validation
```

## Honest limitations

The cohort is synthetic. That is the point (auditable truth) and also the
boundary: real EHR text is messier than my templates, real proportional
hazards violations are worse than my clean Weibull world, and the note-signal
experiment shows what multi-modality can do, not what it will do on any given
hospital's data. BioBERT runs frozen with [CLS] pooling (fine-tuning or
mean-pooling would likely buy more; 50 components hold 85% of the embedding
variance). And the ensemble ties Cox rather than beating it, which is what
you should expect when one member sits this close to the ceiling; I report it
that way instead of pretending the blend is magic.
