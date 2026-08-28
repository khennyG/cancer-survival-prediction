# The Lifelines Visual System

Every chart in this project is built from one idea: the modeling library is called
`lifelines`, so that is what you should see. A patient is a thread drawn through
time. The cohort is a weave of threads. Everything else in survival analysis is
a statement about that weave, and every figure here derives from it instead of
being poured into a default chart type.

## Where this came from

I looked at three references before designing anything, per my standing rule:

- **The Pudding.** Their current work keeps returning to one move: draw every
  individual, then let the statistic emerge from the crowd ("Middle School Sucks"
  follows hundreds of kids as individual trajectories, "Love Story" tracks 1,000+
  relationships as lines through time). A Kaplan-Meier curve is begging for this
  treatment: it literally is the edge of a pile of individual durations, but every
  textbook draws only the edge and throws away the people.
- **Dear Data (Lupi and Posavec).** Two rules taken from their postcards: each
  dataset gets its own bespoke visual metaphor rather than a reused template, and
  every drawing ships with a hand-made key that teaches the encoding. Their "data
  humanism" matters here more than in most projects: this data is about deaths,
  and a bar chart of deaths is an abstraction with the people removed.
- **Information is Beautiful.** The 2025 winners share a trait the judges named
  directly: "perfectly crafted, visually stunning, actually insightful." Density
  is fine if every mark is doing work. A single view can hold a whole cohort if
  the encoding is disciplined.

## The metaphor, mapped to the statistics

| Survival concept | Drawn as |
|---|---|
| One patient's follow-up | A horizontal thread from diagnosis (t=0) rightward |
| Death (event) | The thread ends at a filled round terminus |
| Censoring | The thread fades out and ends in an open chevron: the patient left our view, not necessarily life |
| Kaplan-Meier curve | The step-shaped edge of the sorted weave, traced bright |
| Risk groups | The same threads, dyed by predicted risk and bundled |
| Stage to risk group to outcome flow | A braid: threads re-sorting between spines (this replaces the default Sankey) |
| SHAP explanation | Force cords: each feature is a segment pulling the patient's marker toward hazard (right) or protection (left) |
| Hazard ratios | A forest of pins on a log axis, with the ground-truth HR we embedded in the generator drawn beside each estimate |
| C-index | The pairs duel: 100 patient pairs drawn as dots, colored by whether the model ordered them correctly |
| Calibration | Tethers: predicted and observed dots joined by a cord whose length is the miscalibration |

## Canvas and color

Dark registry canvas `#0F1729` with a faint ledger grid, so threads read as
luminous. All palettes were validated computationally (OKLCH lightness band,
chroma floor, CVD-simulated separation for protanopia/deuteranopia/tritanopia,
normal-vision floor, contrast vs surface) and pass every check, including
all-pairs colorblind separation, not just adjacent pairs.

Model identity (fixed order, never cycled):

| Model | Core | Bright (hairline strokes and glows only) |
|---|---|---|
| Cox PH | `#1D9BD1` | `#4CC9F0` |
| XGBoost-AFT | `#BD811A` | `#F9C74F` |
| DeepSurv | `#8468E6` | `#B197FC` |
| Ensemble | `#E0426B` | `#FF6B8A` |

Risk strata (low to high): `#0E9DB8`, `#BD811A`, `#E0426B`. The low-risk color
is deliberately a blue-teal rather than green: green vs coral collapses under
deuteranopia (measured Delta E 5.0), blue-teal vs coral holds at 8.4.

Censored marks use muted slate `#7E92AD`. Event terminus shares the high-risk
coral. Text is ink `#E8EEF7`, muted `#93A1B8`, grid hairlines `#223046`.

The "bright" variants exist because the validated core band is calibrated for
area marks; a 1-pixel thread on near-black needs more luminance to survive.
Bright is only ever used for hairline strokes and glow halos. Fills, chips,
legends, and anything wide enough to read use core.

## Type

- Display: Fraunces (an editorial serif; carries the data-journalism register)
- Numerals and labels: IBM Plex Mono (registry, telemetry, specimen-label feel)
- Body: system sans

Figure chrome: every figure carries a mono specimen label (FIG 04 / RISK STRATA),
a Fraunces title stating the finding in words (not the chart type), and a footer
strip with cohort n, split, and seed. Annotations are written onto the canvas in
prose, Pudding-style, instead of relying on legends alone; legends still exist
as Dear Data-style keys whenever an encoding is non-obvious.

## Rules

1. No chart is shipped without being rendered and looked at.
2. Categorical hues in fixed order, never cycled. A model keeps its color in
   every figure, in the dashboard, and in the README.
3. One axis per chart. No dual-axis anywhere.
4. Numbers in figures are real pipeline outputs, never typed in by hand.
5. Every encoding that is not self-evident gets a drawn key.
