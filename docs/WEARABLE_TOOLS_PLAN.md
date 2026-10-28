# Wearable tool layer and per-agent tool assignment

## Findings that shape the design

- None of the listed tools existed as code; they are implemented here.
- Input is WearableQA "row" text: `USER PROFILE`, `SENSOR DATA` (one line per
  day, ~516 days, display names such as `Active Cal`, `Sleep(h)`), `BLOOD
  BIOMARKER PANEL` (17 markers), optional `COHORT REFERENCE` (5 metrics),
  `QUESTION`, `OPTIONS` (A–J). The "most recent 28-day window" is the last 28
  calendar days of the record; everything before it is history.
- Questions name metrics canonically (`active_burn`, `avg_stress_level`,
  `bed_time_std`, ...): `resolve_metric` maps the 16 display names, canonical
  names and common synonyms onto one id, and every tool resolves through it.
- Tool groups are functional, agents were domain-based: cross-signal (D) and
  health inference (E) belong to no single domain, so two agents are added.

## Data layer (`dsh_py/wearable/`)

- `data.py`: metric registry (16 metrics, unit, domain), `resolve_metric`,
  `parse_wearable_input(text) -> WearableBundle | None`, compact rendering.
- `stats.py`: stdlib statistics (median/nMAD, Spearman, Theil–Sen,
  Mann–Kendall, binary segmentation, least squares).
- `analysis.py`: one pure function per tool, returning plain dicts with the
  computed numbers and a label from the dataset's own vocabulary.
- `knowledge.py`: blood thresholds, evidence base, recommendation ladder,
  option-screen rules.
- `tools.py`: ToolDefinitions grouped A–F; a registry is built for an allowed
  tool set and an allowed metric set (an agent's domain = its permission).

The parsed bundle lives in `RunState.input.data`. The model sees the question,
profile, blood panel and cohort reference, but the 500 raw sensor lines are
replaced by a one-paragraph description (days, span, metrics): the tools read
the data, which keeps every request inside a 32k context. Jev routes on the
question and option text only, not the data.

## Who gets which tools

| Run / agent | Tools | Metrics |
|---|---|---|
| easy (no plan) | A, B, C + option_screen, match_label_to_option | all |
| medium (no plan) | A, B, C, D, E + option tools, get_baselines, run_python | all |
| hard `activity_agent` | A, B, C, get_baselines | activity domain |
| hard `sleep_agent` | A, B, C, get_baselines | sleep domain |
| hard `cardio_agent` | A, B, C, get_baselines, fitness_profile | cardio domain |
| hard `correlation_agent` (new) | A, D | all |
| hard `clinical_agent` (new) | profile/cohort/summarize/cohort_position, E | all |
| hard `code_agent` (was `general`) | A, run_python, make_chart | all |
| hard `dashboard_agent` | none | — |
| hard writer | option_screen, match_label_to_option | — |

Domains: activity = steps, active_burn, bmr_burn, exercise_count,
exercise_hours, exercise_mets, exercise_avg_hr; sleep = sleep_duration,
sleep_efficiency, deep_percentage, rem_percentage, bed_time_std; cardio = rhr,
hrv, avg_stress_level, vo2max.

Not built: `search_memory` (needs the long-term memory deferred to v3);
`get_baselines` derives baselines from the record's own history instead.

## Multiple-choice output

When the input has options, every answering agent ends with `Answer: <letter>`;
code extracts it into `RunState.choice`.

## Calibration against WearableQA (deterministic tools, no LLM)

> **Legacy/reproduction only:** the calibrated tools below remain implemented so
> old experiments can be reproduced, but they are excluded from every Harmness
> agent and from the final writer. Current agents use neutral data/statistics
> tools plus raw `correlation_table` / `pairwise_correlations`, which return
> coefficients and overlap counts without fitted labels or option matching.

Each data tool's definition was fitted to the benchmark's own answers: the tool
label mapped straight to an option, scored over every question of its category.

| Category (n) | First definition | Calibrated | What decided it |
|---|---|---|---|
| excursion_count (600) | 59% | 100% | count only: 0 / 1-2 / 3-4 / 5+ / nearly all second-half days |
| anomaly_episodes (212) | 41% | 99% | usual range = history median +- 2 nMAD; episode = >= 2 consecutive days outside |
| signed_correlation (774) | 72% | 96% | lag-0 Spearman decides when abs(r) >= 0.3, else the strongest other lag |
| trend_shape (235) | 43% | 94% | weekly means in SD units: end-to-end change vs middle-vs-ends bend |
| strongest_pair (270) | 43% | 85% | only metrics recorded on all 28 window days |
| recovery_time (447) | 22% | 82% | baseline = first 7 window days (median, SD); recovered = within 1 SD for 2 days |
| cross_signal_prediction (258) | 0% | 60% | target never recorded: sign-adjusted linked signals (stress ~ +RHR, -HRV, ...) |
| strongest_triplet (106) | 14% | 54% | weakest-pair abs(r) among fully recorded metrics |

Health-reasoning categories (phenotype, differential, prognosis, recommendation,
cohort framing) depend on the answering model with group E tools and are not
scored here.

## Live check (Jev routing + local Qwen3.5-9B + tools)

signal_summary (easy) and excursion_count (medium): correct with one tool call
each, 13-30 s. signed_correlation (escalated to hard): correct through planner
-> correlation_agent -> writer, ~6.5 min locally.

## Evidence agent (fixed-flow DAG node, replaces the static `evidence_lookup`)

The planner adds an `evidence_agent` task, with `evidence_query: {signals, outcome,
population}`, when an answer needs literature or guideline support. The node is not a
free agent and has no tools; code runs the same steps every time
(`dsh_py/evidence/pipeline.py`):

1. cache: `~/.dsh_py/evidence_cache.sqlite` (override `DSH_EVIDENCE_CACHE`), key = normalised
   query, 180-day age; only complete verified results are stored.
2. search: PubMed E-utilities and Europe PMC (signal and outcome required in title/abstract,
   evidence designs only) plus a pinned guideline library fetched verbatim from PubMed
   (`archive/legacy_scripts/build_guidelines.py`: WHO 2020 physical activity, AASM/SRS sleep duration, AHA Life's
   Essential 8). Hosts outside the whitelist are refused in code.
3. judge: credibility by code from publication type (guideline / meta-analysis / systematic
   review 5, RCT 4, cohort / review 3, case report 1, editorial 0); relevance and a supporting
   quote by the run's `node` model; code requires the outcome to be named and the quote to be
   verbatim; credibility x relevance, top 5; none left -> `no_verified_evidence`.
4. summary: 3-5 sentences, every one cited with a verified id (code-checked, one retry).

Children and the writer receive the cited evidence; the writer must keep the [id]s, and
numbers from verified evidence count as grounded. Live check (Qwen3.5-9B judge, real
PubMed): "daily step count -> cardiovascular disease" kept 4 systematic reviews / meta-analyses
and the AHA guideline, all quotes verbatim, 4 cited sentences; ~100 s live, 0.0 s from cache.
