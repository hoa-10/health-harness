# Selectable health agents

## Input and execution

`run_task(task, tier="hard", provider=...)` receives the user's question and
health data together in `task`. The hard tier runs the planner pipeline in
`dsh_py/orchestration/planned.py`: the planner builds a task DAG and assigns each task
one agent from the catalog in `dsh_py/orchestration/agents.py` (`general`,
`activity_agent`, `sleep_agent`, `cardio_agent`, `dashboard_agent`). The
agents are options, not a fixed sequence: a plan uses only the agents the
request needs, and an agent may run several tasks.

The plan is validated by code (structure, known agents, dashboard rules) and
by the Jev plan judge, with at most one re-plan. Independent tasks run in
parallel, limited by the provider. Each findings task returns the shared
structured reply (`parse_findings_reply`); a `dashboard_agent` task must
depend on the tasks it displays and receives only their fact catalog and gaps,
never the raw input or numeric values. A writer turns the fact table into the
answer, checked by code and the Jev output judge.

Easy and medium questions retain the single-agent path.

## Agent contracts

| Agent | Responsibility | Required source data |
|---|---|---|
| `activity_agent` | Steps, activity time, exercise sessions, energy, heart rate during activity, METs | Recorded or validated derived activity fields; calories/METs need a stated method and personal inputs |
| `sleep_agent` | Duration, efficiency, regularity, awakenings, stage estimates | Night boundaries and sleep/wake or validated stage labels |
| `cardio_agent` | Resting heart rate, named HRV metric, recovery, stress estimate, VO₂max | Pulse/PPG features with signal quality and comparable baseline; VO₂max needs a validated estimate |
| `dashboard_agent` | Select components and bind data references | Validated specialist facts and gaps only |

Specialists return `complete`, `partial`, or `unavailable`, structured findings,
and specific missing items. A missing measure stays a gap; it is never
substituted with a reference value. Numeric display values live in `value`,
`series`, or `intervals`, not model-written labels.
Each specialist also receives the shared medical-safety prompt.

Dashboard output is JSON with `components`. The allowed types are `kpi_tile`,
`status_badge`, `trend_line`, `bar_chart`, `stacked_bar`, `timeline`,
`insight_card`, and `data_gap_notice`. Every ordinary component references a
fact of the dashboard task's parents (`<task_id>.<finding_id>`); a gap notice references a parent task id.
Code rejects unknown component types, invented references, numeric titles,
and chart components without suitable series or interval data. The frontend
resolves references and renders the UI; no LLM-written HTML or JavaScript is
executed.

## Scientific limits

The WHO adult aerobic activity recommendation is 150–300 minutes of moderate
or 75–150 minutes of vigorous activity weekly. Exercise-session duration is
not automatically the same as minutes at those intensities. The AASM/SRS
adult sleep consensus supports at least 7 hours per night. Consumer wearable
sleep stages are estimates and vary in accuracy. Resting heart rate context
and HRV interpretation require recording conditions and personal context;
there is no single universal HRV cutoff. A PPG-derived stress score and a
wearable VO₂max estimate must not be presented as clinical measurements.

References:

- WHO, *Guidelines on physical activity and sedentary behaviour* (2020): https://www.who.int/publications/i/item/9789240015128
- AASM/SRS, adult sleep duration consensus: https://aasm.org/resources/pdf/adultsleepdurationmethods.pdf
- American Heart Association, resting heart rate: https://www.heart.org/en/health-topics/high-blood-pressure/the-facts-about-high-blood-pressure/all-about-heart-rate-pulse
- Wearable sleep-stage validation against polysomnography: https://pubmed.ncbi.nlm.nih.gov/36016077/
- INTERLIVE review of wearable VO₂max estimates: https://pubmed.ncbi.nlm.nih.gov/35072942/

## Verification

Tests cover malformed specialist replies, unavailable data, invalid dashboard
references, data-only handoff to the dashboard, and the hard route. The suite
uses fake model responses; it does not prove the accuracy of a specific
wearable algorithm or a live local model.
