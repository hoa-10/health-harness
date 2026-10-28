# MetaGPT wearable-QA runner

The runner reads exactly two benchmark inputs:

```text
data/vague_qa/all_users.jsonl
data/wearable_users/daily.parquet
```

It runs every question with MetaGPT. There are no CLI arguments and no
per-user CSV files.

## Run

From the repository root:

```bash
python scripts/run_framework_agent.py
```

The local OpenAI-compatible endpoint defaults to:

```text
LLM_BASE_URL=http://127.0.0.1:8080/v1
LLM_API_KEY=sk-1
LLM_MODEL=gpt-4
LLM_THINK=0
```

Override those environment variables only when needed.

## Tools

MetaGPT receives two read-only tools:

1. `inspect_parquet(file_path, user_id)`
2. `summarize_metric(file_path, user_id, metric, start_date, end_date, operation, ...)`

The tools filter `daily.parquet` by `user_id`; an agent never needs a generated
`user_NNN.csv` file.

## Results and resume

Each model response ends with exactly three plain-text fields such as:

```text
ANSWER: B
METRIC: steps
DATE_RANGE: 2024-01-01 to 2024-01-31
```

For comparison questions, multiple inclusive ranges are separated by
semicolons on the `DATE_RANGE` line. Python parses that line into a
`date_ranges` list.

Python validates the label and appends one record per question/framework to:

```text
work_runs/framework_comparison.jsonl
```

`RESUME = True` by default. Successful records containing `answer`, `metric`,
and `date_ranges` are skipped when the script is run again. Older success
records without all three fields, and error records, are retried.

Gold fields such as `answer`, `gold_query`, and `gold_values` are never included
in the agent prompt.
