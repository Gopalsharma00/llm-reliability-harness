# LLM Reliability Harness

An agentic, self correcting reliability harness for large language model
outputs. A raw model answer is never trusted on its own: every response is
checked by deterministic validators, compared semantically with a reference
answer, and scored by an LLM critic. The three signals combine into a single
reliability score. When an answer falls short, the harness feeds the exact
failure reasons back to the model and retries, and only answers that clear a
high reliability bar are cached for reuse.

## Why

Single shot LLM calls fail in boring, detectable ways: wrong numbers,
malformed JSON, ignored format constraints, answers that drift from what was
asked. Most of those failures are cheap to detect automatically, and a model
given specific feedback ("your JSON had a prose wrapper", "the number does
not match") usually fixes them on the next attempt. This project measures
how much that loop actually helps, by comparing a baseline (one raw call,
validation only) against the full harness on the same 50 task benchmark.

## Architecture

```
task prompt
    |
    v
[cache lookup] --hit--> stored response (only scores >= 0.80 are stored)
    | miss
    v
[model call] -> [deterministic validators] --+
              -> [semantic similarity] -------+--> reliability score
              -> [LLM critic] ----------------+
    |
    +-- pass (all checks pass and reliability >= 0.70) --> done, maybe cache
    |
    +-- fail --> append validation errors + critic feedback --> retry
                 (up to 3 retries)
```

Components, all under `harness/`:

- `providers.py` - one interface, three providers: Groq (OpenAI compatible
  API, model `llama-3.1-8b-instant`), OpenRouter (configurable model), and a
  deterministic `MockProvider` for offline tests and demos. The mock returns
  canned answers; a scripted subset of tasks first receives a deliberately
  wrong or malformed answer so the retry loop visibly fixes it.
- `validators.py` - deterministic checks: JSON validity and required keys,
  numeric answer extraction and comparison, required/forbidden substrings,
  regex constraints, length constraints, exact match, and Python syntax.
  Each benchmark task carries its own validator config.
- `similarity.py` - semantic similarity between a response and the reference
  answer. Pluggable backend: sentence-transformers embeddings
  (`all-MiniLM-L6-v2`, in `requirements.txt`) are primary; if the package
  or the model cannot load, it falls back automatically to scikit-learn
  TF-IDF cosine similarity. Every run records which backend actually ran,
  in the console output and in the results JSON (`similarity_backend`).
- `critic.py` - an LLM critic that scores a response against the reference
  with a fixed rubric and returns a 0 to 1 score plus a short critique.
  With the mock provider the critic is deterministic.
- `cache.py` - SQLite cache. Only responses with reliability at or above
  0.80 are stored, keyed by a hash of the task prompt plus its validator
  config. Hits return the stored response, its score, and the measured
  lookup latency.
- `runner.py` - the orchestration loop described above, plus a baseline
  mode (single raw call, validation only) for comparison.
- `metrics.py` - aggregate metrics: success rate, average reliability,
  autonomous error recovery rate (share of initially failing tasks that end
  passing), average retries per query, average latency, cache hit rate, and
  cached vs live latency.
- `run_benchmark.py` - the CLI described below.

Reliability score weighting (harness mode):

```
reliability = 0.45 * validation score (fraction of checks passed)
            + 0.30 * semantic similarity
            + 0.25 * critic score
```

A task passes when every deterministic check passes and reliability is at
least 0.70. Baseline mode scores reliability as the validation fraction
only, since it uses no similarity or critic signals.

## Benchmark

`benchmark/tasks.json` holds 50 tasks across five categories: factual QA,
arithmetic and word problems, short code generation (checked by syntax and
required tokens), summarization with word and keyword constraints, and
instruction following with format constraints (JSON only output, exact word
counts, casing, list formats). Every task has a reference answer, and the
test suite verifies each reference passes its own validators.

`benchmark/tasks_public.json` holds 40 problems taken verbatim from the
public GSM8K test set (OpenAI's grade school math benchmark), so the
harness can also be measured on tasks nobody involved in this project
wrote. Each reference is the dataset's exact final numeric answer, checked
with tolerance 0. Source, license, and conversion notes are in
`benchmark/PUBLIC_TASKS.md`. Select it with `--tasks
benchmark/tasks_public.json`.

## Setup

```bash
cd llm-reliability-harness
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run the tests

```bash
.venv/bin/python -m pytest
```

## Run the mock demo (offline, no API key needed)

```bash
.venv/bin/python -m harness.run_benchmark --mode both --provider mock --fresh-cache
```

Mock results are labelled `MOCK` in the printed summary and in the results
JSON. They demonstrate the mechanics of the loop (the mock is scripted so
roughly a third of tasks fail their first attempt and then recover); they
are not evidence about any real model.

Running the harness mode a second time without `--fresh-cache` serves
previously cached tasks from SQLite, which shows up as cache hits with
near zero latency.

## Run the real benchmark

```bash
export GROQ_API_KEY=<your key>
.venv/bin/python -m harness.run_benchmark --mode both --provider groq --fresh-cache
```

OpenRouter works the same way with `OPENROUTER_API_KEY` set and
`--provider openrouter` (model configurable via `OPENROUTER_MODEL`).
Results land in `results/` as a timestamped JSON plus `results/latest.json`.

## Model comparison

Any run can name its model with `--model`, and the results JSON records
the provider, the model, and the similarity backend that actually ran.
`harness.compare` places two run files side by side on the headline
numbers: baseline success, harness success, recovered tasks, and average
retries.

The standard comparison on Groq is the first live run's model,
`openai/gpt-oss-20b`, against `openai/gpt-oss-120b`, the confirmed second
model for this project (verified available on the Groq account used here;
the account does not offer `llama-3.1-8b-instant`):

```bash
export GROQ_API_KEY=<your key>
.venv/bin/python -m harness.run_benchmark --mode both --provider groq \
    --model openai/gpt-oss-20b --fresh-cache
.venv/bin/python -m harness.run_benchmark --mode both --provider groq \
    --model openai/gpt-oss-120b --fresh-cache
.venv/bin/python -m harness.compare results/<run_a>.json results/<run_b>.json
```

Live results, 5 December 2026, Groq, embeddings backend
(sentence-transformers) active in all four runs. Full run files are in
`results/` (`results_groq_20261205T095335Z.json`,
`results_groq_20261205T102041Z.json`, `results_groq_20261205T100614Z.json`,
`results_groq_20261205T101148Z.json`).

On the 50 hand written tasks:

| Metric | groq / openai/gpt-oss-20b | groq / openai/gpt-oss-120b |
|---|---|---|
| Baseline success | 96.0% (48/50) | 78.0% (39/50) |
| Harness success | 98.0% (49/50) | 100.0% (50/50) |
| Recovered tasks (harness) | 6 of 7 initially failing | 11 of 11 initially failing |
| Average retries (harness) | 0.18 per task | 0.22 per task |
| Tasks | 50 | 50 |
| Similarity backend | sentence-transformers | sentence-transformers |

On the 40 GSM8K problems (`benchmark/tasks_public.json`):

| Metric | groq / openai/gpt-oss-20b | groq / openai/gpt-oss-120b |
|---|---|---|
| Baseline success | 97.5% (39/40) | 97.5% (39/40) |
| Harness success | 100.0% (40/40) | 100.0% (40/40) |
| Recovered tasks (harness) | 0 of 0 initially failing | 0 of 0 initially failing |
| Average retries (harness) | 0.00 per task | 0.00 per task |
| Tasks | 40 | 40 |
| Similarity backend | sentence-transformers | sentence-transformers |

The 120b baseline is the interesting case: the larger model failed 11 of
the 50 hand written tasks on first pass, 10 of them the entire code
generation category (its answers failed the code validator on output
format), and the harness recovered every one of the 11. GSM8K, by contrast, is near ceiling for both models, so
it shows little separation.

## Dashboard

```bash
.venv/bin/streamlit run dashboard/app.py
```

Shows the latest run's summary metrics, a per category breakdown, and a per
task table with reliability scores, attempts, and recovery status.

## A note on numbers

No benchmark numbers are hardcoded anywhere in this project, in code or in
this README. Any figures come only from benchmark runs you execute
yourself; they are written to `results/` (timestamped JSON plus
`results/latest.json`) and marked with the provider and model used and
whether the run was a mock. Mock figures demonstrate the mechanics of the
loop only. Live figures depend on the model, the provider account, and the
run; expect small variations between runs.
