# Public benchmark tasks

`tasks_public.json` holds 40 problems taken verbatim from a public
benchmark, so the harness can also be measured on tasks nobody involved in
this project wrote.

- **Dataset:** GSM8K (Grade School Math 8K), test split (1,319 problems).
  This file holds the first 40 problems in published order.
- **Publisher:** OpenAI.
- **Source:** https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
  (repository: https://github.com/openai/grade-school-math, MIT license)
- **Conversion:** each task's reference answer is the exact final number
  after `####` in the dataset's worked solution, checked by the harness
  `numeric` validator with tolerance 0. The prompt is the dataset question
  plus the harness instruction "Answer with just the number.", the same
  convention as the arithmetic tasks in `tasks.json`.

Run it with:

```bash
.venv/bin/python -m harness.run_benchmark --mode both --provider mock \
    --tasks benchmark/tasks_public.json --fresh-cache
```

`tasks.json` (the original 50 hand written tasks) is unchanged.
