# Financial numeric QA with gpt-oss-20b

The code behind this submission. The reward itself is in `halo/rewards/graders/verifiable.py`; its tests are in
`tests/cpu/grpo/test_rlvr_accuracy_reward.py`.

| File | What it does | Runs on |
|---|---|---|
| `eval_finance.py` | Scores one model with 3 seeds; `--compare` prints gains with 95 % intervals | 1 GPU, Halo's vLLM image |
| `analyze_results.py` | The stricter score without shared reports, and the kinds of wrong answers | CPU |
| `configs/gptoss-20b-finance-grpo.yaml` | The training config | |
| `hf_jobs/hf_jobs.sh` | Starts and controls the training jobs | Hugging Face Jobs |
| `baseline_core.py` | Task loaders, graders and generation, shared by the model comparison, the filter and the evaluation | 1 GPU |
| `build_dataset.py` | Filters the questions, removes overlap with the evaluation set, builds the training set | CPU |
| `publish_eval_set.py` | Builds the evaluation set and marks questions that share text with the training set | CPU |
| `baseline_modal.py`, `dataset_modal.py`, `eval_modal.py` | Run the files above on Modal | Modal |
| `measurements/` | Score summaries of every evaluation, and per-step training metrics | |
| `instruction_following_eval/` | Google's IFEval checker (Apache-2.0, google-research commit e6890f8) | |

## Evaluate

```bash
python3 competition/finance/eval_finance.py --model unsloth/gpt-oss-20b-BF16 --out-dir /tmp/halo-eval
python3 competition/finance/eval_finance.py --model Ankur110/gpt-oss-20b-finance-grpo-run2 --out-dir /tmp/halo-eval
python3 competition/finance/eval_finance.py --compare /tmp/halo-eval/unsloth--gpt-oss-20b-BF16.jsonl \
    /tmp/halo-eval/Ankur110--gpt-oss-20b-finance-grpo-run2.jsonl
```

## Rebuild the data and the model

1. **Filter.** `modal run --detach competition/finance/baseline_modal.py --model unsloth/gpt-oss-20b-BF16 --task finqa --n-items 6251`,
   then the same with `--task tatqa --n-items 5553` and `--task convfinqa --n-items 8891`. Each answers every question 8 times.
2. **Build.** `modal run competition/finance/dataset_modal.py --push`, then `--publish-eval`.
3. **Train.** Put a Hugging Face token with write and Jobs permission in `.env` as `HF_TOKEN=...`, set `OWNER` to your user name, and run
   `hf_jobs.sh server`, then `hf_jobs.sh train`. It uses three H200s for about 3 hours.

In `measurements/`:

- `sweep__`: four base models compared on 200 questions per task, 8 answers each
- `filter__`: gpt-oss-20b on the whole training sets, 8 answers per question
- `dev__`: evaluations made while the model was developed, and the first scoring of `finqa_confirm`
- no prefix: the final runs of `eval_finance.py`. The one ending in `-exact` is the model trained for 40 steps with the original reward
- `training_curves.json`: one row per training step of all three runs
