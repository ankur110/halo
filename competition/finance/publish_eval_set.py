"""Uploads the test set: three splits, as parquet and as the JSONL files eval_finance.py reads."""

import json

import baseline_core
from build_dataset import EVAL_REPO, OVERLAP_DROP_FRACTION, TRAIN_REPO, log, shingles, user_text

CARD = """---
license: other
task_categories: [question-answering]
language: [en]
tags: [finance, evaluation, white-circle-halo-competition]
configs:
- config_name: default
  data_files:
{files}
---
# Financial numeric reasoning: held-out eval set

Made for the **White Circle Halo Competition**. It scores
[{user}/gpt-oss-20b-finance-grpo-run2](https://huggingface.co/{user}/gpt-oss-20b-finance-grpo-run2) against its base model.
No question here was trained on. From the [training set](https://huggingface.co/datasets/{user}/{train}), every prompt was
removed that has 30 % or more of its 13-word sequences in `finqa_test` or `tatqa_validation`. From `finqa_confirm`, every
question was removed that has 30 % or more of its own sequences in the training set. `shares_text_with_train` marks the
test questions that the second, reverse check would also flag, so a stricter score can be computed.

| Split | Questions | What it is |
|---|---|---|
{rows}

`prompt` is the user message, `answer` the gold answer, `id` the source dataset's id. `jsonl/` holds the same rows as plain files.

Sources: FinQA (Chen et al., 2021) via `ChanceFocus/flare-finqa`; TAT-QA (Zhu et al., 2021) via `next-tat/TAT-QA`.
See each original dataset for its license and terms.
"""


def publish(hub_user: str) -> dict:
    from datasets import Dataset, DatasetDict, load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    if (who := api.whoami()["name"]) != hub_user:
        raise SystemExit(f"the HF token belongs to {who!r}, not {hub_user!r}")
    trained_on = set().union(*(shingles(r["prompt"]) for r in load_dataset(f"{hub_user}/{TRAIN_REPO}", split="train")))

    def shares_a_report(item: dict) -> bool:
        own = shingles(user_text(item))
        return len(own & trained_on) >= OVERLAP_DROP_FRACTION * max(1, len(own))

    splits = {
        "finqa_test": baseline_core.load_finqa(10**9, 0, split="test"),
        "tatqa_validation": baseline_core.load_tatqa(10**9, 0, split="validation"),
        "finqa_confirm": baseline_core.load_finqa(10**9, 0, split="valid"),
    }
    rows = {}
    for name, items in splits.items():
        flagged = [shares_a_report(it) for it in items]
        log(f"{name}: {sum(flagged)} of {len(items)} questions share text with the training set (reverse check)")
        rows[name] = [
            {"prompt": user_text(it), "answer": it["answer"], "source": name, "id": str(it["id"]), "shares_text_with_train": flag}
            for it, flag in zip(items, flagged, strict=True)
            if not (flag and name == "finqa_confirm")
        ]

    repo = f"{hub_user}/{EVAL_REPO}"
    DatasetDict({name: Dataset.from_list(r) for name, r in rows.items()}).push_to_hub(repo, private=True)
    for name, r in rows.items():
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in r)
        api.upload_file(path_or_fileobj=text.encode(), path_in_repo=f"jsonl/{name}.jsonl", repo_id=repo, repo_type="dataset")
    about = {"finqa_test": "FinQA test split: the headline number", "tatqa_validation": "TAT-QA validation split, arithmetic questions",
             "finqa_confirm": "FinQA validation split; not looked at while the model was developed"}
    card = CARD.format(
        user=hub_user, train=TRAIN_REPO,
        files="\n".join(f"  - split: {n}\n    path: data/{n}-*" for n in rows),
        rows="\n".join(f"| `{n}` | {len(r):,} | {about[n]} |" for n, r in rows.items()),
    )
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    return {name: {"questions": len(r), "flagged_ids": [row["id"] for row in r if row["shares_text_with_train"]]}
            for name, r in rows.items()}
