"""Builds the training set: keeps questions the base model answers right 1 to 7 times out of 8, then drops overlap with the
test questions, duplicates and overlong prompts. Run it with dataset_modal.py.
"""

import argparse
import collections
import json
import re
from pathlib import Path

import baseline_core

FILTER_MODEL = "unsloth--gpt-oss-20b-BF16"
SOURCES = {
    "finqa": (6251, baseline_core.load_finqa),
    "tatqa": (5553, baseline_core.load_tatqa),
    "convfinqa": (8891, baseline_core.load_convfinqa),
}
K = 8
SHINGLE_WORDS = 13
OVERLAP_DROP_FRACTION = 0.30
DATA_DIR = Path(__file__).parent / "data"
TRAIN_REPO = "halo-finance-grpo-train"
EVAL_REPO = "halo-finance-eval"


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def correct_counts(source: str, n_items: int, results_dir: str | None) -> dict[str, int]:
    """Question id -> number of right answers out of 8."""
    name = f"{source}__{FILTER_MODEL}__n{n_items}_k{K}.jsonl"
    if results_dir is not None:
        log(f"reading {results_dir}/{name} ...")
        data = (Path(results_dir) / name).read_text()
    else:
        import modal

        log(f"reading results/{name} from the Modal Volume ...")
        data = b"".join(modal.Volume.from_name("halo-comp-cache").read_file(f"results/{name}")).decode()
    counts: dict[str, int] = collections.Counter()
    samples: dict[str, int] = collections.Counter()
    for line in data.splitlines():
        record = json.loads(line)
        samples[record["id"]] += 1
        counts[record["id"]] += int(record["reward"] >= 1.0)
    bad = [i for i, n in samples.items() if n != K]
    if bad:
        raise SystemExit(f"{source}: {len(bad)} ids do not have {K} samples (e.g. {bad[:3]}); is the run complete?")
    log(f"{source}: {len(samples)} questions graded")
    return {i: counts[i] for i in samples}


def shingles(text: str) -> set[int]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(words[i:i + SHINGLE_WORDS])) for i in range(max(0, len(words) - SHINGLE_WORDS + 1))}


def user_text(item: dict) -> str:
    return next(m["content"] for m in item["messages"] if m["role"] == "user")


def build(dry_run: bool, hub_user: str, max_prompt_tokens: int, results_dir: str | None, out_dir: str) -> dict:
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    train = []
    for source, (n_items, loader) in SOURCES.items():
        counts = correct_counts(source, n_items, results_dir)
        items = {it["id"]: it for it in loader(10**9, 0, split="train")}
        dist = collections.Counter(counts.values())
        log(f"{source}: correct-of-8 distribution {dict(sorted(dist.items()))}")
        kept = 0
        for item_id, correct in counts.items():
            if 1 <= correct <= K - 1:
                item = items[item_id]
                train.append({"prompt": user_text(item), "answer": item["answer"], "source": source,
                              "id": item_id, "base_correct": correct})
                kept += 1
        log(f"{source}: kept {kept} mixed questions of {len(counts)}")

    eval_sets = {
        "finqa_test": baseline_core.load_finqa(10**9, 0, split="test"),
        "tatqa_validation": baseline_core.load_tatqa(10**9, 0, split="validation"),
    }
    eval_rows = {name: [{"prompt": user_text(it), "answer": it["answer"], "source": name, "id": it["id"]}
                        for it in items] for name, items in eval_sets.items()}
    for name, rows in eval_rows.items():
        log(f"eval {name}: {len(rows)} questions")

    eval_shingles = set().union(*(shingles(r["prompt"]) for rows in eval_rows.values() for r in rows))
    eval_prompts = {r["prompt"] for rows in eval_rows.values() for r in rows}
    seen, clean, dropped = set(), [], collections.Counter()
    for row in train:
        own = shingles(row["prompt"])
        shared = len(own & eval_shingles) / max(1, len(own))
        if row["prompt"] in eval_prompts or shared >= OVERLAP_DROP_FRACTION:
            dropped[f"overlaps eval ({row['source']})"] += 1
        elif row["prompt"] in seen:
            dropped[f"duplicate prompt ({row['source']})"] += 1
        else:
            seen.add(row["prompt"])
            clean.append(row)
    log(f"overlap/duplicate drops: {dict(dropped) or 'none'}")

    tokenizer = AutoTokenizer.from_pretrained("unsloth/gpt-oss-20b-BF16")

    def prompt_tokens(prompt: str) -> int:
        messages = [{"role": "system", "content": baseline_core.FINQA_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}]
        return len(baseline_core.to_token_ids(tokenizer, messages))

    for row in clean:
        row["prompt_tokens"] = prompt_tokens(row["prompt"])
    for rows in eval_rows.values():
        for row in rows:
            row["prompt_tokens"] = prompt_tokens(row["prompt"])
    too_long = [r for r in clean if r["prompt_tokens"] > max_prompt_tokens]
    clean = [r for r in clean if r["prompt_tokens"] <= max_prompt_tokens]
    lengths = sorted(r["prompt_tokens"] for r in clean)
    log(f"dropped {len(too_long)} train prompts over {max_prompt_tokens} tokens; kept prompt tokens: "
        f"median {lengths[len(lengths) // 2]}, p99 {lengths[int(len(lengths) * 0.99)]}, max {lengths[-1]}")
    for name, rows in eval_rows.items():
        over = sum(r["prompt_tokens"] > max_prompt_tokens for r in rows)
        log(f"eval {name}: {over} prompts over {max_prompt_tokens} tokens (kept; the eval harness has no limit)")

    by_source = collections.Counter(r["source"] for r in clean)
    log(f"FINAL TRAIN SET: {len(clean)} questions {dict(by_source)}")
    example = clean[0]
    print(f"\n----- example train row ({example['source']} {example['id']}, base_correct={example['base_correct']}/8)"
          f"\n{example['prompt'][-700:]}\n----- answer: {example['answer']}\n", flush=True)

    train_ds = DatasetDict({"train": Dataset.from_list(clean)})
    eval_ds = DatasetDict({name: Dataset.from_list(rows) for name, rows in eval_rows.items()})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_ds["train"].to_parquet(out / "train.parquet")
    for name, ds in eval_ds.items():
        ds.to_parquet(out / f"eval_{name}.parquet")
    log(f"saved parquet files in {out}")

    summary = {"train": len(clean), "train_by_source": dict(by_source), "dropped": dict(dropped),
               "too_long": len(too_long), "eval": {name: len(rows) for name, rows in eval_rows.items()},
               "prompt_tokens_max": lengths[-1], "prompt_tokens_p99": lengths[int(len(lengths) * 0.99)]}
    if dry_run:
        log("dry run: nothing uploaded. Re-run with --push to upload.")
    else:
        summary["repos"] = push(train_ds, eval_ds, hub_user, dict(by_source), dict(dropped), max_prompt_tokens)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--dry-run", action="store_true", help="build and save, do not upload")
    parser.add_argument("--hub-user", default="Ankur110", help="HF account/org to push to")
    parser.add_argument("--max-prompt-tokens", type=int, default=3072,
                        help="drop prompts longer than this (must equal max_prompt_length in the training YAML)")
    parser.add_argument("--results-dir", default=None, help="folder with the filter .jsonl files (default: Modal API)")
    parser.add_argument("--out-dir", default=str(DATA_DIR), help="where the parquet files go")
    args = parser.parse_args()
    print(json.dumps(build(args.dry_run, args.hub_user, args.max_prompt_tokens, args.results_dir, args.out_dir),
                     indent=2))


def push(train_ds, eval_ds, hub_user: str, by_source: dict, dropped: dict, max_prompt_tokens: int) -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()["name"]
    if who != hub_user:
        raise SystemExit(f"the HF token belongs to {who!r}, not {hub_user!r}: fix HF_TOKEN in the huggingface-secret")
    train_repo, eval_repo = f"{hub_user}/{TRAIN_REPO}", f"{hub_user}/{EVAL_REPO}"
    train_ds.push_to_hub(train_repo, private=True)
    eval_ds.push_to_hub(eval_repo, private=True)
    sources_md = (
        "- FinQA (Chen et al., 2021), via `ChanceFocus/flare-finqa`\n"
        "- ConvFinQA (Chen et al., 2022), via `ChanceFocus/flare-convfinqa`\n"
        "- TAT-QA (Zhu et al., 2021), `next-tat/TAT-QA`, arithmetic questions only\n"
        "See each original dataset for its license and terms."
    )
    cards = {
        train_repo: f"""---
license: other
task_categories: [question-answering]
language: [en]
tags: [finance, reinforcement-learning, grpo, white-circle-halo-competition]
---
# Financial numeric reasoning: GRPO training set

Made for the **White Circle Halo Competition**: online GRPO training of `openai/gpt-oss-20b` with
[Halo](https://github.com/whitecircle/halo).

Questions over financial reports (text + tables) whose answer is a number. Only questions where
`unsloth/gpt-oss-20b-BF16` answered **1 to 7 of 8** samples correctly (temperature 1.0, numeric match within 1 %,
percent written either way) are kept: GRPO learns nothing from questions a model always or never solves.

- Rows: {sum(by_source.values())} {by_source}
- Dropped for overlap with the eval set (13-word sequences, >= 30 % shared) or duplicates: {dropped or 'none'}
- Prompts over {max_prompt_tokens} gpt-oss tokens removed.
- Columns: `prompt`, `answer`, `source`, `id`, `base_correct` (of 8), `prompt_tokens`.
- Eval set (never trained on): [`{eval_repo}`](https://huggingface.co/datasets/{eval_repo}).

Sources:
{sources_md}
""",
        eval_repo: f"""---
license: other
task_categories: [question-answering]
language: [en]
tags: [finance, evaluation, white-circle-halo-competition]
---
# Financial numeric reasoning: held-out eval set

Made for the **White Circle Halo Competition**. Never used for training; training rows sharing >= 30 % of their
13-word sequences with any row here were removed from the training set.

- `finqa_test`: the FinQA test split ({len(eval_ds['finqa_test'])} questions)
- `tatqa_validation`: TAT-QA validation, arithmetic questions ({len(eval_ds['tatqa_validation'])} questions)

Sources:
{sources_md}
""",
    }
    for repo, card in cards.items():
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
        log(f"pushed https://huggingface.co/datasets/{repo} (private)")
    return [train_repo, eval_repo]


if __name__ == "__main__":
    main()
