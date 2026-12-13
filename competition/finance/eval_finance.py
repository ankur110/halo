"""Scores a model on held-out financial questions with 3 seeds, in Halo's public vLLM image.

    python3 competition/finance/eval_finance.py --model Ankur110/gpt-oss-20b-finance-grpo-run2
    python3 competition/finance/eval_finance.py --model unsloth/gpt-oss-20b-BF16
    python3 competition/finance/eval_finance.py --compare <base>.jsonl <trained>.jsonl

--benchmarks ifeval also needs absl-py, langdetect, immutabledict, nltk==3.8.1 and nltk's punkt data.
"""
import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import baseline_core as core

EVAL_REPO = "Ankur110/halo-finance-eval"
BENCHMARKS = ("finqa_test", "tatqa_validation", "finqa_confirm")
ALL_BENCHMARKS = (*BENCHMARKS, "ifeval")
SEEDS = (0, 1, 2)
MAX_TOKENS = 4096


def read_hub_jsonl(repo: str, filename: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    return read_jsonl(hf_hub_download(repo, filename, repo_type="dataset"))


def load_benchmark(name: str, limit: int | None) -> tuple[list[dict], core.Task]:
    """Returns (items, task)."""
    if name == "ifeval":
        import langdetect

        langdetect.DetectorFactory.seed = 0  # makes the language check repeatable
        items = [
            {"id": f"ifeval-{row['key']}", "answer": " + ".join(row["instruction_id_list"]),
             "messages": [{"role": "user", "content": row["prompt"]}],
             "meta": {"prompt": row["prompt"], "instruction_ids": row["instruction_id_list"], "kwargs": row["kwargs"]}}
            for row in read_hub_jsonl("google/IFEval", "ifeval_input_data.jsonl")
        ]
        return items[:limit], core.TASKS["ifeval"]
    items = [
        {"id": row["id"], "answer": row["answer"], "meta": {},
         "messages": [{"role": "system", "content": core.FINQA_SYSTEM_PROMPT},
                      {"role": "user", "content": row["prompt"]}]}
        for row in read_hub_jsonl(EVAL_REPO, f"jsonl/{name}.jsonl")
    ]
    return items[:limit], core.TASKS["finqa"]


async def generate(prompt_ids: list[list[int]], seed: int) -> list[dict]:
    """One answer per prompt, with a fixed seed per request."""
    import aiohttp

    url = f"http://localhost:{core.VLLM_PORT}/v1/completions"
    limit = asyncio.Semaphore(256)

    async def one(session, index: int, ids: list[int]) -> dict:
        payload = {"model": core.SERVED_NAME, "prompt": ids, "n": 1, "temperature": 1.0, "top_p": 1.0,
                   "max_tokens": MAX_TOKENS, "seed": seed * 1_000_003 + index, "skip_special_tokens": True}
        async with limit, session.post(url, json=payload) as resp:
            body = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"vLLM returned {resp.status}: {str(body)[:500]}")
            return body["choices"][0]

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        return await asyncio.gather(*(one(session, i, ids) for i, ids in enumerate(prompt_ids)))


def evaluate(model: str, out_dir: str, seeds=SEEDS, benchmarks=BENCHMARKS, limit: int | None = None,
             checkpoint=None) -> dict:
    """Writes <model>.jsonl and <model>.summary.json. `checkpoint` is called after loading and after saving."""
    from transformers import AutoTokenizer

    core.show("EVAL", f"model      : {model}\nbenchmarks : {', '.join(benchmarks)}\nseeds      : {list(seeds)}\n"
                      f"gpu        : {core.gpu_name()}")
    tokenizer = AutoTokenizer.from_pretrained(model)
    prepared = {}
    for name in benchmarks:
        items, task = load_benchmark(name, limit)
        prepared[name] = (items, task, [core.to_token_ids(tokenizer, it["messages"]) for it in items])
        core.log(f"{name}: {len(items)} questions")
    longest = max(len(ids) for _, _, prompts in prepared.values() for ids in prompts)

    started = time.time()
    log_path = "/tmp/vllm.log"
    server = core.start_vllm(model, max_model_len=longest + MAX_TOKENS + 16, log_path=log_path)
    rows, scores = [], {}
    try:
        core.wait_for_health(server, log_path)
        core.log(f"vLLM ready after {time.time() - started:.0f}s")
        if checkpoint is not None:
            checkpoint()
        for name, (items, task, prompts) in prepared.items():
            per_seed, cut = [], 0
            for seed in seeds:
                choices = asyncio.run(generate(prompts, seed))
                rewards = []
                for item, choice in zip(items, choices, strict=True):
                    reward, _ = task.grader(choice["text"], item)
                    rewards.append(reward)
                    cut += choice.get("finish_reason") == "length"
                    rows.append({"benchmark": name, "seed": seed, "id": item["id"], "reward": reward,
                                 "answer": item["answer"], "text": choice["text"]})
                per_seed.append(sum(rewards) / len(rewards))
                core.log(f"{name} seed {seed}: {per_seed[-1]:.4f}")
            scores[name] = {
                "mean": round(statistics.mean(per_seed), 4),
                "std": round(statistics.stdev(per_seed), 4) if len(per_seed) > 1 else 0.0,
                "per_seed": [round(s, 4) for s in per_seed],
                "questions": len(items),
                "truncated": round(cut / (len(items) * len(seeds)), 4),
            }
    finally:
        server.terminate()

    summary = {"model": model, "seeds": list(seeds), "temperature": 1.0, "max_tokens": MAX_TOKENS,
               "limit": limit, "scores": scores}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = result_stem(model, benchmarks) + ("" if limit is None else f"__first{limit}")
    (out / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2))
    if checkpoint is not None:
        checkpoint()
    core.show("SCORES", "\n".join(f"{name:17s} {s['mean']:.4f} +/- {s['std']:.4f}  (seeds: {s['per_seed']}, "
                                  f"{s['questions']} questions, truncated {s['truncated']})" for name, s in scores.items()))
    return summary


def result_stem(model: str, benchmarks) -> str:
    extra = "" if tuple(benchmarks) == BENCHMARKS else "__" + "-".join(benchmarks)
    return model.strip("/").replace("/", "--") + extra


def compare(base_rows: list[dict], trained_rows: list[dict], resamples: int = 5000) -> dict:
    """Gains with a 95 % paired bootstrap interval over questions."""
    def by_question(rows: list[dict]) -> dict[str, dict[str, float]]:
        grouped: dict[str, dict[str, list[float]]] = {}
        for r in rows:
            grouped.setdefault(r["benchmark"], {}).setdefault(r["id"], []).append(r["reward"])
        return {b: {i: sum(v) / len(v) for i, v in questions.items()} for b, questions in grouped.items()}

    base, trained = by_question(base_rows), by_question(trained_rows)
    result, rng = {}, random.Random(0)
    for name in base:
        if name not in trained:
            continue
        if base[name].keys() != trained[name].keys():
            raise ValueError(f"{name}: the two files hold different questions, so they can't be compared")
        ids = sorted(base[name])
        diffs = [trained[name][i] - base[name][i] for i in ids]
        means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(resamples))
        result[name] = {
            "questions": len(ids),
            "base": sum(base[name].values()) / len(ids),
            "trained": sum(trained[name].values()) / len(ids),
            "gain": sum(diffs) / len(diffs),
            "ci95": (means[int(0.025 * resamples)], means[int(0.975 * resamples)]),
        }
    return result


def print_comparison(result: dict) -> None:
    print(f"\n{'benchmark':18s} {'questions':>9s} {'base':>8s} {'trained':>8s} {'gain':>8s}   95% interval of the gain")
    for name, r in result.items():
        low, high = r["ci95"]
        verdict = "real gain" if low > 0 else "real DROP" if high < 0 else "not clear: could be chance"
        print(f"{name:18s} {r['questions']:9d} {r['base']:8.1%} {r['trained']:8.1%} {r['gain']:+8.1%}   "
              f"[{low:+.1%}, {high:+.1%}]  {verdict}")


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score one model on the held-out finance questions (3 seeds) + IFEval.")
    parser.add_argument("--model", help="Hugging Face id or local folder of the model to score")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS), choices=ALL_BENCHMARKS)
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (quick test)")
    parser.add_argument("--out-dir", default="results/eval")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSONL", "TRAINED_JSONL"))
    args = parser.parse_args()
    if args.compare:
        print_comparison(compare(read_jsonl(args.compare[0]), read_jsonl(args.compare[1])))
    elif args.model:
        evaluate(args.model, args.out_dir, args.seeds, args.benchmarks, args.limit)
    else:
        parser.error("pass --model, or --compare with two result files")
