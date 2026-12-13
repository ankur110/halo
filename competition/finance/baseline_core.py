"""Task loaders, graders, vLLM serving and generation.

    python3 baseline_core.py --model unsloth/gpt-oss-20b-BF16 --task finqa,ifeval --n-items 200

signal_rate in the output is the share of prompts with both right and wrong answers.
"""

import argparse
import asyncio
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

VLLM_PORT = 8000
SERVED_NAME = "policy"
LINE = "=" * 100


def log(msg: str) -> None:
    print(f"[baseline] {msg}", flush=True)


def show(title: str, text: str, head: int = 1200, tail: int = 600) -> None:
    if len(text) > head + tail:
        text = text[:head] + f"\n   ... [{len(text) - head - tail} characters cut] ...\n" + text[-tail:]
    print(f"{LINE}\n[baseline] {title}\n{LINE}\n{text}\n{LINE}", flush=True)


_BOXED_TOKEN = "\\boxed{"


def extract_last_boxed(text: str) -> str | None:
    """Same as halo/rewards/graders/matching.py."""
    open_braces: list[int | None] = []
    best_start = -1
    best: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if text.startswith(_BOXED_TOKEN, index):
                index += len(_BOXED_TOKEN)
                open_braces.append(index)
            elif text.startswith(_BOXED_TOKEN, index + 1):
                index += 1
            else:
                index += 2
            continue
        if char == "{":
            open_braces.append(None)
        elif char == "}" and open_braces:
            start = open_braces.pop()
            if start is not None and start > best_start and text[start:index].strip():
                best_start, best = start, text[start:index]
        index += 1
    return best


def halo_strict_accuracy(completion: str, answer: str) -> float:
    """Halo's original text-match reward."""
    extracted = (extract_last_boxed(completion) or "").strip()
    gt = str(answer)
    if "####" in gt:
        gt = gt.rsplit("####", 1)[-1]
    gt = gt.strip().replace(",", "").replace("$", "")
    extracted = extracted.replace(",", "").replace("$", "")
    return 1.0 if extracted and extracted == gt else 0.0


def final_answer_text(text: str) -> str:
    """Drops the reasoning part of the reply."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    if "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[-1].strip()
    return text.strip()


def grade_dapo(text: str, item: dict) -> tuple[float, dict]:
    return halo_strict_accuracy(text, item["answer"]), {}


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_number(text: str) -> float | None:
    """First number in the text, or None."""
    cleaned = text.replace(",", "").replace("$", "").replace("\\%", "%").replace("\\!", "")
    match = _NUMBER_RE.search(cleaned)
    return float(match.group()) if match else None


def grade_finqa(text: str, item: dict) -> tuple[float, dict]:
    """Right within 1 %. FinQA writes percents both ways, so x100 and /100 count too."""
    strict = halo_strict_accuracy(text, item["answer"])
    boxed = extract_last_boxed(text)
    gold = item["answer"].strip().lower()
    if boxed is None:
        return 0.0, {"halo_strict_accuracy": strict}
    if gold in ("yes", "no"):
        word = re.sub(r"[^a-z]", "", boxed.lower())
        return float(word == gold), {"halo_strict_accuracy": strict}
    pred = parse_number(boxed)
    try:
        target = float(gold)
    except ValueError:
        return 0.0, {"halo_strict_accuracy": strict}
    if pred is None:
        return 0.0, {"halo_strict_accuracy": strict}
    ok = any(abs(cand - target) <= max(0.01 * abs(target), 1e-6) for cand in (pred, pred / 100, pred * 100))
    return float(ok), {"halo_strict_accuracy": strict}


def grade_ifeval(text: str, item: dict) -> tuple[float, dict]:
    """Right only if every instruction is followed."""
    from instruction_following_eval import instructions_registry

    reply = final_answer_text(text)
    followed = []
    for instruction_id, kwargs in zip(item["meta"]["instruction_ids"], item["meta"]["kwargs"], strict=True):
        checker = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        checker.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
        args = checker.get_instruction_args()
        if args and "prompt" in args:  # some checks need the prompt itself
            checker.build_description(prompt=item["meta"]["prompt"])
        followed.append(bool(reply) and bool(checker.check_following(reply)))
    return float(all(followed)), {"instruction_acc": sum(followed) / len(followed)}


MATH_SYSTEM_PROMPT = "Solve the problem step by step and put your final numeric answer in \\boxed{}."
FINQA_SYSTEM_PROMPT = (
    "Answer the financial question using the given context. Reason step by step, then put only the final "
    "answer in \\boxed{}: a number (no units), or yes/no for a yes/no question."
)


def _sample(ds, n_items: int, seed: int):
    return ds.shuffle(seed=seed).select(range(min(n_items, len(ds))))


def load_dapo(n_items: int, seed: int, split: str = "train") -> list[dict]:
    from datasets import load_dataset

    ds = _sample(load_dataset("open-r1/DAPO-Math-17k-Processed", "en", split=split), n_items, seed)
    return [{"id": f"dapo-{i}",
             "messages": [{"role": "system", "content": MATH_SYSTEM_PROMPT},
                          {"role": "user", "content": row["prompt"]}],
             "answer": str(row["solution"]), "meta": {}}
            for i, row in enumerate(ds)]


def _flare_items(ds) -> list[dict]:
    """FinQA and ConvFinQA share this format."""
    items = []
    for row in ds:
        query = re.sub(r"\s*Answer:\s*$", "", row["query"])
        items.append({"id": str(row["id"]),
                      "messages": [{"role": "system", "content": FINQA_SYSTEM_PROMPT},
                                   {"role": "user", "content": query}],
                      "answer": str(row["answer"]), "meta": {}})
    return items


def load_finqa(n_items: int, seed: int, split: str = "train") -> list[dict]:
    from datasets import load_dataset

    return _flare_items(_sample(load_dataset("ChanceFocus/flare-finqa", split=split), n_items, seed))


def load_convfinqa(n_items: int, seed: int, split: str = "train") -> list[dict]:
    """Only the train split has the earlier answers filled in."""
    from datasets import load_dataset

    if split != "train":
        raise ValueError("convfinqa: only the train split has the dialogue history filled in")
    return _flare_items(_sample(load_dataset("ChanceFocus/flare-convfinqa", split=split), n_items, seed))


_TATQA_UNIT_HINT = {
    "thousand": "Give the number in thousands, the unit used by the source; do not convert it.",
    "million": "Give the number in millions, the unit used by the source; do not convert it.",
    "billion": "Give the number in billions, the unit used by the source; do not convert it.",
    "percent": "Give the answer as a percentage number (for 12.5% write 12.5).",
}


def _render_table(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(cell.replace("\n", " ").strip() for cell in row) + " |" for row in rows]
    if len(lines) > 1:
        lines.insert(1, "|" + " --- |" * len(rows[0]))
    return "\n".join(lines)


def load_tatqa(n_items: int, seed: int, split: str = "train") -> list[dict]:
    """Arithmetic questions only."""
    from datasets import load_dataset

    items = []
    for row in load_dataset("next-tat/TAT-QA", split=split):
        table = _render_table(row["table"]["table"])
        text = "\n".join(p["text"] for p in sorted(row["paragraphs"], key=lambda p: p["order"]))
        for q in row["questions"]:
            if q["answer_type"] != "arithmetic":
                continue
            hint = _TATQA_UNIT_HINT.get(q["scale"] or "", "")
            prompt = (f"Table:\n{table}\n\nText:\n{text}\n\nQuestion: {q['question']}"
                      + (f"\n{hint}" if hint else ""))
            items.append({"id": f"tatqa-{q['uid']}",
                          "messages": [{"role": "system", "content": FINQA_SYSTEM_PROMPT},
                                       {"role": "user", "content": prompt}],
                          "answer": str(q["answer"]), "meta": {"scale": q["scale"]}})
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n_items]


def load_ifeval(n_items: int, seed: int, split: str = "train") -> list[dict]:
    import langdetect
    from datasets import load_dataset

    langdetect.DetectorFactory.seed = 0  # makes the language check repeatable
    ds = _sample(load_dataset("google/IFEval", split=split), n_items, seed)
    return [{"id": f"ifeval-{row['key']}",
             "messages": [{"role": "user", "content": row["prompt"]}],
             "answer": " + ".join(row["instruction_id_list"]),
             "meta": {"prompt": row["prompt"], "instruction_ids": row["instruction_id_list"],
                      "kwargs": row["kwargs"]}}
            for row in ds]


@dataclass(frozen=True)
class Task:
    loader: Callable[..., list[dict]]
    grader: Callable[[str, dict], tuple[float, dict]]
    boxed: bool


TASKS = {
    "dapo": Task(load_dapo, grade_dapo, boxed=True),
    "finqa": Task(load_finqa, grade_finqa, boxed=True),
    "convfinqa": Task(load_convfinqa, grade_finqa, boxed=True),
    "tatqa": Task(load_tatqa, grade_finqa, boxed=True),
    "ifeval": Task(load_ifeval, grade_ifeval, boxed=False),
}


def start_vllm(model: str, max_model_len: int, log_path: str) -> subprocess.Popen:
    """Uses the inference flags of Halo's docker-compose.vllm.yml."""
    cmd = [
        "vllm", "serve", model,
        "--served-model-name", SERVED_NAME,
        "--port", str(VLLM_PORT),
        "--dtype", "auto",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.90",
        "--moe-backend", "triton",
        "--enable-prefix-caching",
    ]
    log(f"starting: {' '.join(cmd)}")
    env = {**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    def mirror() -> None:
        with open(log_path, "w") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                print(f"[vllm] {line.rstrip()}", flush=True)

    threading.Thread(target=mirror, daemon=True).start()
    return proc


def wait_for_health(proc: subprocess.Popen, log_path: str, timeout_s: int = 1800) -> None:
    """Waits until vLLM has loaded the model."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            time.sleep(2)
            tail = Path(log_path).read_text()[-4000:]
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}. Log tail:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://localhost:{VLLM_PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError("vLLM did not become healthy in time")


def to_token_ids(tokenizer, messages: list[dict]) -> list[int]:
    """Uses the model's own chat template, as the trainer does."""
    out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "keys") and "input_ids" in out:  # transformers 5
        out = out["input_ids"]
    return list(out)


async def generate_all(prompt_ids: list[list[int]], k: int, max_tokens: int) -> list[dict]:
    """No seed is sent: with n > 1 vLLM can return identical samples."""
    import aiohttp

    url = f"http://localhost:{VLLM_PORT}/v1/completions"
    semaphore = asyncio.Semaphore(64)
    done = 0
    step = max(1, len(prompt_ids) // 10)
    started = time.time()

    async def one(session: aiohttp.ClientSession, ids: list[int]) -> dict:
        nonlocal done
        payload = {
            "model": SERVED_NAME,
            "prompt": ids,
            "n": k,
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "skip_special_tokens": True,
        }
        async with semaphore, session.post(url, json=payload) as resp:
            body = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"vLLM returned {resp.status}: {str(body)[:500]}")
        done += 1
        if done % step == 0 or done == len(prompt_ids):
            log(f"generated {done}/{len(prompt_ids)} prompts x {k} samples ({time.time() - started:.0f}s)")
        return body

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        return await asyncio.gather(*(one(session, ids) for ids in prompt_ids))


def grade_and_summarize(task: Task, items: list[dict], responses: list[dict], k: int) -> tuple[list[dict], dict]:
    records, per_item_correct = [], []
    extra_sums: dict[str, float] = {}
    n_samples = n_trunc = n_boxed = total_tokens = 0
    for item, resp in zip(items, responses, strict=True):
        correct = 0
        for choice in resp["choices"]:
            text = choice["text"]
            reward, extras = task.grader(text, item)
            correct += int(reward >= 1.0)
            n_samples += 1
            n_trunc += int(choice.get("finish_reason") == "length")
            n_boxed += int(extract_last_boxed(text) is not None)
            for key, value in extras.items():
                extra_sums[key] = extra_sums.get(key, 0.0) + value
            records.append({"id": item["id"], "answer": item["answer"], "reward": reward, **extras,
                            "finish_reason": choice.get("finish_reason"), "text": text})
        total_tokens += resp.get("usage", {}).get("completion_tokens", 0)
        per_item_correct.append(correct)

    n = len(items)
    summary = {
        "pass@1": round(sum(per_item_correct) / (n * k), 4),
        f"pass@{k}": round(sum(c > 0 for c in per_item_correct) / n, 4),
        "signal_rate": round(sum(0 < c < k for c in per_item_correct) / n, 4),
        "all_wrong": round(sum(c == 0 for c in per_item_correct) / n, 4),
        "all_right": round(sum(c == k for c in per_item_correct) / n, 4),
        "truncated": round(n_trunc / n_samples, 4),
        "boxed_rate": round(n_boxed / n_samples, 4) if task.boxed else None,
        **{key: round(value / n_samples, 4) for key, value in extra_sums.items()},
        "avg_completion_tokens": round(total_tokens / n_samples, 1),
        "total_completion_tokens": total_tokens,
    }
    return records, summary


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "unknown"


def parse_tasks(task_names: str | list[str]) -> list[str]:
    names = task_names.split(",") if isinstance(task_names, str) else list(task_names)
    names = [n.strip() for n in names if n.strip()]
    unknown = [n for n in names if n not in TASKS]
    if not names or unknown:
        raise ValueError(f"unknown task(s) {unknown or names!r}; choose from {sorted(TASKS)}")
    return names


def run_baseline(model: str, task_names: str | list[str], n_items: int, k: int, max_tokens: int, seed: int,
                 results_dir: str, checkpoint=None) -> list[dict]:
    """Serves the model once and saves each task as soon as it is done."""
    from transformers import AutoTokenizer

    names = parse_tasks(task_names)
    t0 = time.time()
    show("RUN", f"model      : {model}\ntasks      : {', '.join(names)}\nitems      : {n_items} per task  x  "
                f"k={k} samples\nmax_tokens : {max_tokens}\nseed       : {seed}\ngpu        : {gpu_name()}")

    tokenizer = AutoTokenizer.from_pretrained(model)
    prepared = {}
    for name in names:
        items = TASKS[name].loader(n_items, seed)
        prompt_ids = [to_token_ids(tokenizer, it["messages"]) for it in items]
        prepared[name] = (items, prompt_ids)
        log(f"{name}: {len(items)} items loaded; prompt tokens: longest {max(map(len, prompt_ids))}, "
            f"average {sum(map(len, prompt_ids)) // len(prompt_ids)}")
        show(f"EXAMPLE PROMPT [{name}] (item {items[0]['id']}, rendered by the chat template)",
             tokenizer.decode(prompt_ids[0]))
        log(f"expected answer for {items[0]['id']}: {items[0]['answer']}")
    longest = max(len(p) for _, ids in prepared.values() for p in ids)

    log_path = "/tmp/vllm.log"
    proc = start_vllm(model, max_model_len=longest + max_tokens + 16, log_path=log_path)
    summaries = []
    try:
        log("waiting for vLLM (first run per model downloads its weights, can take 10+ min)")
        wait_for_health(proc, log_path)
        t_ready = time.time()
        log(f"vLLM ready after {t_ready - t0:.0f}s")
        if checkpoint is not None:
            checkpoint()

        for name in names:
            items, prompt_ids = prepared[name]
            summaries.append(_run_task(model, name, items, prompt_ids, k, max_tokens, seed, results_dir,
                                       seconds_startup=t_ready - t0))
            if checkpoint is not None:
                checkpoint()
    finally:
        proc.terminate()

    show("ALL TASKS DONE", "\n".join(
        f"{s['task']:7s} pass@1={s['pass@1']}  pass@{k}={s[f'pass@{k}']}  signal_rate={s['signal_rate']}  "
        f"truncated={s['truncated']}" for s in summaries))
    return summaries


def _run_task(model: str, name: str, items: list[dict], prompt_ids: list[list[int]], k: int, max_tokens: int,
              seed: int, results_dir: str, seconds_startup: float) -> dict:
    task = TASKS[name]
    log(f"[{name}] generating {len(items)} x {k} samples")
    t_start = time.time()
    responses = asyncio.run(generate_all(prompt_ids, k, max_tokens))
    t_gen = time.time()
    log(f"[{name}] generation done in {t_gen - t_start:.0f}s; grading")
    records, metrics = grade_and_summarize(task, items, responses, k)
    first = records[0]
    show(f"EXAMPLE ANSWER [{name}] (item {first['id']}, sample 1 of {k}): reward={first['reward']} "
         f"finish_reason={first['finish_reason']} expected={first['answer']}", first["text"])

    summary = {
        "model": model, "task": name, "n_items": len(items), "k": k, "max_tokens": max_tokens, "seed": seed,
        "gpu": gpu_name(),
        **metrics,
        "seconds_startup": round(seconds_startup, 1),
        "seconds_generation": round(t_gen - t_start, 1),
        "gen_tokens_per_second": round(metrics["total_completion_tokens"] / max(t_gen - t_start, 1e-6), 1),
        "examples": [{key: r[key] for key in ("id", "answer", "reward", "finish_reason")}
                     | {"text_tail": r["text"][-600:]}
                     for r in records[:: max(1, len(records) // 3)][:3]],
    }
    show(f"SUMMARY [{name}]", json.dumps({key: v for key, v in summary.items() if key != "examples"}, indent=2))

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = result_stem(model, name, len(items), k)
    with open(out_dir / f"{stem}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (out_dir / f"{stem}.summary.json").write_text(json.dumps(summary, indent=2))
    log(f"[{name}] saved {out_dir / stem}.jsonl and .summary.json")
    return summary


def result_stem(model: str, task: str, n_items: int, k: int) -> str:
    return f"{task}__{model.replace('/', '--')}__n{n_items}_k{k}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline pass@k of a base model (no Modal).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", default="dapo", help=f"one task or a comma list, from {sorted(TASKS)}")
    parser.add_argument("--n-items", type=int, default=32)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    run_baseline(args.model, args.task, args.n_items, args.k, args.max_tokens, args.seed, args.results_dir)
