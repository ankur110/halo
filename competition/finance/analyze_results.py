"""Scores without the questions that share text with the training set, and counts the kinds of wrong answers.

    python3 competition/finance/analyze_results.py <base>.jsonl <trained>.jsonl
"""

import argparse
import collections
import re

from eval_finance import BENCHMARKS, EVAL_REPO, compare, print_comparison, read_hub_jsonl, read_jsonl

KINDS = ("right", "near miss", "sign or scale", "other value", "no plain number")


def to_number(text: str) -> float | None:
    text = text.replace(",", "").replace("$", "").replace("\\", "").strip()
    match = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+))\s*%?", text)
    return float(match[1]) if match else None


def boxed_number(reply: str) -> float | None:
    start = reply.rfind("\\boxed{")
    return None if start < 0 else to_number(reply[start + len("\\boxed{"):reply.find("}", start)])


def kind(row: dict) -> str:
    if row["reward"] == 1:
        return "right"
    value, gold = boxed_number(row["text"]), to_number(str(row["answer"]))
    if value is None or gold is None:
        return "no plain number"

    def near(targets) -> bool:
        return any(abs(value - t) <= 0.05 * abs(t) for t in targets)

    if near((gold, gold * 100, gold / 100)):  # a percent may be written either way
        return "near miss"
    if near((-gold, -gold * 100, -gold / 100, gold * 1e3, gold / 1e3, gold * 1e6, gold / 1e6)):
        return "sign or scale"
    return "other value"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strict comparison and error types of two eval_finance.py result files.")
    parser.add_argument("base")
    parser.add_argument("trained")
    args = parser.parse_args()
    base, trained = read_jsonl(args.base), read_jsonl(args.trained)

    shared = {(name, row["id"]) for name in BENCHMARKS for row in read_hub_jsonl(EVAL_REPO, f"jsonl/{name}.jsonl")
              if row["shares_text_with_train"]}
    print(f"\nWITHOUT the {len(shared)} questions that share text with the training set")
    print_comparison(compare(*([r for r in rows if (r["benchmark"], r["id"]) not in shared] for rows in (base, trained))))

    print("\nKIND OF ANSWER, % of all answers")
    print(f"{'':18s} {'model':8s}" + "".join(f"{k:>17s}" for k in KINDS))
    for name in BENCHMARKS:
        for label, rows in (("base", base), ("trained", trained)):
            kinds = collections.Counter(kind(r) for r in rows if r["benchmark"] == name)
            print(f"{name:18s} {label:8s}" + "".join(f"{kinds[k] / kinds.total():17.1%}" for k in KINDS))
