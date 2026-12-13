"""The RLVR graders (``\\boxed{}`` accuracy, strict or numeric, and a regex format check), their reward terms, and the
reward sources the RLVR arm admits."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, get_args

from halo.config_validation import differs_from_default, require_bool, require_finite
from halo.rewards.graders.matching import extract_last_boxed, numeric_match
from halo.rewards.terms import JudgeTerm, RewardModelTerm, RewardTerm, WhiteCircleTerm, sources_of

_DEFAULT_FORMAT_PATTERN = r"<think>.*?</think>\s*<answer>.*?</answer>"
# A comma between digits that groups thousands; numeric_match reads any other comma as a separator.
_THOUSANDS_COMMA = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

AccuracyMatch = Literal["exact", "numeric"]


@dataclass(frozen=True, kw_only=True)
class AccuracyTerm(RewardTerm):
    """The completion's last ``\\boxed{}`` matches the row's answer (1) or not (0).

    ``match: exact`` compares the two as strings. ``match: numeric`` compares their numbers within ``rtol``
    (:func:`numeric_match`) and an answer stating no single number (``yes``) as text, case-blind; ``percent_forms``
    also accepts a plain-number answer's value times or divided by 100, for data that writes a percent either way.
    """

    source: ClassVar[str] = "accuracy"

    name: str = "accuracy"
    match: AccuracyMatch = "exact"
    rtol: float = 0.01
    percent_forms: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.match not in get_args(AccuracyMatch):
            raise ValueError(f"{self.owner}: match must be one of {list(get_args(AccuracyMatch))}, got {self.match!r}")
        require_finite(self.owner, gt=0, lt=1, rtol=self.rtol)
        require_bool(self.owner, percent_forms=self.percent_forms)
        if self.match == "exact" and (self.percent_forms or differs_from_default(self, "rtol")):
            raise ValueError(f"{self.owner}: rtol and percent_forms apply only under match: numeric")

    @property
    def reads_answer(self) -> bool:
        return True


@dataclass(frozen=True, kw_only=True)
class FormatTerm(RewardTerm):
    """The completion matches ``pattern`` (1) or not (0); the pattern spans lines."""

    source: ClassVar[str] = "format"

    name: str = "format"
    pattern: str = _DEFAULT_FORMAT_PATTERN

    def __post_init__(self) -> None:
        super().__post_init__()
        try:
            compiled = re.compile(self.pattern, re.DOTALL)
        except re.error as e:
            raise ValueError(f"format term {self.name!r}: invalid pattern {self.pattern!r}: {e}") from e
        # Not a field: a config cannot set it, and the term compares by its pattern.
        object.__setattr__(self, "compiled", compiled)


def completion_text(completion: Any) -> str:
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def _final_answer(gt: Any) -> str:
    # GSM8K stores the rationale plus "#### <final>"; keep only the final answer.
    text = str(gt)
    if "####" in text:
        text = text.rsplit("####", 1)[-1]
    return text.strip()


def accuracy_reward(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 where the completion's last ``\\boxed{}`` equals the ground truth, else 0.0.

    Strict on purpose, unlike :func:`halo.rewards.graders.matching.is_correct_answer`: it strips a GSM8K ``####``
    rationale prefix and ``,``/``$`` from both sides and requires string equality. Swapping in that chain would
    silently re-grade every shipped RLVR recipe (``0.5`` vs ``.5`` and ``7 \\boxed{42}`` vs ``42`` flip verdicts).
    """
    # strict: a short answer column would otherwise score a different set of rows than was generated.
    rewards = []
    for completion, gt in zip(completions, answer, strict=True):
        extracted = (extract_last_boxed(completion_text(completion)) or "").strip()
        gt_normalized = _final_answer(gt).replace(",", "").replace("$", "")
        extracted = extracted.replace(",", "").replace("$", "")
        # An empty extraction is never correct, even against a blank ground truth: a missing answer
        # column would otherwise pay full reward for every box-less completion.
        rewards.append(1.0 if extracted and extracted == gt_normalized else 0.0)
    return rewards


def _numerically_equal(extracted: str, gold: str, term: AccuracyTerm) -> bool:
    golds = [gold]
    if term.percent_forms:
        try:
            value = float(gold)
        except ValueError:
            value = None
        if value is not None:
            golds += [repr(value * 100), repr(value / 100)]
    if any(numeric_match(extracted, candidate, rtol=term.rtol) for candidate in golds):
        return True
    # numeric_match refuses an answer that states no single number (yes/no, a name): compare those as text.
    return extracted.strip(" .").lower() == gold.strip(" .").lower()


def _numeric_accuracy_grader(term: AccuracyTerm):
    def grader(completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any) -> list[float]:
        rewards = []
        for completion, gt in zip(completions, answer, strict=True):
            extracted = _THOUSANDS_COMMA.sub("", (extract_last_boxed(completion_text(completion)) or "").strip())
            gold = _THOUSANDS_COMMA.sub("", _final_answer(gt))
            rewards.append(1.0 if extracted and _numerically_equal(extracted, gold, term) else 0.0)
        return rewards

    return grader


def _accuracy_grader(term: AccuracyTerm):
    return accuracy_reward if term.match == "exact" else _numeric_accuracy_grader(term)


def _format_grader(term: FormatTerm):
    def grader(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return [1.0 if term.compiled.search(completion_text(completion)) else 0.0 for completion in completions]

    return grader


RLVR_GRADERS = {AccuracyTerm: _accuracy_grader, FormatTerm: _format_grader}
RLVR_REWARD_SOURCES = sources_of(AccuracyTerm, FormatTerm, JudgeTerm, RewardModelTerm, WhiteCircleTerm)
