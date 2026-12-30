from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from typing import Any


@dataclass
class GSM8KProblem:
    problem_id: str
    question: str
    answer_text: str
    gold_number: str

    def to_prompt(self) -> str:
        return (
            f"{self.question.strip()}\n"
            "Show brief reasoning, then finish with #### followed by the final numeric answer."
        )


_HASH_RE = re.compile(r"####\s*([-+]?[\d,]*(?:\.\d+)?(?:/\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_ANS_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")


def normalize_number(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if not s:
        return None
    try:
        if "/" in s:
            return float(Fraction(s))
        return float(s)
    except Exception:
        return None


def extract_gsm8k_gold(answer_text: str) -> str:
    matches = _HASH_RE.findall(answer_text)
    if matches:
        return matches[-1].replace(",", "").strip()
    nums = _NUM_RE.findall(answer_text)
    return nums[-1].replace(",", "").strip() if nums else ""


def extract_gsm8k_prediction(text: str) -> tuple[str | None, bool]:
    matches = _HASH_RE.findall(text)
    if matches and matches[-1].strip():
        return matches[-1].strip(), True
    boxed = _BOXED_RE.findall(text)
    if boxed:
        nums = _NUM_RE.findall(boxed[-1])
        if nums:
            return nums[-1], True
    tagged = _ANS_TAG_RE.findall(text)
    if tagged:
        nums = _NUM_RE.findall(tagged[-1])
        if nums:
            return nums[-1], True
    nums = _NUM_RE.findall(text)
    return (nums[-1], False) if nums else (None, False)


def score_gsm8k_completion(
    completion: str,
    gold_number: str,
    format_bonus: float = 0.1,
) -> tuple[float, dict[str, Any]]:
    """Deterministic GSM8K answer verifier returning reward in [0, 1] and match metadata."""
    pred_str, format_ok = extract_gsm8k_prediction(completion)
    pred_val = normalize_number(pred_str)
    gold_val = normalize_number(gold_number)

    if pred_val is None or gold_val is None:
        return (format_bonus if format_ok else 0.0), {
            "correct": False,
            "format_ok": format_ok,
            "pred": pred_str,
            "gold": gold_number,
        }

    scale = max(1.0, abs(gold_val))
    is_exact = abs(pred_val - gold_val) <= 1e-4 * scale
    reward = 1.0 if is_exact else (format_bonus if format_ok else 0.0)
    return reward, {
        "correct": is_exact,
        "format_ok": format_ok,
        "pred": pred_str,
        "gold": gold_number,
    }


def load_gsm8k_problems(split: str = "train[:256]") -> list[GSM8KProblem]:
    """Load GSM8K split cleanly using HF datasets cache."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    problems: list[GSM8KProblem] = []
    for idx, row in enumerate(ds):
        gold = extract_gsm8k_gold(row["answer"])
        problems.append(
            GSM8KProblem(
                problem_id=f"gsm8k_{split}_{idx:04d}",
                question=str(row["question"]),
                answer_text=str(row["answer"]),
                gold_number=gold,
            )
        )
    return problems
