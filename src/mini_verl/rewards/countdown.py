from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
import operator
import random
import re
from typing import Any


@dataclass
class CountdownProblem:
    problem_id: str
    nums: list[int]
    target: int

    def to_prompt(self) -> str:
        return (
            f"Using the numbers {self.nums}, create an arithmetic equation that equals {self.target}. "
            "You may use +, -, *, / and parentheses, and use each given number once. "
            "Think step by step inside <think>...</think> tags, then give ONLY the final expression inside <answer>...</answer> tags."
        )


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_ast_safe(node: ast.AST, used: list[int]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_safe(node.body, used)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if abs(val - round(val)) > 1e-9:
                raise ValueError("Non-integer literal")
            used.append(int(round(val)))
            return val
        raise ValueError("Unsupported literal")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
            val = int(node.operand.value) * (-1 if isinstance(node.op, ast.USub) else 1)
            used.append(val)
            return float(val)
        v = _eval_ast_safe(node.operand, used)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        lhs = _eval_ast_safe(node.left, used)
        rhs = _eval_ast_safe(node.right, used)
        if isinstance(node.op, ast.Div) and abs(rhs) < 1e-12:
            raise ZeroDivisionError("Division by zero")
        return float(_BIN_OPS[type(node.op)](lhs, rhs))
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_THINK_FORMAT_RE = re.compile(r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def extract_countdown_expression(text: str) -> tuple[str | None, bool]:
    """Extract candidate arithmetic expression and whether format tags are well-formed."""
    format_ok = bool(_THINK_FORMAT_RE.search(text))
    matches = _ANSWER_TAG_RE.findall(text)
    raw = matches[-1].strip() if matches else None
    if raw is None:
        boxed = _BOXED_RE.findall(text)
        raw = boxed[-1].strip() if boxed else None
    if raw is None:
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        raw = lines[-1] if lines else None
    if raw is None:
        return None, format_ok

    if "=" in raw:
        raw = raw.split("=", 1)[0].strip()
    raw = raw.strip("`$. ")
    raw = raw.replace("×", "*").replace("÷", "/").replace("−", "-")
    return raw or None, format_ok


def score_countdown_completion(
    completion: str,
    nums: list[int],
    target: int,
    format_score: float = 0.1,
) -> tuple[float, dict[str, Any]]:
    """Verify expression syntax, exact operand multiset match, and arithmetic equality."""
    expr, format_ok = extract_countdown_expression(completion)
    if expr is None:
        return 0.0, {"correct": False, "format_ok": format_ok, "valid_expr": False}

    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_ast_safe(tree, used)
    except Exception:
        return (format_score if format_ok else 0.0), {
            "correct": False,
            "format_ok": format_ok,
            "valid_expr": False,
        }

    if Counter(used) != Counter(nums):
        return (format_score if format_ok else 0.0), {
            "correct": False,
            "format_ok": format_ok,
            "valid_expr": True,
            "numbers_match": False,
        }

    is_exact = abs(val - float(target)) < 1e-6
    reward = 1.0 if is_exact else (format_score + 0.1 if format_ok else 0.1)
    return reward, {
        "correct": is_exact,
        "format_ok": format_ok,
        "valid_expr": True,
        "numbers_match": True,
        "value": val,
    }


def generate_countdown_dataset(
    num_samples: int,
    num_operands: int = 3,
    min_num: int = 1,
    max_num: int = 25,
    target_range: tuple[int, int] = (10, 150),
    seed: int = 42,
) -> list[CountdownProblem]:
    """Deterministically generate guaranteed-solvable Countdown arithmetic tasks."""
    rng = random.Random(seed)
    problems: list[CountdownProblem] = []
    ops = ["+", "-", "*"]

    while len(problems) < num_samples:
        nums = [rng.randint(min_num, max_num) for _ in range(num_operands)]
        # Construct an exact random expression over all shuffled operands to guarantee solvability.
        perm = list(nums)
        rng.shuffle(perm)
        acc = perm[0]
        for x in perm[1:]:
            op = rng.choice(ops)
            if op == "+":
                acc = acc + x
            elif op == "-":
                acc = acc - x
            else:
                acc = acc * x
        if target_range[0] <= acc <= target_range[1]:
            problems.append(
                CountdownProblem(
                    problem_id=f"cd_{len(problems):04d}",
                    nums=nums,
                    target=int(acc),
                )
            )
    return problems
