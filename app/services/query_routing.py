"""Small, explicit query router that separates BIS evidence from general chat."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Callable


BIS_TERM_RE = re.compile(
    r"\b(?:bis|qco|isi\s*mark|huid|hallmark(?:ing)?|fmcs|crs|"
    r"scheme[- ](?:i|ii|iv|x|\d+)|"
    r"indian\s+standards?|standard\s+mark|conformity\s+assessment|"
    r"product\s+certification|certification\s+mark|product\s+manual|"
    r"(?:bis|product|manufacturer)\s+licen[cs]e|licen[cs]e\s+from\s+bis)\b",
    re.IGNORECASE,
)
BIS_ACTION_RE = re.compile(
    r"\b(?:certification|certified|compliance|mandatory|compulsory|standard|standards|"
    r"scheme[- ](?:i|ii|x)|quality\s+control\s+order)\b",
    re.IGNORECASE,
)
PRODUCT_CONTEXT_RE = re.compile(
    r"\b(?:product|manufacturer|manufacture|factory|import|sell|consumer|jewell?ery|"
    r"appliance|electronics|bulbs?|lamps?|footwear|textiles?|toy|water|cement|steel|"
    r"soap|food|pressure\s+cooker|helmet|licen[cs]e|mark)\b",
    re.IGNORECASE,
)
MANUFACTURING_OBLIGATION_RE = re.compile(
    r"\b(?:do i need|what do i need|what is required|requirements? for|can i sell|before selling|before importing)\b.*\b(?:india|indian market|market)\b",
    re.IGNORECASE,
)
HIGH_STAKES_RE = re.compile(
    r"\b(?:medical|medicine|medication|diagnos(?:e|is)|symptom|treatment|"
    r"doctor|lawyer|legal advice|sue|lawsuit|court|tax advice|invest(?:ment)?|"
    r"stocks?|crypto(?:currency)?|loan|debt advice)\b",
    re.IGNORECASE,
)

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def is_bis_question(message: str) -> bool:
    """Identify regulatory/standards questions that must use BIS evidence."""
    short_terms = set(re.findall(r"[a-z0-9]+", message.casefold()))
    if len(short_terms) <= 3 and short_terms & {"standard", "standards", "certification", "qco", "huid", "hallmark"}:
        return True
    if BIS_TERM_RE.search(message):
        return True
    if BIS_ACTION_RE.search(message) and PRODUCT_CONTEXT_RE.search(message):
        return True
    if MANUFACTURING_OBLIGATION_RE.search(message):
        return True
    if re.search(r"\b(?:which|what|find|identify|applicable)\s+(?:indian\s+)?standards?\b", message, re.I):
        return True
    if re.search(r"\b(?:IS|Indian)\s+standards?\b", message, re.I) and PRODUCT_CONTEXT_RE.search(message):
        return True
    if re.search(r"\bis\s*\d{2,6}(?:\s*\([^)]*\))?(?:\s*:\s*\d{4})?\b", message, re.I):
        return True
    return False


def is_high_stakes_general_question(message: str) -> bool:
    """Keep non-BIS medical, legal, and financial advice out of general mode."""
    return bool(HIGH_STAKES_RE.search(message))


def calculate_expression(message: str) -> str | None:
    """Safely evaluate basic arithmetic without eval, imports, or code execution."""
    expression = message.strip()
    expression = re.sub(r"(?i)^\s*(?:what(?:\s+is|'s)?|calculate|compute|solve)\s+", "", expression)
    expression = expression.rstrip(" ?.!\t\r\n")
    expression = expression.replace("×", "*").replace("÷", "/").replace("−", "-")
    if not expression or len(expression) > 80 or not re.fullmatch(r"[0-9\s.+\-*/()%]+", expression):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None

    operation_count = 0

    def visit(node: ast.AST) -> float:
        nonlocal operation_count
        operation_count += 1
        if operation_count > 40:
            raise ValueError("expression too complex")
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ValueError("number outside supported range")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 8:
                raise ValueError("exponent outside supported range")
            value = _BINARY_OPERATORS[type(node.op)](left, right)
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ValueError("result outside supported range")
            return value
        raise ValueError("unsupported arithmetic syntax")

    try:
        result = visit(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    if result.is_integer():
        return str(int(result))
    return format(result, ".12g")
