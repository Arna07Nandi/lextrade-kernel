"""
lextrade-kernel (Phase 1) — Module 1: Kleene Strong Three-Valued Logic (K3) Statutory AST
=========================================================================================
Evaluates statutory legal notes, tariff split rules, and Chapter 99 exclusions over raw
product attributes with exact uncertainty propagation and minimal decisive missing-field
derivation (eliminating hardcoded `requires_abstention` flags).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Mapping, Sequence


class K3(Enum):
    """Kleene strong three-valued logic truth values."""
    FALSE = 0
    UNKNOWN = 1
    TRUE = 2

    def __invert__(self) -> "K3":
        if self is K3.TRUE:
            return K3.FALSE
        if self is K3.FALSE:
            return K3.TRUE
        return K3.UNKNOWN

    def __and__(self, other: "K3") -> "K3":
        if self is K3.FALSE or other is K3.FALSE:
            return K3.FALSE
        if self is K3.TRUE and other is K3.TRUE:
            return K3.TRUE
        return K3.UNKNOWN

    def __or__(self, other: "K3") -> "K3":
        if self is K3.TRUE or other is K3.TRUE:
            return K3.TRUE
        if self is K3.FALSE and other is K3.FALSE:
            return K3.FALSE
        return K3.UNKNOWN


def _to_dec(v: Any) -> Decimal:
    if isinstance(v, Decimal):
        return v
    if isinstance(v, (int, str)):
        return Decimal(str(v))
    if isinstance(v, float):
        return Decimal(repr(v))
    raise TypeError(f"Cannot convert {type(v).__name__} to Decimal")


@dataclass(frozen=True)
class EvalResult:
    value: K3
    decisive_missing: frozenset[str] = frozenset()


class Expr:
    """Base class for typed statutory AST predicates."""

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        raise NotImplementedError

    def referenced_fields(self) -> frozenset[str]:
        raise NotImplementedError


@dataclass(frozen=True)
class Const(Expr):
    value: bool

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        return EvalResult(K3.TRUE if self.value else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset()


@dataclass(frozen=True)
class Not(Expr):
    operand: Expr

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        res = self.operand.evaluate(facts)
        return EvalResult(~res.value, res.decisive_missing if res.value is K3.UNKNOWN else frozenset())

    def referenced_fields(self) -> frozenset[str]:
        return self.operand.referenced_fields()


@dataclass(frozen=True)
class All(Expr):
    """Logical AND under K3 with short-circuit falsification pruning."""
    operands: tuple[Expr, ...]

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        missing: set[str] = set()
        saw_unknown = False
        for op in self.operands:
            r = op.evaluate(facts)
            if r.value is K3.FALSE:
                # Any FALSE branch falsifies the conjunction regardless of UNKNOWN branches
                return EvalResult(K3.FALSE, frozenset())
            if r.value is K3.UNKNOWN:
                saw_unknown = True
                missing.update(r.decisive_missing)
        if saw_unknown:
            return EvalResult(K3.UNKNOWN, frozenset(missing))
        return EvalResult(K3.TRUE, frozenset())

    def referenced_fields(self) -> frozenset[str]:
        out: set[str] = set()
        for op in self.operands:
            out.update(op.referenced_fields())
        return frozenset(out)


@dataclass(frozen=True)
class AnyOf(Expr):
    """Logical OR under K3 with short-circuit truth pruning."""
    operands: tuple[Expr, ...]

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        missing: set[str] = set()
        saw_unknown = False
        for op in self.operands:
            r = op.evaluate(facts)
            if r.value is K3.TRUE:
                # Any TRUE branch satisfies the disjunction regardless of UNKNOWN branches
                return EvalResult(K3.TRUE, frozenset())
            if r.value is K3.UNKNOWN:
                saw_unknown = True
                missing.update(r.decisive_missing)
        if saw_unknown:
            return EvalResult(K3.UNKNOWN, frozenset(missing))
        return EvalResult(K3.FALSE, frozenset())

    def referenced_fields(self) -> frozenset[str]:
        out: set[str] = set()
        for op in self.operands:
            out.update(op.referenced_fields())
        return frozenset(out)


@dataclass(frozen=True)
class Eq(Expr):
    field: str
    expected: Any

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        return EvalResult(K3.TRUE if v == self.expected else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class Neq(Expr):
    field: str
    unexpected: Any

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        return EvalResult(K3.TRUE if v != self.unexpected else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class InSet(Expr):
    field: str
    allowed: frozenset[Any]

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        return EvalResult(K3.TRUE if v in self.allowed else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class NumCmp(Expr):
    """Exact Decimal numeric comparison (gt, gte, lt, lte)."""
    field: str
    op: str  # "gt" | "gte" | "lt" | "lte"
    threshold: Decimal

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        dv = _to_dec(v)
        t = _to_dec(self.threshold)
        if self.op == "gt":
            ok = dv > t
        elif self.op == "gte":
            ok = dv >= t
        elif self.op == "lt":
            ok = dv < t
        elif self.op == "lte":
            ok = dv <= t
        else:
            raise ValueError(f"Unsupported op: {self.op}")
        return EvalResult(K3.TRUE if ok else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class RatioGte(Expr):
    """Exact Decimal ratio predicate: facts[num_field] / facts[den_field] >= threshold."""
    num_field: str
    den_field: str
    threshold: Decimal

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        num = facts.get(self.num_field, None)
        den = facts.get(self.den_field, None)
        missing = {f for f, v in ((self.num_field, num), (self.den_field, den)) if v is None}
        if missing:
            return EvalResult(K3.UNKNOWN, frozenset(missing))
        d_den = _to_dec(den)
        if d_den <= 0:
            return EvalResult(K3.FALSE)
        ok = (_to_dec(num) / d_den) >= _to_dec(self.threshold)
        return EvalResult(K3.TRUE if ok else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.num_field, self.den_field})


@dataclass(frozen=True)
class Contains(Expr):
    field: str
    item: Any

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        if not isinstance(v, (list, tuple, set, frozenset, str)):
            return EvalResult(K3.FALSE)
        return EvalResult(K3.TRUE if self.item in v else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})
