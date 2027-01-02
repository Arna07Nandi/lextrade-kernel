"""
lextrade-kernel (Phase 1 v0.2.0) — Module 1: Kleene Strong Three-Valued Logic (K3) Statutory AST
================================================================================================
Evaluates statutory legal notes, tariff split rules, and Chapter 99 exclusions over raw
product attributes with exact uncertainty propagation, minimal decisive missing-field
derivation, strict bool/int type isolation, finite-Decimal validation, and crash-proof
runtime evaluation over untrusted external facts.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping as MappingABC
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Generic, Mapping, TypeVar

K = TypeVar("K")
V = TypeVar("V")

_VALID_NUM_OPS = frozenset({"gt", "gte", "lt", "lte"})


class FrozenDict(MappingABC[K, V], Generic[K, V]):
    """Immutable, deepcopy-safe mapping preventing post-signing mutation of sealed records."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[K, V] | None = None) -> None:
        self._data: dict[K, V] = dict(data) if data is not None else {}
        self._hash: int | None = None

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"FrozenDict({self._data!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, FrozenDict):
            return self._data == other._data
        if isinstance(other, MappingABC):
            return self._data == dict(other)
        return NotImplemented

    def __deepcopy__(self, memo: dict[int, Any]) -> "FrozenDict[K, V]":
        return FrozenDict(self._data)

    def to_plain_dict(self) -> dict[K, V]:
        return dict(self._data)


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


def _to_finite_dec_strict(v: Any) -> Decimal:
    """Converts static AST threshold to a finite Decimal; rejects bool, NaN, Inf, non-numeric."""
    if isinstance(v, bool):
        raise TypeError("Boolean value is not a valid numeric Decimal threshold")
    if isinstance(v, Decimal):
        d = v
    elif isinstance(v, int):
        d = Decimal(v)
    elif isinstance(v, str):
        try:
            d = Decimal(v.strip())
        except InvalidOperation as exc:
            raise ValueError(f"Non-numeric string threshold: {v!r}") from exc
    elif isinstance(v, float):
        try:
            d = Decimal(repr(v))
        except InvalidOperation as exc:
            raise ValueError(f"Invalid float threshold: {v!r}") from exc
    else:
        raise TypeError(f"Cannot convert {type(v).__name__} to finite Decimal")

    if not d.is_finite():
        raise ValueError(f"Threshold must be finite, got {v!r}")
    return d


def _try_to_finite_dec(v: Any) -> Decimal | None:
    """Safe runtime converter for external facts: returns None on bool, NaN, Inf, or malformed data."""
    if isinstance(v, bool):
        return None
    if isinstance(v, Decimal):
        return v if v.is_finite() else None
    if isinstance(v, int):
        return Decimal(v)
    if isinstance(v, float):
        try:
            d = Decimal(repr(v))
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            d = Decimal(s)
        except InvalidOperation:
            return None
        return d if d.is_finite() else None
    return None


def _strict_eq(a: Any, b: Any) -> bool:
    """Type-safe equality preventing Python bool/int coercion (True == 1) and NaN crashes."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, Decimal) and not a.is_finite():
        return False
    if isinstance(b, Decimal) and not b.is_finite():
        return False
    try:
        return bool(a == b)
    except (InvalidOperation, TypeError):
        return False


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

    def __post_init__(self) -> None:
        if not isinstance(self.value, bool):
            raise TypeError(f"Const.value must be bool, got {type(self.value).__name__}")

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
        return EvalResult(K3.TRUE if _strict_eq(v, self.expected) else K3.FALSE)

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
        return EvalResult(K3.TRUE if not _strict_eq(v, self.unexpected) else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class InSet(Expr):
    field: str
    allowed: frozenset[Any]

    def __post_init__(self) -> None:
        if not isinstance(self.allowed, frozenset):
            object.__setattr__(self, "allowed", frozenset(self.allowed))

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        # Safe against unhashable values (list/dict) and bool/int coercion (True == 1)
        try:
            hash(v)
        except TypeError:
            return EvalResult(K3.FALSE)
        matched = any(_strict_eq(v, candidate) for candidate in self.allowed)
        return EvalResult(K3.TRUE if matched else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class NumCmp(Expr):
    """Exact finite Decimal numeric comparison (gt, gte, lt, lte)."""

    field: str
    op: str  # "gt" | "gte" | "lt" | "lte"
    threshold: Decimal

    def __post_init__(self) -> None:
        if self.op not in _VALID_NUM_OPS:
            raise ValueError(f"Unsupported NumCmp operator {self.op!r}; expected one of {sorted(_VALID_NUM_OPS)}")
        object.__setattr__(self, "threshold", _to_finite_dec_strict(self.threshold))

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        dv = _try_to_finite_dec(v)
        if dv is None:
            return EvalResult(K3.FALSE)
        t = self.threshold
        if self.op == "gt":
            ok = dv > t
        elif self.op == "gte":
            ok = dv >= t
        elif self.op == "lt":
            ok = dv < t
        else:
            ok = dv <= t
        return EvalResult(K3.TRUE if ok else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})


@dataclass(frozen=True)
class RatioGte(Expr):
    """Exact finite Decimal ratio predicate: facts[num_field] / facts[den_field] >= threshold."""

    num_field: str
    den_field: str
    threshold: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "threshold", _to_finite_dec_strict(self.threshold))

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        num = facts.get(self.num_field, None)
        den = facts.get(self.den_field, None)

        # Short-circuit falsification under K3: if den is present and invalid or <= 0,
        # ratio is FALSE regardless of whether num is missing.
        d_den: Decimal | None = None
        if den is not None:
            d_den = _try_to_finite_dec(den)
            if d_den is None or d_den <= 0:
                return EvalResult(K3.FALSE)

        d_num: Decimal | None = None
        if num is not None:
            d_num = _try_to_finite_dec(num)
            if d_num is None:
                return EvalResult(K3.FALSE)

        missing = {
            f for f, v in ((self.num_field, num), (self.den_field, den)) if v is None
        }
        if missing:
            return EvalResult(K3.UNKNOWN, frozenset(missing))

        assert d_num is not None and d_den is not None
        # Cross-multiply (d_num >= threshold * d_den) to avoid repeating-decimal division rounding drift
        ok = d_num >= (self.threshold * d_den)
        return EvalResult(K3.TRUE if ok else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.num_field, self.den_field})


@dataclass(frozen=True)
class Contains(Expr):
    """Collection membership predicate over list/tuple/set/frozenset (never substring on str)."""

    field: str
    item: Any

    def evaluate(self, facts: Mapping[str, Any]) -> EvalResult:
        v = facts.get(self.field, None)
        if v is None:
            return EvalResult(K3.UNKNOWN, frozenset({self.field}))
        if not isinstance(v, (list, tuple, set, frozenset)):
            return EvalResult(K3.FALSE)
        matched = any(_strict_eq(elem, self.item) for elem in v)
        return EvalResult(K3.TRUE if matched else K3.FALSE)

    def referenced_fields(self) -> frozenset[str]:
        return frozenset({self.field})
