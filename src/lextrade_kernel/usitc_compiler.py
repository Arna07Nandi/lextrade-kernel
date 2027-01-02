"""
lextrade-kernel (Phase 2 v0.3.0) — Module 5: Real USITC HTSUS JSON Compiler & Duty-Rate Parser
==============================================================================================
Compiles official USITC HTSUS JSON exports into validated Phase 1 TariffWorld DAGs with zero
third-party dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence
import urllib.request

from lextrade_kernel.k3_ast import Const, Expr, FrozenDict
from lextrade_kernel.reconciler import canonical_sha256
from lextrade_kernel.tariff_dag import (
    Chapter99Remedy,
    LegalNote,
    TariffNode,
    TariffWorld,
    normalize_digits,
)

FTA_SPI_TO_MPF_EXEMPT_ORIGINS: dict[str, frozenset[str]] = {
    "S": frozenset({"CA", "MX"}),
    "S+": frozenset({"CA", "MX"}),
    "AU": frozenset({"AU"}),
    "BH": frozenset({"BH"}),
    "CL": frozenset({"CL"}),
    "CO": frozenset({"CO"}),
    "IL": frozenset({"IL"}),
    "KR": frozenset({"KR"}),
    "OM": frozenset({"OM"}),
    "P": frozenset({"CR", "DO", "SV", "GT", "HN", "NI"}),
    "PA": frozenset({"PA"}),
    "PE": frozenset({"PE"}),
    "SG": frozenset({"SG"}),
}

_UNIT_ALIASES: dict[str, Literal["kg", "no", "doz", "m2"]] = {
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "no": "no", "no.": "no", "each": "no", "unit": "no", "piece": "no",
    "doz": "doz", "doz.": "doz", "dozen": "doz",
    "m2": "m2", "m²": "m2", "sq. m": "m2", "sq.m": "m2", "sqm": "m2",
}

_AD_VALOREM_RE = re.compile(r"^(?P<pct>\d+(?:\.\d+)?)\s*%$")
_CENTS_SPEC_RE = re.compile(
    r"^(?P<cents>\d+(?:\.\d+)?)\s*(?:¢|cents?)\s*/\s*(?P<unit>[a-zA-Z0-9.² ]+)$",
    re.IGNORECASE,
)
_DOLLAR_SPEC_RE = re.compile(
    r"^\$\s*(?P<dollars>\d+(?:\.\d+)?)\s*/\s*(?P<unit>[a-zA-Z0-9.² ]+)$",
    re.IGNORECASE,
)
_FOOTNOTE_REF_RE = re.compile(r"\s*\d+/\s*$")
_FREE_SPI_RE = re.compile(r"Free\s*\((?P<codes>[^)]+)\)", re.IGNORECASE)
_ANY_SPI_PAREN_RE = re.compile(r"\((?P<codes>[^)]+)\)")


class UnsupportedDutyRateError(ValueError):
    """Raised when a USITC Column 1 General string uses non-numeric/unsupported statutory prose."""


@dataclass(frozen=True)
class ParsedDutyRate:
    ad_valorem_rate: Decimal
    specific_rate: Decimal
    specific_unit: Literal["kg", "no", "doz", "m2"] = "kg"
    raw_text: str = ""


@dataclass(frozen=True)
class NodePredicateOverlay:
    predicate: Expr = field(default_factory=lambda: Const(True))
    is_residual: bool | None = None


@dataclass(frozen=True)
class CompiledUSITCWorld:
    world: TariffWorld
    source_sha256: str
    raw_row_count: int
    compiled_node_count: int
    synthesized_bridge_codes: tuple[str, ...]
    synthesized_stat_leaf_codes: tuple[str, ...]
    unsupported_rate_rows: tuple[tuple[str, str], ...]
    breadcrumbs_by_code: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.breadcrumbs_by_code, FrozenDict):
            object.__setattr__(self, "breadcrumbs_by_code", FrozenDict(self.breadcrumbs_by_code))


def _normalize_unit(raw_unit: str) -> Literal["kg", "no", "doz", "m2"]:
    cleaned = re.sub(r"\s+", " ", raw_unit.strip().lower())
    if cleaned in _UNIT_ALIASES:
        return _UNIT_ALIASES[cleaned]
    raise UnsupportedDutyRateError(f"Unsupported specific duty unit: {raw_unit!r}")


def parse_usitc_duty_rate(raw_general: str | None) -> ParsedDutyRate:
    if raw_general is None:
        return ParsedDutyRate(Decimal("0"), Decimal("0"), "kg", "")
    cleaned = _FOOTNOTE_REF_RE.sub("", raw_general.strip()).strip()
    if not cleaned or cleaned.lower() == "free":
        return ParsedDutyRate(Decimal("0"), Decimal("0"), "kg", raw_general)

    terms = [t.strip() for t in cleaned.split("+")]
    if not terms or any(not t for t in terms):
        raise UnsupportedDutyRateError(f"Malformed duty rate expression: {raw_general!r}")

    adv_total = Decimal("0")
    spec_total = Decimal("0")
    spec_unit: Literal["kg", "no", "doz", "m2"] | None = None
    saw_adv = False
    saw_spec = False

    for term in terms:
        m_adv = _AD_VALOREM_RE.match(term)
        if m_adv:
            if saw_adv:
                raise UnsupportedDutyRateError(f"Duplicate ad valorem component in {raw_general!r}")
            try:
                pct = Decimal(m_adv.group("pct"))
            except InvalidOperation as exc:
                raise UnsupportedDutyRateError(f"Invalid ad valorem percentage in {raw_general!r}") from exc
            adv_total = pct / Decimal("100")
            saw_adv = True
            continue

        m_cents = _CENTS_SPEC_RE.match(term)
        if m_cents:
            if saw_spec:
                raise UnsupportedDutyRateError(f"Duplicate specific component in {raw_general!r}")
            spec_unit = _normalize_unit(m_cents.group("unit"))
            spec_total = Decimal(m_cents.group("cents")) / Decimal("100")
            saw_spec = True
            continue

        m_dol = _DOLLAR_SPEC_RE.match(term)
        if m_dol:
            if saw_spec:
                raise UnsupportedDutyRateError(f"Duplicate specific component in {raw_general!r}")
            spec_unit = _normalize_unit(m_dol.group("unit"))
            spec_total = Decimal(m_dol.group("dollars"))
            saw_spec = True
            continue

        raise UnsupportedDutyRateError(f"Unsupported USITC duty rate prose: {raw_general!r}")

    return ParsedDutyRate(adv_total, spec_total, spec_unit or "kg", raw_general)


def parse_special_fta_mpf_exempt_origins(raw_special: str | None) -> frozenset[str]:
    if not raw_special or not raw_special.strip():
        return frozenset()
    origins: set[str] = set()
    for m in _FREE_SPI_RE.finditer(raw_special):
        for raw_spi in m.group("codes").split(","):
            spi = raw_spi.strip().upper()
            if spi in FTA_SPI_TO_MPF_EXEMPT_ORIGINS:
                origins.update(FTA_SPI_TO_MPF_EXEMPT_ORIGINS[spi])
    for m in _ANY_SPI_PAREN_RE.finditer(raw_special):
        for raw_spi in m.group("codes").split(","):
            spi = raw_spi.strip().upper()
            if spi in ("S", "S+"):
                origins.update(FTA_SPI_TO_MPF_EXEMPT_ORIGINS[spi])
    return frozenset(origins)


def fetch_usitc_chapter_json(from_code: str, to_code: str, timeout: int = 30) -> list[dict[str, Any]]:
    f_digits = normalize_digits(from_code)
    t_digits = normalize_digits(to_code)
    if len(f_digits) < 4 or len(t_digits) < 4:
        raise ValueError(f"Expected >= 4-digit USITC range bounds, got ({from_code!r}, {to_code!r})")
    url = f"https://hts.usitc.gov/reststop/exportList?from={f_digits}&to={t_digits}&format=JSON&styles=false"
    req = urllib.request.Request(url, headers={"User-Agent": "lextrade-kernel/0.3.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError("USITC export endpoint did not return a JSON array")
    return data


def _extract_parent_code(code: str) -> str | None:
    if len(code) == 4:
        return None
    if len(code) in (6, 8, 10):
        return code[:-2]
    raise ValueError(f"Unsupported HTS code length {len(code)}: {code!r}")


def compile_usitc_json_to_world(
    rows: Sequence[Mapping[str, Any]],
    world_id: str,
    node_overlays: Mapping[str, NodePredicateOverlay] | None = None,
    legal_notes: Mapping[str, LegalNote] | None = None,
    ch99_remedies: Mapping[str, Chapter99Remedy] | None = None,
    *,
    strict_rates: bool = False,
    synthesize_missing_stat_leaves: bool = True,
) -> CompiledUSITCWorld:
    overlays = dict(node_overlays or {})
    source_sha = canonical_sha256([dict(r) for r in rows])

    indent_desc_stack: dict[int, str] = {}
    indent_rate_stack: dict[int, ParsedDutyRate] = {}
    indent_fta_stack: dict[int, frozenset[str]] = {}
    raw_records: dict[str, dict[str, Any]] = {}
    unsupported_rates: list[tuple[str, str]] = []

    for idx, row in enumerate(rows):
        htsno = str(row.get("htsno") or "").strip()
        digits = normalize_digits(htsno)
        raw_indent = row.get("indent")
        if isinstance(raw_indent, bool):
            raise ValueError(f"Row {idx}: invalid boolean indent {raw_indent!r}")
        try:
            indent = int(raw_indent if raw_indent is not None else 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row {idx}: invalid indent {raw_indent!r}") from exc
        if indent < 0:
            raise ValueError(f"Row {idx}: negative indent {indent}")

        desc = str(row.get("description") or "").strip()
        raw_gen = row.get("general")
        raw_spec = row.get("special")

        for st in (indent_desc_stack, indent_rate_stack, indent_fta_stack):
            for lvl in list(st.keys()):
                if lvl >= indent:
                    del st[lvl]

        if desc:
            indent_desc_stack[indent] = desc

        if raw_gen is not None and str(raw_gen).strip():
            try:
                parsed_rate = parse_usitc_duty_rate(str(raw_gen))
            except UnsupportedDutyRateError as exc:
                if strict_rates:
                    raise UnsupportedDutyRateError(f"Row {idx} ({htsno}): {exc}") from exc
                unsupported_rates.append((digits or f"row_{idx}", str(raw_gen)))
                parsed_rate = ParsedDutyRate(Decimal("0"), Decimal("0"), "kg", str(raw_gen))
            indent_rate_stack[indent] = parsed_rate
        elif indent_rate_stack:
            parsed_rate = indent_rate_stack[max(indent_rate_stack.keys())]
        else:
            parsed_rate = ParsedDutyRate(Decimal("0"), Decimal("0"), "kg", "")

        if raw_spec is not None and str(raw_spec).strip():
            fta_origins = parse_special_fta_mpf_exempt_origins(str(raw_spec))
            indent_fta_stack[indent] = fta_origins
        elif indent_fta_stack:
            fta_origins = indent_fta_stack[max(indent_fta_stack.keys())]
        else:
            fta_origins = frozenset()

        if not digits or len(digits) not in (4, 6, 8, 10):
            continue
        if digits in raw_records:
            raise ValueError(f"Duplicate HTS code in USITC source: {digits}")

        breadcrumb = " | ".join(indent_desc_stack[lvl] for lvl in sorted(indent_desc_stack.keys()))
        raw_records[digits] = {
            "code": digits,
            "leaf_desc": desc,
            "breadcrumb": breadcrumb or desc,
            "rate": parsed_rate,
            "fta_origins": fta_origins,
            "indent": indent,
            "is_synthetic_stat_leaf": False,
        }

    if not raw_records:
        raise ValueError("USITC JSON contained zero valid 4/6/8/10-digit tariff codes")

    synthesized_bridges: list[str] = []
    for code in sorted(list(raw_records.keys()), key=len, reverse=True):
        cur = code
        while len(cur) > 4:
            parent = _extract_parent_code(cur)
            assert parent is not None
            if parent not in raw_records:
                raw_records[parent] = {
                    "code": parent,
                    "leaf_desc": f"[Bridge {parent}]",
                    "breadcrumb": f"[Synthesized USITC structural bridge for {parent}]",
                    "rate": ParsedDutyRate(Decimal("0"), Decimal("0"), "kg", ""),
                    "fta_origins": frozenset(),
                    "indent": -1,
                    "is_synthetic_stat_leaf": False,
                }
                synthesized_bridges.append(parent)
            cur = parent

    synthesized_leaves: list[str] = []
    if synthesize_missing_stat_leaves:
        all_parents = {_extract_parent_code(c) for c in raw_records.keys()}
        for code in sorted(list(raw_records.keys())):
            if len(code) == 8 and code not in all_parents:
                leaf_10 = code + "00"
                if leaf_10 not in raw_records:
                    rec = raw_records[code]
                    raw_records[leaf_10] = {
                        "code": leaf_10,
                        "leaf_desc": rec["leaf_desc"],
                        "breadcrumb": rec["breadcrumb"],
                        "rate": rec["rate"],
                        "fta_origins": rec["fta_origins"],
                        "indent": rec["indent"] + 1,
                        "is_synthetic_stat_leaf": True,
                    }
                    synthesized_leaves.append(leaf_10)

    by_parent: dict[str | None, list[str]] = {}
    for code in sorted(raw_records.keys()):
        by_parent.setdefault(_extract_parent_code(code), []).append(code)

    auto_residual_codes: set[str] = set()
    for parent, child_codes in by_parent.items():
        if any(c in overlays and overlays[c].is_residual is True for c in child_codes):
            continue
        other_cands = [
            c for c in child_codes
            if raw_records[c]["leaf_desc"].strip().rstrip(":").lower() == "other"
            and not (c in overlays and overlays[c].is_residual is False)
        ]
        if len(other_cands) == 1:
            auto_residual_codes.add(other_cands[0])
        elif len(child_codes) == 1 and raw_records[child_codes[0]].get("is_synthetic_stat_leaf"):
            auto_residual_codes.add(child_codes[0])

    nodes: dict[str, TariffNode] = {}
    breadcrumbs: dict[str, str] = {}
    for code in sorted(raw_records.keys()):
        rec = raw_records[code]
        ov = overlays.get(code)
        is_res = ov.is_residual if (ov is not None and ov.is_residual is not None) else (code in auto_residual_codes)
        pred = ov.predicate if ov is not None else Const(True)
        rate: ParsedDutyRate = rec["rate"]
        breadcrumbs[code] = rec["breadcrumb"]
        nodes[code] = TariffNode(
            code=code,
            parent_code=_extract_parent_code(code),
            description=rec["breadcrumb"],
            predicate=pred,
            is_residual=is_res,
            ad_valorem_rate=rate.ad_valorem_rate,
            specific_rate=rate.specific_rate,
            specific_unit=rate.specific_unit,
            fta_mpf_exempt_origins=rec["fta_origins"],
        )

    world = TariffWorld(world_id=world_id, nodes=nodes, legal_notes=legal_notes or {}, ch99_remedies=ch99_remedies or {})
    return CompiledUSITCWorld(
        world=world,
        source_sha256=source_sha,
        raw_row_count=len(rows),
        compiled_node_count=len(nodes),
        synthesized_bridge_codes=tuple(sorted(synthesized_bridges)),
        synthesized_stat_leaf_codes=tuple(sorted(synthesized_leaves)),
        unsupported_rate_rows=tuple(unsupported_rates),
        breadcrumbs_by_code=FrozenDict(breadcrumbs),
    )


def compile_usitc_file(
    json_path: str | Path,
    world_id: str,
    node_overlays: Mapping[str, NodePredicateOverlay] | None = None,
    legal_notes: Mapping[str, LegalNote] | None = None,
    ch99_remedies: Mapping[str, Chapter99Remedy] | None = None,
    *,
    strict_rates: bool = False,
) -> CompiledUSITCWorld:
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON array in {json_path}")
    return compile_usitc_json_to_world(
        raw, world_id=world_id, node_overlays=node_overlays,
        legal_notes=legal_notes, ch99_remedies=ch99_remedies, strict_rates=strict_rates,
    )
