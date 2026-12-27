"""
lextrade-kernel (Phase 1 v0.2.0) — Module 3: Exact 19 U.S.C. § 1401a Valuation & DDP Secular Solver
====================================================================================================
50-digit scoped-localcontext Decimal customs valuation kernel implementing:
  - Zero global Decimal context mutation (uses decimal.localcontext() per call; Fixes VAL-01).
  - Strict finite non-negative validation of all rates, prices, additions, deductions,
    transport modes, Incoterms, and unique line IDs (Fixes VAL-02 .. VAL-05).
  - Complete statutory trap logging across EXW/FOB/CIF/DAP/DDP including superseded seller
    freight quotes, disallowed insurance, and disallowed U.S. post-import freight (Fixes VAL-06).
  - Zero multi-line penny drift via exact total entered value rounding alongside ACE line sums
    (Fixes VAL-07) and immutable FrozenDict adjustment maps.
  - Analytic Regime Partition Theorem + monotone secular fixed-point solver (residual < 1e-30).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext, ROUND_HALF_UP
from typing import Literal, Mapping

from lextrade_kernel.k3_ast import FrozenDict

# CBP FY2027 formal-entry fee constants (effective Oct 1, 2026, CBP Dec. 26-14 / 19 CFR 24.23-24)
MPF_RATE = Decimal("0.003464")
MPF_MIN = Decimal("34.58")
MPF_MAX = Decimal("670.86")
HMF_RATE = Decimal("0.00125")

_VALID_TRANSPORT_MODES = frozenset({"vessel", "air", "truck", "rail"})
_VALID_INCOTERMS = frozenset({"EXW", "FOB", "CIF", "DAP", "DDP"})


def cents(x: Decimal) -> Decimal:
    if isinstance(x, bool) or not isinstance(x, Decimal) or not x.is_finite():
        raise ValueError(f"cents() requires a finite Decimal, got {x!r}")
    return x.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _check_nonneg_finite(val: Decimal, label: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, Decimal) or not val.is_finite() or val < 0:
        raise ValueError(f"{label} must be a non-negative finite Decimal, got {val!r}")
    return val


def _check_pos_finite(val: Decimal, label: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, Decimal) or not val.is_finite() or val <= 0:
        raise ValueError(f"{label} must be a strictly positive finite Decimal, got {val!r}")
    return val


@dataclass(frozen=True)
class ApportionedAssist:
    """19 CFR § 152.103(e): buyer-supplied tooling/molds apportioned over total production."""

    total_assist_value_usd: Decimal
    shipment_units: Decimal
    total_production_units: Decimal

    def apportioned_usd(self) -> Decimal:
        _check_nonneg_finite(self.total_assist_value_usd, "total_assist_value_usd")
        if self.total_assist_value_usd == 0:
            return Decimal("0")
        _check_pos_finite(self.shipment_units, "shipment_units")
        _check_pos_finite(self.total_production_units, "total_production_units")
        if self.shipment_units > self.total_production_units:
            raise ValueError("Shipment units exceed total assist production units")
        with localcontext() as ctx:
            ctx.prec = 50
            return self.total_assist_value_usd * (self.shipment_units / self.total_production_units)


@dataclass(frozen=True)
class ValuationLineSpec:
    line_id: str
    hts_10: str
    origin_country: str
    incoterm: Literal["EXW", "FOB", "CIF", "DAP", "DDP"]
    # Currency & base price (19 CFR § 159.32)
    currency: str = "USD"
    fx_rate_to_usd: Decimal = Decimal("1")
    invoice_price_foreign: Decimal = Decimal("0")
    # Statutory additions (USD) under 19 U.S.C. § 1401a(b)(1)
    assist: ApportionedAssist | None = None
    packing_cost_separate_usd: Decimal = Decimal("0")
    selling_commission_usd: Decimal = Decimal("0")
    royalty_condition_of_sale_usd: Decimal = Decimal("0")
    # Non-dutiable addition traps (MUST NOT add)
    buying_commission_usd: Decimal = Decimal("0")
    royalty_post_import_dist_usd: Decimal = Decimal("0")
    # Potential deductions (USD; provenance-gated)
    intl_freight_seller_quote_usd: Decimal = Decimal("0")
    intl_freight_carrier_actual_usd: Decimal | None = None
    intl_insurance_actual_usd: Decimal | None = None
    origin_inland_freight_usd: Decimal = Decimal("0")
    us_post_import_freight_usd: Decimal | None = None
    # Tariff & physical parameters
    physical_quantity: Decimal = Decimal("0")        # kg / no / doz / m2 matching specific_unit
    ad_valorem_rate: Decimal = Decimal("0")          # Base MFN + active stacked Chapter 99
    specific_rate: Decimal = Decimal("0")
    mpf_exempt: bool = False
    ddp_duty_separately_identified: bool = False


@dataclass(frozen=True)
class SolvedLineValuation:
    line_id: str
    invoice_price_usd: Decimal
    entered_value_exact: Decimal
    entered_value_cents: Decimal
    ad_valorem_duty_exact: Decimal
    specific_duty_exact: Decimal
    total_duty_cents: Decimal
    hmf_cents: Decimal
    allocated_mpf_exact: Decimal
    applied_additions: Mapping[str, Decimal]
    applied_deductions: Mapping[str, Decimal]
    rejected_adjustments: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.applied_additions, FrozenDict):
            object.__setattr__(self, "applied_additions", FrozenDict(self.applied_additions))
        if not isinstance(self.applied_deductions, FrozenDict):
            object.__setattr__(self, "applied_deductions", FrozenDict(self.applied_deductions))


@dataclass(frozen=True)
class SolvedEntryLedger:
    lines: tuple[SolvedLineValuation, ...]
    total_entered_value_exact: Decimal
    total_entered_value_cents: Decimal
    total_mpf_subject_value_exact: Decimal
    entry_mpf_cents: Decimal
    mpf_regime: Literal["EXEMPT", "FLOOR_34.58", "LINEAR_0.3464PCT", "CAP_670.86"]
    total_duty_cents: Decimal
    total_hmf_cents: Decimal
    total_payable_cents: Decimal
    max_ddp_residual: Decimal


def _solve_secular_mpf(
    v_fixed: Decimal,
    ddp_terms: list[tuple[Decimal, Decimal]],
    c_const: Decimal,
    tol: Decimal = Decimal("1e-32"),
) -> Decimal | None:
    """
    Finds the unique S > 0 solving:
        phi(S) = v_fixed / S + sum(D_i / (alpha_i * S + C)) = 1
    via 50-digit bracketed bisection (guaranteed monotone convergence).
    Caller must run inside a prec>=50 localcontext.
    """
    if not ddp_terms:
        return v_fixed if v_fixed > 0 else None
    if v_fixed == 0 and sum(d for d, _ in ddp_terms) <= c_const:
        return None

    def phi(s: Decimal) -> Decimal:
        acc = v_fixed / s if v_fixed > 0 else Decimal("0")
        for d_i, a_i in ddp_terms:
            acc += d_i / (a_i * s + c_const)
        return acc

    lo = Decimal("1e-9")
    while phi(lo) <= Decimal("1"):
        lo /= Decimal("10")
        if lo < Decimal("1e-42"):
            return None

    hi = max(Decimal("1"), v_fixed + sum(d / a for d, a in ddp_terms))
    guard = 0
    while phi(hi) >= Decimal("1"):
        hi *= Decimal("2")
        guard += 1
        if guard > 200:
            return None

    for _ in range(190):
        mid = (lo + hi) / Decimal("2")
        if phi(mid) > Decimal("1"):
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(Decimal("1"), mid):
            break
    return (lo + hi) / Decimal("2")


def solve_entry_valuation(
    lines: list[ValuationLineSpec],
    transport_mode: Literal["vessel", "air", "truck", "rail"],
) -> SolvedEntryLedger:
    if not lines:
        raise ValueError("Entry must contain at least one line item")
    if transport_mode not in _VALID_TRANSPORT_MODES:
        raise ValueError(
            f"Invalid transport_mode {transport_mode!r}; expected one of {sorted(_VALID_TRANSPORT_MODES)}"
        )

    seen_ids: set[str] = set()
    for ln in lines:
        if not isinstance(ln.line_id, str) or not ln.line_id.strip():
            raise ValueError(f"Invalid empty line_id: {ln.line_id!r}")
        if ln.line_id in seen_ids:
            raise ValueError(f"Duplicate line_id in entry: {ln.line_id!r}")
        seen_ids.add(ln.line_id)

        if ln.incoterm not in _VALID_INCOTERMS:
            raise ValueError(
                f"{ln.line_id}: invalid incoterm {ln.incoterm!r}; expected one of {sorted(_VALID_INCOTERMS)}"
            )
        _check_pos_finite(ln.fx_rate_to_usd, f"{ln.line_id}.fx_rate_to_usd")
        _check_nonneg_finite(ln.invoice_price_foreign, f"{ln.line_id}.invoice_price_foreign")
        _check_nonneg_finite(ln.packing_cost_separate_usd, f"{ln.line_id}.packing_cost_separate_usd")
        _check_nonneg_finite(ln.selling_commission_usd, f"{ln.line_id}.selling_commission_usd")
        _check_nonneg_finite(ln.royalty_condition_of_sale_usd, f"{ln.line_id}.royalty_condition_of_sale_usd")
        _check_nonneg_finite(ln.buying_commission_usd, f"{ln.line_id}.buying_commission_usd")
        _check_nonneg_finite(ln.royalty_post_import_dist_usd, f"{ln.line_id}.royalty_post_import_dist_usd")
        _check_nonneg_finite(ln.intl_freight_seller_quote_usd, f"{ln.line_id}.intl_freight_seller_quote_usd")
        _check_nonneg_finite(ln.origin_inland_freight_usd, f"{ln.line_id}.origin_inland_freight_usd")
        if ln.intl_freight_carrier_actual_usd is not None:
            _check_nonneg_finite(
                ln.intl_freight_carrier_actual_usd, f"{ln.line_id}.intl_freight_carrier_actual_usd"
            )
        if ln.intl_insurance_actual_usd is not None:
            _check_nonneg_finite(ln.intl_insurance_actual_usd, f"{ln.line_id}.intl_insurance_actual_usd")
        if ln.us_post_import_freight_usd is not None:
            _check_nonneg_finite(ln.us_post_import_freight_usd, f"{ln.line_id}.us_post_import_freight_usd")
        _check_nonneg_finite(ln.physical_quantity, f"{ln.line_id}.physical_quantity")
        _check_nonneg_finite(ln.ad_valorem_rate, f"{ln.line_id}.ad_valorem_rate")
        _check_nonneg_finite(ln.specific_rate, f"{ln.line_id}.specific_rate")

    with localcontext() as ctx:
        ctx.prec = 50
        hmf_rate = HMF_RATE if transport_mode == "vessel" else Decimal("0")

        inv_usd_list: list[Decimal] = []
        base_b: list[Decimal] = []
        adds_log: list[dict[str, Decimal]] = []
        deds_log: list[dict[str, Decimal]] = []
        rejs_log: list[list[str]] = []
        ddp_inv_flags: list[bool] = []

        for ln in lines:
            inv_usd = ln.invoice_price_foreign * ln.fx_rate_to_usd
            inv_usd_list.append(inv_usd)

            adds: dict[str, Decimal] = {}
            deds: dict[str, Decimal] = {}
            rejs: list[str] = []
            b = inv_usd

            # 1. Statutory additions under 19 U.S.C. § 1401a(b)(1)
            if ln.assist is not None:
                app_val = ln.assist.apportioned_usd()
                if app_val > 0:
                    adds["apportioned_assist_152_103e"] = app_val
                    b += app_val
            if ln.packing_cost_separate_usd > 0:
                adds["packing_1401a_b1A"] = ln.packing_cost_separate_usd
                b += ln.packing_cost_separate_usd
            if ln.selling_commission_usd > 0:
                adds["selling_commission_1401a_b1B"] = ln.selling_commission_usd
                b += ln.selling_commission_usd
            if ln.royalty_condition_of_sale_usd > 0:
                adds["royalty_condition_of_sale_1401a_b1D"] = ln.royalty_condition_of_sale_usd
                b += ln.royalty_condition_of_sale_usd

            # Non-dutiable addition traps
            if ln.buying_commission_usd > 0:
                rejs.append("EXCLUDED_BUYING_COMMISSION_NOT_DUTIABLE")
            if ln.royalty_post_import_dist_usd > 0:
                rejs.append("EXCLUDED_POST_IMPORT_DISTRIBUTION_ROYALTY")

            # 2. Provenance-gated deductions & full trap logging (Fixes VAL-06)
            inc_intl_frt = ln.incoterm in ("CIF", "DAP", "DDP")
            inc_intl_ins = ln.incoterm in ("CIF", "DDP")
            inc_us_post = ln.incoterm in ("DAP", "DDP")

            if inc_intl_frt:
                if ln.intl_freight_carrier_actual_usd is not None and ln.intl_freight_carrier_actual_usd > 0:
                    deds["intl_freight_carrier_actual"] = ln.intl_freight_carrier_actual_usd
                    b -= ln.intl_freight_carrier_actual_usd
                    if ln.intl_freight_seller_quote_usd > 0:
                        rejs.append("SUPERSEDED_SELLER_FREIGHT_QUOTE_BY_CARRIER_ACTUAL")
                elif ln.intl_freight_seller_quote_usd > 0:
                    rejs.append("REJECTED_UNPROVEN_SELLER_FREIGHT_QUOTE")
            elif (
                (ln.intl_freight_carrier_actual_usd is not None and ln.intl_freight_carrier_actual_usd > 0)
                or ln.intl_freight_seller_quote_usd > 0
            ):
                rejs.append("NO_FREIGHT_DEDUCTION_UNDER_EXW_OR_FOB")

            if inc_intl_ins:
                if ln.intl_insurance_actual_usd is not None and ln.intl_insurance_actual_usd > 0:
                    deds["intl_insurance_actual"] = ln.intl_insurance_actual_usd
                    b -= ln.intl_insurance_actual_usd
            elif ln.intl_insurance_actual_usd is not None and ln.intl_insurance_actual_usd > 0:
                rejs.append("NO_INSURANCE_DEDUCTION_UNDER_INCOTERM")

            if ln.origin_inland_freight_usd > 0:
                rejs.append("REJECTED_FOREIGN_INLAND_FREIGHT_DEDUCTION")

            if inc_us_post:
                if ln.us_post_import_freight_usd is not None and ln.us_post_import_freight_usd > 0:
                    deds["us_post_import_freight_1401a_b3A"] = ln.us_post_import_freight_usd
                    b -= ln.us_post_import_freight_usd
            elif ln.us_post_import_freight_usd is not None and ln.us_post_import_freight_usd > 0:
                rejs.append("NO_US_POST_IMPORT_FREIGHT_UNDER_INCOTERM")

            is_ddp_inv = (ln.incoterm == "DDP" and ln.ddp_duty_separately_identified)
            if ln.incoterm == "DDP" and not ln.ddp_duty_separately_identified:
                rejs.append("REJECTED_LUMP_SUM_DDP_DUTY_DEDUCTION_1401a_b3B")

            if b <= 0:
                raise ValueError(f"{ln.line_id}: adjusted base price B={b} must be positive")
            if is_ddp_inv and (b - ln.specific_rate * ln.physical_quantity) <= 0:
                raise ValueError(f"{ln.line_id}: specific duty exceeds DDP base price")

            base_b.append(b)
            adds_log.append(adds)
            deds_log.append(deds)
            rejs_log.append(rejs)
            ddp_inv_flags.append(is_ddp_inv)

        any_mpf_subject = any(not ln.mpf_exempt for ln in lines)

        # Analytic Regime Partition Theorem
        v_list: list[Decimal] = []
        mpf_alloc: list[Decimal] = []

        if not any_mpf_subject:
            regime: Literal["EXEMPT", "FLOOR_34.58", "LINEAR_0.3464PCT", "CAP_670.86"] = "EXEMPT"
            for i, ln in enumerate(lines):
                if ddp_inv_flags[i]:
                    d_i = base_b[i] - ln.specific_rate * ln.physical_quantity
                    v_list.append(d_i / (Decimal("1") + ln.ad_valorem_rate + hmf_rate))
                else:
                    v_list.append(base_b[i])
                mpf_alloc.append(Decimal("0"))
            entry_mpf = Decimal("0")
        else:
            v_lin: list[Decimal] = []
            for i, ln in enumerate(lines):
                m_i = Decimal("0") if ln.mpf_exempt else MPF_RATE
                if ddp_inv_flags[i]:
                    d_i = base_b[i] - ln.specific_rate * ln.physical_quantity
                    v_lin.append(d_i / (Decimal("1") + ln.ad_valorem_rate + hmf_rate + m_i))
                else:
                    v_lin.append(base_b[i])
            s_lin = sum((v_lin[i] for i, ln in enumerate(lines) if not ln.mpf_exempt), Decimal("0"))
            raw_lin_mpf = s_lin * MPF_RATE

            if MPF_MIN <= raw_lin_mpf <= MPF_MAX:
                regime = "LINEAR_0.3464PCT"
                v_list = v_lin
                mpf_alloc = [
                    Decimal("0") if ln.mpf_exempt else v_lin[i] * MPF_RATE
                    for i, ln in enumerate(lines)
                ]
                entry_mpf = raw_lin_mpf
            else:
                regime = "FLOOR_34.58" if raw_lin_mpf < MPF_MIN else "CAP_670.86"
                c_const = MPF_MIN if regime == "FLOOR_34.58" else MPF_MAX
                v_fixed = sum(
                    (base_b[i] for i, ln in enumerate(lines) if not ln.mpf_exempt and not ddp_inv_flags[i]),
                    Decimal("0"),
                )
                ddp_subj_terms = [
                    (base_b[i] - ln.specific_rate * ln.physical_quantity, Decimal("1") + ln.ad_valorem_rate + hmf_rate)
                    for i, ln in enumerate(lines)
                    if not ln.mpf_exempt and ddp_inv_flags[i]
                ]
                s_star = _solve_secular_mpf(v_fixed, ddp_subj_terms, c_const)
                if s_star is None or s_star <= 0:
                    raise ValueError(
                        f"Infeasible DDP valuation under {regime}: total DDP base cannot cover fixed MPF ${c_const}"
                    )
                for i, ln in enumerate(lines):
                    if ddp_inv_flags[i]:
                        d_i = base_b[i] - ln.specific_rate * ln.physical_quantity
                        a_i = Decimal("1") + ln.ad_valorem_rate + hmf_rate
                        if ln.mpf_exempt:
                            v_i = d_i / a_i
                            mpf_i = Decimal("0")
                        else:
                            v_i = d_i / (a_i + c_const / s_star)
                            mpf_i = c_const * (v_i / s_star)
                    else:
                        v_i = base_b[i]
                        mpf_i = Decimal("0") if ln.mpf_exempt else c_const * (v_i / s_star)
                    v_list.append(v_i)
                    mpf_alloc.append(mpf_i)
                entry_mpf = c_const

        solved_lines: list[SolvedLineValuation] = []
        max_res = Decimal("0")
        tot_duty_c = Decimal("0")
        tot_hmf_c = Decimal("0")
        tot_val_exact = Decimal("0")
        v_subj_exact = Decimal("0")

        for i, ln in enumerate(lines):
            v_i = v_list[i]
            adv_d = v_i * ln.ad_valorem_rate
            spec_d = ln.specific_rate * ln.physical_quantity
            line_duty_c = cents(adv_d + spec_d)
            line_hmf_c = cents(v_i * hmf_rate)

            if ddp_inv_flags[i]:
                res = abs((v_i + adv_d + spec_d + v_i * hmf_rate + mpf_alloc[i]) - base_b[i])
                max_res = max(max_res, res)

            v_i_c = cents(v_i)
            tot_val_exact += v_i
            tot_duty_c += line_duty_c
            tot_hmf_c += line_hmf_c
            if not ln.mpf_exempt:
                v_subj_exact += v_i

            solved_lines.append(
                SolvedLineValuation(
                    line_id=ln.line_id,
                    invoice_price_usd=inv_usd_list[i],
                    entered_value_exact=v_i,
                    entered_value_cents=v_i_c,
                    ad_valorem_duty_exact=adv_d,
                    specific_duty_exact=spec_d,
                    total_duty_cents=line_duty_c,
                    hmf_cents=line_hmf_c,
                    allocated_mpf_exact=mpf_alloc[i],
                    applied_additions=FrozenDict(adds_log[i]),
                    applied_deductions=FrozenDict(deds_log[i]),
                    rejected_adjustments=tuple(rejs_log[i]),
                )
            )

        entry_mpf_c = cents(entry_mpf)
        return SolvedEntryLedger(
            lines=tuple(solved_lines),
            total_entered_value_exact=tot_val_exact,
            total_entered_value_cents=cents(tot_val_exact),
            total_mpf_subject_value_exact=v_subj_exact,
            entry_mpf_cents=entry_mpf_c,
            mpf_regime=regime,
            total_duty_cents=tot_duty_c,
            total_hmf_cents=tot_hmf_c,
            total_payable_cents=tot_duty_c + entry_mpf_c + tot_hmf_c,
            max_ddp_residual=max_res,
        )
