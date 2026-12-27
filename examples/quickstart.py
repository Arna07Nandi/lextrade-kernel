"""Minimal end-to-end demo of lextrade-kernel (Phase 1 v0.2.0)."""
from __future__ import annotations

from decimal import Decimal
import json

from lextrade_kernel import (
    AgentDecision,
    AgentLineClaim,
    All,
    ApportionedAssist,
    Chapter99Exclusion,
    Chapter99Remedy,
    Const,
    Eq,
    InvoiceLineDoc,
    LegalNote,
    TariffNode,
    TariffWorld,
    TradeDocumentBundle,
    compile_and_verify_pcep,
)


def main() -> None:
    world = TariffWorld(
        world_id="DEMO-USITC-V1",
        nodes={
            "8504": TariffNode("8504", None, "Transformers & static converters", predicate=Eq("family", "converter")),
            "850440": TariffNode("850440", "8504", "Static converters", predicate=Eq("is_part", False)),
            "85044060": TariffNode("85044060", "850440", "ADP power supplies", predicate=Eq("solely_adp", True)),
            "8504406001": TariffNode("8504406001", "85044060", "ADP <= 50W", is_residual=True),
            "85044095": TariffNode("85044095", "850440", "Other static converters", is_residual=True),
            "8504409580": TariffNode(
                "8504409580", "85044095", "Industrial static converters",
                is_residual=True, ad_valorem_rate=Decimal("0.025"), specific_rate=Decimal("0.20"),
            ),
        },
        legal_notes={
            "CH85_NOTE_6": LegalNote(
                "CH85_NOTE_6", "EXCLUDES",
                All((Eq("family", "converter"), Eq("is_part", False), Eq("solely_adp", False))),
                "85044060", priority=1,
            )
        },
        ch99_remedies={
            "99038803": Chapter99Remedy(
                "99038803", ("85044095",), frozenset({"CN"}), Const(True), Decimal("0.25"),
                exclusions=(Chapter99Exclusion("99038869", Eq("medical_psu", True)),),
            )
        },
    )

    bundle = TradeDocumentBundle(
        shipment_id="DEMO-SHP-001",
        transport_mode="vessel",
        invoice_lines=(
            InvoiceLineDoc(
                line_id="L1",
                description="Industrial 48V 20A Static Converter",
                origin_country="CN",
                incoterm="DDP",
                quantity=Decimal("500"),
                unit_price_foreign=Decimal("80.00"),
                currency="EUR",
                fx_rate_to_usd=Decimal("1.25"),  # EUR 40,000 -> $50,000 USD
                net_weight_kg=Decimal("500"),
                supplier_suggested_hs="8504.40.60.01",
                assist=ApportionedAssist(Decimal("20000"), Decimal("500"), Decimal("5000")),  # +$2,000
                buying_commission_usd=Decimal("750"),
                us_post_import_freight_usd=Decimal("1500"),
                ddp_duty_separately_identified=True,
                physical_quantity_for_specific=Decimal("500"),
                product_facts={"family": "converter", "is_part": False, "solely_adp": False, "medical_psu": False},
            ),
        ),
        invoice_declared_total_foreign=Decimal("40000.00"),
        packing_list_qty_by_line={"L1": Decimal("500")},
        packing_list_net_kg_by_line={"L1": Decimal("500")},
        packing_list_gross_kg_total=Decimal("550"),
        bol_gross_kg_total=Decimal("550"),
        bol_freight_terms="FREIGHT_PREPAID",
        carrier_freight_actual_usd_by_line={"L1": Decimal("3200")},
        insurance_actual_usd_by_line={"L1": Decimal("400")},
        coo_origin_by_line={"L1": "CN"},
    )

    cls = world.classify_goods({**bundle.invoice_lines[0].product_facts, "origin_country": "CN"})

    decision = AgentDecision(
        action="SUBMIT_ENTRY",
        line_claims=(
            AgentLineClaim(
                line_id="L1",
                hts_10="8504.40.95.80",
                ch99_codes=("9903.88.03",),
                gri_proof=cls.canonical_proof,
                claimed_entered_value_cents=Decimal("36570.67"),
                claimed_duty_cents=Decimal("10156.93"),
                claimed_hmf_cents=Decimal("45.71"),
                claimed_deductions=(
                    "intl_freight_carrier_actual",
                    "intl_insurance_actual",
                    "us_post_import_freight_1401a_b3A",
                ),
                rejected_adjustments=("EXCLUDED_BUYING_COMMISSION_NOT_DUTIABLE",),
            ),
        ),
        claimed_entry_mpf_cents=Decimal("126.68"),
        claimed_mpf_regime="LINEAR_0.3464PCT",
        claimed_total_payable_cents=Decimal("10329.32"),
        flagged_discrepancies=frozenset({"L1:SUPPLIER_HS_INCORRECT"}),
    )

    pcep = compile_and_verify_pcep(
        world=world,
        bundle=bundle,
        accessed_docs={
            "commercial_invoice", "packing_list", "bill_of_lading",
            "carrier_freight_invoice", "insurance_certificate", "certificate_of_origin",
        },
        queried_notes={"CH85_NOTE_6"},
        decision=decision,
    )
    print(json.dumps(pcep.to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
