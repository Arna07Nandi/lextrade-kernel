"""lextrade-kernel (Phase 1): Deterministic Customs Compliance & Proof-Carrying Entry Kernel."""

from lextrade_kernel.k3_ast import (
    All,
    AnyOf,
    Const,
    Contains,
    Eq,
    EvalResult,
    Expr,
    InSet,
    K3,
    Neq,
    Not,
    NumCmp,
    RatioGte,
)
from lextrade_kernel.reconciler import (
    AgentDecision,
    AgentLineClaim,
    InvoiceLineDoc,
    ProofCarryingEntryPacket,
    TradeDocumentBundle,
    canonical_sha256,
    compile_and_verify_pcep,
    reconcile_trade_documents,
)
from lextrade_kernel.tariff_dag import (
    Chapter99Exclusion,
    Chapter99Remedy,
    ClassificationOutcome,
    GRIProofStep,
    LegalNote,
    TariffNode,
    TariffWorld,
    normalize_digits,
)
from lextrade_kernel.valuation_solver import (
    ApportionedAssist,
    HMF_RATE,
    MPF_MAX,
    MPF_MIN,
    MPF_RATE,
    SolvedEntryLedger,
    SolvedLineValuation,
    ValuationLineSpec,
    cents,
    solve_entry_valuation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "K3", "EvalResult", "Expr", "Const", "Not", "All", "AnyOf",
    "Eq", "Neq", "InSet", "NumCmp", "RatioGte", "Contains",
    "LegalNote", "Chapter99Exclusion", "Chapter99Remedy", "TariffNode",
    "GRIProofStep", "ClassificationOutcome", "TariffWorld", "normalize_digits",
    "MPF_RATE", "MPF_MIN", "MPF_MAX", "HMF_RATE", "cents",
    "ApportionedAssist", "ValuationLineSpec", "SolvedLineValuation",
    "SolvedEntryLedger", "solve_entry_valuation",
    "canonical_sha256", "InvoiceLineDoc", "TradeDocumentBundle",
    "reconcile_trade_documents", "AgentLineClaim", "AgentDecision",
    "ProofCarryingEntryPacket", "compile_and_verify_pcep",
]
