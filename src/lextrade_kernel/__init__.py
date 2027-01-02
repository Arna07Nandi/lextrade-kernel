"""lextrade-kernel (v0.3.3): Phase 1 Kernel + Phase 2 USITC Compiler, Counterfactual Mutator & Tool Sandbox."""

from lextrade_kernel.cross_store import (
    CorpusIntegrityReport,
    CrossRulingRecord,
    FrozenAuthorityStore,
    sanitize_fts5_query,
)
from lextrade_kernel.episode_factory import (
    CustomsEpisode,
    EpisodeArchetype,
    build_compiled_multichapter_world,
    generate_episode,
    sample_usitc_multichapter_json,
)
from lextrade_kernel.k3_ast import (
    All, AnyOf, Const, Contains, Eq, EvalResult, Expr, FrozenDict, InSet, K3, Neq, Not, NumCmp, RatioGte,
)
from lextrade_kernel.mutator import (
    CounterfactualWorldBundle,
    format_hts_dotted,
    mutate_world_isomorphic,
)
from lextrade_kernel.reconciler import (
    AgentDecision, AgentLineClaim, InvoiceLineDoc, ProofCarryingEntryPacket,
    TradeDocumentBundle, canonical_sha256, compile_and_verify_pcep, reconcile_trade_documents,
)
from lextrade_kernel.sandbox import OPENAI_TOOL_SCHEMAS, TradeComplianceSandbox
from lextrade_kernel.tariff_dag import (
    Chapter99Exclusion, Chapter99Remedy, ClassificationOutcome, GRIProofStep,
    LegalNote, TariffNode, TariffWorld, normalize_digits, parse_strict_tariff_code,
)
from lextrade_kernel.usitc_compiler import (
    CompiledUSITCWorld, FTA_SPI_TO_MPF_EXEMPT_ORIGINS, NodePredicateOverlay,
    ParsedDutyRate, UnsupportedDutyRateError, compile_usitc_file,
    compile_usitc_json_to_world, fetch_usitc_chapter_json,
    parse_special_fta_mpf_exempt_origins, parse_usitc_duty_rate,
)
from lextrade_kernel.valuation_solver import (
    ApportionedAssist, HMF_RATE, MPF_MAX, MPF_MIN, MPF_RATE,
    SolvedEntryLedger, SolvedLineValuation, ValuationLineSpec, cents, solve_entry_valuation,
)

__version__ = "0.3.3"

__all__ = [
    "__version__",
    "CorpusIntegrityReport",
    "CrossRulingRecord",
    "FrozenAuthorityStore",
    "sanitize_fts5_query",
    "CustomsEpisode",
    "EpisodeArchetype",
    "build_compiled_multichapter_world",
    "generate_episode",
    "sample_usitc_multichapter_json",
    "All", "AnyOf", "Const", "Contains", "Eq", "EvalResult", "Expr", "FrozenDict",
    "InSet", "K3", "Neq", "Not", "NumCmp", "RatioGte",
    "CounterfactualWorldBundle",
    "format_hts_dotted",
    "mutate_world_isomorphic",
    "AgentDecision", "AgentLineClaim", "InvoiceLineDoc", "ProofCarryingEntryPacket",
    "TradeDocumentBundle", "canonical_sha256", "compile_and_verify_pcep", "reconcile_trade_documents",
    "OPENAI_TOOL_SCHEMAS", "TradeComplianceSandbox",
    "Chapter99Exclusion", "Chapter99Remedy", "ClassificationOutcome", "GRIProofStep",
    "LegalNote", "TariffNode", "TariffWorld", "normalize_digits", "parse_strict_tariff_code",
    "CompiledUSITCWorld", "FTA_SPI_TO_MPF_EXEMPT_ORIGINS", "NodePredicateOverlay",
    "ParsedDutyRate", "UnsupportedDutyRateError", "compile_usitc_file",
    "compile_usitc_json_to_world", "fetch_usitc_chapter_json",
    "parse_special_fta_mpf_exempt_origins", "parse_usitc_duty_rate",
    "ApportionedAssist", "HMF_RATE", "MPF_MAX", "MPF_MIN", "MPF_RATE",
    "SolvedEntryLedger", "SolvedLineValuation", "ValuationLineSpec", "cents", "solve_entry_valuation",
]

try:
    from lextrade_kernel.verifiers_v1 import LexTradeTaskset
    __all__.append("LexTradeTaskset")
except ImportError:
    pass
