"""
lextrade-kernel (Phase 2 v0.3.0) — Module 7: Alpha-Equivalent Counterfactual Legal-World Compiler
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import random
import re
from typing import Mapping, Sequence

from lextrade_kernel.cross_store import CrossRulingRecord
from lextrade_kernel.k3_ast import FrozenDict
from lextrade_kernel.reconciler import canonical_sha256
from lextrade_kernel.tariff_dag import (
    Chapter99Exclusion,
    Chapter99Remedy,
    GRIProofStep,
    LegalNote,
    TariffNode,
    TariffWorld,
    normalize_digits,
)


def format_hts_dotted(code: str) -> str:
    d = normalize_digits(code)
    if len(d) == 4:
        return d
    if len(d) == 6:
        return f"{d[:4]}.{d[4:6]}"
    if len(d) == 8:
        return f"{d[:4]}.{d[4:6]}.{d[6:8]}"
    if len(d) == 10:
        return f"{d[:4]}.{d[4:6]}.{d[6:8]}.{d[8:10]}"
    return d


def _seeded_derangement(items: list[str], rng: random.Random) -> dict[str, str]:
    n = len(items)
    if n < 2:
        raise ValueError("Derangement requires at least 2 symbols")
    perm = list(items)
    for i in range(n - 1, 0, -1):
        j = rng.randrange(0, i)
        perm[i], perm[j] = perm[j], perm[i]
    return dict(zip(items, perm))


def _single_pass_replace(text: str, replacements: Mapping[str, str]) -> str:
    if not text or not replacements:
        return text
    keys = sorted(replacements.keys(), key=len, reverse=True)
    return re.compile("|".join(re.escape(k) for k in keys)).sub(lambda m: replacements[m.group(0)], text)


@dataclass(frozen=True)
class CounterfactualWorldBundle:
    seed: int
    source_world_id: str
    world: TariffWorld
    code_map: Mapping[str, str]
    inverse_code_map: Mapping[str, str]
    ch99_map: Mapping[str, str]
    inverse_ch99_map: Mapping[str, str]
    note_id_map: Mapping[str, str]
    inverse_note_id_map: Mapping[str, str]
    ruling_id_map: Mapping[str, str]
    mutated_rulings: tuple[CrossRulingRecord, ...]
    world_sha256: str

    def __post_init__(self) -> None:
        for attr in ("code_map", "inverse_code_map", "ch99_map", "inverse_ch99_map", "note_id_map", "inverse_note_id_map", "ruling_id_map"):
            val = getattr(self, attr)
            if not isinstance(val, FrozenDict):
                object.__setattr__(self, attr, FrozenDict(val))

    def translate_hts(self, orig_code: str) -> str:
        return self.code_map[normalize_digits(orig_code)]

    def translate_ch99(self, orig_code: str) -> str:
        return self.ch99_map[normalize_digits(orig_code)]

    def translate_proof(self, orig_proof: Sequence[GRIProofStep]) -> tuple[GRIProofStep, ...]:
        return tuple(
            GRIProofStep(
                gri_rule=s.gri_rule,
                from_code="" if s.from_code == "" else self.code_map[s.from_code],
                to_code=self.code_map[s.to_code],
                cited_note_ids=tuple(self.note_id_map[nid] for nid in s.cited_note_ids),
                eliminated_codes=tuple(self.code_map[ec] for ec in s.eliminated_codes),
                evidence_doc_ids=s.evidence_doc_ids,
            )
            for s in orig_proof
        )


def _perturb_nonzero(orig: Decimal, pool: Sequence[Decimal], rng: random.Random) -> Decimal:
    if orig == 0:
        return Decimal("0")
    choices = [r for r in pool if r != orig]
    return rng.choice(choices) if choices else orig


def mutate_world_isomorphic(
    seed_world: TariffWorld,
    seed: int,
    *,
    rulings: Sequence[CrossRulingRecord] = (),
    perturb_rates: bool = True,
) -> CounterfactualWorldBundle:
    rng = random.Random(seed)
    depth0_perm = _seeded_derangement([f"{i:02d}" for i in range(98)], rng)
    deeper_perms = [_seeded_derangement([f"{i:02d}" for i in range(100)], rng) for _ in range(4)]

    def permute_hts(code: str) -> str:
        d = normalize_digits(code)
        if len(d) not in (2, 4, 6, 8, 10) or d[0:2] not in depth0_perm:
            raise ValueError(f"Cannot permute HTS code: {code!r}")
        parts = [depth0_perm[d[0:2]]]
        for depth in range(1, len(d) // 2):
            parts.append(deeper_perms[depth - 1][d[2 * depth : 2 * depth + 2]])
        return "".join(parts)

    all_hts: set[str] = set(seed_world.nodes.keys())
    for note in seed_world.legal_notes.values():
        all_hts.add(note.target_code)
    for rem in seed_world.ch99_remedies.values():
        all_hts.update(rem.target_hts_prefixes)
    for r in rulings:
        all_hts.update(normalize_digits(c) for c in r.hts_codes)

    code_map = {c: permute_hts(c) for c in sorted(all_hts, key=lambda x: (len(x), x))}
    inv_code = {v: k for k, v in code_map.items()}

    orig_ch99: set[str] = set(seed_world.ch99_remedies.keys())
    for rem in seed_world.ch99_remedies.values():
        for exc in rem.exclusions:
            orig_ch99.add(exc.exclusion_code)

    ch99_map: dict[str, str] = {}
    used_ch99: set[str] = set(orig_ch99)
    for old_c in sorted(orig_ch99):
        slen = len(old_c) - 4
        lo, hi = 10 ** (slen - 1), (10 ** slen) - 1
        while True:
            cand = f"9903{rng.randint(lo, hi)}"
            if cand not in used_ch99:
                ch99_map[old_c] = cand
                used_ch99.add(cand)
                break
    inv_ch99 = {v: k for k, v in ch99_map.items()}

    note_id_map = {nid: f"NOTE_CF{seed}_{idx:03d}" for idx, nid in enumerate(sorted(seed_world.legal_notes.keys()), 1)}
    inv_note = {v: k for k, v in note_id_map.items()}
    ruling_id_map = {r.ruling_id: f"CF{seed}R{idx:05d}" for idx, r in enumerate(sorted(rulings, key=lambda x: x.ruling_id), 1)}

    repl: dict[str, str] = {}
    for old_c, new_c in code_map.items():
        if len(old_c) >= 4:
            repl[old_c] = new_c
            repl[format_hts_dotted(old_c)] = format_hts_dotted(new_c)
    for old_c, new_c in ch99_map.items():
        repl[old_c] = new_c
        repl[format_hts_dotted(old_c)] = format_hts_dotted(new_c)
    repl.update(note_id_map)
    repl.update(ruling_id_map)

    adv_pool = (Decimal("0.014"), Decimal("0.022"), Decimal("0.037"), Decimal("0.052"), Decimal("0.075"), Decimal("0.115"), Decimal("0.195"), Decimal("0.285"))
    spec_pool = (Decimal("0.08"), Decimal("0.12"), Decimal("0.18"), Decimal("0.27"), Decimal("0.35"), Decimal("0.48"), Decimal("0.65"))
    ch99_pool = (Decimal("0.10"), Decimal("0.15"), Decimal("0.20"), Decimal("0.25"), Decimal("0.30"), Decimal("0.35"))

    new_nodes = {}
    for old_c in sorted(seed_world.nodes.keys()):
        n = seed_world.nodes[old_c]
        nc = code_map[old_c]
        new_nodes[nc] = TariffNode(
            code=nc,
            parent_code=code_map[n.parent_code] if n.parent_code else None,
            description=_single_pass_replace(n.description, repl),
            predicate=n.predicate,
            is_residual=n.is_residual,
            ad_valorem_rate=_perturb_nonzero(n.ad_valorem_rate, adv_pool, rng) if perturb_rates else n.ad_valorem_rate,
            specific_rate=_perturb_nonzero(n.specific_rate, spec_pool, rng) if perturb_rates else n.specific_rate,
            specific_unit=n.specific_unit,
            fta_mpf_exempt_origins=n.fta_mpf_exempt_origins,
        )

    new_notes = {
        note_id_map[nid]: LegalNote(
            note_id=note_id_map[nid], rule_type=n.rule_type, condition=n.condition,
            target_code=code_map[n.target_code], priority=n.priority, text=_single_pass_replace(n.text, repl),
        )
        for nid, n in sorted(seed_world.legal_notes.items())
    }

    new_rems = {}
    for rc in sorted(seed_world.ch99_remedies.keys()):
        rem = seed_world.ch99_remedies[rc]
        nrc = ch99_map[rc]
        new_rems[nrc] = Chapter99Remedy(
            remedy_code=nrc,
            target_hts_prefixes=tuple(code_map[p] for p in rem.target_hts_prefixes),
            origin_countries=rem.origin_countries,
            condition=rem.condition,
            extra_ad_valorem_rate=_perturb_nonzero(rem.extra_ad_valorem_rate, ch99_pool, rng) if perturb_rates else rem.extra_ad_valorem_rate,
            exclusions=tuple(
                Chapter99Exclusion(ch99_map[e.exclusion_code], e.condition, _single_pass_replace(e.text, repl))
                for e in rem.exclusions
            ),
            text=_single_pass_replace(rem.text, repl),
        )

    mut_rulings = tuple(
        CrossRulingRecord(
            ruling_id=ruling_id_map[r.ruling_id],
            ruling_date=r.ruling_date,
            hts_codes=tuple(code_map[normalize_digits(c)] for c in r.hts_codes),
            gri_rules=r.gri_rules,
            product_summary=_single_pass_replace(r.product_summary, repl),
            ruling_text=_single_pass_replace(r.ruling_text, repl),
            revoked_by=None if r.revoked_by is None else ruling_id_map.get(r.revoked_by, f"CF{seed}_REV_{r.revoked_by}"),
        )
        for r in sorted(rulings, key=lambda x: x.ruling_id)
    )

    cf_id = f"{seed_world.world_id}__CF{seed}"
    cf_world = TariffWorld(cf_id, new_nodes, new_notes, new_rems)
    w_sha = canonical_sha256({
        "world_id": cf_id, "seed": seed, "code_map": code_map, "ch99_map": ch99_map, "note_id_map": note_id_map,
    })
    return CounterfactualWorldBundle(
        seed, seed_world.world_id, cf_world, FrozenDict(code_map), FrozenDict(inv_code),
        FrozenDict(ch99_map), FrozenDict(inv_ch99), FrozenDict(note_id_map), FrozenDict(inv_note),
        FrozenDict(ruling_id_map), mut_rulings, w_sha,
    )
