"""
lextrade-kernel (Phase 2 v0.3.0) — Module 6: Frozen SQLite FTS5 Authority Store (HTSUS + CBP CROSS)
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Sequence

from lextrade_kernel.reconciler import canonical_sha256
from lextrade_kernel.tariff_dag import TariffWorld, normalize_digits

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class CrossRulingRecord:
    ruling_id: str
    ruling_date: str
    hts_codes: tuple[str, ...]
    gri_rules: tuple[str, ...]
    product_summary: str
    ruling_text: str
    revoked_by: str | None = None

    @property
    def is_active(self) -> bool:
        return self.revoked_by is None


@dataclass(frozen=True)
class CorpusIntegrityReport:
    snapshot_id: str
    expected_corpus_sha256: str
    computed_corpus_sha256: str
    hts_count: int
    ruling_count: int
    intact: bool


def sanitize_fts5_query(raw_query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(raw_query or "")
    if not tokens:
        return ""
    seen: set[str] = set()
    quoted: list[str] = []
    for tok in tokens[:24]:
        low = tok.lower()
        if low not in seen:
            seen.add(low)
            quoted.append(f'"{tok}"')
    return " OR ".join(quoted)


class FrozenAuthorityStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> "FrozenAuthorityStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS authority_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS hts_nodes (
                code TEXT PRIMARY KEY, parent_code TEXT, description TEXT NOT NULL,
                is_residual INTEGER NOT NULL, ad_valorem_rate TEXT NOT NULL,
                specific_rate TEXT NOT NULL, specific_unit TEXT NOT NULL,
                fta_mpf_exempt_origins_json TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS hts_fts USING fts5(
                code, description, content='hts_nodes', content_rowid='rowid'
            );
            CREATE TABLE IF NOT EXISTS cross_rulings (
                ruling_id TEXT PRIMARY KEY, ruling_date TEXT NOT NULL,
                hts_codes_json TEXT NOT NULL, gri_rules_json TEXT NOT NULL,
                product_summary TEXT NOT NULL, ruling_text TEXT NOT NULL, revoked_by TEXT
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS cross_fts USING fts5(
                ruling_id, hts_codes_json, product_summary, ruling_text,
                content='cross_rulings', content_rowid='rowid'
            );
            """
        )

    def load_snapshot(
        self, snapshot_id: str, world: TariffWorld,
        rulings: Sequence[CrossRulingRecord], effective_date: str = "2026-10-01",
    ) -> str:
        cur = self._conn.cursor()
        cur.execute("DELETE FROM authority_meta;")
        cur.execute("DELETE FROM hts_nodes;")
        cur.execute("DELETE FROM cross_rulings;")

        hts_canonical: list[dict[str, Any]] = []
        for code in sorted(world.nodes.keys()):
            n = world.nodes[code]
            origins_sorted = sorted(n.fta_mpf_exempt_origins)
            cur.execute(
                "INSERT INTO hts_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (n.code, n.parent_code, n.description, 1 if n.is_residual else 0,
                 str(n.ad_valorem_rate), str(n.specific_rate), n.specific_unit,
                 json.dumps(origins_sorted, separators=(",", ":"))),
            )
            hts_canonical.append({
                "code": n.code, "parent_code": n.parent_code, "description": n.description,
                "is_residual": bool(n.is_residual), "ad_valorem_rate": str(n.ad_valorem_rate),
                "specific_rate": str(n.specific_rate), "specific_unit": n.specific_unit,
                "fta_mpf_exempt_origins": origins_sorted,
            })

        seen_rids: set[str] = set()
        ruling_canonical: list[dict[str, Any]] = []
        for r in sorted(rulings, key=lambda rec: rec.ruling_id):
            rid = r.ruling_id.strip()
            if not rid:
                raise ValueError("CrossRulingRecord.ruling_id cannot be empty")
            if rid in seen_rids:
                raise ValueError(f"Duplicate CBP CROSS ruling_id: {rid!r}")
            seen_rids.add(rid)
            norm_codes = [normalize_digits(c) for c in r.hts_codes]
            if any(len(c) not in (4, 6, 8, 10) for c in norm_codes):
                raise ValueError(f"Invalid HTS code in ruling {rid!r}: {r.hts_codes!r}")
            cur.execute(
                "INSERT INTO cross_rulings VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rid, r.ruling_date, json.dumps(norm_codes, separators=(",", ":")),
                 json.dumps(list(r.gri_rules), separators=(",", ":")),
                 r.product_summary, r.ruling_text, r.revoked_by),
            )
            ruling_canonical.append({
                "ruling_id": rid, "ruling_date": r.ruling_date, "hts_codes": norm_codes,
                "gri_rules": list(r.gri_rules), "product_summary": r.product_summary,
                "ruling_text": r.ruling_text, "revoked_by": r.revoked_by,
            })

        hts_sha = canonical_sha256(hts_canonical)
        cross_sha = canonical_sha256(ruling_canonical)
        corpus_sha = canonical_sha256({
            "snapshot_id": snapshot_id, "effective_date": effective_date,
            "hts_sha256": hts_sha, "cross_sha256": cross_sha,
        })
        cur.executemany(
            "INSERT INTO authority_meta(key, value) VALUES (?, ?)",
            [("snapshot_id", snapshot_id), ("effective_date", effective_date),
             ("hts_sha256", hts_sha), ("cross_sha256", cross_sha), ("corpus_sha256", corpus_sha)],
        )
        cur.execute("INSERT INTO hts_fts(hts_fts) VALUES('rebuild');")
        cur.execute("INSERT INTO cross_fts(cross_fts) VALUES('rebuild');")
        self._conn.commit()
        return corpus_sha

    def get_meta(self) -> dict[str, str]:
        return {str(r["key"]): str(r["value"]) for r in self._conn.execute("SELECT key, value FROM authority_meta ORDER BY key")}

    def verify_corpus_integrity(self) -> CorpusIntegrityReport:
        meta = self.get_meta()
        hts_rows = self._conn.execute("SELECT * FROM hts_nodes ORDER BY code").fetchall()
        hts_can = [{
            "code": r["code"], "parent_code": r["parent_code"], "description": r["description"],
            "is_residual": bool(r["is_residual"]), "ad_valorem_rate": r["ad_valorem_rate"],
            "specific_rate": r["specific_rate"], "specific_unit": r["specific_unit"],
            "fta_mpf_exempt_origins": json.loads(r["fta_mpf_exempt_origins_json"]),
        } for r in hts_rows]
        r_rows = self._conn.execute("SELECT * FROM cross_rulings ORDER BY ruling_id").fetchall()
        r_can = [{
            "ruling_id": r["ruling_id"], "ruling_date": r["ruling_date"],
            "hts_codes": json.loads(r["hts_codes_json"]), "gri_rules": json.loads(r["gri_rules_json"]),
            "product_summary": r["product_summary"], "ruling_text": r["ruling_text"], "revoked_by": r["revoked_by"],
        } for r in r_rows]
        comp = canonical_sha256({
            "snapshot_id": meta.get("snapshot_id", ""), "effective_date": meta.get("effective_date", ""),
            "hts_sha256": canonical_sha256(hts_can), "cross_sha256": canonical_sha256(r_can),
        })
        exp = meta.get("corpus_sha256", "")
        return CorpusIntegrityReport(meta.get("snapshot_id", ""), exp, comp, len(hts_rows), len(r_rows), bool(exp) and exp == comp)

    def search_hts(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        safe_q = sanitize_fts5_query(query)
        if not safe_q or limit <= 0:
            return []
        rows = self._conn.execute(
            """
            SELECT h.code, h.parent_code, h.description, h.ad_valorem_rate,
                   h.specific_rate, h.specific_unit, h.fta_mpf_exempt_origins_json
            FROM hts_fts f JOIN hts_nodes h ON h.rowid = f.rowid
            WHERE hts_fts MATCH ? ORDER BY bm25(hts_fts), h.code LIMIT ?
            """,
            (safe_q, int(limit)),
        ).fetchall()
        return [{
            "code": r["code"], "parent_code": r["parent_code"], "description": r["description"],
            "ad_valorem_rate": Decimal(r["ad_valorem_rate"]), "specific_rate": Decimal(r["specific_rate"]),
            "specific_unit": r["specific_unit"], "fta_mpf_exempt_origins": tuple(json.loads(r["fta_mpf_exempt_origins_json"])),
        } for r in rows]

    def lookup_ruling(self, ruling_id: str) -> CrossRulingRecord | None:
        r = self._conn.execute("SELECT * FROM cross_rulings WHERE ruling_id = ?", (ruling_id.strip(),)).fetchone()
        if r is None:
            return None
        return CrossRulingRecord(
            r["ruling_id"], r["ruling_date"], tuple(json.loads(r["hts_codes_json"])),
            tuple(json.loads(r["gri_rules_json"])), r["product_summary"], r["ruling_text"], r["revoked_by"],
        )

    def search_cross_rulings(self, query: str, limit: int = 10, *, active_only: bool = True) -> list[CrossRulingRecord]:
        safe_q = sanitize_fts5_query(query)
        if not safe_q or limit <= 0:
            return []
        extra = "AND c.revoked_by IS NULL" if active_only else ""
        rows = self._conn.execute(
            f"""
            SELECT c.* FROM cross_fts f JOIN cross_rulings c ON c.rowid = f.rowid
            WHERE cross_fts MATCH ? {extra} ORDER BY bm25(cross_fts), c.ruling_id LIMIT ?
            """,
            (safe_q, int(limit)),
        ).fetchall()
        return [CrossRulingRecord(
            r["ruling_id"], r["ruling_date"], tuple(json.loads(r["hts_codes_json"])),
            tuple(json.loads(r["gri_rules_json"])), r["product_summary"], r["ruling_text"], r["revoked_by"],
        ) for r in rows]
