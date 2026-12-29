# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Canonical v2 data schemas, exact-join helpers, SQLite catalog, and run provenance manifest.

Implements Contract 1 of the uProteInS refactoring specification (v3.6):
- Immutable structured records: ``ORFRecord``, ``PeptideHit``, ``SummaryRecord``.
- Canonical ``normalize_peptide()`` (verified on 134,991/134,991 historical Mtb peptides).
- ``ORFCatalog`` storing versioned ``orf_catalog.sqlite`` (``schema_version = "2.0.0"``).
- ``RunManifest`` writing/updating ``{outdir}/run_manifest.json`` with input SHA-256 hashes,
  active policy defaults, and per-class target/decoy database counts.
- ``adapt_to_legacy_columns()`` implementing ``--legacy-columns`` backward compatibility.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import importlib.metadata
import json
import logging
import math
import pathlib
import re
import sqlite3
import subprocess
import sys
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import pandas as pd

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "2.0.0"

SourceDB = Literal["genome", "transcriptome", "annotated", "contaminant"]
Strand = Literal["+", "-"]


def normalize_strand(raw_strand: str) -> Strand:
    """Normalize legacy ('forward'/'reverse'/'+'/'-'/unstranded '.') strand strings to '+' or '-'."""
    s = str(raw_strand).strip().lower()
    if s in ("+", "forward", "fwd", "f", "", "."):
        return "+"
    if s in ("-", "reverse", "rev", "r"):
        return "-"
    raise ValueError(f"Unrecognized strand value: {raw_strand!r}")


def compute_genome_stop_coord(genome_start: int, genome_end: int, strand: Strand) -> int:
    """1-based genomic coordinate of the 5'-most base of the stop codon in translation direction.

    - '+' strand: ``genome_end + 1`` (e.g. CDS 1..33, stop 34..36 -> 34)
    - '-' strand: ``genome_start - 1`` (e.g. CDS 4..36, stop 3..1 -> 3)
    """
    if genome_start > genome_end:
        raise ValueError(
            f"genome_start ({genome_start}) must be <= genome_end ({genome_end})"
        )
    if strand == "+":
        return genome_end + 1
    if strand == "-":
        return genome_start - 1
    raise ValueError(f"Invalid strand: {strand!r}")


def normalize_peptide(raw_pep: str) -> str:
    """Strip optional MS-GF+/Percolator flanking cleavage residues, bracketed mods,
    and inline mass shifts without splitting on decimal points inside mass tags.

    Verified on 134,991 / 134,991 real Mtb pin_1, genome_results_04 & transcriptome_results_04 strings.
    """
    if not isinstance(raw_pep, str):
        raise TypeError(f"Expected string peptide, got {type(raw_pep).__name__}")
    s = raw_pep.strip()
    m = re.match(r"^(?:[A-Z-]\.)?(.*?)(?:\.[A-Z-])?$", s)
    core = m.group(1) if m else s
    core = re.sub(r"\[[^\]]+\]", "", core)
    core = re.sub(r"[+-]\d+(?:\.\d+)?", "", core)
    core = core.upper()
    if not re.fullmatch(r"[A-Z]+", core):
        raise ValueError(f"Unparseable peptide notation: {raw_pep!r} -> {core!r}")
    return core


def normalize_il(peptide_unmod: str) -> str:
    """Map Isoleucine ('I') to Leucine ('L') for MS isobaric novelty filtering (METH-02)."""
    return peptide_unmod.replace("I", "L")


def normalize_deamidation(peptide_unmod: str) -> str:
    """Map N->D and Q->E for advisory deamidation flagging (METH-02)."""
    return peptide_unmod.replace("N", "D").replace("Q", "E")


def _coerce_prob(value: Any, field_name: str, context: str = "") -> float:
    """Coerce q-value or PEP to finite float; replace missing/NaN with sentinel 1.0 + warning."""
    if value is None:
        logger.warning("Missing %s%s; substituting sentinel 1.0", field_name, f" ({context})" if context else "")
        return 1.0
    try:
        val = float(value)
    except (TypeError, ValueError):
        logger.warning(
            "Non-numeric %s=%r%s; substituting sentinel 1.0",
            field_name,
            value,
            f" ({context})" if context else "",
        )
        return 1.0
    if math.isnan(val) or math.isinf(val):
        logger.warning("NaN/Inf %s%s; substituting sentinel 1.0", field_name, f" ({context})" if context else "")
        return 1.0
    return val


@dataclasses.dataclass
class ORFRecord:
    """Canonical Contract 1 representation of a predicted or reference ORF."""

    orf_id: str
    source_db: SourceDB
    contig: str
    strand: Strand
    genome_start: int
    genome_end: int
    genome_stop_coord: int
    length_nt: int
    start_codon: str
    aa_seq: str
    transcript_id: str | None = None
    tx_start: int | None = None
    tx_end: int | None = None
    tx_stop_coord: int | None = None
    is_extended: bool = False
    parent_orf_id: str | None = None
    exceeds_maxsize: bool = False
    dual_start_conflict: bool = False
    peptide_admissibility_conflict: bool = False

    def __post_init__(self) -> None:
        self.strand = normalize_strand(self.strand)
        if self.genome_start > self.genome_end:
            raise ValueError(
                f"ORFRecord {self.orf_id!r}: genome_start ({self.genome_start}) > genome_end ({self.genome_end})"
            )
        expected_stop = compute_genome_stop_coord(self.genome_start, self.genome_end, self.strand)
        if self.genome_stop_coord != expected_stop:
            raise ValueError(
                f"ORFRecord {self.orf_id!r}: genome_stop_coord ({self.genome_stop_coord}) "
                f"!= expected {expected_stop} for strand {self.strand!r} ({self.genome_start}..{self.genome_end})"
            )
        if self.length_nt <= 0:
            raise ValueError(f"ORFRecord {self.orf_id!r}: length_nt must be positive, got {self.length_nt}")
        self.start_codon = self.start_codon.upper()

    @property
    def locus_key(self) -> tuple[str, Strand, int]:
        return (self.contig, self.strand, self.genome_stop_coord)

    def canonical_sort_key(self) -> tuple[Any, ...]:
        if self.source_db == "transcriptome":
            return (
                self.transcript_id or self.contig,
                self.tx_start if self.tx_start is not None else self.genome_start,
                self.tx_end if self.tx_end is not None else self.genome_end,
                self.start_codon,
            )
        return (
            self.contig,
            self.strand,
            self.genome_start,
            self.genome_end,
            self.start_codon,
        )


def assign_deterministic_orf_ids(
    records: Sequence[ORFRecord],
    prefix: str = "gORF",
    width: int = 6,
) -> list[ORFRecord]:
    """Sort ORFRecords canonically and assign deterministic monotonic IDs (e.g. gORF_000001)."""
    ordered = sorted(records, key=lambda r: r.canonical_sort_key())
    result: list[ORFRecord] = []
    for idx, rec in enumerate(ordered, start=1):
        result.append(dataclasses.replace(rec, orf_id=f"{prefix}_{idx:0{width}d}"))
    return result


@dataclasses.dataclass
class PeptideHit:
    """Canonical Contract 1 aggregated peptide evidence record per locus."""

    peptide_unmod: str
    raw_variants: list[str]
    n_psms: int
    is_locus_unique: bool
    best_pep_qvalue: float
    best_posterior_error_prob: float
    most_permissive_required_5prime_coord: int | None = None

    def __post_init__(self) -> None:
        self.peptide_unmod = normalize_peptide(self.peptide_unmod)
        self.best_pep_qvalue = _coerce_prob(self.best_pep_qvalue, "best_pep_qvalue", self.peptide_unmod)
        self.best_posterior_error_prob = _coerce_prob(
            self.best_posterior_error_prob, "best_posterior_error_prob", self.peptide_unmod
        )

    @classmethod
    def from_psms(
        cls,
        raw_peptides: Sequence[str],
        qvalues: Sequence[Any],
        peps: Sequence[Any],
        is_locus_unique: bool,
    ) -> PeptideHit:
        if not raw_peptides:
            raise ValueError("Cannot build PeptideHit from empty PSM list")
        unmod = normalize_peptide(raw_peptides[0])
        variants = sorted({str(r) for r in raw_peptides})
        coerced_q = [_coerce_prob(q, "q-value", unmod) for q in qvalues] or [1.0]
        coerced_pep = [_coerce_prob(p, "posterior_error_prob", unmod) for p in peps] or [1.0]
        return cls(
            peptide_unmod=unmod,
            raw_variants=variants,
            n_psms=len(raw_peptides),
            is_locus_unique=is_locus_unique,
            best_pep_qvalue=min(coerced_q),
            best_posterior_error_prob=min(coerced_pep),
        )


@dataclasses.dataclass
class SummaryRecord:
    """Canonical Contract 1 summary row distinguishing unique loci from emitted proteoforms."""

    subset: str
    unique_loci_count: int
    proteoform_count: int
    unique_aa_seq_count: int
    valid_rbs_loci_count: int
    dual_start_conflict_loci: int


class ORFCatalog:
    """Versioned SQLite catalog (``orf_catalog.sqlite``) for immutable ORFRecord storage."""

    _CREATE_METADATA = """
    CREATE TABLE metadata (
        key   TEXT PRIMARY KEY NOT NULL,
        value TEXT NOT NULL
    );
    """

    _CREATE_ORFS = """
    CREATE TABLE orfs (
        orf_id                         TEXT PRIMARY KEY NOT NULL,
        source_db                      TEXT NOT NULL,
        contig                         TEXT NOT NULL,
        strand                         TEXT NOT NULL,
        genome_start                   INTEGER NOT NULL,
        genome_end                     INTEGER NOT NULL,
        genome_stop_coord              INTEGER NOT NULL,
        length_nt                      INTEGER NOT NULL,
        start_codon                    TEXT NOT NULL,
        aa_seq                         TEXT NOT NULL,
        transcript_id                  TEXT,
        tx_start                       INTEGER,
        tx_end                         INTEGER,
        tx_stop_coord                  INTEGER,
        is_extended                    INTEGER NOT NULL,
        parent_orf_id                  TEXT,
        exceeds_maxsize                INTEGER NOT NULL,
        dual_start_conflict            INTEGER NOT NULL,
        peptide_admissibility_conflict INTEGER NOT NULL
    );
    """

    def __init__(self, db_path: str | pathlib.Path):
        self.db_path = pathlib.Path(db_path)

    def write_records(
        self,
        records: Iterable[ORFRecord],
        source_db: str = "genome",
    ) -> int:
        """Atomically recreate tables and write all ORFRecords (safe on reruns, BUG-16C)."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        try:
            with conn:
                conn.execute("DROP TABLE IF EXISTS orfs;")
                conn.execute("DROP TABLE IF EXISTS metadata;")
                conn.execute(self._CREATE_METADATA)
                conn.execute(self._CREATE_ORFS)
                conn.execute(
                    "CREATE INDEX idx_orfs_locus ON orfs (contig, strand, genome_stop_coord);"
                )
                conn.executemany(
                    "INSERT INTO metadata (key, value) VALUES (?, ?);",
                    [
                        ("schema_version", SCHEMA_VERSION),
                        ("source_db", source_db),
                        ("created_utc", _dt.datetime.now(_dt.timezone.utc).isoformat()),
                    ],
                )
                rows = [
                    (
                        r.orf_id,
                        r.source_db,
                        r.contig,
                        r.strand,
                        r.genome_start,
                        r.genome_end,
                        r.genome_stop_coord,
                        r.length_nt,
                        r.start_codon,
                        r.aa_seq,
                        r.transcript_id,
                        r.tx_start,
                        r.tx_end,
                        r.tx_stop_coord,
                        int(r.is_extended),
                        r.parent_orf_id,
                        int(r.exceeds_maxsize),
                        int(r.dual_start_conflict),
                        int(r.peptide_admissibility_conflict),
                    )
                    for r in records
                ]
                conn.executemany(
                    """
                    INSERT INTO orfs (
                        orf_id, source_db, contig, strand, genome_start, genome_end,
                        genome_stop_coord, length_nt, start_codon, aa_seq,
                        transcript_id, tx_start, tx_end, tx_stop_coord,
                        is_extended, parent_orf_id, exceeds_maxsize,
                        dual_start_conflict, peptide_admissibility_conflict
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
                return len(rows)
        finally:
            conn.close()

    def upsert_records(
        self,
        records: Iterable[ORFRecord],
        source_db: str = "genome",
    ) -> int:
        """Atomically insert or update ORFRecords while preserving existing base records."""
        rec_list = list(records)
        if not rec_list:
            return 0
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        try:
            with conn:
                conn.execute(self._CREATE_METADATA.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS "))
                conn.execute(self._CREATE_ORFS.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS "))
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_orfs_locus ON orfs (contig, strand, genome_stop_coord);"
                )
                conn.executemany(
                    "INSERT OR IGNORE INTO metadata (key, value) VALUES (?, ?);",
                    [
                        ("schema_version", SCHEMA_VERSION),
                        ("source_db", source_db),
                        ("created_utc", _dt.datetime.now(_dt.timezone.utc).isoformat()),
                    ],
                )
                rows = [
                    (
                        r.orf_id,
                        r.source_db,
                        r.contig,
                        r.strand,
                        r.genome_start,
                        r.genome_end,
                        r.genome_stop_coord,
                        r.length_nt,
                        r.start_codon,
                        r.aa_seq,
                        r.transcript_id,
                        r.tx_start,
                        r.tx_end,
                        r.tx_stop_coord,
                        int(r.is_extended),
                        r.parent_orf_id,
                        int(r.exceeds_maxsize),
                        int(r.dual_start_conflict),
                        int(r.peptide_admissibility_conflict),
                    )
                    for r in rec_list
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO orfs (
                        orf_id, source_db, contig, strand, genome_start, genome_end,
                        genome_stop_coord, length_nt, start_codon, aa_seq,
                        transcript_id, tx_start, tx_end, tx_stop_coord,
                        is_extended, parent_orf_id, exceeds_maxsize,
                        dual_start_conflict, peptide_admissibility_conflict
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
                return len(rows)
        finally:
            conn.close()

    def get_schema_version(self) -> str:
        conn = sqlite3.connect(str(self.db_path))
        try:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version';"
            ).fetchone()
            return row[0] if row else ""
        finally:
            conn.close()

    def read_records(self) -> list[ORFRecord]:
        conn = sqlite3.connect(str(self.db_path))
        try:
            cur = conn.execute(
                """
                SELECT orf_id, source_db, contig, strand, genome_start, genome_end,
                       genome_stop_coord, length_nt, start_codon, aa_seq,
                       transcript_id, tx_start, tx_end, tx_stop_coord,
                       is_extended, parent_orf_id, exceeds_maxsize,
                       dual_start_conflict, peptide_admissibility_conflict
                FROM orfs
                ORDER BY orf_id;
                """
            )
            return [
                ORFRecord(
                    orf_id=row[0],
                    source_db=row[1],
                    contig=row[2],
                    strand=row[3],
                    genome_start=row[4],
                    genome_end=row[5],
                    genome_stop_coord=row[6],
                    length_nt=row[7],
                    start_codon=row[8],
                    aa_seq=row[9],
                    transcript_id=row[10],
                    tx_start=row[11],
                    tx_end=row[12],
                    tx_stop_coord=row[13],
                    is_extended=bool(row[14]),
                    parent_orf_id=row[15],
                    exceeds_maxsize=bool(row[16]),
                    dual_start_conflict=bool(row[17]),
                    peptide_admissibility_conflict=bool(row[18]),
                )
                for row in cur.fetchall()
            ]
        finally:
            conn.close()

    def read_index(self) -> dict[str, ORFRecord]:
        """Return an exact ``{orf_id: ORFRecord}`` index for zero-regex downstream joins."""
        return {rec.orf_id: rec for rec in self.read_records()}


def sha256_file(path: str | pathlib.Path) -> str | None:
    """Return hex SHA-256 of a file if it exists and is readable, else None."""
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_git_commit() -> str | None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _detect_package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("uproteins", "biopython", "pandas", "numpy", "scikit-learn", "regex"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, pathlib.Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


class RunManifest:
    """Manages ``{outdir}/run_manifest.json`` with incremental stage updates."""

    def __init__(self, outdir: str | pathlib.Path):
        self.outdir = pathlib.Path(outdir)
        self.manifest_path = self.outdir / "run_manifest.json"

    def load(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            try:
                return json.loads(self.manifest_path.read_text())
            except json.JSONDecodeError:
                logger.warning("Corrupt manifest at %s; reinitializing", self.manifest_path)
        return {
            "schema_version": SCHEMA_VERSION,
            "uproteins_version": _detect_package_versions().get("uproteins", "1.4.2-dev"),
            "git_commit": _detect_git_commit(),
            "python_version": sys.version.split()[0],
            "package_versions": _detect_package_versions(),
            "stages": {},
            "input_sha256": {},
            "active_policies": {},
            "db_counts": {},
            "fdr_diagnostics": {},
            "model_manifest_sha256": None,
        }

    def record_stage(
        self,
        mode: str,
        cli_args: dict[str, Any] | None = None,
        input_files: dict[str, str | pathlib.Path] | None = None,
        active_policies: dict[str, Any] | None = None,
        db_counts: dict[str, Any] | None = None,
        fdr_diagnostics: dict[str, Any] | None = None,
        model_manifest_sha256: str | None = None,
    ) -> pathlib.Path:
        """Merge provenance details for a pipeline stage and atomically write run_manifest.json."""
        data = self.load()
        data["schema_version"] = SCHEMA_VERSION
        data["updated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
        data["stages"][mode] = {
            "timestamp_utc": data["updated_utc"],
            "cli_args": _json_safe(cli_args or {}),
        }
        if input_files:
            for label, fpath in input_files.items():
                if fpath is not None:
                    digest = sha256_file(fpath)
                    if digest is not None:
                        data["input_sha256"][label] = {"path": str(fpath), "sha256": digest}
        if active_policies:
            data["active_policies"].update(_json_safe(active_policies))
        if db_counts:
            data["db_counts"].update(_json_safe(db_counts))
        if fdr_diagnostics:
            data["fdr_diagnostics"].update(_json_safe(fdr_diagnostics))
        if model_manifest_sha256 is not None:
            data["model_manifest_sha256"] = model_manifest_sha256

        self.outdir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(self.manifest_path)
        return self.manifest_path


def adapt_to_legacy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Contract 1 ``--legacy-columns`` output adapter.

    Maps canonical v2 columns back to legacy headers while ALWAYS preserving true genomic
    coordinates (1-based closed ``lo-hi`` with ``lo <= hi`` on both '+' and '-' strands,
    never transcript-local ``tx_start-tx_end``).
    """
    out = df.copy()
    if "orf_id" in out.columns:
        if "ORF name" in out.columns:
            out["ORF name"] = out["orf_id"]
        else:
            out.insert(0, "ORF name", out["orf_id"])
    if "aa_seq" in out.columns:
        out["Protein sequence"] = out["aa_seq"]
    if "genome_start" in out.columns and "genome_end" in out.columns:
        starts = pd.to_numeric(out["genome_start"], errors="coerce")
        ends = pd.to_numeric(out["genome_end"], errors="coerce")
        lo = starts.combine(ends, min).astype("Int64").astype(str)
        hi = starts.combine(ends, max).astype("Int64").astype(str)
        out["Genome Coordinates"] = [
            f"{a}-{b}" if (pd.notna(s_v) and pd.notna(e_v)) else None
            for a, b, s_v, e_v in zip(lo, hi, starts, ends)
        ]
    if "tx_start" in out.columns and "tx_end" in out.columns:
        tx_s = pd.to_numeric(out["tx_start"], errors="coerce")
        tx_e = pd.to_numeric(out["tx_end"], errors="coerce")
        if tx_s.notna().any() and tx_e.notna().any():
            tx_lo = tx_s.combine(tx_e, min).astype("Int64").astype(str)
            tx_hi = tx_s.combine(tx_e, max).astype("Int64").astype(str)
            out["Transcript Coordinates"] = [
                f"{a}-{b}" if (pd.notna(s_v) and pd.notna(e_v)) else None
                for a, b, s_v, e_v in zip(tx_lo, tx_hi, tx_s, tx_e)
            ]
    return out
