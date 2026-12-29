# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for target/decoy/contaminant FASTA contracts (Contract 2).

Tickets covered: BUG-01, BUG-02, BUG-19A, METH-03.
"""

from __future__ import annotations

import pathlib

import pytest

from src.database import database_generator as dg
from src.percolator import Decoy as ActiveDecoy
from src.percolator import DecoyGenerator


def _parse_fasta(path: pathlib.Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    hdr = None
    buf: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(buf)))
            hdr = line[1:].strip()
            buf = []
        else:
            buf.append(line.strip())
    if hdr is not None:
        records.append((hdr, "".join(buf)))
    return records


@pytest.mark.unit
def test_target_only_contam(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / BUG-01: Decoy FASTA must contain ONLY decoy_-prefixed entries
    (strictly 1:1 per class with target DB), while forward-only _CONTAM entries live in target DB."""
    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(">gORF_chr1_1_1-27_forward\nMPEPTIDEK\n>gORF_chr1_2_31-57_forward\nMAAAAAK\n")
    proteome = tmp_path / "proteome.fasta"
    proteome.write_text(">P12345 Annotated protein\nMAAAAAK\n")

    db = dg.Database(str(orfs), str(proteome), "genome")
    db.mark_annotated()
    db.unify(dedup_annotated=False, include_contaminants=True)

    target_fa = tmp_path / "genome_database.fasta"
    target_recs = _parse_fasta(target_fa)
    assert db.db_counts["novel"] == 2
    assert db.db_counts["anno"] == 1
    assert db.db_counts["contam"] == 121
    assert db.db_counts["total"] == 124
    assert len(target_recs) == 124
    assert not any(h.startswith("Reverse_contaminant_") for h, _ in target_recs)
    assert sum(1 for h, _ in target_recs if "_CONTAM" in h.split()[0]) == 121

    decoy = DecoyGenerator(db=str(target_fa), db_type="Genome")
    decoy.reverse_sequences().to_fasta()

    decoy_fa = tmp_path / "Genome" / "Percolator" / "Genome_decoy.fasta"
    decoy_recs = _parse_fasta(decoy_fa)

    # Strict 1:1 per-class and global target:decoy invariant
    assert len(decoy_recs) == len(target_recs) == 124
    assert decoy.decoy_counts == {"novel": 2, "anno": 1, "contam": 121, "total": 124}
    assert all(h.startswith("decoy_") for h, _ in decoy_recs)
    assert not any(h.startswith("contaminant_") for h, _ in decoy_recs)
    # C-terminal residue preserved on reversal: MPEPTIDEK -> EDITPEPMK
    assert decoy_recs[0][1] == "EDITPEPMK"


@pytest.mark.unit
def test_no_bxz_deletion(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / BUG-02: Contaminant headers (e.g. UBIQUITIN) and all 4 B/X/Z
    forward contaminant sequences must NEVER have characters deleted in target or decoy FASTAs;
    decoy_*_CONTAM entries classify strictly into D_contam (never T_contam or D_novel)."""
    from src.percolator import classify_fasta_header
    from src.postprocess.specfilt import build_eligible_novel_set

    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(">gORF_1\nMPEPTIDEK\n")
    proteome = tmp_path / "proteome.fasta"
    proteome.write_text(">P12345 Desc\nMGGGGGK\n")

    db = dg.Database(str(orfs), str(proteome), "genome")
    db.mark_annotated()
    db.unify(include_contaminants=True, drop_ambiguous_contaminants=False)

    target_fa = tmp_path / "genome_database.fasta"
    target_recs = _parse_fasta(target_fa)
    target_text = target_fa.read_text()
    assert "UIQUITIN" not in target_text
    assert "UBIQUITIN" in target_text
    assert db.db_counts["contam"] == 121
    # Verify all 4 forward contaminants with B/X/Z retain their ambiguous residues verbatim
    bxz_target_contams = [
        (h, s) for h, s in target_recs
        if "_CONTAM" in h.split()[0] and any(ch in s for ch in ("B", "X", "Z"))
    ]
    assert len(bxz_target_contams) == 4

    decoy = ActiveDecoy(db=str(target_fa), db_type="Genome")
    decoy.reverse_sequences().to_fasta()
    decoy_fa = tmp_path / "Genome" / "Percolator" / "Genome_decoy.fasta"
    decoy_recs = _parse_fasta(decoy_fa)
    decoy_text = decoy_fa.read_text()
    assert "UIQUITIN" not in decoy_text
    assert "decoy_contaminant_UBIQUITIN" in decoy_text
    bxz_decoy_contams = [
        (h, s) for h, s in decoy_recs
        if "_CONTAM" in h.split()[0] and any(ch in s for ch in ("B", "X", "Z"))
    ]
    assert len(bxz_decoy_contams) == 4
    # Every decoy_*_CONTAM classifies strictly as contam (D_contam), never novel (D_novel)
    decoy_contam_hdrs = [h for h, _ in decoy_recs if "_CONTAM" in h.split()[0]]
    assert len(decoy_contam_hdrs) == 121
    assert all(h.startswith("decoy_") and classify_fasta_header(h) == "contam" for h in decoy_contam_hdrs)
    e_targets, e_decoys, pair_stats = build_eligible_novel_set(target_fa, decoy_fa)
    assert e_targets == {"gORF_1"}
    assert e_decoys == {"decoy_gORF_1"}
    assert pair_stats["paired_1to1"] is True

    # Optional --drop-ambiguous-contaminants removes only the 4 sequences containing B/X/Z
    db.unify(include_contaminants=True, drop_ambiguous_contaminants=True)
    assert db.db_counts["contam"] == 117


@pytest.mark.unit
def test_single_decoy_impl():
    """Contract 2 / BUG-19A: Stale Decoy in src/postprocess/percolator.py must be
    removed (while preserving PercolatorProcessing), and src.postprocess must not export it."""
    import src.postprocess as post_pkg
    import src.postprocess.percolator as post_perc

    assert hasattr(post_perc, "PercolatorProcessing")
    assert not hasattr(post_perc, "Decoy")
    assert not hasattr(post_pkg, "Decoy")


@pytest.mark.unit
def test_meth03_opt_in_exact_anno_dedup_keeps_anno_entries(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / METH-03: --dedup-annotated removes ONLY predicted novel ORFs whose exact
    protein sequence matches an _ANNO proteome entry while retaining _ANNO reference entries themselves."""
    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(
        ">gORF_exact_match\nMAAAAAK\n"
        ">gORF_il_only_match\nMAAAIIK\n"
        ">gORF_truly_novel\nMPEPTIDEK\n"
    )
    proteome = tmp_path / "proteome.fasta"
    proteome.write_text(">P12345 Ref1\nMAAAAAK\n>P67890 Ref2\nMAAALLK\n")

    db = dg.Database(str(orfs), str(proteome), "genome")
    db.mark_annotated()

    # Provisional default (dedup_annotated=False): all 3 novel ORFs retained
    db.unify(dedup_annotated=False, include_contaminants=False)
    assert db.db_counts["novel"] == 3
    assert db.db_counts["anno"] == 2
    assert db.db_counts["dedup_novel_removed"] == 0

    # Opt-in METH-03 (dedup_annotated=True): exact match dropped, I/L kept pre-search, _ANNO retained!
    db.unify(dedup_annotated=True, include_contaminants=False)
    assert db.db_counts["novel"] == 2
    assert db.db_counts["anno"] == 2
    assert db.db_counts["dedup_novel_removed"] == 1
    recs = dict(_parse_fasta(tmp_path / "genome_database.fasta"))
    assert "gORF_exact_match" not in recs
    assert "gORF_il_only_match" in recs
    assert "gORF_truly_novel" in recs
    assert any(k.startswith("P12345_ANNO") for k in recs)
    assert any(k.startswith("P67890_ANNO") for k in recs)
