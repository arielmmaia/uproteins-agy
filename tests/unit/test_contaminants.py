# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for target/decoy/contaminant FASTA contracts (Contract 2).

Tickets covered: BUG-01, BUG-02, BUG-19A.
"""

from __future__ import annotations

import pathlib

import pytest

from src.percolator import Decoy as ActiveDecoy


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
@pytest.mark.xfail(strict=True, reason="BUG-01 (Phase 1): Decoy.to_fasta appends forward contaminants without decoy_ prefix")
def test_target_only_contam(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / BUG-01: Decoy FASTA must contain ONLY decoy_-prefixed entries
    (1:1 with target DB) and zero forward contaminant sequences lacking decoy_."""
    monkeypatch.chdir(tmp_path)
    target_fa = tmp_path / "genome_database.fasta"
    target_fa.write_text(">gORF_1\nMPEPTIDEK\n>P12345_ANNO\nMAAAAAK\n")

    decoy = ActiveDecoy(db=str(target_fa), db_type="Genome")
    # Point at real repo root so seqlib/contaminants.txt is discovered
    decoy.path = str(pathlib.Path(__file__).resolve().parents[2])
    decoy.reverse_sequences().to_fasta()

    decoy_fa = tmp_path / "Genome" / "Percolator" / "Genome_decoy.fasta"
    recs = _parse_fasta(decoy_fa)

    # Every single decoy header MUST start with 'decoy_' and count must match target 1:1
    assert len(recs) == 2, f"Expected 2 decoys matching 2 targets, got {len(recs)}"
    assert all(h.startswith("decoy_") for h, _ in recs), "Found decoy records lacking 'decoy_' prefix"
    assert not any(h.startswith("contaminant_") for h, _ in recs), "Forward contaminants leaked into decoy DB"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-02 (Phase 1): to_fasta runs .replace('B/X/Z','') on headers and sequences")
def test_no_bxz_deletion(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / BUG-02: Contaminant headers (e.g. UBIQUITIN07) and B/X/Z
    sequence characters must NEVER be deleted."""
    monkeypatch.chdir(tmp_path)
    target_fa = tmp_path / "genome_database.fasta"
    target_fa.write_text(">gORF_1\nMPEPTIDEK\n")

    decoy = ActiveDecoy(db=str(target_fa), db_type="Genome")
    decoy.path = str(pathlib.Path(__file__).resolve().parents[2])
    decoy.reverse_sequences().to_fasta()

    decoy_text = (tmp_path / "Genome" / "Percolator" / "Genome_decoy.fasta").read_text()
    assert "UIQUITIN" not in decoy_text, "Header 'UBIQUITIN' was mangled into 'UIQUITIN' by .replace('B', '')"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19A (Phase 1): Stale Decoy in src/postprocess/percolator.py truncates C-terminus")
def test_single_decoy_impl(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Contract 2 / BUG-19A: Stale Decoy in src/postprocess/percolator.py must be
    removed (while preserving PercolatorProcessing), and decoy reversal must keep C-terminus."""
    import src.postprocess.percolator as post_perc

    assert hasattr(post_perc, "PercolatorProcessing"), "PercolatorProcessing must be preserved"
    assert not hasattr(post_perc, "Decoy"), "Stale truncating Decoy class still exists in src/postprocess/percolator.py"
