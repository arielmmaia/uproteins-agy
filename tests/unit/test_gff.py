# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for GFF/GTF parsing, isoform retention, and organism-agnostic parsers.

Tickets covered: BUG-21A, BUG-21B1, BUG-21B2, BUG-25.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from src.sequtils.locus import RefSeqGFF, StringTieGFF
from src.sequtils.transcriptomics.assembled import TranscriptExtractor
from tests.fixtures.synthetic import SyntheticWorkspace


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-21A (Phase 2): RefSeqGFF fixed slice [12:] produces bogus 'D:887092' keys instead of gene IDs")
def test_optional_gff_and_attr_parser(synthetic_workspace: SyntheticWorkspace):
    """BUG-21A: RefSeqGFF must parse GFF3 key=value attributes properly (never 'D:887092')."""
    d = RefSeqGFF(str(synthetic_workspace.refseq_gff)).get_dict()
    assert "D:887092" not in d, f"RefSeqGFF produced mangled key from fixed [12:] slice: {list(d.keys())}"
    assert any("Rv0002" in k or "dnaN" in k for k in d)


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-21B1 (Phase 2): StringTieGFF._fix_header rewrites assembled.gtf in place")
def test_stringtie_gff_nonmutating(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-21B1: Reading assembled.gtf via StringTieGFF must NEVER mutate the input GTF in place."""
    monkeypatch.chdir(tmp_path)
    gtf = tmp_path / "assembled.gtf"
    original = synthetic_workspace.assembled_gtf.read_text()
    gtf.write_text(original)

    StringTieGFF(str(gtf)).get_dict()
    assert gtf.read_text() == original, "StringTieGFF mutated assembled.gtf in place!"
    assert not (tmp_path / "gff_unfixed.gff").exists()


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-21B2 (Phase 2): TranscriptExtractor collapses uproteins.1.1 / uproteins.1.2 to uproteins.1")
def test_transcript_extractor_keeps_isoforms(synthetic_workspace: SyntheticWorkspace):
    """BUG-21B2: TranscriptExtractor must preserve full StringTie isoform IDs (uproteins.1.1 and uproteins.1.2)."""
    tx = TranscriptExtractor(assembly=str(synthetic_workspace.transcripts_fasta)).get_transcripts()
    assert "uproteins.1.1" in tx and "uproteins.1.2" in tx, f"Isoforms collapsed: {list(tx.keys())}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-25 (Phase 4): Hardcoded 'MSMEG' and 'Protein Homology' left in shared library modules")
def test_organism_agnostic_parsers():
    """BUG-25: Shared library modules must not hardcode organism-specific 'MSMEG' tags."""
    from src.sequtils import measures
    from src.sequtils.postsearch import msprocess

    assert "MSMEG" not in inspect.getsource(measures)
    assert "MSMEG" not in inspect.getsource(msprocess)
