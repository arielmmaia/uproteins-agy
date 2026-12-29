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
def test_optional_gff_and_attr_parser(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path):
    """BUG-21A: RefSeqGFF must parse GFF3 key=value attributes properly (never 'D:887092'),
    and both RefSeqGFF(None) and PercolatorConverter(gff=None) must accept optional --gff."""
    from src.sequtils.utilities.convert_output import PercolatorConverter

    d = RefSeqGFF(str(synthetic_workspace.refseq_gff)).get_dict()
    assert "D:887092" not in d, f"RefSeqGFF produced mangled key from fixed [12:] slice: {list(d.keys())}"
    assert "Rv0002" in d and "dnaN" in d and "gene-Rv0002" in d
    assert d["Rv0002"].start == 2052 and d["Rv0002"].end == 3260

    # Optional --gff=None must not crash RefSeqGFF or PercolatorConverter
    assert RefSeqGFF(None).get_dict() == {}
    pout = tmp_path / "psm.txt"
    pout.write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
        "s1\t10\t0.001\t0.001\tR.PEPA.K\tgORF_1\tgORF_2\n"
    )
    conv = PercolatorConverter(pout=str(pout), handle="psm", gff=None)
    assert conv.dataFrame["proteinIds"].iloc[0] == "gORF_1,gORF_2"


@pytest.mark.unit
def test_stringtie_gff_nonmutating(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-21B1: Reading assembled.gtf via StringTieGFF must NEVER mutate the input GTF in place,
    and must preserve full isoform IDs (uproteins.1.1, uproteins.1.2)."""
    monkeypatch.chdir(tmp_path)
    gtf = tmp_path / "assembled.gtf"
    original = synthetic_workspace.assembled_gtf.read_text()
    gtf.write_text(original)

    parsed = StringTieGFF(str(gtf)).get_dict()
    assert gtf.read_text() == original, "StringTieGFF mutated assembled.gtf in place!"
    assert not (tmp_path / "gff_unfixed.gff").exists()
    assert "uproteins.1.1" in parsed and "uproteins.1.2" in parsed
    assert parsed["gene-Rv2535c"].strand == "-"


@pytest.mark.unit
def test_transcript_extractor_keeps_isoforms(synthetic_workspace: SyntheticWorkspace):
    """BUG-21B2: TranscriptExtractor must preserve full StringTie isoform IDs (uproteins.1.1 and uproteins.1.2)."""
    tx = TranscriptExtractor(assembly=str(synthetic_workspace.transcripts_fasta)).get_transcripts()
    assert "uproteins.1.1" in tx and "uproteins.1.2" in tx, f"Isoforms collapsed: {list(tx.keys())}"
    assert tx["uproteins.1.1"] != tx["uproteins.1.2"]
    assert "gene-Rv2975a" in tx


@pytest.mark.unit
def test_organism_agnostic_parsers(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path):
    """BUG-25: Shared library modules must not hardcode organism-specific 'MSMEG' tags
    or RefSeq 'Protein Homology' source filters."""
    from src.sequtils import measures
    from src.sequtils.postsearch import msprocess
    from src.sequtils.utilities import annoreader

    assert "MSMEG" not in inspect.getsource(measures)
    assert "MSMEG" not in inspect.getsource(msprocess)
    assert "Protein Homology" not in inspect.getsource(annoreader)

    # GFFReader.find_annotated must work on RefSeq/Prokka/Bakta CDS entries alike
    anno_df = annoreader.GFFReader(refseq=str(synthetic_workspace.refseq_gff)).find_annotated()
    assert len(anno_df) == 1
    assert anno_df["name"].iloc[0] == "Rv0002"

    # StillCounting must filter _ANNO/_CONTAM organism-agnostically
    psm = tmp_path / "psm.tsv"
    psm.write_text(
        "q-value\tposterior_error_prob\tproteinIds\n"
        "0.001\t0.001\tgORF_1\n"
        "0.001\t0.001\tP12345_ANNO\n"
        "0.001\t0.001\tcontaminant_KERATIN_CONTAM\n"
    )
    sc = measures.StillCounting(str(psm), str(psm))
    assert sc.genomeProteins == ["gORF_1"]
