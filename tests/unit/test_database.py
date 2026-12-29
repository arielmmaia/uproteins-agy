# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for database generation, multi-contig, IUPAC DNA, SQLite reruns, SequenceFinder, and orflib.

Tickets covered: BUG-15, BUG-16B, BUG-16C, BUG-17, BUG-21C, BUG-23.
"""

from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

from src.database import database_generator as dg
from src.database.database import Database as DBDriver
from src.sequtils.database import SQLDatabase
from src.sequtils.frame_translation import FrameTranslator
from src.sequtils.orflib import ORF, ORFCollection
from src.sequtils.postsearch.subsets import SequenceFinder
from tests.fixtures.synthetic import SyntheticWorkspace


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-15 (Phase 1): Genome DB omits entry='full' and AltCodons/SDInspection hardcode [0]")
def test_multi_contig_and_multi_rrna():
    """BUG-15: Genome database translation must retain contig IDs (entry='full')
    and downstream AltCodons/SDInspection must not hardcode [0]."""
    db_src = inspect.getsource(DBDriver.translate)
    from src.upstream.rbs import SDInspection
    rbs_src = inspect.getsource(SDInspection._SDInspection__get_sequences)
    assert "[0]" not in rbs_src, "SDInspection.__get_sequences still hardcodes [0]"
    assert "entry='full'" in db_src.split("six_frame_translation")[0]


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-16B (Phase 1): mark_annotated() duplicates record ID in FASTA header (>P12345_ANNO P12345 ...)")
def test_mark_annotated_headers(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16B: mark_annotated() must tag ID with _ANNO without duplicating the ID token."""
    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(">gORF_1\nMAAAAAAAAK\n")
    db = dg.Database(str(orfs), str(synthetic_workspace.proteome_fasta), "genome")
    db.mark_annotated()
    out = (tmp_path / "annotated.fasta").read_text()
    first_hdr = out.splitlines()[0]
    assert first_hdr == ">P12345_ANNO Some protein description", f"Duplicated header ID: {first_hdr!r}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-16C (Phase 1): SQLDatabase swallows UNIQUE constraint failed on rerun and exports stale ORFs")
def test_sqlite_rerun_clean(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16C: Re-running database generation in the same outdir must replace stale
    SQLite entries rather than silently swallowing UNIQUE errors."""
    monkeypatch.chdir(tmp_path)
    fa1 = tmp_path / "g1.fa"
    fa1.write_text(">chr1\n" + "ATG" + "AAA" * 10 + "TAA\n")
    ft1 = FrameTranslator(str(fa1), starts=["ATG"], stops=["TAA"], minsize=30, maxsize=300)
    ft1.six_frame_translation()
    SQLDatabase(ft1.orfs, "genome_database.db", "gORF").create_table().add_orfs().to_fasta("out.fa")

    fa2 = tmp_path / "g2.fa"
    fa2.write_text(">chr1\n" + "ATG" + "CCC" * 10 + "TAA\n")
    ft2 = FrameTranslator(str(fa2), starts=["ATG"], stops=["TAA"], minsize=30, maxsize=300)
    ft2.six_frame_translation()
    SQLDatabase(ft2.orfs, "genome_database.db", "gORF").create_table().add_orfs().to_fasta("out.fa")

    text = (tmp_path / "out.fa").read_text()
    assert "MPPPPPPPPPP" in text and "MKKKKKKKKKK" not in text, f"Stale ORFs exported on rerun:\n{text}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-17 (Phase 4): Translator/StrandConverter crash with KeyError on 'N' and lowercase DNA")
def test_iupac_and_lowercase_dna(synthetic_workspace: SyntheticWorkspace):
    """BUG-17: 6-frame translation must handle lowercase DNA and IUPAC 'N' bases without KeyError."""
    ft = FrameTranslator(
        str(synthetic_workspace.ambiguous_fasta),
        starts=["ATG"], stops=["TAA", "TAG", "TGA"], minsize=9, maxsize=300,
    )
    ft.six_frame_translation()
    assert isinstance(ft.orfs, dict)


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-21C (Phase 2): SequenceFinder hardcodes lcl|/sp| instead of _ANNO/_CONTAM and comma-joins sequences")
def test_sequence_finder_exact():
    """BUG-21C: SequenceFinder must filter by _ANNO/_CONTAM (not lcl|/sp|) and avoid
    comma-joining multiple ORF sequences into one string."""
    src_code = inspect.getsource(SequenceFinder)
    assert "lcl|" not in src_code and "sp|" not in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-23 (Phase 2): ORF(end=None) raises TypeError and empty ORFCollection raises IndexError")
def test_orflib_edge_cases():
    """BUG-23: ORF(end=None) must not crash __init__, empty ORFCollection must iterate cleanly,
    and find_ms_peptides() must ignore missing peptides (find() == -1)."""
    o = ORF(name="fasta_only", seq="MPEPTIDEK")
    assert o.seq == "MPEPTIDEK"
    empty = ORFCollection()
    assert list(empty) == []
