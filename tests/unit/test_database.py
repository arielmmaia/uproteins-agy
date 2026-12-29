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
def test_multi_contig_and_multi_rrna(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-15: Genome database translation must retain contig IDs (entry='full'),
    and downstream AltCodons/SDInspection must resolve per-contig sequences and all rRNA records."""
    from argparse import Namespace
    from src.schema import ORFCatalog
    from src.upstream.rbs import SDInspection

    monkeypatch.chdir(tmp_path)
    genome_fa = tmp_path / "multi.fa"
    genome_fa.write_text(
        ">chr1\n" + "C" * 25 + "ATG" + "AAA" * 10 + "TAA\n"
        ">plasmidA\n" + "G" * 25 + "ATG" + "CCC" * 10 + "TAA\n"
    )
    rrna_fa = tmp_path / "multi_rrna.fa"
    rrna_fa.write_text(">16S_a\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n>16S_b\nTTTTAAAGGAGGTGATCCAGCCGCACCTT\n")

    args = Namespace(
        genome=str(genome_fa),
        transcriptome=False,
        minsize=30,
        maxsize=300,
        starts=["ATG"],
        stops=["TAA", "TAG", "TGA"],
        rrna=str(rrna_fa),
    )
    DBDriver(args).translate()
    orfs_text = (tmp_path / "genome_ORFs.fasta").read_text()
    assert "chr1" in orfs_text and "plasmidA" in orfs_text

    catalog_recs = ORFCatalog(tmp_path / "orf_catalog.sqlite").read_records()
    assert {r.contig for r in catalog_recs} == {"chr1", "plasmidA"}

    # Verify SDInspection loads ALL contigs and ALL rRNAs and picks plasmidA's upstream 'G's (not chr1's 'C's)
    o_plasmid = ORF(name="gORF_plasmidA_2_26-58_forward", start=26, end=58, strand="forward", seq="MPPPPPPPPPP", chromosome="plasmidA")
    sd = SDInspection(args, "genome", "Genome", {"58": ORFCollection().add_orfs([o_plasmid])})
    assert set(sd.genome_seqs.keys()) == {"chr1", "plasmidA"}
    assert set(sd.rRNA_seqs.keys()) == {"16S_a", "16S_b"}
    assert "GGGGGGGGGG" in sd.alternatives["58"].orfs[0].upstream
    assert "[0]" not in inspect.getsource(SDInspection._SDInspection__get_sequences)


@pytest.mark.unit
def test_mark_annotated_headers(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16B: mark_annotated() must tag ID with _ANNO without duplicating the ID token
    and explicitly skip 0-length pseudogene records."""
    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(">gORF_1\nMAAAAAAAAK\n")
    db = dg.Database(str(orfs), str(synthetic_workspace.proteome_fasta), "genome")
    db.mark_annotated()
    out = (tmp_path / "annotated.fasta").read_text()
    first_hdr = out.splitlines()[0]
    assert first_hdr == ">P12345_ANNO Some protein description", f"Duplicated header ID: {first_hdr!r}"
    assert "Rv2427A" not in out
    assert db.skipped_empty_anno == 1


@pytest.mark.unit
def test_sqlite_rerun_clean(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16C: Re-running database generation in the same outdir must replace stale
    SQLite entries rather than silently swallowing UNIQUE errors."""
    from src.sequtils.database import DatabaseGenerator
    from src.sequtils.frame_translation import GenomeTranslator

    monkeypatch.chdir(tmp_path)
    fa1 = tmp_path / "g1.fa"
    fa1.write_text(">chr1\n" + "ATG" + "AAA" * 10 + "TAA\n")
    orfs1 = GenomeTranslator(sequence=str(fa1), form="fasta", minsize=30, maxsize=300).parse_frames(
        starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full"
    )
    DatabaseGenerator(name="genome", db_type="sql").add_orfs(orfs1).to_fasta("out.fa", identifier="g")

    fa2 = tmp_path / "g2.fa"
    fa2.write_text(">chr1\n" + "ATG" + "CCC" * 10 + "TAA\n")
    orfs2 = GenomeTranslator(sequence=str(fa2), form="fasta", minsize=30, maxsize=300).parse_frames(
        starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full"
    )
    DatabaseGenerator(name="genome", db_type="sql").add_orfs(orfs2).to_fasta("out.fa", identifier="g")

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
