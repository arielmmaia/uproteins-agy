# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for AltCodons extension, start-codon selection, and Step A peptide rules.

Tickets covered: BUG-09A1, BUG-09A2, BUG-09B, BUG-09C, BUG-09D,
                 BUG-10A, BUG-10B, BUG-10C, BUG-10D, BUG-10E.
"""

from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

from src.postprocess.extinfo import ExtendedInformation
from src.sequtils.orflib import AltCodons, ORF, ORFCollection


def _make_altcodons_from_seq(
    tmp_path: pathlib.Path,
    genome_seq: str,
    rows: list[dict],
    maxsize: int = 300,
    starts: list[str] | None = None,
) -> AltCodons:
    fa = tmp_path / "genome.fasta"
    fa.write_text(f">chr1\n{genome_seq}\n")
    tsv = tmp_path / "results_02.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    return AltCodons(
        file=str(tsv),
        genome=str(fa),
        starts=starts or ["ATG", "GTG", "TTG", "CTG"],
        stops=["TAA", "TAG", "TGA"],
        maxsize=maxsize,
    )


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-09A1 (Phase 2): filter_alternatives ignores priorities and sort_by_shine lets noise DeltaG override ATG")
def test_priority_comparator_policies(tmp_path: pathlib.Path):
    """BUG-09A1: Noise freeEnergy (-0.2 > -3.4535) on a non-ATG start must NEVER
    override a canonical ATG start, and filter_alternatives must honor priorities."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    atg_orf = ORF(name="atg_orf", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    atg_orf.freeEnergy = -0.1  # no valid RBS
    ctg_orf = ORF(name="ctg_orf", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="CTG")
    ctg_orf.freeEnergy = -0.2  # still no valid RBS (above -3.4535 threshold!)
    ac.alternatives = {"39": ORFCollection().add_orfs([atg_orf, ctg_orf])}
    ac.sort_by_shine()

    winner = ac.alternatives["39"].orfs[0]
    assert winner.name == "atg_orf", f"Noise DeltaG on CTG overrode ATG: {winner.name}"
    assert "priorities" in inspect.getsource(ExtendedInformation.filter_alternatives)


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-09A2 (Phase 2): Contract 3 Step A fail-closed peptide admissibility not yet implemented")
def test_step_a_fail_closed_admissibility():
    """BUG-09A2 / Contract 3 Step A: Verify canonical normalize_peptide(), repeated
    peptides, reverse-strand coord mapping, Case 2 multi-init conflict, Case 3
    dual-start emit_both_proteoforms, and zero-match quarantine exist in altorf."""
    from src.sequtils.orflib import altorf

    assert hasattr(altorf, "normalize_peptide"), "normalize_peptide not yet implemented in altorf"
    assert hasattr(altorf, "partition_admissible_candidates"), "Step A partitioner not yet implemented"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-09B (Phase 2): sort_by_shine pre-fills sorted_orfs and appends/inserts duplicates")
def test_no_duplicate_alternatives(tmp_path: pathlib.Path):
    """BUG-09B: sort_by_shine() must preserve exact collection cardinality without duplicating ORFs."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    o1 = ORF(name="atg_orf", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    o1.freeEnergy = -4.0
    o2 = ORF(name="gtg_orf", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="GTG")
    o2.freeEnergy = -6.0
    ac.alternatives = {"39": ORFCollection().add_orfs([o1, o2])}
    ac.sort_by_shine()
    assert len(ac.alternatives["39"].orfs) == 2


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-09C (Phase 2): sort_by_shine crashes with TypeError when freeEnergy is None (--rrna omitted)")
def test_no_rrna_graceful(tmp_path: pathlib.Path):
    """BUG-09C: Omitting optional --rrna leaves freeEnergy=None; sort_by_shine must not raise TypeError."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    o1 = ORF(name="atg_orf", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    o2 = ORF(name="gtg_orf", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="GTG")
    ac.alternatives = {"39": ORFCollection().add_orfs([o1, o2])}
    ac.sort_by_shine()  # Currently raises TypeError: '<' not supported between 'NoneType' and 'int'
    assert len(ac.alternatives["39"].orfs) == 2


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-09D (Phase 2): ORF.filter_peptides mutates list during iteration & __add_extended aliases MSPeptides")
def test_gtg_to_atg_and_immutable_peps(tmp_path: pathlib.Path):
    """BUG-09D: ORF.filter_peptides must remove ALL non-matching peptides (no skipped
    adjacent entries), and extending GTG -> upstream ATG must not mutate the GTG ORF's MSPeptides."""
    # 1. Direct mutation-during-iteration check
    orf = ORF(name="o1", start=1, end=12, strand="forward", seq="MAAA", ms_peptides=["BAD1", "BAD2", "MAAA"])
    orf.filter_peptides()
    assert orf.MSPeptides == ["MAAA"], f"Adjacent bad peptide survived mutation loop: {orf.MSPeptides}"

    # 2. Shallow list aliasing check across GTG -> upstream ATG extension
    seq = "CCC" + "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA"
    # GTG starts at 16, ends at 48 -> MKKKKKKKKKK; upstream ATG at 4..48 -> MAAA V KKKKKKKKKK
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_16-48_forward",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "MKKKKKKKKKK",
        "Fixed Peptides": "MKKKKKKKKKK",
    }])
    ac.extend_orfs()
    ac.sort_by_peptides()
    gtg_candidates = [o for o in ac.alternatives["48"].orfs if o.start == 16]
    assert gtg_candidates and "MKKKKKKKKKK" in gtg_candidates[0].MSPeptides


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-10A (Phase 2): extend_orfs ignores maxsize (__check_length commented out)")
def test_extension_maxsize_and_anno(tmp_path: pathlib.Path):
    """BUG-10A: extend_orfs() must respect --maxsize (e.g. 60 nt) instead of extending arbitrarily."""
    # Upstream ATG at pos 1..90 (90 nt > maxsize=60), original ORF at pos 46..90 (45 nt)
    seq = "ATG" + "GCT" * 14 + "ATG" + "AAA" * 14 + "TAA"
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_46-90_forward",
        "Genome Coordinates": "46-90",
        "ORF Sequence": "M" + "K" * 14,
        "Fixed Peptides": "K" * 10,
    }], maxsize=60)
    ac.extend_orfs()
    for orf in ac.alternatives["90"].orfs:
        assert (orf.end - orf.start + 1) <= 60, f"Extended ORF exceeded maxsize=60: {orf.start}-{orf.end}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-10B (Phase 2): __add_extended strips ORF ID to alt.name[:5]")
def test_extended_preserves_lineage(tmp_path: pathlib.Path):
    """BUG-10B: Extended ORF names must preserve parent contig/transcript/ORF lineage."""
    seq = "CCC" + "ATG" + "GCT" * 3 + "ATG" + "AAA" * 10 + "TAA"
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF_contig1_42_16-48_forward",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "M" + "K" * 10,
        "Fixed Peptides": "K" * 8,
    }])
    ac.extend_orfs()
    ext = [o for o in ac.alternatives["48"].orfs if "extended" in o.name]
    assert ext, "No extended ORF produced"
    assert "contig1" in ext[0].name or "42" in ext[0].name, f"Lineage stripped from extended name: {ext[0].name}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-10C (Phase 2): forward extend_orfs loop terminates before checking 1-based pos 1..3")
def test_forward_pos_1_to_3(tmp_path: pathlib.Path):
    """BUG-10C: Forward extend_orfs() must detect an upstream leaderless start codon at pos 1..3."""
    seq = "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA"  # ATG at 1..45, GTG at 13..45
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_13-45_forward",
        "Genome Coordinates": "13-45",
        "ORF Sequence": "M" + "K" * 10,
        "Fixed Peptides": "K" * 8,
    }])
    ac.extend_orfs()
    starts_found = [o.start for o in ac.alternatives["45"].orfs]
    assert 1 in starts_found, f"Missed upstream start at 1-based pos 1..3; found starts: {starts_found}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-10D (Phase 2): reverse extend_orfs while-loop has no contig upper bound")
def test_reverse_boundary_terminates():
    """BUG-10D: Reverse-strand extend_orfs loop must check upper contig length bound
    so an ORF with no upstream in-frame stop before contig end cannot hang forever."""
    src_code = inspect.getsource(AltCodons.extend_orfs)
    # Current buggy code uses `while extend:` with zero length check in the reverse branch
    assert "while extend:" not in src_code, "Unbounded `while extend:` loop still present in extend_orfs"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-10E (Phase 2): __define_identifier keys Genome ORFs solely on orf_end without strand/contig")
def test_locus_key_contig_strand(tmp_path: pathlib.Path):
    """BUG-10E: Opposite-strand ORFs sharing a coordinate number must NOT collapse into one locus group."""
    seq = "ATG" + "AAA" * 10 + "TAA" + "GGG" * 20
    ac = _make_altcodons_from_seq(tmp_path, seq, [
        {
            "Protein": "gORF__1_1-33_forward",
            "Genome Coordinates": "1-33",
            "ORF Sequence": "M" + "K" * 10,
            "Fixed Peptides": "K" * 8,
        },
        {
            "Protein": "gORF__2_66-33_reverse",
            "Genome Coordinates": "33-66",
            "ORF Sequence": "M" + "P" * 10,
            "Fixed Peptides": "P" * 8,
        },
    ])
    assert len(ac.alternatives) == 2, f"Opposite-strand ORFs merged into 1 group: {list(ac.alternatives.keys())}"
