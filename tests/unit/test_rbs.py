# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for Shine-Dalgarno / RBS upstream extraction and classification.

Tickets covered: BUG-12A, BUG-12B.
"""

from __future__ import annotations

import pathlib
from argparse import Namespace

import pytest

from src.sequtils.orflib import ORF, ORFCollection
from src.upstream.rbs import SDInspection


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-12A (Phase 2): SDInspection.__check_rbs labels all DeltaG >= -3.4535 as 'Leaderless' ('SD absent' dead code)")
def test_sd_absent_vs_leaderless(tmp_path: pathlib.Path):
    """BUG-12A: Weak/absent SD binding (DeltaG >= -3.4535) in Genome mode must be
    classified as 'SD absent', NEVER 'Leaderless'."""
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(">chr1\n" + "C" * 30 + "ATG" + "AAA" * 10 + "TAA\n")
    rrna_fa = tmp_path / "r.fa"
    rrna_fa.write_text(">16S\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n")

    o = ORF(name="gORF__1_31-63_forward", start=31, end=63, strand="forward", seq="MKKKKKKKKKK")
    args = Namespace(genome=str(genome_fa), rrna=str(rrna_fa))
    sd = SDInspection(args, "genome", "Genome", {"63": ORFCollection().add_orfs([o])})
    label = sd._SDInspection__check_rbs(-1.0)
    assert label == "SD absent", f"Expected 'SD absent' for weak DeltaG=-1.0, got {label!r}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-12B (Phase 2): forward window is 22 nt [-21, +1] including start codon base 1 and short 5' UTRs <22 nt are dropped")
def test_21nt_windows_and_short_5utr(tmp_path: pathlib.Path):
    """BUG-12B: Forward upstream window must be exact 21 nt [-21, -1] (excluding
    start codon base 'A' at +1), symmetric with reverse strand, and Transcriptome
    5' UTRs shorter than 22 nt (e.g. 15 nt) must not be discarded."""
    # 21 'C's followed by 'ATG' at 1-based pos 22..24
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(">chr1\n" + "C" * 21 + "ATG" + "AAA" * 10 + "TAA" + "G" * 30 + "\n")
    rrna_fa = tmp_path / "r.fa"
    rrna_fa.write_text(">16S\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n")

    o_fwd = ORF(name="gORF__1_22-54_forward", start=22, end=54, strand="forward", seq="MKKKKKKKKKK")
    args = Namespace(genome=str(genome_fa), rrna=str(rrna_fa))
    sd = SDInspection(args, "genome", "Genome", {"54": ORFCollection().add_orfs([o_fwd])})

    upstream = sd.alternatives["54"].orfs[0].upstream
    assert len(upstream) == 21, f"Expected 21-nt upstream window [-21,-1], got {len(upstream)} nt ({upstream!r})"
    assert upstream == "C" * 21, f"Start codon base leaked into upstream window: {upstream!r}"
