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
def test_sd_absent_vs_leaderless(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-12A: Weak/absent SD binding (DeltaG >= -3.4535) in Genome mode must be
    classified as 'SD absent' (SciRep 2024 Fig. 2e 'Absent'), NEVER 'Leaderless';
    'Leaderless' applies only to Transcriptome ORFs with <= 5 nt 5' UTR."""
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(">chr1\n" + "C" * 30 + "ATG" + "AAA" * 10 + "TAA\n")
    rrna_fa = tmp_path / "r.fa"
    rrna_fa.write_text(">16S_1\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n>16S_2\nAGAAAGGAGGTGATCCAGCCGCACCTTGG\n")

    o = ORF(name="gORF_chr1_1_31-63_forward", start=31, end=63, strand="forward", seq="MKKKKKKKKKK")
    args = Namespace(genome=str(genome_fa), rrna=str(rrna_fa))
    sd = SDInspection(args, "genome", "Genome", {"chr1:+:63": ORFCollection().add_orfs([o])})

    assert sd._SDInspection__check_rbs(-1.0) == "SD absent"
    assert SDInspection.fig2e_category("SD absent") == "Absent"
    assert SDInspection.classify_rbs(-5.0) == "Present. Low to moderate binding."
    assert SDInspection.classify_rbs(-9.0) == "Present. Strong binding."
    assert SDInspection.classify_rbs(0.0, upstream_len=3, subset="Transcriptome") == "Leaderless"
    assert SDInspection.classify_rbs(-1.0, upstream_len=15, subset="Transcriptome") == "SD absent"

    # Multi-rRNA evaluation picks minimum (strongest binding) free energy across all rRNA tails
    seen_tails: list[str] = []

    def _fake_align(self, upstream_seq: str, rrna_tail: str) -> float:
        seen_tails.append(rrna_tail)
        return -1.5 if len(seen_tails) == 1 else -9.2

    monkeypatch.setattr(SDInspection, "_run_free_align", _fake_align)
    alts = sd.get_free_energy()
    assert len(seen_tails) == 2
    assert "chr1:+:63" in alts
    assert alts["chr1:+:63"].orfs[0].freeEnergy == pytest.approx(-9.2)
    assert alts["chr1:+:63"].orfs[0].shineDalgarno == "Present. Strong binding."


@pytest.mark.unit
def test_21nt_windows_and_short_5utr(tmp_path: pathlib.Path):
    """BUG-12B: Forward and reverse upstream windows must both be exact 21 nt [-21, -1]
    (excluding start codon base +1 and base -22), preserve canonical locus keys, and
    retain Transcriptome 5' UTRs shorter than 22 nt (e.g. 15 nt)."""
    # Forward: 21 'C's (pos 1..21) + 'ATG' (pos 22..24) + AAA*10 (pos 25..54) + TAA (pos 55..57)
    # Reverse: TTA (pos 58..60) + TTT*10 (pos 61..90) + CAT (pos 91..93, revcomp ATG) + 'G'*21 (pos 94..114) + 'T'*10
    genome_seq = "C" * 21 + "ATG" + "AAA" * 10 + "TAA" + "TTA" + "TTT" * 10 + "CAT" + "G" * 21 + "T" * 10
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(f">chr1\n{genome_seq}\n")
    rrna_fa = tmp_path / "r.fa"
    rrna_fa.write_text(">16S\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n")

    o_fwd = ORF(name="gORF_chr1_1_22-54_forward", start=22, end=54, strand="forward", seq="MKKKKKKKKKK")
    o_rev = ORF(name="gORF_chr1_2_93-61_reverse", start=93, end=61, strand="reverse", seq="MKKKKKKKKKK")
    args = Namespace(genome=str(genome_fa), rrna=str(rrna_fa))
    sd = SDInspection(
        args,
        "genome",
        "Genome",
        {
            "chr1:+:54": ORFCollection().add_orfs([o_fwd]),
            "chr1:-:61": ORFCollection().add_orfs([o_rev]),
        },
    )

    up_fwd = sd.alternatives["chr1:+:54"].orfs[0].upstream
    assert len(up_fwd) == 21, f"Expected 21-nt forward window [-21,-1], got {len(up_fwd)} ({up_fwd!r})"
    assert up_fwd == "C" * 21, f"Start codon base leaked into forward window: {up_fwd!r}"

    up_rev = sd.alternatives["chr1:-:61"].orfs[0].upstream
    assert len(up_rev) == 21, f"Expected 21-nt reverse window [-21,-1], got {len(up_rev)} ({up_rev!r})"
    assert up_rev == "C" * 21, f"Reverse window off-by-one or wrong base: {up_rev!r}"

    # Transcriptome short 5' UTR (15 nt < 22 nt) must NOT be discarded
    o_tx = ORF(name="tORF_uproteins.1.1_1_16-48_", start=16, end=48, strand="forward", seq="MKKKKKKKKKK")
    o_tx.transcript = "G" * 15 + "ATG" + "AAA" * 10 + "TAA"
    o_tx.transcriptName = "uproteins.1.1"
    sd_tx = SDInspection(
        args,
        "transcriptome",
        "Transcriptome",
        {"uproteins.1.1:48": ORFCollection().add_orfs([o_tx])},
        subset="Transcriptome",
    )
    up_tx = sd_tx.alternatives["uproteins.1.1:48"].orfs[0].upstream
    assert len(up_tx) == 15 and up_tx == "G" * 15
