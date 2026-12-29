# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 2 integration test verifying gffread extraction of unstranded ('.') transcripts (BUG-18B)."""

from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest


@pytest.mark.requires_tools
def test_gffread_unstranded_dot_strand(tmp_path: pathlib.Path):
    """Verify whether the installed gffread outputs only forward-strand sequence
    for '.'-strand transcripts (gating the 6-frame fallback in BUG-18B)."""
    gffread = shutil.which("gffread")
    if gffread is None:
        pytest.skip("External binary 'gffread' not installed in this environment")

    genome = tmp_path / "g.fa"
    genome.write_text(">chr1\nATGAAAAAAAAATAA\n")
    gtf = tmp_path / "unstranded.gtf"
    gtf.write_text(
        'chr1\tStringTie\ttranscript\t1\t15\t1000\t.\t.\tgene_id "g1"; transcript_id "t1";\n'
        'chr1\tStringTie\texon\t1\t15\t1000\t.\t.\tgene_id "g1"; transcript_id "t1"; exon_number "1";\n'
    )
    out_fa = tmp_path / "tx.fa"
    subprocess.run([gffread, "-w", str(out_fa), "-g", str(genome), str(gtf)], check=True)
    seq = "".join(line.strip() for line in out_fa.read_text().splitlines() if not line.startswith(">"))
    assert seq.upper() == "ATGAAAAAAAAATAA"
