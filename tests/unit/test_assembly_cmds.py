# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 mocked-subprocess unit tests for assembly command construction (no external binaries invoked).

Tickets covered: BUG-18A, BUG-18C1, BUG-18C2, BUG-18C3, METH-05.
"""

from __future__ import annotations

import pathlib
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from src.assembly import ReadMapper, TranscriptAssembly


@pytest.mark.unit
def test_stringtie_strand_cmd(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-18A (mocked subprocess): strandness='R' must emit '--rf', 'F'/'FR' -> '--fr',
    and unstranded (None) must NOT pass an empty string '' positional argument to stringtie."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "HISAT").mkdir()
    (tmp_path / "HISAT" / "s1.bam").write_text("")
    gtf = tmp_path / "ann.gtf"
    gtf.write_text("")

    captured: list[list[str]] = []

    def fake_run(cmd, *a, **kw):
        captured.append(list(cmd) if isinstance(cmd, (list, tuple)) else [cmd])
        return MagicMock(returncode=0)

    monkeypatch.setattr("src.assembly.subprocess.run", fake_run)

    # Check 'R' -> '--rf' and 'F' -> '--fr'
    assert TranscriptAssembly(Namespace(strandness="R", threads=4, gtf=str(gtf))).strandness == "--rf"
    assert TranscriptAssembly(Namespace(strandness="RF", threads=4, gtf=str(gtf))).strandness == "--rf"
    assert TranscriptAssembly(Namespace(strandness="F", threads=4, gtf=str(gtf))).strandness == "--fr"
    assert TranscriptAssembly(Namespace(strandness="FR", threads=4, gtf=str(gtf))).strandness == "--fr"

    # Check unstranded (None) -> no empty '' element in command list
    args_none = Namespace(strandness=None, threads=4, gtf=str(gtf))
    ta_none = TranscriptAssembly(args_none)
    ta_none.assemble()
    assert captured, "Expected mocked subprocess.run to be called"
    assert "" not in captured[0], f"Empty string '' passed as positional arg to stringtie: {captured[0]}"
    assert "--rf" not in captured[0] and "--fr" not in captured[0]


@pytest.mark.unit
def test_samtools_piped_no_ram_buffer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-18C1 (mocked subprocess): _sort_alignment must invoke samtools sort directly on SAM
    without buffering full uncompressed BAM bytes into RAM via subprocess.run(stdout=PIPE)."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "HISAT" / "sam").mkdir(parents=True)
    (tmp_path / "HISAT" / "bam").mkdir(parents=True)
    (tmp_path / "HISAT" / "sam" / "r1.sam").write_text("")
    r1 = tmp_path / "r1.fq"
    r1.write_text("")

    calls: list[tuple[list, dict]] = []

    def fake_run(cmd, *a, **kw):
        calls.append((list(cmd), dict(kw)))
        return MagicMock(returncode=0, stdout=b"FAKE_BAM_BYTES")

    monkeypatch.setattr("src.assembly.subprocess.run", fake_run)
    rm = ReadMapper(
        Namespace(single=[str(r1)], reads1=None, reads2=None, strandness=None, threads=2, genome="g.fa", memory="2G")
    )
    rm._sort_alignment("r1")
    assert len(calls) == 1
    cmd, kw = calls[0]
    assert cmd[:3] == ["samtools", "sort", "-O"]
    assert "input" not in kw
    assert kw.get("stdout") is None


@pytest.mark.unit
def test_hisat2_passes_threads(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-18C2 + METH-05 (mocked subprocess): hisat2 invocation must pass -p from args.threads
    and default to --no-spliced-alignment for bacteria unless --allow-splicing is set."""
    monkeypatch.chdir(tmp_path)
    r1 = tmp_path / "r1.fq"
    r1.write_text("")

    captured: list[list[str]] = []

    def fake_run(cmd, *a, **kw):
        captured.append(list(cmd))
        return MagicMock(returncode=0)

    monkeypatch.setattr("src.assembly.subprocess.run", fake_run)

    # Default prokaryotic mode: --no-spliced-alignment present + -p 8
    rm = ReadMapper(Namespace(single=[str(r1)], reads1=None, reads2=None, strandness=None, threads=8, genome="g.fa"))
    monkeypatch.setattr(rm, "_sort_alignment", lambda *a, **kw: None)
    rm.align_reads()
    assert captured, "Expected mocked hisat2 subprocess.run call"
    flat = " ".join(str(x) for x in captured[0])
    assert "-p 8" in flat or "--threads 8" in flat, f"hisat2 ignored --threads=8: {captured[0]}"
    assert "--no-spliced-alignment" in captured[0]

    # Opt-in --allow-splicing omits --no-spliced-alignment
    captured.clear()
    rm_spliced = ReadMapper(
        Namespace(
            single=[str(r1)], reads1=None, reads2=None, strandness=None,
            threads=4, genome="g.fa", allow_splicing=True,
        )
    )
    monkeypatch.setattr(rm_spliced, "_sort_alignment", lambda *a, **kw: None)
    rm_spliced.align_reads()
    assert "--no-spliced-alignment" not in captured[0]


@pytest.mark.unit
def test_per_sample_gene_abundances(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-18C3 (mocked subprocess): Each BAM replicate must write a distinct gene abundance file."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "HISAT").mkdir()
    (tmp_path / "HISAT" / "s1.bam").write_text("")
    (tmp_path / "HISAT" / "s2.bam").write_text("")
    gtf = tmp_path / "ann.gtf"
    gtf.write_text("")

    captured: list[list[str]] = []
    monkeypatch.setattr(
        "src.assembly.subprocess.run",
        lambda cmd, *a, **kw: (captured.append(list(cmd)), MagicMock(returncode=0))[1],
    )
    ta = TranscriptAssembly(Namespace(strandness="RF", threads=2, gtf=str(gtf)))
    ta.assemble()

    abund_targets = [cmd[cmd.index("-A") + 1] for cmd in captured if "-A" in cmd]
    assert len(abund_targets) == 2 and len(set(abund_targets)) == 2, f"gene_abundances overwritten: {abund_targets}"
    assert abund_targets == [
        "StringTie/s1_gene_abundances.txt",
        "StringTie/s2_gene_abundances.txt",
    ]
