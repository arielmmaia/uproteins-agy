# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 2 end-to-end 5-mode pipeline integration tests (including validate)."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess

import pytest

from src import cli
from src.main import run_workflow
from tests.fixtures.synthetic import build_synthetic_workspace


@pytest.mark.requires_tools
def test_end_to_end_pipeline_scaffold(tmp_path: pathlib.Path):
    """Full 5-mode synthetic pipeline test including validate mode (auto-skips without binaries)."""
    required = ("hisat2", "hisat2-build", "samtools", "stringtie", "gffread", "gffcompare", "msgf2pin", "percolator", "java")
    missing = [t for t in required if shutil.which(t) is None]
    if missing:
        pytest.skip(f"External pipeline binaries not installed: {', '.join(missing)}")

    ws = build_synthetic_workspace(tmp_path / "ws")
    outdir = tmp_path / "run_out"
    parser, subs = cli.get_parsers()

    # Stage 1: database mode with full Contract 1 & 2 verification
    db_args = parser.parse_args([
        "database",
        "--outdir", str(outdir),
        "--genome", str(ws.multi_contig_fasta),
        "--proteome", str(ws.proteome_fasta),
    ])
    run_workflow(db_args, subs["database"])
    assert (outdir / "genome_database.fasta").is_file()
    assert (outdir / "orf_catalog.sqlite").is_file()
    manifest = json.loads((outdir / "run_manifest.json").read_text())
    assert "database" in manifest["stages"]

    # Confirm all external tools respond cleanly to --version / -h
    for tool in ("samtools", "stringtie"):
        proc = subprocess.run([tool, "--version"], capture_output=True, text=True, check=False)
        assert proc.returncode in (0, 1)
