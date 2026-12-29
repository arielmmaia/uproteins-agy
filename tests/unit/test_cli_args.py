# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for CLI argument parsing, propagation, and Phase 0 import hygiene.

Tickets covered: CLN-03A (passing), BUG-03C, BUG-18C4, BUG-22A, BUG-22B.
"""

from __future__ import annotations

import inspect
import pathlib
import subprocess
import sys

import pytest

from src import cli
from src.cli import _types, validators


@pytest.mark.unit
def test_no_circular_import_and_lazy_matplotlib():
    """CLN-03A (Phase 0 passing): importing src and src.cli must not circularly
    import uProteInS or eagerly import matplotlib."""
    repo_root = str(pathlib.Path(__file__).resolve().parents[2])
    code = (
        "import sys; "
        "import src; "
        "assert 'matplotlib' not in sys.modules; "
        "from src import cli; "
        "assert 'matplotlib' not in sys.modules; "
        "from src import uproteins; "
        "import uProteInS; "
        "assert uproteins is uProteInS.uproteins"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=repo_root, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-03C (Phase 1): --pep lacks type=float and main.py ignores args.qvalue")
def test_qvalue_and_pep(tmp_path: pathlib.Path, tmp_file: pathlib.Path):
    """BUG-03C: --pep must parse user values as float and main.py must propagate
    args.qvalue into PostMSPipeline."""
    parser, _ = cli.get_parsers()
    args = parser.parse_args([
        "postms",
        "--outdir", str(tmp_path),
        "--genome", str(tmp_file),
        "--proteome", str(tmp_file),
        "--Mass_spec", str(tmp_path),
        "--qvalue", "0.005",
        "--pep", "0.05",
    ])
    assert isinstance(args.pep, float) and args.pep == pytest.approx(0.05)

    import src.main as main_mod
    main_src = inspect.getsource(main_mod.run_workflow)
    assert "qvalue=args.qvalue" in main_src, "main.py does not pass args.qvalue to PostMSPipeline"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-18C4 (Phase 4): validate_assembly does not reject mismatched reads1/reads2 lengths")
def test_paired_reads_length_mismatch(tmp_path: pathlib.Path):
    """BUG-18C4: validate_assembly in src/cli/validators.py must fail when
    len(reads1) != len(reads2)."""
    f1 = tmp_path / "r1_a.fq"
    f2 = tmp_path / "r1_b.fq"
    f3 = tmp_path / "r2_a.fq"
    g = tmp_path / "genome.fa"
    gtf = tmp_path / "ann.gtf"
    for p in (f1, f2, f3, g, gtf):
        p.write_text("")

    parser, subparsers = cli.get_parsers()
    args = parser.parse_args([
        "assembly",
        "--outdir", str(tmp_path),
        "--genome", str(g),
        "--gtf", str(gtf),
        "--reads1", f"{f1},{f2}",
        "--reads2", str(f3),
    ])
    with pytest.raises(SystemExit):
        validators.validate_assembly(args, subparsers["assembly"])


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-22A (Phase 4): 'testing' subparser missing from get_parsers() dict")
def test_testing_subcommand():
    """BUG-22A: 'testing' must be registered in the subparsers dict returned by get_parsers()."""
    _, subparsers = cli.get_parsers()
    assert "testing" in subparsers


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-22B (Phase 4): YesOrNoBooleanAction('') returns True and --genbank is unused")
def test_cli_safety_and_flags():
    """BUG-22B: YesOrNoBooleanAction must reject empty string '' instead of evaluating to True."""
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--flag", action=_types.YesOrNoBooleanAction, default=False)
    with pytest.raises(SystemExit):
        p.parse_args(["--flag", ""])
