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
def test_qvalue_and_pep(tmp_path: pathlib.Path, tmp_file: pathlib.Path):
    """BUG-03C: --pep must parse user values as float and main.py must propagate
    args.qvalue and args.pep into PostMSPipeline."""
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
    assert isinstance(args.qvalue, float) and args.qvalue == pytest.approx(0.005)

    import src.main as main_mod
    main_src = inspect.getsource(main_mod.run_workflow)
    assert "qvalue=args.qvalue" in main_src, "main.py does not pass args.qvalue to PostMSPipeline"
    assert "pep=args.pep" in main_src, "main.py does not pass args.pep to PostMSPipeline"


@pytest.mark.unit
def test_phase1_provisional_defaults_and_fdr_groups(tmp_path: pathlib.Path, tmp_file: pathlib.Path):
    """Verify approved v3.6 provisional defaults (METH-01, METH-03, METH-08, METH-10, METH-11)."""
    from src.postprocess.percolator import load_fdr_groups

    parser, _ = cli.get_parsers()
    db_args = parser.parse_args([
        "database",
        "--outdir", str(tmp_path),
        "--genome", str(tmp_file),
        "--proteome", str(tmp_file),
    ])
    assert db_args.maxsize == 1_000_000
    assert db_args.dedup_annotated is False
    assert db_args.drop_ambiguous_contaminants is False
    assert len(db_args.starts) == 7

    pms_args = parser.parse_args([
        "postms",
        "--outdir", str(tmp_path),
        "--genome", str(tmp_file),
        "--proteome", str(tmp_file),
    ])
    assert pms_args.fdr_mode == "global"
    assert pms_args.search_input == "separate"
    assert pms_args.fdr_group is None
    assert pms_args.protein_fdr is None
    assert pms_args.legacy_columns is False
    assert pms_args.start_priority == "published_atg_len_only"
    assert pms_args.dual_start_policy == "prefer_full_cds_flag"
    assert isinstance(pms_args.pep, float) and pms_args.pep == 1.0

    grp_file = tmp_path / "groups.tsv"
    grp_file.write_text("file\tgroup\nrun1.mzML\tcondA\nrun2.mzML\tcondA\nrun3.mzML\tcondB\n")
    groups = load_fdr_groups(grp_file)
    assert groups == {"condA": ["run1.mzML", "run2.mzML"], "condB": ["run3.mzML"]}


@pytest.mark.unit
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
def test_testing_subcommand():
    """BUG-22A: 'testing' must be registered in the subparsers dict returned by get_parsers(),
    and AssemblyTesting/MSTesting internal args must match current CLI attribute conventions."""
    from argparse import Namespace
    from src.testing.modes import AssemblyTesting, MSTesting

    parser, subparsers = cli.get_parsers()
    assert "testing" in subparsers
    t_args = parser.parse_args(["testing", "--outdir", "/tmp/uproteins_test_out"])
    assert t_args.mode == "testing"

    asm_ns = Namespace(outdir="/tmp/uproteins_test_out")
    at = AssemblyTesting.__new__(AssemblyTesting)
    at.args = asm_ns
    at.testFolder = "/tmp/fake_test_data"
    at._fix_args()
    assert isinstance(asm_ns.single, list)
    assert asm_ns.gffcompare_path == "gffcompare"
    assert asm_ns.gffread_path == "gffread"

    ms_ns = Namespace(outdir="/tmp/uproteins_test_out")
    mt = MSTesting.__new__(MSTesting)
    mt.args = ms_ns
    mt.testFolder = "/tmp/fake_test_data"
    mt._fix_args()
    assert hasattr(ms_ns, "mass_spec")


@pytest.mark.unit
def test_cli_safety_and_flags():
    """BUG-22B: YesOrNoBooleanAction must reject empty string '' instead of evaluating to True,
    and src/main.py must not use unquoted os.system() calls."""
    import argparse
    import src.main as main_mod

    p = argparse.ArgumentParser()
    p.add_argument("--flag", action=_types.YesOrNoBooleanAction, default=False)
    with pytest.raises(SystemExit):
        p.parse_args(["--flag", ""])
    assert p.parse_args(["--flag", "YES"]).flag is True
    assert p.parse_args(["--flag", "NO"]).flag is False
    assert "os.system(" not in inspect.getsource(main_mod)
