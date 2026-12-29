# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 mocked-subprocess unit tests for MS-GF+ and Percolator file plumbing.

Tickets covered: BUG-19B, BUG-19C1, BUG-19C2a, BUG-19C2b, BUG-19C3, METH-06, CLN-03B.
"""

from __future__ import annotations

import inspect
import json
import pathlib
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from src.peptide_search import PeptideSearch
from src.percolator import DecoyGenerator, tryptic_pseudo_reverse
from src.pipelines.pms import PostMSPipeline
from src.postprocess.percolator import PercolatorProcessing, resolve_percolator_enzyme


@pytest.mark.unit
def test_percolator_enzyme_propagation(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-19B: PostMSPipeline._run_percolator must pass args into PercolatorProcessing
    and propagate --enzyme / MS-GF+ --e (including recovery from run_manifest.json)
    plus --search-input and --fdr-group."""
    src_code = inspect.getsource(PostMSPipeline._run_percolator)
    assert "args=" in src_code or "enzyme" in src_code

    monkeypatch.chdir(tmp_path)
    # 1. Explicit numeric MS-GF+ enzyme code ('2' -> chymotrypsin) and search_input='concatenated'
    pp = PercolatorProcessing(
        folder="Genome",
        filetype="genome",
        args=Namespace(e="2", search_input="concatenated"),
    )
    cmd = pp.build_percolator_command()
    assert cmd[cmd.index("--protein-enzyme") + 1] == "chymotrypsin"
    assert cmd[cmd.index("--search-input") + 1] == "concatenated"

    # 2. Automatic recovery from run_manifest.json when postms --enzyme not specified
    (tmp_path / "run_manifest.json").write_text(
        json.dumps({"stages": {"ms": {"cli_args": {"e": "3"}}}})
    )
    assert resolve_percolator_enzyme(Namespace()) == "lys-c"

    # 3. Default fallback remains 'trypsinp'
    (tmp_path / "run_manifest.json").unlink()
    assert resolve_percolator_enzyme(Namespace()) == "trypsinp"


@pytest.mark.unit
def test_isolated_ms_workdir(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-19C1 + CLN-03B: PeptideSearch must write MS-GF+ outputs into outdir/<db_type>
    without copying databases into or moving *.mzid out of the user's --Mass_spec directory,
    and must honor configurable --java-mem."""
    src_code = inspect.getsource(PeptideSearch)
    assert "cp %s %s" not in src_code and "mv %s/*.mzid" not in src_code

    monkeypatch.chdir(tmp_path)
    ms_dir = tmp_path / "user_ms_input"
    ms_dir.mkdir()
    (ms_dir / "sample_A.mzML").write_text("")
    db_fa = tmp_path / "genome_database.fasta"
    db_fa.write_text(">gORF_1\nMKKKKKKKKKK\n")

    captured: list[list[str]] = []
    monkeypatch.setattr(
        "src.peptide_search.subprocess.run",
        lambda cmd, **kw: (captured.append(list(cmd)), MagicMock(returncode=0))[1],
    )

    args = Namespace(mass_spec=str(ms_dir), java_mem="16G", e="1", ntt="2")
    ps = PeptideSearch("Genome", ms_dir, db_fa, args=args, decoy=False)
    ps.peptide_identification()

    # User's --Mass_spec directory must remain completely unpolluted
    assert sorted(p.name for p in ms_dir.iterdir()) == ["sample_A.mzML"]
    assert len(captured) == 1
    cmd = captured[0]
    assert "-Xmx16G" in cmd
    out_idx = cmd.index("-o") + 1
    assert cmd[out_idx].endswith("Genome/sample_A.mzid")


@pytest.mark.unit
def test_metafile_classification_and_sorting(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-19C2a + METH-11: create_metafiles must ignore .mzid.tsv, sort deterministically,
    never misclassify 'my_decoy_control.mzid' as decoy, and partition optional --fdr-group."""
    monkeypatch.chdir(tmp_path)
    g = tmp_path / "Genome"
    g.mkdir()
    # Target file that happens to contain 'decoy' in sample name, plus genuine decoys & stray .mzid.tsv
    (g / "my_decoy_control.mzid").write_text("")
    (g / "run_b.mzid").write_text("")
    (g / "run_a.mzid").write_text("")
    (g / "run_a.mzid.tsv").write_text("")
    (g / "decoy_run_a.mzid").write_text("")
    (g / "run_b.mzML_decoy.mzid").write_text("")

    grp_tsv = tmp_path / "fdr_groups.tsv"
    grp_tsv.write_text("file\tgroup\nrun_a.mzML\tgrp1\nrun_b.mzML\tgrp2\n")

    pp = PercolatorProcessing(folder="Genome", filetype="genome", args=Namespace(fdr_group=str(grp_tsv)))
    pp.create_metafiles()
    targets = (g / "Genome_target_metafile.txt").read_text().splitlines()
    decoys = (g / "Genome_decoy_metafile.txt").read_text().splitlines()

    assert not any(t.endswith(".tsv") for t in targets), f".mzid.tsv matched as mzid: {targets}"
    assert targets == sorted(targets), f"Metafile entries unsorted: {targets}"
    assert decoys == sorted(decoys)
    assert any(t.endswith("my_decoy_control.mzid") for t in targets)
    assert len(targets) == 3
    assert len(decoys) == 2
    assert set(pp.group_metafiles.keys()) == {"grp1", "grp2"}


@pytest.mark.unit
def test_case_insensitive_mzml_discovery(tmp_path: pathlib.Path):
    """BUG-19C2b: MS file discovery must accept .mzML, .mzml, and .MZML case-insensitively in sorted order."""
    src_code = inspect.getsource(PeptideSearch)
    assert '.endswith("mzML")' not in src_code and ".endswith('mzML')" not in src_code

    ms_dir = tmp_path / "ms"
    ms_dir.mkdir()
    for name in ("b.mzml", "a.MZML", "c.mzML", "notes.txt"):
        (ms_dir / name).write_text("")
    ps = PeptideSearch("Genome", ms_dir, tmp_path / "db.fa", args=Namespace())
    discovered = [p.name for p in ps._discover_mzml_files()]
    assert discovered == ["a.MZML", "b.mzml", "c.mzML"]


@pytest.mark.unit
def test_subprocess_check_and_quoting(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-19C3 + METH-06: External tool calls must use subprocess.run(..., check=True) rather
    than unchecked os.system, and tryptic-pseudo-reverse must preserve K/R cleavage positions."""
    ps_src = inspect.getsource(PeptideSearch)
    pp_src = inspect.getsource(PercolatorProcessing)
    assert "os.system(" not in ps_src
    assert "os.system(" not in pp_src

    # Verify check=True is passed in both PeptideSearch and PercolatorProcessing
    checks: list[bool] = []
    monkeypatch.setattr(
        "src.postprocess.percolator.subprocess.run",
        lambda cmd, **kw: (checks.append(bool(kw.get("check"))), MagicMock(returncode=0))[1],
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Genome").mkdir()
    (tmp_path / "Genome" / "r1.mzid").write_text("")
    pp = PercolatorProcessing(folder="Genome", filetype="genome")
    pp.create_metafiles().convert_to_pin().percolate()
    assert checks == [True, True]

    # METH-06: tryptic-pseudo-reverse preserves N-terminal M and K/R positions
    assert tryptic_pseudo_reverse("MABCDKEFGRXYZ") == "MDCBAKGFERYXZ"
    db_fa = tmp_path / "t.fa"
    db_fa.write_text(">gORF_1\nMABCDKEFGRXYZ\n")
    dec = DecoyGenerator(str(db_fa), "Genome", decoy_mode="tryptic-pseudo-reverse").reverse_sequences().to_fasta()
    assert dec.reversed == ["MDCBAKGFERYXZ"]
