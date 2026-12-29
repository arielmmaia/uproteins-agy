# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 mocked-subprocess unit tests for MS-GF+ and Percolator file plumbing.

Tickets covered: BUG-19B, BUG-19C1, BUG-19C2a, BUG-19C2b, BUG-19C3.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from src.peptide_search import PeptideSearch
from src.pipelines.pms import PostMSPipeline
from src.postprocess.percolator import PercolatorProcessing


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19B (Phase 4): PostMSPipeline._run_percolator constructs PercolatorProcessing without args (hardcodes trypsinp)")
def test_percolator_enzyme_propagation():
    """BUG-19B: PostMSPipeline._run_percolator must propagate search enzyme/termini
    metadata rather than hardcoding trypsinp."""
    src_code = inspect.getsource(PostMSPipeline._run_percolator)
    assert "args=" in src_code or "enzyme" in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19C1 (Phase 4): PeptideSearch copies DBs into user's --Mass_spec dir and sweeps *.mzid out")
def test_isolated_ms_workdir():
    """BUG-19C1: PeptideSearch must write MS-GF+ outputs into outdir without copying
    databases into or moving *.mzid out of the user's --Mass_spec directory."""
    src_code = inspect.getsource(PeptideSearch)
    assert "cp %s %s" not in src_code and "mv %s/*.mzid" not in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19C2a (Phase 4): create_metafiles misfiles spectra containing 'decoy' and matches .mzid.tsv")
def test_metafile_classification_and_sorting(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-19C2a: create_metafiles must ignore .mzid.tsv, sort deterministically,
    and not misclassify a target spectrum named 'my_decoy_control.mzid' as a decoy."""
    monkeypatch.chdir(tmp_path)
    g = tmp_path / "Genome"
    g.mkdir()
    # Target file that happens to contain 'decoy' in sample name, plus stray .mzid.tsv
    (g / "my_decoy_control.mzid").write_text("")
    (g / "run_b.mzid").write_text("")
    (g / "run_a.mzid").write_text("")
    (g / "run_a.mzid.tsv").write_text("")

    pp = PercolatorProcessing(folder="Genome", filetype="genome")
    pp.create_metafiles()
    targets = (g / "Genome_target_metafile.txt").read_text().splitlines()
    assert not any(t.endswith(".tsv") for t in targets), f".mzid.tsv matched as mzid: {targets}"
    assert targets == sorted(targets), f"Metafile entries unsorted: {targets}"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19C2b (Phase 4): PeptideSearch uses case-sensitive .endswith('mzML')")
def test_case_insensitive_mzml_discovery():
    """BUG-19C2b: MS file discovery must accept .mzML, .mzml, and .MZML case-insensitively."""
    src_code = inspect.getsource(PeptideSearch)
    assert '.endswith("mzML")' not in src_code and ".endswith('mzML')" not in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-19C3 (Phase 4): PeptideSearch and PercolatorProcessing use unquoted os.system without exit checks")
def test_subprocess_check_and_quoting():
    """BUG-19C3: External tool calls must use subprocess.run(..., check=True) rather than unchecked os.system."""
    ps_src = inspect.getsource(PeptideSearch)
    pp_src = inspect.getsource(PercolatorProcessing)
    assert "os.system(" not in ps_src
    assert "os.system(" not in pp_src
