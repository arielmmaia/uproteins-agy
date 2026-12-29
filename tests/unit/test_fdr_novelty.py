# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for UTP uniqueness, multi-level FDR, and paired subgroup FDR symmetry.

Tickets covered: BUG-03A, BUG-03B, METH-01/METH-02.
"""

from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

from src.pipelines.pms import PostMSPipeline
from src.postprocess.specfilt import PostPercolator
from src.sequtils.unique import PercolatorUTP


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-03A (Phase 1): unique_peptides() is a cp no-op and PercolatorUTP ignores peptide.unique")
def test_utp_filtering(tmp_path: pathlib.Path):
    """BUG-03A: PercolatorUTP must actually respect peptide.unique and
    PostPercolator.unique_peptides() must not just copy no_anno.txt."""
    src_code = inspect.getsource(PostPercolator.unique_peptides)
    assert "cp " not in src_code, "PostPercolator.unique_peptides() is still a cp no-op"

    psm = tmp_path / "no_anno.txt"
    psm.write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tGenome Coordinates\n"
        "s1\t10\t0.001\t0.001\tR.PEPTIDEA.K\tgORF_1,gORF_2\t10-60,5000-5050\n"
    )
    utp = PercolatorUTP(str(psm))
    utp.get_utps()
    assert utp.unique == [False], "Shared multi-locus peptide was hardcoded to True"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-03B (Phase 1): PostMSPipeline never reads _pep_results.txt or applies peptide/protein FDR")
def test_psm_and_peptide_fdr():
    """BUG-03B: PostMSPipeline._process_percolator must enforce peptide-level FDR
    from _pep_results.txt in addition to PSM-level FDR."""
    src_code = inspect.getsource(PostMSPipeline._process_percolator)
    assert "pep_results" in src_code or "peptide_fdr" in src_code or "protein_threshold" in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="METH-01/METH-02 (Phase 1): Symmetric exact/I-L novelty filter & paired D_novel subgroup FDR not yet implemented")
def test_paired_subgroup_fdr_symmetry():
    """Contract 2 / METH-01 + METH-02: exact and I/L-normalized exclusion against
    _ANNO + _CONTAM must exclude paired decoys from D_novel so target/decoy novel
    DB counts remain strictly 1:1."""
    from src.postprocess import specfilt

    assert hasattr(specfilt, "compute_subgroup_fdr"), "compute_subgroup_fdr helper not yet implemented"
