# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for UTP uniqueness, multi-level FDR, and paired subgroup FDR symmetry.

Tickets covered: BUG-03A, BUG-03B, METH-01, METH-02.
"""

from __future__ import annotations

import inspect
import pathlib
from argparse import Namespace

import pandas as pd
import pytest

from src.pipelines.pms import PostMSPipeline
from src.postprocess.specfilt import (
    AnnoFilter,
    PostPercolator,
    build_eligible_novel_set,
    compute_subgroup_fdr,
)
from src.sequtils.unique import PercolatorUTP


@pytest.mark.unit
def test_utp_filtering(tmp_path: pathlib.Path):
    """BUG-03A: PercolatorUTP must actually respect peptide.unique and
    PostPercolator.unique_peptides() must invoke PercolatorUTP rather than copying no_anno.txt."""
    src_code = inspect.getsource(PostPercolator.unique_peptides)
    assert "cp " not in src_code, "PostPercolator.unique_peptides() is still a cp no-op"

    psm = tmp_path / "no_anno.txt"
    psm.write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tGenome Coordinates\n"
        "s1\t10\t0.001\t0.001\tR.PEPTIDEA.K\tgORF_1,gORF_2\t10-60,5000-5050\n"
        "s2\t12\t0.001\t0.001\tR.UNIQUEP.K\tgORF_3,gORF_4\t100-190,120-190\n"
        "s3\t12\t0.001\t0.5\tR.HIGHPEP.K\tgORF_5\t300-360\n"
    )
    utp = PercolatorUTP(str(psm), qvalue=0.01, pep=0.05)
    utp.get_utps()
    # s3 dropped by pep=0.05; s1 spans disjoint loci -> False; s2 overlaps same locus -> True
    assert utp.unique == [False, True]


@pytest.mark.unit
def test_psm_and_peptide_fdr(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-03B: PostMSPipeline._process_percolator must enforce peptide-level FDR
    from _pep_results.txt in addition to PSM-level FDR."""
    src_code = inspect.getsource(PostMSPipeline._process_percolator)
    assert "peptide_fdr_filter" in src_code

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Genome" / "Percolator").mkdir(parents=True)
    (tmp_path / "Genome" / "post_perc").mkdir(parents=True)

    (tmp_path / "Genome" / "Percolator" / "genome_pep_results.txt").write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
        "p1\t10\t0.002\t0.001\tR.GOODPEP.K\tgORF_1\n"
        "p2\t2\t0.050\t0.200\tR.BADPEP.K\tgORF_2\n"
    )
    (tmp_path / "Genome" / "post_perc" / "genome_utps.txt").write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tUnique Peptide\tGenome Coordinates\n"
        "s1\t10\t0.001\t0.001\tR.GOOD+15.995PEP.K\tgORF_1\tTrue\t10-60\n"
        "s2\t8\t0.005\t0.005\tR.BADPEP.K\tgORF_2\tTrue\t100-160\n"
    )

    pp = PostPercolator(Namespace(qvalue=0.01, pep=0.05, proteome=None), folder="Genome", filetype="genome")
    pp.peptide_fdr_filter(qvalue=0.01, pep=0.05)

    res = pd.read_csv(tmp_path / "Genome" / "post_perc" / "genome_utps.txt", sep="\t")
    assert len(res) == 1
    assert res["PSMId"].iloc[0] == "s1"
    assert pp.fdr_diagnostics["peptide_fdr"]["psms_before"] == 2
    assert pp.fdr_diagnostics["peptide_fdr"]["psms_after"] == 1


@pytest.mark.unit
def test_paired_subgroup_fdr_symmetry(tmp_path: pathlib.Path):
    """Contract 2 / METH-01 + METH-02: exact and I/L-normalized exclusion against
    _ANNO + _CONTAM must exclude paired decoys from D_novel so target/decoy novel
    counts remain strictly 1:1; _CONTAM is never novel; deamidation is advisory only."""
    target_fa = tmp_path / "target.fasta"
    decoy_fa = tmp_path / "decoy.fasta"
    target_fa.write_text(
        ">gORF_novel_ok\nMPEPTIDEK\n"
        ">gORF_il_clone\nMAAAIIK\n"
        ">P12345_ANNO\nMAAALLK\n"
        ">contaminant_TRYP_CONTAM\nMVATSLNSGYHFCGGSLINSQWVVSAAHCYK\n"
    )
    decoy_fa.write_text(
        ">decoy_gORF_novel_ok\nEDITPEPMK\n"
        ">decoy_gORF_il_clone\nKIIAAAM\n"
        ">decoy_P12345_ANNO\nKLLAAAM\n"
        ">decoy_contaminant_TRYP_CONTAM\nKYCHAAASVVWQSNILSGGCFHYGSNLSTAVMK\n"
    )

    e_targets, e_decoys, pair_stats = build_eligible_novel_set(target_fa, decoy_fa)
    assert e_targets == {"gORF_novel_ok"}
    assert e_decoys == {"decoy_gORF_novel_ok"}
    assert pair_stats["paired_1to1"] is True
    assert pair_stats["excluded_exact_or_il_novel_orfs"] == 1

    psm_df = pd.DataFrame([
        # True novel target
        {"SpecId": "t1", "Label": 1, "score": 20.0, "peptide": "R.MPEPTIDEK.G", "proteinIds": "gORF_novel_ok"},
        # True novel target whose peptide matches _ANNO only via N->D deamidation (must NOT be hard-filtered)
        {"SpecId": "t_deam", "Label": 1, "score": 15.0, "peptide": "R.MAADLLK.G", "proteinIds": "gORF_novel_ok"},
        # Target contaminant (must be excluded from T_novel and counted in QC only)
        {"SpecId": "t_contam", "Label": 1, "score": 50.0, "peptide": "R.VATSLNSGYHFCGGSLINSQWVVSAAHCYK.S", "proteinIds": "contaminant_TRYP_CONTAM"},
        # Decoy of I/L-excluded novel ORF (must be excluded from D_novel to preserve 1:1 symmetry)
        {"SpecId": "d_excluded", "Label": -1, "score": 18.0, "peptide": "R.KIIAAAM.G", "proteinIds": "decoy_gORF_il_clone"},
        # Decoy of _ANNO (must be excluded from D_novel)
        {"SpecId": "d_anno", "Label": -1, "score": 19.0, "peptide": "R.KLLAAAM.G", "proteinIds": "decoy_P12345_ANNO"},
        # Genuine eligible novel decoy
        {"SpecId": "d_novel", "Label": -1, "score": 5.0, "peptide": "R.EDITPEPMK.G", "proteinIds": "decoy_gORF_novel_ok"},
    ])
    ref_seqs = ["MAAALLK", "MAANLLK", "MVATSLNSGYHFCGGSLINSQWVVSAAHCYK"]
    scored, diag = compute_subgroup_fdr(
        psm_df,
        eligible_novel_ids=e_targets,
        reference_seqs=ref_seqs,
        score_col="score",
        qvalue_cutoff=0.01,
    )
    assert diag["contam_target_hits"] == 1
    assert diag["n_novel_targets"] == 2
    assert diag["n_novel_decoys"] == 1
    assert list(scored["SpecId"]) == ["t1", "t_deam"]
    assert scored.loc[scored["SpecId"] == "t_deam", "deamidation_match"].iloc[0] == True
    assert scored.loc[scored["SpecId"] == "t1", "subgroup_qvalue"].iloc[0] == pytest.approx(0.0)


@pytest.mark.unit
def test_anno_filter_excludes_contam_and_il_peptides(tmp_path: pathlib.Path):
    """METH-02: AnnoFilter removes _ANNO, _CONTAM, decoy_, and exact/I-L matches while flagging deamidation."""
    prot_fa = tmp_path / "proteome.fasta"
    prot_fa.write_text(">P1\nMAALLK\n>P2\nMAANQQK\n")
    inp = tmp_path / "psm_coords.txt"
    inp.write_text(
        "PSMId\tpeptide\tproteinIds\n"
        "s_anno\tR.PEPA.K\tP1_ANNO\n"
        "s_contam\tR.PEPB.K\tcontaminant_TRYP_CONTAM\n"
        "s_il\tR.MAAIIK.G\tgORF_1\n"
        "s_deam\tR.MAADEEK.G\tgORF_2\n"
        "s_clean\tR.MPEPTIDEK.G\tgORF_3\n"
    )
    out = tmp_path / "no_anno.txt"
    af = AnnoFilter(str(inp), proteome_fasta=prot_fa).remove_annotated(str(out))
    res = pd.read_csv(out, sep="\t")
    assert af.contam_target_hits == 1
    assert af.exact_or_il_excluded == 1
    assert list(res["PSMId"]) == ["s_deam", "s_clean"]
    assert list(res["deamidation_match"]) == [True, False]
