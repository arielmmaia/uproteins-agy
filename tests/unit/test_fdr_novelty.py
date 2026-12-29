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


@pytest.mark.unit
def test_protein_fdr_and_pep_both_levels_no_double_filtering(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """BUG-03B + BUG-03C: Verify _protein_results.txt reading (protein_qvalue,
    single_peptide_only, optional --protein-fdr enforcement) and --pep (float)
    applied at PSM & peptide levels independently without double-filtering."""
    from src.postprocess.specfilt import Coordinator

    pms_src = inspect.getsource(PostMSPipeline._process_percolator)
    assert "peptide_fdr_filter" in pms_src
    assert "protein_fdr_filter" in pms_src

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Genome" / "Percolator").mkdir(parents=True)
    (tmp_path / "Genome" / "post_perc").mkdir(parents=True)

    # 4 PSMs testing every combination of PSM-level PEP vs peptide-level PEP:
    # - s_pass_multi: passes PSM pep (0.01) & peptide pep (0.01); protein has 2 peptides, prot_q=0.004
    # - s_pass_single: passes PSM pep (0.02) & peptide pep (0.02); protein has 1 peptide, prot_q=0.25
    # - s_fail_psm_pep: FAILS PSM pep (0.20 > 0.05) even though peptide passes (0.01)
    # - s_fail_pep_pep: passes PSM pep (0.01) but FAILS peptide pep (0.20 > 0.05)
    (tmp_path / "Genome" / "post_perc" / "genome_no_anno.txt").write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tGenome Coordinates\n"
        "s_pass_multi\t12\t0.001\t0.01\tR.GOODONE.K\tgORF_multi\t10-70\n"
        "s_pass_single\t10\t0.002\t0.02\tR.SINGLEP.K\tgORF_single\t100-160\n"
        "s_fail_psm_pep\t9\t0.002\t0.20\tR.GOODONE.K\tgORF_multi\t10-70\n"
        "s_fail_pep_pep\t9\t0.002\t0.01\tR.BADPEPP.K\tgORF_badpep\t200-260\n"
    )
    (tmp_path / "Genome" / "Percolator" / "genome_pep_results.txt").write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
        "p1\t12\t0.001\t0.01\tR.GOODONE.K\tgORF_multi\n"
        "p2\t10\t0.002\t0.02\tR.SINGLEP.K\tgORF_single\n"
        "p3\t5\t0.005\t0.20\tR.BADPEPP.K\tgORF_badpep\n"
    )
    (tmp_path / "Genome" / "Percolator" / "genome_protein_results.txt").write_text(
        "ProteinId\tProteinGroupId\tq-value\tposterior_error_prob\tpeptideIds\n"
        "gORF_multi\t1\t0.004\t0.002\tR.GOODONE.K R.SECONDP.K\n"
        "gORF_single\t2\t0.250\t0.180\tR.SINGLEP.K\n"
        "decoy_gORF_multi\t3\t0.001\t0.001\tR.DECOYP.K\n"
    )

    pp = PostPercolator(Namespace(qvalue=0.01, pep=0.05, proteome=None), folder="Genome", filetype="genome")
    pp.unique_peptides()
    utp_after_psm = pd.read_csv(tmp_path / "Genome" / "post_perc" / "genome_utps.txt", sep="\t")
    assert list(utp_after_psm["PSMId"]) == ["s_pass_multi", "s_pass_single", "s_fail_pep_pep"]

    pp.peptide_fdr_filter(qvalue=0.01, pep=0.05)
    utp_after_pep = pd.read_csv(tmp_path / "Genome" / "post_perc" / "genome_utps.txt", sep="\t")
    assert list(utp_after_pep["PSMId"]) == ["s_pass_multi", "s_pass_single"]

    # Default protein_fdr=None: annotate protein_qvalue & single_peptide_only without dropping single-peptide smORF
    pp.protein_fdr_filter(protein_fdr=None)
    utp_annot = pd.read_csv(tmp_path / "Genome" / "post_perc" / "genome_utps.txt", sep="\t")
    assert list(utp_annot["PSMId"]) == ["s_pass_multi", "s_pass_single"]
    assert list(utp_annot["single_peptide_only"]) == [False, True]
    assert utp_annot["protein_qvalue"].tolist() == pytest.approx([0.004, 0.25])
    assert pp.fdr_diagnostics["protein_fdr"]["mode"] == "annotate_only"
    assert pp.fdr_diagnostics["protein_fdr"]["single_peptide_only_psms"] == 1

    # Coordinator must NOT double-filter an already-UTP-filtered table (even if passed stricter dummy cutoff)
    proteined = tmp_path / "proteined.tsv"
    proteined.write_text(
        "SpecFile\tSpecID\tScanNum\tPeptide\tProtein\tORF Sequence\n"
        "r1.mzML\ts1\t1\tGOODONE\tgORF_multi(pre=R,post=K)\tMGOODONEK\n"
        "r1.mzML\ts2\t2\tSINGLEP\tgORF_single(pre=R,post=K)\tMSINGLEPK\n"
    )
    coord = Coordinator(
        utps=str(tmp_path / "Genome" / "post_perc" / "genome_utps.txt"),
        proteined=str(proteined),
        qvalue=0.0001,
        pep=0.0001,
    )
    assert set(coord.coordinates.keys()) == {"gORF_multi", "gORF_single"}

    # Explicit --protein-fdr 0.05: filters strictly on protein_qvalue <= 0.05
    pp.protein_fdr_filter(protein_fdr=0.05)
    utp_prot_filt = pd.read_csv(tmp_path / "Genome" / "post_perc" / "genome_utps.txt", sep="\t")
    assert list(utp_prot_filt["PSMId"]) == ["s_pass_multi"]
    assert pp.fdr_diagnostics["protein_fdr"]["mode"] == "filter"
    assert pp.fdr_diagnostics["protein_fdr"]["psms_after"] == 1


@pytest.mark.unit
def test_apply_fdr_mode_global_vs_subgroup_and_tied_scores(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """METH-01: Verify conservative tied-score subgroup q-values AND apply_fdr_mode
    in both 'global' (default: records subgroup diagnostics without dropping global hits)
    and 'subgroup' (filters UTPs by subgroup_qvalue <= qvalue)."""
    # 1. Conservative tied-score test (order-invariant regardless of target/decoy row order)
    df_a = pd.DataFrame([
        {"SpecId": "t_hi", "Label": 1, "score": 10.0, "peptide": "R.PEPA.K", "proteinIds": "gORF_1"},
        {"SpecId": "t_tie", "Label": 1, "score": 5.0, "peptide": "R.PEPB.K", "proteinIds": "gORF_2"},
        {"SpecId": "d_tie", "Label": -1, "score": 5.0, "peptide": "R.DECB.K", "proteinIds": "decoy_gORF_2"},
    ])
    df_b = df_a.iloc[[0, 2, 1]].reset_index(drop=True)
    res_a, _ = compute_subgroup_fdr(df_a, score_col="score", qvalue_cutoff=0.01)
    res_b, _ = compute_subgroup_fdr(df_b, score_col="score", qvalue_cutoff=0.01)
    assert res_a["subgroup_qvalue"].tolist() == pytest.approx(res_b["subgroup_qvalue"].tolist())
    # At score 5.0: T=2, D=1 -> raw FDR = 0.5; at score 10.0: T=1, D=0 -> q=0.0
    assert res_a["subgroup_qvalue"].tolist() == pytest.approx([0.0, 0.5])

    # 2. apply_fdr_mode global vs subgroup end-to-end on disk
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Genome" / "Percolator").mkdir(parents=True)
    (tmp_path / "Genome" / "post_perc").mkdir(parents=True)
    (tmp_path / "genome_database.fasta").write_text(
        ">gORF_1\nMPEPAKKK\n>gORF_2\nMPEPBKKK\n>P1_ANNO\nMAAAAAKK\n>contaminant_TRYP_CONTAM\nMTRYPAAA\n"
    )
    (tmp_path / "Genome" / "Percolator" / "Genome_decoy.fasta").write_text(
        ">decoy_gORF_1\nKKAPEPKM\n>decoy_gORF_2\nKKBPEPKM\n>decoy_P1_ANNO\nKAAAAAMK\n>decoy_contaminant_TRYP_CONTAM\nAAAPYRTM\n"
    )
    (tmp_path / "Genome" / "Percolator" / "Genome_pin.txt").write_text(
        "SpecId\tLabel\tScanNr\tlnEValue\tPeptide\tProteins\n"
        "s1\t1\t1\t20.0\tR.MPEPAKKK.G\tgORF_1\n"
        "s2\t1\t2\t5.0\tR.MPEPBKKK.G\tgORF_2\n"
        "d2\t-1\t3\t5.0\tR.KKBPEPKM.G\tdecoy_gORF_2\n"
        "dc\t-1\t4\t30.0\tR.AAAPYRTM.G\tdecoy_contaminant_TRYP_CONTAM\n"
    )
    utp_content = (
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tUnique Peptide\tGenome Coordinates\n"
        "s1\t20.0\t0.001\t0.001\tR.MPEPAKKK.G\tgORF_1\tTrue\t1-24\n"
        "s2\t5.0\t0.005\t0.005\tR.MPEPBKKK.G\tgORF_2\tTrue\t30-54\n"
    )
    utp_path = tmp_path / "Genome" / "post_perc" / "genome_utps.txt"
    utp_path.write_text(utp_content)

    # Provisional default global mode: keeps both global-passing PSMs AND records paired subgroup diagnostics
    pp_global = PostPercolator(Namespace(qvalue=0.01, pep=1.0, proteome=None), folder="Genome", filetype="genome")
    pp_global.apply_fdr_mode(fdr_mode="global", qvalue=0.01)
    assert len(pd.read_csv(utp_path, sep="\t")) == 2
    sub_diag = pp_global.fdr_diagnostics["subgroup_fdr"]
    assert sub_diag["active_fdr_mode"] == "global"
    assert sub_diag["paired_1to1"] is True
    assert sub_diag["eligible_novel_targets"] == 2
    assert sub_diag["eligible_novel_decoys"] == 2
    assert sub_diag["n_novel_targets"] == 2
    assert sub_diag["n_novel_decoys"] == 1  # decoy_contaminant_TRYP_CONTAM excluded from D_novel!
    assert sub_diag["n_passing_targets"] == 1

    # Opt-in subgroup mode: filters s2 (subgroup_qvalue=0.5 > 0.01), retains s1 (subgroup_qvalue=0.0)
    pp_sub = PostPercolator(Namespace(qvalue=0.01, pep=1.0, proteome=None), folder="Genome", filetype="genome")
    pp_sub.apply_fdr_mode(fdr_mode="subgroup", qvalue=0.01)
    filtered = pd.read_csv(utp_path, sep="\t")
    assert list(filtered["PSMId"]) == ["s1"]
