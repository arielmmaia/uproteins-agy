# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for AltCodons extension, start-codon selection, and Step A peptide rules.

Tickets covered: BUG-09A1, BUG-09A2, BUG-09B, BUG-09C, BUG-09D,
                 BUG-10A, BUG-10B, BUG-10C, BUG-10D, BUG-10E.
"""

from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

from src.postprocess.extinfo import ExtendedInformation
from src.sequtils.orflib import ORF, AltCodons, ORFCollection


def _make_altcodons_from_seq(
    tmp_path: pathlib.Path,
    genome_seq: str,
    rows: list[dict],
    maxsize: int = 300,
    starts: list[str] | None = None,
) -> AltCodons:
    fa = tmp_path / "genome.fasta"
    fa.write_text(f">chr1\n{genome_seq}\n")
    tsv = tmp_path / "results_02.tsv"
    pd.DataFrame(rows).to_csv(tsv, sep="\t", index=False)
    return AltCodons(
        file=str(tsv),
        genome=str(fa),
        starts=starts or ["ATG", "GTG", "TTG", "CTG"],
        stops=["TAA", "TAG", "TGA"],
        maxsize=maxsize,
    )


@pytest.mark.unit
def test_priority_comparator_policies(tmp_path: pathlib.Path):
    """BUG-09A1 + METH-09: Noise freeEnergy (-0.2 > -3.4535) on a non-ATG start must NEVER
    override a canonical ATG start under ANY policy; all three --start-priority policies must
    follow Contract 3 Step B deterministically; and filter_alternatives must honor priorities."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    atg_long = ORF(name="atg_long", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    atg_long.freeEnergy = -0.1  # no valid RBS (>= -3.4535)
    ctg_noise = ORF(name="ctg_noise", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="CTG")
    ctg_noise.freeEnergy = -0.2  # still noise (above -3.4535 threshold!)
    for policy in ("published_atg_len_only", "proposed_atg_rbs_len", "rbs_overrides_atg"):
        ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([atg_long, ctg_noise])}
        ac.sort_by_shine(policy=policy)
        winner = ac.alternatives["chr1:+:39"].orfs[0]
        assert winner.name == "atg_long", f"Noise DeltaG on CTG overrode ATG under {policy}: {winner.name}"

    # Verify policy differentiation with real RBS (< -3.4535)
    atg_short_rbs = ORF(name="atg_short_rbs", start=7, end=39, strand="forward", seq="MKKKKKKKKKK", start_codon="ATG")
    atg_short_rbs.freeEnergy = -7.0  # valid moderate RBS
    gtg_strong_rbs = ORF(name="gtg_strong_rbs", start=13, end=39, strand="forward", seq="MKKKKKKKK", start_codon="GTG")
    gtg_strong_rbs.freeEnergy = -9.5  # valid strong RBS

    ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([gtg_strong_rbs, atg_short_rbs, atg_long])}
    ac.sort_by_shine(policy="published_atg_len_only")
    assert ac.alternatives["chr1:+:39"].orfs[0].name == "atg_long"

    ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([gtg_strong_rbs, atg_short_rbs, atg_long])}
    ac.sort_by_shine(policy="proposed_atg_rbs_len")
    assert ac.alternatives["chr1:+:39"].orfs[0].name == "atg_short_rbs"

    ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([gtg_strong_rbs, atg_short_rbs, atg_long])}
    ac.sort_by_shine(policy="rbs_overrides_atg")
    assert ac.alternatives["chr1:+:39"].orfs[0].name == "gtg_strong_rbs"

    assert "priorities" in inspect.getsource(ExtendedInformation.filter_alternatives)


@pytest.mark.unit
def test_step_a_fail_closed_admissibility(tmp_path: pathlib.Path):
    """BUG-09A2 (core Step A active by default) + METH-09 conflict policies:
    Verify normalize_peptide(), Case 1 standard upstream containment, repeated peptides
    on minus strand, Case 2 single-init GTG -> upstream ATG, Case 2 multi-init conflict,
    Case 3 dual-start policies (prefer_full_cds_flag, prefer_highest_evidence,
    emit_both_proteoforms with ExtendedInformation & SummaryRecord), and zero-match quarantine."""
    from src.schema import ORFRecord, PeptideHit
    from src.sequtils.orflib import altorf

    assert altorf.normalize_peptide("R.AAVC+57.021DIC[UNIMOD:4]GK.G") == "AAVCDICGK"
    assert altorf.normalize_peptide("-.MPEPTIDEK.-") == "MPEPTIDEK"

    # 1. Case 1 (BUG-09A2 core): Downstream ATG with strong RBS cannot chop off upstream standard peptide
    c_up_gtg = ORFRecord(
        orf_id="up_gtg", source_db="genome", contig="chr1", strand="+",
        genome_start=1, genome_end=60, genome_stop_coord=61, length_nt=60,
        start_codon="GTG", aa_seq="MUPSTREAMPEPMDOWNSTREAMK",
    )
    c_dn_atg = ORFRecord(
        orf_id="dn_atg", source_db="genome", contig="chr1", strand="+",
        genome_start=37, genome_end=60, genome_stop_coord=61, length_nt=24,
        start_codon="ATG", aa_seq="MDOWNSTREAMK",
    )
    p_up = PeptideHit("UPSTREAMPEP", ["UPSTREAMPEP"], 2, True, 0.001, 0.002)
    sel_case1 = altorf.select_locus_proteoforms(
        "chr1:+:61",
        candidates=[c_up_gtg, c_dn_atg],
        locus_peptides=[p_up],
        free_energies={"up_gtg": -1.0, "dn_atg": -10.0},
        start_priority="rbs_overrides_atg",
    )
    assert sel_case1.primary is not None and sel_case1.primary.orf_id == "up_gtg"
    assert sel_case1.result.dual_conflict is False and sel_case1.result.quarantined is False

    # 2. Repeated peptide on '-' strand: most_permissive_required_5prime_coord uses 3'-most occurrence
    # Minus-strand longest ORF: genome_start=100, genome_end=159 (stop=99, length=60 nt = 20 aa)
    # AA sequence 'MPEPKAAAAAMPEPKAAAAA' has 'PEPK' at idx 1 (159-3=156) and idx 11 (159-33=126)
    minus_long = ORFRecord(
        orf_id="m_long", source_db="genome", contig="chr1", strand="-",
        genome_start=100, genome_end=159, genome_stop_coord=99, length_nt=60,
        start_codon="ATG", aa_seq="MPEPKAAAAAMPEPKAAAAA",
    )
    minus_mid = ORFRecord(
        orf_id="m_mid", source_db="genome", contig="chr1", strand="-",
        genome_start=100, genome_end=129, genome_stop_coord=99, length_nt=30,
        start_codon="ATG", aa_seq="MPEPKAAAAA",
    )
    minus_short = ORFRecord(
        orf_id="m_short", source_db="genome", contig="chr1", strand="-",
        genome_start=100, genome_end=114, genome_stop_coord=99, length_nt=15,
        start_codon="ATG", aa_seq="MAAAA",
    )
    p_rep = PeptideHit("PEPK", ["PEPK"], 1, True, 0.005, 0.01)
    res_rep = altorf.partition_admissible_candidates([minus_long, minus_mid, minus_short], [p_rep])
    assert p_rep.most_permissive_required_5prime_coord == 126
    assert {c.orf_id for c in res_rep.admissible} == {"m_long", "m_mid"}

    # 3. Case 2 single-init (BUG-09A2 core): GTG initiator-M peptide excludes upstream ATG (where GTG->V)
    c_atg = ORFRecord(
        orf_id="up_atg", source_db="genome", contig="chr1", strand="+",
        genome_start=4, genome_end=48, genome_stop_coord=49, length_nt=45,
        start_codon="ATG", aa_seq="MAAAVKKKKKKKKKK",
    )
    c_gtg = ORFRecord(
        orf_id="dn_gtg", source_db="genome", contig="chr1", strand="+",
        genome_start=16, genome_end=48, genome_stop_coord=49, length_nt=33,
        start_codon="GTG", aa_seq="MKKKKKKKKKK",
    )
    p_init_gtg = PeptideHit("MKKKKKKKKKK", ["-.MKKKKKKKKKK.K"], 3, True, 0.0005, 0.001)
    res_c2_single = altorf.partition_admissible_candidates([c_atg, c_gtg], [p_init_gtg])
    assert [c.orf_id for c in res_c2_single.admissible] == ["dn_gtg"]
    assert res_c2_single.dual_conflict is False and res_c2_single.adm_conflict is False

    # 4. Case 2 multi-init conflict (METH-09): two downstream near-cognate starts supported
    c_ttg = ORFRecord(
        orf_id="dn_ttg", source_db="genome", contig="chr1", strand="+",
        genome_start=25, genome_end=48, genome_stop_coord=49, length_nt=24,
        start_codon="TTG", aa_seq="MKKKKKKK",
    )
    p_init_ttg = PeptideHit("MKKKKKKK", ["MKKKKKKK"], 1, True, 0.008, 0.02)
    sel_c2_multi = altorf.select_locus_proteoforms(
        "chr1:+:49",
        candidates=[c_atg, c_gtg, c_ttg],
        locus_peptides=[p_init_gtg, p_init_ttg],
        dual_start_policy="emit_both_proteoforms",
    )
    assert sel_c2_multi.primary is not None and sel_c2_multi.primary.orf_id == "dn_gtg"
    assert sel_c2_multi.result.dual_conflict is True and sel_c2_multi.result.adm_conflict is True
    assert [r.orf_id for r in sel_c2_multi.emitted] == ["dn_gtg", "dn_ttg"]
    summary_c2 = altorf.summarize_selections("genome", [sel_c2_multi])
    assert summary_c2.unique_loci_count == 1
    assert summary_c2.proteoform_count == 2
    assert summary_c2.dual_start_conflict_loci == 1

    # 5. Case 3 dual-start conflict (METH-09): upstream standard peptide + downstream GTG initiator-M
    p_up_std = PeptideHit("MAAAVKK", ["MAAAVKK"], 1, True, 0.005, 0.01)
    # 5a. prefer_full_cds_flag (provisional default)
    sel_full = altorf.select_locus_proteoforms(
        "chr1:+:49", [c_atg, c_gtg], [p_up_std, p_init_gtg], dual_start_policy="prefer_full_cds_flag"
    )
    assert sel_full.primary is not None and sel_full.primary.orf_id == "up_atg"
    assert [r.orf_id for r in sel_full.emitted] == ["up_atg"]
    assert [r.orf_id for r in sel_full.aux] == ["dn_gtg"]
    assert sel_full.result.dual_conflict is True

    # 5b. prefer_highest_evidence (p_init_gtg has better q-value 0.0005 < 0.005)
    sel_ev = altorf.select_locus_proteoforms(
        "chr1:+:49", [c_atg, c_gtg], [p_up_std, p_init_gtg], dual_start_policy="prefer_highest_evidence"
    )
    assert sel_ev.primary is not None and sel_ev.primary.orf_id == "dn_gtg"
    assert [r.orf_id for r in sel_ev.emitted] == ["dn_gtg"]
    assert [r.orf_id for r in sel_ev.aux] == ["up_atg"]

    # 5c. emit_both_proteoforms end-to-end through AltCodons -> ExtendedInformation + conflict TSVs
    seq = "CCC" + "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA"
    df_dual = [
        {
            "SpecFile": "run1.mzML", "ScanNum": 10,
            "Protein": "gORF_chr1_1_16-48_forward", "Genome Coordinates": "16-48",
            "ORF Sequence": "MKKKKKKKKKK", "Peptide": "-.MKKKKKKKKKK.K",
            "q-value": 0.0005, "posterior_error_prob": 0.001,
        },
        {
            "SpecFile": "run1.mzML", "ScanNum": 11,
            "Protein": "gORF_chr1_1_16-48_forward", "Genome Coordinates": "16-48",
            "ORF Sequence": "MKKKKKKKKKK", "Peptide": "-.MAAAVKK.K",
            "q-value": 0.005, "posterior_error_prob": 0.01,
        },
    ]
    ac_both = _make_altcodons_from_seq(tmp_path, seq, df_dual)
    ac_both.extend_orfs()
    diag_dir = tmp_path / "diag_both"
    ac_both.select_start_codons(dual_start_policy="emit_both_proteoforms", diagnostics_dir=diag_dir)
    assert (diag_dir / "dual_start_conflicts.tsv").is_file()
    assert ac_both.summary_record.unique_loci_count == 1
    assert ac_both.summary_record.proteoform_count == 2
    ext = ExtendedInformation(alternatives=ac_both.alternatives, results=ac_both.df)
    ext.extract_spectra()
    assert len(ext.results) == 2
    assert len(set(ext.results["Extended ORF"])) == 2
    assert ext.results["dual_start_conflict"].all()
    assert ext.results["peptide_admissibility_conflict"].all()
    assert ext.excluded_unmatched_psm_rows == 0
    # Strict per-proteoform peptide routing: each PSM appears ONLY under the proteoform containing it
    scan10 = ext.results[ext.results["ScanNum"] == 10]
    scan11 = ext.results[ext.results["ScanNum"] == 11]
    assert len(scan10) == 1 and scan10["aa_seq"].iloc[0] == "MKKKKKKKKKK"
    assert int(scan10["genome_start"].iloc[0]) == 16 and int(scan10["genome_end"].iloc[0]) == 48
    assert len(scan11) == 1 and scan11["aa_seq"].iloc[0] == "MAAAVKKKKKKKKKK"
    assert int(scan11["genome_start"].iloc[0]) == 4 and int(scan11["genome_end"].iloc[0]) == 48
    for _, r in ext.results.iterrows():
        assert r["orf_id"] == r["Extended ORF"]
        assert r["aa_seq"] == r["Extended Sequence"]
        assert r["Fixed Peptides"] in r["aa_seq"]

    # 6. Zero-match quarantine (METH-09): locus with unmatched peptide quarantined, never guessed
    df_unmatched = [{
        "SpecFile": "run1.mzML", "ScanNum": 99,
        "Protein": "gORF_chr1_1_16-48_forward", "Genome Coordinates": "16-48",
        "ORF Sequence": "MKKKKKKKKKK", "Peptide": "ZZZZZZZ",
        "q-value": 0.001, "posterior_error_prob": 0.001,
    }]
    ac_q = _make_altcodons_from_seq(tmp_path / "qtest", seq, df_unmatched) if (tmp_path / "qtest").mkdir() or True else None
    ac_q.extend_orfs()
    q_diag = tmp_path / "qtest" / "diag"
    ac_q.select_start_codons(diagnostics_dir=q_diag)
    assert len(ac_q.alternatives) == 0
    assert "chr1:+:48" in ac_q.quarantined_loci
    assert (q_diag / "quarantined_unmatched_loci.tsv").is_file()
    assert (q_diag / "unmatched_locus_peptides.tsv").is_file()

    # 7. Surviving locus with one matched peptide + one unmatched peptide:
    #    exclude unmatched PSM row from emitted output and log it in diagnostics
    mixed_dir = tmp_path / "mixed_unmatched"
    mixed_dir.mkdir()
    df_mixed = [
        {
            "SpecFile": "run1.mzML", "ScanNum": 201,
            "Protein": "gORF_chr1_1_16-48_forward", "Genome Coordinates": "16-48",
            "ORF Sequence": "MKKKKKKKKKK", "Peptide": "-.KKKKKKKKKK.K",
            "q-value": 0.001, "posterior_error_prob": 0.001,
        },
        {
            "SpecFile": "run1.mzML", "ScanNum": 202,
            "Protein": "gORF_chr1_1_16-48_forward", "Genome Coordinates": "16-48",
            "ORF Sequence": "MKKKKKKKKKK", "Peptide": "ZZZZZZZ",
            "q-value": 0.001, "posterior_error_prob": 0.001,
        },
    ]
    ac_mix = _make_altcodons_from_seq(mixed_dir, seq, df_mixed)
    ac_mix.extend_orfs()
    mix_diag = mixed_dir / "diag"
    ac_mix.select_start_codons(diagnostics_dir=mix_diag)
    assert len(ac_mix.alternatives) == 1
    assert "chr1:+:48" not in ac_mix.quarantined_loci
    unmatched_tsv = pd.read_csv(mix_diag / "unmatched_locus_peptides.tsv", sep="\t")
    assert "ZZZZZZZ" in set(unmatched_tsv["peptide_unmod"])

    ext_mix = ExtendedInformation(alternatives=ac_mix.alternatives, results=ac_mix.df)
    ext_mix.extract_spectra()
    assert ext_mix.excluded_unmatched_psm_rows == 1
    assert len(ext_mix.results) == 1
    assert int(ext_mix.results["ScanNum"].iloc[0]) == 201
    assert ext_mix.results["Fixed Peptides"].iloc[0] in ext_mix.results["aa_seq"].iloc[0]
    assert int(ext_mix.results["genome_start"].iloc[0]) == 4
    assert int(ext_mix.results["genome_end"].iloc[0]) == 48
    assert bool(ext_mix.results["dual_start_conflict"].iloc[0]) is False
    assert bool(ext_mix.results["peptide_admissibility_conflict"].iloc[0]) is False


@pytest.mark.unit
def test_no_duplicate_alternatives(tmp_path: pathlib.Path):
    """BUG-09B: sort_by_shine() must preserve exact collection cardinality without duplicating ORFs."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    o1 = ORF(name="atg_orf", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    o1.freeEnergy = -4.0
    o2 = ORF(name="gtg_orf", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="GTG")
    o2.freeEnergy = -6.0
    ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([o1, o2])}
    ac.sort_by_shine()
    assert len(ac.alternatives["chr1:+:39"].orfs) == 2


@pytest.mark.unit
def test_no_rrna_graceful(tmp_path: pathlib.Path):
    """BUG-09C: Omitting optional --rrna leaves freeEnergy=None; sort_by_shine must not raise TypeError."""
    ac = _make_altcodons_from_seq(tmp_path, "ATG" + "AAA" * 12 + "TAA", [{
        "Protein": "gORF__1_1-39_forward",
        "Genome Coordinates": "1-39",
        "ORF Sequence": "MKKKKKKKKKKKK",
        "Fixed Peptides": "KKKKKKKKKK",
    }])
    o1 = ORF(name="atg_orf", start=1, end=39, strand="forward", seq="MKKKKKKKKKKKK", start_codon="ATG")
    o2 = ORF(name="gtg_orf", start=10, end=39, strand="forward", seq="MKKKKKKKKK", start_codon="GTG")
    ac.alternatives = {"chr1:+:39": ORFCollection().add_orfs([o1, o2])}
    ac.sort_by_shine()
    assert len(ac.alternatives["chr1:+:39"].orfs) == 2


@pytest.mark.unit
def test_gtg_to_atg_and_immutable_peps(tmp_path: pathlib.Path):
    """BUG-09D: ORF.filter_peptides must remove ALL non-matching peptides (no skipped
    adjacent entries), and extending GTG -> upstream ATG must not mutate the GTG ORF's MSPeptides."""
    # 1. Direct mutation-during-iteration check
    orf = ORF(name="o1", start=1, end=12, strand="forward", seq="MAAA", ms_peptides=["BAD1", "BAD2", "MAAA"])
    orf.filter_peptides()
    assert orf.MSPeptides == ["MAAA"], f"Adjacent bad peptide survived mutation loop: {orf.MSPeptides}"

    # 2. Shallow list aliasing check across GTG -> upstream ATG extension
    seq = "CCC" + "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA"
    # GTG starts at 16, ends at 48 -> MKKKKKKKKKK; upstream ATG at 4..48 -> MAAAVKKKKKKKKKK
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_16-48_forward",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "MKKKKKKKKKK",
        "Fixed Peptides": "MKKKKKKKKKK",
    }])
    ac.extend_orfs()
    ac.sort_by_peptides()
    locus = ac.alternatives["chr1:+:48"].orfs
    gtg_candidates = [o for o in locus if o.start == 16]
    atg_candidates = [o for o in locus if o.start == 4]
    assert gtg_candidates and "MKKKKKKKKKK" in gtg_candidates[0].MSPeptides
    assert atg_candidates and atg_candidates[0].MSPeptides == []
    assert gtg_candidates[0].MSPeptides is not atg_candidates[0].MSPeptides


@pytest.mark.unit
def test_extension_maxsize_and_anno(tmp_path: pathlib.Path):
    """BUG-10A: extend_orfs() must respect --maxsize (e.g. 60 nt) and skip extensions
    whose protein sequence matches an annotated proteome entry."""
    # Upstream ATG at pos 1..90 (90 nt > maxsize=60), original ORF at pos 46..90 (45 nt)
    seq = "ATG" + "GCT" * 14 + "ATG" + "AAA" * 14 + "TAA"
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_46-90_forward",
        "Genome Coordinates": "46-90",
        "ORF Sequence": "M" + "K" * 14,
        "Fixed Peptides": "K" * 10,
    }], maxsize=60)
    ac.extend_orfs()
    for orf in ac.alternatives["chr1:+:90"].orfs:
        assert (orf.end - orf.start + 1) <= 60, f"Extended ORF exceeded maxsize=60: {orf.start}-{orf.end}"

    # Verify _ANNO proteome sequence rejection during extension
    seq2 = "CCC" + "ATG" + "GCT" * 3 + "ATG" + "AAA" * 10 + "TAA"
    fa2 = tmp_path / "g2.fasta"
    fa2.write_text(f">chr1\n{seq2}\n")
    tsv2 = tmp_path / "r2.tsv"
    pd.DataFrame([{
        "Protein": "gORF_chr1_1_16-48_forward",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "M" + "K" * 10,
        "Fixed Peptides": "K" * 8,
    }]).to_csv(tsv2, sep="\t", index=False)
    anno_fa = tmp_path / "anno.fasta"
    anno_fa.write_text(">P1_ANNO\nMAAAMKKKKKKKKKK\n")
    ac2 = AltCodons(
        file=str(tsv2), genome=str(fa2), starts=["ATG"], stops=["TAA"], maxsize=300, proteome=str(anno_fa)
    )
    ac2.extend_orfs()
    assert [o.start for o in ac2.alternatives["chr1:+:48"].orfs] == [16]


@pytest.mark.unit
def test_extended_preserves_lineage(tmp_path: pathlib.Path):
    """BUG-10B: Extended ORF names must preserve parent contig/transcript/ORF lineage."""
    seq = "CCC" + "ATG" + "GCT" * 3 + "ATG" + "AAA" * 10 + "TAA"
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF_contig1_42_16-48_forward",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "M" + "K" * 10,
        "Fixed Peptides": "K" * 8,
    }])
    ac.extend_orfs()
    ext = [o for o in ac.alternatives["chr1:+:48"].orfs if "extended" in o.name]
    assert ext, "No extended ORF produced"
    assert "contig1" in ext[0].name and "42" in ext[0].name, f"Lineage stripped from extended name: {ext[0].name}"
    assert ext[0].parent_orf_id == "gORF_contig1_42_16-48_forward"


@pytest.mark.unit
def test_forward_pos_1_to_3(tmp_path: pathlib.Path):
    """BUG-10C: Forward extend_orfs() must detect an upstream leaderless start codon at pos 1..3."""
    seq = "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA"  # ATG at 1..45, GTG at 13..45
    ac = _make_altcodons_from_seq(tmp_path, seq, [{
        "Protein": "gORF__1_13-45_forward",
        "Genome Coordinates": "13-45",
        "ORF Sequence": "M" + "K" * 10,
        "Fixed Peptides": "K" * 8,
    }])
    ac.extend_orfs()
    starts_found = [o.start for o in ac.alternatives["chr1:+:45"].orfs]
    assert 1 in starts_found, f"Missed upstream start at 1-based pos 1..3; found starts: {starts_found}"


@pytest.mark.unit
def test_reverse_boundary_terminates(tmp_path: pathlib.Path):
    """BUG-10D: Reverse-strand extend_orfs loop must check upper contig length bound
    so an ORF with no upstream in-frame stop before contig end terminates cleanly."""
    src_code = inspect.getsource(AltCodons.extend_orfs)
    assert "while extend:" not in src_code, "Unbounded `while extend:` loop still present in extend_orfs"

    # Reverse ORF with no upstream in-frame stop before end of contig:
    # Coding strand 5'->3': ATG + GCT*2 + GTG + AAA*8 (revcomp ends right at contig end)
    rev_coding = "ATG" + "GCT" * 2 + "GTG" + "AAA" * 8
    comp = str.maketrans("ATGC", "TACG")
    contig = rev_coding.translate(comp)[::-1]  # length 36, revcomp of pos 1..27 is GTG+AAA*8, pos 1..36 is ATG+...
    ac = _make_altcodons_from_seq(tmp_path, contig, [{
        "Protein": "gORF_chr1_1_27-1_reverse",
        "Genome Coordinates": "1-27",
        "ORF Sequence": "M" + "K" * 8,
        "Fixed Peptides": "K" * 6,
    }])
    ac.extend_orfs()
    starts_found = [o.start for o in ac.alternatives["chr1:-:1"].orfs]
    assert 27 in starts_found and 36 in starts_found


@pytest.mark.unit
def test_locus_key_contig_strand(tmp_path: pathlib.Path):
    """BUG-10E: Opposite-strand ORFs and multi-contig ORFs sharing a stop coordinate
    must NOT collapse into one locus group."""
    seq = "ATG" + "AAA" * 10 + "TAA" + "GGG" * 20
    fa = tmp_path / "multi.fasta"
    fa.write_text(f">chr1\n{seq}\n>plasmid1\n{seq}\n")
    tsv = tmp_path / "results_02.tsv"
    pd.DataFrame([
        {
            "Protein": "gORF_chr1_1_1-33_forward",
            "Genome Coordinates": "1-33",
            "ORF Sequence": "M" + "K" * 10,
            "Fixed Peptides": "K" * 8,
        },
        {
            "Protein": "gORF_chr1_2_66-33_reverse",
            "Genome Coordinates": "33-66",
            "ORF Sequence": "M" + "P" * 10,
            "Fixed Peptides": "P" * 8,
        },
        {
            "Protein": "gORF_plasmid1_3_1-33_forward",
            "Genome Coordinates": "1-33",
            "ORF Sequence": "M" + "K" * 10,
            "Fixed Peptides": "K" * 8,
        },
    ]).to_csv(tsv, sep="\t", index=False)
    ac = AltCodons(file=str(tsv), genome=str(fa), starts=["ATG"], stops=["TAA"], maxsize=300)
    assert len(ac.alternatives) == 3, f"Loci merged unexpectedly: {list(ac.alternatives.keys())}"
    assert set(ac.alternatives.keys()) == {"chr1:+:33", "chr1:-:33", "plasmid1:+:33"}
