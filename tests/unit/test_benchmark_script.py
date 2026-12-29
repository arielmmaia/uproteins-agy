"""Phase 0 hygiene & live-computation verification tests for the Mtb benchmark script."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCHMARK_SCRIPT = REPO_ROOT / "scripts" / "benchmark_mtb_fixture.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_mtb_fixture", BENCHMARK_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_fixture_commit(git_rev: str = "cebff8a~1") -> bool:
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{git_rev}^{{commit}}"],
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode == 0


@pytest.mark.unit
def test_tdc_parse_source_mzml_from_specid():
    """Per-scan TDC join key must pair target & decoy by (source mzML run, ScanNr)."""
    bm = _load_benchmark_module()
    t_spec = "runA_2020_SII_1234_1_1234_2_1"
    d_spec = "decoy_runA_2020_SII_1234_1_1234_2_1"
    other_run = "runB_2020_SII_1234_1_1234_2_1"

    assert bm.parse_source_mzml_from_specid(t_spec) == "runA_2020"
    assert bm.parse_source_mzml_from_specid(d_spec) == "runA_2020"
    assert bm.parse_source_mzml_from_specid(other_run) == "runB_2020"
    assert (bm.parse_source_mzml_from_specid(t_spec), 1234) == (
        bm.parse_source_mzml_from_specid(d_spec),
        1234,
    )
    assert (bm.parse_source_mzml_from_specid(t_spec), 1234) != (
        bm.parse_source_mzml_from_specid(other_run),
        1234,
    )


@pytest.mark.unit
def test_quarantined_legacy_results_import():
    """Quarantined legacy.src.results_new_approach must remain importable for legacy testing mode."""
    from legacy.src import results_new_approach as legacy_pms

    assert hasattr(legacy_pms, "Results")
    modes_src = (REPO_ROOT / "src" / "testing" / "modes.py").read_text()
    assert "from legacy.src import results_new_approach" in modes_src
    assert "from src import results_new_approach" not in modes_src


@pytest.mark.unit
def test_all_unit_xfails_reference_ticket_ids():
    """Every xfail marker in tests/unit/ must be strict and cite an explicit ticket ID."""
    ticket_re = re.compile(r"\b(?:BUG|METH|CLN)-\d+[A-Za-z0-9]*\b")
    unit_dir = REPO_ROOT / "tests" / "unit"
    violations: list[str] = []

    for test_file in sorted(unit_dir.glob("test_*.py")):
        tree = ast.parse(test_file.read_text(), filename=str(test_file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_xfail = (
                isinstance(func, ast.Attribute)
                and func.attr == "xfail"
            )
            if not is_xfail:
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            strict_node = kw.get("strict")
            reason_node = kw.get("reason")
            is_strict = isinstance(strict_node, ast.Constant) and strict_node.value is True
            reason_val = (
                reason_node.value
                if isinstance(reason_node, ast.Constant) and isinstance(reason_node.value, str)
                else ""
            )
            if not is_strict:
                violations.append(f"{test_file.name}:{node.lineno}: xfail missing strict=True")
            if not ticket_re.search(reason_val):
                violations.append(
                    f"{test_file.name}:{node.lineno}: xfail reason missing ticket ID ({reason_val!r})"
                )

    assert not violations, "Unexplained or non-strict xfails found:\n" + "\n".join(violations)


@pytest.mark.unit
def test_benchmark_computes_live_mtb_metrics():
    """Verify scripts/benchmark_mtb_fixture.py computes exact live metrics from cebff8a~1."""
    if not _has_fixture_commit("cebff8a~1"):
        pytest.skip("Historical fixture commit cebff8a~1 is not available in this git clone")

    bm = _load_benchmark_module()
    loader = bm.FixtureLoader(git_rev="cebff8a~1", fixture_dir=None)
    report = bm.run_benchmark(loader, run_ml=True)

    # Contaminants library
    cl = report["contaminants_library"]
    assert cl == {
        "total": 242,
        "forward": 121,
        "reverse": 121,
        "forward_headers_with_BXZ": 67,
        "forward_sequences_with_BXZ": 4,
    }

    # Historical DB asymmetry
    db = report["historical_transcriptome_db"]
    assert db["target"] == {
        "total": 81279,
        "novel": 81154,
        "anno": 125,
        "contam": 0,
        "empty_sequences": 1,
    }
    assert db["decoy"] == {
        "total": 81520,
        "novel": 81154,
        "anno": 124,
        "contam": 242,
        "empty_sequences": 0,
    }

    # pin_1 top-100 under BOTH explicit ranking criteria
    p1 = report["pin_1"]
    assert p1["distinct_source_mzml_files"] == 9
    assert p1["tdc_unique_scan_pairs_no_contaminants"] == 56799
    assert p1["mixed_anno_and_novel_rows_total"] == 107
    assert p1["decoy_rows_without_decoy_prefix"] == 2490
    assert p1["max_genuine_decoy_RawScore"] == 115.0
    assert p1["max_genuine_decoy_lnEValue"] == pytest.approx(14.391, abs=1e-4)

    top_raw = p1["top100_by_RawScore"]
    assert top_raw["ranking_criterion"] == "(-RawScore, -lnEValue, SpecId)"
    assert top_raw["forward_contaminants"] == 93
    assert top_raw["reverse_contaminants_only"] == 4
    assert top_raw["total_contaminants"] == 97
    assert top_raw["genuine_decoy_prefix"] == 3
    assert top_raw["RawScore_min"] == 104.0
    assert top_raw["RawScore_max"] == 257.0

    top_lne = p1["top100_by_lnEValue"]
    assert top_lne["ranking_criterion"] == "(-lnEValue, -RawScore, SpecId)"
    assert top_lne["forward_contaminants"] == 100
    assert top_lne["reverse_contaminants_only"] == 0
    assert top_lne["total_contaminants"] == 100
    assert top_lne["genuine_decoy_prefix"] == 0
    assert top_lne["lnEValue_max"] == pytest.approx(42.8213, abs=1e-4)

    # Exact (source_mzml, ScanNr) TDC and separate-search proxy checks
    tdc = p1["fdr_clean_tdc_lnEValue"]
    assert tdc["lnEValue_cutoff"] == pytest.approx(4.669, abs=1e-3)
    assert tdc["global_T"] == 22389
    assert tdc["global_D"] == 223
    assert tdc["novel_mixed_anno_rows_excluded"] == 60
    assert tdc["novel_T"] == 189
    assert tdc["novel_D"] == 127
    assert tdc["novel_fdr_numerator"] == 127
    assert tdc["novel_fdr_denominator_T"] == 189
    assert tdc["novel_fdr_denominator_T_plus_D"] == 316

    sep = p1["fdr_clean_separate_lnEValue"]
    assert sep["global_T"] == 21175
    assert sep["global_D"] == 211
    assert sep["novel_mixed_anno_rows_excluded"] == 57
    assert sep["novel_T"] == 79
    assert sep["novel_D"] == 78

    # SpectralForest code & model agreement (both 17 features) + batch-scaling swing
    sf = report["spectral_forest_baseline"]
    assert sf["n_features_in"] == 17
    assert sf["code_selected_feature_count"] == 17
    assert sf["code_and_model_feature_count_match"] is True
    assert sf["after_capital_Decoy_filter_rows"] == 113346
    assert sf["phase3_cleaned_target_rows"] == 56666
    assert sf["phase3_remaining_decoy_labels"] == 0
    assert sf["phase3_remaining_decoy_proteins"] == 0
    assert sf["batch_1_positives_in_first_1"] == 0
    assert sf["batch_100_positives_in_first_100"] == 7
    assert sf["batch_2000_positives_in_first_100"] == 3

    # Live METH-09 start-priority & dual-start policy comparison on Mtb genome & transcriptome
    m09_root = report["meth09_policy_comparison"]
    assert any("Turner-99" in c and "Free2Bind" in c for c in m09_root["caveats"])
    assert any("single-sample assembly" in c for c in m09_root["caveats"])
    m09 = m09_root["subsets"]

    g = m09["genome"]
    assert g["evaluated_rows"] == 14787
    assert g["input_loci_total"] == 5626
    g_pub = g["start_priority_comparison"]["published_atg_len_only"]
    g_prop = g["start_priority_comparison"]["proposed_atg_rbs_len"]
    g_rbs = g["start_priority_comparison"]["rbs_overrides_atg"]
    assert g_pub["unique_loci_count"] == 5626
    assert g_pub["quarantined_loci"] == 0
    assert g_pub["dual_start_conflict_loci"] == 209
    assert g_pub["excluded_unmatched_psm_rows"] == 0
    assert g_pub["non_conflict_psm_missing_fixed_pep_exact"] == 0
    assert g_pub["non_conflict_psm_missing_fixed_pep_non_nterm"] == 0
    assert g_prop["loci_differing_from_published_atg_len_only"] == 526
    assert g_rbs["loci_differing_from_published_atg_len_only"] == 1171
    assert g["dual_start_policy_comparison"]["emit_both_proteoforms"]["proteoform_count"] == 5858
    assert g["dual_start_policy_comparison"]["emit_both_proteoforms"]["psm_missing_fixed_pep_exact"] == 0
    assert g["dual_start_policy_comparison"]["emit_both_proteoforms"]["excluded_unmatched_psm_rows"] == 0
    assert g["dual_start_policy_comparison"]["prefer_full_cds_flag"]["proteoform_count"] == 5626

    t = m09["transcriptome"]
    assert t["evaluated_rows"] == 6684
    t_pub = t["start_priority_comparison"]["published_atg_len_only"]
    assert t_pub["unique_loci_count"] == 1704
    assert t_pub["quarantined_loci"] == 432
    assert t_pub["excluded_unmatched_psm_rows"] == 5
    assert t_pub["non_conflict_psm_missing_fixed_pep_exact"] == 0
    assert t_pub["non_conflict_psm_missing_fixed_pep_non_nterm"] == 0
    assert t["dual_start_policy_comparison"]["emit_both_proteoforms"]["proteoform_count"] == 1753
    assert t["dual_start_policy_comparison"]["emit_both_proteoforms"]["psm_missing_fixed_pep_exact"] == 0
    assert t["dual_start_policy_comparison"]["emit_both_proteoforms"]["excluded_unmatched_psm_rows"] == 5
