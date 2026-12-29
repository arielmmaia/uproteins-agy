# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for Spectrum Forest validation, PreFiltering, FeatureFishing, and ResultsSummarizer.

Tickets covered: BUG-04A, BUG-04B, BUG-04C, BUG-05, BUG-06, BUG-20A, BUG-20B1, BUG-20B2, METH-04.
"""

from __future__ import annotations

import inspect
import json
import pathlib
import pickle
import warnings
from argparse import Namespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.forest.miner import SpectrumMiner
from src.forest.predictor import SpectralForest
from src.forest.preforest import FeatureFishing, PreFiltering
from src.model import (
    CANONICAL_17_FEATURES,
    ModelManifestError,
    load_default_manifest,
    sha256_file,
    verify_model_artifact,
)
from src.pipelines.validate import ValidatePipeline
from src.postprocess.results_summarizer import ResultsSummarizer
from src.schema import ORFCatalog, ORFRecord
from tests.fixtures.synthetic import SYNTHETIC_STRINGTIE_GTF, make_synthetic_pin_tsv

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_PKL = REPO_ROOT / "src" / "model" / "model.pkl"
FEAT_COLS = list(CANONICAL_17_FEATURES)


def _write_feature_table(path: pathlib.Path, rows: list[dict]) -> pathlib.Path:
    full = []
    for idx, r in enumerate(rows):
        base = {
            "SpecId": f"run{idx}_SII_{idx + 1}_1_{idx + 1}_2_1",
            "Label": 1,
            "ScanNr": idx + 1,
            "Peptide": "R.MAAAAK.R",
            "Proteins": f"gORF_{idx + 1}",
        }
        base.update(r)
        full.append(base)
    pd.DataFrame(full).to_csv(path, sep="\t", index=False)
    return path


def _build_synthetic_manifest_model(
    model_dir: pathlib.Path,
    scaling_mode: str,
    model_filename: str,
    manifest_filename: str,
) -> pathlib.Path:
    """Train a tiny deterministic classifier (pipeline_minmax or unscaled_raw) with a verified manifest."""
    rng = np.random.default_rng(42)
    x_pos = rng.uniform(55.0, 95.0, size=(60, 17))
    x_neg = rng.uniform(0.0, 35.0, size=(60, 17))
    x_train = np.vstack([x_pos, x_neg])
    y_train = np.array([1] * 60 + [0] * 60)

    if scaling_mode == "pipeline_minmax":
        clf = Pipeline([
            ("scaler", MinMaxScaler()),
            ("rf", RandomForestClassifier(n_estimators=20, random_state=42)),
        ])
    elif scaling_mode == "unscaled_raw":
        clf = RandomForestClassifier(n_estimators=20, random_state=42)
    else:
        raise ValueError(scaling_mode)
    clf.fit(x_train, y_train)

    model_dir.mkdir(parents=True, exist_ok=True)
    m_path = model_dir / model_filename
    m_path.write_bytes(pickle.dumps(clf))

    manifest = {
        "schema_version": "2.0.0",
        "model_file": model_filename,
        "model_sha256": sha256_file(m_path),
        "sklearn_version": "1.2.1",
        "scaling_mode": scaling_mode,
        "feature_names": FEAT_COLS,
        "training_dataset_provenance": "Synthetic unit test dataset",
        "instrument_domain": "Synthetic Orbitrap DDA",
    }
    man_path = model_dir / manifest_filename
    man_path.write_text(json.dumps(manifest, indent=2))
    return man_path


@pytest.mark.unit
def test_batch_invariance(tmp_path: pathlib.Path):
    """BUG-04A: Under manifest-driven pipeline_minmax and unscaled_raw modes, SpectralForest
    never refits a scaler at inference — the same high-confidence spectrum receives an identical
    prediction whether scored alone (1-row batch), in an anchored batch, or with an outlier row."""
    target_row = {c: 80.0 for c in FEAT_COLS}
    anchor_lo = {c: 0.0 for c in FEAT_COLS}
    anchor_hi = {c: 100.0 for c in FEAT_COLS}
    outlier_row = {c: 10000.0 for c in FEAT_COLS}

    p_anchored = _write_feature_table(tmp_path / "anchored.tsv", [target_row, anchor_lo, anchor_hi])
    p_single = _write_feature_table(tmp_path / "single.tsv", [target_row])
    p_outlier = _write_feature_table(tmp_path / "outlier.tsv", [target_row, anchor_lo, outlier_row])

    for mode in ("pipeline_minmax", "unscaled_raw"):
        man_path = _build_synthetic_manifest_model(
            tmp_path / f"m_{mode}",
            scaling_mode=mode,
            model_filename=f"{mode}.pkl",
            manifest_filename="model_manifest.json",
        )
        pred_anchored = int(SpectralForest(results=p_anchored, manifest_path=man_path).predict()[0])
        pred_single = int(SpectralForest(results=p_single, manifest_path=man_path).predict()[0])
        pred_outlier = int(SpectralForest(results=p_outlier, manifest_path=man_path).predict()[0])
        assert pred_anchored == 1
        assert pred_anchored == pred_single == pred_outlier


@pytest.mark.unit
def test_legacy_model_warns_deprecated_and_preserves_unit_scale(tmp_path: pathlib.Path):
    """METH-04 / Contract 4: Shipped legacy model.pkl must emit a loud deprecation warning,
    declare legacy_uncalibrated_deprecated, and preserve [0, 1] scaling rather than feeding raw
    values into [0, 1] split thresholds."""
    pin_path = make_synthetic_pin_tsv(tmp_path / "pin.tsv")
    with pytest.warns(UserWarning, match="legacy_uncalibrated_deprecated"):
        sf = SpectralForest(results=pin_path)
    assert sf.scaling_mode == "legacy_uncalibrated_deprecated"
    assert sf.is_deprecated is True
    assert sf.x.shape == (2, 17)
    assert float(np.min(sf.x)) >= 0.0 - 1e-12
    assert float(np.max(sf.x)) <= 1.0 + 1e-12
    preds = sf.predict()
    assert len(preds) == 2
    assert {int(v) for v in preds}.issubset({0, 1})

    # All-decoy input must return empty predictions cleanly without crashing
    decoy_only = tmp_path / "decoy_only.tsv"
    raw_pin = pd.read_csv(pin_path, sep="\t")
    raw_pin[raw_pin["Label"] == -1].to_csv(decoy_only, sep="\t", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf_empty = SpectralForest(results=decoy_only)
        empty_preds = sf_empty.predict()
    assert len(empty_preds) == 0
    assert sf_empty.df.empty


@pytest.mark.unit
def test_spectral_forest_drops_decoys(tmp_path: pathlib.Path):
    """BUG-04B + Contract 4: SpectralForest must exclude all Label == -1 / lowercase decoy_ rows
    and fail loudly if duplicate target rows exist for the same (source_run, ScanNr)."""
    pin_path = make_synthetic_pin_tsv(tmp_path / "pin.tsv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = SpectralForest(str(MODEL_PKL), str(pin_path))
    assert len(sf.df) == 2
    assert (sf.df["Label"] == 1).all(), "Decoy rows (Label == -1) leaked into SpectralForest input"
    assert not sf.df["Proteins"].astype(str).str.lower().str.contains("decoy_").any()

    # Duplicate target spectrum assertion (Contract 4: strictly 1 target row per spectrum)
    dup_df = pd.read_csv(pin_path, sep="\t")
    target_row = dup_df[dup_df["Label"] == 1].iloc[[0]]
    dup_path = tmp_path / "dup_targets.tsv"
    pd.concat([dup_df, target_row], ignore_index=True).to_csv(dup_path, sep="\t", index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="duplicate target feature row"):
            SpectralForest(str(MODEL_PKL), str(dup_path))


@pytest.mark.unit
def test_model_manifest_schema(tmp_path: pathlib.Path):
    """BUG-04C / Contract 4: src.model must be an importable package containing
    model_manifest.json resolvable via importlib.resources with verified SHA-256,
    17 ordered feature_names, paper 19-vs-17 note, and fail-loud startup checks."""
    import importlib.resources as rsrc

    import src.model  # noqa: F401

    manifest_res = rsrc.files("src.model").joinpath("model_manifest.json")
    assert manifest_res.is_file(), "model_manifest.json missing from src.model package"

    manifest, manifest_sha, model_path = load_default_manifest()
    assert len(manifest_sha) == 64
    assert model_path.is_file()
    assert manifest["feature_names"] == FEAT_COLS
    assert len(manifest["feature_names"]) == 17
    assert "19" in manifest["paper_feature_count_note"]
    assert manifest["scaling_mode"] == "legacy_uncalibrated_deprecated"
    assert verify_model_artifact(manifest, model_path) == manifest["model_sha256"]

    # 1. Tampered SHA-256 must fail loudly
    bad_dir = tmp_path / "bad_sha"
    bad_man = _build_synthetic_manifest_model(bad_dir, "unscaled_raw", "m.pkl", "model_manifest.json")
    data = json.loads(bad_man.read_text())
    data["model_sha256"] = "0" * 64
    bad_man.write_text(json.dumps(data))
    pin_path = make_synthetic_pin_tsv(tmp_path / "pin.tsv")
    with pytest.raises(ModelManifestError, match="SHA-256 mismatch"):
        SpectralForest(results=pin_path, manifest_path=bad_man)

    # 2. Missing required feature column must fail loudly
    good_man = _build_synthetic_manifest_model(
        tmp_path / "good_raw", "unscaled_raw", "m.pkl", "model_manifest.json"
    )
    broken_pin = tmp_path / "missing_col.tsv"
    pd.read_csv(pin_path, sep="\t").drop(columns=["sqMeanErrorTop7"]).to_csv(
        broken_pin, sep="\t", index=False
    )
    with pytest.raises(ModelManifestError, match="missing required manifest column"):
        SpectralForest(results=broken_pin, manifest_path=good_man)

    # 3. pipeline_minmax paired with a bare unscaled RandomForestClassifier must fail loudly
    bare_dir = tmp_path / "bare_mismatch"
    bare_man = _build_synthetic_manifest_model(bare_dir, "unscaled_raw", "bare.pkl", "model_manifest.json")
    bare_data = json.loads(bare_man.read_text())
    bare_data["scaling_mode"] = "pipeline_minmax"
    bare_man.write_text(json.dumps(bare_data))
    with pytest.raises(ModelManifestError, match="pipeline_minmax"):
        SpectralForest(results=pin_path, manifest_path=bare_man)


@pytest.mark.unit
def test_prefiltering_dir_and_exact(tmp_path: pathlib.Path):
    """BUG-05: PreFiltering must read from for_predicting/, drop decoys, and use exact protein IDs
    (no regex str.contains wildcards or decoy substring matches)."""
    val_src = inspect.getsource(ValidatePipeline._filter_pin)
    pf_src = inspect.getsource(PreFiltering.filter_pin_files)
    assert "for_predicting" in val_src.split("PreFiltering(")[1].split(")")[0]
    assert ".str.contains(" not in pf_src

    for_pred = tmp_path / "for_predicting"
    for_pred.mkdir()
    filtered_out = for_pred / "filtered"

    # Build a fixed PIN with regex-wildcard trap ('.') and decoy substring trap
    pin_rows = [
        {"SpecId": "s1_SII_1_1_1_2_1", "Label": 1, "ScanNr": 1, "ExpMass": 500.0, "Proteins": "tORF_1.2"},
        {"SpecId": "s1_SII_2_1_2_2_1", "Label": 1, "ScanNr": 2, "ExpMass": 500.0, "Proteins": "tORF_1X2"},
        {"SpecId": "decoy_s1_SII_1_1_1_2_1", "Label": -1, "ScanNr": 1, "ExpMass": 500.0, "Proteins": "decoy_tORF_1.2"},
        {"SpecId": "s1_SII_3_1_3_2_1", "Label": 1, "ScanNr": 3, "ExpMass": 500.0, "Proteins": "gORF_000001"},
    ]
    pd.DataFrame(pin_rows).to_csv(for_pred / "fixed_sample_pin.txt", sep="\t", index=False)

    res04 = tmp_path / "results_04.tsv"
    pd.DataFrame([
        {"Protein": "tORF_1.2(pre=R,post=K)", "orf_id": "tORF_1.2", "parent_orf_id": None},
        {"Protein": "gORF_000001(pre=R,post=K)", "orf_id": "gORF_000001_extended_4-48_forward", "parent_orf_id": "gORF_000001"},
    ]).to_csv(res04, sep="\t", index=False)

    pf = PreFiltering(pin_folder=str(for_pred), results_04=str(res04))
    pf.filter_proteins()
    written = pf.filter_pin_files(str(filtered_out))
    assert len(written) == 1

    out_df = pd.read_csv(written[0], sep="\t")
    assert list(out_df["Proteins"]) == ["tORF_1.2", "gORF_000001"]
    assert (out_df["Label"] == 1).all()


@pytest.mark.unit
def test_feature_fishing_one_target_row(tmp_path: pathlib.Path):
    """BUG-06: FeatureFishing must return strictly 1 target row (Label == 1) per
    (SpecFile, ScanNum), never collide sample1.mzML with sample10, and tie-break multi-rank targets."""
    pin_dir = tmp_path / "pins"
    pin_dir.mkdir()
    pin_path = make_synthetic_pin_tsv(pin_dir / "fixed_sample_pin.txt")

    res_04 = tmp_path / "results_04.tsv"
    pd.DataFrame([{"SpecFile": "sample1.mzML", "ScanNum": 96}]).to_csv(res_04, sep="\t", index=False)

    ff = FeatureFishing(results=str(res_04), pin_folder=str(pin_dir))
    ff.add_features()
    assert len(ff.dataWithFeatures) == 1, f"Expected 1 target row, got {len(ff.dataWithFeatures)} rows"
    assert int(ff.dataWithFeatures["Label"].iloc[0]) == 1
    assert ff.dataWithFeatures["SpecId"].iloc[0] == "sample1_SII_96_1_96_2_1"

    # Multi-rank target tie-breaking: 2 target rows for (sample1, 96) -> still strictly 1 row returned
    df_multi = pd.read_csv(pin_path, sep="\t")
    rank2 = df_multi[df_multi["SpecId"] == "sample1_SII_96_1_96_2_1"].copy()
    rank2["SpecId"] = "sample1_SII_96_2_96_2_1"
    rank2["lnEValue"] = 25.0
    rank2["Peptide"] = "R.OTHERPEPTIDE.K"
    pd.concat([df_multi, rank2], ignore_index=True).to_csv(pin_path, sep="\t", index=False)

    res_pep = tmp_path / "results_04_pep.tsv"
    pd.DataFrame([{
        "SpecFile": "sample1.mzML", "ScanNum": 96, "Fixed Peptides": "AAVCDICGK",
    }]).to_csv(res_pep, sep="\t", index=False)

    ff2 = FeatureFishing(results=str(res_pep), pin_folder=str(pin_dir))
    ff2.add_features()
    assert len(ff2.dataWithFeatures) == 1
    assert ff2.dataWithFeatures["SpecId"].iloc[0] == "sample1_SII_96_1_96_2_1"


@pytest.mark.unit
def test_summarizer_bool_and_nan(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-20A: ResultsSummarizer(True) must include Transcriptome subsets, handle NaN RBS values,
    and work with both legacy and Contract 1 v2 canonical schemas while separating unique loci."""
    monkeypatch.chdir(tmp_path)
    for sub, fn in [
        ("Genome/Results", "genome_pre_validation_results.txt"),
        ("Genome/Results", "genome_post_validation_results.txt"),
        ("Transcriptome/Results", "transcriptome_pre_validation_results.txt"),
        ("Transcriptome/Results", "transcriptome_post_validation_results.txt"),
    ]:
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{
            "ORF name": "ORF_1", "Protein sequence": "MAAAA", "Shine Dalgarno": float("nan"),
        }]).to_csv(d / fn, sep="\t", index=False)

    summ = ResultsSummarizer(True)
    summ.get_results()
    assert "Transcriptome LC" in summ.outfile["Subset"]
    assert "Transcriptome HC" in summ.outfile["Subset"]
    assert summ.outfile["RBS"] == [0, 0, 0, 0]

    # False excludes transcriptome; string "YES" still works for backward compatibility
    summ_genome_only = ResultsSummarizer(False)
    summ_genome_only.get_results()
    assert summ_genome_only.outfile["Subset"] == ["Genome LC", "Genome HC"]

    summ_str = ResultsSummarizer("YES")
    summ_str.get_results()
    assert len(summ_str.outfile["Subset"]) == 4

    # Contract 1 v2 schema with 2 proteoforms at 1 locus (emit_both_proteoforms) + mixed RBS/NaN
    v2_file = tmp_path / "v2_results.txt"
    pd.DataFrame([
        {
            "orf_id": "gORF_000001", "aa_seq": "MKKKKKKKKKK",
            "contig": "chr1", "strand": "+", "genome_stop_coord": 49,
            "Shine Dalgarno": "Present. Strong binding.",
        },
        {
            "orf_id": "gORF_000001_extended_4-48_forward", "aa_seq": "MAAAVKKKKKKKKKK",
            "contig": "chr1", "strand": "+", "genome_stop_coord": 49,
            "Shine Dalgarno": float("nan"),
        },
    ]).to_csv(v2_file, sep="\t", index=False)
    counts = ResultsSummarizer.count_orfs(v2_file)
    assert len(counts["orfs"]) == 2
    assert len(counts["loci"]) == 1
    assert len(counts["seqs"]) == 2
    assert len(counts["shines"]) == 1


@pytest.mark.unit
def test_spectrum_miner_specid_parse(tmp_path: pathlib.Path):
    """BUG-20B1: SpectrumMiner must parse diverse SpecId formats without [:-6] slicing
    and never leak a stray RenamedFiles column."""
    src_code = inspect.getsource(SpectrumMiner)
    assert "[:-6]" not in src_code

    res04 = tmp_path / "results_04.txt"
    pd.DataFrame([
        {"SpecFile": "runA.mzML", "ScanNum": 96, "orf_id": "gORF_1", "Extended Sequence": "MAAA"},
        {"SpecFile": "runB.mzXML", "ScanNum": 42, "orf_id": "gORF_2", "Extended Sequence": "MCCC"},
        {"SpecFile": "run_c.mzML", "ScanNum": 101, "orf_id": "gORF_3", "Extended Sequence": "MDDD"},
        {"SpecFile": "runD.mzML", "ScanNum": 77, "orf_id": "gORF_4", "Extended Sequence": "MEEE"},
    ]).to_csv(res04, sep="\t", index=False)

    predicted = tmp_path / "predicted.txt"
    pd.DataFrame([
        {"SpecId": "runA_SII_96_1_96_2_1", "Label": 1, "ScanNr": 96, "Prediction": 1},
        {"SpecId": "runB_SII_42_1_42_2", "Label": 1, "ScanNr": 42, "Prediction": 1},
        {"SpecId": "run_c.101.101.2", "Label": 1, "ScanNr": 101, "Prediction": 1},
        {"SpecId": "runD_scan_77_2", "Label": 1, "ScanNr": 77, "Prediction": 1},
    ]).to_csv(predicted, sep="\t", index=False)

    out_hc = tmp_path / "hc.txt"
    miner = SpectrumMiner(results=res04, predicted=predicted)
    hc_df = miner.filter_results(out_hc)
    assert len(hc_df) == 4
    saved = pd.read_csv(out_hc, sep="\t")
    assert "RenamedFiles" not in saved.columns
    assert set(saved["orf_id"]) == {"gORF_1", "gORF_2", "gORF_3", "gORF_4"}


@pytest.mark.unit
def test_validate_output_consistency(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-20B2 + Contract 1 & 4 end-to-end: ValidatePipeline must wire for_predicting ->
    filtered -> FeatureFishing -> manifest-verified SpectralForest -> SpectrumMiner (HC+LC with
    is_hc_spectrum) -> catalog-backed ResultsWrapper without leaking RenamedFiles or stale parent
    orf_id/coordinates, for BOTH Genome and minus-strand Transcriptome."""
    src_code = inspect.getsource(ValidatePipeline._validate)
    assert "_results_05.txt" not in src_code or "add_lc_spectra_for_hc_orf" not in src_code

    monkeypatch.chdir(tmp_path)

    # Train a clean batch-invariant pipeline_minmax model (HC features ~80, LC features ~10)
    man_path = _build_synthetic_manifest_model(
        tmp_path / "custom_model", "pipeline_minmax", "rf_pipe.pkl", "model_manifest.json"
    )

    # 1. Genome catalog (base + persisted extended ORF)
    g_base = ORFRecord(
        orf_id="gORF_000001", source_db="genome", contig="chr1", strand="+",
        genome_start=16, genome_end=48, genome_stop_coord=49, length_nt=33,
        start_codon="GTG", aa_seq="MKKKKKKKKKK",
    )
    g_ext = ORFRecord(
        orf_id="gORF_000001_extended_4-48_forward", source_db="genome", contig="chr1", strand="+",
        genome_start=4, genome_end=48, genome_stop_coord=49, length_nt=45,
        start_codon="ATG", aa_seq="MAAAVKKKKKKKKKK", is_extended=True, parent_orf_id="gORF_000001",
    )
    g_other = ORFRecord(
        orf_id="gORF_000002", source_db="genome", contig="chr1", strand="+",
        genome_start=100, genome_end=132, genome_stop_coord=133, length_nt=33,
        start_codon="ATG", aa_seq="MPPPPPPPPPP",
    )
    ORFCatalog(tmp_path / "orf_catalog.sqlite").write_records([g_base, g_ext, g_other], source_db="genome")

    # 2. Transcriptome catalog (minus-strand gene-Rv2535c, extended ORF absent from catalog to test projection!)
    t_base = ORFRecord(
        orf_id="tORF_000001", source_db="transcriptome", contig="NC_000962.3", strand="-",
        genome_start=2859767, genome_end=2859819, genome_stop_coord=2859766, length_nt=53,
        start_codon="GTG", aa_seq="MKKKKKKKKKKKKKKKK",
        transcript_id="gene-Rv2535c", tx_start=600, tx_end=652, tx_stop_coord=653,
    )
    ORFCatalog(tmp_path / "transcriptome_orf_catalog.sqlite").write_records([t_base], source_db="transcriptome")
    (tmp_path / "assembled.gtf").write_text(SYNTHETIC_STRINGTIE_GTF)

    # 3. Write Genome & Transcriptome Percolator PINs + results_04 + pre_validation tables
    def _make_pin_row(spec_id: str, label: int, scan: int, val: float, pep: str, prot: str) -> dict:
        row = {"SpecId": spec_id, "Label": label, "ScanNr": scan}
        for c in FEAT_COLS:
            row[c] = val
        row["Peptide"] = pep
        row["Proteins"] = prot
        return row

    (tmp_path / "Genome" / "Percolator").mkdir(parents=True)
    (tmp_path / "Genome" / "post_perc").mkdir(parents=True)
    (tmp_path / "Genome" / "Results").mkdir(parents=True)
    pd.DataFrame([
        _make_pin_row("sample1_SII_10_1_10_2_1", 1, 10, 80.0, "R.KKKKKKKKKK.K", "gORF_000001"),
        _make_pin_row("decoy_sample1_SII_10_1_10_2_1", -1, 10, 85.0, "R.DDDDDDDDDD.K", "decoy_gORF_000001"),
        _make_pin_row("sample1_SII_11_1_11_2_1", 1, 11, 10.0, "R.MAAAVK.K", "gORF_000001"),
        _make_pin_row("sample1_SII_12_1_12_2_1", 1, 12, 10.0, "R.PPPPPPPPPP.K", "gORF_000002"),
    ]).to_csv(tmp_path / "Genome" / "Percolator" / "genome_pin.txt", sep="\t", index=False)

    g_res04 = pd.DataFrame([
        {
            "SpecFile": "sample1.mzML", "ScanNum": 10,
            "Protein": "gORF_000001(pre=R,post=K)",
            "orf_id": "gORF_000001_extended_4-48_forward",
            "parent_orf_id": "gORF_000001",
            "Extended ORF": "gORF_000001_extended_4-48_forward",
            "Extended Sequence": "MAAAVKKKKKKKKKK",
            "Extended Coordinates": "4-48",
            "Shine Dalgarno": "Present. Strong binding.",
        },
        {
            "SpecFile": "sample1.mzML", "ScanNum": 11,
            "Protein": "gORF_000001(pre=R,post=K)",
            "orf_id": "gORF_000001_extended_4-48_forward",
            "parent_orf_id": "gORF_000001",
            "Extended ORF": "gORF_000001_extended_4-48_forward",
            "Extended Sequence": "MAAAVKKKKKKKKKK",
            "Extended Coordinates": "4-48",
            "Shine Dalgarno": "Present. Strong binding.",
        },
        {
            "SpecFile": "sample1.mzML", "ScanNum": 12,
            "Protein": "gORF_000002(pre=R,post=K)",
            "orf_id": "gORF_000002",
            "parent_orf_id": None,
            "Extended ORF": "gORF_000002",
            "Extended Sequence": "MPPPPPPPPPP",
            "Extended Coordinates": "100-132",
            "Shine Dalgarno": float("nan"),
        },
    ])
    g_res04.to_csv(tmp_path / "Genome" / "post_perc" / "genome_results_04.txt", sep="\t", index=False)
    pd.DataFrame([{"orf_id": "gORF_000001_extended_4-48_forward", "aa_seq": "MAAAVKKKKKKKKKK", "Shine Dalgarno": "Present. Strong binding."}]).to_csv(
        tmp_path / "Genome" / "Results" / "genome_pre_validation_results.txt", sep="\t", index=False
    )

    (tmp_path / "Transcriptome" / "Percolator").mkdir(parents=True)
    (tmp_path / "Transcriptome" / "post_perc").mkdir(parents=True)
    (tmp_path / "Transcriptome" / "Results").mkdir(parents=True)
    pd.DataFrame([
        _make_pin_row("txrun_SII_42_1_42_2_1", 1, 42, 82.0, "R.KKKKKKKKKK.K", "tORF_000001"),
        _make_pin_row("decoy_txrun_SII_42_1_42_2_1", -1, 42, 90.0, "R.DDDDDDDDDD.K", "decoy_tORF_000001"),
    ]).to_csv(tmp_path / "Transcriptome" / "Percolator" / "tx_pin.txt", sep="\t", index=False)

    # Deliberately supply stale orf_id="tORF_000001" alongside Extended ORF to verify no stale identity leak
    t_res04 = pd.DataFrame([{
        "SpecFile": "txrun.mzML", "ScanNum": 42,
        "Protein": "tORF_000001(pre=R,post=K)",
        "orf_id": "tORF_000001",
        "parent_orf_id": "tORF_000001",
        "Extended ORF": "tORF_000001_extended_548-652_",
        "Extended Sequence": "MEXTENDEDSEQKKKKKKKKKKKKKKKK",
        "Extended Coordinates": "548-652",
        "Shine Dalgarno": float("nan"),
    }])
    t_res04.to_csv(tmp_path / "Transcriptome" / "post_perc" / "transcriptome_results_04.txt", sep="\t", index=False)
    pd.DataFrame([{"orf_id": "tORF_000001_extended_548-652_", "aa_seq": "MEXTENDEDSEQKKKKKKKKKKKKKKKK", "Shine Dalgarno": float("nan")}]).to_csv(
        tmp_path / "Transcriptome" / "Results" / "transcriptome_pre_validation_results.txt", sep="\t", index=False
    )

    # 4. Run ValidatePipeline + ResultsSummarizer
    args = Namespace(transcriptome=True, model_manifest=str(man_path), legacy_columns=False)
    vp = ValidatePipeline(args=args)
    g_post_path = vp.validate_genome()
    t_post_path = vp.validate_transcriptome()

    assert vp.model_scaling_mode == "pipeline_minmax"
    assert vp.model_deprecated is False
    assert vp.model_manifest_sha256 is not None and len(vp.model_manifest_sha256) == 64

    # No stray unformatted Genome/Results/genome_results.txt
    assert not (tmp_path / "Genome" / "Results" / "genome_results.txt").exists()
    assert not (tmp_path / "Transcriptome" / "Results" / "transcriptome_results.txt").exists()

    g_post = pd.read_csv(g_post_path, sep="\t")
    assert "RenamedFiles" not in g_post.columns
    for forbidden in ("Extended ORF", "Extended Sequence", "Extended Coordinates", "Protein", "ORF Sequence"):
        assert forbidden not in g_post.columns
    # Scan 10 (HC) + Scan 11 (supporting LC of same validated ORF); Scan 12 (non-HC ORF) excluded!
    assert len(g_post) == 2
    assert set(g_post["ScanNum"]) == {10, 11}
    assert set(g_post["orf_id"]) == {"gORF_000001_extended_4-48_forward"}
    assert set(g_post["aa_seq"]) == {"MAAAVKKKKKKKKKK"}
    assert set(g_post["genome_start"]) == {4}
    assert set(g_post["genome_end"]) == {48}
    assert bool(g_post.loc[g_post["ScanNum"] == 10, "is_hc_spectrum"].iloc[0]) is True
    assert bool(g_post.loc[g_post["ScanNum"] == 11, "is_hc_spectrum"].iloc[0]) is False

    t_post = pd.read_csv(t_post_path, sep="\t")
    assert len(t_post) == 1
    assert "RenamedFiles" not in t_post.columns
    t_row = t_post.iloc[0]
    assert t_row["orf_id"] == "tORF_000001_extended_548-652_"
    assert t_row["aa_seq"] == "MEXTENDEDSEQKKKKKKKKKKKKKKKK"
    assert t_row["transcript_id"] == "gene-Rv2535c"
    assert t_row["strand"] == "-"
    assert int(t_row["genome_start"]) == 2859767
    assert int(t_row["genome_end"]) == 2859871
    assert int(t_row["genome_stop_coord"]) == 2859766
    assert int(t_row["tx_start"]) == 548
    assert int(t_row["tx_end"]) == 652
    assert int(t_row["tx_stop_coord"]) == 653

    # Summarizer works cleanly on canonical v2 outputs with NaN RBS
    summ = ResultsSummarizer(True)
    summ.get_results()
    assert summ.outfile["Subset"] == ["Genome LC", "Genome HC", "Transcriptome LC", "Transcriptome HC"]
    assert summ.outfile["ORFs"] == [1, 1, 1, 1]
    assert summ.outfile["RBS"] == [1, 1, 0, 0]

    # Re-run through run_workflow CLI with --model-manifest and --legacy-columns to verify RunManifest & legacy headers
    from src import cli
    from src.main import run_workflow

    parser, subs = cli.get_parsers()
    cli_args = parser.parse_args([
        "validate",
        "--outdir", str(tmp_path),
        "--Transcriptome", "YES",
        "--model-manifest", str(man_path),
        "--legacy-columns",
    ])
    run_workflow(cli_args, subs["validate"])

    saved_manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert "validate" in saved_manifest["stages"]
    assert saved_manifest["model_manifest_sha256"] == vp.model_manifest_sha256
    assert saved_manifest["active_policies"]["model_scaling_mode"] == "pipeline_minmax"
    assert saved_manifest["active_policies"]["model_deprecated"] is False
    assert saved_manifest["active_policies"]["legacy_columns"] is True

    g_leg = pd.read_csv(tmp_path / "Genome" / "Results" / "genome_post_validation_results.txt", sep="\t")
    assert set(g_leg["ORF name"]) == {"gORF_000001_extended_4-48_forward"}
    assert set(g_leg["Protein sequence"]) == {"MAAAVKKKKKKKKKK"}
    assert set(g_leg["Genome Coordinates"]) == {"4-48"}

    t_leg = pd.read_csv(tmp_path / "Transcriptome" / "Results" / "transcriptome_post_validation_results.txt", sep="\t")
    assert t_leg["ORF name"].iloc[0] == "tORF_000001_extended_548-652_"
    assert t_leg["Genome Coordinates"].iloc[0] == "2859767-2859871"
    assert t_leg["Transcript Coordinates"].iloc[0] == "548-652"

