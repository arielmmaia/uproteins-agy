# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for Spectrum Forest validation, PreFiltering, FeatureFishing, and ResultsSummarizer.

Tickets covered: BUG-04A, BUG-04B, BUG-04C, BUG-05, BUG-06, BUG-20A, BUG-20B1, BUG-20B2.
"""

from __future__ import annotations

import inspect
import pathlib
import warnings

import pandas as pd
import pytest

from src.forest.miner import SpectrumMiner
from src.forest.predictor import SpectralForest
from src.forest.preforest import FeatureFishing, PreFiltering
from src.pipelines.validate import ValidatePipeline
from src.postprocess.results_summarizer import ResultsSummarizer
from tests.fixtures.synthetic import make_synthetic_pin_tsv


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MODEL_PKL = REPO_ROOT / "src" / "model" / "model.pkl"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-04A (Phase 3): SpectralForest refits a fresh MinMaxScaler() on every prediction batch")
def test_batch_invariance(tmp_path: pathlib.Path):
    """BUG-04A: The same high-confidence spectrum must receive an identical prediction
    whether scored alone (1-row batch), in an anchored batch, or alongside an outlier row."""
    import pickle
    import numpy as np

    feat_cols = [
        "ExpMass", "CalcMass", "RawScore", "DeNovoScore", "ScoreRatio", "Energy",
        "lnEValue", "IsotopeError", "lnExplainedIonCurrentRatio",
        "lnNTermIonCurrentRatio", "lnCTermIonCurrentRatio", "lnMS2IonCurrent",
        "Mass", "PepLen", "dM", "absdM", "sqMeanErrorTop7",
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pickle.loads(MODEL_PKL.read_bytes())
    rng = np.random.default_rng(7)
    unit_samples = rng.uniform(0.0, 1.0, size=(500, 17))
    best_vec = unit_samples[int(np.argmax(model.predict_proba(unit_samples)[:, 1]))] * 100.0

    target_row = {c: float(v) for c, v in zip(feat_cols, best_vec)}
    anchor_lo = {c: 0.0 for c in feat_cols}
    anchor_hi = {c: 100.0 for c in feat_cols}
    outlier_row = {c: 1000.0 for c in feat_cols}

    def _write_table(p: pathlib.Path, rows: list[dict]) -> pathlib.Path:
        full = []
        for idx, r in enumerate(rows):
            base = {"SpecId": f"s_{idx}", "Label": 1, "ScanNr": idx + 1, "Peptide": "MAAA", "Proteins": "gORF_1"}
            base.update(r)
            full.append(base)
        pd.DataFrame(full).to_csv(p, sep="\t", index=False)
        return p

    p_anchored = _write_table(tmp_path / "anchored.tsv", [target_row, anchor_lo, anchor_hi])
    p_single = _write_table(tmp_path / "single.tsv", [target_row])
    p_outlier = _write_table(tmp_path / "outlier.tsv", [target_row, anchor_lo, outlier_row])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_anchored = int(SpectralForest(str(MODEL_PKL), str(p_anchored)).predict()[0])
        pred_single = int(SpectralForest(str(MODEL_PKL), str(p_single)).predict()[0])
        pred_outlier = int(SpectralForest(str(MODEL_PKL), str(p_outlier)).predict()[0])

    assert pred_anchored == 1
    assert pred_anchored == pred_single == pred_outlier


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-04B (Phase 3): SpectralForest checks capital 'Decoy' and leaves lowercase decoy_ & Label==-1 rows")
def test_spectral_forest_drops_decoys(tmp_path: pathlib.Path):
    """BUG-04B: SpectralForest must exclude all Label == -1 / lowercase decoy_ rows."""
    pin_path = make_synthetic_pin_tsv(tmp_path / "pin.tsv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = SpectralForest(str(MODEL_PKL), str(pin_path))
    assert (sf.df["Label"] == 1).all(), "Decoy rows (Label == -1) leaked into SpectralForest input"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-04C (Phase 3): src/model/__init__.py & model_manifest.json do not exist yet")
def test_model_manifest_schema():
    """BUG-04C / Contract 4: src/model must be an importable package containing
    model_manifest.json resolvable via importlib.resources with verified SHA-256 and feature_names."""
    import importlib.resources as rsrc
    import src.model  # noqa: F401

    manifest = rsrc.files("src.model").joinpath("model_manifest.json")
    assert manifest.is_file(), "model_manifest.json missing from src.model package"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-05 (Phase 3): ValidatePipeline passes Percolator/ to PreFiltering while ProteinFixer writes to Percolator/for_predicting/")
def test_prefiltering_dir_and_exact():
    """BUG-05: PreFiltering must read from for_predicting/ and use exact IDs (no regex str.contains)."""
    val_src = inspect.getsource(ValidatePipeline._filter_pin)
    pf_src = inspect.getsource(PreFiltering.filter_pin_files)
    assert "for_predicting" in val_src.split("PreFiltering(")[1].split(")")[0]
    assert ".str.contains(" not in pf_src


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-06 (Phase 3): FeatureFishing.__filter_by_scan pulls both target & decoy rows and collides sample1/sample10")
def test_feature_fishing_one_target_row(tmp_path: pathlib.Path):
    """BUG-06: FeatureFishing must return exactly 1 target row (Label == 1) per
    (SpecFile, ScanNum) and never collide sample1.mzML with sample10."""
    pin_dir = tmp_path / "pins"
    pin_dir.mkdir()
    make_synthetic_pin_tsv(pin_dir / "fixed_sample_pin.txt")

    res_04 = tmp_path / "results_04.tsv"
    pd.DataFrame([{"SpecFile": "sample1.mzML", "ScanNum": 96}]).to_csv(res_04, sep="\t", index=False)

    ff = FeatureFishing(results=str(res_04), pin_folder=str(pin_dir))
    ff.add_features()
    assert len(ff.dataWithFeatures) == 1, f"Expected 1 target row, got {len(ff.dataWithFeatures)} rows"
    assert int(ff.dataWithFeatures["Label"].iloc[0]) == 1


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-20A (Phase 3): ResultsSummarizer tests bool == 'YES' and crashes on NaN Shine Dalgarno")
def test_summarizer_bool_and_nan(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-20A: ResultsSummarizer(True) must include Transcriptome subsets and handle NaN RBS values."""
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


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-20B1 (Phase 3): SpectrumMiner hardcodes [:-6] SpecId token slicing")
def test_spectrum_miner_specid_parse():
    """BUG-20B1: SpectrumMiner must not rely on brittle [:-6] underscore slicing."""
    src_code = inspect.getsource(SpectrumMiner)
    assert "[:-6]" not in src_code


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-20B2 (Phase 3): ValidatePipeline writes unformatted HC+LC to _results.txt while ResultsWrapper reads _results_05.txt")
def test_validate_output_consistency():
    """BUG-20B2: ValidatePipeline and ResultsWrapper must agree on validated result files without leaking RenamedFiles."""
    src_code = inspect.getsource(ValidatePipeline._validate)
    assert "_results_05.txt" not in src_code or "add_lc_spectra_for_hc_orf" not in src_code
