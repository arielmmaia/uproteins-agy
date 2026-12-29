# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Package resources and startup manifest validation for Spectrum Forest models (Contract 4)."""

from __future__ import annotations

import hashlib
import importlib.resources as importlib_resources
import json
import pathlib
from typing import Any

REQUIRED_MANIFEST_KEYS: tuple[str, ...] = (
    "model_file",
    "model_sha256",
    "sklearn_version",
    "scaling_mode",
    "feature_names",
    "training_dataset_provenance",
    "instrument_domain",
)

VALID_SCALING_MODES: tuple[str, ...] = (
    "pipeline_minmax",
    "unscaled_raw",
    "legacy_uncalibrated_deprecated",
)

CANONICAL_17_FEATURES: tuple[str, ...] = (
    "ExpMass",
    "CalcMass",
    "RawScore",
    "DeNovoScore",
    "ScoreRatio",
    "Energy",
    "lnEValue",
    "IsotopeError",
    "lnExplainedIonCurrentRatio",
    "lnNTermIonCurrentRatio",
    "lnCTermIonCurrentRatio",
    "lnMS2IonCurrent",
    "Mass",
    "PepLen",
    "dM",
    "absdM",
    "sqMeanErrorTop7",
)


class ModelManifestError(ValueError):
    """Raised when a Spectrum Forest model manifest or model artifact fails verification."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def default_manifest_resource():
    """Return the importlib.resources Traversable for the bundled model_manifest.json."""
    return importlib_resources.files("src.model").joinpath("model_manifest.json")


def validate_manifest_schema(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate required Contract 4 fields, scaling_mode, and feature_names schema."""
    if not isinstance(manifest, dict):
        raise ModelManifestError("Model manifest JSON must be an object")

    missing = [k for k in REQUIRED_MANIFEST_KEYS if k not in manifest or manifest[k] in (None, "")]
    if missing:
        raise ModelManifestError(f"Model manifest missing required key(s): {missing}")

    scaling_mode = str(manifest["scaling_mode"])
    if scaling_mode not in VALID_SCALING_MODES:
        raise ModelManifestError(
            f"Invalid scaling_mode {scaling_mode!r}; expected one of {VALID_SCALING_MODES}"
        )

    feature_names = manifest["feature_names"]
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or not all(isinstance(f, str) and f.strip() for f in feature_names)
    ):
        raise ModelManifestError("Manifest 'feature_names' must be a non-empty list of strings")
    if len(set(feature_names)) != len(feature_names):
        raise ModelManifestError("Manifest 'feature_names' contains duplicate column names")

    model_file = str(manifest["model_file"])
    if pathlib.Path(model_file).is_absolute():
        raise ModelManifestError(
            f"Manifest 'model_file' must be a relative filename, got {model_file!r}"
        )

    sha_val = str(manifest["model_sha256"]).strip().lower()
    if len(sha_val) != 64 or any(c not in "0123456789abcdef" for c in sha_val):
        raise ModelManifestError(
            f"Manifest 'model_sha256' must be a 64-character lowercase hex SHA-256 digest, got {sha_val!r}"
        )
    return manifest


def load_manifest(manifest_path: str | pathlib.Path) -> tuple[dict[str, Any], str]:
    """Load, validate, and hash a model manifest JSON file."""
    path = pathlib.Path(manifest_path)
    if not path.is_file():
        raise ModelManifestError(f"Model manifest not found: {path}")
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelManifestError(f"Invalid JSON in model manifest {path}: {exc}") from exc
    validate_manifest_schema(manifest)
    return manifest, sha256_bytes(raw)


def load_default_manifest() -> tuple[dict[str, Any], str, pathlib.Path]:
    """Load the bundled src.model/model_manifest.json via importlib.resources."""
    res = default_manifest_resource()
    if not res.is_file():
        raise ModelManifestError("Bundled src.model/model_manifest.json package resource is missing")
    raw = res.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    validate_manifest_schema(manifest)
    with importlib_resources.as_file(res) as concrete_manifest:
        model_path = resolve_model_path(concrete_manifest, manifest)
    return manifest, sha256_bytes(raw), model_path


def resolve_model_path(manifest_path: str | pathlib.Path, manifest: dict[str, Any]) -> pathlib.Path:
    """Resolve ``manifest['model_file']`` strictly relative to ``manifest_path.parent``."""
    m_path = pathlib.Path(manifest_path).resolve()
    rel = pathlib.Path(str(manifest["model_file"]))
    if rel.is_absolute():
        raise ModelManifestError(f"Manifest 'model_file' must be relative, got {rel!r}")
    return (m_path.parent / rel).resolve()


def _extract_n_features_in(model: Any) -> int | None:
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    steps = getattr(model, "steps", None)
    if steps:
        for _name, step in steps:
            if hasattr(step, "n_features_in_"):
                return int(step.n_features_in_)
    return None


def _is_fitted_scaler_pipeline(model: Any) -> bool:
    steps = getattr(model, "steps", None)
    if not steps or len(steps) < 2:
        return False
    transformers = steps[:-1]
    return any(hasattr(step, "transform") for _name, step in transformers)


def verify_model_artifact(
    manifest: dict[str, Any],
    model_path: str | pathlib.Path,
    model: Any | None = None,
) -> str:
    """Verify SHA-256 digest and (when loaded) estimator feature count and scaling_mode contract."""
    path = pathlib.Path(model_path)
    if not path.is_file():
        raise ModelManifestError(f"Model artifact not found: {path}")

    actual_sha = sha256_file(path)
    expected_sha = str(manifest["model_sha256"]).strip().lower()
    if actual_sha != expected_sha:
        raise ModelManifestError(
            f"Model SHA-256 mismatch for {path}: expected {expected_sha}, got {actual_sha}"
        )

    if model is not None:
        expected_n = len(manifest["feature_names"])
        actual_n = _extract_n_features_in(model)
        if actual_n is not None and actual_n != expected_n:
            raise ModelManifestError(
                f"Model expects {actual_n} features, but manifest defines {expected_n} feature_names"
            )
        scaling_mode = str(manifest["scaling_mode"])
        if scaling_mode == "pipeline_minmax":
            has_bounds = (
                isinstance(manifest.get("scaler_data_min"), list)
                and isinstance(manifest.get("scaler_data_max"), list)
                and len(manifest["scaler_data_min"]) == expected_n
                and len(manifest["scaler_data_max"]) == expected_n
            )
            if not _is_fitted_scaler_pipeline(model) and not has_bounds:
                raise ModelManifestError(
                    "Manifest declares scaling_mode='pipeline_minmax', but loaded model is not "
                    "a fitted sklearn Pipeline with a transform step and no scaler bounds were provided"
                )
    return actual_sha


__all__ = [
    "CANONICAL_17_FEATURES",
    "REQUIRED_MANIFEST_KEYS",
    "VALID_SCALING_MODES",
    "ModelManifestError",
    "default_manifest_resource",
    "load_default_manifest",
    "load_manifest",
    "resolve_model_path",
    "sha256_bytes",
    "sha256_file",
    "validate_manifest_schema",
    "verify_model_artifact",
]
