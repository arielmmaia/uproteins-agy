# Copyright © 2021-2025 Eduardo Vieira de Souza
# Copyright © 2021-2025 Adriana Canedo
# Copyright © 2021-2025 Cristiano Valim Bizarro
#
# This file is part of uProteInS.
#
# uProteInS is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# uProteInS is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# uProteInS. If not, see <https://www.gnu.org/licenses/>.


from __future__ import annotations

import logging
import pathlib
import pickle
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from ..model import (
    ModelManifestError,
    load_default_manifest,
    load_manifest,
    resolve_model_path,
    verify_model_artifact,
)
from .preforest import filter_target_pin_df, parse_spec_run_stem

logger = logging.getLogger(__name__)


def _model_expects_feature_names(model: Any) -> bool:
    if hasattr(model, "feature_names_in_"):
        return True
    steps = getattr(model, "steps", None)
    if steps:
        return hasattr(steps[0][1], "feature_names_in_")
    return False


def _has_pipeline_transformer(model: Any) -> bool:
    steps = getattr(model, "steps", None)
    return bool(steps and len(steps) >= 2 and any(hasattr(s, "transform") for _, s in steps[:-1]))


class SpectralForest:
    """Contract 4 manifest-verified Random Forest PSM validator (BUG-04A/B/C, METH-04)."""

    def __init__(
        self,
        model_pickle: str | pathlib.Path | None = None,
        results: str | pathlib.Path | pd.DataFrame | None = None,
        manifest_path: str | pathlib.Path | None = None,
        enforce_unique_spectra: bool = True,
    ):
        if results is None:
            raise ValueError("SpectralForest requires a 'results' path or DataFrame")

        self.manifest, self.manifest_sha256, self.model_path = self._resolve_manifest(
            model_pickle=model_pickle,
            manifest_path=manifest_path,
        )
        self.scaling_mode: str = str(self.manifest["scaling_mode"])
        self.feature_names: list[str] = list(self.manifest["feature_names"])
        self.is_deprecated: bool = (
            self.scaling_mode == "legacy_uncalibrated_deprecated"
            or bool(self.manifest.get("deprecated", False))
        )

        # Verify model SHA-256 BEFORE unpickling
        self.model_sha256: str = verify_model_artifact(self.manifest, self.model_path)
        with self.model_path.open("rb") as fh:
            self.model = pickle.load(fh)
        verify_model_artifact(self.manifest, self.model_path, model=self.model)

        if self.scaling_mode == "legacy_uncalibrated_deprecated":
            raw_msg = str(
                self.manifest.get("deprecation_warning")
                or (
                    "SpectralForest is running in scaling_mode='legacy_uncalibrated_deprecated' "
                    "(METH-04): legacy model.pkl lacks persisted training MinMaxScaler bounds, "
                    "so per-batch scaling is uncalibrated and NOT batch-invariant."
                )
            )
            msg = (
                raw_msg
                if "legacy_uncalibrated_deprecated" in raw_msg
                else f"scaling_mode='legacy_uncalibrated_deprecated': {raw_msg}"
            )
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        raw_df = (
            results.copy()
            if isinstance(results, pd.DataFrame)
            else pd.read_csv(results, sep="\t")
        )
        # BUG-04B: Strictly drop all Label != 1, lowercase decoy_*, Reverse_contaminant_*, and header rows
        self.df = filter_target_pin_df(raw_df)

        if enforce_unique_spectra:
            self._assert_one_target_row_per_spectrum()

        self.properties: list[str] = list(self.feature_names)
        self.x = self._prepare_features()

    @staticmethod
    def _resolve_manifest(
        model_pickle: str | pathlib.Path | None,
        manifest_path: str | pathlib.Path | None,
    ) -> tuple[dict[str, Any], str, pathlib.Path]:
        if manifest_path is not None:
            manifest, m_sha = load_manifest(manifest_path)
            resolved_model = resolve_model_path(manifest_path, manifest)
            if model_pickle is not None and pathlib.Path(model_pickle).resolve() != resolved_model:
                raise ModelManifestError(
                    f"Explicit model_pickle ({model_pickle}) does not match manifest model_file "
                    f"({resolved_model})"
                )
            return manifest, m_sha, resolved_model

        if model_pickle is not None:
            m_file = pathlib.Path(model_pickle).resolve()
            candidates = [
                m_file.with_suffix(".manifest.json"),
                m_file.parent / "model_manifest.json",
            ]
            for cand in candidates:
                if cand.is_file():
                    manifest, m_sha = load_manifest(cand)
                    resolved = resolve_model_path(cand, manifest)
                    if resolved == m_file:
                        return manifest, m_sha, resolved
            raise ModelManifestError(
                f"No matching model_manifest.json found for model artifact {m_file}. "
                "Provide manifest_path or place model_manifest.json beside the model file."
            )

        return load_default_manifest()

    def _assert_one_target_row_per_spectrum(self) -> None:
        """Contract 4 invariant: assert strictly 1 target feature row per spectrum before inference."""
        if self.df.empty:
            return
        if "SpecId" not in self.df.columns or "ScanNr" not in self.df.columns:
            return
        stems = [parse_spec_run_stem(s) for s in self.df["SpecId"].tolist()]
        scans = pd.to_numeric(self.df["ScanNr"], errors="coerce")
        seen: set[tuple[str, int]] = set()
        dups: list[tuple[str, int]] = []
        for stem, scan in zip(stems, scans.tolist()):
            if pd.isna(scan):
                continue
            key = (stem, int(scan))
            if key in seen:
                dups.append(key)
            else:
                seen.add(key)
        if dups:
            sample = dups[:5]
            raise ValueError(
                f"Contract 4 violation: found {len(dups)} duplicate target feature row(s) "
                f"for the same (source_run, ScanNr) before inference, e.g. {sample}"
            )

    def _prepare_features(self) -> np.ndarray | pd.DataFrame:
        missing = [c for c in self.feature_names if c not in self.df.columns]
        if missing:
            raise ModelManifestError(
                f"Input feature table is missing required manifest column(s): {missing}"
            )
        if self.df.empty:
            return np.empty((0, len(self.feature_names)), dtype=float)

        feat_df = self.df[self.feature_names].apply(pd.to_numeric, errors="raise").astype(float)
        x_raw = feat_df.to_numpy(dtype=float)
        if not np.isfinite(x_raw).all():
            raise ValueError("Input feature matrix contains NaN or infinite values")

        if self.scaling_mode == "pipeline_minmax":
            if _has_pipeline_transformer(self.model):
                return feat_df if _model_expects_feature_names(self.model) else x_raw
            data_min = np.asarray(self.manifest["scaler_data_min"], dtype=float)
            data_max = np.asarray(self.manifest["scaler_data_max"], dtype=float)
            span = data_max - data_min
            safe_span = np.where(span == 0.0, 1.0, span)
            scaled = (x_raw - data_min) / safe_span
            if _model_expects_feature_names(self.model):
                return pd.DataFrame(scaled, columns=self.feature_names, index=feat_df.index)
            return scaled

        if self.scaling_mode == "unscaled_raw":
            return feat_df if _model_expects_feature_names(self.model) else x_raw

        # scaling_mode == "legacy_uncalibrated_deprecated":
        # NEVER remove MinMaxScaler against legacy model.pkl (thresholds lie in [0, 1]).
        scaler = MinMaxScaler()
        return scaler.fit_transform(x_raw)

    def predict(self) -> np.ndarray:
        if len(self.df) == 0:
            predicted = np.array([], dtype=int)
            self.__insert_predicted(predicted)
            return predicted
        predicted = self.model.predict(self.x)
        self.__insert_predicted(predicted)
        return predicted

    def __insert_predicted(self, predicted: np.ndarray):
        if "Prediction" in self.df.columns:
            self.df = self.df.drop(columns=["Prediction"])
        self.df.insert(min(2, len(self.df.columns)), "Prediction", predicted)
        self.df = self.df[self.df["Prediction"] == 1].reset_index(drop=True)
        return self

    def save(self, output: str | pathlib.Path) -> pathlib.Path:
        out_path = pathlib.Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(out_path, sep="\t", index=False)
        return out_path
