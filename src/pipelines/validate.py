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

import pathlib

from ..forest import (
    FeatureFishing,
    PreFiltering,
    ProteinFixer,
    SpectralForest,
    SpectrumMiner,
)
from ..postprocess import ResultsWrapper


class ValidatePipeline:
    """Unified Spectrum Forest validation pipeline preserving Contract 1 & 4 guarantees."""

    def __init__(self, args, testing: bool = False):
        self.args = args
        self.testing = testing
        self.manifest_path = getattr(args, "model_manifest", None)
        self.legacy_columns = bool(getattr(args, "legacy_columns", False))
        self.model_manifest_sha256: str | None = None
        self.model_scaling_mode: str | None = None
        self.model_deprecated: bool | None = None

    @staticmethod
    def _default_catalog_path(filetype: str) -> pathlib.Path | None:
        name = "orf_catalog.sqlite" if filetype == "genome" else "transcriptome_orf_catalog.sqlite"
        candidate = pathlib.Path(name)
        return candidate if candidate.is_file() else None

    @staticmethod
    def _load_string_dict(filetype: str) -> dict | None:
        if filetype == "transcriptome" and pathlib.Path("assembled.gtf").is_file():
            from ..sequtils.locus import StringTieGFF

            return StringTieGFF("assembled.gtf").get_dict()
        return None

    def _filter_pin(self, folder: str, filetype: str) -> pathlib.Path:
        """Fix PIN files into for_predicting/ and exact-filter targets into for_predicting/filtered/ (BUG-05)."""
        perc_dir = pathlib.Path(folder) / "Percolator"
        for_pred_dir = perc_dir / "for_predicting"
        filtered_dir = for_pred_dir / "filtered"
        for_pred_dir.mkdir(parents=True, exist_ok=True)
        filtered_dir.mkdir(parents=True, exist_ok=True)

        pin_fixer = ProteinFixer(pin_folder=str(perc_dir))
        pin_fixer.fix_files(outdir=str(perc_dir))

        prefiltering = PreFiltering(
            pin_folder=f"{folder}/Percolator/for_predicting",
            results_04=f"{folder}/post_perc/{filetype}_results_04.txt",
            testing=self.testing,
        )
        prefiltering.filter_proteins()
        prefiltering.filter_pin_files(str(filtered_dir))
        return filtered_dir

    def _validate(self, folder: str, filetype: str) -> pathlib.Path:
        """Extract 1-target-row features, run manifest-verified SpectralForest, mine HC+LC ORF
        spectra, and emit unified catalog-backed ResultsWrapper output (BUG-04/06/20B2)."""
        filtered_dir = pathlib.Path(folder) / "Percolator" / "for_predicting" / "filtered"
        results_04 = f"{folder}/post_perc/{filetype}_results_04.txt"
        features_path = f"{folder}/Percolator/for_predicting/{filetype}_results_with_features.txt"

        fishing = FeatureFishing(
            results=results_04,
            pin_folder=str(filtered_dir),
            testing=self.testing,
        )
        fishing.add_features()
        fishing.save_table(features_path)

        sf = SpectralForest(
            results=features_path,
            manifest_path=self.manifest_path,
        )
        self.model_manifest_sha256 = sf.manifest_sha256
        self.model_scaling_mode = sf.scaling_mode
        self.model_deprecated = sf.is_deprecated
        sf.predict()

        predicted_path = pathlib.Path(folder) / "predicted" / f"{filetype}_predicted.txt"
        sf.save(predicted_path)

        hc_spectra_path = pathlib.Path(folder) / "post_perc" / f"{filetype}_hc_spectra.txt"
        validated_spectra_path = pathlib.Path(folder) / "post_perc" / f"{filetype}_validated_spectra.txt"

        mining = SpectrumMiner(
            predicted=predicted_path,
            results=results_04,
            testing=self.testing,
        )
        mining.filter_results(hc_spectra_path)
        mining.add_lc_spectra_for_hc_orf(
            filetype=filetype,
            folder=folder,
            hc_path=hc_spectra_path,
            results_04_path=results_04,
            output=validated_spectra_path,
        )

        wrapper = ResultsWrapper(
            df=str(validated_spectra_path),
            folder=folder,
            filetype=filetype,
            catalog_path=self._default_catalog_path(filetype),
            legacy_columns=self.legacy_columns,
            string_dict=self._load_string_dict(filetype),
        )
        wrapper.reformat(pre_validation=False)
        return pathlib.Path(folder) / "Results" / f"{filetype}_post_validation_results.txt"

    def validate_genome(self):
        self._filter_pin(folder="Genome", filetype="genome")
        return self._validate(folder="Genome", filetype="genome")

    def validate_transcriptome(self):
        if getattr(self.args, "transcriptome", False):
            self._filter_pin(folder="Transcriptome", filetype="transcriptome")
            return self._validate(folder="Transcriptome", filetype="transcriptome")
        return None
