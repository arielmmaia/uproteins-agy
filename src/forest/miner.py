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

import pandas as pd

from .preforest import filter_target_pin_df, parse_spec_run_stem, spec_file_stem


class SpectrumMiner:
    """Match Spectrum Forest high-confidence predictions back to results_04 (BUG-20B1/B2)."""

    def __init__(
        self,
        results: str | pathlib.Path | pd.DataFrame,
        predicted: str | pathlib.Path | pd.DataFrame,
        testing: bool = False,
    ):
        self.results = (
            results.copy()
            if isinstance(results, pd.DataFrame)
            else pd.read_csv(results, sep="\t")
        )
        self.testing = testing
        self.__check_testing()
        self.unfilteredScans = (
            self.results["ScanNum"].tolist() if "ScanNum" in self.results.columns else []
        )

        raw_predicted = (
            predicted.copy()
            if isinstance(predicted, pd.DataFrame)
            else pd.read_csv(predicted, sep="\t")
        )
        self.predicted = filter_target_pin_df(raw_predicted)
        if "Prediction" in self.predicted.columns:
            self.predicted = self.predicted[
                pd.to_numeric(self.predicted["Prediction"], errors="coerce") == 1
            ].reset_index(drop=True)

        self.highConfidenceScans = (
            self.predicted["ScanNr"].tolist() if "ScanNr" in self.predicted.columns else []
        )
        self.highConfidenceFiles = (
            self.predicted["SpecId"].tolist() if "SpecId" in self.predicted.columns else []
        )
        self.fixedPredictedFiles = [parse_spec_run_stem(s) for s in self.highConfidenceFiles]
        self.HCs: dict[str, list[int]] = self.__get_hc()
        self._hc_pairs: set[tuple[str, int]] = {
            (stem, int(float(scan)))
            for stem, scan in zip(self.fixedPredictedFiles, self.highConfidenceScans)
            if stem and not pd.isna(scan)
        }
        self._last_hc_output: pathlib.Path | None = None
        self.hc_results: pd.DataFrame = pd.DataFrame(columns=self.results.columns)

    def __check_testing(self):
        if self.testing:
            pass

    def __get_hc(self) -> dict[str, list[int]]:
        hcs: dict[str, list[int]] = {}
        for stem, scan in zip(self.fixedPredictedFiles, self.highConfidenceScans):
            if not stem or pd.isna(scan):
                continue
            hcs.setdefault(stem, []).append(int(float(scan)))
        return hcs

    def filter_results(self, output: str | pathlib.Path) -> pd.DataFrame:
        """Select HC spectra by exact (run_stem, ScanNum) without leaking helper columns."""
        clean_results = self.results.drop(columns=["RenamedFiles"], errors="ignore")
        if clean_results.empty or not self._hc_pairs:
            df = pd.DataFrame(columns=clean_results.columns)
        else:
            stems = [spec_file_stem(s) for s in clean_results["SpecFile"].tolist()]
            scans = pd.to_numeric(clean_results["ScanNum"], errors="coerce")
            mask = [
                (not pd.isna(sc)) and ((st, int(sc)) in self._hc_pairs)
                for st, sc in zip(stems, scans.tolist())
            ]
            df = clean_results.loc[mask].drop_duplicates().reset_index(drop=True)

        out_path = pathlib.Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, sep="\t", index=False)
        self._last_hc_output = out_path
        self.hc_results = df
        return df

    @staticmethod
    def _orf_key_column(df: pd.DataFrame) -> str | None:
        for col in ("orf_id", "Extended ORF", "Extended Sequence"):
            if col in df.columns:
                return col
        return None

    def add_lc_spectra_for_hc_orf(
        self,
        filetype: str,
        folder: str | pathlib.Path,
        hc_path: str | pathlib.Path | None = None,
        results_04_path: str | pathlib.Path | None = None,
        output: str | pathlib.Path | None = None,
    ) -> pathlib.Path:
        """Retain all supporting spectra (HC + LC) for every ORF with >=1 HC spectrum.

        Joins strictly by canonical ``orf_id`` (falling back to ``Extended ORF`` then
        ``Extended Sequence``), annotates each row with ``is_hc_spectrum``, and writes
        to ``post_perc/{filetype}_validated_spectra.txt`` for unified ``ResultsWrapper``
        formatting (BUG-20B2).
        """
        folder_path = pathlib.Path(folder)
        four_path = (
            pathlib.Path(results_04_path)
            if results_04_path is not None
            else folder_path / "post_perc" / f"{filetype}_results_04.txt"
        )
        hc_file = (
            pathlib.Path(hc_path)
            if hc_path is not None
            else (
                self._last_hc_output
                if self._last_hc_output is not None
                else folder_path / "post_perc" / f"{filetype}_hc_spectra.txt"
            )
        )
        out_path = (
            pathlib.Path(output)
            if output is not None
            else folder_path / "post_perc" / f"{filetype}_validated_spectra.txt"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        four = pd.read_csv(four_path, sep="\t").drop(columns=["RenamedFiles"], errors="ignore")
        hc_df = pd.read_csv(hc_file, sep="\t").drop(columns=["RenamedFiles"], errors="ignore")

        key_col = self._orf_key_column(hc_df)
        if key_col is not None and key_col not in four.columns:
            key_col = self._orf_key_column(four)

        if four.empty or hc_df.empty or key_col is None:
            passed = pd.DataFrame(columns=[*list(four.columns), "is_hc_spectrum"])
        else:
            hc_keys = {
                str(v).strip()
                for v in hc_df[key_col].dropna().tolist()
                if str(v).strip()
            }
            passed = four[four[key_col].astype(str).str.strip().isin(hc_keys)].copy().reset_index(drop=True)
            hc_pairs: set[tuple[str, int]] = set()
            if "SpecFile" in hc_df.columns and "ScanNum" in hc_df.columns:
                hc_scans = pd.to_numeric(hc_df["ScanNum"], errors="coerce")
                for sp, sc in zip(hc_df["SpecFile"].tolist(), hc_scans.tolist()):
                    if not pd.isna(sp) and not pd.isna(sc):
                        hc_pairs.add((spec_file_stem(sp), int(sc)))
            if "SpecFile" in passed.columns and "ScanNum" in passed.columns:
                p_scans = pd.to_numeric(passed["ScanNum"], errors="coerce")
                passed["is_hc_spectrum"] = [
                    (not pd.isna(sp)) and (not pd.isna(sc)) and ((spec_file_stem(sp), int(sc)) in hc_pairs)
                    for sp, sc in zip(passed["SpecFile"].tolist(), p_scans.tolist())
                ]
            else:
                passed["is_hc_spectrum"] = True

        passed.to_csv(out_path, sep="\t", index=False)
        return out_path