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
import re

import pandas as pd

from ..postprocess.specfilt import _extract_protein_id_tokens
from ..schema import normalize_peptide

_SII_SPLIT_RE = re.compile(r"_sii_", flags=re.IGNORECASE)
_DOT_PERCOLATOR_RE = re.compile(r"^(.+?)\.\d+\.\d+\.\d+(?:_\d+)?$")
_SCAN_MARKER_RE = re.compile(r"^(.+?)_scan_?\d+.*$", flags=re.IGNORECASE)
_TRAILING_NUMERIC_RE = re.compile(r"^(.+?)(?:_\d+){2,}$")


def spec_file_stem(spec_file: object) -> str:
    """Return the normalized run stem for a SpecFile name or path (extension-agnostic)."""
    raw = str(spec_file).strip()
    if not raw:
        return ""
    return pathlib.Path(raw).stem


def parse_spec_run_stem(spec_id: object) -> str:
    """Extract the MS run stem from a Percolator/MS-GF+ SpecId without fragile fixed slicing.

    Handles standard ``<run>_SII_<scan>_...`` (with or without leading ``decoy_``),
    dot-delimited ``<run>.<scan>.<scan>.<charge>``, ``<run>_scan_<n>``, and
    generic trailing numeric tokens.
    """
    raw = str(spec_id).strip()
    if not raw:
        return ""
    if raw.lower().startswith("decoy_"):
        raw = raw[6:]
    if "_SII_" in raw:
        return raw.split("_SII_", 1)[0]
    parts = _SII_SPLIT_RE.split(raw, maxsplit=1)
    if len(parts) == 2:
        return parts[0]
    dot_m = _DOT_PERCOLATOR_RE.match(raw)
    if dot_m:
        return dot_m.group(1)
    scan_m = _SCAN_MARKER_RE.match(raw)
    if scan_m:
        return scan_m.group(1)
    num_m = _TRAILING_NUMERIC_RE.match(raw)
    if num_m:
        return num_m.group(1)
    return pathlib.Path(raw).stem


def is_decoy_spec_id(spec_id: object) -> bool:
    return str(spec_id).strip().lower().startswith("decoy_")


def is_decoy_protein_token(token: str) -> bool:
    low = token.strip().lower()
    return low.startswith(("decoy_", "reverse_contaminant_"))


def has_any_decoy_protein(proteins_cell: object) -> bool:
    tokens = _extract_protein_id_tokens(proteins_cell)
    return any(is_decoy_protein_token(tok) for tok in tokens)


def filter_target_pin_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return strictly target (Label == 1, non-decoy, non-header) PIN rows."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)
    if "ExpMass" in df.columns:
        mask &= df["ExpMass"].astype(str) != "ExpMass"
    if "SpecId" in df.columns:
        spec_str = df["SpecId"].astype(str).str.strip()
        mask &= spec_str != "DefaultDirection"
        mask &= ~spec_str.str.lower().str.startswith("decoy_")
    if "SpecFile" in df.columns:
        mask &= df["SpecFile"].astype(str).str.strip() != "DefaultDirection"
    if "Label" in df.columns:
        labels = pd.to_numeric(df["Label"], errors="coerce")
        mask &= labels == 1
    if "Proteins" in df.columns:
        prot_ok = [not has_any_decoy_protein(val) for val in df["Proteins"].tolist()]
        mask &= pd.Series(prot_ok, index=df.index)
    return df.loc[mask].copy().reset_index(drop=True)


def _safe_norm_pep(raw: object) -> str:
    if raw is None or pd.isna(raw):
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    try:
        return normalize_peptide(text)
    except ValueError:
        return "".join(ch for ch in text if ch.isalpha()).upper()


class PreFiltering:
    """Filter fixed PIN files to exact target proteins from results_04 (BUG-05)."""

    def __init__(self, pin_folder: str | pathlib.Path, results_04: str | pathlib.Path | pd.DataFrame, testing: bool = False):
        self.pinFolder = str(pin_folder)
        pin_dir = pathlib.Path(pin_folder)
        self.pinFiles = sorted(p.name for p in pin_dir.iterdir() if p.is_file()) if pin_dir.is_dir() else []
        self.testing = testing
        self.results = (
            results_04.copy()
            if isinstance(results_04, pd.DataFrame)
            else pd.read_csv(results_04, sep="\t")
        )
        self.__check_testing()
        self.percolatorProteins = (
            self.results["Protein"].tolist() if "Protein" in self.results.columns else []
        )
        self.proteins: list[str] = []
        self.protein_set: set[str] = set()
        self.written_files: list[str] = []

    def __check_testing(self):
        if self.testing:
            self.results = self.results.head(20)

    def filter_proteins(self):
        """Collect exact stripped protein IDs (never regex patterns) from results_04."""
        ordered: list[str] = []
        seen: set[str] = set()
        cols = [c for c in ("Protein", "parent_orf_id", "orf_id") if c in self.results.columns]
        for col in cols:
            for val in self.results[col].tolist():
                for tok in _extract_protein_id_tokens(val):
                    if tok and not is_decoy_protein_token(tok) and tok not in seen:
                        seen.add(tok)
                        ordered.append(tok)
        self.proteins = ordered
        self.protein_set = seen
        return self.proteins

    def filter_pin_files(self, outdir: str | pathlib.Path) -> list[str]:
        """Write exact target-only filtered PIN files into ``outdir`` without regex matching."""
        out_path = pathlib.Path(outdir)
        out_path.mkdir(parents=True, exist_ok=True)
        if not self.protein_set and not self.results.empty:
            self.filter_proteins()

        self.written_files = []
        pin_dir = pathlib.Path(self.pinFolder)
        for filename in self.pinFiles:
            if filename.startswith("filtered_"):
                continue
            if "fixed" not in filename or "pin" not in filename:
                continue
            src_file = pin_dir / filename
            if not src_file.is_file():
                continue
            df = pd.read_csv(src_file, sep="\t")
            target_df = filter_target_pin_df(df)
            if not target_df.empty and "Proteins" in target_df.columns:
                keep_mask = [
                    bool(_extract_protein_id_tokens(val) & self.protein_set)
                    for val in target_df["Proteins"].tolist()
                ]
                filtered_df = target_df.loc[keep_mask].reset_index(drop=True)
            else:
                filtered_df = target_df
            dest = out_path / f"filtered_{filename}"
            filtered_df.to_csv(dest, sep="\t", index=False)
            self.written_files.append(str(dest))
        return self.written_files


class FeatureFishing:
    """Extract strictly 1 target feature row per (SpecFile, ScanNum) from PIN files (BUG-06)."""

    def __init__(self, results: str | pathlib.Path | pd.DataFrame, pin_folder: str | pathlib.Path, testing: bool = False):
        """
        :param results: filetype_results_04.txt (or results_02.txt) DataFrame or path.
        :param pin_folder: directory containing filtered/fixed PIN files.
        """
        self.results = (
            results.copy()
            if isinstance(results, pd.DataFrame)
            else pd.read_csv(results, sep="\t")
        )
        self.testing = testing
        self.__check_testing()
        self.specFiles = self.results["SpecFile"].tolist() if "SpecFile" in self.results.columns else []
        self.scanNum = self.results["ScanNum"].tolist() if "ScanNum" in self.results.columns else []
        self.pinFolder = str(pin_folder)
        pin_dir = pathlib.Path(pin_folder)
        self.pinFiles = sorted(p.name for p in pin_dir.iterdir() if p.is_file()) if pin_dir.is_dir() else []
        self.dataWithFeatures = pd.DataFrame()

    def __check_testing(self):
        if self.testing:
            pass

    def _select_pin_files(self) -> list[pathlib.Path]:
        pin_dir = pathlib.Path(self.pinFolder)
        filtered = [
            pin_dir / f
            for f in self.pinFiles
            if f.startswith("filtered_") and "pin" in f and (pin_dir / f).is_file()
        ]
        if filtered:
            return filtered
        return [
            pin_dir / f
            for f in self.pinFiles
            if "fixed" in f and "pin" in f and (pin_dir / f).is_file()
        ]

    def _build_requested_spectra(self) -> tuple[list[tuple[str, int]], dict[tuple[str, int], set[str]]]:
        ordered_keys: list[tuple[str, int]] = []
        peps_by_key: dict[tuple[str, int], set[str]] = {}
        pep_col = (
            "Fixed Peptides"
            if "Fixed Peptides" in self.results.columns
            else ("Peptide" if "Peptide" in self.results.columns else None)
        )
        pep_vals = self.results[pep_col].tolist() if pep_col is not None else [None] * len(self.specFiles)
        for spec, scan, raw_pep in zip(self.specFiles, self.scanNum, pep_vals):
            if pd.isna(spec) or pd.isna(scan):
                continue
            key = (spec_file_stem(spec), int(float(scan)))
            if key not in peps_by_key:
                ordered_keys.append(key)
                peps_by_key[key] = set()
            norm_p = _safe_norm_pep(raw_pep)
            if norm_p:
                peps_by_key[key].add(norm_p)
        return ordered_keys, peps_by_key

    @staticmethod
    def _candidate_rank_key(row: pd.Series, expected_peps: set[str]) -> tuple[int, float, float, str]:
        pep_match = 0
        if expected_peps and "Peptide" in row.index:
            cand_pep = _safe_norm_pep(row["Peptide"])
            if cand_pep and cand_pep in expected_peps:
                pep_match = 1
        ln_e = float(pd.to_numeric(row.get("lnEValue", float("-inf")), errors="coerce"))
        if pd.isna(ln_e):
            ln_e = float("-inf")
        raw_s = float(pd.to_numeric(row.get("RawScore", float("-inf")), errors="coerce"))
        if pd.isna(raw_s):
            raw_s = float("-inf")
        spec_id = str(row.get("SpecId", ""))
        return (-pep_match, -ln_e, -raw_s, spec_id)

    def add_features(self):
        """Join exact target PIN rows by (run_stem, ScanNr), retaining strictly 1 row per spectrum."""
        ordered_keys, peps_by_key = self._build_requested_spectra()
        requested_scans = {scan for _stem, scan in ordered_keys}
        pin_paths = self._select_pin_files()

        columns: list[str] | None = None
        best_by_key: dict[tuple[str, int], tuple[tuple[int, float, float, str], pd.Series]] = {}

        for pin_path in pin_paths:
            chunk = pd.read_csv(pin_path, sep="\t")
            if columns is None:
                columns = list(chunk.columns)
            target_chunk = filter_target_pin_df(chunk)
            if target_chunk.empty or not requested_scans:
                continue
            scan_series = pd.to_numeric(target_chunk["ScanNr"], errors="coerce")
            target_chunk = target_chunk.loc[scan_series.isin(requested_scans)].copy()
            if target_chunk.empty:
                continue
            target_chunk["_scan_int"] = pd.to_numeric(target_chunk["ScanNr"], errors="coerce").astype(int)
            target_chunk["_run_stem"] = [parse_spec_run_stem(s) for s in target_chunk["SpecId"].tolist()]

            for _, row in target_chunk.iterrows():
                key = (row["_run_stem"], int(row["_scan_int"]))
                if key not in peps_by_key:
                    continue
                clean_row = row.drop(labels=["_scan_int", "_run_stem"])
                rank = self._candidate_rank_key(clean_row, peps_by_key[key])
                prev = best_by_key.get(key)
                if prev is None or rank < prev[0]:
                    best_by_key[key] = (rank, clean_row)

        matched_rows = [best_by_key[k][1] for k in ordered_keys if k in best_by_key]
        if matched_rows:
            self.dataWithFeatures = pd.DataFrame(matched_rows).reset_index(drop=True)
        else:
            if columns is None:
                from ..model import CANONICAL_17_FEATURES

                columns = ["SpecId", "Label", "ScanNr", *CANONICAL_17_FEATURES, "Peptide", "Proteins"]
            self.dataWithFeatures = pd.DataFrame(columns=columns)
        return self

    def save_table(self, output: str | pathlib.Path):
        out_path = pathlib.Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataWithFeatures.to_csv(out_path, sep="\t", index=False)
        return self
