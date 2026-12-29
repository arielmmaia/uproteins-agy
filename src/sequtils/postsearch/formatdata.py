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


import re
from typing import Iterable, Optional

import pandas as pd

from ...schema import normalize_peptide


_KNOWN_DB_SUFFIXES = (
    "_genome_database",
    "_transcriptome_database",
    "_Genome_decoy",
    "_Transcriptome_decoy",
    "_database",
)


def parse_psmid(psmid: str, known_spec_files: Optional[Iterable[str]] = None) -> tuple[str, int]:
    """Parse ``(SpecFile, ScanNum)`` from a Percolator/msgf2pin ``PSMId``.

    Handles arbitrary database tokens between the mzML stem and ``_SII_``
    (e.g. ``sample1_genome_database_SII_96_1_96_2_1`` -> ``('sample1.mzML', 96)``)
    as well as standard ``sample1_SII_96_1_96_2_1``.
    """
    raw = str(psmid).strip()
    if raw.startswith("decoy_"):
        raw = raw[6:]

    sii_match = re.search(r"_SII_(\d+)(?:_(\d+)_(\d+))?", raw)
    if not sii_match:
        raise ValueError(f"Cannot parse SpecFile/ScanNum from PSMId: {psmid!r}")

    prefix = raw[: sii_match.start()]
    # MS-GF+/msgf2pin layout: <prefix>_SII_<sii>_<rank>_<scan>_<charge>_<rank>
    scan_str = sii_match.group(3) or sii_match.group(1)
    scan_num = int(scan_str)

    # First check against known SpecFile stems from MS-GF+ TSV (longest match first)
    if known_spec_files:
        candidates = sorted(
            {sf for sf in known_spec_files if sf},
            key=lambda sf: len(sf),
            reverse=True,
        )
        for sf in candidates:
            stem = re.sub(r"\.mzml$", "", sf, flags=re.IGNORECASE)
            if prefix == stem or prefix.startswith(f"{stem}_"):
                return sf, scan_num

    # Fallback: strip known database suffixes cleanly
    cleaned = prefix
    for suffix in _KNOWN_DB_SUFFIXES:
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    spec_file = cleaned if cleaned.lower().endswith(".mzml") else f"{cleaned}.mzML"
    return spec_file, scan_num


class LinkData(object):
    def __init__(self, cat_msgf, peptide):
        """Link concatenated MS-GF+ TSV results (``cat_msgf``) with Percolator UTP output (``peptide``)."""
        self.catDataFrame = pd.read_csv(cat_msgf, sep="\t")
        # Normalize leading '#' on MS-GF+ header '#SpecFile' without hardcoding column count
        self.catDataFrame.columns = [
            col.lstrip("#") if col.startswith("#") else col
            for col in self.catDataFrame.columns
        ]

        self.peptideDataFrame = pd.read_csv(peptide, sep="\t")
        if not self.peptideDataFrame.empty and "PSMId" in self.peptideDataFrame.columns:
            self.peptideDataFrame = self.peptideDataFrame[
                self.peptideDataFrame["PSMId"].astype(str) != "PSMId"
            ].copy()
        self.pepIds = (
            self.peptideDataFrame["PSMId"].tolist()
            if "PSMId" in self.peptideDataFrame.columns
            else []
        )
        self.__get_peptide_scans()
        self.joinedDataFrame = pd.DataFrame(columns=self.catDataFrame.columns)

    def __get_peptide_scans(self):
        """Extract exact (SpecFile, ScanNum) keys from Percolator PSMIds."""
        known_files = (
            self.catDataFrame["SpecFile"].dropna().astype(str).unique().tolist()
            if "SpecFile" in self.catDataFrame.columns
            else []
        )
        scans: list[int] = []
        files: list[str] = []
        for psm in self.pepIds:
            spec_file, scan_num = parse_psmid(psm, known_spec_files=known_files)
            files.append(spec_file)
            scans.append(scan_num)
        self.peptideDataFrame = self.peptideDataFrame.copy()
        self.peptideDataFrame["file"] = files
        self.peptideDataFrame["scanNumber"] = scans

    def filter_msgf(self, output):
        """Join MS-GF+ TSV rows against Percolator hits on exact (SpecFile, ScanNum[, normalized peptide])."""
        msgf = self.catDataFrame.copy()
        if msgf.empty or self.peptideDataFrame.empty:
            self.joinedDataFrame = msgf.iloc[0:0].copy()
            self.joinedDataFrame.to_csv(f"{output}.tsv", sep="\t", index=False)
            return self

        # Exclude both lowercase decoy_ and capitalized Decoy entries (BUG-14B)
        if "Protein" in msgf.columns:
            msgf = msgf[~msgf["Protein"].astype(str).str.contains("decoy", case=False, na=False)].copy()

        msgf["ScanNum"] = pd.to_numeric(msgf["ScanNum"], errors="coerce")
        msgf = msgf.dropna(subset=["ScanNum"]).copy()
        msgf["ScanNum"] = msgf["ScanNum"].astype(int)

        keys = pd.DataFrame({
            "SpecFile": self.peptideDataFrame["file"].astype(str),
            "ScanNum": pd.to_numeric(self.peptideDataFrame["scanNumber"], errors="coerce").astype(int),
        })

        join_cols = ["SpecFile", "ScanNum"]
        pep_col_perc = "peptide" if "peptide" in self.peptideDataFrame.columns else None
        if pep_col_perc is not None and "Peptide" in msgf.columns:
            keys["_pep_norm"] = [
                normalize_peptide(str(p)) for p in self.peptideDataFrame[pep_col_perc].tolist()
            ]
            msgf["_pep_norm"] = [
                normalize_peptide(str(p)) for p in msgf["Peptide"].tolist()
            ]
            join_cols.append("_pep_norm")

        keys = keys.drop_duplicates()
        joined = msgf.merge(keys, on=join_cols, how="inner")
        if "_pep_norm" in joined.columns:
            joined = joined.drop(columns=["_pep_norm"])
        self.joinedDataFrame = joined.drop_duplicates()
        self.joinedDataFrame.to_csv(f"{output}.tsv", sep="\t", index=False)
        return self