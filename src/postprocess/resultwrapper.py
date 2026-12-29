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


import pathlib
import re
from typing import Optional

import pandas as pd

from ..schema import ORFCatalog, adapt_to_legacy_columns
from ..sequtils.locus import parse_transcript_orf_id, project_transcript_to_genome
from ..sequtils.utilities import check_dir

_ORF_COORD_SUFFIX_RE = re.compile(r"_\d+-\d+(?:_(?:forward|reverse|[+-])?)?$")


class ResultsWrapper(object):
    def __init__(
        self,
        df,
        folder,
        filetype,
        catalog_path: Optional[str | pathlib.Path] = None,
        legacy_columns: bool = False,
        string_dict: Optional[dict] = None,
    ):
        self.df = pd.read_csv(df, sep='\t')
        self.folder = folder
        self.filetype = filetype
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path is not None else None
        self.legacy_columns = bool(legacy_columns)
        self.string_dict = string_dict or {}
        self.resultsFolder = f'{folder}/Results'
        check_dir(self.resultsFolder)

    def _load_catalog_index(self):
        if self.catalog_path is not None and self.catalog_path.is_file():
            return ORFCatalog(self.catalog_path).read_index()
        return {}

    def __get_orf_names(self):
        source_col = "Extended ORF" if "Extended ORF" in self.df.columns else "Protein"
        selected = self.df[source_col].tolist()
        return [
            _ORF_COORD_SUFFIX_RE.sub("", str(orf).strip()).replace("__", "_")
            for orf in selected
        ]

    def _project_transcript_extended_coords(self) -> Optional[list[str]]:
        if not self.string_dict or "Extended ORF" not in self.df.columns:
            return None
        projected: list[str] = []
        existing = (
            self.df["Genome Coordinates"].astype(str).tolist()
            if "Genome Coordinates" in self.df.columns
            else [""] * len(self.df)
        )
        ext_coords = (
            self.df["Extended Coordinates"].astype(str).tolist()
            if "Extended Coordinates" in self.df.columns
            else [""] * len(self.df)
        )
        for idx, orf_id in enumerate(self.df["Extended ORF"].astype(str).tolist()):
            tx_id, orf_s, orf_e = parse_transcript_orf_id(orf_id)
            if (orf_s is None or orf_e is None) and "-" in ext_coords[idx]:
                parts = ext_coords[idx].split("-", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    orf_s, orf_e = int(parts[0]), int(parts[1])
            tx_orf = self.string_dict.get(tx_id) if tx_id is not None else None
            if tx_orf is not None and orf_s is not None and orf_e is not None:
                g_start, g_end = project_transcript_to_genome(
                    tx_start=tx_orf.start,
                    tx_end=tx_orf.end,
                    tx_strand=tx_orf.strand,
                    orf_start=orf_s,
                    orf_end=orf_e,
                )
                projected.append(f"{g_start}-{g_end}")
            else:
                projected.append(existing[idx])
        return projected

    def reformat(self, pre_validation=True):
        catalog_index = self._load_catalog_index()
        pattern = "pre_validation" if pre_validation else "post_validation"
        out_path = f'{self.resultsFolder}/{self.filetype}_{pattern}_results.txt'

        if catalog_index:
            # Contract 1 catalog-backed path: resolve canonical fields by exact orf_id (no split("_"))
            id_col = "orf_id" if "orf_id" in self.df.columns else (
                "Extended ORF" if "Extended ORF" in self.df.columns else "Protein"
            )
            df = self.df.copy()
            orf_ids = df[id_col].astype(str).tolist()
            matched = [catalog_index.get(oid) for oid in orf_ids]
            df["orf_id"] = orf_ids
            if "aa_seq" not in df.columns:
                seq_col = "Extended Sequence" if "Extended Sequence" in df.columns else "ORF Sequence"
                df["aa_seq"] = [
                    rec.aa_seq if rec is not None else str(df[seq_col].iloc[i])
                    for i, rec in enumerate(matched)
                ]
            df["contig"] = [rec.contig if rec is not None else None for rec in matched]
            df["strand"] = [rec.strand if rec is not None else None for rec in matched]
            df["genome_start"] = [rec.genome_start if rec is not None else None for rec in matched]
            df["genome_end"] = [rec.genome_end if rec is not None else None for rec in matched]
            df["genome_stop_coord"] = [rec.genome_stop_coord if rec is not None else None for rec in matched]
            if self.legacy_columns:
                df = adapt_to_legacy_columns(df)
            self.df = df
            self.df.to_csv(out_path, sep='\t', index=False)
            return self

        # Legacy table path (preserved when no ORFCatalog is present)
        new_names = self.__get_orf_names()
        is_transcriptome = str(self.filetype).lower() == "transcriptome"
        projected_genome_coords = self._project_transcript_extended_coords() if is_transcriptome else None

        drop_candidates = ['ORF Sequence', 'Protein', 'Fixed Peptides', 'Extended ORF']
        # BUG-08B: Never drop true genomic "Genome Coordinates" for transcriptome rows.
        if not is_transcriptome and "Extended Coordinates" in self.df.columns:
            drop_candidates.append('Genome Coordinates')
        to_remove = [c for c in drop_candidates if c in self.df.columns]
        self.df = self.df.drop(columns=to_remove)

        rename_map = {'Extended Sequence': 'Protein sequence'}
        if is_transcriptome:
            if 'Extended Coordinates' in self.df.columns:
                rename_map['Extended Coordinates'] = 'Transcript Coordinates'
            if projected_genome_coords is not None:
                self.df["Genome Coordinates"] = projected_genome_coords
        else:
            if 'Extended Coordinates' in self.df.columns:
                rename_map['Extended Coordinates'] = 'Genome Coordinates'

        self.df = self.df.rename(columns=rename_map)
        self.df.insert(min(1, len(self.df.columns)), "ORF name", new_names)
        self.df.to_csv(out_path, sep='\t', index=False)
        return self
