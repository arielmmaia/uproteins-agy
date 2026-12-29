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
from typing import Optional

import pandas as pd

from ..schema import ORFCatalog, adapt_to_legacy_columns
from ..sequtils.utilities import check_dir


class ResultsWrapper(object):
    def __init__(
        self,
        df,
        folder,
        filetype,
        catalog_path: Optional[str | pathlib.Path] = None,
        legacy_columns: bool = False,
    ):
        self.df = pd.read_csv(df, sep='\t')
        self.folder = folder
        self.filetype = filetype
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path is not None else None
        self.legacy_columns = bool(legacy_columns)
        self.resultsFolder = f'{folder}/Results'
        check_dir(self.resultsFolder)

    def _load_catalog_index(self):
        if self.catalog_path is not None and self.catalog_path.is_file():
            return ORFCatalog(self.catalog_path).read_index()
        return {}

    def __get_orf_names(self):
        new_names = []
        source_col = "Extended ORF" if "Extended ORF" in self.df.columns else "Protein"
        selected = self.df[source_col].tolist()
        for orf in selected:
            parts = str(orf).split("_")
            new = '_'.join(parts[:-2]).replace('__', '_') if len(parts) > 2 else str(orf)
            new_names.append(new)
        return new_names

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
        to_remove = [
            c for c in ('ORF Sequence', 'Protein', 'Fixed Peptides', 'Extended ORF', 'Genome Coordinates')
            if c in self.df.columns
        ]
        self.df = self.df.drop(columns=to_remove)
        self.df = self.df.rename(columns={
            'Extended Sequence': 'Protein sequence',
            'Extended Coordinates': 'Genome Coordinates',
        })
        self.df.insert(min(1, len(self.df.columns)), "ORF name", new_names)
        self.df.to_csv(out_path, sep='\t', index=False)
        return self
