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


import pandas as pd

from .formatdata import parse_psmid


class TSVChunks(object):
    def __init__(self, folder, filetype):
        self.folder = folder
        self.filetype = filetype
        self.percDir = f'{self.folder}/post_perc'
        self.df = pd.read_csv(f'{self.percDir}/{self.filetype}_utps.txt', sep='\t')
        if not self.df.empty and "PSMId" in self.df.columns:
            self.df = self.df[self.df["PSMId"].astype(str).str.contains("PSMId", na=False) == False]
        self.scans = self.__get_scans()

    def __get_scans(self):
        if self.df.empty or "PSMId" not in self.df.columns:
            return set()
        scans = set()
        for psm in self.df["PSMId"].tolist():
            _, scan_num = parse_psmid(str(psm))
            scans.add(scan_num)
        return scans

    def __filter_scans(self, df):
        scan_num = pd.to_numeric(df["ScanNum"], errors="coerce")
        return df[scan_num.isin(self.scans)]

    def filter_search(self):
        chunk_size = 10**6
        frames = []
        columns = None
        for chunk in pd.read_csv(f'{self.percDir}/{self.filetype}_search.tsv', sep='\t', chunksize=chunk_size):
            if columns is None:
                columns = chunk.columns
            filtered = self.__filter_scans(chunk)
            if not filtered.empty:
                frames.append(filtered)
        if frames:
            out_df = pd.concat(frames, ignore_index=True)
        else:
            out_df = pd.DataFrame(columns=columns if columns is not None else [])
        out_df.to_csv(f'{self.percDir}/{self.filetype}_chunk_search.tsv', sep='\t', index=False)
        return self

