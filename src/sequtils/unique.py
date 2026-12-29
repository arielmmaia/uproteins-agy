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

from .postsearch import Peptide


class PercolatorUTP(object):
    def __init__(self, coord_df=None, pep=1.0, qvalue=0.01):
        """ 'coord_df' must be a data frame created by get_coords() method from either GenomeCoordinates or
        GenomeCoordinatesRNA classes. """
        self.df = pd.read_csv(coord_df, sep="\t")
        if not self.df.empty:
            self.df = self.df[self.df["Genome Coordinates"].astype(str).str.contains("not found", na=False) == False]
            self.df = self.df[self.df["proteinIds"].astype(str).str.contains("ORF", na=False)]
            self.df = self.df[self.df["Genome Coordinates"].astype(str) != "Genome Coordinates"]
            self.df = self.df[
                self.df["proteinIds"].astype(str).str.contains("_ANNO|_CONTAM|decoy_", case=False, na=False) == False
            ]
            if "q-value" in self.df.columns:
                q_num = pd.to_numeric(self.df["q-value"], errors="coerce")
                self.df = self.df[q_num <= float(qvalue)]
            if "posterior_error_prob" in self.df.columns:
                pep_num = pd.to_numeric(self.df["posterior_error_prob"], errors="coerce")
                self.df = self.df[pep_num <= float(pep)]
        self.coordinates = self.df["Genome Coordinates"].tolist() if not self.df.empty else []
        self.peptides = self.df["peptide"].tolist() if not self.df.empty else []
        self.unique = []

    def get_utps(self):
        self.unique = []
        for pepseq, coords in zip(self.peptides, self.coordinates):
            coordinates = [c.strip() for c in str(coords).split(",") if "-" in c]
            peptide = Peptide(pepseq)
            if 0 < len(coordinates) < 10:
                for coord_str in coordinates:
                    parts = coord_str.split("-")
                    s, e = int(parts[0]), int(parts[1])
                    lo, hi = (s, e) if s <= e else (e, s)
                    peptide.add_spec(lo, hi)
                    peptide.check_loci()
                self.unique.append(bool(peptide.unique))
            else:
                self.unique.append(False)
        return self

    def save_table(self, output='unique_peptides', keep='all'):
        out_df = self.df.copy()
        if "Unique Peptide" in out_df.columns:
            out_df["Unique Peptide"] = self.unique
        else:
            insert_idx = min(6, len(out_df.columns))
            out_df.insert(insert_idx, "Unique Peptide", self.unique)
        if keep == 'unique':
            out_df = out_df[out_df["Unique Peptide"] == True]
        self.df = out_df
        out_df.to_csv(f'{output}.txt', sep="\t", index=False)
        return self




