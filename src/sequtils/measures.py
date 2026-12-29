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

import pandas as pd


def _is_novel_protein_entry(protein_ids: object) -> bool:
    tokens = [t.strip() for t in str(protein_ids).replace(";", ",").split(",") if t.strip()]
    if not tokens:
        return False
    has_orf = any("ORF" in tok for tok in tokens)
    has_excluded = any(
        ("_ANNO" in tok) or ("_CONTAM" in tok) or tok.lower().startswith("decoy_")
        for tok in tokens
    )
    return has_orf and not has_excluded


class StillCounting:
    """Organism-agnostic ORF counter for Percolator PSM tables (BUG-25)."""

    def __init__(self, genome_df, transcriptome_df, qvalue: float = 0.01, pep: float = 0.01):
        self.genomeDataFrame = self._filter_df(pd.read_csv(genome_df, sep="\t"), qvalue, pep)
        self.transcriptomeDataFrame = self._filter_df(
            pd.read_csv(transcriptome_df, sep="\t"), qvalue, pep
        )
        self.genomeProteins = self.genomeDataFrame["proteinIds"].tolist()
        self.transcriptomeProteins = self.transcriptomeDataFrame["proteinIds"].tolist()

    @staticmethod
    def _filter_df(df: pd.DataFrame, qvalue: float, pep: float) -> pd.DataFrame:
        if df.empty:
            return df
        mask = (
            (pd.to_numeric(df["q-value"], errors="coerce") < qvalue)
            & (pd.to_numeric(df["posterior_error_prob"], errors="coerce") < pep)
            & pd.Series(
                [_is_novel_protein_entry(p) for p in df["proteinIds"].tolist()],
                index=df.index,
            )
        )
        return df.loc[mask].copy()

    @staticmethod
    def __count_total(subset):
        orfs: list[str] = []
        seen: set[str] = set()
        for proteins in subset:
            for protein in str(proteins).split(","):
                tok = protein.strip()
                if tok and tok not in seen:
                    seen.add(tok)
                    orfs.append(tok)
        return len(orfs)

    @staticmethod
    def __count_single(subset):
        """Counts only a single ORF per peptide identification, excluding alternative start codons."""
        seen: set[str] = set()
        for proteins in subset:
            tok = str(proteins).split(",")[0].strip()
            if tok:
                seen.add(tok)
        return len(seen)

    def count_orfs(self):
        genome_total = self.__count_total(self.genomeProteins)
        transcriptome_total = self.__count_total(self.transcriptomeProteins)
        genome_single = self.__count_single(self.genomeProteins)
        transcriptome_single = self.__count_single(self.transcriptomeProteins)
        print(
            f"__Total ORFs including alternative start codons__\nGenome: {genome_total}\n"
            f"Transcriptome: {transcriptome_total}\n__Total ORFs excluding alternative start codons__\n"
            f"Genome: {genome_single}\nTranscriptome: {transcriptome_single}"
        )
        return self
