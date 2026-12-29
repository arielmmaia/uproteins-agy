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


def _is_transcriptome_enabled(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().upper() in {"YES", "Y", "TRUE", "1"}


class ResultsSummarizer:
    """Summarize pre- and post-validation Genome and Transcriptome results (BUG-20A)."""

    def __init__(self, transcriptome: bool | str | None):
        self.transcriptomeResults = "Transcriptome/Results"
        self.genomeResults = "Genome/Results"
        self.transcriptome = _is_transcriptome_enabled(transcriptome)

        self.outfile: dict[str, list[object]] = {
            "ORFs": [],
            "Unique loci": [],
            "Unique microprotein sequences": [],
            "RBS": [],
            "Subset": [],
        }

    def get_results(self):
        subsets = {
            "Genome LC": f"{self.genomeResults}/genome_pre_validation_results.txt",
            "Genome HC": f"{self.genomeResults}/genome_post_validation_results.txt",
        }
        if self.transcriptome:
            subsets["Transcriptome LC"] = (
                f"{self.transcriptomeResults}/transcriptome_pre_validation_results.txt"
            )
            subsets["Transcriptome HC"] = (
                f"{self.transcriptomeResults}/transcriptome_post_validation_results.txt"
            )

        for subset, path in subsets.items():
            counter = self.count_orfs(file=path)
            self.outfile["ORFs"].append(len(counter["orfs"]))
            self.outfile["Unique loci"].append(len(counter["loci"]))
            self.outfile["Unique microprotein sequences"].append(len(counter["seqs"]))
            self.outfile["RBS"].append(len(counter["shines"]))
            self.outfile["Subset"].append(subset)

    @staticmethod
    def count_orfs(file: str | pathlib.Path) -> dict[str, list[object]]:
        counter: dict[str, list[object]] = {"orfs": [], "loci": [], "seqs": [], "shines": []}
        df = pd.read_csv(file, sep="\t")
        if df.empty:
            return counter

        orf_col = next((c for c in ("orf_id", "ORF name", "Extended ORF") if c in df.columns), None)
        seq_col = next(
            (c for c in ("aa_seq", "Protein sequence", "Extended Sequence") if c in df.columns),
            None,
        )
        if orf_col is None or seq_col is None:
            raise KeyError(
                f"Expected ORF and sequence columns in {file}, found columns: {list(df.columns)}"
            )

        orfs = df[orf_col].tolist()
        seqs = df[seq_col].tolist()
        shines = (
            df["Shine Dalgarno"].tolist()
            if "Shine Dalgarno" in df.columns
            else [None] * len(df)
        )
        has_locus_cols = all(c in df.columns for c in ("contig", "strand", "genome_stop_coord"))
        loci_vals = (
            list(zip(df["contig"].tolist(), df["strand"].tolist(), df["genome_stop_coord"].tolist()))
            if has_locus_cols
            else orfs
        )

        seen_orfs: set[object] = set()
        seen_loci: set[object] = set()
        seen_seqs: set[object] = set()
        for orf, locus, seq, shine in zip(orfs, loci_vals, seqs, shines):
            if orf not in seen_orfs:
                seen_orfs.add(orf)
                counter["orfs"].append(orf)
                if pd.notna(shine) and "Present" in str(shine):
                    counter["shines"].append(str(shine))
            if locus not in seen_loci:
                seen_loci.add(locus)
                counter["loci"].append(locus)
            if pd.notna(seq) and seq not in seen_seqs:
                seen_seqs.add(seq)
                counter["seqs"].append(seq)
        return counter

    def save(self, output: str | pathlib.Path = "summarized_results.txt"):
        df = pd.DataFrame(data=self.outfile)
        df.to_csv(output, sep="\t", index=False)