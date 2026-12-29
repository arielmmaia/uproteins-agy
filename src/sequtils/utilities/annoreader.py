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


def _parse_gff3_attr_id(attr_str: str) -> str:
    """Parse organism-agnostic identifier from a GFF3/GTF attributes column."""
    kv: dict[str, str] = {}
    for item in str(attr_str).split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            kv[k.strip()] = v.strip()
        elif " " in item:
            k, v = item.split(" ", 1)
            kv[k.strip()] = v.strip().strip('"')
    for key in ("locus_tag", "Name", "ID", "gene_id", "transcript_id"):
        if kv.get(key):
            return kv[key]
    return str(attr_str).strip()


class GFFReader:
    """Organism- and annotator-agnostic GTF/GFF3 reader (BUG-25)."""

    _GFF_COLS = (
        "seqname",
        "source",
        "feature",
        "start",
        "end",
        "score",
        "strand",
        "frame",
        "attributes",
    )

    def __init__(self, orf_db=None, refseq=None, gff=None):
        self.db = orf_db
        self.refseq = refseq
        self.gff = gff

    def find_novel(self):
        """Separate StringTie GTF transcripts into novel and reference-annotated DataFrames."""
        if self.gff is None:
            return None
        df = pd.read_csv(self.gff, sep="\t", comment="#", header=None, names=self._GFF_COLS)
        attrs = df["attributes"].astype(str)
        novel = df[(~attrs.str.contains("ref_gene_id", regex=False)) & (df["source"] == "StringTie")].copy()
        ref = df[attrs.str.contains("ref_gene_id", regex=False) | (df["source"] != "StringTie")].copy()
        novel_ids, ref_ids = self.__remove_unused_cols(novel, ref)
        novel.insert(0, "name", novel_ids)
        ref.insert(0, "name", ref_ids)
        return novel, ref

    def find_annotated(self):
        """Return annotated CDS records from any GFF3/GTF source (RefSeq, Prokka, Bakta, etc.)."""
        if self.refseq is None:
            return None
        df = pd.read_csv(self.refseq, sep="\t", comment="#", header=None, names=self._GFF_COLS)
        df = df[df["feature"] == "CDS"].copy().reset_index(drop=True)
        ids = self.__rename_anno(df)
        df.insert(0, "name", ids)
        return df

    def find_annotated_rna(self):
        """Return annotated CDS records for transcriptome annotation comparison."""
        return self.find_annotated()

    @staticmethod
    def __rename_anno(df: pd.DataFrame) -> list[str]:
        return [_parse_gff3_attr_id(a) for a in df["attributes"].tolist()]

    def __remove_unused_cols(self, novel: pd.DataFrame, ref: pd.DataFrame):
        cols = ["start", "end", "attributes"]
        novel_ids = self.__rename_attributes(novel[cols]["attributes"].tolist())
        ref_ids = self.__rename_attributes(ref[cols]["attributes"].tolist())
        return novel_ids, ref_ids

    @staticmethod
    def __rename_attributes(attributes: list[str]) -> list[str]:
        ids: list[str] = []
        for raw in attributes:
            kv: dict[str, str] = {}
            for item in str(raw).split(";"):
                item = item.strip()
                if " " in item:
                    k, v = item.split(" ", 1)
                    kv[k.strip()] = v.strip().strip('"')
            ids.append(kv.get("ref_gene_id") or kv.get("gene_id") or kv.get("transcript_id") or "")
        return ids