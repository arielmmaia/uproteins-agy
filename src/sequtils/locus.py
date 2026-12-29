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

import re

import pandas as pd

from .orflib import ORF, ORFCollection

GFF_COLUMNS = ['seqname', 'source', 'feature', 'start', 'end', 'score', 'strand', 'frame', 'attributes']


def parse_gff3_attributes(attr_str: str) -> dict[str, str]:
    """Parse semicolon-delimited GFF3 ``key=value`` attributes safely."""
    attrs: dict[str, str] = {}
    for token in str(attr_str).split(";"):
        token = token.strip()
        if not token or "=" not in token:
            continue
        key, val = token.split("=", 1)
        attrs[key.strip()] = val.strip()
    return attrs


def parse_gtf_attributes(attr_str: str) -> dict[str, str]:
    """Parse semicolon-delimited GTF ``key "value"`` attributes safely."""
    attrs: dict[str, str] = {}
    for token in str(attr_str).split(";"):
        token = token.strip()
        if not token:
            continue
        m = re.match(r'^(\S+)\s+"([^"]*)"$', token)
        if m:
            attrs[m.group(1)] = m.group(2)
        elif "=" in token:
            key, val = token.split("=", 1)
            attrs[key.strip()] = val.strip().strip('"')
        else:
            parts = token.split(None, 1)
            if len(parts) == 2:
                attrs[parts[0]] = parts[1].strip('"')
    return attrs


def _read_gff_table(gff_path) -> pd.DataFrame:
    """Read a GFF3/GTF file skipping '#' comment lines without mutating the file."""
    if gff_path is None:
        return pd.DataFrame(columns=GFF_COLUMNS)
    rows = []
    with open(gff_path, "r") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            if parts[0] == "seqname" and parts[3] == "start":
                continue
            rows.append(parts[:9])
    if not rows:
        return pd.DataFrame(columns=GFF_COLUMNS)
    df = pd.DataFrame(rows, columns=GFF_COLUMNS)
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["start", "end"]).copy()
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    return df


class RefSeqGFF:
    def __init__(self, gff=None):
        self.gff = gff

    def __read_gff(self):
        if self.gff is None:
            return ORFCollection()
        df = _read_gff_table(self.gff)
        if df.empty:
            return ORFCollection()
        df = df[df["feature"].astype(str) != "region"].copy()
        orf_list = []
        for _, row in df.iterrows():
            attrs = parse_gff3_attributes(row["attributes"])
            if not attrs:
                attrs = parse_gtf_attributes(row["attributes"])
            # Prefer canonical gene/locus/protein identifiers; never slice fixed offsets
            candidates = []
            for key in ("locus_tag", "Name", "gene", "ID", "protein_id", "gene_id", "transcript_id"):
                val = attrs.get(key)
                if val:
                    candidates.append(val)
            if not candidates:
                continue
            primary = candidates[0]
            orf = ORF(
                name=primary,
                start=int(row["start"]),
                end=int(row["end"]),
                strand=str(row["strand"]),
                chromosome=str(row["seqname"]),
            )
            orf.aliases = candidates
            orf_list.append(orf)
        return ORFCollection().add_orfs(orf_list)

    def get_dict(self):
        orfs = self.__read_gff()
        orf_dict = {}
        for orf in orfs:
            for key in getattr(orf, "aliases", [orf.name]):
                if key not in orf_dict:
                    orf_dict[key] = orf
        return orf_dict


class StringTieGFF:
    """Non-mutating StringTie GTF parser preserving full transcript/isoform IDs (BUG-21B1/B2)."""

    def __init__(self, gff):
        self.gff = gff

    def __read_gff(self):
        df = _read_gff_table(self.gff)
        if df.empty:
            return ORFCollection()
        tx_df = df[df["feature"] == "transcript"].copy()
        if not tx_df.empty:
            orf_list = []
            for _, row in tx_df.iterrows():
                attrs = parse_gtf_attributes(row["attributes"])
                tx_id = attrs.get("transcript_id") or attrs.get("ID") or attrs.get("gene_id")
                if not tx_id:
                    continue
                orf = ORF(
                    name=tx_id,
                    start=int(row["start"]),
                    end=int(row["end"]),
                    strand=str(row["strand"]),
                    chromosome=str(row["seqname"]),
                )
                orf_list.append(orf)
            return ORFCollection().add_orfs(orf_list)

        exon_df = df[df["feature"] == "exon"].copy()
        grouped: dict[str, dict[str, object]] = {}
        for _, row in exon_df.iterrows():
            attrs = parse_gtf_attributes(row["attributes"])
            tx_id = attrs.get("transcript_id") or attrs.get("ID") or attrs.get("gene_id")
            if not tx_id:
                continue
            s, e = int(row["start"]), int(row["end"])
            if tx_id not in grouped:
                grouped[tx_id] = {
                    "start": min(s, e),
                    "end": max(s, e),
                    "strand": str(row["strand"]),
                    "chromosome": str(row["seqname"]),
                }
            else:
                grouped[tx_id]["start"] = min(int(grouped[tx_id]["start"]), s, e)
                grouped[tx_id]["end"] = max(int(grouped[tx_id]["end"]), s, e)
        orf_list = [
            ORF(
                name=tx_id,
                start=int(meta["start"]),
                end=int(meta["end"]),
                strand=str(meta["strand"]),
                chromosome=str(meta["chromosome"]),
            )
            for tx_id, meta in grouped.items()
        ]
        return ORFCollection().add_orfs(orf_list)

    def get_dict(self):
        orfs = self.__read_gff()
        orf_dict = {}
        for orf in orfs:
            orf_dict[orf.name] = orf
        return orf_dict


_TORF_COORD_RE = re.compile(
    r"^(?:decoy_)?tORF_(.+?)_(\d+)(?:_extended)?_(\d+)-(\d+)(?:_(?:forward|reverse|[+-])?)?$"
)
_GORF_COORD_RE = re.compile(
    r"^(?:decoy_)?gORF_.*_(\d+)-(\d+)(?:_(?:forward|reverse|[+-])?)?$"
)


def project_transcript_to_genome(
    tx_start: int,
    tx_end: int,
    tx_strand: str,
    orf_start: int,
    orf_end: int,
) -> tuple[int, int]:
    """Project 1-based closed transcript-relative ORF coordinates onto 1-based closed genomic coordinates.

    For ``+`` (and unstranded ``.``) transcripts:
        genome_start = tx_start + orf_lo - 1
        genome_end   = tx_start + orf_hi - 1
    For ``-`` (``reverse``) transcripts:
        genome_start = tx_end - orf_hi + 1
        genome_end   = tx_end - orf_lo + 1
    Always returns ``(genome_start, genome_end)`` with ``genome_start <= genome_end``.
    """
    tx_lo = min(int(tx_start), int(tx_end))
    tx_hi = max(int(tx_start), int(tx_end))
    orf_lo = min(int(orf_start), int(orf_end))
    orf_hi = max(int(orf_start), int(orf_end))
    strand = str(tx_strand or "+").strip().lower()
    if strand in {"-", "reverse"}:
        genome_start = tx_hi - orf_hi + 1
        genome_end = tx_hi - orf_lo + 1
    else:
        genome_start = tx_lo + orf_lo - 1
        genome_end = tx_lo + orf_hi - 1
    return (min(genome_start, genome_end), max(genome_start, genome_end))


def parse_transcript_orf_id(protein: str) -> tuple[str | None, int | None, int | None]:
    """Parse ``tORF_<transcript_id>_<num>_<start>-<end>_`` preserving full isoform/underscore IDs."""
    clean = str(protein).strip().split("(")[0].strip()
    m = _TORF_COORD_RE.match(clean)
    if not m:
        return (None, None, None)
    return (m.group(1), int(m.group(3)), int(m.group(4)))


def parse_genome_orf_coords(protein: str) -> tuple[int | None, int | None]:
    """Parse ``gORF_<contig>_<num>_<start>-<end>_<strand>`` safely even when contig contains '_'."""
    clean = str(protein).strip().split("(")[0].strip()
    m = _GORF_COORD_RE.match(clean)
    if not m:
        return (None, None)
    s, e = int(m.group(1)), int(m.group(2))
    return (min(s, e), max(s, e))


class GenomeCoordinatesRNA:
    """Project transcriptome ORF coordinates onto 1-based closed genomic coordinates (BUG-08A)."""

    def __init__(self, psm_table, string_dict, ref_dict=None, catalog_index=None):
        """``string_dict`` is returned by ``StringTieGFF.get_dict()``."""
        self.psm = pd.read_csv(psm_table, sep='\t')
        self.ids = self.psm["proteinIds"].tolist()
        self.stringTieDict = string_dict or {}
        self.refSeqDict = ref_dict or {}
        self.catalog_index = catalog_index or {}
        self.coordinates = []

    def get_proteins(self):
        self.coordinates = []
        for entry_list in self.ids:
            proteins = [p.strip() for p in str(entry_list).split(",") if p.strip()]
            coord_parts = []
            for protein in proteins:
                clean = protein.split("(")[0].strip()
                if clean in self.catalog_index:
                    rec = self.catalog_index[clean]
                    coord_parts.append(f"{rec.genome_start}-{rec.genome_end}")
                    continue

                if 'ORF' in clean:
                    tx_id, orf_start, orf_end = parse_transcript_orf_id(clean)
                    tx_orf = self.stringTieDict.get(tx_id) if tx_id is not None else None
                    if tx_orf is not None and orf_start is not None and orf_end is not None:
                        g_start, g_end = project_transcript_to_genome(
                            tx_start=tx_orf.start,
                            tx_end=tx_orf.end,
                            tx_strand=tx_orf.strand,
                            orf_start=orf_start,
                            orf_end=orf_end,
                        )
                        coord_parts.append(f"{g_start}-{g_end}")
                    else:
                        coord_parts.append("not found")
                else:
                    if clean in self.refSeqDict:
                        orf = self.refSeqDict[clean]
                        lo = min(int(orf.start), int(orf.end))
                        hi = max(int(orf.start), int(orf.end))
                        coord_parts.append(f"{lo}-{hi}")
                    else:
                        coord_parts.append("not found")
            self.coordinates.append(",".join(coord_parts))
        return self

    def save_table(self, output):
        df = self.psm.copy()
        if "Genome Coordinates" in df.columns:
            df["Genome Coordinates"] = self.coordinates
        else:
            df.insert(min(5, len(df.columns)), "Genome Coordinates", self.coordinates)
        df.to_csv(f'{output}.txt', sep="\t", index=False)
        return self


def findnth(string, substring, n):
    parts = string.split(substring, n + 1)
    if len(parts) <= n + 1:
        return -1
    return len(string) - len(parts[-1]) - len(substring)


class GenomeCoordinates:
    """Resolve 1-based closed genomic coordinates for genome ORFs."""

    def __init__(self, psm_table, ref_dict=None, catalog_index=None):
        """``ref_dict`` is returned by ``RefSeqGFF.get_dict()``."""
        self.psm = pd.read_csv(psm_table, sep='\t')
        self.ids = self.psm["proteinIds"].tolist()
        self.refSeqDict = ref_dict or {}
        self.catalog_index = catalog_index or {}
        self.coordinates = []

    def get_coords(self):
        self.coordinates = []
        for entry_list in self.ids:
            proteins = [p.strip() for p in str(entry_list).split(",") if p.strip()]
            coord_parts = []
            for protein in proteins:
                clean = protein.split("(")[0].strip()
                if clean in self.catalog_index:
                    rec = self.catalog_index[clean]
                    coord_parts.append(f"{rec.genome_start}-{rec.genome_end}")
                    continue

                if 'gORF' in clean:
                    g_start, g_end = parse_genome_orf_coords(clean)
                    if g_start is not None and g_end is not None:
                        coord_parts.append(f"{g_start}-{g_end}")
                    else:
                        coord_parts.append("not found")
                else:
                    if clean in self.refSeqDict:
                        orf = self.refSeqDict[clean]
                        lo = min(int(orf.start), int(orf.end))
                        hi = max(int(orf.start), int(orf.end))
                        coord_parts.append(f"{lo}-{hi}")
                    else:
                        coord_parts.append("not found")
            self.coordinates.append(",".join(coord_parts))
        return self

    def save_table(self, output):
        df = self.psm.copy()
        if "Genome Coordinates" in df.columns:
            df["Genome Coordinates"] = self.coordinates
        else:
            df.insert(min(5, len(df.columns)), "Genome Coordinates", self.coordinates)
        df.to_csv(f'{output}.txt', sep="\t", index=False)
        return self
