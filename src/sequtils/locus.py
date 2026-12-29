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


class RefSeqGFF(object):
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


class StringTieGFF(object):
    """Non-mutating StringTie GTF parser preserving full transcript/isoform IDs (BUG-21B1/B2)."""

    def __init__(self, gff):
        self.gff = gff

    def __read_gff(self):
        df = _read_gff_table(self.gff)
        if df.empty:
            return ORFCollection()
        df = df[df["feature"] == "transcript"].copy()
        orf_list = []
        for _, row in df.iterrows():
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

    def get_dict(self):
        orfs = self.__read_gff()
        orf_dict = {}
        for orf in orfs:
            orf_dict[orf.name] = orf
        return orf_dict


class GenomeCoordinatesRNA(object):
    """ For Transcriptome """
    def __init__(self, psm_table, string_dict, ref_dict=None):
        """ orf_dict is returned by get_dict() method from StringTieGFF class."""
        self.psm = pd.read_csv(psm_table, sep='\t')
        self.ids = self.psm["proteinIds"].tolist()
        self.stringTieDict = string_dict
        self.refSeqDict = ref_dict
        self.coordinates = []
        # print(self.stringTieDict)

    def get_proteins(self):
        coordinates = []
        for i in self.ids:
            proteins = i.split(",")
            coord_set = ""
            for protein in proteins:
                # only for proteins in the transcriptome gff file
                if 'ORF' in protein:
                    if not ('gene' in protein or 'rna' in protein):
                        # pos1 = protein.find("_")
                        pos1 = protein.find("_") + 1
                        # pos2 = protein.find(".")
                        name = '.'.join(protein[pos1:].split(".")[:2])
                        # pos2 = protein.find("_", pos1)
                        # name = protein[pos1:pos2]
                    else:
                        # pos1 = protein.find("_gene-") + 6
                        pos1 = protein.find("_") + 1
                        # pos2 = protein.rfind("_", pos1, -1)
                        pos2 = protein.find("_", pos1)
                        # pos3 = protein.rfind("_", pos1, pos2)
                        # name = protein[pos1:pos3]
                        name = protein[pos1:pos2]
                    if name in self.stringTieDict:
                        start = self.stringTieDict[name].start
                        end = self.stringTieDict[name].end
                        orf_pos = protein.rfind("_", 0, -1) + 1
                        orf_coords = protein[orf_pos:-1].split("-")
                        orf_start = orf_coords[0]
                        orf_end = orf_coords [1]

                        genome_start = int(start) + int(orf_start)
                        genome_end = int(start) + int(orf_end)

                        if genome_start > genome_end:
                            start = genome_end
                            end = genome_start
                        else:
                            start = genome_start
                            end = genome_end
                        coords = f'{start}-{end}'
                        # print(coords)

                        if len(coord_set) > 0:
                            coord_set += f',{coords}'
                        else:
                            coord_set += f'{coords}'
                    else:
                        if len(coord_set) > 0:
                            coord_set += ',not found'
                        else:
                            coord_set += 'not found'
                # only for already annotated proteins not found in StringTie GFF file
                else:
                    if protein in self.refSeqDict:
                        orf = self.refSeqDict[protein]
                        start = orf.start - 1
                        end = orf.end
                        coords = f'{start}-{end}'
                        # print(orf, start, end, coords)
                        if len(coord_set) > 0:
                            coord_set += f',{coords}'
                        else:
                            coord_set += f'{coords}'
                    else:
                        if len(coord_set) > 0:
                            coord_set += ',not found'
                        else:
                            coord_set += 'not found'
            # print(coord_set)
            self.coordinates.append(coord_set)

        print(self.coordinates)
        return self

    def save_table(self, output):
        df = self.psm
        df.insert(5, "Genome Coordinates", self.coordinates)
        df.to_csv(f'{output}.txt', sep="\t", index=False)
        return self


def findnth(string, substring, n):
    parts = string.split(substring, n + 1)
    if len(parts) <= n + 1:
        return -1
    return len(string) - len(parts[-1]) - len(substring)


class GenomeCoordinates(object):
    """ For genome ORFs """
    def __init__(self, psm_table, ref_dict=None):
        """ ref_dict is returned by get_dict() method from RefSeqGFF class. """
        self.psm = pd.read_csv(psm_table, sep='\t')
        self.ids = self.psm["proteinIds"].tolist()
        self.refSeqDict = ref_dict
        self.coordinates = []

    def get_coords(self):
        for i in range(len(self.ids)):
            proteins = self.ids[i].split(",")
            coord_set = ""
            for protein in proteins:
                if 'gORF' in protein:
                    # pos1 = protein.find("_") + 1
                    # print(protein)
                    pos1 = findnth(protein, '_', 2) + 1
                    pos2 = protein.rfind("_")
                    coords = protein[pos1:pos2].split("-")
                    start_c = coords[0]
                    end_c = coords[1]
                    if int(start_c) > int(end_c):
                        start = end_c
                        end = start_c
                    else:
                        start = start_c
                        end = end_c
                    coords = f'{start}-{end}'
                    if len(coord_set) > 0:
                        coord_set += f',{coords}'
                    else:
                        coord_set += coords
                else:
                    if protein in self.refSeqDict:
                        orf = self.refSeqDict[protein]
                        start = orf.start
                        end = orf.end
                        coords = f'{start}-{end}'
                        if len(coord_set) > 0:
                            coord_set += f',{coords}'
                        else:
                            coord_set += coords
                    else:
                        if len(coord_set) > 0:
                            coord_set += ',not found'
                        else:
                            coord_set += 'not found'
            self.coordinates.append(coord_set)
        return self

    def save_table(self, output):
        df = self.psm
        df.insert(5, "Genome Coordinates", self.coordinates)
        df.to_csv(f'{output}.txt', sep="\t", index=False)
        return self
