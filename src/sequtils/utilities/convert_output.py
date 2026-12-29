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
from Bio import SeqIO

from ..locus import _read_gff_table, parse_gff3_attributes


class FastaConverter(object):
    def __init__(self, fasta=None, conversion_file=None, gff=None):
        self.fasta = fasta
        self.cFile = conversion_file
        self.refSeq = gff
        self.gff = self.__gff_info()

    def __gff_info(self):
        """Read optional GFF file cleanly without hardcoded comment header counts."""
        return _read_gff_table(self.refSeq)

    def convert_entries(self, sep='\t', **kwargs):
        """Convert protein entries using exact parsed GFF3 attributes (no regex .str.contains)."""
        pattern = str(kwargs.get("pattern") or "")
        id_dict = {}
        df = pd.read_csv(self.cFile, sep=sep)
        if pattern:
            df = df[[pattern in str(val) for val in df["To"].tolist()]]

        # Build exact attribute index from GFF once
        attr_index: dict[str, str] = {}
        for attr_str in self.gff["attributes"].tolist():
            attrs = parse_gff3_attributes(attr_str)
            gene = attrs.get("locus_tag") or attrs.get("Name") or attrs.get("ID")
            if not gene:
                continue
            for val in attrs.values():
                for part in val.split(","):
                    tok = part.strip()
                    if tok:
                        attr_index.setdefault(tok, gene)
                        if ":" in tok:
                            attr_index.setdefault(tok.split(":", 1)[1], gene)

        for src_id, target_id in zip(df["From"].tolist(), df["To"].tolist()):
            target_str = str(target_id).strip()
            if target_str in attr_index:
                id_dict[src_id] = attr_index[target_str]

        fasta_file = []
        for record in SeqIO.parse(self.fasta, 'fasta'):
            if "|" in record.id:
                parts = record.id.split("|")
                name = parts[2] if len(parts) > 2 else parts[-1]
                converted = id_dict.get(name, name)
            else:
                converted = record.id
            fasta_file.append(f'>{converted}\n{record.seq}\n')
        with open('converted_genome_database.fasta', 'w') as fa:
            fa.writelines(fasta_file)


class PercolatorConverter(object):
    def __init__(self, pout=None, handle='psm', conversion_file=None, gff=None):
        """ 'pout' is a percolator output PSM or Protein table. Handle specifies whether this table is 'psm' or
        'protein'. Optional 'gff' may be None (BUG-21A)."""
        self.handle = handle
        self.pout = pout
        self.__check_handle()
        self.cFile = conversion_file
        self.refSeq = gff
        self.gff = self.__gff_info()

    def __check_handle(self):
        if self.handle == 'psm':
            self.dataFrame = pd.read_csv(self.pout, sep="\t", usecols=[0, 1, 2, 3, 4, 5])
            if 'proteinIds' in self.dataFrame.columns:
                self.dataFrame = self.dataFrame.drop('proteinIds', axis=1)
            self.__fix_columns()
        elif self.handle == 'protein':
            self.dataFrame = pd.read_csv(self.pout, sep="\t")

    def __fix_columns(self):
        """ Puts all protein Ids of percolator output in a single column. """
        ids = []
        with open(self.pout, 'r') as psm:
            lines = psm.readlines()
            for i in range(1, len(lines)):
                proteins = lines[i].rstrip("\r\n").split("\t")[5:]
                ids.append(",".join(p for p in proteins if p))
        self.dataFrame.insert(5, "proteinIds", ids)

    def convert_entries(self, sep='\t', **kwargs):
        self.dataFrame.to_csv(f'{kwargs.get("output")}.txt', sep="\t", index=False)

    def __convert_proteins(self, id_dict):
        proteins = self.dataFrame["proteinIds"].tolist()
        converted = []
        for entry in proteins:
            p_set = [p for p in str(entry).split(",") if p]
            c_items = []
            for pro in p_set:
                if 'ORF' not in pro:
                    pos = pro.rfind("|") + 1
                    name = pro[pos:]
                    c_items.append(id_dict.get(name, pro))
                else:
                    c_items.append(pro)
            converted.append(",".join(c_items))
        return converted

    def __gff_info(self):
        """Read optional GFF file; returns empty DataFrame cleanly when gff is None (BUG-21A)."""
        return _read_gff_table(self.refSeq)