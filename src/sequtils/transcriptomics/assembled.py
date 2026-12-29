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


from Bio import SeqIO


class TranscriptExtractor(object):
    def __init__(self, assembly):
        self.assembly_path = assembly
        self.assembly = SeqIO.parse(assembly, 'fasta')

    def get_transcripts(self):
        """Return transcript sequences keyed by full isoform ID (never collapsing uproteins.1.1/1.2)."""
        rnas = {}
        for record in self.assembly:
            full_id = str(record.id).strip()
            seq_str = str(record.seq)
            if full_id and full_id not in rnas:
                rnas[full_id] = seq_str
            # Preserve legacy unprefixed alias for gene-/rna- without ever truncating isoforms
            if full_id.startswith("gene-"):
                alias = full_id[5:]
                if alias and alias not in rnas:
                    rnas[alias] = seq_str
            elif full_id.startswith("rna-"):
                alias = full_id[4:]
                if alias and alias not in rnas:
                    rnas[alias] = seq_str
        return rnas
