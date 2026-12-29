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


from ..schema import ORFCatalog, ORFRecord, compute_genome_stop_coord, normalize_strand
from ..sequtils import TranscriptomeTranslator, GenomeTranslator, ORFCollection, DatabaseGenerator
from Bio import SeqIO


def _orfs_to_records(orfs, source_db: str, identifier: str) -> list[ORFRecord]:
    records: list[ORFRecord] = []
    for orf in orfs:
        strand = normalize_strand(orf.strand or "+")
        if strand == "-":
            g_start, g_end = min(int(orf.start), int(orf.end)), max(int(orf.start), int(orf.end))
        else:
            g_start, g_end = min(int(orf.start), int(orf.end)), max(int(orf.start), int(orf.end))
        contig = str(orf.chromosome or orf.transcript or "unknown")
        orf_id = f"{identifier}{orf.name}_{orf.start}-{orf.end}_{orf.strand}"
        is_tx = source_db == "transcriptome"
        records.append(
            ORFRecord(
                orf_id=orf_id,
                source_db=source_db,
                contig=contig,
                strand=strand,
                genome_start=g_start,
                genome_end=g_end,
                genome_stop_coord=compute_genome_stop_coord(g_start, g_end, strand),
                length_nt=(g_end - g_start + 1),
                start_codon=getattr(orf, "start_codon", None) or "ATG",
                aa_seq=str(orf.seq),
                transcript_id=str(orf.transcript) if is_tx and orf.transcript is not None else None,
                tx_start=g_start if is_tx else None,
                tx_end=g_end if is_tx else None,
                tx_stop_coord=(g_end + 1) if is_tx else None,
            )
        )
    return records


class Database(object):
    def __init__(self, args):
        self.args = args
        self.genome = args.genome

    def translate(self):
        table = int(getattr(self.args, "table", 11))
        circular = bool(getattr(self.args, "circular", False))
        if self.args.transcriptome:
            rna = TranscriptomeTranslator(
                sequence="HISAT/transcripts.fasta",
                form="fasta",
                minsize=int(self.args.minsize),
                maxsize=int(self.args.maxsize),
                table=table,
            )
            rna_orfs = rna.parse_frames(
                starts=self.args.starts,
                stops=self.args.stops,
                seqtype="aa",
                entry="full",
                table=table,
            )

            db = DatabaseGenerator(name="transcriptome", db_type="sql")
            db.add_orfs(rna_orfs)
            db.to_fasta(filename="transcriptome_ORFs.fasta", identifier='t')
            ORFCatalog("transcriptome_orf_catalog.sqlite").write_records(
                _orfs_to_records(rna_orfs, "transcriptome", "t"), source_db="transcriptome"
            )
        dna = GenomeTranslator(
            sequence=self.args.genome,
            form="fasta",
            minsize=int(self.args.minsize),
            maxsize=int(self.args.maxsize),
            table=table,
            circular=circular,
        )
        dna_orfs = dna.parse_frames(
            starts=self.args.starts,
            stops=self.args.stops,
            seqtype="aa",
            entry="full",
            table=table,
            circular=circular,
        )
        genome_db = DatabaseGenerator(name="genome", db_type="sql")
        genome_db.add_orfs(dna_orfs)
        genome_db.to_fasta(filename="genome_ORFs.fasta", identifier='g')
        ORFCatalog("orf_catalog.sqlite").write_records(
            _orfs_to_records(dna_orfs, "genome", "g"), source_db="genome"
        )
