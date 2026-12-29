# Copyright © 2021-2025 Eduardo Vieira de Souza
# Copyright © 2021-2025 Adriana Canedo
# Copyright © 2021-2025 Cristiano Valim Bizarro
# Copyright © 2025 Bruno Maestri A Becker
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


import logging
import os
import pathlib
import sys

from Bio import SeqIO
from Bio.Blast import NCBIXML

from ..translate import GenomeReader as tr


logger = logging.getLogger(__name__)
path = str(pathlib.Path(__file__).resolve().parents[2])
DEFAULT_CONTAMINANTS_PATH = pathlib.Path(path) / "seqlib" / "contaminants.txt"


class Assembly(object):
    def __init__(self, args):
        self.args = args
        """ Performs DE NOVO Transcriptome Assembly using Trinity if <-Transcriptome YES> is specified in the command
            line. """

    def denovo_assembly(self):
        reads1 = "--left"
        reads2 = "--right"
        single_reads = "--single"
        lib = ""
        cpu = ""
        memory = ""
        trinity_path = f"{path}/dependencies/trinity_for_uproteins"
        if self.args.lib_type is not None:
            lib = " --SS_lib_type " + self.args.lib_type
        if self.args.cpu is not None:
            cpu = " --CPU {}".format(self.args.cpu)
        if self.args.memory is not None:
            memory = " --max_memory {}".format(self.args.memory)
        if self.args.rna_right is not None:
            Cmd_T_0 = f'{trinity_path}/Trinity --no_salmon --seqType fq %s %s %s %s ' \
                      '--min_contig_length 30%s%s%s --output trinity/' % (reads1, self.args.rna_left, reads2,
                                                                       self.args.rna_right, lib, cpu, memory)
            os.system(Cmd_T_0)
        if self.args.rna_single is not None:
            Cmd_T_1 = f'{trinity_path}/Trinity --seqType fq %s %s --min_contig_' \
                      'length 30%s%s%s --output trinity/' % (single_reads, self.args.rna_single, lib, cpu, memory)
            os.system(Cmd_T_1)

    def genome_mapping(self):
        """ This is deprecated. """
        build = 'gmap_build -D ./ -d %s trinity/Trinity.fasta' % self.args.genome
        os.system(build)
        gmap = 'gmap -Z -d %s trinity/Trinity.fasta > mapped_assembly' % self.args.genome
        os.system(gmap)


class OrfPrediction(object):
    def __init__(self, args):
        self.args = args
        self.fix_genome_entry()

    def fix_genome_entry(self):
        genome = self.args.genome
        fix_genome = []
        records = SeqIO.parse(genome, 'fasta')
        i = 0
        for record in records:
            if i > 0:
                fix_genome.append(f">NC_{self.args.organism}_{i}\n{record.seq}\n")
            else:
                fix_genome.append(f">NC_{self.args.organism}\n{record.seq}\n")
            i += 1
        with open('fixed_genome.fasta', 'w') as fa:
            fa.writelines(fix_genome)
        self.args.genome = os.path.abspath('fixed_genome.fasta')

    def identify_orfs(self):
        genome = tr(self.args.genome, starts=self.args.starts, ends=self.args.ends, filetype="genome", args=self.args)
        genome.get_sequence()
        genome.three_frame_tr(genome.entries, genome.sequence, "+")
        genome.three_frame_tr(genome.c_entries, genome.c_seqs, "-")
        genome.translate()
        if self.args.transcriptome:
            transcriptome = tr("trinity/Trinity.fasta", starts=self.args.starts, ends=self.args.ends,
                                            filetype="transcriptome", args=self.args)
            transcriptome.get_sequence()
            transcriptome.three_frame_tr(transcriptome.entries, transcriptome.sequence, "+")
            transcriptome.translate()

    # def Identify_ORFs(self):
    #     """ Translates the genome and transcriptome to the 6 and 3 reading frames, respectively. """
    #     tab = 0
    #     circ = "NO"
    #     max_size = "1000000"
    #     if self.args.maxsize is not None:
    #         max_size = self.args.maxsize
    #     if self.args.table is not None:
    #         tab = self.args.table
    #     if self.args.circular is not None:
    #         circ = self.args.circular
    #     if self.args.transcriptome:
    #         Cmd_T_2 = 'getorf -sequence trinity/Trinity.fasta -outseq primary_RNA_ORFs.fasta -table %s -scircular1 NO ' \
    #                   '-find 1 -methionine NO -reverse NO -minsize 10 -maxsize %s' % (tab, max_size)
    #         os.system(Cmd_T_2)
    #         with open("transcriptome_ORFs.fasta", 'w') as replaced, open("primary_RNA_ORFs.fasta", 'r') as original:
    #             fasta = original.readlines()
    #             new = ""
    #             for line in fasta:
    #                 new = new + line.replace(" ", "_")
    #             replaced.writelines(new + "\n")
    #     Cmd0 = 'getorf -sequence %s -outseq primary_ORFs.fasta -table %s -scircular1 %s -find 1 ' \
    #            '-methionine NO -minsize 10 -maxsize %s' % (self.args.genome, tab, circ, max_size)
    #     os.system(Cmd0)
    #     with open("genome_ORFs.fasta", 'w') as replaced, open("primary_ORFs.fasta", 'r') as original:
    #         fasta = original.readlines()
    #         new = ""
    #         for line in fasta:
    #             new = new + line.replace(" ", "_")
    #         replaced.writelines(new + "\n")


class Database(object):
    def __init__(self, ob, p, filetype, contaminants_path=None):
        self.orf_to_blast = ob
        self.proteome = p
        self.filetype = filetype
        self.blast_dir = f'{path}/dependencies/blast_for_uproteins/bin'
        self.contaminants_path = (
            pathlib.Path(contaminants_path) if contaminants_path is not None else DEFAULT_CONTAMINANTS_PATH
        )
        self.annotated = 'annotated.fasta'
        self.skipped_empty_anno = 0
        self.db_counts = {}

    @staticmethod
    def _format_tagged_header(record, suffix: str) -> str:
        """Append suffix to record.id without duplicating the original ID token in description."""
        old_id = str(record.id)
        new_id = old_id if old_id.endswith(suffix) else f"{old_id}{suffix}"
        raw_desc = str(record.description).strip()
        if raw_desc == old_id:
            rest = ""
        elif raw_desc.startswith(old_id) and len(raw_desc) > len(old_id) and raw_desc[len(old_id)].isspace():
            rest = raw_desc[len(old_id):].strip()
        else:
            rest = raw_desc
        return f"{new_id} {rest}".strip()

    def mark_annotated(self):
        """Tag non-empty reference proteome entries with '_ANNO' cleanly (BUG-16B)."""
        self.skipped_empty_anno = 0
        out_lines = []
        for record in SeqIO.parse(self.proteome, 'fasta'):
            seq_str = str(record.seq).strip()
            if not seq_str:
                self.skipped_empty_anno += 1
                logger.warning("Skipping empty annotated proteome record %r", record.id)
                continue
            header = self._format_tagged_header(record, '_ANNO')
            out_lines.append(f">{header}\n{seq_str}\n")
        with open('annotated.fasta', 'w') as handle:
            handle.writelines(out_lines)
        self.annotated = 'annotated.fasta'
        return self

    def load_forward_contaminants(self, drop_ambiguous: bool = False) -> list[tuple[str, str]]:
        """Load forward-only contaminants tagged '_CONTAM' without deleting B/X/Z (Contract 2)."""
        if not self.contaminants_path.is_file():
            logger.warning("Contaminants library not found at %s; skipping contaminants", self.contaminants_path)
            return []
        entries: list[tuple[str, str]] = []
        for record in SeqIO.parse(str(self.contaminants_path), 'fasta'):
            if str(record.id).startswith("Reverse_"):
                continue
            seq_str = str(record.seq).strip()
            if not seq_str:
                continue
            if drop_ambiguous and any(ch in seq_str.upper() for ch in ("B", "X", "Z")):
                continue
            header = self._format_tagged_header(record, '_CONTAM')
            entries.append((header, seq_str))
        return entries

    def unify(
        self,
        dedup_annotated: bool = False,
        include_contaminants: bool = True,
        drop_ambiguous_contaminants: bool = False,
    ):
        """Assemble Contract 2 target FASTA: novel ORFs + _ANNO proteome + forward-only _CONTAM.

        When ``dedup_annotated=True`` (METH-03, opt-in provisional default False), predicted novel
        ORFs whose protein sequence exactly matches an ``_ANNO`` proteome entry are omitted from
        the target FASTA (while retaining all ``_ANNO`` reference entries themselves).
        """
        anno_records = [
            (str(rec.description).strip(), str(rec.seq).strip())
            for rec in SeqIO.parse(self.annotated, 'fasta')
            if str(rec.seq).strip()
        ]
        anno_seqs = {seq for _, seq in anno_records}

        novel_records: list[tuple[str, str]] = []
        dedup_removed = 0
        for rec in SeqIO.parse(self.orf_to_blast, 'fasta'):
            seq_str = str(rec.seq).strip()
            if not seq_str:
                continue
            if dedup_annotated and seq_str in anno_seqs:
                dedup_removed += 1
                continue
            novel_records.append((str(rec.description).strip(), seq_str))

        contam_records = (
            self.load_forward_contaminants(drop_ambiguous=drop_ambiguous_contaminants)
            if include_contaminants
            else []
        )

        out_path = f"{self.filetype}_database.fasta"
        with open(out_path, 'w') as out:
            for hdr, seq_str in novel_records:
                out.write(f">{hdr}\n{seq_str}\n")
            for hdr, seq_str in anno_records:
                out.write(f">{hdr}\n{seq_str}\n")
            for hdr, seq_str in contam_records:
                out.write(f">{hdr}\n{seq_str}\n")

        self.db_counts = {
            "novel": len(novel_records),
            "anno": len(anno_records),
            "contam": len(contam_records),
            "total": len(novel_records) + len(anno_records) + len(contam_records),
            "dedup_novel_removed": dedup_removed,
            "skipped_empty_anno": self.skipped_empty_anno,
        }
        return self

    def blast_to_Proteome(self):
        """ Aligns the ORFs to the annotated proteome with Blastp in order to identify annotated entries. """
        Cmd_short = f'blastp -query %s -subject %s -outfmt 5 ' \
                    '-qcov_hsp_perc 90 -comp_based_stats 0 -task blastp-short -out %s_Blasted_to_Uniprot_short.xml' \
                    % (self.orf_to_blast, self.proteome, self.filetype)
        os.system(Cmd_short)
        cmd_blast = f'blastp -query %s -subject %s -outfmt 5 -qcov_hsp_perc 90 ' \
                    '-out %s_Blasted_to_Uniprot.xml' % (self.orf_to_blast, self.proteome, self.filetype)
        os.system(cmd_blast)

    def extract_entries(self):
        """ Writes the annotated entries into another file. """
        genome_handle = open('%s_Blasted_to_Uniprot.xml' % self.filetype, 'r')
        blast_records_genome = NCBIXML.parse(genome_handle)
        with open("%s_entries.txt" % self.filetype, "w") as resss:
            results = []
            try:

                for record in blast_records_genome:
                    for alignment in record.alignments:
                        for hsp in alignment.hsps:
                            if hsp.identities >= (hsp.align_length - 2):
                                results.append(record.query + "\n")
            except:
                print("foo")
            resss.writelines(results)
        genome_handle_short = open('%s_Blasted_to_Uniprot_short.xml' % self.filetype, 'r')
        blast_records_genome_short = NCBIXML.parse(genome_handle_short)
        with open("%s_entries_short.txt" % self.filetype, "w") as resss_short:
            results = []
            try:
                for record in blast_records_genome_short:
                    for alignment in record.alignments:
                        for hsp in alignment.hsps:
                            if hsp.identities >= (hsp.align_length - 2):
                                results.append(record.query + "\n")
            except:
                print('foo')
            resss_short.writelines(results)
        cmd_cat_entries = 'cat %s_entries.txt %s_entries_short.txt > %s_entries_cat.txt' % (self.filetype, self.filetype,
                                                                                            self.filetype)
        os.system(cmd_cat_entries)

    def remove_entries(self):
        """ Removes the annotated ORFs identified in the previous blastp step from the ORFs database. """
        entries = set([])
        lines = open("%s_entries_cat.txt" % self.filetype, 'r')
        for l in lines:
            l = l.strip()
            entries.add(str(l).replace('>', ""))
        with open("%s" % self.orf_to_blast, 'r') as original, open('%s_database_no_anno.fasta' % self.filetype, 'w') \
                as removed:
            records = SeqIO.parse(original, 'fasta')
            print("Removing database entries that are already annotated.")
            for record in records:
                if record.id not in entries:
                    SeqIO.write(record, removed, 'fasta')

    def create_custom(self):
        """ Merges both predicted DB (composed by unannotated smORFs) and RefSeq DB into a single, custom database. """
        cmd_cat_db = 'cat %s_database_no_anno.fasta %s > %s_database.fasta' % (self.filetype, self.proteome,
                                                                             self.filetype)
        os.system(cmd_cat_db)
