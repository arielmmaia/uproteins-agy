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


from __future__ import annotations

import subprocess
import sys

from Bio import SeqIO

from ..sequtils.locus import StringTieGFF
from ..sequtils.orflib import ORFCollection
from ..sequtils.transcriptomics import TranscriptExtractor

RBS_THRESHOLD = -3.4535
STRONG_RBS_THRESHOLD = -8.4
LEADERLESS_MAX_5UTR_NT = 5

FIG2E_LABEL_MAP = {
    "SD absent": "Absent",
    "Present. Low to moderate binding.": "Present. Low to moderate binding.",
    "Present. Strong binding.": "Present. Strong binding.",
    "Leaderless": "Leaderless",
}


class SDInspection:
    def __init__(self, args, filetype, folder, alternatives, subset="Genome", transcriptome_gff=None, transcripts=None,
                 testing=False):
        """
        Looks for a Shine-Dalgarno sequence using the script free_align.pl from free2bind package.
        :param args: uProteInS arguments
        :param filetype: either genome or transcriptome. Lowercase.
        :param alternatives: the dictionary containing alternative START codons for a given STOP codon, after extending
        it with AltCodons.extend_orfs(), preferably.
        """
        self.subset = subset
        self.tORFs = {}
        self.testing = testing
        self.__get_transcripts(transcriptome_gff, assembly=transcripts)
        self.rRNA_seqs = self.__get_sequences(args.rrna)
        self.rRNA_tails = {rid: seq[::-1][:13] for rid, seq in self.rRNA_seqs.items()}
        self.rRNA = next(iter(self.rRNA_tails.values())) if self.rRNA_tails else ""
        self.filetype = filetype
        self.folder = folder
        self.genome_seqs = self.__get_sequences(args.genome)
        self.genome = next(iter(self.genome_seqs.values())) if self.genome_seqs else ""
        self.pyPath = sys.path[0]
        self.freeAlignPath = f'{self.pyPath}/dependencies/free2bind/free_align.pl'

        self.alternatives = alternatives
        self.alternatives = self.__extract_upstream()

    def _resolve_genome_seq(self, orf) -> str:
        """Resolve exact contig sequence for an ORF from multi-contig genome FASTA (BUG-15)."""
        chrom = getattr(orf, "chromosome", None)
        if chrom is not None and str(chrom) in self.genome_seqs:
            return self.genome_seqs[str(chrom)]
        name = str(getattr(orf, "name", "") or "")
        for contig_id in sorted(self.genome_seqs.keys(), key=len, reverse=True):
            if f"_{contig_id}_" in name or name.startswith((f"gORF_{contig_id}_", f"ORF_{contig_id}_")):
                return self.genome_seqs[contig_id]
        return self.genome

    def __get_transcripts(self, transcriptome_gff, assembly):
        """Load StringTie transcript coordinates & sequences preserving full isoform IDs."""
        if transcriptome_gff is not None and assembly is not None:
            self.subset = "Transcriptome"
            gff = StringTieGFF(gff=transcriptome_gff)
            torfs = gff.get_dict()
            sequences = TranscriptExtractor(assembly=assembly)
            transcripts = sequences.get_transcripts()
            for gene_key, orf in torfs.items():
                if orf.name in transcripts:
                    orf.transcript = transcripts[orf.name]
                elif orf.name.startswith("gene-") and orf.name[5:] in transcripts:
                    orf.transcript = transcripts[orf.name[5:]]
                elif orf.name.startswith("rna-") and orf.name[4:] in transcripts:
                    orf.transcript = transcripts[orf.name[4:]]
                else:
                    orf.transcript = transcripts.get(gene_key, "")
                self.tORFs[orf.name] = orf
        return self

    @staticmethod
    def __get_sequences(fasta) -> dict[str, str]:
        """Load all FASTA records keyed by record.id without truncating to the first record (BUG-15)."""
        records = SeqIO.parse(fasta, 'fasta')
        return {str(record.id): str(record.seq).upper() for record in records}

    def __extract_upstream(self):
        """Extract exact 21-nt [-21, -1] upstream windows on both strands (BUG-12B).

        - Forward (Genome or Transcriptome): ``seq[max(0, start - 22) : max(0, start - 1)]``
          (strictly excludes start codon base +1; retains short 5' UTRs < 22 nt).
        - Reverse (Genome): ``revcomp(contig_seq[start : start + 21])`` (exact 21 nt).
        - Preserves canonical incoming locus keys without collapsing to bare ``alt.end``.
        """
        upstream_seqs = {}
        for stop_key, collection in self.alternatives.items():
            new_col = ORFCollection()
            for alt in collection:
                start_pos = int(alt.start)
                if alt.strand == 'reverse':
                    contig_seq = self._resolve_genome_seq(alt)
                    raw_up = contig_seq[start_pos: start_pos + 21]
                    alt.upstream = self.__complement(raw_up[::-1])
                else:
                    if str(self.subset).lower() == "transcriptome":
                        tx_seq = getattr(alt, "transcript", None)
                        if not tx_seq:
                            tx_name = getattr(alt, "transcriptName", None)
                            if tx_name and tx_name in self.tORFs:
                                tx_seq = self.tORFs[tx_name].transcript
                        src_seq = str(tx_seq or "")
                    else:
                        src_seq = self._resolve_genome_seq(alt)
                    start_0 = max(0, start_pos - 1)
                    win_start = max(0, start_0 - 21)
                    alt.upstream = src_seq[win_start:start_0].upper()
                new_col.add_orf(alt)
            if collection.priority is not None:
                new_col.set_priority(collection.priority)
            upstream_seqs[stop_key] = new_col
        return upstream_seqs

    @staticmethod
    def __complement(seq):
        """Return complement of DNA sequence (uppercase & IUPAC-N safe)."""
        nucs = {"A": "T", "T": "A", "G": "C", "C": "G", "N": "N"}
        return "".join(nucs.get(nuc, "N") for nuc in str(seq).upper())

    def _run_free_align(self, upstream_seq: str, rrna_tail: str) -> float:
        out = subprocess.check_output([self.freeAlignPath, "-e", upstream_seq, rrna_tail])
        return float(out.strip())

    def get_free_energy(self):
        """Evaluate minimum binding free energy across all 16S rRNA tails and classify RBS (BUG-12A)."""
        alts = {}
        is_transcriptome = str(self.subset).lower() == "transcriptome"
        tails = list(self.rRNA_tails.values()) if self.rRNA_tails else ([self.rRNA] if self.rRNA else [])

        for stop_key, collection in self.alternatives.items():
            new_col = ORFCollection()
            for alt in collection:
                upstream = str(getattr(alt, "upstream", "") or "")
                up_len = len(upstream)
                if is_transcriptome and up_len <= LEADERLESS_MAX_5UTR_NT:
                    alt.freeEnergy = 0.0
                    alt.shineDalgarno = self.classify_rbs(0.0, upstream_len=up_len, subset=self.subset)
                elif up_len > 0 and tails:
                    energies = [self._run_free_align(upstream, tail) for tail in tails]
                    best_dg = min(energies)
                    alt.freeEnergy = float(best_dg)
                    alt.shineDalgarno = self.classify_rbs(best_dg, upstream_len=up_len, subset=self.subset)
                else:
                    alt.freeEnergy = 0.0
                    alt.shineDalgarno = self.classify_rbs(0.0, upstream_len=up_len, subset=self.subset)
                alt.rbsFig2eCategory = self.fig2e_category(alt.shineDalgarno)
                new_col.add_orf(alt)
            if collection.priority is not None:
                new_col.set_priority(collection.priority)
            alts[stop_key] = new_col
        return alts

    @staticmethod
    def classify_rbs(rbs, upstream_len: int | None = None, subset: str = "Genome") -> str:
        """Classify Shine-Dalgarno presence per Scientific Reports (2024) Fig. 2e (BUG-12A).

        - Weak/no SD binding (``DeltaG >= -3.4535``) is classified as ``"SD absent"``
          (published Fig. 2e category ``"Absent"``), NEVER ``"Leaderless"``.
        - ``"Leaderless"`` is reserved strictly for Transcriptome ORFs whose 5' UTR is
          genuinely leaderless (``upstream_len <= 5 nt``).
        """
        if str(subset).lower() == "transcriptome" and upstream_len is not None and int(upstream_len) <= LEADERLESS_MAX_5UTR_NT:
            return "Leaderless"
        if rbs is None:
            return "SD absent"
        dg = float(rbs)
        if dg <= STRONG_RBS_THRESHOLD:
            return "Present. Strong binding."
        if dg < RBS_THRESHOLD:
            return "Present. Low to moderate binding."
        return "SD absent"

    @staticmethod
    def fig2e_category(label: str) -> str:
        """Map internal RBS label to Scientific Reports (2024) Fig. 2e publication category."""
        return FIG2E_LABEL_MAP.get(label, "Absent")

    @staticmethod
    def __check_rbs(rbs, upstream_len: int | None = None, subset: str = "Genome"):
        return SDInspection.classify_rbs(rbs, upstream_len=upstream_len, subset=subset)

    def save_data(self):
        out = f'{self.folder}/post_perc/{self.filetype}_results_03.txt'
        self.results.to_csv(out, sep='\t', index=False)
        return self


