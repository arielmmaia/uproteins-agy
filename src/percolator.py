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


logger = logging.getLogger(__name__)


def classify_fasta_header(header: str) -> str:
    """Classify a FASTA header token into 'anno', 'contam', or 'novel'."""
    token = header.split()[0]
    if token.startswith("decoy_"):
        token = token[6:]
    if "_CONTAM" in token or token.startswith("contaminant_") or token.startswith("Reverse_contaminant_"):
        return "contam"
    if "_ANNO" in token:
        return "anno"
    return "novel"


class Decoy(object):
    """Authoritative Contract 2 decoy FASTA generator (BUG-01, BUG-02).

    Generates strictly 1:1 ``decoy_``-prefixed sequences from every non-empty record in
    the target FASTA (``novel + _ANNO + _CONTAM``), preserving the C-terminal residue.
    Never appends forward contaminants into the decoy FASTA and never strips ``B``,
    ``X``, or ``Z`` characters from headers or sequences.
    """

    def __init__(self, db, db_type):
        self.df = db
        self.type = db_type
        self.skipped_empty = 0
        self.seqs, self.entries = self.__get_seqs()
        self.reversed = []
        self.decoy_counts = {"novel": 0, "anno": 0, "contam": 0, "total": 0}
        self.__create_dir()
        self.path = str(pathlib.Path(__file__).resolve().parents[1])

    def __create_dir(self):
        os.makedirs(f"{self.type}/Percolator", exist_ok=True)

    def __get_seqs(self):
        seqs = []
        entries = []
        for record in SeqIO.parse(self.df, "fasta"):
            seq_str = str(record.seq).strip()
            if not seq_str:
                self.skipped_empty += 1
                logger.warning("Skipping empty target sequence %r when building decoys", record.id)
                continue
            seqs.append(seq_str)
            entries.append(str(record.description))
        return seqs, entries

    def reverse_sequences(self):
        """Reverses the amino acid sequence of each protein, preserving the C-terminal residue."""
        self.reversed = []
        for seq in self.seqs:
            if len(seq) <= 1:
                self.reversed.append(seq)
            else:
                cterminus = seq[-1]
                to_reverse = seq[:-1]
                self.reversed.append(to_reverse[::-1] + cterminus)
        return self

    def to_fasta(self):
        """Write 1:1 ``decoy_``-prefixed FASTA records without mutating characters."""
        out = []
        counts = {"novel": 0, "anno": 0, "contam": 0, "total": 0}
        for entry, rev_seq in zip(self.entries, self.reversed):
            header = entry if entry.startswith("decoy_") else f"decoy_{entry}"
            out.append(f">{header}\n{rev_seq}\n")
            cls = classify_fasta_header(entry)
            counts[cls] += 1
            counts["total"] += 1
        self.decoy_counts = counts
        out_path = f"{self.type}/Percolator/{self.type}_decoy.fasta"
        with open(out_path, "w") as fa:
            fa.writelines(out)
        return self


DecoyGenerator = Decoy



class PercolatorProcessing(object):
    def __init__(self, folder, filetype, args=None):
        self.folder = folder
        self.args = args
        self.target = None
        self.decoy = None
        self.filetype = filetype

    def create_metafiles(self):
        """ Creates a metafile containing the paths to the mzid files, created during the peptide search step. """
        files = os.listdir(self.folder)
        real = []
        decoy = []
        for file in files:
            if "mzid" in file:
                if "decoy" in file:
                    decoy.append(os.path.abspath(f"{self.folder}/{file}\n"))
                else:
                    real.append(os.path.abspath(f"{self.folder}/{file}\n"))
        with open(f"{self.folder}/{self.folder}_target_metafile.txt", 'w') as out:
            out.writelines(real)
        with open(f"{self.folder}/{self.folder}_decoy_metafile.txt", 'w') as decoy_out:
            decoy_out.writelines(decoy)
        self.target = f"{self.folder}/{self.folder}_target_metafile.txt"
        self.decoy = f"{self.folder}/{self.folder}_decoy_metafile.txt"
        return self

    def convert_to_pin(self):
        """ Converts the mzid files to a percolator input file using the metafiles created with create_metafiles()
        method. """
        msgf2pin_path = "msgf2pin"
        if self.args is not None:
            if self.args.msgf2pin_path is not None:
                msgf2pin_path = self.args.msgf2pin_path
        if not os.path.exists(f"{self.folder}/Percolator"):
            cmd_dir = f'mkdir {self.folder}/Percolator'
            os.system(cmd_dir)
        cmd_pin = f'{msgf2pin_path} {self.target} {self.decoy} -o {self.folder}/Percolator/{self.folder}_pin.txt' \
                  f' -F {self.filetype}_database.fasta,{self.folder}/Percolator/{self.folder}_decoy.fasta -c 2'
        os.system(cmd_pin)
        return self

    def percolate(self):
        """ Runs percolator on the converted mzid files. """
        perc_path = "percolator"
        enz = "trypsin"
        folder = f"{self.folder}/Percolator"
        if self.args is not None:
            if self.args.enzyme is not None:
                enz = self.args.enzyme
            if self.args.percolator_path is not None:
                perc_path = self.args.percolator_path
        cmd_perc = f'{perc_path} -X {self.folder}/Percolator/{self.filetype}_percolator_out.xml --tab-out ' \
                   f'{folder}/comp_features.txt -w {folder}/feature_weights.txt -v 3 -r {folder}/pep_results.txt -m ' \
                   f'{folder}/results_psm.txt --search-input separate --results-proteins {folder}/protein_results.txt' \
                   f' --protein-enzyme {enz} --protein-report-duplicates --protein-report-fragments ' \
                   f'--spectral-counting-fdr 0.01 --picked-protein auto {folder}/{self.folder}_pin.txt'
        os.system(cmd_perc)
        return self

# os.chdir("/home/eduardo/Documents/R/R_for_proteomics/20190503_PePTID_20190530_INhAMAIS1_10uL_120min_1/")
# perc = PercolatorProcessing("Genome", filetype="genome")
# perc.create_metafiles().convert_to_pin()
# perc.percolate()
# genome_decoy = Decoy(db="genome_ORFs.fasta", db_type="Genome")
# genome_decoy.reverse_sequences().to_fasta()
