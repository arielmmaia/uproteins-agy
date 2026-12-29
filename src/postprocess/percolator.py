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


import csv
import os
import pathlib


def load_fdr_groups(group_manifest: str | pathlib.Path) -> dict[str, list[str]]:
    """Parse an optional ``--fdr-group`` TSV/CSV mapping MS run stems to FDR groups (METH-11)."""
    path = pathlib.Path(group_manifest)
    delim = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    groups: dict[str, list[str]] = {}
    with path.open(newline="") as fh:
        reader = csv.reader(fh, delimiter=delim)
        rows = [r for r in reader if r and not r[0].strip().startswith("#")]
    if not rows:
        return groups
    start_idx = 0
    header = [c.strip().lower() for c in rows[0]]
    if len(header) >= 2 and header[0] in ("file", "filename", "sample", "specfile", "run") and header[1] in ("group", "fdr_group", "condition"):
        start_idx = 1
    for row in rows[start_idx:]:
        if len(row) < 2:
            continue
        fname, grp = row[0].strip(), row[1].strip()
        if fname and grp:
            groups.setdefault(grp, []).append(fname)
    return groups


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
            if getattr(self.args, "msgf2pin_path", None) is not None:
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
        enz = "trypsinp"
        search_input = "separate"
        folder = f"{self.folder}/Percolator"
        if self.args is not None:
            if getattr(self.args, "enzyme", None) is not None:
                enz = self.args.enzyme
            if getattr(self.args, "percolator_path", None) is not None:
                perc_path = self.args.percolator_path
            if getattr(self.args, "search_input", None) is not None:
                search_input = self.args.search_input
        cmd_perc = f'{perc_path} -X {self.folder}/Percolator/{self.filetype}_percolator_out.xml --tab-out ' \
                   f'{folder}/comp_features.txt -w {folder}/feature_weights.txt -v 3 -r {folder}/{self.filetype}_pep_results.txt -m ' \
                   f'{folder}/{self.filetype}_results_psm.txt --search-input {search_input} --results-proteins {folder}/{self.filetype}_protein_results.txt' \
                   f' --protein-enzyme {enz} --protein-report-duplicates --protein-report-fragments ' \
                   f'--spectral-counting-fdr 0.01 -Y -P decoy_ --picked-protein auto {folder}/{self.folder}_pin.txt'
        os.system(cmd_perc)
        return self

# os.chdir("/home/eduardo/Documents/R/R_for_proteomics/20190503_PePTID_20190530_INhAMAIS1_10uL_120min_1/")
# perc = PercolatorProcessing("Genome", filetype="genome")
# perc.create_metafiles().convert_to_pin()
# perc.percolate()
# genome_decoy = Decoy(db="genome_ORFs.fasta", db_type="Genome")
# genome_decoy.reverse_sequences().to_fasta()
