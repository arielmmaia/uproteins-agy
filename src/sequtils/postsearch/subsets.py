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


def _is_non_novel_protein_token(token: str) -> bool:
    """Return True iff a protein token represents an annotated, contaminant, or decoy entry."""
    low = token.lower()
    return (
        "_anno" in low
        or "_contam" in low
        or low.startswith("decoy_")
        or low.startswith("contaminant_")
        or low.startswith("reverse_contaminant_")
    )


def _strip_msgf_flank(protein_token: str) -> str:
    """Strip optional MS-GF+ '(pre=X,post=Y)' annotation safely even if absent."""
    tok = str(protein_token).strip()
    pos = tok.rfind("(pre")
    if pos != -1:
        return tok[:pos].strip()
    if "(" in tok:
        return tok.split("(", 1)[0].strip()
    return tok


class SequenceFinder(object):
    """Map novel PSM rows to single exact protein sequences from the target FASTA (BUG-21C)."""

    def __init__(self, df, fasta_db):
        self.df = pd.read_csv(df, sep="\t")
        self.fasta = fasta_db
        self.proteinDict = self.__get_db_proteins()
        if not self.df.empty and "Protein" in self.df.columns:
            keep_mask = []
            for raw_prot in self.df["Protein"].astype(str).tolist():
                novel_toks = self._extract_novel_tokens(raw_prot)
                keep_mask.append(len(novel_toks) > 0)
            self.df = self.df.loc[keep_mask].copy()
        self.proteins = self.df["Protein"].tolist() if "Protein" in self.df.columns else []

    @staticmethod
    def _extract_novel_tokens(raw_protein_field: str) -> list[str]:
        tokens: list[str] = []
        for part in str(raw_protein_field).replace(",", ";").split(";"):
            clean = _strip_msgf_flank(part)
            if not clean or _is_non_novel_protein_token(clean):
                continue
            if clean not in tokens:
                tokens.append(clean)
        return tokens

    def __get_db_proteins(self) -> dict[str, str]:
        protein_dict: dict[str, str] = {}
        for record in SeqIO.parse(self.fasta, 'fasta'):
            key = str(record.id).strip()
            if key not in protein_dict:
                protein_dict[key] = str(record.seq)
        return protein_dict

    def df_proteins(self):
        """Attach one exact ORF Sequence per novel protein (exploding multi-ORF PSMs instead of comma-joining)."""
        if self.df.empty:
            out_df = self.df.copy()
            if "ORF Sequence" not in out_df.columns:
                out_df.insert(min(5, len(out_df.columns)), "ORF Sequence", [])
            self.df = out_df
            return self

        expanded_rows = []
        for _, row in self.df.iterrows():
            novel_toks = self._extract_novel_tokens(row["Protein"])
            for tok in novel_toks:
                seq = self.proteinDict.get(tok)
                if seq is None:
                    continue
                new_row = row.to_dict()
                new_row["Protein"] = tok
                new_row["ORF Sequence"] = seq
                expanded_rows.append(new_row)

        if expanded_rows:
            out_df = pd.DataFrame(expanded_rows)
            cols = [c for c in out_df.columns if c != "ORF Sequence"]
            insert_idx = min(5, len(cols))
            cols.insert(insert_idx, "ORF Sequence")
            self.df = out_df[cols].reset_index(drop=True)
        else:
            cols = list(self.df.columns)
            if "ORF Sequence" not in cols:
                cols.insert(min(5, len(cols)), "ORF Sequence")
            self.df = pd.DataFrame(columns=cols)
        return self

    def save(self, output):
        self.df.to_csv(f'{output}.tsv', sep='\t', index=False)
        return self


class Subsets(object):
    def __init__(self, genome, transcriptome):
        self.genomeDataFrame = pd.read_csv(genome, sep='\t')
        self.transcriptomeDataFrame = pd.read_csv(transcriptome, sep='\t')

        self.genomeORFs = self.genomeDataFrame["ORF Sequence"].tolist()
        self.transcriptomeORFs = self.transcriptomeDataFrame["ORF Sequence"].tolist()

        self.bORFs = []
        self.gORFs = []
        self.tORFs = []

    def get_orfs(self):
        genome = []
        transcriptome = []
        for orf in self.genomeORFs:
            if orf not in self.gORFs:
                if orf not in self.transcriptomeORFs:
                    self.gORFs.append(orf)

                else:
                    if orf not in self.bORFs:
                        self.bORFs.append(orf)
        for orf in self.transcriptomeORFs:
            if orf not in self.tORFs:
                if orf not in self.genomeORFs:
                    self.tORFs.append(orf)
                else:
                    if orf not in self.bORFs:
                        self.bORFs.append(orf)

        # self.gORFs = [orf for orf in genome if orf not in transcriptome]
        # self.bORFs = [orf for orf in genome if orf in transcriptome]
        # self.tORFs = [orf for orf in transcriptome if orf not in genome]
        return self

    def count_orfs(self):
        output = f'bORFs: {len(self.bORFs)}\n' \
            f'gORFs: {len(self.gORFs)}\n' \
            f'tORFs: {len(self.tORFs)}'
        print(output)
        return self

    def create_venn(self):
        import matplotlib.pyplot as plt
        from matplotlib_venn import venn2

        venn2(subsets=(len(self.tORFs), len(self.gORFs), len(self.bORFs)), set_labels=('tORFs', 'gORFs'))
        plt.title('ORF subsets')
        plt.show()

    def adapt_manual_inspect(self, inspected_df):
        ''' only for our smeg analysis '''
        df = pd.read_csv(inspected_df, sep='\t')
        seqs = df["ORF Sequence"].tolist()
        gorfs = []
        torfs = []
        borfs = []

        for orf in seqs:
            if orf in self.gORFs:
                gorfs.append(orf)
            elif orf in self.tORFs:
                torfs.append(orf)
            elif orf in self.bORFs:
                borfs.append(orf)
        import matplotlib.pyplot as plt
        from matplotlib_venn import venn2

        venn2(subsets=(len(torfs), len(gorfs), len(borfs)), set_labels=('tORFs', 'gORFs'))
        plt.title('ORF subsets after manual inspection')
        plt.show()


class FastaSubsetter(object):
    def __init__(self, subset_df):
        self.df = pd.read_csv(subset_df, sep='\t')
        self.df = self.df[self.df["ORF Sequence"].str.len() <= 100]
        self.proteins = self.df["Protein"].tolist()
        self.seqs = self.df["ORF Sequence"].tolist()

    def __get_seqs(self):
        proteins = []
        to_write = []
        for i in range(len(self.proteins)):
            pro_set = self.proteins[i].split(";")
            for protein in pro_set:
                if protein not in proteins:
                    proteins.append(protein)
                    to_write.append(f'>{protein}\n{self.seqs[i]}\n')
        return to_write

    def create_fasta(self, output):
        fasta = self.__get_seqs()
        with open(f'{output}.fasta', 'w') as fa:
            fa.writelines(fasta)
        return self

    def filter_smorfs(self, output):
        df = self.df[self.df["ORF Sequence"].str.len() <= 100]
        df.to_csv(f'{output}_smorfs.tsv', sep='\t', index=False)


class PeptideSubsets(object):
    def __init__(self, genome, transcriptome):
        self.genomeDataFrame = pd.read_csv(genome, sep='\t')
        self.transcriptomeDataFrame = pd.read_csv(transcriptome, sep='\t')
        # self.bothDataFrame = pd.read_csv(both, sep='\t')
        self.genomePeptides = self.genomeDataFrame["peptide"].tolist()
        self.transcriptomePeptides = self.transcriptomeDataFrame["peptide"].tolist()

        self.fixedGenomePeptides = self.__get_peptides(self.genomePeptides)
        self.fixedTranscriptomePeptides = self.__get_peptides(self.transcriptomePeptides)

        self.gPeptides = []
        self.tPeptides = []
        self.bPeptides = []

    def __get_peptides(self, pepset):
        def reformat_peptide(peptide):
            pep = peptide.replace(".", "")
            pep = pep.replace("-", "")
            while '[' in pep:
                pos1 = pep.find("[")
                pos2 = pep.find("]") + 1
                to_replace = pep[pos1:pos2]
                pep = pep.replace(to_replace, "")
            return pep

        peptides = []
        for pep in pepset:
            peptide = reformat_peptide(pep)
            if peptide not in peptides:
                peptides.append(peptide)
        return peptides

    def shared(self):
        for gpep in self.fixedGenomePeptides:
            if gpep in self.fixedTranscriptomePeptides and gpep not in self.bPeptides:
                self.bPeptides.append(gpep)
            elif gpep not in self.fixedTranscriptomePeptides and gpep not in self.gPeptides:
                self.gPeptides.append(gpep)
        for tpep in self.fixedTranscriptomePeptides:
            # if tpep in self.fixedGenomePeptides and tpep not in self.bPeptides:
            #     self.bPeptides.append(tpep)
            if tpep not in self.fixedGenomePeptides and tpep not in self.tPeptides:
                self.tPeptides.append(tpep)
        print(self.tPeptides)
        print(self.gPeptides)
        print(self.bPeptides)
        return self

    def venn(self):
        import matplotlib.pyplot as plt
        from matplotlib_venn import venn2

        venn2(subsets=(len(self.tPeptides), len(self.gPeptides), len(self.gPeptides)), set_labels=('tPeptides', 'gPeptides'))
        plt.show()


class CollectionSubsets(object):
    def __init__(self, ncbi, uniprot, mycobrowser):
        self.ncbi = self.__get_records(ncbi)
        self.uniprot = self.__get_records(uniprot)
        self.myco = self.__get_records(mycobrowser)

        self.ncbiSeqs = self.__get_seqs(self.ncbi)
        self.uniprotSeqs = self.__get_seqs(self.uniprot)
        self.mycoSeqs = self.__get_seqs(self.myco)

        self.ncbiUnique = []
        self.uniprotUnique = []
        self.mycoUnique = []

    @staticmethod
    def __get_records(db):
        records = SeqIO.parse(db, 'fasta')
        return records

    @staticmethod
    def __get_seqs(db):
        seqs = []
        for record in db:
            if str(record.seq) not in seqs:
                seqs.append(str(record.seq))
        return seqs

    def unique_sequences(self):
        for seq in self.ncbiSeqs:
            if seq not in self.uniprotSeqs and seq not in self.mycoSeqs:
                self.ncbiUnique.append(seq)
        for seq in self.uniprotSeqs:
            if seq not in self.ncbiSeqs and seq not in self.mycoSeqs:
                self.uniprotUnique.append(seq)
        for seq in self.mycoSeqs:
            if seq not in self.ncbiSeqs and seq not in self.uniprotSeqs:
                self.mycoUnique.append(seq)

        print(f'Unique sequences in each database\nUniprot: {len(set(self.uniprotUnique))}\nNCBI: {len(set(self.ncbiUnique))}\n'
              f'Mycobrowser: {len(set(self.mycoUnique))}')
        return self

    def join_collections(self):
        joint = self.uniprotUnique + self.ncbiUnique + self.mycoUnique
        return joint

    def filter_data(self, proteined_df, **kwargs):
        joint = self.join_collections()
        output = ""
        if kwargs.get("output"):
            output = kwargs.get("output")
        df = pd.read_csv(proteined_df, sep='\t')
        print(df.shape)
        df = df[df["ORF Sequence"].isin(joint) == False]
        print(df.shape)
        if kwargs.get("save"):
            df.to_csv(f'{output}.xls', sep='\t', index=False)
        return self

    def filter_inspected(self, inspected, filtered_df, **kwargs):
        output = ""
        if kwargs.get("output"):
            output = kwargs.get("output")
        insp = pd.read_csv(inspected, sep='\t')
        filtered = pd.read_csv(filtered_df, sep='\t')
        scans = set(insp["Peptide"].tolist())
        filtered = filtered[filtered["Peptide"].isin(scans) == False]
        if kwargs.get('save'):
            filtered.to_csv(f'{output}.xls', sep='\t', index=False)
        return self



