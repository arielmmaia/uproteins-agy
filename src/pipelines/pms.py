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


import pathlib

from ..postprocess import PostPercolator, ExtendedInformation, PercolatorProcessing, AllSub, TSVConverter, ResultsWrapper
from ..sequtils.orflib import AltCodons
from ..upstream import SDInspection
from ..sequtils.__helpers import FiletypeError


class PostMSPipeline(object):
    def __init__(self, args, filetype, folder, qvalue=None, pep=None, fdr_mode=None, protein_fdr=None, testing=False):
        self.args = args
        self.filetype = filetype
        self.folder = folder
        self.qValue = float(qvalue if qvalue is not None else getattr(args, "qvalue", 0.01))
        self.pep = float(pep if pep is not None else getattr(args, "pep", 1.0))
        self.fdr_mode = fdr_mode if fdr_mode is not None else getattr(args, "fdr_mode", "global")
        self.protein_fdr = (
            protein_fdr if protein_fdr is not None else getattr(args, "protein_fdr", None)
        )
        self.testing = testing
        self.fdr_diagnostics = {}

    def _default_catalog_path(self) -> pathlib.Path | None:
        name = "orf_catalog.sqlite" if self.filetype == "genome" else "transcriptome_orf_catalog.sqlite"
        candidate = pathlib.Path(name)
        return candidate if candidate.is_file() else None

    def run(self):
        self._run_percolator()
        self._process_percolator()
        self._select_codons()
        self._reformat_results()

    def _run_percolator(self):
        perc = PercolatorProcessing(folder=self.folder, filetype=self.filetype, args=self.args)
        perc.create_metafiles().convert_to_pin()
        perc.percolate()

    def _process_percolator(self):
        tsv = TSVConverter(self.folder)
        tsv.convert_files()

        data_filter = PostPercolator(self.args, folder=self.folder, filetype=self.filetype)
        data_filter.convert_output()
        if self.filetype == 'genome':
            data_filter.get_coordinates_genome()
        elif self.filetype == 'transcriptome':
            data_filter.get_coordinates_rna()
        else:
            raise FiletypeError
        data_filter.filter_novel()
        data_filter.unique_peptides()
        data_filter.peptide_fdr_filter(qvalue=self.qValue, pep=self.pep)
        data_filter.protein_fdr_filter(protein_fdr=self.protein_fdr)
        data_filter.apply_fdr_mode(fdr_mode=self.fdr_mode, qvalue=self.qValue)
        data_filter.msgf_info()
        data_filter.protein_seqs()
        data_filter.add_coordinates(
            qvalue=self.qValue,
            pep=self.pep,
            catalog_path=self._default_catalog_path(),
        )
        self.fdr_diagnostics = data_filter.fdr_diagnostics

    def _select_codons(self):
        start_priority = getattr(self.args, "start_priority", "published_atg_len_only")
        dual_start_policy = getattr(self.args, "dual_start_policy", "prefer_full_cds_flag")
        common_kwargs = dict(
            genome=self.args.genome,
            maxsize=self.args.maxsize,
            testing=self.testing,
            starts=getattr(self.args, "starts", None),
            stops=getattr(self.args, "stops", None),
            proteome=getattr(self.args, "proteome", None),
            catalog_path=self._default_catalog_path(),
            start_priority=start_priority,
            dual_start_policy=dual_start_policy,
        )
        if self.filetype == 'genome':
            alts_pre_rf = AltCodons(
                file='Genome/post_perc/genome_results_02.txt',
                **common_kwargs,
            )
        elif self.filetype == 'transcriptome':
            alts_pre_rf = AltCodons(
                file='Transcriptome/post_perc/transcriptome_results_02.txt',
                transcriptome_gff='assembled.gtf',
                assembly="HISAT/transcripts.fasta",
                subset="Transcriptome",
                **common_kwargs,
            )
        else:
            raise FiletypeError
        alts_pre_rf.extend_orfs(args=self.args)
        if self.args.rrna is not None:
            if self.filetype == 'genome':
                genome_rbs = SDInspection(self.args, filetype="genome", folder="Genome",
                                          alternatives=alts_pre_rf.alternatives, testing=self.testing)
            elif self.filetype == 'transcriptome':
                genome_rbs = SDInspection(self.args, filetype='transcriptome', folder='Transcriptome',
                                          alternatives=alts_pre_rf.alternatives,
                                          transcriptome_gff='assembled.gtf',
                                          transcripts="HISAT/transcripts.fasta", subset="Transcriptome",
                                          testing=self.testing)
            else:
                raise FiletypeError
            alts = genome_rbs.get_free_energy()
            alts_pre_rf.alternatives = alts
        alts_pre_rf.select_start_codons(
            start_priority=start_priority,
            dual_start_policy=dual_start_policy,
            diagnostics_dir=f'{self.folder}/post_perc',
        )
        priorities = alts_pre_rf.get_priorities()
        ext = ExtendedInformation(
            folder=self.folder,
            filetype=self.filetype,
            alternatives=alts_pre_rf.alternatives,
            catalog_path=self._default_catalog_path(),
        )
        ext.filter_alternatives(priorities)
        ext.extract_spectra()

    def _reformat_results(self):
        string_dict = None
        if self.filetype == "transcriptome" and pathlib.Path("assembled.gtf").is_file():
            from ..sequtils.locus import StringTieGFF

            string_dict = StringTieGFF("assembled.gtf").get_dict()
        results = ResultsWrapper(
            df=f'{self.folder}/post_perc/{self.filetype}_results_04.txt',
            folder=self.folder,
            filetype=self.filetype,
            catalog_path=self._default_catalog_path(),
            legacy_columns=bool(getattr(self.args, "legacy_columns", False)),
            string_dict=string_dict,
        )
        results.reformat(pre_validation=True)

