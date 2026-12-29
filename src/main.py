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


import argparse
import os
import pathlib
import shutil
import sys
import warnings

from src import peptide_search as ps
from src.assembly import CompareTranscripts, ReadMapper, TranscriptAssembly
from src.cli import validators
from src.database import Database
from src.database import database_generator as dg
from src.master import Archives
from src.percolator import Decoy
from src.pipelines import PostMSPipeline, ValidatePipeline
from src.postprocess import ResultsSummarizer
from src.schema import RunManifest
from src.sequtils.__helpers import ExternalAssemblyError

pypath = sys.path[0]


def run_workflow(
    args,
    subparser: argparse.ArgumentParser,
):
    mode = args.mode
    outdir = pathlib.Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    orig_cwd = pathlib.Path.cwd()
    os.chdir(outdir)
    try:
        manifest = RunManifest(outdir)

        if mode == "assembly":
            validators.validate_assembly(args, subparser)

            arxivs = Archives()
            if args.step <= 1:
                mapping = ReadMapper(args)
                mapping.create_indexes()
                mapping.align_reads()
            assembly = TranscriptAssembly(args)
            if args.step <= 2:
                assembly.assemble()
            if args.step <= 3:
                assembly.create_gtf_list()
                gtf = assembly.merge_transcripts()
                arxivs.assembledGTF = gtf
                comparisons = CompareTranscripts(args, arxivs.assembledGTF)
                compare_dir = comparisons.run_gffcompare()
                arxivs.comparisonsDirectory = compare_dir
                sequences = comparisons.extract_sequences()
                arxivs.RNASequences = sequences

        elif mode == "testing":
            from src.testing import PipelineTesting

            testing = PipelineTesting(args)
            testing.run()

        elif mode == "database":
            validators.validate_database(args, subparser)

            if args.external_gtf is not None and args.external_transcriptome is not None:
                shutil.copy2(args.external_gtf, outdir / "assembled.gtf")
                hisat_dir = outdir / "HISAT"
                hisat_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.external_transcriptome, hisat_dir / "transcripts.fasta")
            elif (args.external_gtf is None) != (args.external_transcriptome is None):
                raise ExternalAssemblyError
            print("Generating the genome database.")
            db = Database(args)
            db.translate()
            dedup_annotated = bool(getattr(args, "dedup_annotated", False))
            drop_ambig_contam = bool(getattr(args, "drop_ambiguous_contaminants", False))
            genome_db = dg.Database("genome_ORFs.fasta", args.proteome, "genome")
            genome_db.mark_annotated()
            genome_db.unify(
                dedup_annotated=dedup_annotated,
                drop_ambiguous_contaminants=drop_ambig_contam,
            )
            print("Genome database generated.")
            db_counts = {"genome_target": genome_db.db_counts}
            if args.transcriptome:
                print("Generating the transcriptome database.")
                transcriptome_db = dg.Database("transcriptome_ORFs.fasta", args.proteome, "transcriptome")
                transcriptome_db.mark_annotated()
                transcriptome_db.unify(
                    dedup_annotated=dedup_annotated,
                    drop_ambiguous_contaminants=drop_ambig_contam,
                )
                db_counts["transcriptome_target"] = transcriptome_db.db_counts
                print("Transcriptome database generated.")
            manifest.record_stage(
                mode="database",
                cli_args=vars(args),
                input_files={"genome": args.genome, "proteome": args.proteome},
                active_policies={
                    "database_maxsize": int(args.maxsize),
                    "database_minsize": int(args.minsize),
                    "starts": list(args.starts) if isinstance(args.starts, (list, tuple)) else str(args.starts),
                    "stops": list(args.stops) if isinstance(args.stops, (list, tuple)) else str(args.stops),
                    "genetic_code_table": int(getattr(args, "table", 11)),
                    "circular": bool(getattr(args, "circular", False)),
                    "dedup_annotated": dedup_annotated,
                    "drop_ambiguous_contaminants": drop_ambig_contam,
                },
                db_counts=db_counts,
            )

        elif mode == "ms":
            decoy_mode = getattr(args, "decoy_mode", "reverse")
            genome = ps.PeptideSearch("Genome", args.mass_spec, "genome_database.fasta", args)
            genome.peptide_identification()
            genome_decoy = Decoy(db="genome_database.fasta", db_type="Genome", decoy_mode=decoy_mode)
            genome_decoy.reverse_sequences().to_fasta()
            genome_decoy_search = ps.PeptideSearch(
                "Genome", args.mass_spec, "Genome/Percolator/Genome_decoy.fasta", args, decoy=True
            )
            genome_decoy_search.peptide_identification()
            decoy_counts = {"genome_decoy": genome_decoy.decoy_counts}
            if args.transcriptome:
                transcriptome = ps.PeptideSearch(
                    "Transcriptome", args.mass_spec, "transcriptome_database.fasta", args
                )
                transcriptome.peptide_identification()
                transcriptome_decoy = Decoy(
                    db="transcriptome_database.fasta", db_type="Transcriptome", decoy_mode=decoy_mode
                )
                transcriptome_decoy.reverse_sequences().to_fasta()
                transcriptome_decoy_search = ps.PeptideSearch(
                    "Transcriptome",
                    args.mass_spec,
                    "Transcriptome/Percolator/Transcriptome_decoy.fasta",
                    args,
                    decoy=True,
                )
                transcriptome_decoy_search.peptide_identification()
                decoy_counts["transcriptome_decoy"] = transcriptome_decoy.decoy_counts
            manifest.record_stage(
                mode="ms",
                cli_args=vars(args),
                active_policies={
                    "decoy_mode": decoy_mode,
                    "java_mem": getattr(args, "java_mem", "48G"),
                    "ms_enzyme": getattr(args, "e", None),
                },
                db_counts=decoy_counts,
            )

        elif mode == "postms":
            validators.validate_postms(args, subparser)
            if getattr(args, "genbank", None) is not None:
                warnings.warn(
                    "--genbank is deprecated and unused by postms (BUG-22B); ignoring supplied path.",
                    UserWarning,
                    stacklevel=2,
                )

            fdr_mode = getattr(args, "fdr_mode", "global")
            protein_fdr = getattr(args, "protein_fdr", None)
            genome = PostMSPipeline(
                args=args,
                filetype="genome",
                folder="Genome",
                qvalue=args.qvalue,
                pep=args.pep,
                fdr_mode=fdr_mode,
                protein_fdr=protein_fdr,
            )
            genome.run()
            fdr_diag = {"genome": genome.fdr_diagnostics}
            if args.transcriptome:
                transcriptome = PostMSPipeline(
                    args=args,
                    filetype="transcriptome",
                    folder="Transcriptome",
                    qvalue=args.qvalue,
                    pep=args.pep,
                    fdr_mode=fdr_mode,
                    protein_fdr=protein_fdr,
                )
                transcriptome.run()
                fdr_diag["transcriptome"] = transcriptome.fdr_diagnostics
            manifest.record_stage(
                mode="postms",
                cli_args=vars(args),
                input_files={"genome": args.genome, "proteome": args.proteome},
                active_policies={
                    "fdr_mode": fdr_mode,
                    "search_input": getattr(args, "search_input", "separate"),
                    "fdr_group": getattr(args, "fdr_group", None),
                    "qvalue": float(args.qvalue),
                    "pep": float(args.pep),
                    "protein_fdr": protein_fdr,
                    "legacy_columns": bool(getattr(args, "legacy_columns", False)),
                    "start_priority": getattr(args, "start_priority", "published_atg_len_only"),
                    "dual_start_policy": getattr(args, "dual_start_policy", "prefer_full_cds_flag"),
                },
                fdr_diagnostics=fdr_diag,
            )

        elif mode == "validate":
            validation = ValidatePipeline(args=args)
            validation.validate_genome()
            validation.validate_transcriptome()
            summ = ResultsSummarizer(args.transcriptome)
            summ.get_results()
            summ.save()
            manifest.record_stage(
                mode="validate",
                cli_args=vars(args),
                active_policies={
                    "legacy_columns": bool(getattr(args, "legacy_columns", False)),
                    "model_scaling_mode": validation.model_scaling_mode,
                    "model_deprecated": validation.model_deprecated,
                },
                model_manifest_sha256=validation.model_manifest_sha256,
            )

        elif mode == "metrics":
            from src.metrics import Metrics

            metrics = Metrics(args=args)
            metrics.count_sequences()
            metrics.plot_aa_dist()
            metrics.plot_orf_numbers()
            metrics.plot_energies()
            metrics.plot_rbs()
            metrics.generate_fasta()
            # metrics.plot_venn_2()

        print(f"uProteInS {mode} step completed.")
    finally:
        os.chdir(orig_cwd)
