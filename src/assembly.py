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

import pathlib
import shutil
import subprocess

from src import cli


class Error(Exception):
    pass


class ReadError(Error):
    def __init__(
        self,
        message=(
            "Inconsistent read information. Provide a set of paired-end "
            "reads, or a set of single end reads."
        ),
    ):
        self.message = message
        super().__init__(self.message)


class ReadMapper:
    """HISAT2 + samtools RNA-Seq mapper with prokaryotic splicing guard and streaming sort."""

    def __init__(self, args):
        self.args = args
        self.gtf = getattr(args, "gtf", None)
        self.genome = getattr(args, "genome", None)
        self.threads = getattr(args, "threads", None)
        self.memory = getattr(args, "memory", None)
        self.allow_splicing = bool(getattr(args, "allow_splicing", False))
        self.is_paired = self._check_read_type()
        self.strandness = getattr(args, "strandness", None)

    def _check_read_type(self) -> bool:
        return getattr(self.args, "single", None) is None

    def create_indexes(self):
        cmd_index = ["hisat2-build"]
        if self.threads is not None:
            cmd_index.extend(["-p", str(self.threads)])
        cmd_index.extend([str(self.genome), "genome"])
        result = subprocess.run(cmd_index, check=False)
        if (code := result.returncode) != 0:
            err = f"hisat2-build finished with non-zero return value: {code}"
            cli.exit(3, err)
        return self

    def align_reads(self):
        pathlib.Path("HISAT/sam").mkdir(exist_ok=True, parents=True)

        if self.is_paired:
            reads1 = list(self.args.reads1)
            reads2 = list(self.args.reads2)
            if len(reads1) != len(reads2):
                raise ReadError(
                    f"Mismatched paired-end read lists: {len(reads1)} reads1 vs {len(reads2)} reads2"
                )
            reads = list(zip(reads1, reads2))
        else:
            reads = list(self.args.single)

        for i, read_data in enumerate(reads):
            read_name = f"aligned_{i}"

            cmd_hisat = [
                "hisat2",
                "-x", "genome",
                "--dta",
            ]
            # METH-05: default --no-spliced-alignment for prokaryotic genomes unless --allow-splicing
            if not self.allow_splicing:
                cmd_hisat.append("--no-spliced-alignment")
            # BUG-18C2: propagate --threads to hisat2
            if self.threads is not None:
                cmd_hisat.extend(["-p", str(self.threads)])
            if self.strandness is not None:
                cmd_hisat.extend(["--rna-strandness", str(self.strandness)])

            cmd_hisat.extend(["-S", f"HISAT/sam/{read_name}.sam"])

            if self.is_paired:
                read_one, read_two = read_data
                cmd_hisat.extend(["-1", str(read_one), "-2", str(read_two)])
            else:
                cmd_hisat.extend(["-U", str(read_data)])

            result = subprocess.run(cmd_hisat, check=False)
            if (code := result.returncode) != 0:
                err = f"hisat2 finished with non-zero return value: {code}"
                cli.exit(3, err)

            self._sort_alignment(read_name)

        return self

    def _sort_alignment(self, read_name: str):
        """Sort SAM directly to BAM via samtools sort without buffering BAM in RAM (BUG-18C1)."""
        pathlib.Path("HISAT/bam").mkdir(exist_ok=True, parents=True)
        sam_path = pathlib.Path(f"HISAT/sam/{read_name}.sam")
        bam_path = pathlib.Path(f"HISAT/bam/{read_name}.bam")

        cmd_sort = [
            "samtools",
            "sort",
            "-O", "bam",
            "-o", str(bam_path),
        ]
        if self.threads is not None:
            cmd_sort.extend(["-@", str(self.threads)])
        if self.memory is not None:
            cmd_sort.extend(["-m", str(self.memory)])
        cmd_sort.append(str(sam_path))

        sort_result = subprocess.run(cmd_sort, check=False)
        if (code := sort_result.returncode) != 0:
            err = f"samtools sort finished with non-zero return value: {code}"
            cli.exit(3, err)

        if sam_path.exists():
            sam_path.unlink()
        return self


class TranscriptAssembly:
    """StringTie transcript assembly with correct strand flags and per-sample abundances."""

    def __init__(self, args):
        self.args = args
        self.threads = getattr(args, "threads", None)
        self.gtf = getattr(args, "gtf", None)
        self.strandness = self._check_strand()

    def _check_strand(self) -> str | None:
        strand = getattr(self.args, "strandness", None)
        if strand in ("RF", "R"):
            return "--rf"
        if strand in ("FR", "F"):
            return "--fr"
        return None

    @staticmethod
    def _discover_bam_files() -> list[pathlib.Path]:
        bam_dir = pathlib.Path("HISAT/bam")
        if bam_dir.is_dir():
            bams = sorted(p for p in bam_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bam")
            if bams:
                return bams
        hisat_dir = pathlib.Path("HISAT")
        if hisat_dir.is_dir():
            return sorted(p for p in hisat_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bam")
        return []

    def assemble(self):
        """Run StringTie per BAM replicate with distinct per-sample abundance outputs (BUG-18A/C3)."""
        out_dir = pathlib.Path("StringTie/gtf_intermediates")
        out_dir.mkdir(exist_ok=True, parents=True)

        for bam_path in self._discover_bam_files():
            sample_stem = bam_path.stem
            cmd_str = [
                "stringtie",
                str(bam_path),
                "-o", f"StringTie/gtf_intermediates/{sample_stem}.gtf",
                "-G", str(self.gtf),
            ]
            if self.strandness:
                cmd_str.append(self.strandness)
            cmd_str.extend([
                "-l", "uproteins",
                "-m", "30",
                "-A", f"StringTie/{sample_stem}_gene_abundances.txt",
            ])
            if self.threads is not None:
                cmd_str.extend(["-p", str(self.threads)])

            result = subprocess.run(cmd_str, check=False)
            if (code := result.returncode) != 0:
                err = f"stringtie finished with non-zero return value: {code}"
                cli.exit(3, err)
        return self

    def create_gtf_list(self):
        gtf_dir = pathlib.Path("StringTie/gtf_intermediates")
        gtf_files = sorted(p for p in gtf_dir.iterdir() if p.is_file() and p.suffix == ".gtf")
        with pathlib.Path("StringTie/gtf_list.txt").open("w", encoding="utf-8") as out:
            out.writelines(f"{p}\n" for p in gtf_files)
        return self

    def merge_transcripts(self):
        cmd_str = [
            "stringtie",
            "--merge",
            "StringTie/gtf_list.txt",
            "-o", "assembled.gtf",
            "-G", str(self.gtf),
            "-m", "30",
            "-l", "uproteins",
        ]
        if self.threads is not None:
            cmd_str.extend(["-p", str(self.threads)])

        result = subprocess.run(cmd_str, check=False)
        if (code := result.returncode) != 0:
            err = f"stringtie --merge finished with non-zero return value: {code}"
            cli.exit(3, err)
        return "assembled.gtf"


class CompareTranscripts:
    def __init__(self, args, assembled_gtf):
        self.assembled_gtf = assembled_gtf
        self.args = args
        self.gffcompare_path = self.args.gffcompare_path
        self.gffread_path = self.args.gffread_path
        self.copy_genome()
        self.index_genome()

    def copy_genome(self) -> None:
        shutil.copy(self.args.genome, "./genome.fasta")

    def index_genome(self):
        cmd_sam = ["samtools", "faidx", "genome.fasta"]
        result = subprocess.run(cmd_sam, check=False)
        if (code := result.returncode) != 0:
            err = f"samtools faidx finished with non-zero status code: {code}"
            cli.exit(3, err)

    def run_gffcompare(self):
        pathlib.Path("RNA_comparisons").mkdir(exist_ok=True)
        cmd_compare = [
            str(self.gffcompare_path),
            "-r", str(self.args.gtf),
            str(self.assembled_gtf),
            "-o", "RNA_comparisons/compared_assembly",
            "-s", "genome.fasta",
        ]
        result = subprocess.run(cmd_compare, check=False)
        if (code := result.returncode) != 0:
            err = f"gffcompare finished with non-zero return code: {code}"
            cli.exit(3, err)
        return "RNA_comparisons"

    def extract_sequences(self):
        pathlib.Path("HISAT").mkdir(exist_ok=True, parents=True)
        cmd_read = [
            str(self.gffread_path),
            "-w", "HISAT/transcripts.fasta",
            "-g", "genome.fasta",
            str(self.assembled_gtf),
        ]
        result = subprocess.run(cmd_read, check=False)
        if (code := result.returncode) != 0:
            err = f"gffread finished with non-zero return code: {code}"
            cli.exit(3, err)
        return "HISAT/transcripts.fasta"
