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


from __future__ import annotations

import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from Bio import SeqIO
from venn import venn

if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
    matplotlib.use("Agg", force=False)


def _resolve_seq_col(df: pd.DataFrame) -> str | None:
    for col in ("aa_seq", "Protein sequence", "Extended Sequence"):
        if col in df.columns:
            return col
    return None


def _resolve_orf_col(df: pd.DataFrame) -> str | None:
    for col in ("orf_id", "ORF name", "Extended ORF"):
        if col in df.columns:
            return col
    return None


def _format_rbs_label(raw: object) -> str:
    if raw is None or pd.isna(raw) or not str(raw).strip():
        return "Unassessed"
    text = str(raw).strip()
    if text in ("SD absent", "Absent"):
        return "Absent"
    if text == "Leaderless":
        return "Leaderless"
    if "Low to moderate" in text:
        return "Present. Low to\nmoderate binding"
    if "Strong binding" in text:
        return "Present.\nStrong binding"
    return text


class Metrics:
    """Downstream smORF metrics computation and plotting (BUG-24)."""

    def __init__(self, args):
        self.workingDir = str(pathlib.Path.cwd())
        self.outdir = self.workingDir
        self.args = args
        self.transcriptomeDir = f"{self.outdir}/Transcriptome"
        self.genomeDir = f"{self.outdir}/Genome"
        self.maxsize = int(getattr(args, "maxsize", 100))
        self.non_redundant = bool(getattr(args, "non_redundant", False))
        self.metricsDir = f"{self.outdir}/metrics"
        pathlib.Path(self.metricsDir).mkdir(parents=True, exist_ok=True)

        self.RBS: dict = {}
        self.energies: dict = {}
        self.data: dict[str, list[object]] = {
            "microproteins": [],
            "RBS": [],
            "Energies": [],
            "Database": [],
            "Subset": [],
        }
        self.df = pd.DataFrame(self.data)
        self.aa_dist_df = pd.DataFrame(columns=["Amino acid", "Subset", "Database", "Count"])
        self.rbs_counts_df = pd.DataFrame(columns=["Subset", "Database", "RBS", "Count"])

        self.genomeResultsDir = f"{self.genomeDir}/Results"
        self.transcriptomeResultsDir = f"{self.transcriptomeDir}/Results"
        self.genomePreValidation = f"{self.genomeDir}/Results/genome_pre_validation_results.txt"
        self.genomePostValidation = f"{self.genomeDir}/Results/genome_post_validation_results.txt"
        self.transcriptomePreValidation = (
            f"{self.transcriptomeDir}/Results/transcriptome_pre_validation_results.txt"
        )
        self.transcriptomePostValidation = (
            f"{self.transcriptomeDir}/Results/transcriptome_post_validation_results.txt"
        )

        self.colors = ["#6A93E6", "lightgreen"]
        self.palette = {"Genome": "#6A93E6", "Transcriptome": "lightgreen"}
        self.fastaFiles: list[str] = []

    def _deduplicate_non_redundant(self) -> None:
        if not self.non_redundant or self.df.empty:
            return
        # Deduplicate microprotein sequences across databases within each Subset
        self.df = self.df.drop_duplicates(subset=["Subset", "microproteins"]).reset_index(drop=True)

    def count_sequences(self):
        """Load available Genome and optional Transcriptome result tables (v2 or legacy)."""
        self.data = {
            "microproteins": [],
            "RBS": [],
            "Energies": [],
            "Database": [],
            "Subset": [],
        }

        def _load_one(file_path: str, subset: str, db: str) -> None:
            p = pathlib.Path(file_path)
            if not p.is_file():
                return
            df = pd.read_csv(p, sep="\t")
            if df.empty:
                return
            seq_col = _resolve_seq_col(df)
            if seq_col is None:
                return
            df = df.dropna(subset=[seq_col]).copy()
            df[seq_col] = df[seq_col].astype(str)
            df = df[df[seq_col].str.len() <= self.maxsize]
            df = df.drop_duplicates(subset=[seq_col])

            rbs_vals = (
                df["Shine Dalgarno"].tolist()
                if "Shine Dalgarno" in df.columns
                else [None] * len(df)
            )
            energy_vals = (
                pd.to_numeric(df["Free Energy"], errors="coerce").tolist()
                if "Free Energy" in df.columns
                else [float("nan")] * len(df)
            )
            for mp, rbs_v, eng_v in zip(df[seq_col].tolist(), rbs_vals, energy_vals):
                self.data["microproteins"].append(mp)
                self.data["RBS"].append(_format_rbs_label(rbs_v))
                self.data["Energies"].append(eng_v)
                self.data["Subset"].append(subset)
                self.data["Database"].append(db)

        _load_one(self.genomePreValidation, subset="Pre-validation", db="Genome")
        _load_one(self.genomePostValidation, subset="Validated", db="Genome")
        _load_one(self.transcriptomePreValidation, subset="Pre-validation", db="Transcriptome")
        _load_one(self.transcriptomePostValidation, subset="Validated", db="Transcriptome")
        self.df = pd.DataFrame(data=self.data)
        self._deduplicate_non_redundant()
        return self

    def compute_aa_distribution(self) -> pd.DataFrame:
        """Compute amino-acid frequencies normalized to 100% independently per (Database, Subset)."""
        counts: dict[tuple[str, str], dict[str, int]] = {}
        totals: dict[tuple[str, str], int] = {}
        for _, row in self.df.iterrows():
            key = (str(row["Database"]), str(row["Subset"]))
            seq = str(row["microproteins"])
            bucket = counts.setdefault(key, {})
            for aa in seq:
                bucket[aa] = bucket.get(aa, 0) + 1
                totals[key] = totals.get(key, 0) + 1

        rows: list[dict[str, object]] = []
        for (db, subset), aa_map in sorted(counts.items()):
            denom = totals[(db, subset)]
            if denom <= 0:
                continue
            for aa, cnt in sorted(aa_map.items()):
                rows.append({
                    "Amino acid": aa,
                    "Subset": subset,
                    "Database": db,
                    "Count": (cnt / denom) * 100.0,
                })
        self.aa_dist_df = pd.DataFrame(rows, columns=["Amino acid", "Subset", "Database", "Count"])
        return self.aa_dist_df

    def plot_aa_dist(self):
        aa_df = self.compute_aa_distribution()
        plt.figure(figsize=(6, 5))
        if not aa_df.empty:
            plot_df = aa_df[aa_df["Subset"] == "Pre-validation"]
            if plot_df.empty:
                plot_df = aa_df
            active_dbs = [db for db in ("Genome", "Transcriptome") if db in set(plot_df["Database"])]
            sns.barplot(
                data=plot_df,
                x="Amino acid",
                y="Count",
                hue="Database",
                hue_order=active_dbs,
                errorbar=None,
                palette=self.palette,
                edgecolor="black",
            )
            plt.ylabel("Frequency (subset %)")
            sns.despine(top=True, right=True)
        plt.tight_layout()
        plt.savefig(f"{self.metricsDir}/aa_distribution.pdf", dpi=600)
        plt.close("all")
        return aa_df

    def plot_orf_numbers(self):
        active_dbs = [db for db in ("Genome", "Transcriptome") if db in set(self.df["Database"])]
        if not active_dbs:
            active_dbs = ["Genome"]
        rows = []
        for db in active_dbs:
            for subset in ("Pre-validation", "Validated"):
                sub_df = self.df[(self.df["Subset"] == subset) & (self.df["Database"] == db)]
                rows.append({
                    "Microproteins": len(sub_df),
                    "Subset": subset,
                    "Database": db,
                })
        plot_df = pd.DataFrame(rows)
        plt.figure(figsize=(5, 6))
        sns.barplot(
            data=plot_df,
            x="Subset",
            y="Microproteins",
            hue="Database",
            hue_order=active_dbs,
            palette=self.palette,
            edgecolor="black",
        )
        for p in plt.gca().patches:
            if p.get_height() != 0:
                plt.gca().annotate(
                    str(int(p.get_height())),
                    (p.get_x() + p.get_width() / 2.0, p.get_height()),
                    ha="center",
                    va="center",
                    xytext=(0, 10),
                    textcoords="offset points",
                )
        plt.xlabel("Subset")
        plt.ylabel("Counts")
        plt.title("Barplot of Counts by Subset and Database")
        plt.legend(title="Database")
        sns.despine(top=True, right=True)
        plt.tight_layout()
        plt.savefig(f"{self.metricsDir}/identified_microproteins.pdf", dpi=600)
        plt.close("all")
        return plot_df

    def plot_energies(self):
        plt.figure(figsize=(5, 6))
        valid_df = self.df.dropna(subset=["Energies"]).copy() if not self.df.empty else pd.DataFrame()
        if not valid_df.empty:
            active_dbs = [db for db in ("Genome", "Transcriptome") if db in set(valid_df["Database"])]
            sns.boxplot(
                data=valid_df,
                x="Subset",
                hue="Database",
                hue_order=active_dbs,
                y="Energies",
                palette=self.palette,
            )
            sns.despine(top=True, right=True)
        plt.tight_layout()
        plt.savefig(f"{self.metricsDir}/energies_distribution.pdf", dpi=600)
        plt.close("all")
        return valid_df

    def compute_rbs_counts(self) -> pd.DataFrame:
        """Count RBS categories strictly per (Subset, Database, RBS) without summing nested subsets."""
        if self.df.empty:
            self.rbs_counts_df = pd.DataFrame(columns=["Subset", "Database", "RBS", "Count"])
            return self.rbs_counts_df
        grouped = (
            self.df.groupby(["Subset", "Database", "RBS"], dropna=False)
            .size()
            .reset_index(name="Count")
        )
        self.rbs_counts_df = grouped
        return grouped

    def plot_rbs(self, subset: str = "Pre-validation"):
        """Plot RBS counts for a single non-nested subset (default 'Pre-validation', never double-counting)."""
        counts_df = self.compute_rbs_counts()
        plot_df = counts_df[counts_df["Subset"] == subset].copy()
        if plot_df.empty:
            plot_df = counts_df.copy()

        plt.figure(figsize=(6, 6))
        if not plot_df.empty:
            active_dbs = [db for db in ("Genome", "Transcriptome") if db in set(plot_df["Database"])]
            sns.barplot(
                data=plot_df,
                x="RBS",
                y="Count",
                hue="Database",
                hue_order=active_dbs,
                errorbar=None,
                palette=self.palette,
                edgecolor="black",
            )
            plt.legend(title="Database")
            sns.despine(top=True, right=True)
            plt.xlabel("Shine-Dalgarno")
            plt.ylabel("Count")
            for p in plt.gca().patches:
                if p.get_height() != 0:
                    plt.gca().annotate(
                        str(int(p.get_height())),
                        (p.get_x() + p.get_width() / 2.0, p.get_height()),
                        ha="center",
                        va="center",
                        xytext=(0, 10),
                        textcoords="offset points",
                    )
        plt.tight_layout()
        plt.savefig(f"{self.metricsDir}/shine-dalgarno.pdf", dpi=600)
        plt.close("all")
        return counts_df

    def generate_fasta(self):
        self.fastaFiles = []
        specs = [
            (self.transcriptomePreValidation, self.transcriptomeResultsDir, "Pre-validation"),
            (self.transcriptomePostValidation, self.transcriptomeResultsDir, "Validated"),
            (self.genomePreValidation, self.genomeResultsDir, "Pre-validation"),
            (self.genomePostValidation, self.genomeResultsDir, "Validated"),
        ]
        for file_path, out_dir, subset in specs:
            p = pathlib.Path(file_path)
            if not p.is_file():
                continue
            df = pd.read_csv(p, sep="\t")
            seq_col = _resolve_seq_col(df)
            orf_col = _resolve_orf_col(df)
            if seq_col is None or orf_col is None:
                continue
            df = df.dropna(subset=[seq_col]).copy()
            df[seq_col] = df[seq_col].astype(str)
            df = df[df[seq_col].str.len() <= self.maxsize]
            df = df.drop_duplicates(subset=[seq_col])
            fasta_lines = [
                f">{entry}\n{seq}\n"
                for entry, seq in zip(df[orf_col].tolist(), df[seq_col].tolist())
            ]
            dest = pathlib.Path(out_dir) / f"{subset}.fasta"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("".join(fasta_lines), encoding="utf-8")
            self.fastaFiles.append(str(dest))
        return self.fastaFiles

    def plot_venn(self):
        validated = [f for f in self.fastaFiles if "Validated" in pathlib.Path(f).name]
        pre_validation = [f for f in self.fastaFiles if "Pre-validation" in pathlib.Path(f).name]
        for group_files, out_name in (
            (validated, "venn_validated.png"),
            (pre_validation, "venn_pre_validation.png"),
        ):
            if len(group_files) < 2:
                continue
            labels = [
                "Transcriptome" if "Transcriptome" in f else "Genome"
                for f in group_files
            ]
            comp = ResultsComparison(fasta_files=",".join(group_files), groups=",".join(labels))
            comp.gather_microproteins()
            comp.plot_venn(palette=self.colors[::-1], output=f"{self.metricsDir}/{out_name}")

    def plot_venn_2(self, subset: str = "Pre-validation"):
        """Plot Venn overlap between Transcriptome and Genome microproteins for a subset."""
        sub_df = self.df[self.df["Subset"] == subset]
        mps: dict[str, set[str]] = {}
        for db in ("Transcriptome", "Genome"):
            db_seqs = set(sub_df[sub_df["Database"] == db]["microproteins"].tolist())
            if db_seqs:
                mps[db] = db_seqs
        if len(mps) >= 2:
            venn(mps, fontsize=16, cmap=self.colors[: len(mps)])
            plt.tight_layout()
            plt.savefig(f"{self.metricsDir}/venn_{subset.lower().replace('-', '_')}.pdf", dpi=600)
            plt.close("all")
        return mps


class ResultsComparison:
    def __init__(self, fasta_files: str, groups: str):
        self.folders = [f for f in fasta_files.split(",") if f.strip()]
        self.groups = [g for g in groups.split(",") if g.strip()]
        self.microproteins: dict[str, set[str]] = {}

    def gather_microproteins(self):
        for fasta, group in zip(self.folders, self.groups):
            bucket = self.microproteins.setdefault(group, set())
            for record in SeqIO.parse(fasta, "fasta"):
                bucket.add(str(record.seq))
        return self

    def plot_venn(self, palette=None, output: str | None = None):
        if len(self.microproteins) < 2:
            return
        venn(self.microproteins, fontsize=14, cmap=palette)
        plt.tight_layout()
        if output:
            plt.savefig(output, dpi=600)
        plt.close("all")
