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


import logging
import os
import pathlib
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from Bio import SeqIO

from ..schema import ORFCatalog, normalize_deamidation, normalize_il, normalize_peptide
from ..sequtils import (
    Enrichment,
    GenomeCoordinates,
    GenomeCoordinatesRNA,
    PercolatorUTP,
    RefSeqGFF,
    StillCounting,
    StringTieGFF,
)
from ..sequtils.postsearch import LinkData, SequenceFinder, TSVChunks
from ..sequtils.utilities import PercolatorConverter


logger = logging.getLogger(__name__)


def _protein_tokens(protein_field: str) -> list[str]:
    return [tok.strip() for tok in str(protein_field).split(",") if tok.strip()]


def _strip_decoy_prefix(token: str) -> str:
    return token[6:] if token.startswith("decoy_") else token


def _is_anno_or_contam_token(token: str) -> bool:
    base = _strip_decoy_prefix(token)
    return (
        "_ANNO" in base
        or "_CONTAM" in base
        or base.startswith("contaminant_")
        or base.startswith("Reverse_contaminant_")
    )


def _is_contam_token(token: str) -> bool:
    base = _strip_decoy_prefix(token)
    return "_CONTAM" in base or base.startswith("contaminant_") or base.startswith("Reverse_contaminant_")


def build_eligible_novel_set(
    target_fasta: str | pathlib.Path,
    decoy_fasta: str | pathlib.Path,
    reference_seqs: Optional[Iterable[str]] = None,
) -> tuple[set[str], set[str], dict[str, int]]:
    """Contract 2 Pass 2: build strictly paired 1:1 eligible novel target & decoy ID sets.

    Any predicted novel ORF whose full sequence matches an ``_ANNO`` or ``_CONTAM`` protein
    (exact or ``I``/``L``-normalized) is excluded from BOTH ``E_novel_targets`` and its paired
    ``decoy_<orf_id>`` in ``E_novel_decoys`` so subgroup FDR denominators never drift.
    """
    ref_exact: set[str] = set()
    ref_il: set[str] = set()
    if reference_seqs is not None:
        for seq in reference_seqs:
            s = str(seq).strip().upper()
            if s:
                ref_exact.add(s)
                ref_il.add(normalize_il(s))

    target_novel: dict[str, str] = {}
    for rec in SeqIO.parse(str(target_fasta), "fasta"):
        seq = str(rec.seq).strip().upper()
        if not seq:
            continue
        if _is_anno_or_contam_token(rec.id):
            ref_exact.add(seq)
            ref_il.add(normalize_il(seq))
        else:
            target_novel[rec.id] = seq

    decoy_novel: set[str] = set()
    for rec in SeqIO.parse(str(decoy_fasta), "fasta"):
        if not rec.id.startswith("decoy_"):
            continue
        base_id = _strip_decoy_prefix(rec.id)
        if not _is_anno_or_contam_token(base_id):
            decoy_novel.add(base_id)

    excluded_exact_or_il = 0
    eligible_targets: set[str] = set()
    for orf_id, seq in target_novel.items():
        if seq in ref_exact or normalize_il(seq) in ref_il:
            excluded_exact_or_il += 1
            continue
        if orf_id in decoy_novel:
            eligible_targets.add(orf_id)

    eligible_decoys = {f"decoy_{oid}" for oid in eligible_targets}
    assert len(eligible_targets) == len(eligible_decoys), (
        f"Paired novel symmetry violated: {len(eligible_targets)} targets vs {len(eligible_decoys)} decoys"
    )
    stats = {
        "total_target_novel": len(target_novel),
        "total_decoy_novel": len(decoy_novel),
        "excluded_exact_or_il_novel_orfs": excluded_exact_or_il,
        "eligible_novel_targets": len(eligible_targets),
        "eligible_novel_decoys": len(eligible_decoys),
        "paired_1to1": len(eligible_targets) == len(eligible_decoys),
    }
    return eligible_targets, eligible_decoys, stats


def compute_subgroup_fdr(
    psm_df: pd.DataFrame,
    eligible_novel_ids: Optional[set[str]] = None,
    reference_seqs: Optional[Iterable[str]] = None,
    score_col: str = "score",
    label_col: str = "Label",
    protein_col: str = "proteinIds",
    peptide_col: str = "peptide",
    qvalue_cutoff: float = 0.01,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Contract 2 / METH-01 + METH-02: symmetric novel-class subgroup FDR computation.

    - Excludes ``_ANNO`` and ``_CONTAM`` hits from ``T_novel`` (logging ``_CONTAM`` target
      counts in QC diagnostics only).
    - Excludes ``decoy_*_ANNO``, ``decoy_*_CONTAM``, and any decoy whose paired target is
      outside ``eligible_novel_ids`` from ``D_novel``.
    - Applies identical exact and ``I``/``L``-normalized peptide exclusion against
      ``reference_seqs`` (``_ANNO`` + forward ``_CONTAM``) to BOTH ``T_novel`` and ``D_novel``.
    - Computes monotonic reverse-cumulative subgroup q-values ``min_{j>=i}(D(j)/max(T(j),1))``.
    """
    df = psm_df.copy()
    if df.empty:
        return df, {
            "n_novel_targets": 0,
            "n_novel_decoys": 0,
            "n_passing_targets": 0,
            "contam_target_hits": 0,
            "il_excluded_targets": 0,
            "il_excluded_decoys": 0,
            "paired_1to1": True,
        }

    ref_list = [str(s).strip().upper() for s in (reference_seqs or []) if str(s).strip()]
    big_exact = "\n".join(ref_list)
    big_il = normalize_il(big_exact)
    big_deam = normalize_deamidation(big_exact)

    if label_col in df.columns:
        labels = pd.to_numeric(df[label_col], errors="coerce").fillna(1).astype(int)
    else:
        labels = df[protein_col].astype(str).apply(
            lambda p: -1 if any(tok.startswith("decoy_") for tok in _protein_tokens(p)) else 1
        )
    df["_label"] = labels

    keep_mask: list[bool] = []
    deam_flags: list[bool] = []
    contam_target_hits = 0
    il_excluded_targets = 0
    il_excluded_decoys = 0

    for idx, row in df.iterrows():
        lab = int(row["_label"])
        tokens = _protein_tokens(row[protein_col])
        if lab == 1:
            if any(_is_contam_token(tok) for tok in tokens):
                contam_target_hits += 1
            if any(_is_anno_or_contam_token(tok) for tok in tokens) or any(
                tok.startswith("decoy_") for tok in tokens
            ):
                keep_mask.append(False)
                deam_flags.append(False)
                continue
            if eligible_novel_ids is not None and not any(tok in eligible_novel_ids for tok in tokens):
                keep_mask.append(False)
                deam_flags.append(False)
                continue
        else:
            # Strict D_novel: every token must be a decoy_ whose paired target is eligible novel
            if not any(tok.startswith("decoy_") for tok in tokens):
                keep_mask.append(False)
                deam_flags.append(False)
                continue
            if any(_is_anno_or_contam_token(tok) for tok in tokens):
                keep_mask.append(False)
                deam_flags.append(False)
                continue
            if eligible_novel_ids is not None and not any(
                _strip_decoy_prefix(tok) in eligible_novel_ids for tok in tokens if tok.startswith("decoy_")
            ):
                keep_mask.append(False)
                deam_flags.append(False)
                continue

        # Symmetric exact + I/L peptide novelty filter (METH-02) applied to BOTH targets & decoys
        deam_match = False
        if ref_list and peptide_col in df.columns:
            norm_pep = normalize_peptide(str(row[peptide_col]))
            if norm_pep in big_exact or normalize_il(norm_pep) in big_il:
                if lab == 1:
                    il_excluded_targets += 1
                else:
                    il_excluded_decoys += 1
                keep_mask.append(False)
                deam_flags.append(False)
                continue
            deam_match = normalize_deamidation(norm_pep) in big_deam

        keep_mask.append(True)
        deam_flags.append(deam_match)

    df["deamidation_match"] = deam_flags
    novel_df = df[keep_mask].copy()
    if novel_df.empty:
        return novel_df.drop(columns=["_label"]), {
            "n_novel_targets": 0,
            "n_novel_decoys": 0,
            "n_passing_targets": 0,
            "contam_target_hits": contam_target_hits,
            "il_excluded_targets": il_excluded_targets,
            "il_excluded_decoys": il_excluded_decoys,
            "paired_1to1": True,
        }

    novel_df["_score_num"] = pd.to_numeric(novel_df[score_col], errors="coerce").fillna(-np.inf)
    # Sort descending by score; within tied scores evaluate threshold totals conservatively
    novel_df = novel_df.sort_values(
        by=["_score_num", "_label"], ascending=[False, True], kind="mergesort"
    ).reset_index(drop=True)

    scores = novel_df["_score_num"].to_numpy()
    is_target = (novel_df["_label"] == 1).to_numpy()
    cum_t = np.cumsum(is_target)
    cum_d = np.cumsum(~is_target)

    # Collapse ties so every row sharing score s receives the full threshold ratio D(>=s)/T(>=s)
    n_rows = len(scores)
    tie_end = np.arange(n_rows)
    for i in range(n_rows - 2, -1, -1):
        if scores[i] == scores[i + 1]:
            tie_end[i] = tie_end[i + 1]
    thr_t = cum_t[tie_end]
    thr_d = cum_d[tie_end]
    raw_fdr = np.where(thr_t > 0, thr_d / np.maximum(thr_t, 1), 1.0)
    raw_fdr = np.minimum(raw_fdr, 1.0)
    subgroup_q = np.minimum.accumulate(raw_fdr[::-1])[::-1]
    novel_df["subgroup_qvalue"] = subgroup_q

    target_only = novel_df[novel_df["_label"] == 1].drop(columns=["_label", "_score_num"]).copy()
    n_t = int(is_target.sum())
    n_d = int((~is_target).sum())
    n_pass = int((target_only["subgroup_qvalue"] <= float(qvalue_cutoff)).sum())
    diagnostics = {
        "n_novel_targets": n_t,
        "n_novel_decoys": n_d,
        "n_passing_targets": n_pass,
        "qvalue_cutoff": float(qvalue_cutoff),
        "contam_target_hits": contam_target_hits,
        "il_excluded_targets": il_excluded_targets,
        "il_excluded_decoys": il_excluded_decoys,
        "paired_1to1": True,
    }
    return target_only, diagnostics


class PostPercolator(object):
    def __init__(self, args, folder, filetype):
        self.args = args
        self.folder = folder
        self.percDir = f'{self.folder}/post_perc'
        self.filetype = filetype
        self.fdr_diagnostics: dict[str, object] = {}
        self.__check_dir()

    def __check_dir(self):
        os.makedirs(self.percDir, exist_ok=True)

    def convert_output(self):
        """ Fix some inconsistencies. Pre-processing step. """
        print('Converting output\n')
        pout = PercolatorConverter(pout=f'{self.folder}/Percolator/{self.filetype}_results_psm.txt', conversion_file='.',
                                   handle='psm', gff=self.args.gff)
        pout.convert_entries(pattern='WP', output=f"{self.percDir}/{self.filetype}_converted_psm")

    def get_coordinates_rna(self):
        """ Finds the genome coordinates of each transcript. Must be used on transcriptome database exclusively. """
        print('Getting coordinates\n')
        str_gff = StringTieGFF(gff='assembled.gtf')
        orf_dict = str_gff.get_dict()
        ref_gff = RefSeqGFF(gff=self.args.gff)
        ref_dict = ref_gff.get_dict()
        coordinates = GenomeCoordinatesRNA(f'{self.percDir}/{self.filetype}_converted_psm.txt', orf_dict,
                                           ref_dict)
        coordinates.get_proteins().save_table(output=f'{self.percDir}/{self.filetype}_psm_coords')
        return self

    def get_coordinates_genome(self):
        """ Finds the genome coordinates of each ORF from the genome database. """
        print('Getting coordinates\n')
        ref_gff = RefSeqGFF(gff=self.args.gff)
        ref_dict = ref_gff.get_dict()
        coordinates = GenomeCoordinates(f'{self.percDir}/{self.filetype}_converted_psm.txt', ref_dict)
        coordinates.get_coords().save_table(output=f'{self.percDir}/{self.filetype}_psm_coords')
        return self

    def filter_novel(self):
        print('Filtering novel peptides\n')
        from ..database.database_generator import DEFAULT_CONTAMINANTS_PATH

        proteome_path = getattr(self.args, "proteome", None)
        anno = AnnoFilter(
            f'{self.percDir}/{self.filetype}_psm_coords.txt',
            proteome_fasta=proteome_path,
            contaminants_fasta=DEFAULT_CONTAMINANTS_PATH,
        )
        anno.remove_annotated(f'{self.percDir}/{self.filetype}_no_anno.txt')
        self.fdr_diagnostics["anno_filter"] = {
            "contam_target_hits": anno.contam_target_hits,
            "exact_or_il_excluded": anno.exact_or_il_excluded,
        }

    def unique_peptides(self):
        """Classify and filter unique novel peptides using PercolatorUTP (BUG-03A)."""
        print("Removing non-unique peptides\n")
        qval = float(getattr(self.args, "qvalue", 0.01))
        pep = float(getattr(self.args, "pep", 1.0))
        unique = PercolatorUTP(
            coord_df=f'{self.percDir}/{self.filetype}_no_anno.txt',
            pep=pep,
            qvalue=qval,
        )
        unique.get_utps().save_table(output=f'{self.percDir}/{self.filetype}_utps', keep='all')
        return self

    def peptide_fdr_filter(self, qvalue: float = 0.01, pep: float = 1.0):
        """Enforce peptide-level FDR from Percolator _pep_results.txt alongside PSM-level FDR (BUG-03B)."""
        pep_results_path = pathlib.Path(f'{self.folder}/Percolator/{self.filetype}_pep_results.txt')
        utps_path = pathlib.Path(f'{self.percDir}/{self.filetype}_utps.txt')
        if not pep_results_path.is_file() or not utps_path.is_file():
            return self

        pep_df = pd.read_csv(pep_results_path, sep='\t')
        utp_df = pd.read_csv(utps_path, sep='\t')
        if pep_df.empty or utp_df.empty:
            return self

        pep_df = pep_df[pep_df["q-value"].astype(str) != "q-value"].copy()
        pep_q = pd.to_numeric(pep_df["q-value"], errors="coerce")
        pass_mask = pep_q <= float(qvalue)
        if "posterior_error_prob" in pep_df.columns:
            pep_pep = pd.to_numeric(pep_df["posterior_error_prob"], errors="coerce")
            pass_mask = pass_mask & (pep_pep <= float(pep))
        if "proteinIds" in pep_df.columns:
            pass_mask = pass_mask & (
                pep_df["proteinIds"].astype(str).str.contains("_ANNO|_CONTAM|decoy_", case=False, na=False) == False
            )

        passing_peps = {
            normalize_peptide(str(p))
            for p in pep_df.loc[pass_mask, "peptide"].dropna().tolist()
        }
        before = len(utp_df)
        utp_norm = utp_df["peptide"].astype(str).apply(normalize_peptide)
        filtered = utp_df[utp_norm.isin(passing_peps)].copy()
        filtered.to_csv(utps_path, sep='\t', index=False)
        self.fdr_diagnostics["peptide_fdr"] = {
            "qvalue": float(qvalue),
            "pep": float(pep),
            "psms_before": before,
            "psms_after": len(filtered),
            "passing_unique_peptides": len(passing_peps),
        }
        return self

    def protein_fdr_filter(self, protein_fdr: Optional[float] = None):
        """Read Percolator ``_protein_results.txt`` to annotate ``protein_qvalue`` & ``single_peptide_only``
        and enforce protein-level FDR when ``protein_fdr`` is provided (BUG-03B)."""
        prot_results_path = pathlib.Path(f'{self.folder}/Percolator/{self.filetype}_protein_results.txt')
        utps_path = pathlib.Path(f'{self.percDir}/{self.filetype}_utps.txt')
        if not prot_results_path.is_file() or not utps_path.is_file():
            return self

        prot_df = pd.read_csv(prot_results_path, sep='\t')
        utp_df = pd.read_csv(utps_path, sep='\t')
        if utp_df.empty:
            return self

        prot_q_map: dict[str, float] = {}
        prot_pep_sets: dict[str, set[str]] = {}
        if not prot_df.empty and "ProteinId" in prot_df.columns:
            prot_df = prot_df[prot_df["q-value"].astype(str) != "q-value"].copy()
            for _, row in prot_df.iterrows():
                raw_ids = _protein_tokens(row["ProteinId"])
                q_val = pd.to_numeric(row.get("q-value"), errors="coerce")
                q_float = float(q_val) if pd.notna(q_val) else 1.0
                peps_field = str(row.get("peptideIds", "") or "").strip()
                pep_tokens = [
                    normalize_peptide(tok)
                    for tok in peps_field.split()
                    if tok.strip()
                ]
                for pid in raw_ids:
                    if _is_anno_or_contam_token(pid) or pid.startswith("decoy_"):
                        continue
                    prev = prot_q_map.get(pid)
                    if prev is None or q_float < prev:
                        prot_q_map[pid] = q_float
                    prot_pep_sets.setdefault(pid, set()).update(pep_tokens)

        # Also count distinct normalized peptides observed per protein in UTPs
        utp_pep_counts: dict[str, set[str]] = {}
        for raw_prots, raw_pep in zip(
            utp_df["proteinIds"].astype(str).tolist(),
            utp_df["peptide"].astype(str).tolist(),
        ):
            norm_p = normalize_peptide(raw_pep)
            for pid in _protein_tokens(raw_prots):
                utp_pep_counts.setdefault(pid, set()).add(norm_p)

        row_qvals: list[float] = []
        row_single_pep: list[bool] = []
        row_pass: list[bool] = []
        for raw_prots in utp_df["proteinIds"].astype(str).tolist():
            pids = [
                pid for pid in _protein_tokens(raw_prots)
                if not (_is_anno_or_contam_token(pid) or pid.startswith("decoy_"))
            ]
            q_candidates = [prot_q_map[pid] for pid in pids if pid in prot_q_map]
            best_q = min(q_candidates) if q_candidates else 1.0
            max_distinct_peps = max(
                (len(prot_pep_sets.get(pid, set()) | utp_pep_counts.get(pid, set())) for pid in pids),
                default=0,
            )
            row_qvals.append(best_q)
            row_single_pep.append(max_distinct_peps <= 1)
            row_pass.append(True if protein_fdr is None else best_q <= float(protein_fdr))

        before = len(utp_df)
        out_df = utp_df.copy()
        out_df["protein_qvalue"] = row_qvals
        out_df["single_peptide_only"] = row_single_pep
        out_df["protein_fdr_pass"] = row_pass
        if protein_fdr is not None:
            out_df = out_df[out_df["protein_fdr_pass"]].copy()
        out_df.to_csv(utps_path, sep='\t', index=False)

        self.fdr_diagnostics["protein_fdr"] = {
            "mode": "filter" if protein_fdr is not None else "annotate_only",
            "cutoff": float(protein_fdr) if protein_fdr is not None else None,
            "proteins_in_results": len(prot_q_map),
            "psms_before": before,
            "psms_after": len(out_df),
            "single_peptide_only_psms": int(sum(row_single_pep)),
        }
        return self

    def apply_fdr_mode(self, fdr_mode: str = "global", qvalue: float = 0.01):
        """Record paired novel-subgroup FDR diagnostics and optionally filter when fdr_mode=='subgroup' (METH-01)."""
        pin_path = pathlib.Path(f'{self.folder}/Percolator/{self.folder}_pin.txt')
        target_fa = pathlib.Path(f'{self.filetype}_database.fasta')
        decoy_fa = pathlib.Path(f'{self.folder}/Percolator/{self.folder}_decoy.fasta')
        utps_path = pathlib.Path(f'{self.percDir}/{self.filetype}_utps.txt')
        if not (pin_path.is_file() and target_fa.is_file() and decoy_fa.is_file()):
            self.fdr_diagnostics["fdr_mode"] = fdr_mode
            return self

        eligible_targets, _, pair_stats = build_eligible_novel_set(target_fa, decoy_fa)
        pin_df = pd.read_csv(pin_path, sep='\t')
        prot_col = "Proteins" if "Proteins" in pin_df.columns else "proteinIds"
        pep_col = "Peptide" if "Peptide" in pin_df.columns else "peptide"
        score_col = "lnEValue" if "lnEValue" in pin_df.columns else "score"

        ref_seqs = [
            str(rec.seq).strip().upper()
            for rec in SeqIO.parse(str(target_fa), "fasta")
            if _is_anno_or_contam_token(rec.id) and str(rec.seq).strip()
        ]
        novel_scored, diag = compute_subgroup_fdr(
            pin_df,
            eligible_novel_ids=eligible_targets,
            reference_seqs=ref_seqs,
            score_col=score_col,
            label_col="Label",
            protein_col=prot_col,
            peptide_col=pep_col,
            qvalue_cutoff=qvalue,
        )
        diag.update(pair_stats)
        diag["active_fdr_mode"] = fdr_mode
        self.fdr_diagnostics["subgroup_fdr"] = diag

        if fdr_mode == "subgroup" and utps_path.is_file() and not novel_scored.empty:
            spec_col = "SpecId" if "SpecId" in novel_scored.columns else "PSMId"
            passing_ids = set(
                novel_scored.loc[novel_scored["subgroup_qvalue"] <= float(qvalue), spec_col].astype(str)
            )
            utp_df = pd.read_csv(utps_path, sep='\t')
            if not utp_df.empty and "PSMId" in utp_df.columns:
                utp_df = utp_df[utp_df["PSMId"].astype(str).isin(passing_ids)].copy()
                utp_df.to_csv(utps_path, sep='\t', index=False)
        return self

    def msgf_info(self):
        """ Adds MSGF info to percolator's output. """
        print('Adding MSGF info\n')
        tsv_dir = pathlib.Path(self.folder) / "tsv_msgf"
        search_out = pathlib.Path(f'{self.percDir}/{self.filetype}_search.tsv')
        tsv_files = sorted(tsv_dir.glob("*.tsv"))
        frames = [pd.read_csv(f, sep='\t') for f in tsv_files if f.stat().st_size > 0]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(search_out, sep='\t', index=False)
        else:
            search_out.write_text("")
        if self.args.transcriptome and self.filetype == 'transcriptome':
            chunks = TSVChunks(folder='Transcriptome', filetype='transcriptome')
            chunks.filter_search()
        if self.filetype == 'genome':
            chunks = TSVChunks(folder=self.folder, filetype=self.filetype)
            chunks.filter_search()
        link = LinkData(f'{self.percDir}/{self.filetype}_chunk_search.tsv', f'{self.percDir}/{self.filetype}_utps.txt')
        link.filter_msgf(f'{self.percDir}/{self.filetype}_linked')

    def protein_seqs(self):
        """
        Adds protein seqs to the output.
        """
        print('Adding protein sequences\n')
        seq = SequenceFinder(f'{self.percDir}/{self.filetype}_linked.tsv', f'{self.filetype}_database.fasta')
        seq.df_proteins().save(f'{self.percDir}/{self.filetype}_proteined')

    def protein_threshold(self):
        """
        Applies a protein FDR to the results.
        """
        print('Protein threshold\n')
        protein = ProteinFDR(folder=self.folder, filetype=self.filetype)
        protein.protein_cutoff()
        protein.apply_to_psm()
        protein.filter_from_utp()
        protein.add_proteins(f'{self.percDir}/{self.filetype}_results_02.txt')

    def add_coordinates(self, qvalue=0.01, pep=1.0, catalog_path: Optional[str | pathlib.Path] = None):
        coords = Coordinator(
            proteined=f'{self.percDir}/{self.filetype}_proteined.tsv',
            utps=f'{self.percDir}/{self.filetype}_utps.txt',
            qvalue=qvalue,
            pep=pep,
            catalog_path=catalog_path,
        )
        coords.add_information(f'{self.percDir}/{self.filetype}_results_02.txt')


class AnnoFilter(object):
    """Contract 2 / METH-02 novelty filter removing _ANNO, _CONTAM, decoy_, and exact/I-L proteome matches."""

    def __init__(self, df, proteome_fasta: Optional[str | pathlib.Path] = None, contaminants_fasta: Optional[str | pathlib.Path] = None):
        self.df = pd.read_csv(df, sep='\t')
        self.proteome_fasta = proteome_fasta
        self.contaminants_fasta = contaminants_fasta
        self.contam_target_hits = 0
        self.exact_or_il_excluded = 0

    def _load_reference_sequences(self) -> list[str]:
        seqs: list[str] = []
        for path in (self.proteome_fasta, self.contaminants_fasta):
            if path is not None and pathlib.Path(path).is_file():
                for rec in SeqIO.parse(str(path), "fasta"):
                    if str(rec.id).startswith("Reverse_"):
                        continue
                    s = str(rec.seq).strip().upper()
                    if s:
                        seqs.append(s)
        return seqs

    def remove_annotated(self, output):
        df = self.df.copy()
        if df.empty:
            df.to_csv(output, sep='\t', index=False)
            return self

        prot_series = df["proteinIds"].astype(str)
        self.contam_target_hits = int(
            prot_series.apply(lambda p: any(_is_contam_token(tok) for tok in _protein_tokens(p))).sum()
        )
        df = df[~prot_series.apply(lambda p: any(_is_anno_or_contam_token(tok) or tok.startswith("decoy_") for tok in _protein_tokens(p)))].copy()

        ref_seqs = self._load_reference_sequences()
        if ref_seqs and "peptide" in df.columns and not df.empty:
            big_exact = "\n".join(ref_seqs)
            big_il = normalize_il(big_exact)
            big_deam = normalize_deamidation(big_exact)
            keep = []
            deam = []
            for raw_pep in df["peptide"].astype(str).tolist():
                norm = normalize_peptide(raw_pep)
                if norm in big_exact or normalize_il(norm) in big_il:
                    self.exact_or_il_excluded += 1
                    keep.append(False)
                    deam.append(False)
                else:
                    keep.append(True)
                    deam.append(normalize_deamidation(norm) in big_deam)
            df["deamidation_match"] = deam
            df = df[keep].copy()

        df.to_csv(output, sep='\t', index=False)
        return self


def _extract_protein_id_tokens(raw_protein: str) -> set[str]:
    """Extract exact protein IDs from MS-GF+ ';'/'(' formatted Protein columns (no regex)."""
    tokens: set[str] = set()
    for part in str(raw_protein).replace(";", ",").split(","):
        tok = part.strip().split("(")[0].strip()
        if tok:
            tokens.add(tok)
    return tokens


class Coordinator(object):
    def __init__(
        self,
        utps,
        proteined,
        qvalue=0.01,
        pep=1.0,
        catalog_path: Optional[str | pathlib.Path] = None,
    ):
        self.UTPs = pd.read_csv(utps, sep='\t')
        if not self.UTPs.empty and "q-value" in self.UTPs.columns:
            self.UTPs = self.UTPs[self.UTPs["q-value"].astype(str) != "q-value"].copy()
            # Only apply q-value / PEP cutoff if UTPs were not already filtered by PercolatorUTP
            if "Unique Peptide" not in self.UTPs.columns:
                self.UTPs["q-value"] = pd.to_numeric(self.UTPs["q-value"], errors="coerce")
                mask = self.UTPs["q-value"] <= float(qvalue)
                if "posterior_error_prob" in self.UTPs.columns:
                    pep_vals = pd.to_numeric(self.UTPs["posterior_error_prob"], errors="coerce")
                    mask = mask & (pep_vals <= float(pep))
                self.UTPs = self.UTPs[mask].copy()
        self.proteined = pd.read_csv(proteined, sep='\t')
        self.catalog_index = (
            ORFCatalog(catalog_path).read_index()
            if catalog_path is not None and pathlib.Path(catalog_path).is_file()
            else {}
        )
        self.coordinates = self._get_coordinates()

    def _get_coordinates(self):
        coordict = {}
        if self.UTPs.empty:
            return coordict
        coordinates = self.UTPs["Genome Coordinates"].tolist()
        orfs = self.UTPs["proteinIds"].tolist()
        for coords, orf in zip(coordinates, orfs):
            coord_list = [c.strip() for c in str(coords).split(",")]
            orf_list = [o.strip() for o in str(orf).split(",")]
            for i in range(min(len(coord_list), len(orf_list))):
                oid = orf_list[i]
                if oid not in coordict:
                    rec = self.catalog_index.get(oid)
                    if rec is not None:
                        coordict[oid] = f"{rec.genome_start}-{rec.genome_end}"
                    else:
                        coordict[oid] = coord_list[i]
        return coordict

    def add_information(self, output):
        if self.proteined.empty or not self.coordinates:
            ndf = pd.DataFrame(columns=list(self.proteined.columns) + ["Genome Coordinates"])
            ndf.to_csv(output, sep='\t', index=False)
            return self

        token_sets = [
            _extract_protein_id_tokens(p) for p in self.proteined["Protein"].tolist()
        ]
        frames = []
        for protein, coord_str in self.coordinates.items():
            mask = [protein in toks for toks in token_sets]
            if not any(mask):
                continue
            df = self.proteined.loc[mask].copy()
            n_rows = len(df)
            df.insert(min(8, len(df.columns)), "entry", [protein] * n_rows)
            df.insert(min(5, len(df.columns)), "Genome Coordinates", [coord_str] * n_rows)
            rec = self.catalog_index.get(protein)
            if rec is not None:
                df["orf_id"] = protein
                df["contig"] = rec.contig
                df["strand"] = rec.strand
                df["genome_start"] = rec.genome_start
                df["genome_end"] = rec.genome_end
                df["genome_stop_coord"] = rec.genome_stop_coord
            frames.append(df)
        if frames:
            ndf = pd.concat(frames, ignore_index=True).drop_duplicates()
            ndf = ndf.drop(columns='Protein')
            ndf = ndf.rename(columns={'entry': 'Protein'})
        else:
            ndf = pd.DataFrame(columns=list(self.proteined.columns) + ["Genome Coordinates"])
        ndf.to_csv(output, sep='\t', index=False)
        return self


class ProteinFDR(object):
    def __init__(self, folder, filetype, fdr=0.01):
        self.folder = folder
        self.filetype = filetype
        self.fdr = fdr
        self.percDir = f'{self.folder}/post_perc'
        self.filteredProtein = None
        self.__cat_protein_results()

    def __cat_protein_results(self):
        self.catProteinFile = f'{self.percDir}/{self.filetype}_cat_protein_results.txt'
        perc_dir = pathlib.Path(self.folder) / "Percolator"
        files = sorted(perc_dir.glob("*protein_results*"))
        frames = [pd.read_csv(f, sep='\t') for f in files if f.is_file() and f.stat().st_size > 0]
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(self.catProteinFile, sep='\t', index=False)
        else:
            pathlib.Path(self.catProteinFile).write_text("ProteinId\tProteinGroupId\tq-value\tposterior_error_prob\tpeptideIds\n")
        return self

    def protein_cutoff(self):
        df = pd.read_csv(self.catProteinFile, sep='\t')
        df = df[df["q-value"].astype(str) != "q-value"].copy()
        df["q-value"] = pd.to_numeric(df["q-value"], errors="coerce")
        self.filteredProtein = df[df["q-value"] <= float(self.fdr)].copy()
        return self

    def apply_to_psm(self):
        """Filter {filetype}_proteined by exact protein IDs in self.filteredProtein."""
        prot_ids = self.filteredProtein["ProteinId"].astype(str)
        keep_prot = ~prot_ids.apply(
            lambda p: any(_is_anno_or_contam_token(tok) or tok.startswith("decoy_") for tok in _protein_tokens(p))
        )
        passing_ids = {
            tok
            for p in prot_ids[keep_prot].tolist()
            for tok in _protein_tokens(p)
        }
        results = pd.read_csv(f'{self.percDir}/{self.filetype}_proteined.tsv', sep='\t')
        mask = [bool(_extract_protein_id_tokens(p) & passing_ids) for p in results["Protein"].tolist()]
        filtered_results = results.loc[mask].drop_duplicates()
        self.ProteinPSMFiltered = f'{self.percDir}/{self.filetype}_psm_protein_filtered.txt'
        filtered_results.to_csv(self.ProteinPSMFiltered, sep='\t', index=False)
        return self

    def __get_utp_prots_and_coords(self):
        utps = f'{self.percDir}/{self.filetype}_utps.txt'
        utp_df = pd.read_csv(utps, sep='\t')
        prots_utp = utp_df["proteinIds"].tolist()
        coords_utp = utp_df["Genome Coordinates"].tolist()
        prots = []
        coords = []
        for prot_list, coord_list in zip(prots_utp, coords_utp):
            splat_prot = str(prot_list).split(",")
            splat_coords = str(coord_list).split(",")
            for prot, coord in zip(splat_prot, splat_coords):
                prots.append(prot.strip())
                coords.append(coord.strip())
        return prots, coords

    def __rename_orfs(self):
        """ Removes the (...) from ORFs entries inside psm_protein_filtered.txt"""
        df = pd.read_csv(f'{self.percDir}/{self.filetype}_psm_protein_filtered.txt', sep='\t')
        renamed = [str(name).split("(")[0].strip() for name in df["Protein"].tolist()]
        df = df.drop(columns="Protein")
        df.insert(min(8, len(df.columns)), "Protein", renamed)
        return df

    def filter_from_utp(self):
        """Filter protein FDR results against filetype_utps.txt and attach coordinates."""
        prots, coords = self.__get_utp_prots_and_coords()
        df = self.__rename_orfs()
        frames = []
        for prot, coord in zip(prots, coords):
            ndf = df[df["Protein"] == prot].copy()
            if ndf.empty:
                continue
            ndf.insert(min(5, len(ndf.columns)), "Genome Coordinates", [coord] * len(ndf))
            frames.append(ndf)
        if frames:
            filtered_df = pd.concat(frames, ignore_index=True).drop_duplicates()
        else:
            filtered_df = pd.DataFrame(columns=list(df.columns) + ["Genome Coordinates"])
        filtered_df.to_csv(f"{self.percDir}/{self.filetype}_results_01.txt", sep='\t', index=False)
        return self

    def __read_db(self):
        protein_dict = {}
        db = f'{self.filetype}_database.fasta'
        for record in SeqIO.parse(db, 'fasta'):
            if str(record.description) not in protein_dict:
                protein_dict[str(record.description)] = str(record.seq)
        return protein_dict

    def add_proteins(self, output):
        db_proteins = self.__read_db()
        results = pd.read_csv(f"{self.percDir}/{self.filetype}_results_01.txt", sep='\t')
        if "ORF Sequence" in results.columns:
            results = results.drop(columns="ORF Sequence")
        fixed_seqs = [db_proteins.get(entry, "") for entry in results["Protein"].tolist()]
        results.insert(min(9, len(results.columns)), "db entry", fixed_seqs)
        results.to_csv(output, sep='\t', index=False)
        return self























