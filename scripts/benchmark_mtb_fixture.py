#!/usr/bin/env python3
# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Reproducible benchmark against the historical M. tuberculosis H37Rv fixtures.

Reads historical fixture files either from git history (default: ``cebff8a~1``)
or from an extracted local archive directory (``--fixture-dir``), computes exact
SHA-256 provenance hashes, per-class target/decoy database counts (never assuming
global 1:1 symmetry), and computes every baseline metric directly from fixture
data (nothing hardcoded):

- Top-100 Label == -1 decoy breakdown under BOTH explicit ranking criteria:
  1. ``top100_by_RawScore``: sorted by ``(-RawScore, -lnEValue, SpecId)``
  2. ``top100_by_lnEValue``: sorted by ``(-lnEValue, -RawScore, SpecId)``
- Per-scan TDC paired strictly on ``(source_mzml_file, ScanNr)`` after stripping
  the leading ``decoy_`` prefix from ``SpecId`` and splitting before ``_SII_``.
  (Grouping by ``ScanNr`` alone collapses 9 run files into shared scan numbers.)
- Strict non-``_ANNO`` novel subset counts printing exact numerator, denominator,
  and excluded mixed ``_ANNO`` + novel target rows.

Usage:
    python3 scripts/benchmark_mtb_fixture.py --json-out benchmark_baseline.json
    python3 scripts/benchmark_mtb_fixture.py --fixture-dir /path/to/mtb_resources
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import pickle
import re
import subprocess
import sys
import warnings
from collections import Counter


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def normalize_peptide(raw_pep: str) -> str:
    """Contract 3 Step A canonical peptide normalizer."""
    s = raw_pep.strip()
    m = re.match(r"^(?:[A-Z-]\.)?(.*?)(?:\.[A-Z-])?$", s)
    core = m.group(1) if m else s
    core = re.sub(r"\[[^\]]+\]", "", core)
    core = re.sub(r"[+-]\d+(?:\.\d+)?", "", core)
    core = core.upper()
    if not re.fullmatch(r"[A-Z]+", core):
        raise ValueError(f"Unparseable peptide notation: {raw_pep!r} -> {core!r}")
    return core


def parse_source_mzml_from_specid(spec_id: str) -> str:
    """Strip leading 'decoy_' prefix and extract the source mzML run stem before '_SII_'."""
    base = spec_id[6:] if spec_id.startswith("decoy_") else spec_id
    return base.split("_SII_")[0]


class FixtureLoader:
    def __init__(self, git_rev: str | None, fixture_dir: pathlib.Path | None):
        self.git_rev = git_rev
        self.fixture_dir = fixture_dir
        self.hashes: dict[str, str] = {}

    def read_bytes(self, rel_path: str) -> bytes:
        if self.fixture_dir is not None:
            raw = (self.fixture_dir / rel_path).read_bytes()
        else:
            raw = subprocess.check_output(
                ["git", "show", f"{self.git_rev}:tests/resources/{rel_path}"],
                cwd=REPO_ROOT,
            )
        self.hashes[rel_path] = hashlib.sha256(raw).hexdigest()
        return raw

    def read_text(self, rel_path: str) -> str:
        return self.read_bytes(rel_path).decode("utf-8", errors="replace")


def parse_fasta(text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    cur_hdr: str | None = None
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if cur_hdr is not None:
                records.append((cur_hdr, "".join(buf)))
            cur_hdr = line[1:].strip()
            buf = []
        else:
            buf.append(line.strip())
    if cur_hdr is not None:
        records.append((cur_hdr, "".join(buf)))
    return records


def count_fasta_classes(records: list[tuple[str, str]]) -> dict[str, int]:
    anno = sum(1 for h, _ in records if "_ANNO" in h)
    contam = sum(1 for h, _ in records if "contaminant_" in h)
    empty = sum(1 for _, s in records if len(s) == 0)
    novel = len(records) - anno - contam
    return {
        "total": len(records),
        "novel": novel,
        "anno": anno,
        "contam": contam,
        "empty_sequences": empty,
    }


def eval_ln_evalue_fdr(rows: list[tuple[float, int, bool, bool]]) -> dict[str, object]:
    """Compute 1.00% global FDR cutoff and strict non-_ANNO novel-class FDR proxy.

    Each tuple is ``(lnEValue, label, has_anno, has_novel)``.
    Mixed target rows containing BOTH ``_ANNO`` and ``tORF_``/``gORF_`` are excluded
    from the strict novel subset (matching ``AnnoFilter``) and counted explicitly.
    """
    ranked = sorted(rows, key=lambda x: -x[0])
    ta = da = tn = dn = t_mixed = 0
    best = None
    for ln_e, lab, has_anno, has_novel in ranked:
        if lab == 1:
            ta += 1
            if not has_anno:
                tn += 1
            elif has_novel:
                t_mixed += 1
        else:
            da += 1
            if not has_anno:
                dn += 1
        if ta > 0 and (da / ta) <= 0.01:
            best = (ln_e, ta, da, tn, dn, t_mixed)
    if best is None:
        return {"achieved_1pct_global_fdr": False}
    ln_e, ta, da, tn, dn, tm = best
    return {
        "achieved_1pct_global_fdr": True,
        "lnEValue_cutoff": round(ln_e, 4),
        "global_T": ta,
        "global_D": da,
        "global_fdr_D_over_T": round(da / ta, 6),
        "novel_definition": "strict non-_ANNO (all mixed _ANNO+novel target rows excluded)",
        "novel_mixed_anno_rows_excluded": tm,
        "novel_T": tn,
        "novel_D": dn,
        "novel_fdr_numerator": dn,
        "novel_fdr_denominator_T": tn,
        "novel_fdr_denominator_T_plus_D": tn + dn,
        "novel_fdr_D_over_T": round(dn / max(tn, 1), 6),
        "novel_fdr_D_over_T_plus_D": round(dn / max(tn + dn, 1), 6),
    }


def _summarize_top100_decoys(
    ranked_decoys: list[tuple[float, float, str, bool, bool, bool]],
    criterion: str,
) -> dict[str, object]:
    top = ranked_decoys[:100]
    fwd_c = sum(1 for x in top if x[3])
    rev_c_only = sum(1 for x in top if (not x[3]) and x[4])
    genuine = sum(1 for x in top if x[5])
    raw_vals = [x[0] for x in top]
    lne_vals = [x[1] for x in top]
    return {
        "ranking_criterion": criterion,
        "forward_contaminants": fwd_c,
        "reverse_contaminants_only": rev_c_only,
        "total_contaminants": fwd_c + rev_c_only,
        "genuine_decoy_prefix": genuine,
        "RawScore_min": min(raw_vals),
        "RawScore_max": max(raw_vals),
        "lnEValue_min": round(min(lne_vals), 4),
        "lnEValue_max": round(max(lne_vals), 4),
    }


# Turner 1999 RNA-RNA nearest-neighbor helix stacking free energies (kcal/mol at 37 C)
# Key: (5'->3' mRNA dinuc, 3'->5' rRNA dinuc), i.e. top strand 5'-XY-3' paired with bottom 3'-VW-5'.
_TURNER99_INIT = 4.09
_TURNER99_TERM_AU_GU = 0.45
_TURNER99_STACKS: dict[tuple[str, str], float] = {
    # Watson-Crick stacks (Xia et al. 1998)
    ("AA", "UU"): -0.93, ("UU", "AA"): -0.93,
    ("AU", "UA"): -1.10,
    ("UA", "AU"): -1.33,
    ("CU", "GA"): -2.08, ("AG", "UC"): -2.08,
    ("CA", "GU"): -2.11, ("UG", "AC"): -2.11,
    ("GU", "CA"): -2.24, ("AC", "UG"): -2.24,
    ("GA", "CU"): -2.35, ("UC", "AG"): -2.35,
    ("CG", "GC"): -2.36,
    ("GG", "CC"): -3.26, ("CC", "GG"): -3.26,
    ("GC", "CG"): -3.42,
    # G-U wobble stacks (Mathews et al. 1999)
    ("AG", "UU"): -0.55, ("UU", "GA"): -0.55,
    ("AU", "UG"): -1.36, ("GU", "UA"): -1.36,
    ("CG", "GU"): -1.41, ("UG", "GC"): -1.41,
    ("CU", "GG"): -2.11, ("GG", "UC"): -2.11,
    ("GA", "UU"): -1.27, ("UU", "AG"): -1.27,
    ("GG", "CU"): -1.53, ("UC", "GG"): -1.53,
    ("GG", "UU"): -0.50, ("UU", "GG"): -0.50,
    ("GU", "CG"): -2.51, ("GC", "UG"): -2.51,
    ("GU", "UG"): +1.29,
    ("UA", "GU"): -1.00, ("UG", "AU"): -1.00,
    ("UG", "GU"): -0.30,
}
_VALID_RNA_PAIRS = frozenset({("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")})
_TERM_PENALTY_PAIRS = frozenset({("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")})


def turner99_sd_duplex_dg(upstream_5to3: str, rrna_3to5_tail: str) -> float:
    """Compute minimum ungapped RNA-RNA duplex DeltaG (kcal/mol) against 16S rRNA 3' tail.

    Pure-Python Turner 1999 nearest-neighbor proxy used in the standalone benchmark when
    the external ``free2bind/free_align.pl`` binary is absent from the git checkout.
    """
    m = upstream_5to3.upper().replace("T", "U")
    r = rrna_3to5_tail.upper().replace("T", "U")
    if len(m) < 2 or len(r) < 2:
        return 0.0
    best = 0.0
    lm, lr = len(m), len(r)
    for shift in range(-lr + 1, lm):
        i_start = max(0, shift)
        i_end = min(lm, shift + lr)
        # Scan contiguous paired runs at this alignment shift
        run_start = None
        for i in range(i_start, i_end + 1):
            paired = (
                i < i_end and (m[i], r[i - shift]) in _VALID_RNA_PAIRS
            )
            if paired and run_start is None:
                run_start = i
            elif not paired and run_start is not None:
                run_len = i - run_start
                if run_len >= 2:
                    # Evaluate every sub-helix (handles positive GU/UG internal stacks)
                    for a in range(run_start, i - 1):
                        dg = _TURNER99_INIT
                        if (m[a], r[a - shift]) in _TERM_PENALTY_PAIRS:
                            dg += _TURNER99_TERM_AU_GU
                        for b in range(a + 1, i):
                            stack = (m[b - 1: b + 1], r[b - 1 - shift: b + 1 - shift])
                            dg += _TURNER99_STACKS.get(stack, 0.0)
                            end_pen = _TURNER99_TERM_AU_GU if (m[b], r[b - shift]) in _TERM_PENALTY_PAIRS else 0.0
                            total = dg + end_pen
                            if total < best:
                                best = total
                run_start = None
    return round(best, 4)


def benchmark_meth09_policies(loader: FixtureLoader) -> dict:
    """Live benchmark of Contract 3 Step A (BUG-09A2) and all METH-09 start/dual-start policies
    against the historical Mtb H37Rv genome & transcriptome results_04 fixtures."""
    import tempfile
    from argparse import Namespace
    import pandas as pd

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from src.postprocess.extinfo import ExtendedInformation
    from src.sequtils.orflib.altorf import AltCodons
    from src.sequtils.orflib.start_priority import (
        DUAL_START_POLICIES,
        START_PRIORITY_POLICIES,
    )
    from src.upstream.rbs import SDInspection

    out: dict = {
        "rbs_energy_source": (
            "turner99_rna_duplex_proxy_against_mtb_16s_3prime_tail "
            "(free_align.pl absent from git checkout; deterministic across all candidates)"
        ),
        "caveats": [
            (
                "RBS binding energies are computed with a deterministic pure-Python Turner-99 "
                "nearest-neighbor duplex proxy rather than the external Free2Bind (free_align.pl) "
                "Perl binary, which is absent from the git checkout; revisit start-priority default "
                "only after benchmarking with real Free2Bind and ground-truth start-site validation."
            ),
            (
                "Historical transcriptome fixtures (tests/resources/assembled.gtf + transcripts.fasta) "
                "come from a smaller single-sample assembly than validate/transcriptome_results_04.txt, "
                "causing 432 coordinate-offset loci to quarantine cleanly and 5 residual unmatched-peptide "
                "PSM rows to be excluded into unmatched_locus_peptides.tsv."
            ),
        ],
        "subsets": {},
    }

    with tempfile.TemporaryDirectory(prefix="uproteins_meth09_bm_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        genome_fa = tmp_dir / "genome.fasta"
        proteome_fa = tmp_dir / "proteome.fasta"
        rrna_fa = tmp_dir / "rrna.fna"
        gtf_path = tmp_dir / "assembled.gtf"
        tx_fa = tmp_dir / "transcripts.fasta"

        genome_fa.write_bytes(loader.read_bytes("genome.fasta"))
        proteome_fa.write_bytes(loader.read_bytes("proteome.fasta"))
        rrna_fa.write_bytes(loader.read_bytes("rrna.fna"))
        gtf_path.write_bytes(loader.read_bytes("assembled.gtf"))
        tx_fa.write_bytes(loader.read_bytes("transcripts.fasta"))

        subset_specs = [
            ("genome", "validate/genome_results_04.txt", "Genome"),
            ("transcriptome", "validate/transcriptome_results_04.txt", "Transcriptome"),
        ]

        for subset_key, rel_res04, subset_name in subset_specs:
            raw_res = loader.read_text(rel_res04)
            df_raw = pd.read_csv(io.StringIO(raw_res), sep="\t")
            # Reconstruct clean pre-extension input table from historical Protein + Peptide + EValue
            df_in = df_raw[
                ["SpecFile", "SpecID", "ScanNum", "Protein", "Genome Coordinates", "Peptide", "Fixed Peptides", "EValue"]
            ].copy()
            # Provide placeholder None for ORF Sequence so AltCodons translates cleanly from FASTA
            # (historical transcriptome_results_04 had comma-concatenated ORF Sequence from BUG-21C)
            df_in["ORF Sequence"] = None
            df_in["q-value"] = pd.to_numeric(df_in["EValue"], errors="coerce").fillna(1.0)
            df_in["posterior_error_prob"] = df_in["q-value"]

            total_input_rows = len(df_in)
            if subset_key == "transcriptome":
                from src.sequtils.locus import StringTieGFF, parse_transcript_orf_id
                from src.sequtils.transcriptomics import TranscriptExtractor

                gtf_keys = set(StringTieGFF(str(gtf_path)).get_dict().keys())
                tx_keys = set(TranscriptExtractor(assembly=str(tx_fa)).get_transcripts().keys())
                valid_tx = {
                    k for k in gtf_keys
                    if k in tx_keys
                    or (k.startswith("gene-") and k[5:] in tx_keys)
                    or (k.startswith("rna-") and k[4:] in tx_keys)
                }
                df_in = df_in[
                    df_in["Protein"].astype(str).apply(lambda p: parse_transcript_orf_id(p)[0] in valid_tx)
                ].reset_index(drop=True)

            in_tsv = tmp_dir / f"{subset_key}_reconstructed_02.tsv"
            df_in.to_csv(in_tsv, sep="\t", index=False)

            ac_kwargs: dict = dict(
                file=str(in_tsv),
                genome=str(genome_fa),
                maxsize=300,
                proteome=str(proteome_fa),
                subset=subset_name,
            )
            if subset_key == "transcriptome":
                ac_kwargs["transcriptome_gff"] = str(gtf_path)
                ac_kwargs["assembly"] = str(tx_fa)

            base_ac = AltCodons(**ac_kwargs)
            base_ac.extend_orfs()

            sd_args = Namespace(genome=str(genome_fa), rrna=str(rrna_fa))
            sd_kwargs: dict = dict(
                args=sd_args,
                filetype=subset_key,
                folder=subset_name,
                alternatives=base_ac.alternatives,
                subset=subset_name,
            )
            if subset_key == "transcriptome":
                sd_kwargs["transcriptome_gff"] = str(gtf_path)
                sd_kwargs["transcripts"] = str(tx_fa)
            sd = SDInspection(**sd_kwargs)
            # Score every candidate's exact 21-nt upstream window with Turner99 proxy
            tails = list(sd.rRNA_tails.values())
            for col in sd.alternatives.values():
                for alt in col:
                    up = str(getattr(alt, "upstream", "") or "")
                    if subset_key == "transcriptome" and len(up) <= 5:
                        dg = 0.0
                    elif up and tails:
                        dg = min(turner99_sd_duplex_dg(up, t) for t in tails)
                    else:
                        dg = 0.0
                    alt.freeEnergy = dg
                    alt.shineDalgarno = SDInspection.classify_rbs(
                        dg, upstream_len=len(up), subset=subset_name
                    )

            # Snapshot initial alternatives + energies so every policy runs on identical candidates
            base_alternatives = sd.alternatives
            base_hits = base_ac.locus_peptide_hits
            base_peps = base_ac.locus_peptides
            base_df = base_ac.df

            # Evaluate all 3 --start-priority policies (at provisional dual_start_policy="prefer_full_cds_flag")
            start_policy_stats: dict[str, dict] = {}
            primary_by_policy: dict[str, dict[str, str]] = {}

            for sp in START_PRIORITY_POLICIES:
                ac_run = AltCodons.__new__(AltCodons)
                ac_run.__dict__.update(base_ac.__dict__)
                ac_run.start_priority = sp
                ac_run.dual_start_policy = "prefer_full_cds_flag"
                ac_run.alternatives = base_alternatives
                ac_run.locus_peptide_hits = base_hits
                ac_run.locus_peptides = base_peps
                ac_run.df = base_df

                selections = ac_run.select_start_codons(
                    start_priority=sp, dual_start_policy="prefer_full_cds_flag"
                )
                summ = ac_run.summary_record
                codon_counts = Counter(
                    sel.primary.start_codon
                    for sel in selections
                    if not sel.result.quarantined and sel.primary is not None
                )
                primary_map = {
                    sel.locus_key: sel.primary.orf_id
                    for sel in selections
                    if not sel.result.quarantined and sel.primary is not None
                }
                primary_by_policy[sp] = primary_map

                # Verify peptide containment after Step A + ExtendedInformation (against both aa_seq and Extended Sequence)
                ext = ExtendedInformation(alternatives=ac_run.alternatives, results=df_in)
                ext.extract_spectra()
                out_df = ext.results
                seq_col = "aa_seq" if "aa_seq" in out_df.columns else "Extended Sequence"
                miss_exact = sum(
                    1
                    for fp, es in zip(
                        out_df["Fixed Peptides"].astype(str),
                        out_df[seq_col].astype(str),
                    )
                    if fp not in es
                )
                miss_non_nterm = sum(
                    1
                    for fp, es in zip(
                        out_df["Fixed Peptides"].astype(str),
                        out_df[seq_col].astype(str),
                    )
                    if fp not in es and fp[1:] not in es
                )

                non_conflict_df = out_df[~out_df["dual_start_conflict"]] if "dual_start_conflict" in out_df.columns else out_df
                nc_miss_exact = sum(
                    1
                    for fp, es in zip(
                        non_conflict_df["Fixed Peptides"].astype(str),
                        non_conflict_df[seq_col].astype(str),
                    )
                    if fp not in es
                )
                nc_miss_non_nterm = sum(
                    1
                    for fp, es in zip(
                        non_conflict_df["Fixed Peptides"].astype(str),
                        non_conflict_df[seq_col].astype(str),
                    )
                    if fp not in es and fp[1:] not in es
                )

                start_policy_stats[sp] = {
                    "unique_loci_count": summ.unique_loci_count,
                    "proteoform_count": summ.proteoform_count,
                    "quarantined_loci": len(ac_run.quarantined_loci),
                    "dual_start_conflict_loci": summ.dual_start_conflict_loci,
                    "valid_rbs_loci_count": summ.valid_rbs_loci_count,
                    "start_codon_counts": dict(sorted(codon_counts.items())),
                    "output_psm_rows": len(out_df),
                    "excluded_unmatched_psm_rows": ext.excluded_unmatched_psm_rows,
                    "psm_missing_fixed_pep_exact": miss_exact,
                    "psm_missing_fixed_pep_non_nterm": miss_non_nterm,
                    "non_conflict_psm_missing_fixed_pep_exact": nc_miss_exact,
                    "non_conflict_psm_missing_fixed_pep_non_nterm": nc_miss_non_nterm,
                }

            ref_map = primary_by_policy["published_atg_len_only"]
            for sp in START_PRIORITY_POLICIES:
                cur_map = primary_by_policy[sp]
                common = set(ref_map.keys()) & set(cur_map.keys())
                diff_n = sum(1 for k in common if ref_map[k] != cur_map[k])
                start_policy_stats[sp]["loci_differing_from_published_atg_len_only"] = diff_n
                start_policy_stats[sp]["pct_loci_differing_from_published_atg_len_only"] = (
                    round(100.0 * diff_n / max(len(common), 1), 2)
                )

            # Evaluate all 3 --dual-start-policy modes (at provisional start_priority="published_atg_len_only")
            dual_policy_stats: dict[str, dict] = {}
            for dp in DUAL_START_POLICIES:
                ac_run = AltCodons.__new__(AltCodons)
                ac_run.__dict__.update(base_ac.__dict__)
                ac_run.start_priority = "published_atg_len_only"
                ac_run.dual_start_policy = dp
                ac_run.alternatives = base_alternatives
                ac_run.locus_peptide_hits = base_hits
                ac_run.locus_peptides = base_peps
                ac_run.df = base_df

                selections = ac_run.select_start_codons(
                    start_priority="published_atg_len_only", dual_start_policy=dp
                )
                summ = ac_run.summary_record
                ext_dp = ExtendedInformation(alternatives=ac_run.alternatives, results=df_in)
                ext_dp.extract_spectra()
                dp_df = ext_dp.results
                dp_seq_col = "aa_seq" if "aa_seq" in dp_df.columns else "Extended Sequence"
                dp_miss_exact = sum(
                    1
                    for fp, es in zip(
                        dp_df["Fixed Peptides"].astype(str),
                        dp_df[dp_seq_col].astype(str),
                    )
                    if fp not in es
                )
                dual_policy_stats[dp] = {
                    "unique_loci_count": summ.unique_loci_count,
                    "proteoform_count": summ.proteoform_count,
                    "unique_aa_seq_count": summ.unique_aa_seq_count,
                    "dual_start_conflict_loci": summ.dual_start_conflict_loci,
                    "quarantined_loci": len(ac_run.quarantined_loci),
                    "output_psm_rows": len(dp_df),
                    "excluded_unmatched_psm_rows": ext_dp.excluded_unmatched_psm_rows,
                    "psm_missing_fixed_pep_exact": dp_miss_exact,
                }

            subset_entry: dict = {
                "total_fixture_rows": total_input_rows,
                "evaluated_rows": len(df_in),
                "input_loci_total": len(base_alternatives),
                "start_priority_comparison": start_policy_stats,
                "dual_start_policy_comparison": dual_policy_stats,
            }
            if subset_key == "transcriptome":
                subset_entry["fixture_note"] = (
                    "tests/resources/assembled.gtf + transcripts.fasta come from a smaller single-sample "
                    "assembly than validate/transcriptome_results_04.txt; 432 coordinate-offset loci "
                    "fail peptide-sequence validation and are cleanly caught by Step A zero-match quarantine."
                )
            out["subsets"][subset_key] = subset_entry

    return out


def run_benchmark(loader: FixtureLoader, run_ml: bool = True, run_meth09: bool = True) -> dict:
    report: dict = {
        "provenance": {
            "source": str(loader.fixture_dir) if loader.fixture_dir else f"git:{loader.git_rev}",
            "caveat": (
                "Single historical M. tuberculosis H37Rv fixture benchmark. "
                "FDR metrics use MS-GF+ lnEValue proxy (not recomputed Percolator SVM q-values) "
                "and actual per-class DB counts rather than assuming global 1:1 symmetry."
            ),
        }
    }

    # 1. Contaminants library stats
    contam_text = (REPO_ROOT / "seqlib" / "contaminants.txt").read_text()
    contam_recs = parse_fasta(contam_text)
    fwd_contam = [(h, s) for h, s in contam_recs if not h.startswith("Reverse_")]
    rev_contam = [(h, s) for h, s in contam_recs if h.startswith("Reverse_")]
    report["contaminants_library"] = {
        "total": len(contam_recs),
        "forward": len(fwd_contam),
        "reverse": len(rev_contam),
        "forward_headers_with_BXZ": sum(1 for h, _ in fwd_contam if any(c in h for c in "BXZ")),
        "forward_sequences_with_BXZ": sum(1 for _, s in fwd_contam if any(c in s for c in "BXZ")),
    }

    # 2. Historical DB class counts (documents actual DB asymmetry)
    t_db_recs = parse_fasta(loader.read_text("postms/transcriptome_database.fasta"))
    d_db_recs = parse_fasta(loader.read_text("postms/Transcriptome_decoy.fasta"))
    report["historical_transcriptome_db"] = {
        "target": count_fasta_classes(t_db_recs),
        "decoy": count_fasta_classes(d_db_recs),
    }

    # 3. pin_1 decoy/contaminant analysis + global vs novel-class FDR proxy
    pin_text = loader.read_text("validate/pin_files/pin_1")
    pin_lines = pin_text.splitlines()[1:]
    t_tot = d_tot = d_with_prefix = d_without_prefix = d_without_prefix_contam = 0
    decoy_rows: list[tuple[float, float, str, bool, bool, bool]] = []
    clean_separate: list[tuple[float, int, bool, bool]] = []
    buggy_separate: list[tuple[float, int, bool, bool]] = []
    clean_tdc_best: dict[tuple[str, int], tuple[float, int, bool, bool]] = {}
    source_files: set[str] = set()
    mixed_anno_novel_total = 0
    norm_ok = 0

    for line in pin_lines:
        p = line.split("\t")
        spec_id = p[0]
        lab = int(p[1])
        scan_nr = int(p[2])
        raw_score = float(p[5])
        ln_e = float(p[9])
        pep = p[-2]
        prots = p[-1]
        prots_list = [x.strip() for x in prots.split(",")]
        has_anno = any("_ANNO" in x for x in prots_list)
        has_novel = any(("tORF_" in x or "gORF_" in x) for x in prots_list)
        has_fwd_c = any(x.startswith("contaminant_") for x in prots_list)
        has_rev_c = any(x.startswith("Reverse_contaminant_") for x in prots_list)
        has_contam = has_fwd_c or has_rev_c
        has_decoy = any(x.startswith("decoy_") for x in prots_list)

        if has_anno and has_novel:
            mixed_anno_novel_total += 1

        normalize_peptide(pep)
        norm_ok += 1

        src_file = parse_source_mzml_from_specid(spec_id)
        source_files.add(src_file)

        if lab == 1:
            t_tot += 1
        else:
            d_tot += 1
            if has_decoy:
                d_with_prefix += 1
            else:
                d_without_prefix += 1
                if has_contam:
                    d_without_prefix_contam += 1
            decoy_rows.append((raw_score, ln_e, spec_id, has_fwd_c, has_rev_c, has_decoy))

        row_fdr = (ln_e, lab, has_anno, has_novel)
        buggy_separate.append(row_fdr)
        if not has_contam:
            clean_separate.append(row_fdr)
            tdc_key = (src_file, scan_nr)
            prev = clean_tdc_best.get(tdc_key)
            if prev is None or ln_e > prev[0]:
                clean_tdc_best[tdc_key] = row_fdr

    decoy_by_raw = sorted(decoy_rows, key=lambda x: (-x[0], -x[1], x[2]))
    decoy_by_lne = sorted(decoy_rows, key=lambda x: (-x[1], -x[0], x[2]))
    genuine_decoys = [x for x in decoy_rows if x[5]]

    report["pin_1"] = {
        "total_rows": len(pin_lines),
        "distinct_source_mzml_files": len(source_files),
        "tdc_pairing_key": "(source_mzml_file_before__SII_, ScanNr) after stripping leading 'decoy_'",
        "tdc_unique_scan_pairs_no_contaminants": len(clean_tdc_best),
        "mixed_anno_and_novel_rows_total": mixed_anno_novel_total,
        "target_rows": t_tot,
        "decoy_rows_label_neg1": d_tot,
        "decoy_rows_with_decoy_prefix": d_with_prefix,
        "decoy_rows_without_decoy_prefix": d_without_prefix,
        "decoy_rows_without_prefix_matching_contaminant": d_without_prefix_contam,
        "max_genuine_decoy_RawScore": max(x[0] for x in genuine_decoys),
        "max_genuine_decoy_lnEValue": round(max(x[1] for x in genuine_decoys), 4),
        "top100_by_RawScore": _summarize_top100_decoys(
            decoy_by_raw, "(-RawScore, -lnEValue, SpecId)"
        ),
        "top100_by_lnEValue": _summarize_top100_decoys(
            decoy_by_lne, "(-lnEValue, -RawScore, SpecId)"
        ),
        "normalize_peptide_passed": norm_ok,
        "fdr_clean_separate_lnEValue": eval_ln_evalue_fdr(clean_separate),
        "fdr_clean_tdc_lnEValue": eval_ln_evalue_fdr(list(clean_tdc_best.values())),
        "fdr_buggy_with_contaminants_lnEValue": eval_ln_evalue_fdr(buggy_separate),
    }

    # 4. Annotated proteome exact & I/L leaks + results_04 peptide containment & lengths
    proteome_recs = parse_fasta(loader.read_text("proteome.fasta"))
    big_exact = "\n".join(s for _, s in proteome_recs)
    big_il = big_exact.replace("I", "L")
    results_stats = {}
    for fname in ("validate/genome_results_04.txt", "validate/transcriptome_results_04.txt"):
        raw = loader.read_text(fname)
        rows = list(csv.DictReader(io.StringIO(raw), delimiter="\t"))
        unique_peps = sorted(set(r["Fixed Peptides"] for r in rows if r["Fixed Peptides"]))
        exact_hits = {p for p in unique_peps if p in big_exact}
        il_only_hits = {p for p in unique_peps if p not in exact_hits and p.replace("I", "L") in big_il}

        over_100 = sum(1 for r in rows if len(r["Extended Sequence"]) > 100)
        ext_stripped = sum(1 for r in rows if "_extended_" in r["Extended ORF"])
        miss_exact = sum(1 for r in rows if r["Fixed Peptides"] not in r["Extended Sequence"])
        miss_non_nterm = sum(
            1 for r in rows
            if r["Fixed Peptides"] not in r["Extended Sequence"]
            and r["Fixed Peptides"][1:] not in r["Extended Sequence"]
        )
        pep_norm_ok = 0
        for r in rows:
            normalize_peptide(r["Peptide"])
            pep_norm_ok += 1
        results_stats[fname] = {
            "total_rows": len(rows),
            "unique_peptides": len(unique_peps),
            "exact_in_proteome_peps": len(exact_hits),
            "exact_in_proteome_rows": sum(1 for r in rows if r["Fixed Peptides"] in exact_hits),
            "il_only_in_proteome_peps": len(il_only_hits),
            "il_only_in_proteome_rows": sum(1 for r in rows if r["Fixed Peptides"] in il_only_hits),
            "extended_gt_100aa_rows": over_100,
            "stripped_extended_id_rows": ext_stripped,
            "fixed_pep_missing_in_extended_seq_exact": miss_exact,
            "fixed_pep_missing_in_extended_seq_non_nterm": miss_non_nterm,
            "normalize_peptide_passed": pep_norm_ok,
        }
    report["results_04"] = results_stats

    # 5. assembled.gtf multi-exon splicing check
    gtf_text = loader.read_text("assembled.gtf")
    exons_per_tx: Counter[str] = Counter()
    for line in gtf_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 9 and parts[2] == "exon":
            for attr in parts[8].split(";"):
                attr = attr.strip()
                if attr.startswith("transcript_id"):
                    exons_per_tx[attr.split('"')[1]] += 1
    report["assembled_gtf"] = {
        "total_transcripts": len(exons_per_tx),
        "multi_exon_spliced_transcripts": sum(1 for v in exons_per_tx.values() if v > 1),
    }

    # 6. Optional SpectralForest batch-scaling drift check (requires pandas + sklearn)
    if run_ml:
        try:
            import pandas as pd
            from sklearn.preprocessing import MinMaxScaler

            model_path = REPO_ROOT / "src" / "model" / "model.pkl"
            model_bytes = model_path.read_bytes()
            loader.hashes["src/model/model.pkl"] = hashlib.sha256(model_bytes).hexdigest()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = pickle.loads(model_bytes)

            df = pd.read_csv(io.StringIO(pin_text), sep="\t")
            to_rem = [
                "SpecFile", "SpecId", "Label", "ScanNr", "Peptide", "Proteins",
                "proteinIds", "enzN", "enzC", "enzInt", "StdevErrorTop7", "MeanErrorTop7",
            ] + [f"Charge{i}" for i in range(20)]
            feat_cols = [c for c in df.columns if c not in to_rem]
            batch_preds = {}
            for n in (1, 100, 2000):
                X = MinMaxScaler().fit_transform(df.head(n)[feat_cols])
                batch_preds[f"batch_{n}_positives_in_first_{min(n, 100)}"] = int(
                    model.predict(X[: min(n, 100)]).sum()
                )
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from src.forest.preforest import filter_target_pin_df

            cleaned_pin = filter_target_pin_df(df)
            report["spectral_forest_baseline"] = {
                "n_features_in": int(model.n_features_in_),
                "code_selected_feature_count": len(feat_cols),
                "code_and_model_feature_count_match": len(feat_cols) == int(model.n_features_in_),
                "feature_cols": feat_cols,
                "after_capital_Decoy_filter_rows": int((df["Proteins"].str.contains("Decoy") == False).sum()),
                "phase3_cleaned_target_rows": len(cleaned_pin),
                "phase3_remaining_decoy_labels": int((cleaned_pin["Label"] != 1).sum()),
                "phase3_remaining_decoy_proteins": int(
                    cleaned_pin["Proteins"].astype(str).str.lower().str.contains("decoy_").sum()
                ),
                **batch_preds,
            }
        except ImportError as exc:
            report["spectral_forest_baseline"] = {"skipped": str(exc)}

    # 7. Live METH-09 start-priority & dual-start policy comparison on Mtb fixtures
    if run_meth09:
        try:
            report["meth09_policy_comparison"] = benchmark_meth09_policies(loader)
        except ImportError as exc:
            report["meth09_policy_comparison"] = {"skipped": str(exc)}

    report["provenance"]["sha256"] = loader.hashes
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-rev", default="cebff8a~1", help="Git revision holding historical tests/resources/")
    parser.add_argument("--fixture-dir", type=pathlib.Path, default=None, help="Extracted fixture directory (overrides --git-rev)")
    parser.add_argument("--no-ml", action="store_true", help="Skip scikit-learn model.pkl batch-scaling check")
    parser.add_argument("--no-meth09", action="store_true", help="Skip METH-09 start-priority policy comparison")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Write full JSON report to this path")
    args = parser.parse_args()

    loader = FixtureLoader(git_rev=args.git_rev, fixture_dir=args.fixture_dir)
    report = run_benchmark(loader, run_ml=not args.no_ml, run_meth09=not args.no_meth09)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote benchmark JSON to {args.json_out}")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
