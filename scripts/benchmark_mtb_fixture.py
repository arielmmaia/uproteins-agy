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


def run_benchmark(loader: FixtureLoader, run_ml: bool = True) -> dict:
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
            report["spectral_forest_baseline"] = {
                "n_features_in": int(model.n_features_in_),
                "code_selected_feature_count": len(feat_cols),
                "code_and_model_feature_count_match": len(feat_cols) == int(model.n_features_in_),
                "feature_cols": feat_cols,
                "after_capital_Decoy_filter_rows": int((df["Proteins"].str.contains("Decoy") == False).sum()),
                **batch_preds,
            }
        except ImportError as exc:
            report["spectral_forest_baseline"] = {"skipped": str(exc)}

    report["provenance"]["sha256"] = loader.hashes
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-rev", default="cebff8a~1", help="Git revision holding historical tests/resources/")
    parser.add_argument("--fixture-dir", type=pathlib.Path, default=None, help="Extracted fixture directory (overrides --git-rev)")
    parser.add_argument("--no-ml", action="store_true", help="Skip scikit-learn model.pkl batch-scaling check")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Write full JSON report to this path")
    args = parser.parse_args()

    loader = FixtureLoader(git_rev=args.git_rev, fixture_dir=args.fixture_dir)
    report = run_benchmark(loader, run_ml=not args.no_ml)

    if args.json_out is not None:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote benchmark JSON to {args.json_out}")
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
