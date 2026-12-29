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

import pandas as pd

from ..schema import (
    ORFCatalog,
    ORFRecord,
    compute_genome_stop_coord,
    normalize_peptide,
    normalize_strand,
)
from .specfilt import _extract_protein_id_tokens

_CANONICAL_COLUMNS = (
    "orf_id",
    "aa_seq",
    "contig",
    "strand",
    "genome_start",
    "genome_end",
    "genome_stop_coord",
    "transcript_id",
    "tx_start",
    "tx_end",
    "tx_stop_coord",
    "is_extended",
    "parent_orf_id",
)


def _safe_normalize_peptide(raw) -> str:
    if raw is None or pd.isna(raw):
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    try:
        return normalize_peptide(s)
    except ValueError:
        return "".join(ch for ch in s if ch.isalpha()).upper()


class ExtendedInformation:
    def __init__(
        self,
        folder=None,
        filetype=None,
        alternatives=None,
        results=None,
        catalog_path: str | pathlib.Path | None = None,
    ):
        """Add spectrum information for each selected priority ORF using exact protein-ID joins.

        Supports both the pipeline signature ``(folder, filetype, alternatives)`` and the
        direct table signature ``(alternatives=..., results=path_or_df)``.
        """
        self.folder = folder
        self.filetype = filetype
        self.alternatives = alternatives if alternatives is not None else {}
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path is not None else None
        if results is not None:
            self.results = results.copy() if isinstance(results, pd.DataFrame) else pd.read_csv(results, sep='\t')
        else:
            self.results = pd.read_csv(f'{self.folder}/post_perc/{self.filetype}_results_02.txt', sep='\t')
        self.peptides = self.__fix_peptides()
        self.excluded_unmatched_psm_rows: int = 0
        self.excluded_unmatched_rows: list[dict[str, object]] = []

    def filter_alternatives(self, priorities):
        """Select each locus's priority START codon honoring ``priorities``."""
        priority_set = set(priorities) if priorities else set()
        for collection in self.alternatives.values():
            orfs = list(collection)
            if not orfs:
                continue
            selected = None
            if priority_set:
                for alt in orfs:
                    if alt.name in priority_set:
                        selected = alt
                        break
            if selected is None:
                selected = collection.priority if collection.priority is not None else orfs[0]
            collection.set_priority(selected)
        return self

    def __fix_peptides(self):
        if "Fixed Peptides" in self.results.columns:
            return self.results["Fixed Peptides"].astype(str).tolist()
        if "Peptide" not in self.results.columns:
            return []
        fixed_peptides = [_safe_normalize_peptide(p) for p in self.results["Peptide"].tolist()]
        self.results.insert(min(5, len(self.results.columns)), "Fixed Peptides", fixed_peptides)
        return fixed_peptides

    def _row_normalized_peptides(self) -> list[str]:
        if "Peptide" in self.results.columns:
            return [_safe_normalize_peptide(p) for p in self.results["Peptide"].tolist()]
        if "Fixed Peptides" in self.results.columns:
            return [_safe_normalize_peptide(p) for p in self.results["Fixed Peptides"].tolist()]
        return [""] * len(self.results)

    def _canonical_fields_for_priority(
        self,
        priority,
        record: ORFRecord | None,
    ) -> dict[str, object]:
        priority_seq = (
            priority.proteinSequence
            if priority.proteinSequence is not None
            else priority.seq
        )
        if record is not None:
            return {
                "orf_id": record.orf_id,
                "aa_seq": record.aa_seq,
                "contig": record.contig,
                "strand": record.strand,
                "genome_start": record.genome_start,
                "genome_end": record.genome_end,
                "genome_stop_coord": record.genome_stop_coord,
                "transcript_id": record.transcript_id,
                "tx_start": record.tx_start,
                "tx_end": record.tx_end,
                "tx_stop_coord": record.tx_stop_coord,
                "is_extended": bool(record.is_extended),
                "parent_orf_id": record.parent_orf_id,
            }

        is_tx = str(self.filetype or "").lower() == "transcriptome" or str(priority.name).startswith("tORF_")
        lo = min(int(priority.start), int(priority.end)) if (priority.start is not None and priority.end is not None) else None
        hi = max(int(priority.start), int(priority.end)) if (priority.start is not None and priority.end is not None) else None
        strand = normalize_strand(priority.strand or "+")
        parent_id = getattr(priority, "parent_orf_id", None)
        is_ext = parent_id is not None or "_extended_" in str(priority.name)
        if is_tx:
            tx_name = getattr(priority, "transcriptName", None)
            return {
                "orf_id": str(priority.name),
                "aa_seq": str(priority_seq) if priority_seq is not None else "",
                "contig": getattr(priority, "chromosome", None),
                "strand": strand,
                "genome_start": None,
                "genome_end": None,
                "genome_stop_coord": None,
                "transcript_id": tx_name,
                "tx_start": lo,
                "tx_end": hi,
                "tx_stop_coord": (hi + 1) if hi is not None else None,
                "is_extended": is_ext,
                "parent_orf_id": parent_id,
            }
        stop_coord = compute_genome_stop_coord(lo, hi, strand) if (lo is not None and hi is not None) else None
        return {
            "orf_id": str(priority.name),
            "aa_seq": str(priority_seq) if priority_seq is not None else "",
            "contig": getattr(priority, "chromosome", None),
            "strand": strand,
            "genome_start": lo,
            "genome_end": hi,
            "genome_stop_coord": stop_coord,
            "transcript_id": None,
            "tx_start": None,
            "tx_end": None,
            "tx_stop_coord": None,
            "is_extended": is_ext,
            "parent_orf_id": parent_id,
        }

    def extract_spectra(self):
        """Match spectra to selected priority ORF(s) using exact protein token joins (BUG-07, BUG-11).

        - Retains paralogous smORFs sharing ``(SpecFile, ScanNum)`` by deduplicating on
          ``(SpecFile, ScanNum, Extended ORF)``.
        - Updates all canonical Contract 1 fields (``orf_id``, ``aa_seq``, ``contig``, ``strand``,
          ``genome_start``, ``genome_end``, ``genome_stop_coord``, ``transcript_id``, ``tx_start``,
          ``tx_end``, ``tx_stop_coord``, ``is_extended``, ``parent_orf_id``) to the selected ORF.
        - Excludes PSM rows whose normalized peptide is in the locus's ``unmatched_peptides`` set
          (recording count in ``self.excluded_unmatched_psm_rows``).
        - Under ``emit_both_proteoforms`` (multiple emitted priorities), assigns each PSM row only
          to emitted proteoform(s) whose ``aa_seq`` contains its normalized peptide.
        """
        self.excluded_unmatched_psm_rows = 0
        self.excluded_unmatched_rows = []
        base_cols = list(self.results.columns)
        if self.results.empty or not self.alternatives:
            out_cols = list(base_cols)
            for idx_col, col_name in (
                (3, "Extended ORF"),
                (4, "Extended Sequence"),
                (5, "Free Energy"),
                (6, "Shine Dalgarno"),
                (7, "Extended Coordinates"),
            ):
                if col_name not in out_cols:
                    out_cols.insert(min(idx_col, len(out_cols)), col_name)
            new_df = pd.DataFrame(columns=out_cols)
            self.results = new_df
            self._write_output(new_df)
            return self

        row_tokens = [
            _extract_protein_id_tokens(p)
            for p in self.results["Protein"].tolist()
        ]
        row_norm_peps = self._row_normalized_peptides()

        # Build exact inverted index: protein_id -> list of row indices
        token_to_rows: dict[str, list[int]] = {}
        for row_idx, toks in enumerate(row_tokens):
            for tok in toks:
                token_to_rows.setdefault(tok, []).append(row_idx)

        out_indices: list[int] = []
        ext_orfs: list[object] = []
        ext_seqs: list[object] = []
        ext_energies: list[object] = []
        ext_sds: list[object] = []
        ext_coords: list[str] = []
        canon_cols: dict[str, list[object]] = {c: [] for c in _CANONICAL_COLUMNS}
        has_dual_flags = False
        has_adm_flags = False
        dual_flags: list[bool] = []
        adm_flags: list[bool] = []
        extended_records_to_persist: dict[str, ORFRecord] = {}

        for stop_key, collection in self.alternatives.items():
            orfs = list(collection)
            if not orfs:
                continue
            emitted_priorities = getattr(collection, "emitted_priorities", None)
            emitted_records = getattr(collection, "emitted_records", None)
            record_by_id: dict[str, ORFRecord] = {}
            if emitted_records:
                for rec in emitted_records:
                    record_by_id[rec.orf_id] = rec
            pri_rec = getattr(collection, "priority_record", None)
            if pri_rec is not None:
                record_by_id.setdefault(pri_rec.orf_id, pri_rec)

            if emitted_priorities:
                target_priorities = list(emitted_priorities)
            else:
                primary = collection.priority if collection.priority is not None else orfs[0]
                target_priorities = [primary]

            # Gather all row indices matching any pre-extension member ORF of this locus
            matched_indices: list[int] = []
            seen_idx: set[int] = set()
            for alt in orfs:
                for row_idx in token_to_rows.get(str(alt.name), ()):
                    if row_idx not in seen_idx:
                        seen_idx.add(row_idx)
                        matched_indices.append(row_idx)
            if not matched_indices:
                continue

            # Exclude PSM rows whose normalized peptide is in the locus's unmatched set
            unmatched_set: set[str] = set(getattr(collection, "unmatched_peptides", set()) or set())
            retained_indices: list[int] = []
            for row_idx in matched_indices:
                pep = row_norm_peps[row_idx]
                if unmatched_set and pep and pep in unmatched_set:
                    self.excluded_unmatched_psm_rows += 1
                    self.excluded_unmatched_rows.append(
                        {"locus_key": str(stop_key), "row_index": row_idx, "peptide_unmod": pep}
                    )
                else:
                    retained_indices.append(row_idx)
            if not retained_indices:
                continue

            dual_conflict = getattr(collection, "dual_start_conflict", None)
            admiss_conflict = getattr(collection, "peptide_admissibility_conflict", None)
            if dual_conflict is not None:
                has_dual_flags = True
            if admiss_conflict is not None:
                has_adm_flags = True

            # Precompute canonical metadata for each emitted proteoform
            priority_meta = []
            for priority in target_priorities:
                rec = record_by_id.get(str(priority.name))
                if rec is not None and rec.is_extended:
                    extended_records_to_persist[rec.orf_id] = rec
                fields = self._canonical_fields_for_priority(priority, rec)
                priority_meta.append((priority, fields))

            multi_emit = len(priority_meta) > 1
            if multi_emit:
                # emit_both_proteoforms: route each PSM ONLY to proteoform(s) whose aa_seq contains its peptide
                per_priority_rows: list[list[int]] = [[] for _ in priority_meta]
                for row_idx in retained_indices:
                    pep = row_norm_peps[row_idx]
                    assigned = False
                    for p_idx, (_pri, fields) in enumerate(priority_meta):
                        aa_seq = str(fields["aa_seq"] or "")
                        if not pep or pep in aa_seq:
                            per_priority_rows[p_idx].append(row_idx)
                            assigned = True
                    if not assigned:
                        self.excluded_unmatched_psm_rows += 1
                        self.excluded_unmatched_rows.append(
                            {"locus_key": str(stop_key), "row_index": row_idx, "peptide_unmod": pep}
                        )
            else:
                per_priority_rows = [retained_indices]

            for (priority, fields), p_rows in zip(priority_meta, per_priority_rows):
                if not p_rows:
                    continue
                n_rows = len(p_rows)
                priority_seq = fields["aa_seq"]
                priority_coords = f"{priority.start}-{priority.end}"
                out_indices.extend(p_rows)
                ext_orfs.extend([priority.name] * n_rows)
                ext_seqs.extend([priority_seq] * n_rows)
                ext_energies.extend([priority.freeEnergy] * n_rows)
                ext_sds.extend([priority.shineDalgarno] * n_rows)
                ext_coords.extend([priority_coords] * n_rows)
                for col_name in _CANONICAL_COLUMNS:
                    canon_cols[col_name].extend([fields[col_name]] * n_rows)
                dual_flags.extend([bool(dual_conflict) if dual_conflict is not None else False] * n_rows)
                adm_flags.extend([bool(admiss_conflict) if admiss_conflict is not None else False] * n_rows)

        if self.catalog_path is not None and extended_records_to_persist:
            source_db = str(self.filetype or "genome").lower()
            ORFCatalog(self.catalog_path).upsert_records(
                extended_records_to_persist.values(),
                source_db=source_db,
            )

        if out_indices:
            new_df = self.results.iloc[out_indices].copy().reset_index(drop=True)
            for col_name in ("Extended ORF", "Extended Sequence", "Free Energy", "Shine Dalgarno", "Extended Coordinates"):
                if col_name in new_df.columns:
                    new_df = new_df.drop(columns=[col_name])
            new_df.insert(min(3, len(new_df.columns)), "Extended ORF", ext_orfs)
            new_df.insert(min(4, len(new_df.columns)), "Extended Sequence", ext_seqs)
            new_df.insert(min(5, len(new_df.columns)), "Free Energy", ext_energies)
            new_df.insert(min(6, len(new_df.columns)), "Shine Dalgarno", ext_sds)
            new_df.insert(min(7, len(new_df.columns)), "Extended Coordinates", ext_coords)

            # Overwrite all canonical Contract 1 columns so no stale pre-extension identity survives
            for col_name in _CANONICAL_COLUMNS:
                new_df[col_name] = canon_cols[col_name]

            # Update Genome Coordinates string when canonical genomic coords are known
            if "Genome Coordinates" in new_df.columns:
                existing_gc = new_df["Genome Coordinates"].tolist()
                updated_gc = []
                for gs, ge, prev in zip(canon_cols["genome_start"], canon_cols["genome_end"], existing_gc):
                    if gs is not None and ge is not None:
                        lo_g, hi_g = min(int(gs), int(ge)), max(int(gs), int(ge))
                        updated_gc.append(f"{lo_g}-{hi_g}")
                    else:
                        updated_gc.append(prev)
                new_df["Genome Coordinates"] = updated_gc

            if has_dual_flags:
                new_df["dual_start_conflict"] = dual_flags
            if has_adm_flags:
                new_df["peptide_admissibility_conflict"] = adm_flags
            dedup_cols = [c for c in ("SpecFile", "ScanNum", "Extended ORF") if c in new_df.columns]
            if dedup_cols:
                new_df = new_df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        else:
            out_cols = list(base_cols)
            for idx_col, col_name in (
                (3, "Extended ORF"),
                (4, "Extended Sequence"),
                (5, "Free Energy"),
                (6, "Shine Dalgarno"),
                (7, "Extended Coordinates"),
            ):
                if col_name not in out_cols:
                    out_cols.insert(min(idx_col, len(out_cols)), col_name)
            for col_name in _CANONICAL_COLUMNS:
                if col_name not in out_cols:
                    out_cols.append(col_name)
            new_df = pd.DataFrame(columns=out_cols)

        self.results = new_df
        self._write_output(new_df)
        return self

    def _write_output(self, df: pd.DataFrame) -> None:
        if self.folder is not None and self.filetype is not None:
            out_path = pathlib.Path(self.folder) / "post_perc" / f"{self.filetype}_results_04.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, sep='\t', index=False)




