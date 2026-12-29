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

import pandas as pd

from ..schema import normalize_peptide
from .specfilt import _extract_protein_id_tokens


class ExtendedInformation(object):
    def __init__(self, folder=None, filetype=None, alternatives=None, results=None):
        """Add spectrum information for each selected priority ORF using exact protein-ID joins.

        Supports both the pipeline signature ``(folder, filetype, alternatives)`` and the
        direct table signature ``(alternatives=..., results=path_or_df)``.
        """
        self.folder = folder
        self.filetype = filetype
        self.alternatives = alternatives if alternatives is not None else {}
        if results is not None:
            self.results = results.copy() if isinstance(results, pd.DataFrame) else pd.read_csv(results, sep='\t')
        else:
            self.results = pd.read_csv(f'{self.folder}/post_perc/{self.filetype}_results_02.txt', sep='\t')
        self.peptides = self.__fix_peptides()

    def filter_alternatives(self, priorities):
        """Select each locus's priority START codon honoring ``priorities``."""
        priority_set = set(priorities) if priorities else set()
        for stop, collection in self.alternatives.items():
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
        fixed_peptides = [normalize_peptide(str(p)) for p in self.results["Peptide"].tolist()]
        self.results.insert(min(5, len(self.results.columns)), "Fixed Peptides", fixed_peptides)
        return fixed_peptides

    def extract_spectra(self):
        """Match spectra to selected priority ORF(s) using exact protein token joins (BUG-07, BUG-11).

        Retains paralogous smORFs sharing ``(SpecFile, ScanNum)`` by deduplicating on
        ``(SpecFile, ScanNum, Extended ORF)`` rather than ``(SpecFile, ScanNum)``.
        """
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
        has_dual_flags = False
        has_adm_flags = False
        dual_flags: list[object] = []
        adm_flags: list[object] = []

        for _stop, collection in self.alternatives.items():
            orfs = list(collection)
            if not orfs:
                continue
            emitted_priorities = getattr(collection, "emitted_priorities", None)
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

            n_rows = len(matched_indices)
            dual_conflict = getattr(collection, "dual_start_conflict", None)
            admiss_conflict = getattr(collection, "peptide_admissibility_conflict", None)
            if dual_conflict is not None:
                has_dual_flags = True
            if admiss_conflict is not None:
                has_adm_flags = True

            for priority in target_priorities:
                priority_seq = (
                    priority.proteinSequence
                    if priority.proteinSequence is not None
                    else priority.seq
                )
                priority_coords = f"{priority.start}-{priority.end}"
                out_indices.extend(matched_indices)
                ext_orfs.extend([priority.name] * n_rows)
                ext_seqs.extend([priority_seq] * n_rows)
                ext_energies.extend([priority.freeEnergy] * n_rows)
                ext_sds.extend([priority.shineDalgarno] * n_rows)
                ext_coords.extend([priority_coords] * n_rows)
                dual_flags.extend([bool(dual_conflict) if dual_conflict is not None else False] * n_rows)
                adm_flags.extend([bool(admiss_conflict) if admiss_conflict is not None else False] * n_rows)

        if out_indices:
            new_df = self.results.iloc[out_indices].copy().reset_index(drop=True)
            new_df.insert(min(3, len(new_df.columns)), "Extended ORF", ext_orfs)
            new_df.insert(min(4, len(new_df.columns)), "Extended Sequence", ext_seqs)
            new_df.insert(min(5, len(new_df.columns)), "Free Energy", ext_energies)
            new_df.insert(min(6, len(new_df.columns)), "Shine Dalgarno", ext_sds)
            new_df.insert(min(7, len(new_df.columns)), "Extended Coordinates", ext_coords)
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
            new_df = pd.DataFrame(columns=out_cols)

        self.results = new_df
        self._write_output(new_df)
        return self

    def _write_output(self, df: pd.DataFrame) -> None:
        if self.folder is not None and self.filetype is not None:
            out_path = pathlib.Path(self.folder) / "post_perc" / f"{self.filetype}_results_04.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, sep='\t', index=False)




