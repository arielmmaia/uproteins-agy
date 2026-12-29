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
import re

import pandas as pd

from ..schema import (
    ORFCatalog,
    ORFRecord,
    adapt_to_legacy_columns,
    compute_genome_stop_coord,
    normalize_strand,
)
from ..sequtils.locus import (
    parse_genome_orf_coords,
    parse_transcript_orf_id,
    project_transcript_to_genome,
)

_ORF_COORD_SUFFIX_RE = re.compile(r"_\d+-\d+(?:_(?:forward|reverse|[+-])?)?$")
_EXTENDED_BASE_RE = re.compile(r"_extended_\d+-\d+(?:_(?:forward|reverse|[+-])?)?$")

_CONFLICTING_SCRATCH_COLS = (
    "ORF Sequence",
    "Protein",
    "Fixed Peptides",
    "Extended ORF",
    "Extended Sequence",
    "Extended Coordinates",
    "Genome Coordinates",
    "Transcript Coordinates",
)


def _parse_coord_pair(raw: object) -> tuple[int | None, int | None]:
    if raw is None or pd.isna(raw):
        return (None, None)
    text = str(raw).strip()
    if "-" not in text:
        return (None, None)
    parts = text.split("-", 1)
    if parts[0].strip().isdigit() and parts[1].strip().isdigit():
        a, b = int(parts[0].strip()), int(parts[1].strip())
        return (min(a, b), max(a, b))
    return (None, None)


def _clean_opt(val: object) -> object:
    if val is None or pd.isna(val):
        return None
    return val


def _clean_int(val: object) -> int | None:
    v = _clean_opt(val)
    if v is None:
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


class ResultsWrapper:
    def __init__(
        self,
        df,
        folder,
        filetype,
        catalog_path: str | pathlib.Path | None = None,
        legacy_columns: bool = False,
        string_dict: dict | None = None,
    ):
        self.df = pd.read_csv(df, sep='\t')
        self.folder = folder
        self.filetype = filetype
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path is not None else None
        self.legacy_columns = bool(legacy_columns)
        self.string_dict = string_dict or {}
        self.resultsFolder = f'{folder}/Results'
        pathlib.Path(self.resultsFolder).mkdir(parents=True, exist_ok=True)

    def _load_catalog_index(self) -> dict[str, ORFRecord]:
        if self.catalog_path is not None and self.catalog_path.is_file():
            return ORFCatalog(self.catalog_path).read_index()
        return {}

    def __get_orf_names(self) -> list[str]:
        source_col = "Extended ORF" if "Extended ORF" in self.df.columns else "Protein"
        selected = self.df[source_col].tolist()
        return [
            _ORF_COORD_SUFFIX_RE.sub("", str(orf).strip()).replace("__", "_")
            for orf in selected
        ]

    def _project_transcript_extended_coords(self) -> list[str] | None:
        if not self.string_dict or "Extended ORF" not in self.df.columns:
            return None
        projected: list[str] = []
        existing = (
            self.df["Genome Coordinates"].astype(str).tolist()
            if "Genome Coordinates" in self.df.columns
            else [""] * len(self.df)
        )
        ext_coords = (
            self.df["Extended Coordinates"].astype(str).tolist()
            if "Extended Coordinates" in self.df.columns
            else [""] * len(self.df)
        )
        for idx, orf_id in enumerate(self.df["Extended ORF"].astype(str).tolist()):
            tx_id, orf_s, orf_e = parse_transcript_orf_id(orf_id)
            if orf_s is None or orf_e is None:
                orf_s, orf_e = _parse_coord_pair(ext_coords[idx])
            tx_orf = self.string_dict.get(tx_id) if tx_id is not None else None
            if tx_orf is not None and orf_s is not None and orf_e is not None:
                g_start, g_end = project_transcript_to_genome(
                    tx_start=tx_orf.start,
                    tx_end=tx_orf.end,
                    tx_strand=tx_orf.strand,
                    orf_start=orf_s,
                    orf_end=orf_e,
                )
                projected.append(f"{g_start}-{g_end}")
            else:
                projected.append(existing[idx])
        return projected

    def _find_parent_record(
        self,
        selected_id: str,
        row: pd.Series,
        catalog_index: dict[str, ORFRecord],
    ) -> ORFRecord | None:
        candidates: list[str] = []
        for col in ("parent_orf_id", "orf_id", "Protein"):
            if col in row.index:
                val = _clean_opt(row[col])
                if val is not None:
                    s = str(val).strip().split("(")[0].strip()
                    if s and s != selected_id:
                        candidates.append(s)
        stripped = _EXTENDED_BASE_RE.sub("", selected_id)
        if stripped and stripped != selected_id:
            candidates.append(stripped)
        for cid in candidates:
            if cid in catalog_index:
                return catalog_index[cid]
        return None

    def _resolve_catalog_row(
        self,
        selected_id: str,
        row: pd.Series,
        catalog_index: dict[str, ORFRecord],
    ) -> dict[str, object]:
        rec = catalog_index.get(selected_id)
        if rec is not None:
            return {
                "orf_id": rec.orf_id,
                "aa_seq": rec.aa_seq,
                "contig": rec.contig,
                "strand": rec.strand,
                "genome_start": rec.genome_start,
                "genome_end": rec.genome_end,
                "genome_stop_coord": rec.genome_stop_coord,
                "transcript_id": rec.transcript_id,
                "tx_start": rec.tx_start,
                "tx_end": rec.tx_end,
                "tx_stop_coord": rec.tx_stop_coord,
                "is_extended": bool(rec.is_extended),
                "parent_orf_id": rec.parent_orf_id,
            }

        # Selected ORF (e.g. extended ORF) is not yet in catalog_index:
        # derive identity/sequence/coordinates from the selected ORF, NEVER stale parent seq/coords.
        parent_rec = self._find_parent_record(selected_id, row, catalog_index)
        row_matches_selected = (
            "orf_id" in row.index
            and _clean_opt(row["orf_id"]) is not None
            and str(row["orf_id"]).strip() == selected_id
        )

        # Sequence
        aa_seq: object = None
        if "Extended Sequence" in row.index:
            aa_seq = _clean_opt(row["Extended Sequence"])
        if aa_seq is None and row_matches_selected and "aa_seq" in row.index:
            aa_seq = _clean_opt(row["aa_seq"])
        if aa_seq is None and "ORF Sequence" in row.index:
            aa_seq = _clean_opt(row["ORF Sequence"])
        aa_seq_str = str(aa_seq) if aa_seq is not None else ""

        # Parent lineage & extension flag
        parent_orf_id = _clean_opt(row["parent_orf_id"]) if "parent_orf_id" in row.index else None
        if parent_orf_id is None and parent_rec is not None:
            parent_orf_id = parent_rec.orf_id
        is_extended = (
            bool(row["is_extended"])
            if ("is_extended" in row.index and _clean_opt(row["is_extended"]) is not None and row_matches_selected)
            else ("_extended_" in selected_id or parent_rec is not None)
        )

        # Parse selected coordinates from Extended Coordinates or ORF ID
        ext_lo, ext_hi = _parse_coord_pair(row["Extended Coordinates"]) if "Extended Coordinates" in row.index else (None, None)

        is_transcriptome = (
            str(self.filetype).lower() == "transcriptome"
            or (parent_rec is not None and parent_rec.source_db == "transcriptome")
            or selected_id.startswith("tORF_")
        )

        if is_transcriptome:
            parsed_tx_id, id_lo, id_hi = parse_transcript_orf_id(selected_id)
            if ext_lo is None or ext_hi is None:
                ext_lo, ext_hi = id_lo, id_hi

            tx_id = _clean_opt(row["transcript_id"]) if "transcript_id" in row.index else None
            if tx_id is None and parent_rec is not None:
                tx_id = parent_rec.transcript_id
            if tx_id is None:
                tx_id = parsed_tx_id

            tx_start = _clean_int(row["tx_start"]) if (row_matches_selected and "tx_start" in row.index) else None
            tx_end = _clean_int(row["tx_end"]) if (row_matches_selected and "tx_end" in row.index) else None
            if tx_start is None or tx_end is None:
                tx_start, tx_end = ext_lo, ext_hi
            tx_stop_coord = (tx_end + 1) if tx_end is not None else None

            g_start: int | None = None
            g_end: int | None = None
            strand: str | None = None
            contig: object = None

            tx_orf = self.string_dict.get(str(tx_id)) if tx_id is not None else None
            if tx_orf is not None and tx_start is not None and tx_end is not None:
                g_start, g_end = project_transcript_to_genome(
                    tx_start=tx_orf.start,
                    tx_end=tx_orf.end,
                    tx_strand=tx_orf.strand,
                    orf_start=tx_start,
                    orf_end=tx_end,
                )
                strand = normalize_strand(tx_orf.strand)
                contig = getattr(tx_orf, "chromosome", None) or (parent_rec.contig if parent_rec else str(tx_id))
            elif (
                parent_rec is not None
                and parent_rec.tx_start is not None
                and parent_rec.tx_end is not None
                and tx_start is not None
                and tx_end is not None
            ):
                # Recover exact transcript anchor on genome from parent catalog record even without string_dict
                strand = parent_rec.strand
                contig = parent_rec.contig
                if strand == "-":
                    tx_5prime_genome = parent_rec.genome_end + parent_rec.tx_start - 1
                    g_start = tx_5prime_genome - tx_end + 1
                    g_end = tx_5prime_genome - tx_start + 1
                else:
                    tx_origin_genome = parent_rec.genome_start - parent_rec.tx_start + 1
                    g_start = tx_origin_genome + tx_start - 1
                    g_end = tx_origin_genome + tx_end - 1
            elif row_matches_selected:
                g_start = _clean_int(row["genome_start"]) if "genome_start" in row.index else None
                g_end = _clean_int(row["genome_end"]) if "genome_end" in row.index else None
                raw_st = _clean_opt(row["strand"]) if "strand" in row.index else None
                strand = normalize_strand(str(raw_st)) if raw_st is not None else (parent_rec.strand if parent_rec else "+")
                contig = _clean_opt(row["contig"]) if "contig" in row.index else (parent_rec.contig if parent_rec else tx_id)

            if g_start is not None and g_end is not None:
                g_start, g_end = min(g_start, g_end), max(g_start, g_end)
            g_stop = (
                compute_genome_stop_coord(g_start, g_end, strand)
                if (g_start is not None and g_end is not None and strand in ("+", "-"))
                else None
            )
            return {
                "orf_id": selected_id,
                "aa_seq": aa_seq_str,
                "contig": contig,
                "strand": strand,
                "genome_start": g_start,
                "genome_end": g_end,
                "genome_stop_coord": g_stop,
                "transcript_id": tx_id,
                "tx_start": tx_start,
                "tx_end": tx_end,
                "tx_stop_coord": tx_stop_coord,
                "is_extended": is_extended,
                "parent_orf_id": parent_orf_id,
            }

        # Genome extended ORF absent from catalog
        if ext_lo is None or ext_hi is None:
            ext_lo, ext_hi = parse_genome_orf_coords(selected_id)
        if (ext_lo is None or ext_hi is None) and row_matches_selected:
            ext_lo = _clean_int(row["genome_start"]) if "genome_start" in row.index else None
            ext_hi = _clean_int(row["genome_end"]) if "genome_end" in row.index else None

        contig = parent_rec.contig if parent_rec is not None else (
            _clean_opt(row["contig"]) if "contig" in row.index else None
        )
        if parent_rec is not None:
            strand = parent_rec.strand
        elif "reverse" in selected_id:
            strand = "-"
        elif "forward" in selected_id:
            strand = "+"
        elif "strand" in row.index and _clean_opt(row["strand"]) is not None:
            strand = normalize_strand(str(row["strand"]))
        else:
            strand = "+"

        g_start = min(ext_lo, ext_hi) if (ext_lo is not None and ext_hi is not None) else None
        g_end = max(ext_lo, ext_hi) if (ext_lo is not None and ext_hi is not None) else None
        g_stop = (
            compute_genome_stop_coord(g_start, g_end, strand)
            if (g_start is not None and g_end is not None)
            else None
        )
        return {
            "orf_id": selected_id,
            "aa_seq": aa_seq_str,
            "contig": contig,
            "strand": strand,
            "genome_start": g_start,
            "genome_end": g_end,
            "genome_stop_coord": g_stop,
            "transcript_id": None,
            "tx_start": None,
            "tx_end": None,
            "tx_stop_coord": None,
            "is_extended": is_extended,
            "parent_orf_id": parent_orf_id,
        }

    def reformat(self, pre_validation=True):
        catalog_index = self._load_catalog_index()
        pattern = "pre_validation" if pre_validation else "post_validation"
        out_path = f'{self.resultsFolder}/{self.filetype}_{pattern}_results.txt'

        if catalog_index:
            # Contract 1 catalog-backed path: Extended ORF is ALWAYS authoritative over stale orf_id/Protein
            id_col = (
                "Extended ORF"
                if "Extended ORF" in self.df.columns
                else ("orf_id" if "orf_id" in self.df.columns else "Protein")
            )
            df = self.df.copy()
            resolved_rows = [
                self._resolve_catalog_row(str(row[id_col]).strip(), row, catalog_index)
                for _, row in df.iterrows()
            ]
            # Drop pre-extension / conflicting scratch columns so only one identity exists per row
            drop_cols = [c for c in _CONFLICTING_SCRATCH_COLS if c in df.columns]
            df = df.drop(columns=drop_cols)

            if resolved_rows:
                resolved_df = pd.DataFrame(resolved_rows, index=df.index)
                for col_name in resolved_df.columns:
                    df[col_name] = resolved_df[col_name]
            else:
                for col_name in (
                    "orf_id", "aa_seq", "contig", "strand",
                    "genome_start", "genome_end", "genome_stop_coord",
                    "transcript_id", "tx_start", "tx_end", "tx_stop_coord",
                    "is_extended", "parent_orf_id",
                ):
                    df[col_name] = pd.Series(dtype=object)

            if self.legacy_columns:
                df = adapt_to_legacy_columns(df)
            self.df = df
            self.df.to_csv(out_path, sep='\t', index=False)
            return self

        # Legacy table path (preserved when no ORFCatalog is present)
        new_names = self.__get_orf_names()
        is_transcriptome = str(self.filetype).lower() == "transcriptome"
        projected_genome_coords = self._project_transcript_extended_coords() if is_transcriptome else None

        drop_candidates = ['ORF Sequence', 'Protein', 'Fixed Peptides', 'Extended ORF']
        # BUG-08B: Never drop true genomic "Genome Coordinates" for transcriptome rows.
        if not is_transcriptome and "Extended Coordinates" in self.df.columns:
            drop_candidates.append('Genome Coordinates')
        to_remove = [c for c in drop_candidates if c in self.df.columns]
        self.df = self.df.drop(columns=to_remove)

        rename_map = {'Extended Sequence': 'Protein sequence'}
        if is_transcriptome:
            if 'Extended Coordinates' in self.df.columns:
                rename_map['Extended Coordinates'] = 'Transcript Coordinates'
            if projected_genome_coords is not None:
                self.df["Genome Coordinates"] = projected_genome_coords
        else:
            if 'Extended Coordinates' in self.df.columns:
                rename_map['Extended Coordinates'] = 'Genome Coordinates'

        self.df = self.df.rename(columns=rename_map)
        self.df.insert(min(1, len(self.df.columns)), "ORF name", new_names)
        self.df.to_csv(out_path, sep='\t', index=False)
        return self
