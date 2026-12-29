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

import logging
import pathlib

from Bio import SeqIO

from .postprocess.percolator import PercolatorProcessing

logger = logging.getLogger(__name__)

VALID_DECOY_MODES: tuple[str, ...] = ("reverse", "tryptic-pseudo-reverse")


def classify_fasta_header(header: str) -> str:
    """Classify a FASTA header token into 'anno', 'contam', or 'novel'."""
    token = header.split()[0].removeprefix("decoy_")
    if "_CONTAM" in token or token.startswith(("contaminant_", "Reverse_contaminant_")):
        return "contam"
    if "_ANNO" in token:
        return "anno"
    return "novel"


def tryptic_pseudo_reverse(seq: str) -> str:
    """Reverse tryptic peptide segments while keeping K/R cleavage sites in place (METH-06).

    Preserves the N-terminal initiator M (when present) and every K/R residue position
    so decoy tryptic peptide length and mass distributions match the target proteome.
    """
    if len(seq) <= 2:
        return seq
    out: list[str] = []
    start = 0
    if seq[0] == "M":
        out.append("M")
        start = 1
    seg: list[str] = []
    for ch in seq[start:]:
        if ch in ("K", "R"):
            if seg:
                out.append("".join(reversed(seg)))
                seg = []
            out.append(ch)
        else:
            seg.append(ch)
    if seg:
        if len(seg) > 1:
            out.append("".join(reversed(seg[:-1])) + seg[-1])
        else:
            out.append(seg[0])
    return "".join(out)


class Decoy:
    """Authoritative Contract 2 decoy FASTA generator (BUG-01, BUG-02, METH-06).

    Generates strictly 1:1 ``decoy_``-prefixed sequences from every non-empty record in
    the target FASTA (``novel + _ANNO + _CONTAM``). Baseline ``decoy_mode='reverse'``
    reverses each sequence preserving its C-terminal residue; opt-in
    ``decoy_mode='tryptic-pseudo-reverse'`` preserves K/R cleavage positions.
    Never appends forward contaminants into the decoy FASTA and never strips ``B``,
    ``X``, or ``Z`` characters from headers or sequences.
    """

    def __init__(self, db, db_type: str, decoy_mode: str = "reverse"):
        if decoy_mode not in VALID_DECOY_MODES:
            raise ValueError(
                f"Invalid decoy_mode {decoy_mode!r}; expected one of {VALID_DECOY_MODES}"
            )
        self.df = db
        self.type = db_type
        self.decoy_mode = decoy_mode
        self.skipped_empty = 0
        self.seqs, self.entries = self.__get_seqs()
        self.reversed: list[str] = []
        self.decoy_counts = {"novel": 0, "anno": 0, "contam": 0, "total": 0}
        self.__create_dir()
        self.path = str(pathlib.Path(__file__).resolve().parents[1])

    def __create_dir(self):
        pathlib.Path(f"{self.type}/Percolator").mkdir(parents=True, exist_ok=True)

    def __get_seqs(self):
        seqs: list[str] = []
        entries: list[str] = []
        for record in SeqIO.parse(self.df, "fasta"):
            seq_str = str(record.seq).strip()
            if not seq_str:
                self.skipped_empty += 1
                logger.warning("Skipping empty target sequence %r when building decoys", record.id)
                continue
            seqs.append(seq_str)
            entries.append(str(record.description))
        return seqs, entries

    def reverse_sequences(self):
        """Generate decoy sequences according to ``self.decoy_mode``."""
        self.reversed = []
        if self.decoy_mode == "tryptic-pseudo-reverse":
            self.reversed = [tryptic_pseudo_reverse(seq) for seq in self.seqs]
            return self
        for seq in self.seqs:
            if len(seq) <= 1:
                self.reversed.append(seq)
            else:
                cterminus = seq[-1]
                to_reverse = seq[:-1]
                self.reversed.append(to_reverse[::-1] + cterminus)
        return self

    def to_fasta(self):
        """Write 1:1 ``decoy_``-prefixed FASTA records without mutating characters."""
        out: list[str] = []
        counts = {"novel": 0, "anno": 0, "contam": 0, "total": 0}
        for entry, rev_seq in zip(self.entries, self.reversed):
            header = entry if entry.startswith("decoy_") else f"decoy_{entry}"
            out.append(f">{header}\n{rev_seq}\n")
            cls = classify_fasta_header(entry)
            counts[cls] += 1
            counts["total"] += 1
        self.decoy_counts = counts
        out_path = pathlib.Path(f"{self.type}/Percolator/{self.type}_decoy.fasta")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(out), encoding="utf-8")
        return self


DecoyGenerator = Decoy

__all__ = [
    "VALID_DECOY_MODES",
    "Decoy",
    "DecoyGenerator",
    "PercolatorProcessing",
    "classify_fasta_header",
    "tryptic_pseudo_reverse",
]
