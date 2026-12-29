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

import regex as re
from Bio import SeqIO

from .__helpers import FormatError
from .conversion import StrandConverter
from .conversion.translate import Translator, get_codon_table
from .orflib import ORF, ORFCollection


class FrameTranslator:
    """Three- or six-frame ORF translator with IUPAC support, NCBI genetic codes, and circular wrap."""

    def __init__(
        self,
        sequence,
        form: str = "fasta",
        frames: int = 6,
        minsize: int = 0,
        maxsize: int = 0,
        starts: list[str] | tuple[str, ...] | None = None,
        stops: list[str] | tuple[str, ...] | None = None,
        table: int = 11,
        circular: bool = False,
    ):
        self.sequence = sequence
        self.form = form
        self.format = form
        self.frames = frames
        self.minSize = int(minsize)
        self.maxsize = int(maxsize)
        self.table = int(table)
        self.circular = bool(circular)
        self.default_starts = [str(c).upper() for c in starts] if starts is not None else ["ATG"]
        if stops is not None:
            self.default_stops = [str(c).upper() for c in stops]
        else:
            _, tbl_stops = get_codon_table(self.table)
            self.default_stops = sorted(tbl_stops)
        self.orfs: list[ORF] | dict[str, list[ORF]] = []
        self._orf_counter = 0
        self.seqsToTranslate: list[str] = []
        self.entries: list[str] = []
        if sequence is not None:
            loaded = self.read_genome()
            if isinstance(loaded, tuple):
                self.seqsToTranslate, self.entries = loaded
            else:
                self.seqsToTranslate = [str(s).upper() for s in loaded]
                self.entries = [f"seq_{i + 1}" for i in range(len(self.seqsToTranslate))]

    def read_genome(self):
        if self.format == "fasta":
            entries: list[str] = []
            seqs: list[str] = []
            for record in SeqIO.parse(self.sequence, "fasta"):
                entries.append(record.id)
                seqs.append(str(record.seq).upper())
            return seqs, entries
        if self.format == "list":
            return [str(s).upper() for s in self.sequence]
        raise FormatError

    def six_frame_translation(self, seqtype: str = "both", entry: str = "full") -> dict[str, list[ORF]]:
        """Run 6-frame translation and return a dict mapping contig/entry -> list of ORFs."""
        self.frames = 6
        collection = self.parse_frames(
            starts=self.default_starts,
            stops=self.default_stops,
            seqtype=seqtype,
            entry=entry,
            table=self.table,
            circular=self.circular,
        )
        grouped: dict[str, list[ORF]] = {e: [] for e in self.entries}
        for orf in collection:
            key = str(orf.chromosome or "seq_1")
            grouped.setdefault(key, []).append(orf)
        self.orfs = grouped
        return grouped

    def parse_frames(
        self,
        starts: list[str] | tuple[str, ...] | None = None,
        stops: list[str] | tuple[str, ...] | None = None,
        seqtype: str = "both",
        **kwargs,
    ):
        """Translate ORFs across 3 or 6 frames using selectable genetic code and optional circular wrap."""
        active_table = int(kwargs.get("table", self.table))
        active_circular = bool(kwargs.get("circular", self.circular))
        active_starts = [str(c).upper() for c in (starts if starts is not None else self.default_starts)]
        if stops is not None:
            active_stops = [str(c).upper() for c in stops]
        else:
            _, tbl_stops = get_codon_table(active_table)
            active_stops = sorted(tbl_stops)

        # Validate table upfront
        _, table_stops = get_codon_table(active_table)
        # Filter stops to those actually acting as stop codons in the selected genetic code when caller
        # passed standard stops against a reassigned code (e.g. Table 4 where TGA is Trp, not stop).
        effective_stops = [c for c in active_stops if c in table_stops] or sorted(table_stops)

        sequences = [str(s).upper() for s in self.seqsToTranslate]
        start_pattern = self.__get_pattern(active_starts, codon_type="start")
        stop_pattern = self.__get_pattern(effective_stops, codon_type="stop")

        if kwargs.get("entry") == "full" and self.form == "fasta":
            entries = list(self.entries)
        else:
            entries = ["" for _ in range(len(sequences))]

        self.orfs = []
        self._orf_counter = 0

        forward_orfs = self.__get_cds(
            sequences,
            "forward",
            start_pattern,
            stop_pattern,
            seqtype,
            entries,
            table=active_table,
            circular=active_circular and self.frames == 6,
        )
        self.__add_orfs(forward_orfs)

        if self.frames == 6:
            reverse_sequences = StrandConverter(sequences)
            rev = reverse_sequences.complement().reverse()
            reverse_orfs = self.__get_cds(
                rev,
                "reverse",
                start_pattern,
                stop_pattern,
                seqtype,
                entries,
                table=active_table,
                circular=active_circular,
            )
            self.__add_orfs(reverse_orfs)

        return ORFCollection().add_orfs(self.orfs)

    def __add_orfs(self, orf_list):
        self.orfs.extend(orf_list)
        return self

    @staticmethod
    def __get_pattern(codons, codon_type=None):
        """Build regex alternation for start or stop codons."""
        parts: list[str] = []
        for codon in codons:
            if codon_type == "stop":
                parts.append(f"(?={codon})")
            elif codon_type == "start":
                parts.append(f"({codon})")
        return "|".join(parts)

    def __get_cds(
        self,
        sequences,
        strand,
        start_pattern,
        stop_pattern,
        seqtype,
        entries,
        table: int = 11,
        circular: bool = False,
    ):
        """Return all valid CDS ORFs across the three reading frames of each sequence.

        Coordinate convention (1-based closed CDS excluding stop codon):
        - Non-wrapping forward: ``1 <= start_1b < end_1b <= L``
        - Non-wrapping reverse: ``1 <= end_1b < start_1b <= L`` (``start_1b > end_1b``)
        - Circular origin-spanning (on doubled circle ``[1..2L]``):
          * Forward: ``1 <= start_1b <= L < end_1b <= 2L`` (``start_1b < end_1b``,
            ``end_1b - start_1b + 1 == len(orf_dna)``).
          * Reverse: ``1 <= end_1b <= L < start_1b <= 2L`` (``start_1b > end_1b``,
            ``start_1b - end_1b + 1 == len(orf_dna)``), where ``start_1b = 2L - raw_start``
            (5'-most base on copy 2) and ``end_1b = 2L - raw_end + 1`` (3'-most base on copy 1).
          In both strands, every coordinate wraps onto ``[1..L]`` via ``((c - 1) % L) + 1`` and
          ``(seq + seq)[min(start_1b, end_1b) - 1 : max(start_1b, end_1b)]`` (reverse-complemented
          for reverse strand) recovers the exact ``orf_dna`` sequence.
        """
        orfs: list[ORF] = []
        pattern = re.compile(f"({start_pattern})(...)+?({stop_pattern})")
        for idx, seq_str in enumerate(sequences):
            seq_len = len(seq_str)
            scan_seq = seq_str
            if circular and seq_len > 0:
                wrap_len = min(seq_len, max(self.maxsize + 3, 3))
                scan_seq = seq_str + seq_str[:wrap_len]

            for match in pattern.finditer(scan_seq, overlapped=True):
                raw_start = match.start()
                raw_end = match.end()
                if raw_start >= seq_len:
                    continue
                if not circular and raw_end > seq_len:
                    continue
                orf_dna = match.group()
                if circular and len(orf_dna) > seq_len:
                    continue
                if not self.__within_limits(orf_dna) or "*" in orf_dna:
                    continue
                if strand == "reverse":
                    if raw_end <= seq_len:
                        start_1b = seq_len - raw_start
                        end_1b = seq_len - raw_end + 1
                    else:
                        # Doubled-circle 1-based reverse convention: start_1b > L >= end_1b >= 1
                        start_1b = 2 * seq_len - raw_start
                        end_1b = 2 * seq_len - raw_end + 1
                else:
                    start_1b = raw_start + 1
                    end_1b = raw_end

                self._orf_counter += 1
                orf_number = self._orf_counter
                orf_i = self.__check_seqtype(
                    seqtype=seqtype,
                    start=start_1b,
                    end=end_1b,
                    orf_number=f"{entries[idx]}_{orf_number}",
                    strand=strand,
                    cds=orf_dna,
                    chromosome=entries[idx] or (idx + 1),
                    table=table,
                )
                if orf_i is not None:
                    orf_i.start_codon = orf_dna[:3].upper()
                    orfs.append(orf_i)
        return orfs

    def __check_seqtype(self, seqtype, **kwargs):
        start = kwargs.get("start")
        end = kwargs.get("end")
        orf_number = kwargs.get("orf_number")
        strand = kwargs.get("strand")
        orf = kwargs.get("cds")
        table = int(kwargs.get("table", self.table))
        cds = None
        protein = None
        chromosome = None
        transcript = None
        origin = None
        if self.frames == 6:
            chromosome = kwargs.get("chromosome")
            origin = "Genome"
        elif self.frames == 3:
            strand = ""
            transcript = kwargs.get("chromosome")
            origin = "Transcriptome"
        if seqtype in ("cds", "both"):
            cds = orf
        if seqtype in ("aa", "both"):
            protein = Translator(orf, table=table).translate()
        if protein is None or "*" not in protein:
            return ORF(
                name=f"ORF_{orf_number}",
                start=start,
                end=end,
                cds=cds,
                seq=protein,
                strand=strand,
                chromosome=chromosome,
                transcript=transcript,
                origin=origin,
            )
        return None

    def __within_limits(self, orf: str) -> bool:
        return self.minSize <= len(orf) <= self.maxsize


class GenomeTranslator(FrameTranslator):
    def __init__(
        self,
        sequence=None,
        form: str = "fasta",
        minsize: int = 30,
        maxsize: int = 300,
        table: int = 11,
        circular: bool = False,
    ):
        super().__init__(
            sequence=sequence,
            form=form,
            frames=6,
            minsize=minsize,
            maxsize=maxsize,
            table=table,
            circular=circular,
        )


class TranscriptomeTranslator(FrameTranslator):
    def __init__(
        self,
        sequence=None,
        form: str = "fasta",
        minsize: int = 30,
        maxsize: int = 300,
        table: int = 11,
    ):
        super().__init__(
            sequence=sequence,
            form=form,
            frames=3,
            minsize=minsize,
            maxsize=maxsize,
            table=table,
            circular=False,
        )