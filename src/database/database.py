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

import logging
import pathlib
import warnings

from ..schema import ORFCatalog, ORFRecord, compute_genome_stop_coord, normalize_strand
from ..sequtils import DatabaseGenerator, GenomeTranslator, TranscriptomeTranslator
from ..sequtils.locus import StringTieGFF, project_transcript_to_genome

logger = logging.getLogger(__name__)


def _resolve_transcript_entry(tx_id: str | None, transcript_map: dict[str, object] | None) -> object | None:
    """Resolve a transcript FASTA ID against a StringTieGFF dict while preserving full isoform IDs."""
    if not tx_id or not transcript_map:
        return None
    if tx_id in transcript_map:
        return transcript_map[tx_id]
    if tx_id.startswith("gene-") and tx_id[5:] in transcript_map:
        return transcript_map[tx_id[5:]]
    if tx_id.startswith("rna-") and tx_id[4:] in transcript_map:
        return transcript_map[tx_id[4:]]
    for prefix in ("gene-", "rna-"):
        prefixed = f"{prefix}{tx_id}"
        if prefixed in transcript_map:
            return transcript_map[prefixed]
    return None


def _orfs_to_records(
    orfs,
    source_db: str,
    identifier: str,
    transcript_map: dict[str, object] | None = None,
) -> list[ORFRecord]:
    """Convert translated ORF objects to canonical Contract 1 ORFRecords.

    For ``source_db == "transcriptome"``, ``orf.start``/``orf.end`` are 1-based transcript-local
    coordinates; true genomic ``contig``, ``strand``, ``genome_start``, ``genome_end``, and
    ``genome_stop_coord`` are projected via ``project_transcript_to_genome()`` using the GTF
    ``transcript_map``, while transcript-local coordinates remain in ``tx_start``/``tx_end``/``tx_stop_coord``.
    """
    records: list[ORFRecord] = []
    is_tx = source_db == "transcriptome"
    warned_missing: set[str] = set()
    for orf in orfs:
        orf_lo = min(int(orf.start), int(orf.end))
        orf_hi = max(int(orf.start), int(orf.end))
        orf_id = f"{identifier}{orf.name}_{orf.start}-{orf.end}_{orf.strand}"

        if is_tx:
            transcript_id = str(orf.transcript) if orf.transcript is not None else None
            tx_start = orf_lo
            tx_end = orf_hi
            tx_stop_coord = tx_end + 1
            tx_entry = _resolve_transcript_entry(transcript_id, transcript_map)
            if tx_entry is not None:
                g_start, g_end = project_transcript_to_genome(
                    tx_start=tx_entry.start,
                    tx_end=tx_entry.end,
                    tx_strand=tx_entry.strand,
                    orf_start=tx_start,
                    orf_end=tx_end,
                )
                strand = normalize_strand(tx_entry.strand)
                contig = str(getattr(tx_entry, "chromosome", None) or transcript_id or "unknown")
            else:
                if transcript_id and transcript_id not in warned_missing:
                    warned_missing.add(transcript_id)
                    logger.warning(
                        "Transcript %r not found in GTF transcript map; falling back to transcript-local coordinates",
                        transcript_id,
                    )
                g_start, g_end = tx_start, tx_end
                strand = normalize_strand(orf.strand or "+")
                contig = str(orf.chromosome or transcript_id or "unknown")
            length_nt = tx_end - tx_start + 1
        else:
            strand = normalize_strand(orf.strand or "+")
            g_start, g_end = orf_lo, orf_hi
            contig = str(orf.chromosome or "unknown")
            length_nt = g_end - g_start + 1
            transcript_id = None
            tx_start = None
            tx_end = None
            tx_stop_coord = None

        records.append(
            ORFRecord(
                orf_id=orf_id,
                source_db=source_db,
                contig=contig,
                strand=strand,
                genome_start=g_start,
                genome_end=g_end,
                genome_stop_coord=compute_genome_stop_coord(g_start, g_end, strand),
                length_nt=length_nt,
                start_codon=getattr(orf, "start_codon", None) or "ATG",
                aa_seq=str(orf.seq),
                transcript_id=transcript_id,
                tx_start=tx_start,
                tx_end=tx_end,
                tx_stop_coord=tx_stop_coord,
            )
        )
    return records


class Database:
    def __init__(self, args):
        self.args = args
        self.genome = args.genome

    def _resolve_transcripts_fasta(self) -> str:
        default_tx = pathlib.Path("HISAT/transcripts.fasta")
        ext_tx = getattr(self.args, "external_transcriptome", None)
        if ext_tx is not None and pathlib.Path(ext_tx).is_file():
            return str(ext_tx)
        return str(default_tx)

    def _resolve_transcriptome_gtf(self) -> pathlib.Path | None:
        ext_gtf = getattr(self.args, "external_gtf", None)
        if ext_gtf is not None and pathlib.Path(ext_gtf).is_file():
            return pathlib.Path(ext_gtf)
        default_gtf = pathlib.Path("assembled.gtf")
        if default_gtf.is_file():
            return default_gtf
        return None

    def translate(self):
        table = int(getattr(self.args, "table", 11))
        circular = bool(getattr(self.args, "circular", False))
        if self.args.transcriptome:
            tx_fasta = self._resolve_transcripts_fasta()
            rna = TranscriptomeTranslator(
                sequence=tx_fasta,
                form="fasta",
                minsize=int(self.args.minsize),
                maxsize=int(self.args.maxsize),
                table=table,
            )
            rna_orfs = rna.parse_frames(
                starts=self.args.starts,
                stops=self.args.stops,
                seqtype="aa",
                entry="full",
                table=table,
            )

            gtf_path = self._resolve_transcriptome_gtf()
            if gtf_path is not None:
                transcript_map = StringTieGFF(str(gtf_path)).get_dict()
            else:
                warnings.warn(
                    "assembled.gtf not found during transcriptome database translation; "
                    "transcriptome ORFCatalog genomic coordinates could not be projected from GTF.",
                    UserWarning,
                    stacklevel=2,
                )
                transcript_map = {}

            db = DatabaseGenerator(name="transcriptome", db_type="sql")
            db.add_orfs(rna_orfs)
            db.to_fasta(filename="transcriptome_ORFs.fasta", identifier="t")
            ORFCatalog("transcriptome_orf_catalog.sqlite").write_records(
                _orfs_to_records(rna_orfs, "transcriptome", "t", transcript_map=transcript_map),
                source_db="transcriptome",
            )
        dna = GenomeTranslator(
            sequence=self.args.genome,
            form="fasta",
            minsize=int(self.args.minsize),
            maxsize=int(self.args.maxsize),
            table=table,
            circular=circular,
        )
        dna_orfs = dna.parse_frames(
            starts=self.args.starts,
            stops=self.args.stops,
            seqtype="aa",
            entry="full",
            table=table,
            circular=circular,
        )
        genome_db = DatabaseGenerator(name="genome", db_type="sql")
        genome_db.add_orfs(dna_orfs)
        genome_db.to_fasta(filename="genome_ORFs.fasta", identifier="g")
        ORFCatalog("orf_catalog.sqlite").write_records(
            _orfs_to_records(dna_orfs, "genome", "g"), source_db="genome"
        )
