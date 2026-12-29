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


import pathlib
import re

import pandas as pd
from Bio import SeqIO

from ...schema import ORFCatalog, normalize_peptide as _schema_normalize_peptide
from . import ORF, ORFCollection
from ..conversion import Translator
from ..locus import StringTieGFF, parse_transcript_orf_id
from ..transcriptomics import TranscriptExtractor

_ORF_COORD_SUFFIX_RE = re.compile(r"_\d+-\d+(?:_(?:forward|reverse|[+-])?)?$")
_DNA_ALPHABET = frozenset("ATGCNatgcn")
_DEFAULT_STARTS = ("TTG", "CTG", "ATT", "ATC", "ATA", "ATG", "GTG")
_DEFAULT_STOPS = ("TAA", "TAG", "TGA")


class AltCodons(object):
    def __init__(
        self,
        file,
        genome,
        maxsize,
        subset="Genome",
        transcriptome_gff=None,
        assembly=None,
        testing=False,
        starts=None,
        stops=None,
        proteome=None,
        catalog_path=None,
    ):
        """Identify, extend, and rank alternative start codons sharing a stop codon."""
        self.subset = subset
        self.testing = testing
        self.starts = [str(c).upper() for c in (starts if starts is not None else _DEFAULT_STARTS)]
        self.stops = [str(c).upper() for c in (stops if stops is not None else _DEFAULT_STOPS)]
        self.tORFs = self.__check_transcriptome(transcriptome_gff, assembly)
        self.maxsize = int(maxsize) if maxsize is not None else 300
        self.proteome_seqs = self._load_proteome_seqs(proteome)
        self.catalog_index = (
            ORFCatalog(catalog_path).read_index()
            if (catalog_path is not None and pathlib.Path(catalog_path).is_file())
            else {}
        )
        self.df = pd.read_csv(file, sep='\t')
        self.__check_testing()
        self.coordinates = self.df["Genome Coordinates"].tolist()
        self.names = self.df["Protein"].tolist()
        self.proteinSequences = self.df["ORF Sequence"].tolist()

        self.__genome_records = list(SeqIO.parse(genome, 'fasta'))
        self.genome_seqs = {str(record.id): str(record.seq).upper() for record in self.__genome_records}
        self.genome_seq = list(self.genome_seqs.values())
        self.locus_peptides: dict[str, list[str]] = {}

        self.alternatives = self.__fetch_orfs()
        self.alternatives = self.__extract_peptides()

    @staticmethod
    def _load_proteome_seqs(proteome) -> set[str]:
        if proteome is None:
            return set()
        if isinstance(proteome, (str, pathlib.Path)):
            path = pathlib.Path(proteome)
            if not path.is_file():
                return set()
            return {
                str(rec.seq).strip().upper()
                for rec in SeqIO.parse(str(path), "fasta")
                if str(rec.seq).strip()
            }
        return {str(s).strip().upper() for s in proteome if str(s).strip()}

    def _resolve_contig_id(self, orf_or_name) -> str:
        """Resolve exact contig identifier for an ORF object or protein header (BUG-15, BUG-10E)."""
        chrom = getattr(orf_or_name, "chromosome", None)
        if chrom is not None and str(chrom) in self.genome_seqs:
            return str(chrom)
        name = str(getattr(orf_or_name, "name", orf_or_name) or "")
        if name in self.catalog_index and self.catalog_index[name].contig in self.genome_seqs:
            return self.catalog_index[name].contig
        # Match longest contig ID first to avoid prefix collisions (e.g. chr10 vs chr1)
        for contig_id in sorted(self.genome_seqs.keys(), key=len, reverse=True):
            if (
                f"_{contig_id}_" in name
                or name.startswith(f"gORF_{contig_id}_")
                or name.startswith(f"ORF_{contig_id}_")
            ):
                return contig_id
        return next(iter(self.genome_seqs.keys())) if self.genome_seqs else ""

    def _resolve_genome_seq(self, orf_or_name) -> str:
        """Resolve contig sequence for an ORF object or protein header name (BUG-15)."""
        contig_id = self._resolve_contig_id(orf_or_name)
        return self.genome_seqs.get(contig_id, "")

    def __check_testing(self):
        if self.testing:
            self.df = self.df.head(20)

    def __check_transcriptome(self, gff, transcripts_fasta):
        if gff is not None and transcripts_fasta is not None:
            self.subset = "Transcriptome"
            assembly = TranscriptExtractor(assembly=transcripts_fasta)
            transcripts = assembly.get_transcripts()
            gff_obj = StringTieGFF(gff)
            orf_dict = gff_obj.get_dict()
            for gene, orf in orf_dict.items():
                if orf.name in transcripts:
                    orf.transcript = transcripts[orf.name]
                elif orf.name.startswith("gene-") and orf.name[5:] in transcripts:
                    orf.transcript = transcripts[orf.name[5:]]
                elif orf.name.startswith("rna-") and orf.name[4:] in transcripts:
                    orf.transcript = transcripts[orf.name[4:]]
                else:
                    orf.transcript = transcripts.get(gene, "")
            return orf_dict
        return None

    def __split_coords(self, i):
        name = str(self.names[i])
        if name in self.catalog_index:
            rec = self.catalog_index[name]
            if rec.strand == "-":
                return int(rec.genome_end), int(rec.genome_start), "reverse"
            return int(rec.genome_start), int(rec.genome_end), "forward"
        splat = str(self.coordinates[i]).split("-")
        if 'reverse' in name:
            start = splat[1]
            end = splat[0]
            strand = 'reverse'
        else:
            start = splat[0]
            end = splat[1]
            strand = 'forward'
        return int(start), int(end), strand

    def __get_transcript_name(self, entry):
        clean = str(entry).strip()
        if clean in self.catalog_index and self.catalog_index[clean].transcript_id:
            return self.catalog_index[clean].transcript_id
        tx_id, _, _ = parse_transcript_orf_id(clean)
        if tx_id is not None:
            return tx_id
        return clean

    def __get_transcript_coordinates(self, entry):
        clean = str(entry).strip()
        if clean in self.catalog_index:
            rec = self.catalog_index[clean]
            if rec.transcript_start is not None and rec.transcript_end is not None:
                return int(rec.transcript_start), int(rec.transcript_end)
        _, start, end = parse_transcript_orf_id(clean)
        if start is not None and end is not None:
            return int(start), int(end)
        raise ValueError(f"Unable to parse transcript coordinates from {entry!r}")

    def __fetch_orfs(self):
        """Group initial ORFs by canonical locus key: (contig, strand, stop) or (transcript, stop)."""
        alt_check: dict[str, set[int]] = {}
        alternatives: dict[str, ORFCollection] = {}
        for i in range(len(self.names)):
            if self.subset == "Genome":
                name = str(self.names[i])
                start, end, strand = self.__split_coords(i)
                transcript = None
                contig_id = self._resolve_contig_id(name)
                contig_seq = self.genome_seqs.get(contig_id, "")
                tx_name = None
            elif self.subset == "Transcriptome":
                tx_name = self.__get_transcript_name(self.names[i])
                start, end = self.__get_transcript_coordinates(self.names[i])
                strand = 'forward'
                tx_rec = self.tORFs[tx_name]
                transcript = str(tx_rec.transcript).upper()
                contig_id = getattr(tx_rec, "chromosome", None) or tx_name
                contig_seq = ""
            else:
                raise ValueError(f"Unsupported subset: {self.subset!r}")

            if strand == 'forward':
                if self.subset == "Genome":
                    seq = contig_seq[start - 1: end]
                else:
                    seq = transcript[start - 1: end]
            else:
                seq = self.complement(contig_seq[end - 1: start][::-1])

            orf = ORF(
                name=str(self.names[i]),
                start=int(start),
                end=int(end),
                seq=seq,
                strand=strand,
                chromosome=contig_id,
                protein_sequence=self.proteinSequences[i],
            )
            orf.transcript = transcript
            orf = self.__fetch_codons(orf)
            orf.transcriptName = tx_name if self.subset == "Transcriptome" else str(self.names[i])
            identifier = self.__define_identifier(
                end,
                transcript_name=tx_name,
                contig=contig_id,
                strand=strand,
            )
            if identifier not in alt_check:
                alt_check[identifier] = set()
            if identifier not in alternatives:
                alternatives[identifier] = ORFCollection()
            if start not in alt_check[identifier]:
                alternatives[identifier].add_orf(orf)
                alt_check[identifier].add(start)
        return alternatives

    def __define_identifier(self, orf_end, transcript_name=None, contig=None, strand=None):
        """Canonical locus key preventing opposite-strand and multi-contig collisions (BUG-10E)."""
        if self.subset == "Genome":
            contig_part = contig if contig else (next(iter(self.genome_seqs.keys())) if self.genome_seqs else "genome")
            strand_sign = "-" if str(strand).lower() in ("reverse", "-") else "+"
            return f"{contig_part}:{strand_sign}:{int(orf_end)}"
        return f"{transcript_name}:{int(orf_end)}"

    def sort_by_coordinates(self):
        """Sort alternative ORFs in each locus from most-upstream to most-downstream start."""
        for alts in self.alternatives:
            orfs = list(self.alternatives[alts])
            if not orfs:
                continue
            if orfs[0].strand == 'reverse':
                orfs.sort(key=lambda o: (-int(o.start), str(o.name)))
            else:
                orfs.sort(key=lambda o: (int(o.start), str(o.name)))
            col = ORFCollection()
            col.add_orfs(orfs)
            self.alternatives[alts] = col

    def sort_by_atg(self):
        """Give priority to canonical ATG starts, breaking ties by longest ORF."""
        for alts in self.alternatives:
            orfs = list(self.alternatives[alts])
            if not orfs:
                continue
            orfs.sort(
                key=lambda o: (
                    0 if o.start_codon == "ATG" else 1,
                    -abs(int(o.end) - int(o.start)) - 1,
                    str(o.name),
                )
            )
            col = ORFCollection()
            col.add_orfs(orfs)
            self.alternatives[alts] = col

    def __fetch_codons(self, orf):
        """Return ORF with populated 3-nt ``start_codon`` on the coding strand."""
        sequence = self.__check_subset(orf)
        if orf.strand == 'forward':
            s_codon = sequence[orf.start - 1: orf.start + 2].upper()
        else:
            to_reverse = sequence[orf.start - 3: orf.start][::-1].upper()
            s_codon = self.complement(to_reverse)
        orf.start_codon = s_codon
        return orf

    def __check_subset(self, orf):
        if self.subset == "Genome":
            return self._resolve_genome_seq(orf)
        return orf.transcript

    def __check_transcript(self, orf):
        if self.subset == "Genome":
            return None
        return orf.transcript

    def extend_orfs(self, args=None):
        """Extend each locus ORF upstream in-frame up to the first stop codon, contig boundary, or maxsize.

        Fixes BUG-10A (maxsize + _ANNO proteome check), BUG-10B (lineage preservation),
        BUG-10C (forward pos 1..3), BUG-10D (bounded reverse loop), and BUG-09D (deep-copied peptides).
        """
        starts = {
            str(c).upper()
            for c in (getattr(args, "starts", None) if args is not None else None or self.starts)
        }
        stops = {
            str(c).upper()
            for c in (getattr(args, "stops", None) if args is not None else None or self.stops)
        }
        new_alts: dict[str, list[ORF]] = {}

        for identifier, collection in self.alternatives.items():
            for alt in collection:
                sequence = self.__check_subset(alt).upper()
                transcript = self.__check_transcript(alt)
                if alt.strand == 'forward':
                    cand_start = int(alt.start) - 3
                    while cand_start >= 1:
                        codon = sequence[cand_start - 1: cand_start + 2]
                        if len(codon) < 3 or codon in stops:
                            break
                        orf_len_nt = int(alt.end) - cand_start + 1
                        if orf_len_nt > self.maxsize:
                            break
                        if codon in starts:
                            ext_dna = sequence[cand_start - 1: int(alt.end)]
                            ext_aa = Translator(ext_dna).translate()
                            if ext_aa not in self.proteome_seqs:
                                self.__add_extended(
                                    new_alts=new_alts,
                                    identifier=identifier,
                                    cand_start=cand_start,
                                    alt=alt,
                                    s_codon=codon,
                                    seq=ext_dna,
                                    protein_seq=ext_aa,
                                    transcript=transcript,
                                    transcript_name=alt.transcriptName,
                                )
                        cand_start -= 3
                else:
                    contig_seq = self._resolve_genome_seq(alt).upper()
                    seq_len = len(contig_seq)
                    cand_start = int(alt.start) + 3
                    while cand_start <= seq_len:
                        raw_codon = contig_seq[cand_start - 3: cand_start]
                        if len(raw_codon) < 3:
                            break
                        codon = self.complement(raw_codon[::-1])
                        if codon in stops:
                            break
                        orf_len_nt = cand_start - int(alt.end) + 1
                        if orf_len_nt > self.maxsize:
                            break
                        if codon in starts:
                            ext_dna = self.complement(contig_seq[int(alt.end) - 1: cand_start][::-1])
                            ext_aa = Translator(ext_dna).translate()
                            if ext_aa not in self.proteome_seqs:
                                self.__add_extended(
                                    new_alts=new_alts,
                                    identifier=identifier,
                                    cand_start=cand_start,
                                    alt=alt,
                                    s_codon=codon,
                                    seq=ext_dna,
                                    protein_seq=ext_aa,
                                    transcript=None,
                                    transcript_name=alt.transcriptName,
                                )
                        cand_start += 3

        self.__add_new_alts(new_alts)
        return self

    @staticmethod
    def complement(seq):
        nucs = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        return "".join(nucs[nuc] for nuc in seq.upper())

    def __add_new_alts(self, new_alts):
        """Append deduplicated extended ORFs into their canonical locus collections."""
        for identifier, ext_orfs in new_alts.items():
            collection = self.alternatives[identifier]
            existing_starts = {int(o.start) for o in collection}
            to_add = []
            for orf in ext_orfs:
                if int(orf.start) not in existing_starts:
                    existing_starts.add(int(orf.start))
                    to_add.append(orf)
            if to_add:
                collection.add_orfs(to_add)
        return self

    def __add_extended(
        self,
        new_alts,
        identifier,
        cand_start,
        alt,
        s_codon,
        seq,
        protein_seq,
        transcript,
        transcript_name=None,
    ):
        lineage = _ORF_COORD_SUFFIX_RE.sub("", str(alt.name).strip())
        strand_suffix = f"_{alt.strand}" if self.subset == "Genome" else "_"
        ext_name = f"{lineage}_extended_{cand_start}-{alt.end}{strand_suffix}"
        orf = ORF(
            name=ext_name,
            strand=alt.strand,
            start=int(cand_start),
            end=int(alt.end),
            seq=seq,
            chromosome=alt.chromosome,
            transcript=transcript,
            protein_sequence=protein_seq,
            start_codon=s_codon,
        )
        orf.parent_orf_id = alt.name
        orf.transcriptName = transcript_name
        # BUG-09D: deep copy locus peptides (never shallow alias alt.MSPeptides) and re-scan
        locus_peps = self.locus_peptides.get(identifier, list(alt.MSPeptides))
        orf.MSPeptides = [pep for pep in locus_peps if pep in protein_seq]
        new_alts.setdefault(identifier, []).append(orf)
        return new_alts

    def sort_by_shine(self):
        """Sort each locus by Shine-Dalgarno free energy without duplicates (BUG-09B) or None crash (BUG-09C)."""
        alternatives = {}
        for stop, collection in self.alternatives.items():
            orfs = list(collection)
            has_valid = any(o.freeEnergy is not None and o.freeEnergy < 0 for o in orfs)
            if not has_valid:
                col = ORFCollection()
                col.add_orfs(orfs)
                alternatives[stop] = col
                continue
            with_sd = [o for o in orfs if o.freeEnergy is not None and o.freeEnergy < 0]
            without_sd = [o for o in orfs if o.freeEnergy is None or o.freeEnergy >= 0]
            with_sd.sort(key=lambda o: float(o.freeEnergy))
            col = ORFCollection()
            col.add_orfs(with_sd + without_sd)
            alternatives[stop] = col
        self.alternatives = alternatives
        return alternatives

    def __extract_peptides(self):
        if "Peptide" in self.df.columns:
            raw_peps = self.df["Peptide"].tolist()
        elif "Fixed Peptides" in self.df.columns:
            raw_peps = self.df["Fixed Peptides"].tolist()
        else:
            raw_peps = []

        fixed_peps: list[str] = []
        for pep in raw_peps:
            if pd.isna(pep) or not str(pep).strip():
                continue
            try:
                fixed_peps.append(_schema_normalize_peptide(str(pep)))
            except ValueError:
                fixed = "".join(ch for ch in str(pep) if ch.isalpha()).upper()
                if fixed:
                    fixed_peps.append(fixed)

        alts_with_peps: dict[str, ORFCollection] = {}
        for stop, collection in self.alternatives.items():
            locus_seen: list[str] = []
            for alt in collection:
                prot_seq = alt.proteinSequence if alt.proteinSequence is not None else (alt.seq or "")
                for pep in fixed_peps:
                    if pep in prot_seq:
                        if pep not in alt.MSPeptides:
                            alt.MSPeptides.append(pep)
                        if pep not in locus_seen:
                            locus_seen.append(pep)
                alts_with_peps.setdefault(stop, ORFCollection()).add_orf(alt)
            self.locus_peptides[stop] = locus_seen
        return alts_with_peps

    def sort_by_peptides(self):
        """Re-scan locus peptides on every candidate (including extensions) and sort by peptide support."""
        pep_sorted = {}
        for stop, collection in self.alternatives.items():
            locus_peps = self.locus_peptides.get(stop, [])
            orfs = []
            for alt in collection:
                if alt.proteinSequence is None and alt.seq:
                    if set(str(alt.seq)).issubset(_DNA_ALPHABET) and len(str(alt.seq)) >= 3:
                        alt.proteinSequence = Translator(str(alt.seq).upper()).translate()
                    else:
                        alt.proteinSequence = str(alt.seq)
                prot_seq = alt.proteinSequence if alt.proteinSequence is not None else ""
                # Ensure candidate has its own list and includes all matching locus peptides (BUG-09D)
                alt.MSPeptides = list(alt.MSPeptides)
                for pep in locus_peps:
                    if pep in prot_seq and pep not in alt.MSPeptides:
                        alt.MSPeptides.append(pep)
                alt.filter_peptides()
                orfs.append(alt)
            orfs.sort(key=lambda o: -len(o.MSPeptides))
            col = ORFCollection()
            col.add_orfs(orfs)
            pep_sorted[stop] = col
        self.alternatives = pep_sorted
        return pep_sorted

    def get_priorities(self):
        """Return top-ranked ORF name per locus."""
        priorities = []
        for stop in self.alternatives:
            for orf in self.alternatives[stop]:
                priorities.append(orf.name)
                break
        return priorities
