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


import dataclasses
import pathlib
import re

import pandas as pd
from Bio import SeqIO

from ...schema import (
    ORFCatalog,
    ORFRecord,
    PeptideHit,
    compute_genome_stop_coord,
    normalize_peptide,
    normalize_strand,
)
from . import ORF, ORFCollection
from ..conversion import Translator
from ..locus import StringTieGFF, parse_transcript_orf_id, project_transcript_to_genome
from ..transcriptomics import TranscriptExtractor
from .start_priority import (
    DUAL_START_POLICIES,
    PROVISIONAL_DUAL_START_POLICY,
    PROVISIONAL_START_PRIORITY,
    RBS_THRESHOLD,
    START_PRIORITY_POLICIES,
    AdmissibilityResult,
    DualStartPolicy,
    LocusSelection,
    StartPriorityPolicy,
    aa_idx_to_5prime_genome_coord,
    all_aa_occurrences,
    evidence_rank_key,
    partition_admissible_candidates,
    rank_candidates,
    resolve_init_tier,
    select_locus_proteoforms,
    start_priority_sort_key,
    summarize_selections,
    write_conflict_diagnostics,
)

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
        start_priority: StartPriorityPolicy = PROVISIONAL_START_PRIORITY,
        dual_start_policy: DualStartPolicy = PROVISIONAL_DUAL_START_POLICY,
    ):
        """Identify, extend, and rank alternative start codons sharing a stop codon."""
        if start_priority not in START_PRIORITY_POLICIES:
            raise ValueError(f"Unsupported start_priority {start_priority!r}")
        if dual_start_policy not in DUAL_START_POLICIES:
            raise ValueError(f"Unsupported dual_start_policy {dual_start_policy!r}")

        self.subset = subset
        self.testing = testing
        self.starts = [str(c).upper() for c in (starts if starts is not None else _DEFAULT_STARTS)]
        self.stops = [str(c).upper() for c in (stops if stops is not None else _DEFAULT_STOPS)]
        self.start_priority: StartPriorityPolicy = start_priority
        self.dual_start_policy: DualStartPolicy = dual_start_policy
        self.tORFs = self.__check_transcriptome(transcriptome_gff, assembly)
        self.maxsize = int(maxsize) if maxsize is not None else 300
        self.proteome_seqs = self._load_proteome_seqs(proteome)
        self.catalog_path = pathlib.Path(catalog_path) if catalog_path is not None else None
        self.catalog_index = (
            ORFCatalog(self.catalog_path).read_index()
            if (self.catalog_path is not None and self.catalog_path.is_file())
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
        self._row_locus_keys: list[str] = []
        self.locus_peptides: dict[str, list[str]] = {}
        self.locus_peptide_hits: dict[str, list[PeptideHit]] = {}
        self.locus_selections: list[LocusSelection] = []
        self.quarantined_loci: dict[str, LocusSelection] = {}
        self.extended_selected_records: list[ORFRecord] = []
        self.summary_record = None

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
            if rec.tx_start is not None and rec.tx_end is not None:
                return int(rec.tx_start), int(rec.tx_end)
        _, start, end = parse_transcript_orf_id(clean)
        if start is not None and end is not None:
            return int(start), int(end)
        raise ValueError(f"Unable to parse transcript coordinates from {entry!r}")

    def __fetch_orfs(self):
        """Group initial ORFs by canonical locus key: (contig, strand, stop) or (transcript, stop)."""
        alt_check: dict[str, set[int]] = {}
        alternatives: dict[str, ORFCollection] = {}
        self._row_locus_keys = []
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
            self._row_locus_keys.append(identifier)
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

    def _ensure_protein_seq(self, alt: ORF) -> str:
        if alt.proteinSequence is not None and not pd.isna(alt.proteinSequence) and str(alt.proteinSequence).strip():
            return str(alt.proteinSequence)
        if alt.seq:
            seq_str = str(alt.seq)
            if set(seq_str).issubset(_DNA_ALPHABET) and len(seq_str) >= 3:
                alt.proteinSequence = Translator(seq_str.upper()).translate()
            else:
                alt.proteinSequence = seq_str
            return str(alt.proteinSequence)
        return ""

    def _orf_to_record(self, alt: ORF) -> ORFRecord:
        aa_seq = self._ensure_protein_seq(alt)
        lo = min(int(alt.start), int(alt.end))
        hi = max(int(alt.start), int(alt.end))
        length_nt = hi - lo + 1
        start_codon = str(alt.start_codon or "ATG").upper()
        parent_id = getattr(alt, "parent_orf_id", None)

        if self.subset == "Transcriptome":
            tx_name = getattr(alt, "transcriptName", None)
            tx_rec = self.tORFs.get(tx_name) if (self.tORFs and tx_name) else None
            if tx_rec is not None:
                g_start, g_end = project_transcript_to_genome(
                    tx_start=tx_rec.start,
                    tx_end=tx_rec.end,
                    tx_strand=tx_rec.strand,
                    orf_start=lo,
                    orf_end=hi,
                )
                strand = normalize_strand(tx_rec.strand)
                contig = str(getattr(tx_rec, "chromosome", None) or tx_name)
            else:
                g_start, g_end = lo, hi
                strand = "+"
                contig = str(alt.chromosome or tx_name or "transcriptome")
            return ORFRecord(
                orf_id=str(alt.name),
                source_db="transcriptome",
                contig=contig,
                strand=strand,
                genome_start=g_start,
                genome_end=g_end,
                genome_stop_coord=compute_genome_stop_coord(g_start, g_end, strand),
                length_nt=length_nt,
                start_codon=start_codon,
                aa_seq=aa_seq,
                transcript_id=tx_name,
                tx_start=lo,
                tx_end=hi,
                tx_stop_coord=hi + 1,
                is_extended=parent_id is not None,
                parent_orf_id=parent_id,
                exceeds_maxsize=length_nt > self.maxsize,
            )

        strand = normalize_strand(alt.strand or "+")
        contig = self._resolve_contig_id(alt) or "genome"
        return ORFRecord(
            orf_id=str(alt.name),
            source_db="genome",
            contig=contig,
            strand=strand,
            genome_start=lo,
            genome_end=hi,
            genome_stop_coord=compute_genome_stop_coord(lo, hi, strand),
            length_nt=length_nt,
            start_codon=start_codon,
            aa_seq=aa_seq,
            is_extended=parent_id is not None,
            parent_orf_id=parent_id,
            exceeds_maxsize=length_nt > self.maxsize,
        )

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
                    0 if str(o.start_codon or "").upper() == "ATG" else 1,
                    -(abs(int(o.end) - int(o.start)) + 1),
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
                sequence = self.__check_subset(alt)
                transcript = self.__check_transcript(alt)
                if alt.strand == 'forward':
                    cand_start = int(alt.start) - 3
                    while cand_start >= 1:
                        codon = sequence[cand_start - 1: cand_start + 2].upper()
                        if len(codon) < 3 or codon in stops:
                            break
                        orf_len_nt = int(alt.end) - cand_start + 1
                        if orf_len_nt > self.maxsize:
                            break
                        if codon in starts:
                            ext_dna = sequence[cand_start - 1: int(alt.end)].upper()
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
                    contig_seq = self._resolve_genome_seq(alt)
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

    def sort_by_shine(self, policy: StartPriorityPolicy | None = None):
        """Rank candidates in each locus via Contract 3 Step B (BUG-09A1, BUG-09B, BUG-09C).

        Noise freeEnergy (>= -3.4535) or None never overrides ATG or length under any policy,
        and collection cardinality is strictly preserved (no duplicates).
        """
        active_policy = policy if policy is not None else self.start_priority
        alternatives = {}
        for stop, collection in self.alternatives.items():
            orfs = list(collection)
            orfs.sort(
                key=lambda o: start_priority_sort_key(
                    start_codon=o.start_codon,
                    length_nt=abs(int(o.end) - int(o.start)) + 1,
                    free_energy=o.freeEnergy,
                    orf_id=str(o.name),
                    policy=active_policy,
                )
            )
            col = ORFCollection()
            col.add_orfs(orfs)
            if orfs:
                col.set_priority(orfs[0])
            alternatives[stop] = col
        self.alternatives = alternatives
        return alternatives

    def __extract_peptides(self):
        pep_col = "Peptide" if "Peptide" in self.df.columns else (
            "Fixed Peptides" if "Fixed Peptides" in self.df.columns else None
        )
        qval_col = next(
            (c for c in ("q-value", "PepQValue", "QValue") if c in self.df.columns),
            None,
        )
        prob_col = next(
            (c for c in ("posterior_error_prob", "PEP") if c in self.df.columns),
            None,
        )

        # Group PSM evidence strictly by row's canonical locus identifier
        per_locus_raw: dict[str, dict[str, tuple[list[str], list[float], list[float]]]] = {}
        pep_to_loci: dict[str, set[str]] = {}
        if pep_col is not None:
            raw_list = self.df[pep_col].tolist()
            qval_list = self.df[qval_col].tolist() if qval_col is not None else [1.0] * len(raw_list)
            prob_list = self.df[prob_col].tolist() if prob_col is not None else [1.0] * len(raw_list)
            for row_idx, raw in enumerate(raw_list):
                if row_idx >= len(self._row_locus_keys):
                    break
                if pd.isna(raw) or not str(raw).strip():
                    continue
                raw_str = str(raw).strip()
                try:
                    unmod = normalize_peptide(raw_str)
                except ValueError:
                    unmod = "".join(ch for ch in raw_str if ch.isalpha()).upper()
                    if not unmod:
                        continue
                loc_key = self._row_locus_keys[row_idx]
                bucket = per_locus_raw.setdefault(loc_key, {}).setdefault(unmod, ([], [], []))
                bucket[0].append(raw_str)
                bucket[1].append(qval_list[row_idx])
                bucket[2].append(prob_list[row_idx])
                pep_to_loci.setdefault(unmod, set()).add(loc_key)

        alts_with_peps: dict[str, ORFCollection] = {}
        for stop, collection in self.alternatives.items():
            hits: list[PeptideHit] = []
            unmod_list: list[str] = []
            for unmod, (raws, qvals, probs) in per_locus_raw.get(stop, {}).items():
                is_unique = len(pep_to_loci.get(unmod, ())) == 1
                hits.append(
                    PeptideHit.from_psms(
                        raw_peptides=raws,
                        qvalues=qvals,
                        peps=probs,
                        is_locus_unique=is_unique,
                    )
                )
                unmod_list.append(unmod)
            self.locus_peptide_hits[stop] = hits
            self.locus_peptides[stop] = unmod_list

            col = ORFCollection()
            for alt in collection:
                prot_seq = self._ensure_protein_seq(alt)
                alt.MSPeptides = [pep for pep in unmod_list if pep in prot_seq]
                col.add_orf(alt)
            alts_with_peps[stop] = col
        return alts_with_peps

    def select_start_codons(
        self,
        start_priority: StartPriorityPolicy | None = None,
        dual_start_policy: DualStartPolicy | None = None,
        diagnostics_dir: str | pathlib.Path | None = None,
        persist_extended_to_catalog: bool = True,
    ) -> list[LocusSelection]:
        """Run Contract 3 Step A (BUG-09A2 core ACTIVE BY DEFAULT) + Step B (METH-09 policy).

        Reorders each surviving locus so Step A admissible candidates rank first according to
        ``start_priority``, attaches canonical ``priority_record`` / ``emitted_records`` and
        ``unmatched_peptides`` on each ``ORFCollection``, upserts extended selected records
        into ``ORFCatalog`` when ``catalog_path`` is set, quarantines zero-match loci out of
        ``self.alternatives``, and optionally writes conflict/quarantine TSVs into ``diagnostics_dir``.
        """
        active_priority = start_priority if start_priority is not None else self.start_priority
        active_dual = dual_start_policy if dual_start_policy is not None else self.dual_start_policy

        selections: list[LocusSelection] = []
        updated_alternatives: dict[str, ORFCollection] = {}
        extended_selected: list[ORFRecord] = []
        self.quarantined_loci = {}

        for stop, collection in self.alternatives.items():
            orfs = list(collection)
            if not orfs:
                continue

            # Re-scan locus peptides onto every candidate (including extended ORFs, BUG-09D)
            locus_peps = self.locus_peptides.get(stop, [])
            for alt in orfs:
                prot_seq = self._ensure_protein_seq(alt)
                alt.MSPeptides = list(alt.MSPeptides)
                for pep in locus_peps:
                    if pep in prot_seq and pep not in alt.MSPeptides:
                        alt.MSPeptides.append(pep)
                alt.filter_peptides()

            records = [self._orf_to_record(alt) for alt in orfs]
            orf_by_id = {str(alt.name): alt for alt in orfs}
            fe_map = {str(alt.name): alt.freeEnergy for alt in orfs}
            locus_hits = self.locus_peptide_hits.get(stop, [])

            if not locus_hits:
                # Fallback when a synthetic caller populated alternatives directly without results_02 peptides
                ranked_recs = rank_candidates(records, free_energies=fe_map, policy=active_priority)
                ordered_orfs = [orf_by_id[r.orf_id] for r in ranked_recs]
                col = ORFCollection()
                col.add_orfs(ordered_orfs)
                col.set_priority(ordered_orfs[0])
                col.emitted_priorities = [ordered_orfs[0]]
                col.priority_record = ranked_recs[0]
                col.emitted_records = [ranked_recs[0]]
                col.unmatched_peptides = set()
                col.dual_start_conflict = False
                col.peptide_admissibility_conflict = False
                if ranked_recs[0].is_extended:
                    extended_selected.append(ranked_recs[0])
                updated_alternatives[stop] = col
                continue

            sel = select_locus_proteoforms(
                locus_key=stop,
                candidates=records,
                locus_peptides=locus_hits,
                free_energies=fe_map,
                start_priority=active_priority,
                dual_start_policy=active_dual,
            )
            selections.append(sel)

            if sel.result.quarantined or sel.primary is None:
                self.quarantined_loci[stop] = sel
                continue

            # Place Step A+B emitted/admissible candidates first; retain remaining locus members
            # so ExtendedInformation still maps all pre-extension PSMs onto the selected priority ORF(s).
            ranked_admissible = rank_candidates(
                sel.result.admissible, free_energies=fe_map, policy=active_priority
            )
            ordered_ids: list[str] = []
            seen_ids: set[str] = set()
            for rec in list(sel.emitted) + ranked_admissible + records:
                if rec.orf_id not in seen_ids:
                    seen_ids.add(rec.orf_id)
                    ordered_ids.append(rec.orf_id)
            ordered_orfs = [orf_by_id[oid] for oid in ordered_ids]

            stamped_emitted = [
                dataclasses.replace(
                    rec,
                    dual_start_conflict=bool(sel.result.dual_conflict),
                    peptide_admissibility_conflict=bool(sel.result.adm_conflict),
                )
                for rec in sel.emitted
            ]
            col = ORFCollection()
            col.add_orfs(ordered_orfs)
            col.set_priority(orf_by_id[sel.primary.orf_id])
            col.emitted_priorities = [orf_by_id[rec.orf_id] for rec in stamped_emitted]
            col.priority_record = stamped_emitted[0]
            col.emitted_records = stamped_emitted
            col.unmatched_peptides = {p.peptide_unmod for p in sel.result.unmatched}
            col.dual_start_conflict = sel.result.dual_conflict
            col.peptide_admissibility_conflict = sel.result.adm_conflict
            for rec in stamped_emitted:
                if rec.is_extended:
                    extended_selected.append(rec)
            updated_alternatives[stop] = col

        self.alternatives = updated_alternatives
        self.locus_selections = selections
        self.extended_selected_records = extended_selected
        self.summary_record = summarize_selections(self.subset.lower(), selections)

        if persist_extended_to_catalog and self.catalog_path is not None and extended_selected:
            ORFCatalog(self.catalog_path).upsert_records(
                extended_selected, source_db=self.subset.lower()
            )
            for rec in extended_selected:
                self.catalog_index[rec.orf_id] = rec

        if diagnostics_dir is not None:
            write_conflict_diagnostics(diagnostics_dir, selections)

        return selections

    def sort_by_peptides(self):
        """Re-scan locus peptides and apply Contract 3 Step A + Step B selection (BUG-09A2 active by default)."""
        self.select_start_codons()
        return self.alternatives

    def get_priorities(self):
        """Return top-ranked priority ORF name per locus."""
        priorities = []
        for stop, collection in self.alternatives.items():
            if collection.priority is not None:
                priorities.append(collection.priority.name)
                continue
            for orf in collection:
                priorities.append(orf.name)
                break
        return priorities
