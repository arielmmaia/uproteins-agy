# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for database generation, multi-contig, IUPAC DNA, SQLite reruns, SequenceFinder, and orflib.

Tickets covered: BUG-15, BUG-16B, BUG-16C, BUG-17, BUG-21C, BUG-23.
"""

from __future__ import annotations

import inspect
import pathlib

import pytest

from src.database import database_generator as dg
from src.database.database import Database as DBDriver
from src.sequtils.frame_translation import FrameTranslator
from src.sequtils.orflib import ORF, ORFCollection
from src.sequtils.postsearch.subsets import SequenceFinder
from tests.fixtures.synthetic import SyntheticWorkspace


@pytest.mark.unit
def test_multi_contig_and_multi_rrna(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-15: Genome database translation must retain contig IDs (entry='full'),
    and downstream AltCodons/SDInspection must resolve per-contig sequences and all rRNA records."""
    from argparse import Namespace

    from src.schema import ORFCatalog
    from src.upstream.rbs import SDInspection

    monkeypatch.chdir(tmp_path)
    genome_fa = tmp_path / "multi.fa"
    genome_fa.write_text(
        ">chr1\n" + "C" * 25 + "ATG" + "AAA" * 10 + "TAA\n"
        ">plasmidA\n" + "G" * 25 + "ATG" + "CCC" * 10 + "TAA\n"
    )
    rrna_fa = tmp_path / "multi_rrna.fa"
    rrna_fa.write_text(">16S_a\nAGAAAGGAGGTGATCCAGCCGCACCTTCC\n>16S_b\nTTTTAAAGGAGGTGATCCAGCCGCACCTT\n")

    args = Namespace(
        genome=str(genome_fa),
        transcriptome=False,
        minsize=30,
        maxsize=300,
        starts=["ATG"],
        stops=["TAA", "TAG", "TGA"],
        rrna=str(rrna_fa),
    )
    DBDriver(args).translate()
    orfs_text = (tmp_path / "genome_ORFs.fasta").read_text()
    assert "chr1" in orfs_text and "plasmidA" in orfs_text

    catalog_recs = ORFCatalog(tmp_path / "orf_catalog.sqlite").read_records()
    assert {r.contig for r in catalog_recs} == {"chr1", "plasmidA"}

    # Verify SDInspection loads ALL contigs and ALL rRNAs and picks plasmidA's upstream 'G's (not chr1's 'C's)
    o_plasmid = ORF(name="gORF_plasmidA_2_26-58_forward", start=26, end=58, strand="forward", seq="MPPPPPPPPPP", chromosome="plasmidA")
    sd = SDInspection(args, "genome", "Genome", {"58": ORFCollection().add_orfs([o_plasmid])})
    assert set(sd.genome_seqs.keys()) == {"chr1", "plasmidA"}
    assert set(sd.rRNA_seqs.keys()) == {"16S_a", "16S_b"}
    assert "GGGGGGGGGG" in sd.alternatives["58"].orfs[0].upstream
    assert "[0]" not in inspect.getsource(SDInspection._SDInspection__get_sequences)


@pytest.mark.unit
def test_mark_annotated_headers(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16B: mark_annotated() must tag ID with _ANNO without duplicating the ID token
    and explicitly skip 0-length pseudogene records."""
    monkeypatch.chdir(tmp_path)
    orfs = tmp_path / "genome_ORFs.fasta"
    orfs.write_text(">gORF_1\nMAAAAAAAAK\n")
    db = dg.Database(str(orfs), str(synthetic_workspace.proteome_fasta), "genome")
    db.mark_annotated()
    out = (tmp_path / "annotated.fasta").read_text()
    first_hdr = out.splitlines()[0]
    assert first_hdr == ">P12345_ANNO Some protein description", f"Duplicated header ID: {first_hdr!r}"
    assert "Rv2427A" not in out
    assert db.skipped_empty_anno == 1


@pytest.mark.unit
def test_sqlite_rerun_clean(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-16C: Re-running database generation in the same outdir must replace stale
    SQLite entries rather than silently swallowing UNIQUE errors."""
    from src.sequtils.database import DatabaseGenerator
    from src.sequtils.frame_translation import GenomeTranslator

    monkeypatch.chdir(tmp_path)
    fa1 = tmp_path / "g1.fa"
    fa1.write_text(">chr1\n" + "ATG" + "AAA" * 10 + "TAA\n")
    orfs1 = GenomeTranslator(sequence=str(fa1), form="fasta", minsize=30, maxsize=300).parse_frames(
        starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full"
    )
    DatabaseGenerator(name="genome", db_type="sql").add_orfs(orfs1).to_fasta("out.fa", identifier="g")

    fa2 = tmp_path / "g2.fa"
    fa2.write_text(">chr1\n" + "ATG" + "CCC" * 10 + "TAA\n")
    orfs2 = GenomeTranslator(sequence=str(fa2), form="fasta", minsize=30, maxsize=300).parse_frames(
        starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full"
    )
    DatabaseGenerator(name="genome", db_type="sql").add_orfs(orfs2).to_fasta("out.fa", identifier="g")

    text = (tmp_path / "out.fa").read_text()
    assert "MPPPPPPPPPP" in text and "MKKKKKKKKKK" not in text, f"Stale ORFs exported on rerun:\n{text}"


@pytest.mark.unit
def test_iupac_and_lowercase_dna(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path):
    """BUG-17 + METH-07: 6-frame translation must handle lowercase DNA, IUPAC 'N' bases,
    seqtype='cds', selectable NCBI genetic codes (Table 4 TGA=Trp), and --circular origin-spanning ORFs."""
    from src.sequtils.conversion.translate import Translator
    from src.sequtils.frame_translation import GenomeTranslator

    ft = FrameTranslator(
        str(synthetic_workspace.ambiguous_fasta),
        starts=["ATG"], stops=["TAA", "TAG", "TGA"], minsize=9, maxsize=300,
    )
    ft.six_frame_translation()
    assert isinstance(ft.orfs, dict)
    orfs_found = ft.orfs["contig_ambig"]
    assert any("X" in str(o.seq) for o in orfs_found), "Expected IUPAC 'NNN' codon to translate to 'X'"

    # seqtype='cds' must not crash when protein is None
    cds_only = GenomeTranslator(
        sequence=str(synthetic_workspace.ambiguous_fasta), form="fasta", minsize=9, maxsize=300
    ).parse_frames(starts=["ATG"], stops=["TAA", "TAG", "TGA"], seqtype="cds")
    assert len(cds_only) >= 1 and all(o.cds is not None for o in cds_only)

    # METH-07: NCBI Table 4 (Mycoplasma) translates internal TGA as Trp ('W')
    assert Translator("ATGAAATGAAAATAA", table=4).translate() == "MKWK*"
    myco_fa = tmp_path / "myco.fa"
    myco_fa.write_text(">myco1\nATGAAATGAAAATAA\n")
    myco_orfs = GenomeTranslator(
        sequence=str(myco_fa), form="fasta", minsize=9, maxsize=300, table=4
    ).parse_frames(starts=["ATG"], stops=["TAA", "TAG", "TGA"], seqtype="aa")
    assert any(o.seq == "MKWK" for o in myco_orfs), f"Table 4 failed TGA->W: {[o.seq for o in myco_orfs]}"

    # METH-07: --circular detects origin-spanning ORFs on forward strand with doubled-circle 1-based coords
    circ_fa = tmp_path / "circ.fa"
    # Total L = 45 nt: pos 37..45 is 'ATGAAAAAA' + pos 1..9 is 'CCCGGGTAA' -> origin-spanning 'MKKPG' (15 nt CDS)
    fwd_circ_seq = "CCCGGGTAA" + "TTT" * 9 + "ATGAAAAAA"
    assert len(fwd_circ_seq) == 45
    circ_fa.write_text(f">plasmid_circ\n{fwd_circ_seq}\n")
    linear_orfs = GenomeTranslator(
        sequence=str(circ_fa), form="fasta", minsize=12, maxsize=300, circular=False
    ).parse_frames(starts=["ATG"], stops=["TAA"], seqtype="aa")
    circ_orfs = GenomeTranslator(
        sequence=str(circ_fa), form="fasta", minsize=12, maxsize=300, circular=True
    ).parse_frames(starts=["ATG"], stops=["TAA"], seqtype="aa")
    assert not any(o.seq == "MKKPG" for o in linear_orfs)
    fwd_hits = [o for o in circ_orfs if o.seq == "MKKPG" and o.strand == "forward"]
    assert len(fwd_hits) == 1
    assert (fwd_hits[0].start, fwd_hits[0].end) == (37, 51)
    assert (fwd_circ_seq + fwd_circ_seq)[fwd_hits[0].start - 1 : fwd_hits[0].end] == "ATGAAAAAACCCGGG"


@pytest.mark.unit
def test_circular_reverse_strand_origin_spanning_coordinates(tmp_path: pathlib.Path):
    """METH-07 follow-up: reverse-strand circular origin-spanning ORFs must follow the doubled-circle
    1-based convention (1 <= end <= L < start <= 2L, start > end) with exact modulo-L boundaries."""
    from src.database.database import _orfs_to_records
    from src.sequtils.conversion import StrandConverter
    from src.sequtils.frame_translation import GenomeTranslator

    # L = 45 nt circular plasmid whose reverse complement spans the origin:
    # Reverse CDS (5'->3'): genomic 9..1 ('ATGAAAAAA') + genomic 45..40 ('CCCGGG'), stop 'TAA' at 39..37.
    # On '+' strand:
    #   pos 1..9   = revcomp('ATGAAAAAA') = 'TTTTTTCAT'
    #   pos 10..36 = 'G' * 27 (no stops/starts interfering)
    #   pos 37..39 = revcomp('TAA')       = 'TTA'
    #   pos 40..45 = revcomp('CCCGGG')    = 'CCCGGG'
    rev_circ_seq = "TTTTTTCAT" + "G" * 27 + "TTA" + "CCCGGG"
    L = len(rev_circ_seq)
    assert L == 45

    fa = tmp_path / "rev_circ.fa"
    fa.write_text(f">plasmid_rev\n{rev_circ_seq}\n")

    linear = GenomeTranslator(
        sequence=str(fa), form="fasta", minsize=12, maxsize=300, circular=False
    ).parse_frames(starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full")
    assert not any(o.seq == "MKKPG" for o in linear)

    circular = GenomeTranslator(
        sequence=str(fa), form="fasta", minsize=12, maxsize=300, circular=True
    ).parse_frames(starts=["ATG"], stops=["TAA"], seqtype="aa", entry="full")
    rev_hits = [o for o in circular if o.seq == "MKKPG" and o.strand == "reverse"]
    assert len(rev_hits) == 1
    hit = rev_hits[0]

    # Doubled-circle reverse convention: start > end, 1 <= end <= L < start <= 2L
    assert hit.start == 54 and hit.end == 40
    assert hit.start > hit.end
    assert 1 <= hit.end <= L < hit.start <= 2 * L
    assert hit.start - hit.end + 1 == 15

    # Wrapping back to [1..L] recovers exact genomic 5' start (9) and 3' end (40)
    assert ((hit.start - 1) % L) + 1 == 9
    assert ((hit.end - 1) % L) + 1 == 40

    # Extracting from doubled sequence and reverse-complementing yields the exact CDS
    doubled = rev_circ_seq + rev_circ_seq
    extracted_plus = doubled[hit.end - 1 : hit.start]
    extracted_cds = StrandConverter([extracted_plus]).complement().reverse()[0]
    assert extracted_cds == "ATGAAAAAACCCGGG"

    # Contract 1 ORFRecord round-trip validates cleanly with positive stop coord 39 (mod 45 == 39)
    recs = _orfs_to_records([hit], "genome", "g")
    assert len(recs) == 1
    rec = recs[0]
    assert rec.strand == "-"
    assert (rec.genome_start, rec.genome_end, rec.genome_stop_coord) == (40, 54, 39)
    assert rec.length_nt == 15
    assert ((rec.genome_stop_coord - 1) % L) + 1 == 39



@pytest.mark.unit
def test_sequence_finder_exact(tmp_path: pathlib.Path):
    """BUG-21C: SequenceFinder must filter by _ANNO/_CONTAM/decoy_ (not lcl|/sp|),
    work without '(pre' annotations, and never comma-join multiple ORF sequences."""
    src_code = inspect.getsource(SequenceFinder)
    assert "lcl|" not in src_code and "sp|" not in src_code
    assert ".str.contains(" not in src_code

    fa = tmp_path / "db.fasta"
    fa.write_text(
        ">gORF_1\nMPEPTIDEK\n"
        ">gORF_2\nMPEPTIDEKAAA\n"
        ">P12345_ANNO\nMGGGGGK\n"
        ">contaminant_TRYP_CONTAM\nMTRYPAAA\n"
    )
    linked = tmp_path / "linked.tsv"
    linked.write_text(
        "SpecFile\tSpecID\tScanNum\tPeptide\tProtein\n"
        "r1.mzML\ts1\t1\tMPEPTIDEK\tgORF_1(pre=R,post=G);gORF_2\n"
        "r1.mzML\ts2\t2\tMGGGGGK\tP12345_ANNO(pre=R,post=G)\n"
        "r1.mzML\ts3\t3\tMTRYPAAA\tcontaminant_TRYP_CONTAM(pre=R,post=G)\n"
    )
    sf = SequenceFinder(str(linked), str(fa)).df_proteins()
    assert len(sf.df) == 2, f"Expected 2 exploded paralog rows, got {len(sf.df)}"
    assert list(sf.df["Protein"]) == ["gORF_1", "gORF_2"]
    assert list(sf.df["ORF Sequence"]) == ["MPEPTIDEK", "MPEPTIDEKAAA"]
    assert all("," not in seq for seq in sf.df["ORF Sequence"])


@pytest.mark.unit
def test_orflib_edge_cases(tmp_path: pathlib.Path):
    """BUG-23: ORF(end=None) must not crash __init__, empty ORFCollection must iterate cleanly,
    read_fasta() must work, and find_ms_peptides() must ignore missing peptides (find() == -1)."""
    o = ORF(name="fasta_only", seq="MPEPTIDEK")
    assert o.seq == "MPEPTIDEK"
    assert o.closestToStart is None
    empty = ORFCollection()
    assert list(empty) == []

    fa = tmp_path / "orfs.fasta"
    fa.write_text(">o1\nMPEPTIDEK\n")
    coll = ORFCollection().read_fasta(str(fa))
    assert len(coll) == 1 and next(iter(coll)).seq == "MPEPTIDEK"

    o_coord = ORF(name="g1", seq="MPEPTIDEK", start=100, end=127, strand="forward")
    o_coord.MSPeptides = ["NOTPRESENT", "TIDE"]
    # 'TIDE' starts at AA idx 4 -> 100 + 4*3 = 112; missing 'NOTPRESENT' must NOT produce 100 - 3 = 97!
    assert o_coord.find_ms_peptides() == 112
