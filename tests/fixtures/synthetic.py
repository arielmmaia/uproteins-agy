# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Deterministic, pure-Python synthetic fixture builders for Tier 1 tests.

These builders allow `pytest tests/unit/` to run on any fresh checkout without
downloading the gitignored historical Mycobacterium tuberculosis fixtures or
installing external bioinformatics binaries (HISAT2, StringTie, MS-GF+,
Percolator, free2bind).
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Synthetic DNA / Protein Sequences
# ---------------------------------------------------------------------------

# 1-based positions 1..36 on contig1:
#   Forward leaderless ORF at 1..33 (ATG + 10*AAA -> MKKKKKKKKKK, stop TAA at 34..36)
#   Upstream + nested GTG -> ATG example on contig1 starting at pos 100
CONTIG1_SEQ = (
    "ATG" + "AAA" * 10 + "TAA"                        # 1..36: leaderless + ORF (1..33, stop 34..36)
    + "CCCC"                                           # 37..40: spacer
    + "GGGAGG" + "TTTTTT"                              # 41..52: strong SD motif upstream of pos 55
    + "CC"                                             # 53..54
    + "ATG" + "GCT" * 4 + "GTG" + "CTG" * 8 + "TAG"   # 55..99: ATG (55..96) & nested GTG (70..96), stop 97..99
    + "CCC" * 20                                       # 100..159: spacer
    + "TTATTT" + "CCC" * 10 + "CAT"                    # 160..198: reverse-strand ORF (revcomp starts ATG, stop TAA)
    + "GGG" * 15                                       # 199..243: trailing bases with NO in-frame stop on reverse strand
)

# Plasmid (contig 2) with a distinct reverse-strand ORF + forward ORF
PLASMID1_SEQ = (
    "TTTT"
    + "ATG" + "CCG" * 10 + "TGA"                       # 5..37: MPPPPPPPPPP (forward, stop 38..40)
    + "AAAA" * 10
    + "TTA" + "CGG" * 10 + "CAT"                       # reverse ORF: MAAAAAAAAAA
    + "CCCC"
)

# Sequence containing IUPAC ambiguity 'N' and lowercase bases (BUG-17)
AMBIGUOUS_DNA_SEQ = "atgAAANNNcccTTTtaa"

# Standard bacterial 16S rRNA 3' tails (2 records to test multi-record rRNA FASTA)
RRNA_FASTA = (
    ">16S_rRNA_copy1\n"
    "AGAGTTTGATCCTGGCTCAGGATGAACGCTGGCGGCGTGCTTAACACATGCAAGTCGAACGGAAAGGTCTCTTCGGAGAT"
    "ACTCGAGTGGCGAACGGGTGAGTAACACGTGGGTAATCTGCCCTGCACTTCGGGATAAGCCTGGGAAACTGGGTCTAATA"
    "GTGAAGTCGTAACAAGGTAGCCGTACCGGAAGGTGCGGCTGGATCACCTCCTTT\n"
    ">16S_rRNA_copy2\n"
    "AGAGTTTGATCCTGGCTCAGGATGAACGCTGGCGGCGTGCTTAACACATGCAAGTCGAACGGAAAGGTCTCTTCGGAGAT"
    "GTGAAGTCGTAACAAGGTAGCCGTACCGGAAGGTGCGGCTGGATCACCTCCTTT\n"
)

# Reference proteome with descriptions, exact/I-L match traps, and 0-length pseudogene
PROTEOME_FASTA = (
    ">P12345 Some protein description\n"
    "MPEPTIDEKDRRPLR\n"
    ">Rv0283|eccB3|ESX_conserved\n"
    "MTTAGLALHKKK\n"
    ">Rv2427A|oxyR'|EmptyPseudogene\n"
    "\n"
)

# StringTie-style assembled GTF matching real Mtb Rv2535c (-) and Rv2975a (+) coordinate examples
# plus multi-isoform uproteins.1.1 / uproteins.1.2 and an unstranded '.' transcript
SYNTHETIC_STRINGTIE_GTF = (
    "# stringtie -G mtb.gtf\n"
    "# StringTie version 2.1.4\n"
    'NC_000962.3\tRefSeq\ttranscript\t2859300\t2860418\t.\t-\t.\tgene_id "gene-Rv2535c"; transcript_id "gene-Rv2535c"; ref_gene_id "gene-Rv2535c";\n'
    'NC_000962.3\tRefSeq\texon\t2859300\t2860418\t.\t-\t.\tgene_id "gene-Rv2535c"; transcript_id "gene-Rv2535c"; exon_number "1";\n'
    'NC_000962.3\tRefSeq\ttranscript\t3331854\t3332048\t.\t+\t.\tgene_id "gene-Rv2975a"; transcript_id "gene-Rv2975a"; ref_gene_id "gene-Rv2975a";\n'
    'NC_000962.3\tRefSeq\texon\t3331854\t3332048\t.\t+\t.\tgene_id "gene-Rv2975a"; transcript_id "gene-Rv2975a"; exon_number "1";\n'
    'NC_000962.3\tStringTie\ttranscript\t1000\t1200\t1000\t+\t.\tgene_id "uproteins.1"; transcript_id "uproteins.1.1";\n'
    'NC_000962.3\tStringTie\texon\t1000\t1200\t1000\t+\t.\tgene_id "uproteins.1"; transcript_id "uproteins.1.1"; exon_number "1";\n'
    'NC_000962.3\tStringTie\ttranscript\t1000\t1350\t1000\t+\t.\tgene_id "uproteins.1"; transcript_id "uproteins.1.2";\n'
    'NC_000962.3\tStringTie\texon\t1000\t1350\t1000\t+\t.\tgene_id "uproteins.1"; transcript_id "uproteins.1.2"; exon_number "1";\n'
    'NC_000962.3\tStringTie\ttranscript\t2000\t2200\t1000\t.\t.\tgene_id "uproteins.2"; transcript_id "uproteins.2.1";\n'
    'NC_000962.3\tStringTie\texon\t2000\t2200\t1000\t.\t.\tgene_id "uproteins.2"; transcript_id "uproteins.2.1"; exon_number "1";\n'
)

# RefSeq-style GFF3 matching real Mtb test_gff.gff attribute layout (reproduces D:887092 bug)
SYNTHETIC_REFSEQ_GFF = (
    "##gff-version 3\n"
    "#!gff-spec-version 1.21\n"
    "NC_000962.3\tRefSeq\tregion\t1\t4411532\t.\t+\t.\tID=NC_000962.3:1..4411532;Dbxref=taxon:83332\n"
    "NC_000962.3\tRefSeq\tgene\t2052\t3260\t.\t+\t.\tID=gene-Rv0002;Dbxref=GeneID:887092;Name=dnaN;locus_tag=Rv0002\n"
    "NC_000962.3\tRefSeq\tCDS\t2052\t3260\t.\t+\t0\tID=cds-NP_214516.1;Parent=gene-Rv0002;Dbxref=Genbank:NP_214516.1,GeneID:887092;Name=NP_214516.1;locus_tag=Rv0002\n"
)

SYNTHETIC_TRANSCRIPTS_FASTA = (
    ">uproteins.1.1\n"
    "ATGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAATAAGGG\n"
    ">uproteins.1.2\n"
    "ATGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGTAAccc\n"
    ">gene-Rv2975a\n"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAATGCCCCCCTAA\n"
)


@dataclass
class SyntheticWorkspace:
    root: pathlib.Path
    genome_fasta: pathlib.Path
    multi_contig_fasta: pathlib.Path
    ambiguous_fasta: pathlib.Path
    proteome_fasta: pathlib.Path
    rrna_fasta: pathlib.Path
    assembled_gtf: pathlib.Path
    refseq_gff: pathlib.Path
    transcripts_fasta: pathlib.Path
    mzml_dir: pathlib.Path


def build_synthetic_workspace(base_dir: pathlib.Path) -> SyntheticWorkspace:
    """Write a complete, minimal synthetic dataset into ``base_dir``."""
    base_dir.mkdir(parents=True, exist_ok=True)

    genome_fasta = base_dir / "genome.fasta"
    genome_fasta.write_text(f">contig1\n{CONTIG1_SEQ}\n")

    multi_contig_fasta = base_dir / "multi_contig.fasta"
    multi_contig_fasta.write_text(f">contig1\n{CONTIG1_SEQ}\n>plasmid1\n{PLASMID1_SEQ}\n")

    ambiguous_fasta = base_dir / "ambiguous.fasta"
    ambiguous_fasta.write_text(f">contig_ambig\n{AMBIGUOUS_DNA_SEQ}\n")

    proteome_fasta = base_dir / "proteome.fasta"
    proteome_fasta.write_text(PROTEOME_FASTA)

    rrna_fasta = base_dir / "rrna.fna"
    rrna_fasta.write_text(RRNA_FASTA)

    assembled_gtf = base_dir / "assembled.gtf"
    assembled_gtf.write_text(SYNTHETIC_STRINGTIE_GTF)

    refseq_gff = base_dir / "refseq.gff"
    refseq_gff.write_text(SYNTHETIC_REFSEQ_GFF)

    transcripts_fasta = base_dir / "transcripts.fasta"
    transcripts_fasta.write_text(SYNTHETIC_TRANSCRIPTS_FASTA)

    mzml_dir = base_dir / "mzml"
    mzml_dir.mkdir(exist_ok=True)
    (mzml_dir / "sample1.mzML").write_text("")
    (mzml_dir / "sample10.mzML").write_text("")
    (mzml_dir / "lowercase_run.mzml").write_text("")

    return SyntheticWorkspace(
        root=base_dir,
        genome_fasta=genome_fasta,
        multi_contig_fasta=multi_contig_fasta,
        ambiguous_fasta=ambiguous_fasta,
        proteome_fasta=proteome_fasta,
        rrna_fasta=rrna_fasta,
        assembled_gtf=assembled_gtf,
        refseq_gff=refseq_gff,
        transcripts_fasta=transcripts_fasta,
        mzml_dir=mzml_dir,
    )


def make_synthetic_pin_tsv(path: pathlib.Path) -> pathlib.Path:
    """Create a realistic 17-feature Percolator PIN file with targets, decoys,
    contaminants, and prefix-colliding SpecIds (sample1 vs sample10)."""
    header = "\t".join([
        "SpecId", "Label", "ScanNr", "ExpMass", "CalcMass",
        "RawScore", "DeNovoScore", "ScoreRatio", "Energy", "lnEValue",
        "IsotopeError", "lnExplainedIonCurrentRatio", "lnNTermIonCurrentRatio",
        "lnCTermIonCurrentRatio", "lnMS2IonCurrent", "Mass", "PepLen",
        "dM", "absdM", "MeanErrorTop7", "sqMeanErrorTop7", "StdevErrorTop7",
        "Charge1", "Charge2", "Charge3", "enzN", "enzC", "enzInt",
        "Peptide", "Proteins",
    ])
    rows = [
        # Target & decoy for sample1 scan 96
        "\t".join([
            "sample1_SII_96_1_96_2_1", "1", "96", "500.25", "500.25",
            "85", "90", "0.94", "5", "18.5", "0", "-0.2", "-0.4", "-0.3",
            "8.5", "500.25", "10", "0.0", "0.0", "1.0", "1.0", "0.5",
            "0", "1", "0", "1", "1", "0",
            "R.AAVC[UNIMOD:4]DIC[UNIMOD:4]GK.R", "gORF__1_1-33_forward",
        ]),
        "\t".join([
            "decoy_sample1_SII_96_1_96_2_1", "-1", "96", "500.25", "500.26",
            "10", "90", "0.11", "80", "2.1", "0", "-1.5", "-2.0", "-1.8",
            "8.5", "500.25", "10", "0.01", "0.01", "5.0", "25.0", "4.0",
            "0", "1", "0", "1", "1", "0",
            "R.WGC[UNIMOD:4]VLRMWR.R", "decoy_gORF__1_1-33_forward",
        ]),
        # Target for sample10 scan 96 (prefix collision test against sample1!)
        "\t".join([
            "sample10_SII_96_1_96_2_1", "1", "96", "610.30", "610.30",
            "72", "80", "0.90", "8", "14.2", "0", "-0.3", "-0.5", "-0.4",
            "8.1", "610.30", "11", "0.0", "0.0", "1.2", "1.44", "0.6",
            "0", "1", "0", "1", "1", "0",
            "K.MKKKKKKKKKK.R", "gORF__2_55-96_forward",
        ]),
        # Contaminant masquerading as Label=-1 without decoy_ prefix
        "\t".join([
            "decoy_sample1_SII_101_1_101_2_1", "-1", "101", "720.40", "720.40",
            "210", "215", "0.98", "5", "35.0", "0", "-0.1", "-0.2", "-0.2",
            "9.1", "720.40", "12", "0.0", "0.0", "0.5", "0.25", "0.2",
            "0", "1", "0", "1", "1", "0",
            "R.FASFIDKVRFLE.Q", "contaminant_KERATIN02",
        ]),
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return path
