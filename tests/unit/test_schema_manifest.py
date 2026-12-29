# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for Contract 1 canonical schemas, ORFCatalog, RunManifest, and legacy adapter."""

from __future__ import annotations

import json
import logging
import pathlib

import pandas as pd
import pytest

from src.schema import (
    SCHEMA_VERSION,
    ORFCatalog,
    ORFRecord,
    PeptideHit,
    RunManifest,
    SummaryRecord,
    adapt_to_legacy_columns,
    assign_deterministic_orf_ids,
    compute_genome_stop_coord,
    normalize_deamidation,
    normalize_il,
    normalize_peptide,
)


@pytest.mark.unit
def test_genome_stop_coord_conventions_and_orf_record():
    """Contract 1: unambiguous strand-specific genome_stop_coord (+ -> end+1, - -> start-1)."""
    assert compute_genome_stop_coord(1, 33, "+") == 34
    assert compute_genome_stop_coord(4, 36, "-") == 3

    plus_rec = ORFRecord(
        orf_id="tmp_1",
        source_db="genome",
        contig="chr1",
        strand="forward",
        genome_start=1,
        genome_end=33,
        genome_stop_coord=34,
        length_nt=33,
        start_codon="atg",
        aa_seq="MAAAAAAAAAA",
    )
    minus_rec = ORFRecord(
        orf_id="tmp_2",
        source_db="genome",
        contig="chr1",
        strand="reverse",
        genome_start=4,
        genome_end=36,
        genome_stop_coord=3,
        length_nt=33,
        start_codon="gtg",
        aa_seq="MCCCCCCCCCC",
    )
    assert plus_rec.strand == "+"
    assert plus_rec.locus_key == ("chr1", "+", 34)
    assert minus_rec.strand == "-"
    assert minus_rec.locus_key == ("chr1", "-", 3)

    with pytest.raises(ValueError):
        ORFRecord(
            orf_id="bad",
            source_db="genome",
            contig="chr1",
            strand="-",
            genome_start=4,
            genome_end=36,
            genome_stop_coord=37,  # wrong for '-' strand
            length_nt=33,
            start_codon="ATG",
            aa_seq="MCCCCCCCCCC",
        )

    assigned = assign_deterministic_orf_ids([minus_rec, plus_rec], prefix="gORF")
    assert [r.orf_id for r in assigned] == ["gORF_000001", "gORF_000002"]
    assert assigned[0].strand == "+"
    assert assigned[1].strand == "-"


@pytest.mark.unit
def test_normalize_peptide_and_peptide_hit_nan_sentinel(caplog: pytest.LogCaptureFixture):
    """Contract 1: normalize_peptide handles MS-GF+ mods & PeptideHit maps NaN to 1.0 + warning."""
    assert normalize_peptide("R.AAVC+57.021DIC+57.021GK.G") == "AAVCDICGK"
    assert normalize_peptide("-.M[UNIMOD:35]PEPTIDEK.-") == "MPEPTIDEK"
    assert normalize_peptide("K.+42.011PEPTIDE-17.027R.A") == "PEPTIDER"
    assert normalize_il("MIILL") == "MLLLL"
    assert normalize_deamidation("MNQ") == "MDE"

    with caplog.at_level(logging.WARNING):
        hit = PeptideHit.from_psms(
            raw_peptides=["R.AAVC+57.021K.G", "R.AAVCK.G"],
            qvalues=[float("nan"), None],
            peps=[0.002, float("nan")],
            is_locus_unique=True,
        )
    assert hit.peptide_unmod == "AAVCK"
    assert hit.n_psms == 2
    assert hit.best_pep_qvalue == 1.0
    assert hit.best_posterior_error_prob == pytest.approx(0.002)
    assert "sentinel 1.0" in caplog.text


@pytest.mark.unit
def test_orf_catalog_sqlite_versioning_and_clean_rerun(tmp_path: pathlib.Path):
    """Contract 1 / BUG-16C: ORFCatalog persists schema_version=2.0.0 and replaces stale rows on rerun."""
    cat = ORFCatalog(tmp_path / "orf_catalog.sqlite")
    rec1 = ORFRecord(
        orf_id="gORF_000001",
        source_db="genome",
        contig="chr1",
        strand="+",
        genome_start=1,
        genome_end=33,
        genome_stop_coord=34,
        length_nt=33,
        start_codon="ATG",
        aa_seq="MKKKKKKKKKK",
    )
    assert cat.write_records([rec1], source_db="genome") == 1
    assert cat.get_schema_version() == SCHEMA_VERSION
    assert [r.aa_seq for r in cat.read_records()] == ["MKKKKKKKKKK"]

    rec2 = ORFRecord(
        orf_id="gORF_000001",
        source_db="genome",
        contig="chr2",
        strand="-",
        genome_start=10,
        genome_end=42,
        genome_stop_coord=9,
        length_nt=33,
        start_codon="GTG",
        aa_seq="MPPPPPPPPPP",
    )
    assert cat.write_records([rec2], source_db="genome") == 1
    loaded = cat.read_records()
    assert len(loaded) == 1
    assert loaded[0].contig == "chr2"
    assert loaded[0].aa_seq == "MPPPPPPPPPP"


@pytest.mark.unit
def test_run_manifest_incremental_merge_and_legacy_adapter(tmp_path: pathlib.Path):
    """Contract 1: RunManifest merges stages without erasing prior hashes; legacy adapter preserves genomic coords."""
    genome_fa = tmp_path / "genome.fa"
    genome_fa.write_text(">chr1\nATGAAATAA\n")

    manifest = RunManifest(tmp_path)
    manifest.record_stage(
        mode="database",
        cli_args={"maxsize": 1_000_000},
        input_files={"genome": genome_fa},
        active_policies={"database_maxsize": 1_000_000, "dedup_annotated": False},
        db_counts={"genome_target": {"novel": 10, "anno": 2, "contam": 121, "total": 133}},
    )
    manifest.record_stage(
        mode="postms",
        cli_args={"fdr_mode": "global", "qvalue": 0.01, "pep": 0.05},
        active_policies={"fdr_mode": "global", "search_input": "separate"},
    )
    saved = json.loads((tmp_path / "run_manifest.json").read_text())
    assert saved["schema_version"] == SCHEMA_VERSION
    assert "database" in saved["stages"] and "postms" in saved["stages"]
    assert saved["input_sha256"]["genome"]["sha256"]
    assert saved["active_policies"]["database_maxsize"] == 1_000_000
    assert saved["active_policies"]["fdr_mode"] == "global"
    assert saved["db_counts"]["genome_target"]["contam"] == 121

    # SummaryRecord separates unique loci from proteoforms
    summ = SummaryRecord(
        subset="Genome_PreVal",
        unique_loci_count=10,
        proteoform_count=12,
        unique_aa_seq_count=11,
        valid_rbs_loci_count=4,
        dual_start_conflict_loci=2,
    )
    assert summ.proteoform_count != summ.unique_loci_count

    # --legacy-columns adapter maps canonical v2 columns while keeping true genomic coordinates
    v2_df = pd.DataFrame([{
        "orf_id": "tORF_000001",
        "aa_seq": "MAAVCDICGK",
        "genome_start": 3331905,
        "genome_end": 3332045,
        "tx_start": 52,
        "tx_end": 192,
    }])
    legacy_df = adapt_to_legacy_columns(v2_df)
    assert legacy_df["ORF name"].iloc[0] == "tORF_000001"
    assert legacy_df["Protein sequence"].iloc[0] == "MAAVCDICGK"
    assert legacy_df["Genome Coordinates"].iloc[0] == "3331905-3332045"


@pytest.mark.unit
def test_database_mode_end_to_end_manifest_and_1to1_decoys(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """End-to-end pure-Python Phase 1 verification: database mode -> run_manifest.json +
    orf_catalog.sqlite + DecoyGenerator strict 1:1 per-class target/decoy parity."""
    from src import cli
    from src.main import run_workflow
    from src.percolator import DecoyGenerator

    orig_cwd = pathlib.Path.cwd()
    monkeypatch.chdir(tmp_path)
    outdir = tmp_path / "out_db"
    genome_fa = tmp_path / "multi_genome.fa"
    genome_fa.write_text(
        ">chr1\n" + "ATG" + "AAA" * 12 + "TAA" + "TTA" + "GGG" * 12 + "CAT\n"
        ">plasmid1\n" + "ATG" + "CCC" * 12 + "TAA\n"
    )
    proteome_fa = tmp_path / "prot.fa"
    proteome_fa.write_text(
        ">P00001 Annotated kinase\nMKKKKKKKKKKKK\n"
        ">Rv2427A Empty pseudogene\n\n"
    )

    parser, subparsers = cli.get_parsers()
    args = parser.parse_args([
        "database",
        "--outdir", str(outdir),
        "--genome", str(genome_fa),
        "--proteome", str(proteome_fa),
        "--starts", "ATG",
        "--stops", "TAA,TAG,TGA",
    ])
    try:
        run_workflow(args, subparsers["database"])
        # Verify manifest & catalog
        saved = json.loads((outdir / "run_manifest.json").read_text())
        assert saved["schema_version"] == SCHEMA_VERSION
        assert saved["active_policies"]["database_maxsize"] == 1_000_000
        assert saved["active_policies"]["dedup_annotated"] is False
        t_counts = saved["db_counts"]["genome_target"]
        assert t_counts["anno"] == 1
        assert t_counts["contam"] == 121
        assert t_counts["skipped_empty_anno"] == 1

        cat_recs = ORFCatalog(outdir / "orf_catalog.sqlite").read_records()
        assert {r.contig for r in cat_recs} == {"chr1", "plasmid1"}
        assert len({r.orf_id for r in cat_recs}) == len(cat_recs)

        # Verify strict 1:1 per-class parity when generating decoys from target DB
        decoy = DecoyGenerator(db=str(outdir / "genome_database.fasta"), db_type="Genome")
        decoy.reverse_sequences().to_fasta()
        assert decoy.decoy_counts == {
            "novel": t_counts["novel"],
            "anno": t_counts["anno"],
            "contam": t_counts["contam"],
            "total": t_counts["total"],
        }
    finally:
        monkeypatch.chdir(orig_cwd)

