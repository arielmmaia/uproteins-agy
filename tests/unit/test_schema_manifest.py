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


@pytest.mark.unit
def test_orf_catalog_downstream_coordinator_and_legacy_columns_both_strands(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    """Contract 1 proof: ORFCatalog populated by Database.translate() is consumed directly by
    downstream Coordinator & ResultsWrapper, and --legacy-columns preserves true 1-based closed
    genomic coordinates on BOTH '+' and '-' strands."""
    from argparse import Namespace

    from src.database.database import Database as DBDriver
    from src.postprocess.resultwrapper import ResultsWrapper
    from src.postprocess.specfilt import Coordinator

    monkeypatch.chdir(tmp_path)
    genome_fa = tmp_path / "dual.fa"
    # '+' strand ORF on chr1 (1..39) + '-' strand ORF on plasmid1 (revcomp of TTA + 12*GGG + CAT -> 4..42)
    genome_fa.write_text(
        ">chr1\n" + "ATG" + "AAA" * 12 + "TAA\n"
        ">plasmid1\n" + "TTA" + "GGG" * 12 + "CAT\n"
    )
    args = Namespace(
        genome=str(genome_fa),
        transcriptome=False,
        minsize=30,
        maxsize=300,
        starts=["ATG"],
        stops=["TAA", "TAG", "TGA"],
    )
    DBDriver(args).translate()

    cat_path = tmp_path / "orf_catalog.sqlite"
    idx = ORFCatalog(cat_path).read_index()
    plus_rec = next(r for r in idx.values() if r.strand == "+")
    minus_rec = next(r for r in idx.values() if r.strand == "-")
    assert plus_rec.contig == "chr1" and plus_rec.genome_start <= plus_rec.genome_end
    assert minus_rec.contig == "plasmid1" and minus_rec.genome_start <= minus_rec.genome_end

    # 1. Coordinator consumes ORFCatalog by exact orf_id (no substring collision, enriches contig/strand/coords)
    utps = tmp_path / "utps.txt"
    utps.write_text(
        "PSMId\tq-value\tposterior_error_prob\tpeptide\tproteinIds\tUnique Peptide\tGenome Coordinates\n"
        f"s1\t0.001\t0.001\tR.PEPA.K\t{plus_rec.orf_id}\tTrue\t0-0\n"
        f"s2\t0.001\t0.001\tR.PEPB.K\t{minus_rec.orf_id}\tTrue\t0-0\n"
    )
    proteined = tmp_path / "proteined.tsv"
    proteined.write_text(
        "SpecFile\tSpecID\tScanNum\tPeptide\tProtein\tORF Sequence\n"
        f"r1.mzML\ts1\t1\tPEPA\t{plus_rec.orf_id}(pre=R,post=K)\t{plus_rec.aa_seq}\n"
        f"r1.mzML\ts2\t2\tPEPB\t{minus_rec.orf_id}(pre=R,post=K)\t{minus_rec.aa_seq}\n"
    )
    coord_out = tmp_path / "results_02.txt"
    Coordinator(str(utps), str(proteined), catalog_path=cat_path).add_information(str(coord_out))
    c_df = pd.read_csv(coord_out, sep="\t")
    assert set(c_df["contig"]) == {"chr1", "plasmid1"}
    assert set(c_df["strand"]) == {"+", "-"}
    # Catalog coordinates overrode dummy '0-0' UTP coords with exact genomic coordinates
    plus_coord = c_df.loc[c_df["strand"] == "+", "Genome Coordinates"].iloc[0]
    minus_coord = c_df.loc[c_df["strand"] == "-", "Genome Coordinates"].iloc[0]
    assert plus_coord == f"{plus_rec.genome_start}-{plus_rec.genome_end}"
    assert minus_coord == f"{minus_rec.genome_start}-{minus_rec.genome_end}"

    # 2. ResultsWrapper consumes ORFCatalog and --legacy-columns emits true genomic coords on + and - strands
    res04 = tmp_path / "genome_results_04.txt"
    pd.DataFrame([
        {
            "SpecFile": "r1.mzML", "ScanNum": 1, "Extended ORF": plus_rec.orf_id,
            "Extended Sequence": plus_rec.aa_seq, "Extended Coordinates": "10-20",
            "Genome Coordinates": "999-999", "Protein": plus_rec.orf_id,
        },
        {
            "SpecFile": "r1.mzML", "ScanNum": 2, "Extended ORF": minus_rec.orf_id,
            "Extended Sequence": minus_rec.aa_seq, "Extended Coordinates": "52-90",
            "Genome Coordinates": "888-888", "Protein": minus_rec.orf_id,
        },
    ]).to_csv(res04, sep="\t", index=False)

    ResultsWrapper(
        df=str(res04), folder=str(tmp_path), filetype="genome",
        catalog_path=cat_path, legacy_columns=True,
    ).reformat(pre_validation=True)
    final_df = pd.read_csv(tmp_path / "Results" / "genome_pre_validation_results.txt", sep="\t")
    assert final_df.loc[final_df["strand"] == "+", "Genome Coordinates"].iloc[0] == f"{plus_rec.genome_start}-{plus_rec.genome_end}"
    assert final_df.loc[final_df["strand"] == "-", "Genome Coordinates"].iloc[0] == f"{minus_rec.genome_start}-{minus_rec.genome_end}"
    assert final_df.loc[final_df["strand"] == "+", "ORF name"].iloc[0] == plus_rec.orf_id
    assert final_df.loc[final_df["strand"] == "-", "ORF name"].iloc[0] == minus_rec.orf_id

    # 3. adapt_to_legacy_columns on reverse-ordered transcript/genomic rows normalizes lo <= hi
    tx_df = pd.DataFrame([
        {"orf_id": "tORF_plus", "aa_seq": "MAAA", "strand": "+", "genome_start": 3331905, "genome_end": 3332045, "tx_start": 52, "tx_end": 192},
        {"orf_id": "tORF_minus", "aa_seq": "MCCC", "strand": "-", "genome_start": 2859767, "genome_end": 2859871, "tx_start": 548, "tx_end": 652},
    ])
    leg = adapt_to_legacy_columns(tx_df)
    assert list(leg["Genome Coordinates"]) == ["3331905-3332045", "2859767-2859871"]
    assert list(leg["Transcript Coordinates"]) == ["52-192", "548-652"]


@pytest.mark.unit
def test_orf_catalog_upsert_preserves_base_and_persists_extended(tmp_path: pathlib.Path):
    """ORFCatalog.upsert_records must atomically insert extended ORFs without deleting base records."""
    cat = ORFCatalog(tmp_path / "orf_catalog.sqlite")
    base_rec = ORFRecord(
        orf_id="gORF_000001",
        source_db="genome",
        contig="chr1",
        strand="+",
        genome_start=16,
        genome_end=48,
        genome_stop_coord=49,
        length_nt=33,
        start_codon="GTG",
        aa_seq="MKKKKKKKKKK",
    )
    ext_rec = ORFRecord(
        orf_id="gORF_000001_extended_4-48_forward",
        source_db="genome",
        contig="chr1",
        strand="+",
        genome_start=4,
        genome_end=48,
        genome_stop_coord=49,
        length_nt=45,
        start_codon="ATG",
        aa_seq="MAAAVKKKKKKKKKK",
        is_extended=True,
        parent_orf_id="gORF_000001",
    )
    assert cat.write_records([base_rec], source_db="genome") == 1
    assert cat.upsert_records([ext_rec], source_db="genome") == 1
    # Re-upserting is idempotent and preserves base record
    assert cat.upsert_records([ext_rec], source_db="genome") == 1

    idx = cat.read_index()
    assert set(idx.keys()) == {"gORF_000001", "gORF_000001_extended_4-48_forward"}
    assert idx["gORF_000001"].is_extended is False
    assert idx["gORF_000001"].genome_start == 16
    assert idx["gORF_000001_extended_4-48_forward"].is_extended is True
    assert idx["gORF_000001_extended_4-48_forward"].parent_orf_id == "gORF_000001"
    assert idx["gORF_000001_extended_4-48_forward"].genome_start == 4
    assert idx["gORF_000001_extended_4-48_forward"].aa_seq == "MAAAVKKKKKKKKKK"


@pytest.mark.unit
def test_results_wrapper_catalog_extended_genome_v2_and_legacy(tmp_path: pathlib.Path):
    """Catalog-backed ResultsWrapper must report the selected extended ORF (never stale parent
    orf_id/aa_seq/coordinates) in both v2 canonical and --legacy-columns outputs, whether the
    extended ORF is already persisted in ORFCatalog or derived on the fly, with zero conflicting
    scratch columns."""
    from src.postprocess.extinfo import ExtendedInformation
    from src.postprocess.resultwrapper import ResultsWrapper
    from src.sequtils.orflib import AltCodons

    cat_path = tmp_path / "orf_catalog.sqlite"
    base_rec = ORFRecord(
        orf_id="gORF_000001",
        source_db="genome",
        contig="chr1",
        strand="+",
        genome_start=16,
        genome_end=48,
        genome_stop_coord=49,
        length_nt=33,
        start_codon="GTG",
        aa_seq="MKKKKKKKKKK",
    )
    ORFCatalog(cat_path).write_records([base_rec], source_db="genome")

    # 1. Direct regression for stale orf_id in results_04 when extended ORF is NOT yet in catalog
    stale_res04 = tmp_path / "stale_results_04.txt"
    pd.DataFrame([{
        "SpecFile": "run1.mzML",
        "ScanNum": 7,
        "orf_id": "gORF_000001",
        "aa_seq": "MKKKKKKKKKK",
        "contig": "chr1",
        "strand": "+",
        "genome_start": 16,
        "genome_end": 48,
        "Protein": "gORF_000001",
        "ORF Sequence": "MKKKKKKKKKK",
        "Genome Coordinates": "16-48",
        "Extended ORF": "gORF_000001_extended_4-48_forward",
        "Extended Sequence": "MAAAVKKKKKKKKKK",
        "Extended Coordinates": "4-48",
        "Fixed Peptides": "KKKKKKKKKK",
    }]).to_csv(stale_res04, sep="\t", index=False)

    for legacy_flag in (False, True):
        out_dir = tmp_path / f"direct_legacy_{legacy_flag}"
        ResultsWrapper(
            df=str(stale_res04),
            folder=str(out_dir),
            filetype="genome",
            catalog_path=cat_path,
            legacy_columns=legacy_flag,
        ).reformat(pre_validation=True)
        df_out = pd.read_csv(out_dir / "Results" / "genome_pre_validation_results.txt", sep="\t")
        assert len(df_out) == 1
        row = df_out.iloc[0]
        assert row["orf_id"] == "gORF_000001_extended_4-48_forward"
        assert row["aa_seq"] == "MAAAVKKKKKKKKKK"
        assert row["contig"] == "chr1"
        assert row["strand"] == "+"
        assert int(row["genome_start"]) == 4
        assert int(row["genome_end"]) == 48
        assert int(row["genome_stop_coord"]) == 49
        assert bool(row["is_extended"]) is True
        assert row["parent_orf_id"] == "gORF_000001"
        # No conflicting scratch columns may survive
        for forbidden in ("Extended ORF", "Extended Sequence", "Extended Coordinates", "Protein", "ORF Sequence"):
            assert forbidden not in df_out.columns
        if legacy_flag:
            assert row["ORF name"] == "gORF_000001_extended_4-48_forward"
            assert row["Protein sequence"] == "MAAAVKKKKKKKKKK"
            assert row["Genome Coordinates"] == "4-48"
        else:
            assert "ORF name" not in df_out.columns
            assert "Protein sequence" not in df_out.columns
            assert "Genome Coordinates" not in df_out.columns

    # 2. End-to-end AltCodons -> ExtendedInformation -> ORFCatalog upsert -> ResultsWrapper
    genome_fa = tmp_path / "genome.fasta"
    genome_fa.write_text(">chr1\n" + "CCC" + "ATG" + "GCT" * 3 + "GTG" + "AAA" * 10 + "TAA\n")
    res02 = tmp_path / "genome_results_02.txt"
    pd.DataFrame([{
        "SpecFile": "run1.mzML",
        "ScanNum": 12,
        "orf_id": "gORF_000001",
        "contig": "chr1",
        "strand": "+",
        "genome_start": 16,
        "genome_end": 48,
        "Protein": "gORF_000001",
        "Genome Coordinates": "16-48",
        "ORF Sequence": "MKKKKKKKKKK",
        "Peptide": "-.KKKKKKKKKK.K",
        "q-value": 0.001,
        "posterior_error_prob": 0.001,
    }]).to_csv(res02, sep="\t", index=False)

    ac = AltCodons(
        file=str(res02),
        genome=str(genome_fa),
        starts=["ATG", "GTG"],
        stops=["TAA"],
        maxsize=300,
        catalog_path=cat_path,
    )
    ac.extend_orfs()
    ac.select_start_codons()

    # Extended selected ORF must now be persisted alongside base record in ORFCatalog
    persisted_idx = ORFCatalog(cat_path).read_index()
    assert "gORF_000001" in persisted_idx
    assert "gORF_000001_extended_4-48_forward" in persisted_idx
    assert persisted_idx["gORF_000001_extended_4-48_forward"].is_extended is True
    assert persisted_idx["gORF_000001_extended_4-48_forward"].parent_orf_id == "gORF_000001"

    e2e_dir = tmp_path / "e2e_genome"
    ext = ExtendedInformation(
        folder=str(e2e_dir),
        filetype="genome",
        alternatives=ac.alternatives,
        results=ac.df,
        catalog_path=cat_path,
    )
    ext.extract_spectra()
    assert ext.results["orf_id"].iloc[0] == "gORF_000001_extended_4-48_forward"
    assert ext.results["aa_seq"].iloc[0] == "MAAAVKKKKKKKKKK"
    assert int(ext.results["genome_start"].iloc[0]) == 4
    assert int(ext.results["genome_end"].iloc[0]) == 48
    assert int(ext.results["genome_stop_coord"].iloc[0]) == 49
    assert bool(ext.results["is_extended"].iloc[0]) is True
    assert ext.results["parent_orf_id"].iloc[0] == "gORF_000001"

    res04_path = e2e_dir / "post_perc" / "genome_results_04.txt"
    ResultsWrapper(
        df=str(res04_path),
        folder=str(e2e_dir),
        filetype="genome",
        catalog_path=cat_path,
        legacy_columns=True,
    ).reformat(pre_validation=True)
    final_df = pd.read_csv(e2e_dir / "Results" / "genome_pre_validation_results.txt", sep="\t")
    assert final_df["orf_id"].iloc[0] == final_df["ORF name"].iloc[0] == "gORF_000001_extended_4-48_forward"
    assert final_df["aa_seq"].iloc[0] == final_df["Protein sequence"].iloc[0] == "MAAAVKKKKKKKKKK"
    assert final_df["Genome Coordinates"].iloc[0] == "4-48"


@pytest.mark.unit
def test_results_wrapper_catalog_extended_minus_strand_transcript_v2_and_legacy(tmp_path: pathlib.Path):
    """Catalog-backed ResultsWrapper on a minus-strand extended transcriptome ORF (gene-Rv2535c)
    must emit true genomic coordinates (2859767-2859871, stop=2859766) AND transcript coordinates
    (548-652, stop=653), with and without string_dict, in both v2 and --legacy-columns modes."""
    from types import SimpleNamespace

    from src.postprocess.resultwrapper import ResultsWrapper

    cat_path = tmp_path / "tx_catalog.sqlite"
    # Minus-strand transcript gene-Rv2535c on NC_000962.3: 2,859,300..2,860,418 (-)
    # Base ORF: tx 600..652 -> genome: 2860418 - 652 + 1 = 2859767, 2860418 - 600 + 1 = 2859819
    # Extended ORF: tx 548..652 -> genome: 2860418 - 652 + 1 = 2859767, 2860418 - 548 + 1 = 2859871
    base_tx = ORFRecord(
        orf_id="tORF_000001",
        source_db="transcriptome",
        contig="NC_000962.3",
        strand="-",
        genome_start=2859767,
        genome_end=2859819,
        genome_stop_coord=2859766,
        length_nt=53,
        start_codon="GTG",
        aa_seq="MKKKKKKKKKKKKKKKK",
        transcript_id="gene-Rv2535c",
        tx_start=600,
        tx_end=652,
        tx_stop_coord=653,
    )
    ORFCatalog(cat_path).write_records([base_tx], source_db="transcriptome")

    tx_res04 = tmp_path / "transcriptome_results_04.txt"
    pd.DataFrame([{
        "SpecFile": "run1.mzML",
        "ScanNum": 42,
        "orf_id": "tORF_000001",
        "aa_seq": "MKKKKKKKKKKKKKKKK",
        "contig": "NC_000962.3",
        "strand": "-",
        "genome_start": 2859767,
        "genome_end": 2859819,
        "Protein": "tORF_000001",
        "Genome Coordinates": "2859767-2859819",
        "Extended ORF": "tORF_000001_extended_548-652_",
        "Extended Sequence": "MEXTENDEDSEQKKKKKKKKKKKKKKKK",
        "Extended Coordinates": "548-652",
        "Fixed Peptides": "KKKKKKKKKK",
    }]).to_csv(tx_res04, sep="\t", index=False)

    string_dict = {
        "gene-Rv2535c": SimpleNamespace(
            start=2859300, end=2860418, strand="-", chromosome="NC_000962.3"
        )
    }

    for use_dict, legacy_flag in ((True, False), (True, True), (False, False), (False, True)):
        out_dir = tmp_path / f"tx_dict_{use_dict}_legacy_{legacy_flag}"
        ResultsWrapper(
            df=str(tx_res04),
            folder=str(out_dir),
            filetype="transcriptome",
            catalog_path=cat_path,
            legacy_columns=legacy_flag,
            string_dict=string_dict if use_dict else None,
        ).reformat(pre_validation=True)
        df_out = pd.read_csv(out_dir / "Results" / "transcriptome_pre_validation_results.txt", sep="\t")
        assert len(df_out) == 1
        row = df_out.iloc[0]
        assert row["orf_id"] == "tORF_000001_extended_548-652_"
        assert row["aa_seq"] == "MEXTENDEDSEQKKKKKKKKKKKKKKKK"
        assert row["contig"] == "NC_000962.3"
        assert row["strand"] == "-"
        assert int(row["genome_start"]) == 2859767
        assert int(row["genome_end"]) == 2859871
        assert int(row["genome_stop_coord"]) == 2859766
        assert row["transcript_id"] == "gene-Rv2535c"
        assert int(row["tx_start"]) == 548
        assert int(row["tx_end"]) == 652
        assert int(row["tx_stop_coord"]) == 653
        assert bool(row["is_extended"]) is True
        assert row["parent_orf_id"] == "tORF_000001"
        for forbidden in ("Extended ORF", "Extended Sequence", "Extended Coordinates", "Protein", "ORF Sequence"):
            assert forbidden not in df_out.columns
        if legacy_flag:
            assert row["ORF name"] == "tORF_000001_extended_548-652_"
            assert row["Protein sequence"] == "MEXTENDEDSEQKKKKKKKKKKKKKKKK"
            assert row["Genome Coordinates"] == "2859767-2859871"
            assert row["Transcript Coordinates"] == "548-652"
        else:
            assert "ORF name" not in df_out.columns
            assert "Genome Coordinates" not in df_out.columns
            assert "Transcript Coordinates" not in df_out.columns



