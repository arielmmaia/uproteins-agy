# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for paralog retention, exact non-regex joins, and LinkData/TSVConverter.

Tickets covered: BUG-07, BUG-11, BUG-14A, BUG-14B.
"""

from __future__ import annotations

import inspect
import pathlib

import pandas as pd
import pytest

from src.postprocess.extinfo import ExtendedInformation
from src.postprocess.specfilt import Coordinator
from src.postprocess.utils import TSVConverter
from src.sequtils.orflib import ORF, ORFCollection
from src.sequtils.postsearch.formatdata import LinkData


@pytest.mark.unit
def test_paralog_retention(tmp_path: pathlib.Path):
    """BUG-07: Two paralogous novel smORFs supported by the same (SpecFile, ScanNum)
    must BOTH be retained (deduplicating on (SpecFile, ScanNum, Extended ORF))."""
    df_path = tmp_path / "results_02.tsv"
    pd.DataFrame([
        {
            "SpecFile": "run1.mzML", "ScanNum": 42, "Protein": "gORF__1_1-60_forward",
            "Genome Coordinates": "1-60", "Fixed Peptides": "MPEPTIDEK",
            "ORF Sequence": "MPEPTIDEKAAA",
        },
        {
            "SpecFile": "run1.mzML", "ScanNum": 42, "Protein": "gORF__2_5001-5060_forward",
            "Genome Coordinates": "5001-5060", "Fixed Peptides": "MPEPTIDEK",
            "ORF Sequence": "MPEPTIDEKAAA",
        },
    ]).to_csv(df_path, sep="\t", index=False)

    o1 = ORF(name="gORF__1_1-60_forward", start=1, end=60, strand="forward", seq="MPEPTIDEKAAA", free_energy=-5.0, shine="Present")
    o2 = ORF(name="gORF__2_5001-5060_forward", start=5001, end=5060, strand="forward", seq="MPEPTIDEKAAA", free_energy=-5.0, shine="Present")
    alts = {
        "60": ORFCollection().add_orfs([o1]),
        "5060": ORFCollection().add_orfs([o2]),
    }
    ext = ExtendedInformation(alternatives=alts, results=str(df_path))
    ext.extract_spectra()
    assert len(ext.results) == 2, f"Paralog deleted! Only {len(ext.results)} row survived"
    assert set(ext.results["Extended ORF"]) == {"gORF__1_1-60_forward", "gORF__2_5001-5060_forward"}


@pytest.mark.unit
def test_exact_joins_no_regex(tmp_path: pathlib.Path):
    """BUG-11: Neither ExtendedInformation.extract_spectra nor Coordinator.add_information
    may use .str.contains() on bare coordinate digits or unescaped protein IDs, and
    prefix-overlapping IDs (e.g. uproteins.1 vs uproteins.10) must never cross-match."""
    ext_src = inspect.getsource(ExtendedInformation.extract_spectra)
    coord_src = inspect.getsource(Coordinator.add_information)
    assert ".str.contains(" not in ext_src, "ExtendedInformation still uses .str.contains()"
    assert ".str.contains(" not in coord_src, "Coordinator still uses .str.contains()"

    df_path = tmp_path / "results_02.tsv"
    pd.DataFrame([
        {
            "SpecFile": "run1.mzML", "ScanNum": 1, "Protein": "tORF_uproteins.10_1_1-60_",
            "Genome Coordinates": "100-159", "Fixed Peptides": "PEPTIDEA",
            "ORF Sequence": "MPEPTIDEAAAA",
        },
        {
            "SpecFile": "run1.mzML", "ScanNum": 2, "Protein": "tORF_uproteins.1_1_1-60_",
            "Genome Coordinates": "200-259", "Fixed Peptides": "PEPTIDEB",
            "ORF Sequence": "MPEPTIDEBBBB",
        },
    ]).to_csv(df_path, sep="\t", index=False)

    o_short = ORF(name="tORF_uproteins.1_1_1-60_", start=1, end=60, strand="forward", seq="MPEPTIDEBBBB")
    o_ext = ORF(name="tORF_uproteins.1_ext_1-90_", start=1, end=90, strand="forward", seq="MMMMMPEPTIDEBBBB")
    alts = {"uproteins.1:60": ORFCollection().add_orfs([o_short, o_ext])}
    ext = ExtendedInformation(alternatives=alts, results=str(df_path))
    ext.filter_alternatives(priorities=["tORF_uproteins.1_ext_1-90_"])
    ext.extract_spectra()
    assert len(ext.results) == 1
    assert ext.results["ScanNum"].iloc[0] == 2
    assert ext.results["Extended ORF"].iloc[0] == "tORF_uproteins.1_ext_1-90_"


@pytest.mark.unit
def test_tsv_converter_target_only(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-14A: TSVConverter.convert_files must convert ONLY target .mzid files (excluding
    _decoy.mzid, decoy_*.mzid, and .tsv) without misclassifying target runs like my_decoy_control.mzid."""
    assert TSVConverter.is_target_mzid("run1.mzid") is True
    assert TSVConverter.is_target_mzid("my_decoy_control.mzid") is True
    assert TSVConverter.is_target_mzid("run1.mzML_decoy.mzid") is False
    assert TSVConverter.is_target_mzid("decoy_run1.mzid") is False
    assert TSVConverter.is_target_mzid("run1.mzid.tsv") is False

    (tmp_path / "run1.mzid").write_text("")
    (tmp_path / "run1.mzML_decoy.mzid").write_text("")
    (tmp_path / "run1.mzid.tsv").write_text("")

    calls: list[list[str]] = []
    monkeypatch.setattr("subprocess.run", lambda cmd, check=True: calls.append(cmd))
    TSVConverter(str(tmp_path)).convert_files()
    assert len(calls) == 1
    assert calls[0][calls[0].index("-i") + 1].endswith("run1.mzid")


@pytest.mark.unit
def test_linkdata_exact_join(tmp_path: pathlib.Path):
    """BUG-14B: LinkData must recover SpecFile with extra DB tokens in PSMId, filter
    lowercase decoy_ entries, preserve extra MS-GF+ columns, and join on normalized peptide."""
    perc_tsv = tmp_path / "utps.tsv"
    perc_tsv.write_text(
        "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"
        "sample1_genome_database_SII_96_1_96_2_1\t5.0\t0.001\t0.001\tR.PEPC+57.021TIDEK.G\tgORF_1\n"
    )
    msgf_tsv = tmp_path / "msgf.tsv"
    msgf_tsv.write_text(
        "#SpecFile\tSpecID\tScanNum\tFragMethod\tPrecursor\tIsotopeError\tPrecursorError(ppm)\tCharge\tPeptide\tProtein\tDeNovoScore\tMSGFScore\tSpecEValue\tEValue\tQValue\tPepQValue\n"
        "sample1.mzML\tcontrollerType=0 scan=96\t96\tCID\t500.0\t0\t1.0\t2\tPEPC+57.021TIDEK\tgORF_1(pre=R,post=G)\t80\t70\t1e-10\t1e-5\t0.001\t0.001\n"
        "sample1.mzML\tcontrollerType=0 scan=96\t96\tCID\t500.0\t0\t1.0\t2\tWRONGPEP\tgORF_2(pre=R,post=G)\t80\t70\t1e-10\t1e-5\t0.001\t0.001\n"
        "sample1.mzML\tcontrollerType=0 scan=96\t96\tCID\t500.0\t0\t1.0\t2\tPEPC+57.021TIDEK\tdecoy_gORF_1(pre=R,post=G)\t80\t70\t1e-10\t1e-5\t0.001\t0.001\n"
    )
    out = tmp_path / "linked"
    LinkData(str(msgf_tsv), str(perc_tsv)).filter_msgf(str(out))
    linked = pd.read_csv(f"{out}.tsv", sep="\t")
    assert len(linked) == 1, f"Expected 1 target row in linked.tsv, got {len(linked)}"
    assert "QValue" in linked.columns
    assert not linked["Protein"].str.contains("decoy", case=False).any()
    assert linked["Protein"].iloc[0] == "gORF_1(pre=R,post=G)"
