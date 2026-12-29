# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for transcriptome-to-genome coordinate projection and ORF ID stability.

Tickets covered: BUG-08A (Phase 2), BUG-08B (Phase 2), BUG-13A (Phase 1), BUG-13B (Phase 1).
"""

from __future__ import annotations

import pathlib

import pandas as pd
import pytest

from src.postprocess.resultwrapper import ResultsWrapper
from src.sequtils.frame_translation import GenomeTranslator
from src.sequtils.locus import GenomeCoordinatesRNA, StringTieGFF
from tests.fixtures.synthetic import SyntheticWorkspace


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-08A (Phase 2): GenomeCoordinatesRNA ignores '-' strand and is off by +1")
def test_rna_genome_projection(synthetic_workspace: SyntheticWorkspace, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-08A: Verify exact 1-based genomic projection for both minus-strand
    (gene-Rv2535c: 2859767-2859871) and plus-strand (gene-Rv2975a: 3331905-3332045)."""
    monkeypatch.chdir(tmp_path)
    gtf_copy = tmp_path / "assembled.gtf"
    gtf_copy.write_text(synthetic_workspace.assembled_gtf.read_text())
    string_dict = StringTieGFF(str(gtf_copy)).get_dict()

    psm_path = tmp_path / "psm.tsv"
    psm_path.write_text(
        "PSMId\tproteinIds\n"
        "s1\ttORF_gene-Rv2535c_69307_548-652_\n"
        "s2\ttORF_gene-Rv2975a_80936_52-192_\n"
    )
    coords = GenomeCoordinatesRNA(str(psm_path), string_dict=string_dict).get_proteins()
    assert coords.coordinates[0] == "2859767-2859871"
    assert coords.coordinates[1] == "3331905-3332045"


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-08B (Phase 2): ResultsWrapper drops Genome Coordinates and renames Extended Coordinates to it")
def test_wrapper_keeps_genomic_coords(tmp_path: pathlib.Path):
    """BUG-08B: ResultsWrapper.reformat() must preserve true genomic coordinates
    rather than replacing them with transcript-local Extended Coordinates."""
    inp = tmp_path / "trans_04.tsv"
    df = pd.DataFrame([{
        "SpecFile": "run1.mzML", "SpecID": "scan=1", "ScanNum": 1,
        "Extended ORF": "tORF_gene-Rv2975a_80936_52-192_",
        "Extended Sequence": "MAAVCDICGK", "Free Energy": -5.0,
        "Shine Dalgarno": "Present. Low to moderate binding.",
        "Extended Coordinates": "52-192", "FragMethod": "CID", "Precursor": 500.0,
        "Fixed Peptides": "AAVCDICGK", "ORF Sequence": "MAAVCDICGK",
        "IsotopeError": 0, "PrecursorError(ppm)": 1.0, "Charge": 2,
        "Peptide": "AAVCDICGK", "DeNovoScore": 80, "MSGFScore": 70,
        "SpecEValue": 1e-10, "EValue": 1e-5,
        "Genome Coordinates": "3331905-3332045",
        "Protein": "tORF_gene-Rv2975a_80936_52-192_",
    }])
    df.to_csv(inp, sep="\t", index=False)
    ResultsWrapper(df=str(inp), folder=str(tmp_path), filetype="transcriptome").reformat(pre_validation=True)
    res = pd.read_csv(tmp_path / "Results" / "transcriptome_pre_validation_results.txt", sep="\t")
    assert res["Genome Coordinates"].iloc[0] == "3331905-3332045"


@pytest.mark.unit
def test_unique_ids_across_strands(tmp_path: pathlib.Path):
    """BUG-13A: Forward and reverse ORFs must receive globally unique ORF IDs
    across both strands and all contigs so stripping coordinates/strand cannot collide."""
    fa = tmp_path / "dual_strand.fasta"
    # Forward ORF (ATG + 10*AAA + TAA) + reverse ORF (TTA + 10*GGG + CAT -> revcomp ATG + 10*CCC + TAA)
    fa.write_text(">chr1\n" + "ATG" + "AAA" * 10 + "TAA" + "TTA" + "GGG" * 10 + "CAT\n")
    gt = GenomeTranslator(sequence=str(fa), form="fasta", minsize=30, maxsize=300)
    orfs = list(gt.parse_frames(starts=["ATG"], stops=["TAA", "TAG", "TGA"], seqtype="aa", entry="full"))
    strands = {o.strand for o in orfs}
    assert strands == {"forward", "reverse"}, f"Expected ORFs on both strands, got {strands}"
    names = [o.name for o in orfs]
    assert len(names) == len(set(names)), f"Colliding ORF names across strands: {names}"
    assert all("chr1" in n for n in names)


@pytest.mark.unit
def test_name_matches_selected_orf(tmp_path: pathlib.Path):
    """BUG-13B: Final ORF name must match the selected Extended ORF, not pre-extension Protein."""
    inp = tmp_path / "genome_04.tsv"
    df = pd.DataFrame([{
        "SpecFile": "run1.mzML", "SpecID": "scan=1", "ScanNum": 1,
        "Extended ORF": "gORF_chr1_200_55-96_forward",
        "Extended Sequence": "MAAAALLLLLLLL", "Free Energy": -6.0,
        "Shine Dalgarno": "Present. Strong binding.",
        "Extended Coordinates": "55-96", "FragMethod": "CID", "Precursor": 500.0,
        "Fixed Peptides": "LLLLLLLL", "ORF Sequence": "MLLLLLLLL",
        "IsotopeError": 0, "PrecursorError(ppm)": 1.0, "Charge": 2,
        "Peptide": "LLLLLLLL", "DeNovoScore": 80, "MSGFScore": 70,
        "SpecEValue": 1e-10, "EValue": 1e-5,
        "Genome Coordinates": "70-96",
        "Protein": "gORF_chr1_101_70-96_forward",
    }])
    df.to_csv(inp, sep="\t", index=False)
    ResultsWrapper(df=str(inp), folder=str(tmp_path), filetype="genome").reformat(pre_validation=True)
    res = pd.read_csv(tmp_path / "Results" / "genome_pre_validation_results.txt", sep="\t")
    assert res["ORF name"].iloc[0] == "gORF_chr1_200", (
        f"Expected selected Extended ORF name 'gORF_chr1_200', got {res['ORF name'].iloc[0]!r}"
    )
