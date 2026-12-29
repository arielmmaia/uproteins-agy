# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for downstream metrics plotting math and edge cases.

Tickets covered: BUG-24, CLN-04.
"""

from __future__ import annotations

import inspect
import pathlib
from argparse import Namespace

import pandas as pd
import pytest

from src.metrics.metrics import Metrics


@pytest.mark.unit
def test_metrics_math(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """BUG-24: Verify plot_venn_2 fixes 'Subset' == 'Pre-validation' KeyError,
    plot_rbs never double-counts nested subsets, plot_aa_dist normalizes independently to 100%
    per (Database, Subset), genome-only + NaN RBS/Free Energy + --non-redundant + v2 schema all work."""
    venn_src = inspect.getsource(Metrics.plot_venn_2)
    rbs_src = inspect.getsource(Metrics.plot_rbs)
    assert '"Subset" == "Pre-validation"' not in venn_src
    assert "estimator=sum" not in rbs_src

    monkeypatch.chdir(tmp_path)
    g_res = tmp_path / "Genome" / "Results"
    t_res = tmp_path / "Transcriptome" / "Results"
    g_res.mkdir(parents=True)
    t_res.mkdir(parents=True)

    # Genome Pre-validation (2 ORFs, 1 with NaN RBS/Energy) & Validated (1 nested ORF)
    pd.DataFrame([
        {
            "orf_id": "gORF_1", "aa_seq": "MAAAAKKKKK",
            "Shine Dalgarno": "Present. Strong binding.", "Free Energy": -8.5,
        },
        {
            "orf_id": "gORF_2", "aa_seq": "MCCCCDDDDD",
            "Shine Dalgarno": float("nan"), "Free Energy": float("nan"),
        },
    ]).to_csv(g_res / "genome_pre_validation_results.txt", sep="\t", index=False)
    pd.DataFrame([
        {
            "orf_id": "gORF_1", "aa_seq": "MAAAAKKKKK",
            "Shine Dalgarno": "Present. Strong binding.", "Free Energy": -8.5,
        },
    ]).to_csv(g_res / "genome_post_validation_results.txt", sep="\t", index=False)

    # 1. Genome-only run (Transcriptome files absent!) must succeed without FileNotFoundError
    m_genome_only = Metrics(Namespace(maxsize=100, non_redundant=False))
    m_genome_only.count_sequences()
    aa_df = m_genome_only.plot_aa_dist()
    # Every (Database, Subset) must sum to exactly 100.0%
    for (db, sub), grp in aa_df.groupby(["Database", "Subset"]):
        assert grp["Count"].sum() == pytest.approx(100.0, abs=1e-6), f"{db}/{sub} != 100%: {grp['Count'].sum()}"

    rbs_df = m_genome_only.plot_rbs()
    # Pre-validation has 1 Strong binding + 1 Unassessed; Validated has 1 Strong binding (NEVER summed to 2!)
    pre_strong = int(
        rbs_df[(rbs_df["Subset"] == "Pre-validation") & (rbs_df["RBS"].str.contains("Strong"))]["Count"].iloc[0]
    )
    assert pre_strong == 1
    assert "Unassessed" in set(rbs_df["RBS"])

    m_genome_only.plot_orf_numbers()
    m_genome_only.plot_energies()
    fastas = m_genome_only.generate_fasta()
    assert len(fastas) == 2
    assert (tmp_path / "metrics" / "aa_distribution.pdf").is_file()
    assert (tmp_path / "metrics" / "shine-dalgarno.pdf").is_file()

    # 2. Add Transcriptome with overlapping sequence to verify plot_venn_2 & --non-redundant
    pd.DataFrame([
        {
            "ORF name": "tORF_1", "Protein sequence": "MAAAAKKKKK",
            "Shine Dalgarno": "SD absent", "Free Energy": -1.0,
        },
        {
            "ORF name": "tORF_2", "Protein sequence": "MGGGGTTTTT",
            "Shine Dalgarno": "Leaderless", "Free Energy": 0.0,
        },
    ]).to_csv(t_res / "transcriptome_pre_validation_results.txt", sep="\t", index=False)
    pd.DataFrame([
        {
            "ORF name": "tORF_1", "Protein sequence": "MAAAAKKKKK",
            "Shine Dalgarno": "SD absent", "Free Energy": -1.0,
        },
    ]).to_csv(t_res / "transcriptome_post_validation_results.txt", sep="\t", index=False)

    m_both = Metrics(Namespace(maxsize=100, non_redundant=False))
    m_both.count_sequences()
    mps = m_both.plot_venn_2()
    assert mps["Genome"] == {"MAAAAKKKKK", "MCCCCDDDDD"}
    assert mps["Transcriptome"] == {"MAAAAKKKKK", "MGGGGTTTTT"}
    assert (tmp_path / "metrics" / "venn_pre_validation.pdf").is_file()

    # --non-redundant deduplicates shared MAAAAKKKKK within each Subset (3 Pre-val + 1 Validated = 4)
    m_nr = Metrics(Namespace(maxsize=100, non_redundant=True))
    m_nr.count_sequences()
    assert len(m_nr.df[m_nr.df["Subset"] == "Pre-validation"]) == 3
    assert len(m_nr.df[m_nr.df["Subset"] == "Validated"]) == 1
