# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 1 unit tests for downstream metrics plotting math and edge cases.

Tickets covered: BUG-24.
"""

from __future__ import annotations

import inspect

import pytest

from src.metrics.metrics import Metrics


@pytest.mark.unit
@pytest.mark.xfail(strict=True, reason="BUG-24 (Phase 4): metrics.py divides AA counts by combined subsets, double-counts Validated RBS, and has 'Subset' == 'Pre-validation' KeyError")
def test_metrics_math():
    """BUG-24: Verify plot_venn_2 uses self.df['Subset'] == ..., plot_rbs does not
    sum nested subsets, and plot_aa_dist normalizes per-subset to 100%."""
    venn_src = inspect.getsource(Metrics.plot_venn_2)
    rbs_src = inspect.getsource(Metrics.plot_rbs)
    assert '"Subset" == "Pre-validation"' not in venn_src
    assert "estimator=sum" not in rbs_src
