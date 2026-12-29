# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 2 end-to-end 5-mode pipeline integration test scaffold (including validate)."""

from __future__ import annotations

import shutil

import pytest


@pytest.mark.requires_tools
def test_end_to_end_pipeline_scaffold():
    """Full 5-mode synthetic pipeline test including validate mode (auto-skips without binaries)."""
    required = ("hisat2", "stringtie", "gffread", "gffcompare", "msgf2pin", "percolator", "java")
    missing = [t for t in required if shutil.which(t) is None]
    if missing:
        pytest.skip(f"External pipeline binaries not installed: {', '.join(missing)}")
    pytest.skip("Full 5-mode synthetic end-to-end assertions activate after Phase 1-3 contracts land")
