# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Tier 2 integration test scaffold for HISAT2 / samtools / StringTie assembly tools."""

from __future__ import annotations

import shutil

import pytest


@pytest.mark.requires_tools
def test_assembly_external_tools_available():
    """Skip cleanly when HISAT2, samtools, or StringTie are absent from PATH."""
    missing = [t for t in ("hisat2", "hisat2-build", "samtools", "stringtie") if shutil.which(t) is None]
    if missing:
        pytest.skip(f"External assembly tools not installed: {', '.join(missing)}")
    assert not missing
