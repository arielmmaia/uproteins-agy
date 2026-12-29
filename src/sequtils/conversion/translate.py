# Copyright © 2021-2025 Eduardo Vieira de Souza
# Copyright © 2021-2025 Adriana Canedo
# Copyright © 2021-2025 Cristiano Valim Bizarro
#
# This file is part of uProteInS.
#
# uProteInS is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# uProteInS is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# uProteInS. If not, see <https://www.gnu.org/licenses/>.


from __future__ import annotations

from Bio.Data import CodonTable

IUPAC_COMPLEMENT_MAP: dict[str, str] = {
    "A": "T",
    "T": "A",
    "U": "A",
    "G": "C",
    "C": "G",
    "R": "Y",
    "Y": "R",
    "S": "S",
    "W": "W",
    "K": "M",
    "M": "K",
    "B": "V",
    "V": "B",
    "D": "H",
    "H": "D",
    "N": "N",
    "-": "-",
}
_COMPLEMENT_TRANS = str.maketrans(IUPAC_COMPLEMENT_MAP)


def iupac_complement(seq: str) -> str:
    """Return the IUPAC-aware DNA complement (case-insensitive; unknown symbols map to 'N')."""
    upper = str(seq).upper()
    if set(upper).issubset(IUPAC_COMPLEMENT_MAP):
        return upper.translate(_COMPLEMENT_TRANS)
    return "".join(IUPAC_COMPLEMENT_MAP.get(ch, "N") for ch in upper)


def get_codon_table(table: int = 11) -> tuple[dict[str, str], frozenset[str]]:
    """Return ``(forward_table, stop_codons)`` for an NCBI genetic code table ID (default 11)."""
    try:
        ncbi = CodonTable.unambiguous_dna_by_id[int(table)]
    except KeyError as exc:
        raise ValueError(f"Unsupported NCBI genetic code table ID: {table}") from exc
    return dict(ncbi.forward_table), frozenset(ncbi.stop_codons)


class Translator:
    """IUPAC-safe, case-insensitive DNA translator supporting selectable NCBI genetic codes."""

    def __init__(self, genome: str, table: int = 11):
        self.genome = str(genome)
        self.table = int(table)

    def translate(self) -> str:
        forward_table, stop_codons = get_codon_table(self.table)
        seq = self.genome.upper().replace("U", "T")
        chars: list[str] = []
        for i in range(0, len(seq) - 2, 3):
            codon = seq[i : i + 3]
            if i == 0:
                chars.append("M")
            elif codon in forward_table:
                chars.append(forward_table[codon])
            elif codon in stop_codons:
                chars.append("*")
            else:
                chars.append("X")
        return "".join(chars)

    def complement(self) -> str:
        return iupac_complement(self.genome)
