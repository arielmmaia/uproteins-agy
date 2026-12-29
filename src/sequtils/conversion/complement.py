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

from .translate import iupac_complement


class StrandConverter:
    """Generate IUPAC-safe, case-insensitive reverse complements for nucleotide sequences."""

    def __init__(self, sequence):
        self.sequence = sequence
        self.complementary: list[str] = []

    def complement(self):
        self.complementary = []
        for chromosome in self.sequence:
            nuc_seq = iupac_complement(str(chromosome))
            if "*" not in nuc_seq:
                self.complementary.append(nuc_seq)
        return self

    def reverse(self) -> list[str]:
        return [seq[::-1] for seq in self.complementary]
