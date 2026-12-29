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

import pathlib


class ProteinFixer:
    """Normalize Percolator PIN/pep_results files with tab-split trailing protein columns."""

    def __init__(self, pin_folder: str | pathlib.Path):
        self.folder = pathlib.Path(pin_folder)
        self.files = sorted(
            str(p)
            for p in self.folder.iterdir()
            if p.is_file()
        )
        self.written_files: list[str] = []

    def fix_files(self, outdir: str | pathlib.Path) -> list[str]:
        out_dir = pathlib.Path(outdir) / "for_predicting"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.written_files = []

        for file_str in self.files:
            src_path = pathlib.Path(file_str)
            name = src_path.name
            if name.startswith(("fixed_", "filtered_")):
                continue
            if "pin" not in name and "pep_results" not in name:
                continue

            dest_path = out_dir / f"fixed_{name}"
            with src_path.open("r", encoding="utf-8", errors="replace") as unfixed:
                lines = unfixed.readlines()

            new_lines: list[str] = []
            proteins_col: int | None = None
            for raw_line in lines:
                if raw_line.startswith("DefaultDirection\t") or raw_line.strip() == "DefaultDirection":
                    continue
                stripped = raw_line.rstrip("\r\n")
                if not stripped:
                    continue
                cols = stripped.split("\t")
                if proteins_col is None:
                    proteins_col = len(cols) - 1
                if len(cols) > proteins_col + 1:
                    merged_proteins = ",".join(cols[proteins_col:])
                    fixed_line = "\t".join(cols[:proteins_col]) + "\t" + merged_proteins + "\n"
                else:
                    fixed_line = stripped + "\n"
                new_lines.append(fixed_line)

            with dest_path.open("w", encoding="utf-8") as out:
                out.writelines(new_lines)
            self.written_files.append(str(dest_path))

        return self.written_files