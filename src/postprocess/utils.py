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


import os
import pathlib
import subprocess
import sys


class TSVConverter(object):
    def __init__(self, folder):
        self.path = str(pathlib.Path(__file__).resolve().parents[2])
        self.folder = folder

    @staticmethod
    def is_target_mzid(filename: str) -> bool:
        """Return True iff filename is a target MS-GF+ .mzid file (never a decoy .mzid or .tsv)."""
        low = filename.lower()
        if not low.endswith(".mzid"):
            return False
        if low.endswith("_decoy.mzid") or low.startswith("decoy_"):
            return False
        return True

    def convert_files(self):
        out_dir = os.path.join(self.folder, "tsv_msgf")
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(os.listdir(self.folder))
        jar_path = os.path.join(self.path, "dependencies", "MSGF", "MSGFPlus.jar")
        for file in files:
            if not self.is_target_mzid(file):
                continue
            in_path = os.path.join(self.folder, file)
            out_path = os.path.join(out_dir, f"{file}.tsv")
            subprocess.run(
                [
                    "java",
                    "-cp",
                    jar_path,
                    "edu.ucsd.msjava.ui.MzIDToTsv",
                    "-i",
                    in_path,
                    "-o",
                    out_path,
                    "-showQValue",
                    "1",
                ],
                check=True,
            )
        return self
