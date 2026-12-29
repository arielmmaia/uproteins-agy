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

import os
import pathlib
import shutil
import subprocess

_MSGF_ALLOWED_ARGS: tuple[str, ...] = (
    "t",
    "ti",
    "thread",
    "tasks",
    "m",
    "inst",
    "e",
    "protocol",
    "ntt",
    "mod",
    "minLength",
    "maxLength",
    "minCharge",
    "maxCharge",
    "n",
    "ccm",
    "maxMissedCleavages",
    "numMods",
)


def resolve_msgf_jar(args=None, repo_root: pathlib.Path | None = None) -> pathlib.Path:
    """Resolve MSGFPlus.jar from CLI arg, MSGFPLUS_JAR env var, or repo dependencies/ (CLN-03B)."""
    explicit = getattr(args, "msgf_jar", None) if args is not None else None
    if explicit:
        return pathlib.Path(explicit)
    env_jar = os.environ.get("MSGFPLUS_JAR")
    if env_jar:
        return pathlib.Path(env_jar)
    root = repo_root if repo_root is not None else pathlib.Path(__file__).resolve().parents[1]
    return root / "dependencies" / "MSGF" / "MSGFPlus.jar"


class PeptideSearch:
    """Isolated, shell-safe MS-GF+ search runner (BUG-19C1, BUG-19C2b, BUG-19C3, CLN-03B)."""

    def __init__(self, database_type: str, ms_files_folder: str | pathlib.Path, orf_file: str | pathlib.Path, args, decoy: bool = False):
        self.database_type = str(database_type)
        self.ms_files_folder = pathlib.Path(ms_files_folder)
        self.orf_file = pathlib.Path(orf_file)
        self.args = args
        self.path = pathlib.Path(__file__).resolve().parents[1]
        self.decoy = bool(decoy)

    def _discover_mzml_files(self) -> list[pathlib.Path]:
        """Discover .mzML files case-insensitively in deterministic sorted order (BUG-19C2b)."""
        folder = self.ms_files_folder.resolve()
        return sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() == ".mzml"
        )

    def peptide_identification(self):
        """Stage database inside outdir/<database_type> (never mutating --Mass_spec) and run MS-GF+."""
        print(f"\nPerforming peptide search using {self.database_type} database\n")
        work_dir = pathlib.Path(self.database_type)
        work_dir.mkdir(parents=True, exist_ok=True)

        staged_db = work_dir / self.orf_file.name
        if self.orf_file.is_file() and self.orf_file.resolve() != staged_db.resolve():
            shutil.copy2(self.orf_file, staged_db)

        self.loop_search()
        return self

    def loop_search(self):
        for mzml_path in self._discover_mzml_files():
            self.run_msgf(mzml_path)
        return self

    def _java_memory(self) -> str:
        val = getattr(self.args, "java_mem", None)
        if val:
            return str(val).strip()
        return os.environ.get("UPROTEINS_JAVA_MEM", "48G")

    def build_msgf_command(self, mzml_file: str | pathlib.Path) -> list[str]:
        """Construct a properly quoted argv list for MS-GF+ writing directly into outdir."""
        mzml_path = pathlib.Path(mzml_file)
        if not mzml_path.is_absolute():
            mzml_path = (self.ms_files_folder / mzml_path).resolve()

        work_dir = pathlib.Path(self.database_type)
        work_dir.mkdir(parents=True, exist_ok=True)
        out_name = f"decoy_{mzml_path.stem}.mzid" if self.decoy else f"{mzml_path.stem}.mzid"
        out_mzid = work_dir / out_name

        jar_path = resolve_msgf_jar(self.args, repo_root=self.path)
        db_path = self.orf_file.resolve()

        cmd: list[str] = [
            "java",
            f"-Xmx{self._java_memory()}",
            "-jar", str(jar_path),
            "-d", str(db_path),
            "-o", str(out_mzid),
            "-tda", "0",
            "-s", str(mzml_path),
            "-addFeatures", "1",
        ]
        arg_dict = vars(self.args) if self.args is not None else {}
        for key in _MSGF_ALLOWED_ARGS:
            val = arg_dict.get(key)
            if val is not None:
                cmd.extend([f"-{key}", str(val)])
        return cmd

    def run_msgf(self, file: str | pathlib.Path):
        cmd = self.build_msgf_command(file)
        subprocess.run(cmd, check=True)
        return self
