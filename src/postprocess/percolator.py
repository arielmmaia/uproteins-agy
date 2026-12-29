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

import csv
import json
import pathlib
import subprocess

MSGF_TO_PERCOLATOR_ENZYME: dict[str, str] = {
    "0": "no_enzyme",
    "1": "trypsinp",
    "2": "chymotrypsin",
    "3": "lys-c",
    "4": "lys-n",
    "5": "glu-c",
    "6": "arg-c",
    "7": "asp-n",
    "8": "elastase",
    "9": "no_enzyme",
}


def resolve_percolator_enzyme(args=None, manifest_path: pathlib.Path | None = None) -> str:
    """Resolve Percolator ``--protein-enzyme`` from postms CLI args or prior ms stage manifest (BUG-19B)."""
    if args is not None:
        explicit = getattr(args, "enzyme", None)
        if explicit is not None and str(explicit).strip():
            raw = str(explicit).strip()
            return MSGF_TO_PERCOLATOR_ENZYME.get(raw, raw)
        ms_e = getattr(args, "e", None)
        if ms_e is not None and str(ms_e).strip():
            raw = str(ms_e).strip()
            return MSGF_TO_PERCOLATOR_ENZYME.get(raw, raw)

    m_path = manifest_path if manifest_path is not None else pathlib.Path("run_manifest.json")
    if m_path.is_file():
        try:
            data = json.loads(m_path.read_text(encoding="utf-8"))
            ms_cli = data.get("stages", {}).get("ms", {}).get("cli_args", {})
            ms_e = ms_cli.get("e")
            if ms_e is not None and str(ms_e).strip():
                raw = str(ms_e).strip()
                return MSGF_TO_PERCOLATOR_ENZYME.get(raw, raw)
        except (OSError, json.JSONDecodeError):
            pass

    return "trypsinp"


def is_decoy_mzid_filename(filename: str) -> bool:
    """Classify a .mzid filename as decoy strictly by prefix/suffix convention (BUG-19C2a).

    Matches both ``decoy_<run>.mzid`` and legacy ``<run>.mzML_decoy.mzid`` / ``<run>_decoy.mzid``
    without misclassifying a target file whose sample name contains ``decoy`` (e.g.
    ``my_decoy_control.mzid``).
    """
    p = pathlib.Path(filename)
    if p.suffix.lower() != ".mzid":
        return False
    low_name = p.name.lower()
    low_stem = p.stem.lower()
    return low_name.startswith("decoy_") or low_stem.endswith("_decoy")


def load_fdr_groups(group_manifest: str | pathlib.Path) -> dict[str, list[str]]:
    """Parse an optional ``--fdr-group`` TSV/CSV mapping MS run stems to FDR groups (METH-11)."""
    path = pathlib.Path(group_manifest)
    delim = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    groups: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter=delim)
        rows = [r for r in reader if r and not r[0].strip().startswith("#")]
    if not rows:
        return groups
    start_idx = 0
    header = [c.strip().lower() for c in rows[0]]
    if (
        len(header) >= 2
        and header[0] in ("file", "filename", "sample", "specfile", "run")
        and header[1] in ("group", "fdr_group", "condition")
    ):
        start_idx = 1
    for row in rows[start_idx:]:
        if len(row) < 2:
            continue
        fname, grp = row[0].strip(), row[1].strip()
        if fname and grp:
            groups.setdefault(grp, []).append(fname)
    return groups


class PercolatorProcessing:
    """Deterministic, shell-safe Percolator metafile, msgf2pin, and percolator runner (BUG-19B/C2a/C3)."""

    def __init__(self, folder: str, filetype: str, args=None):
        self.folder = str(folder)
        self.args = args
        self.target: str | None = None
        self.decoy: str | None = None
        self.filetype = str(filetype)
        self.group_metafiles: dict[str, tuple[str, str]] = {}

    def _discover_mzids(self) -> tuple[list[pathlib.Path], list[pathlib.Path]]:
        folder_path = pathlib.Path(self.folder)
        mzids = sorted(
            p for p in folder_path.iterdir()
            if p.is_file() and p.suffix.lower() == ".mzid"
        )
        real: list[pathlib.Path] = []
        decoy: list[pathlib.Path] = []
        for p in mzids:
            if is_decoy_mzid_filename(p.name):
                decoy.append(p.resolve())
            else:
                real.append(p.resolve())
        return real, decoy

    def create_metafiles(self):
        """Create deterministically sorted target/decoy metafiles strictly for .mzid files (BUG-19C2a)."""
        real, decoy = self._discover_mzids()
        folder_path = pathlib.Path(self.folder)
        target_path = folder_path / f"{self.folder}_target_metafile.txt"
        decoy_path = folder_path / f"{self.folder}_decoy_metafile.txt"
        target_path.write_text("".join(f"{p}\n" for p in real), encoding="utf-8")
        decoy_path.write_text("".join(f"{p}\n" for p in decoy), encoding="utf-8")
        self.target = str(target_path)
        self.decoy = str(decoy_path)

        # Optional per-group FDR metafiles (METH-11)
        self.group_metafiles = {}
        fdr_group_file = getattr(self.args, "fdr_group", None) if self.args is not None else None
        if fdr_group_file:
            groups = load_fdr_groups(fdr_group_file)
            for grp_name, members in sorted(groups.items()):
                member_stems = {pathlib.Path(m).stem.lower() for m in members}
                grp_t = [p for p in real if p.stem.lower() in member_stems]
                grp_d = [
                    p for p in decoy
                    if (
                        p.stem.lower().removeprefix("decoy_").removesuffix("_decoy").removesuffix(".mzml")
                        in member_stems
                    )
                ]
                gt_path = folder_path / f"{self.folder}_{grp_name}_target_metafile.txt"
                gd_path = folder_path / f"{self.folder}_{grp_name}_decoy_metafile.txt"
                gt_path.write_text("".join(f"{p}\n" for p in grp_t), encoding="utf-8")
                gd_path.write_text("".join(f"{p}\n" for p in grp_d), encoding="utf-8")
                self.group_metafiles[grp_name] = (str(gt_path), str(gd_path))
        return self

    def build_msgf2pin_command(
        self,
        target_meta: str | None = None,
        decoy_meta: str | None = None,
        pin_out: str | None = None,
    ) -> list[str]:
        msgf2pin_path = "msgf2pin"
        if self.args is not None and getattr(self.args, "msgf2pin_path", None) is not None:
            msgf2pin_path = str(self.args.msgf2pin_path)
        t_meta = target_meta or str(self.target)
        d_meta = decoy_meta or str(self.decoy)
        out_pin = pin_out or f"{self.folder}/Percolator/{self.folder}_pin.txt"
        return [
            msgf2pin_path,
            t_meta,
            d_meta,
            "-o", out_pin,
            "-F", f"{self.filetype}_database.fasta,{self.folder}/Percolator/{self.folder}_decoy.fasta",
            "-c", "2",
        ]

    def convert_to_pin(self):
        """Convert target and decoy .mzid metafiles to Percolator PIN via checked subprocess."""
        perc_dir = pathlib.Path(self.folder) / "Percolator"
        perc_dir.mkdir(parents=True, exist_ok=True)
        cmd = self.build_msgf2pin_command()
        subprocess.run(cmd, check=True)
        for grp_name, (gt, gd) in self.group_metafiles.items():
            grp_pin = str(perc_dir / f"{self.folder}_{grp_name}_pin.txt")
            subprocess.run(self.build_msgf2pin_command(gt, gd, grp_pin), check=True)
        return self

    def build_percolator_command(
        self,
        pin_file: str | None = None,
        prefix: str | None = None,
    ) -> list[str]:
        perc_path = "percolator"
        search_input = "separate"
        if self.args is not None:
            if getattr(self.args, "percolator_path", None) is not None:
                perc_path = str(self.args.percolator_path)
            if getattr(self.args, "search_input", None) is not None:
                search_input = str(self.args.search_input)
        enz = resolve_percolator_enzyme(self.args)
        folder = f"{self.folder}/Percolator"
        tag = prefix or self.filetype
        pin_path = pin_file or f"{folder}/{self.folder}_pin.txt"
        return [
            perc_path,
            "-X", f"{folder}/{tag}_percolator_out.xml",
            "--tab-out", f"{folder}/{tag}_comp_features.txt",
            "-w", f"{folder}/{tag}_feature_weights.txt",
            "-v", "3",
            "-r", f"{folder}/{tag}_pep_results.txt",
            "-m", f"{folder}/{tag}_results_psm.txt",
            "--search-input", search_input,
            "--results-proteins", f"{folder}/{tag}_protein_results.txt",
            "--protein-enzyme", enz,
            "--protein-report-duplicates",
            "--protein-report-fragments",
            "--spectral-counting-fdr", "0.01",
            "-Y",
            "-P", "decoy_",
            "--picked-protein", "auto",
            pin_path,
        ]

    def percolate(self):
        """Run Percolator with propagated enzyme and search-input via checked subprocess."""
        perc_dir = pathlib.Path(self.folder) / "Percolator"
        perc_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(self.build_percolator_command(), check=True)
        for grp_name in self.group_metafiles:
            grp_pin = str(perc_dir / f"{self.folder}_{grp_name}_pin.txt")
            subprocess.run(
                self.build_percolator_command(pin_file=grp_pin, prefix=f"{self.filetype}_{grp_name}"),
                check=True,
            )
        return self
