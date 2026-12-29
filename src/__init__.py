# Copyright © 2021-2025 Eduardo Vieira de Souza
# Copyright © 2021-2025 Adriana Canedo
# Copyright © 2021-2025 Cristiano Valim Bizarro
# Copyright © 2025 Bruno Maestri A Becker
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

"""uProteInS package root.

Uses PEP 562 lazy attribute resolution to avoid circular imports with
``uProteInS.py`` and prevent eager imports of heavy plotting/ML/legacy
submodules whenever lightweight submodules like ``src.cli`` are imported.
"""

__all__ = ["uproteins", "run_workflow"]


def __getattr__(name: str):
    if name == "uproteins":
        from src.app import uproteins
        return uproteins
    if name == "run_workflow":
        from src.main import run_workflow
        return run_workflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
