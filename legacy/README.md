# Quarantined Legacy & Unreachable Modules (`CLN-02`)

Files in this directory were moved out of active `src/` via `git mv` during Phase 0
of the µProteInS refactoring (baseline `762beb0`, v1.4.2).

They are **quarantined rather than deleted** so historical paper analyses
(*Bioinformatics* 2022; *Scientific Reports* 2024) remain inspectable and
reproducible until maintainers confirm none of them are needed.

Categories quarantined here:
- Backup and dated snapshots (`*_backup.py`, `*_3008.py`)
- Unused duplicate implementations (`src/decoy_gen.py`, `src/f_translation.py`,
  `src/seqlib/contaminants.txt`)
- Unreachable GUI, scratch, and legacy workflow scripts (`proteins_gui.py`,
  `the_visualizer.py`, `results_new_approach.py`, `Digestion*.py`, `orthologs.py`,
  `teste_*.py`, `tst.py`, `working_runs.py`, etc.)
- Broken legacy modules containing undefined names or missing dependencies
  (`coverage.py`, `sequtils/postms.py`, `sequtils/homology/paralogues.py`)
