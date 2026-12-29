# Copyright © 2025 CPBMF-Lab / uProteInS contributors
# Licensed under GPL-3.0-or-later

"""Contract 3 start-codon selection engine: Step A peptide admissibility & Step B ranking.

Separates:
- **Core published behavior (BUG-09A2, active by default):** canonical peptide normalization,
  peptide containment preventing downstream ORFs from truncating observed upstream MS peptides
  (Scientific Reports 2024 Methods, sentence 4), and single downstream initiator-M exclusion of
  upstream ATGs when no standard upstream peptide is observed.
- **Configurable conflict & ranking policies (METH-09, provisional defaults preserved until
  sign-off):** ``--start-priority`` (``published_atg_len_only`` [provisional default],
  ``proposed_atg_rbs_len``, ``rbs_overrides_atg``) and ``--dual-start-policy``
  (``prefer_full_cds_flag`` [provisional default], ``prefer_highest_evidence``,
  ``emit_both_proteoforms``), plus zero-match locus quarantine and conflict TSV logging.
"""

from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping, Sequence
from typing import Literal

import pandas as pd

from ...schema import ORFRecord, PeptideHit, SummaryRecord, normalize_peptide

RBS_THRESHOLD: float = -3.4535

StartPriorityPolicy = Literal[
    "published_atg_len_only",
    "proposed_atg_rbs_len",
    "rbs_overrides_atg",
]
DualStartPolicy = Literal[
    "prefer_full_cds_flag",
    "prefer_highest_evidence",
    "emit_both_proteoforms",
]

START_PRIORITY_POLICIES: tuple[StartPriorityPolicy, ...] = (
    "published_atg_len_only",
    "proposed_atg_rbs_len",
    "rbs_overrides_atg",
)
DUAL_START_POLICIES: tuple[DualStartPolicy, ...] = (
    "prefer_full_cds_flag",
    "prefer_highest_evidence",
    "emit_both_proteoforms",
)

PROVISIONAL_START_PRIORITY: StartPriorityPolicy = "published_atg_len_only"
PROVISIONAL_DUAL_START_POLICY: DualStartPolicy = "prefer_full_cds_flag"


@dataclasses.dataclass
class AdmissibilityResult:
    """Output of Contract 3 Step A peptide admissibility partitioning."""

    admissible: list[ORFRecord]
    dual_conflict: bool
    adm_conflict: bool
    quarantined: bool
    aux: list[ORFRecord]
    unmatched: list[PeptideHit]


@dataclasses.dataclass
class LocusSelection:
    """Resolved primary/emitted/auxiliary proteoforms for one genomic or transcript locus."""

    locus_key: str
    primary: ORFRecord | None
    emitted: list[ORFRecord]
    aux: list[ORFRecord]
    result: AdmissibilityResult
    primary_free_energy: float | None = None


def all_aa_occurrences(seq: str, pep: str) -> list[int]:
    """Return all 0-based AA start indices where ``pep`` occurs in ``seq`` (handles repeats)."""
    if not pep:
        return []
    starts: list[int] = []
    pos = 0
    while True:
        idx = seq.find(pep, pos)
        if idx == -1:
            return starts
        starts.append(idx)
        pos = idx + 1


def aa_idx_to_5prime_genome_coord(cand: ORFRecord, aa_idx: int) -> int:
    """1-based coding-strand 5'-most genomic coordinate of ``aa_idx`` ('+' increasing, '-' decreasing)."""
    if cand.strand == "+":
        return cand.genome_start + 3 * aa_idx
    return cand.genome_end - 3 * aa_idx


def evidence_rank_key(peps: Sequence[PeptideHit]) -> tuple[float, float, int]:
    """METH-09 conflict-policy evidence key (lower is stronger; missing/NaN mapped to 1.0):
    ``(min best_pep_qvalue, min best_posterior_error_prob, -sum(n_psms))``."""
    return (
        min(p.best_pep_qvalue for p in peps),
        min(p.best_posterior_error_prob for p in peps),
        -sum(p.n_psms for p in peps),
    )


def resolve_init_tier(
    candidates: Sequence[ORFRecord],
    p_init: Sequence[PeptideHit],
) -> tuple[list[ORFRecord], bool, list[ORFRecord]]:
    """METH-09 fail-closed resolution when downstream near-cognate initiator-M peptides exist.

    Returns ``(winners, multi_init_conflict, runner_up_init_cands)``.
    """
    hits_by_id: dict[str, list[PeptideHit]] = {
        c.orf_id: [
            p
            for p in p_init
            if c.start_codon != "ATG" and c.aa_seq.startswith(p.peptide_unmod)
        ]
        for c in candidates
    }
    active = [c for c in candidates if len(hits_by_id[c.orf_id]) > 0]
    if not active:
        raise AssertionError("p_init non-empty implies at least one near-cognate candidate matches")
    if len(active) == 1:
        return active, False, []
    max_cov = max(len(hits_by_id[c.orf_id]) for c in active)
    top_cov = [c for c in active if len(hits_by_id[c.orf_id]) == max_cov]
    best_ev = min(evidence_rank_key(hits_by_id[c.orf_id]) for c in top_cov)
    winners = [c for c in top_cov if evidence_rank_key(hits_by_id[c.orf_id]) == best_ev]
    winner_ids = {c.orf_id for c in winners}
    runner_ups = [c for c in active if c.orf_id not in winner_ids]
    return winners, True, runner_ups


def partition_admissible_candidates(
    candidates: Sequence[ORFRecord],
    locus_peptides: Sequence[PeptideHit],
    dual_start_policy: DualStartPolicy = PROVISIONAL_DUAL_START_POLICY,
) -> AdmissibilityResult:
    """Contract 3 Step A: BUG-09A2 core admissibility (Case 1 / single-init Case 2 active by default)
    + METH-09 conflict policies (multi-init Case 2, dual-start Case 3, zero-match quarantine)."""
    if dual_start_policy not in DUAL_START_POLICIES:
        raise ValueError(
            f"Unsupported dual_start_policy {dual_start_policy!r}; expected one of {DUAL_START_POLICIES}"
        )
    cand_list = list(candidates)
    if not cand_list:
        return AdmissibilityResult(
            admissible=[],
            dual_conflict=False,
            adm_conflict=True,
            quarantined=True,
            aux=[],
            unmatched=list(locus_peptides),
        )

    active_peps = [p for p in locus_peptides if p.is_locus_unique] or list(locus_peptides)
    c_longest = max(cand_list, key=lambda c: c.length_nt)

    p_std: list[PeptideHit] = []
    p_init: list[PeptideHit] = []
    unmatched: list[PeptideHit] = []

    for p in active_peps:
        pep = p.peptide_unmod
        longest_hits = all_aa_occurrences(c_longest.aa_seq, pep)
        if longest_hits:
            p.most_permissive_required_5prime_coord = aa_idx_to_5prime_genome_coord(
                c_longest, max(longest_hits)
            )
            p_std.append(p)
        elif pep.startswith("M") and any(
            c.start_codon != "ATG" and c.aa_seq.startswith(pep) for c in cand_list
        ):
            init_cands = [
                c for c in cand_list if c.start_codon != "ATG" and c.aa_seq.startswith(pep)
            ]
            p.most_permissive_required_5prime_coord = aa_idx_to_5prime_genome_coord(
                init_cands[0], 0
            )
            p_init.append(p)
        else:
            unmatched.append(p)

    # Case 1 / Case 4 (BUG-09A2 core): Standard peptides only (c_longest guaranteed admissible).
    if p_std and not p_init:
        admissible_std = [
            c
            for c in cand_list
            if all(len(all_aa_occurrences(c.aa_seq, p.peptide_unmod)) > 0 for p in p_std)
        ]
        if not admissible_std:
            raise AssertionError("Invariant violated: c_longest must contain all p_std")
        return AdmissibilityResult(
            admissible=admissible_std,
            dual_conflict=False,
            adm_conflict=False,
            quarantined=False,
            aux=[],
            unmatched=unmatched,
        )

    # Case 2: Downstream initiator-M peptide(s) ONLY (single-init = BUG-09A2; multi-init = METH-09).
    if p_init and not p_std:
        init_winners, multi_init_conflict, runner_ups = resolve_init_tier(cand_list, p_init)
        return AdmissibilityResult(
            admissible=init_winners,
            dual_conflict=multi_init_conflict,
            adm_conflict=multi_init_conflict,
            quarantined=False,
            aux=runner_ups,
            unmatched=unmatched,
        )

    # Case 3 (METH-09): Dual-start conflict (both standard upstream AND downstream initiator-M peptides).
    if p_std and p_init:
        admissible_std = [
            c
            for c in cand_list
            if all(len(all_aa_occurrences(c.aa_seq, p.peptide_unmod)) > 0 for p in p_std)
        ]
        if not admissible_std:
            raise AssertionError("Invariant violated: c_longest must contain all p_std")
        init_winners, multi_init_conflict, init_runners = resolve_init_tier(cand_list, p_init)
        init_winner_ids = {c.orf_id for c in init_winners}
        both = [c for c in admissible_std if c.orf_id in init_winner_ids]
        if both and not multi_init_conflict:
            return AdmissibilityResult(
                admissible=both,
                dual_conflict=False,
                adm_conflict=False,
                quarantined=False,
                aux=[],
                unmatched=unmatched,
            )
        if dual_start_policy == "prefer_full_cds_flag":
            return AdmissibilityResult(
                admissible=admissible_std,
                dual_conflict=True,
                adm_conflict=True,
                quarantined=False,
                aux=init_winners + init_runners,
                unmatched=unmatched,
            )
        if dual_start_policy == "prefer_highest_evidence":
            if evidence_rank_key(p_init) < evidence_rank_key(p_std):
                return AdmissibilityResult(
                    admissible=init_winners,
                    dual_conflict=True,
                    adm_conflict=True,
                    quarantined=False,
                    aux=admissible_std + init_runners,
                    unmatched=unmatched,
                )
            return AdmissibilityResult(
                admissible=admissible_std,
                dual_conflict=True,
                adm_conflict=True,
                quarantined=False,
                aux=init_winners + init_runners,
                unmatched=unmatched,
            )
        # "emit_both_proteoforms"
        return AdmissibilityResult(
            admissible=admissible_std,
            dual_conflict=True,
            adm_conflict=True,
            quarantined=False,
            aux=init_winners + init_runners,
            unmatched=unmatched,
        )

    # Zero matched peptides (METH-09): quarantine locus explicitly, never guess.
    return AdmissibilityResult(
        admissible=[],
        dual_conflict=False,
        adm_conflict=True,
        quarantined=True,
        aux=[],
        unmatched=unmatched,
    )


def start_priority_sort_key(
    start_codon: str | None,
    length_nt: int,
    free_energy: float | None,
    orf_id: str,
    policy: StartPriorityPolicy = PROVISIONAL_START_PRIORITY,
) -> tuple[int, ... | float | str]:
    """Contract 3 Step B sort key (ascending: smallest tuple ranks first).

    ``RBS_THRESHOLD = -3.4535`` kcal/mol; noise free energy (``>= -3.4535``) or missing
    ``free_energy is None`` sets ``has_valid_rbs = 0`` and ``rbs_strength = 0.0`` so noise
    can never override canonical ATG or length under any policy.
    """
    if policy not in START_PRIORITY_POLICIES:
        raise ValueError(
            f"Unsupported start_priority policy {policy!r}; expected one of {START_PRIORITY_POLICIES}"
        )
    is_atg = 1 if str(start_codon or "").upper() == "ATG" else 0
    has_valid_rbs = 1 if (free_energy is not None and float(free_energy) < RBS_THRESHOLD) else 0
    rbs_strength = -float(free_energy) if has_valid_rbs else 0.0
    length = int(length_nt)
    oid = str(orf_id)

    if policy == "published_atg_len_only":
        return (-is_atg, -length, -has_valid_rbs, -rbs_strength, oid)
    if policy == "proposed_atg_rbs_len":
        return (-is_atg, -has_valid_rbs, -length, -rbs_strength, oid)
    # "rbs_overrides_atg"
    return (-has_valid_rbs, -rbs_strength, -is_atg, -length, oid)


def rank_candidates(
    candidates: Sequence[ORFRecord],
    free_energies: Mapping[str, float | None] | None = None,
    policy: StartPriorityPolicy = PROVISIONAL_START_PRIORITY,
) -> list[ORFRecord]:
    """Rank candidate ``ORFRecord``s deterministically according to Step B ``policy``."""
    fe_map = free_energies or {}
    return sorted(
        candidates,
        key=lambda c: start_priority_sort_key(
            start_codon=c.start_codon,
            length_nt=c.length_nt,
            free_energy=fe_map.get(c.orf_id),
            orf_id=c.orf_id,
            policy=policy,
        ),
    )


def select_locus_proteoforms(
    locus_key: str,
    candidates: Sequence[ORFRecord],
    locus_peptides: Sequence[PeptideHit],
    free_energies: Mapping[str, float | None] | None = None,
    start_priority: StartPriorityPolicy = PROVISIONAL_START_PRIORITY,
    dual_start_policy: DualStartPolicy = PROVISIONAL_DUAL_START_POLICY,
) -> LocusSelection:
    """Execute full Contract 3 Step A -> Step B -> caller emission rules for one locus."""
    fe_map = free_energies or {}
    res = partition_admissible_candidates(
        candidates=candidates,
        locus_peptides=locus_peptides,
        dual_start_policy=dual_start_policy,
    )
    if res.quarantined or not res.admissible:
        return LocusSelection(
            locus_key=locus_key,
            primary=None,
            emitted=[],
            aux=[],
            result=res,
            primary_free_energy=None,
        )

    ranked_admissible = rank_candidates(res.admissible, free_energies=fe_map, policy=start_priority)
    ranked_aux = rank_candidates(res.aux, free_energies=fe_map, policy=start_priority)

    primary = dataclasses.replace(
        ranked_admissible[0],
        dual_start_conflict=res.dual_conflict,
        peptide_admissibility_conflict=res.adm_conflict,
    )
    emitted: list[ORFRecord] = [primary]
    aux_records: list[ORFRecord] = [
        dataclasses.replace(
            c,
            dual_start_conflict=res.dual_conflict,
            peptide_admissibility_conflict=res.adm_conflict,
        )
        for c in ranked_aux
    ]

    if res.dual_conflict and dual_start_policy == "emit_both_proteoforms":
        seen_ids = {primary.orf_id}
        for sec in aux_records:
            if sec.orf_id not in seen_ids:
                seen_ids.add(sec.orf_id)
                emitted.append(sec)

    return LocusSelection(
        locus_key=locus_key,
        primary=primary,
        emitted=emitted,
        aux=aux_records,
        result=res,
        primary_free_energy=fe_map.get(primary.orf_id),
    )


def summarize_selections(
    subset: str,
    selections: Sequence[LocusSelection],
) -> SummaryRecord:
    """Build a Contract 1 ``SummaryRecord`` separating unique loci from emitted proteoforms."""
    active = [s for s in selections if not s.result.quarantined and s.primary is not None]
    emitted_all = [rec for s in active for rec in s.emitted]
    valid_rbs = sum(
        1
        for s in active
        if s.primary_free_energy is not None and float(s.primary_free_energy) < RBS_THRESHOLD
    )
    dual_conflicts = sum(1 for s in active if s.result.dual_conflict)
    return SummaryRecord(
        subset=subset,
        unique_loci_count=len(active),
        proteoform_count=len(emitted_all),
        unique_aa_seq_count=len({rec.aa_seq for rec in emitted_all}),
        valid_rbs_loci_count=valid_rbs,
        dual_start_conflict_loci=dual_conflicts,
    )


def write_conflict_diagnostics(
    output_dir: str | pathlib.Path,
    selections: Sequence[LocusSelection],
) -> dict[str, pathlib.Path]:
    """Write Contract 3 diagnostic TSVs when conflicts, quarantines, or unmatched peptides occur."""
    out_root = pathlib.Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: dict[str, pathlib.Path] = {}

    conflict_rows = []
    quarantined_rows = []
    unmatched_rows = []

    for sel in selections:
        if sel.result.dual_conflict:
            for aux_rec in sel.aux:
                conflict_rows.append(
                    {
                        "locus_key": sel.locus_key,
                        "primary_orf_id": sel.primary.orf_id if sel.primary else "",
                        "aux_orf_id": aux_rec.orf_id,
                        "aux_start_codon": aux_rec.start_codon,
                        "aux_genome_start": aux_rec.genome_start,
                        "aux_genome_end": aux_rec.genome_end,
                        "aux_aa_seq": aux_rec.aa_seq,
                    }
                )
        if sel.result.quarantined:
            quarantined_rows.append(
                {
                    "locus_key": sel.locus_key,
                    "n_unmatched_peptides": len(sel.result.unmatched),
                    "unmatched_peptides": ",".join(p.peptide_unmod for p in sel.result.unmatched),
                }
            )
        for pep in sel.result.unmatched:
            unmatched_rows.append(
                {
                    "locus_key": sel.locus_key,
                    "peptide_unmod": pep.peptide_unmod,
                    "raw_variants": ",".join(pep.raw_variants),
                    "n_psms": pep.n_psms,
                    "best_pep_qvalue": pep.best_pep_qvalue,
                    "best_posterior_error_prob": pep.best_posterior_error_prob,
                }
            )

    if conflict_rows:
        p = out_root / "dual_start_conflicts.tsv"
        pd.DataFrame(conflict_rows).to_csv(p, sep="\t", index=False)
        written["dual_start_conflicts"] = p
    if quarantined_rows:
        p = out_root / "quarantined_unmatched_loci.tsv"
        pd.DataFrame(quarantined_rows).to_csv(p, sep="\t", index=False)
        written["quarantined_unmatched_loci"] = p
    if unmatched_rows:
        p = out_root / "unmatched_locus_peptides.tsv"
        pd.DataFrame(unmatched_rows).to_csv(p, sep="\t", index=False)
        written["unmatched_locus_peptides"] = p
    return written


__all__ = [
    "DUAL_START_POLICIES",
    "PROVISIONAL_DUAL_START_POLICY",
    "PROVISIONAL_START_PRIORITY",
    "RBS_THRESHOLD",
    "START_PRIORITY_POLICIES",
    "AdmissibilityResult",
    "DualStartPolicy",
    "LocusSelection",
    "StartPriorityPolicy",
    "aa_idx_to_5prime_genome_coord",
    "all_aa_occurrences",
    "evidence_rank_key",
    "normalize_peptide",
    "partition_admissible_candidates",
    "rank_candidates",
    "resolve_init_tier",
    "select_locus_proteoforms",
    "start_priority_sort_key",
    "summarize_selections",
    "write_conflict_diagnostics",
]
