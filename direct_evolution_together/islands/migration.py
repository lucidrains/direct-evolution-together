"""Atomic cross-island migration mailbox dispatch, absorption, and telemetry."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math

from direct_evolution_together import mummy_ws
from direct_evolution_together.islands.config import IslandConfig, compact_json
from direct_evolution_together.islands.operators import integrate_immigrants, select_emigrants
from direct_evolution_together.islands.store import sqlite_atomic
from direct_evolution_together.islands.topologies import distribute_migrants_to_targets, resolve_migration_targets
from direct_evolution_together.models import IslandMigrationPacket

_OP_BASE_FITNESS = {"elite": 1_000_000.0, "mutation": 0.0, "crossover": -1.0}


@dataclass(frozen=True)
class MigrationOutcome:
    next_genomes: list[dict] | None
    brood_doc: dict | None
    best_score: float | None
    sent_count: int
    recv_count: int
    remaining_inbox: int
    event_json: str


def _eval_fitnesses(
    genomes: list[dict],
    scores: list[int],
    up_counts: list[int],
    eval_map: dict[str, dict],
    populora_fits: list[float] | None = None,
) -> list[float]:
    if populora_fits is not None and len(populora_fits) == len(genomes):
        return [float(v) for v in populora_fits]
    out: list[float] = []
    for i, g in enumerate(genomes):
        s_i = float(scores[i]) if i < len(scores) else 0.0
        u_i = float(up_counts[i]) if i < len(up_counts) else 0.0
        rec = eval_map.get(str(g.get("hash") or "")) if eval_map else None
        if isinstance(rec, dict):
            summ = rec.get("summary") or {}
            rv = summ.get("return", summ.get("primary_value"))
            try:
                fval = float(rv)
                if math.isfinite(fval):
                    out.append(fval + s_i * 25.0)
                    continue
            except (TypeError, ValueError):
                pass
        out.append(s_i + 0.1 * u_i)
    return out


def _proxy_next_gen_fitnesses(genomes: list[dict]) -> list[float]:
    n = max(1, len(genomes))
    return [_OP_BASE_FITNESS.get(str(g.get("op") or ""), -2.0) - (idx / n) * 0.01 for idx, g in enumerate(genomes)]


def _dispatch_emigrants(
    *,
    room: str,
    goal: str,
    island_id: int,
    next_gen: int,
    ic: IslandConfig,
    prev_genomes: list[dict],
    prev_fits: list[float],
    elite_frac: float,
    populora_descriptors: object,
    max_inbox: int,
) -> tuple[int, list[dict[str, int]]]:
    if not (ic.enabled and ic.migration_interval > 0 and next_gen > 0 and next_gen % ic.migration_interval == 0):
        return 0, []
    epoch = next_gen // ic.migration_interval
    em_indices = select_emigrants(prev_genomes, prev_fits, ic, elite_frac=elite_frac, descriptors=populora_descriptors)
    targets = resolve_migration_targets(island_id, ic, generation=next_gen, max_targets=max(ic.migration_count, 8))
    dispatches = distribute_migrants_to_targets([prev_genomes[i] for i in em_indices], targets, epoch=epoch)
    if not dispatches:
        return 0, []

    inbox_updates: list[tuple[int, int, int]] = []
    with sqlite_atomic():
        IslandMigrationPacket.objects.bulk_create(
            [
                IslandMigrationPacket(
                    room=room,
                    goal=goal,
                    src_island=int(island_id),
                    dst_island=int(dst),
                    src_generation=next_gen,
                    epoch=epoch,
                    strategy=ic.migrant_selection[:32],
                    topology=ic.migration_topology[:32],
                    genomes_json=compact_json(batch),
                )
                for dst, batch in dispatches
            ]
        )
        for dst, batch in dispatches:
            unconsumed = list(
                IslandMigrationPacket.objects.filter(room=room, goal=goal, dst_island=int(dst), consumed=False)
                .order_by("id")
                .values_list("id", flat=True)
            )
            if len(unconsumed) > max_inbox:
                IslandMigrationPacket.objects.filter(id__in=unconsumed[: len(unconsumed) - max_inbox]).delete()
                cnt = max_inbox
            else:
                cnt = len(unconsumed)
            inbox_updates.append((int(dst), cnt, len(batch)))

    sent_total = 0
    sent_summary: list[dict[str, int]] = []
    for dst, inbox_cnt, sent_n in inbox_updates:
        sent_total += sent_n
        sent_summary.append({"dst": dst, "count": sent_n})
        notice = compact_json(
            {
                "type": "island_migration",
                "direction": "inbound_queued",
                "goal": goal,
                "island_id": dst,
                "src_island": int(island_id),
                "count": sent_n,
                "pending_immigrants": inbox_cnt,
                "generation": next_gen,
                "topology": ic.migration_topology,
            }
        )
        mummy_ws.update_island_inbox(room, goal, dst, inbox_cnt, notice)
    return sent_total, sent_summary


def _pop_mailbox_immigrants(
    *,
    room: str,
    goal: str,
    island_id: int,
    next_gen: int,
    ic: IslandConfig,
    cap: int,
) -> tuple[list[dict[str, object]], int]:
    current_epoch = next_gen // max(1, ic.migration_interval) if ic.migration_interval > 0 else next_gen
    allow_absorb = ic.migration_mode != "sync_epoch" or (ic.migration_interval > 0 and next_gen % ic.migration_interval == 0)
    immigrants: list[dict[str, object]] = []
    with sqlite_atomic():
        base_qs = IslandMigrationPacket.objects.filter(
            room=room, goal=goal, dst_island=int(island_id), consumed=False
        ).order_by("id")
        if allow_absorb and cap > 0:
            absorb_qs = base_qs.filter(epoch__lte=current_epoch) if ic.migration_mode == "sync_epoch" else base_qs
            consumed_ids: list[int] = []
            for pkt in absorb_qs[: max(cap, 8)]:
                try:
                    g_list = json.loads(pkt.genomes_json)
                except ValueError:
                    g_list = []
                if isinstance(g_list, list):
                    immigrants.extend(
                        {"genome": mg, "src_island": int(pkt.src_island), "src_generation": int(pkt.src_generation)}
                        for mg in g_list
                        if isinstance(mg, dict)
                    )
                consumed_ids.append(pkt.id)
                if len(immigrants) >= cap:
                    break
            if consumed_ids:
                IslandMigrationPacket.objects.filter(id__in=consumed_ids).update(consumed=True, consumed_at_gen=next_gen)
        remaining = base_qs.count()
    return immigrants[:cap], remaining


def run_island_migration(
    *,
    room: str,
    goal: str,
    island_id: int,
    generation: int,
    ic: IslandConfig,
    prev_genomes: list[dict],
    next_genomes: list[dict] | None,
    scores: list[int],
    up_counts: list[int],
    eval_map: dict[str, dict],
    elite_frac: float,
    mut_sigma: float,
    populora_fits: list[float] | None = None,
    populora_descriptors: object = None,
    brood_doc: dict | None = None,
) -> MigrationOutcome:
    """Execute bounded O(m) emigration and atomic mailbox immigration for one island generation."""
    next_gen = int(generation) + 1
    prev_fits = _eval_fitnesses(prev_genomes, scores, up_counts, eval_map, populora_fits=populora_fits)
    best_score_f = max(prev_fits) if prev_fits else None

    sent_delta, sent_summary = _dispatch_emigrants(
        room=room,
        goal=goal,
        island_id=island_id,
        next_gen=next_gen,
        ic=ic,
        prev_genomes=prev_genomes,
        prev_fits=prev_fits,
        elite_frac=elite_frac,
        populora_descriptors=populora_descriptors,
        max_inbox=max(ic.migration_count * 6, 32),
    )

    target_len = len(next_genomes) if next_genomes is not None else int((brood_doc or {}).get("pop_size") or len(prev_genomes))
    cap = ic.effective_migration_count(target_len)
    if cap <= 0 and (ic.migration_count > 0 or ic.migration_frac > 0.0):
        fallback_n = ic.migration_count if ic.migration_count > 0 else round(target_len * ic.migration_frac)
        cap = max(1, min(int(fallback_n), max(1, target_len - 1)))
    batch_imm, remaining_inbox = _pop_mailbox_immigrants(
        room=room, goal=goal, island_id=island_id, next_gen=next_gen, ic=ic, cap=cap
    )

    updated_next, updated_brood = next_genomes, brood_doc
    replaced_slots: list[int] = []
    if batch_imm:
        if brood_doc is not None:
            pop_sz = max(1, int(brood_doc.get("pop_size") or target_len))
            fixed_map = {
                int(it["slot"]): it["genome"]
                for it in (brood_doc.get("fixed") or [])
                if isinstance(it, dict) and isinstance(it.get("genome"), dict)
            }
            brood_map = {int(b["slot"]): b for b in (brood_doc.get("broods") or []) if isinstance(b, dict)}
            slot_genomes = [
                fixed_map[s]
                if s in fixed_map
                else (
                    brood_map[s]["candidates"][0]
                    if s in brood_map and brood_map[s].get("candidates")
                    else prev_genomes[s % len(prev_genomes)]
                )
                for s in range(pop_sz)
                if s in fixed_map or (s in brood_map and brood_map[s].get("candidates")) or prev_genomes
            ]
            merged_slots, replaced_slots = integrate_immigrants(
                slot_genomes, _proxy_next_gen_fitnesses(slot_genomes), batch_imm, ic, elite_frac=elite_frac, mut_sigma=mut_sigma
            )
            if replaced_slots:
                for slot_idx in replaced_slots:
                    fixed_map[slot_idx] = merged_slots[slot_idx]
                    brood_map.pop(slot_idx, None)
                updated_brood = {
                    **brood_doc,
                    "fixed": [{"slot": s, "genome": fixed_map[s]} for s in sorted(fixed_map)],
                    "broods": [brood_map[s] for s in sorted(brood_map)],
                }
        elif next_genomes is not None:
            updated_next, replaced_slots = integrate_immigrants(
                next_genomes, _proxy_next_gen_fitnesses(next_genomes), batch_imm, ic, elite_frac=elite_frac, mut_sigma=mut_sigma
            )

    recv_delta = len(replaced_slots)
    src_counts = Counter(int(imm["src_island"]) for imm in batch_imm[:recv_delta])  # type: ignore[arg-type]
    recv_summary = [{"src": si, "count": c} for si, c in sorted(src_counts.items())]

    event_json = (
        compact_json(
            {
                "type": "island_migration",
                "goal": goal,
                "island_id": int(island_id),
                "generation": next_gen,
                "sent": sent_summary,
                "received": recv_summary,
                "pending_immigrants": remaining_inbox,
                "topology": ic.migration_topology,
                "direction": ic.migration_direction,
                "selection": ic.migrant_selection,
                "replacement": ic.migrant_replacement,
            }
        )
        if sent_delta > 0 or recv_delta > 0
        else ""
    )

    return MigrationOutcome(
        next_genomes=updated_next,
        brood_doc=updated_brood,
        best_score=best_score_f,
        sent_count=sent_delta,
        recv_count=recv_delta,
        remaining_inbox=remaining_inbox,
        event_json=event_json,
    )
