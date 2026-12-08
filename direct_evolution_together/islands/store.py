"""Partitioned IslandState persistence, O(K) summary restore, and idempotent deploy splitting."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import os
import re

from django.db import close_old_connections, transaction
from django.utils import timezone as dj_timezone
from django.db.models import Count

from direct_evolution_together import mummy_ws
from direct_evolution_together.cppn import ensure_genome_uuid, sync_genome_counter
from direct_evolution_together.crowd_trust import SQLITE_SYNC_LOCK
from direct_evolution_together.environments import clamp_pop_for_task, default_pop_for_task, get_task_spec, normalize_task_id
from direct_evolution_together.islands.config import IslandConfig, compact_json, parse_lobby_goal_islands
from direct_evolution_together.islands.population import create_island_population, partition_population_into_islands
from direct_evolution_together.models import IslandMigrationPacket, IslandState, RoomEvolutionState

_FAST_ID_RE = re.compile(r'"id":(\d+)')


@contextmanager
def sqlite_atomic():
    """Refresh stale DB connections BEFORE opening an atomic SQLite transaction."""
    with SQLITE_SYNC_LOCK:
        close_old_connections()
        with transaction.atomic():
            yield


def build_lineage_from_genomes(genomes: list[dict], gen: int = 0) -> list[dict]:
    nodes: list[dict] = []
    for g in genomes:
        guuid = ensure_genome_uuid(g)
        if g.get("kind") == "populora":
            node: dict[str, object] = {
                "id": int(g["id"]),
                "uuid": guuid,
                "gen": gen,
                "parents": [int(p) for p in g.get("parents", [])],
                "op": str(g.get("op", "random")),
                "kind": "populora",
                "hash": str(g.get("hash", "")),
                "base_hash": str(g.get("base_hash", "")),
            }
        else:
            node = {
                "id": int(g["id"]),
                "uuid": guuid,
                "gen": gen,
                "parents": [int(p) for p in g.get("parents", [])],
                "op": str(g.get("op", "random")),
                "weights": g["weights"],
                "biases": g["biases"],
                "activations": g["activations"],
            }
        if isinstance(g.get("origin_island"), int):
            node["origin_island"] = int(g["origin_island"])
        if isinstance(g.get("origin_gen"), int):
            node["origin_gen"] = int(g["origin_gen"])
        nodes.append(node)
    return nodes


def island_state_defaults(doc: dict[str, object], *, state_json: str | None = None) -> dict[str, object]:
    raw = state_json if state_json is not None else str(doc.get("state_json") or compact_json(doc))
    defaults: dict[str, object] = {
        "generation": int(doc.get("generation", 0) or 0),
        "phase": str(doc.get("phase") or "voting")[:16],
        "sim_completed": int(doc.get("sim_completed", 0) or 0),
        "population_size": max(1, int(doc.get("population_size", 1) or 1)),
        "head_uuid": str(doc.get("head_uuid") or "")[:16],
        "migrants_sent": int(doc.get("migrants_sent", 0) or 0),
        "migrants_received": int(doc.get("migrants_received", 0) or 0),
        "state_json": raw,
    }
    if doc.get("best_score") is not None:
        defaults["best_score"] = float(doc["best_score"])  # type: ignore[arg-type]
    return defaults


def build_island_state_doc(
    genomes: list[dict],
    *,
    task: str = "image",
    generation: int = 0,
    phase: str | None = None,
    sim_completed: int = 0,
    best_score: float | None = None,
    migrants_sent: int = 0,
    migrants_received: int = 0,
) -> dict[str, object]:
    spec = get_task_spec(normalize_task_id(task))
    head_uuid = str(genomes[0].get("uuid") or "") if genomes and isinstance(genomes[0], dict) else ""
    doc: dict[str, object] = {
        "generation": int(generation),
        "phase": phase or ("simulating" if spec.sim_phase_enabled else "voting"),
        "sim_completed": int(sim_completed),
        "population_size": len(genomes),
        "head_uuid": head_uuid,
        "migrants_sent": int(migrants_sent),
        "migrants_received": int(migrants_received),
        "genomes": genomes,
        "lineage": build_lineage_from_genomes(genomes, gen=generation),
    }
    if best_score is not None:
        doc["best_score"] = float(best_score)
    return doc


def persist_island_state_row(
    room: str,
    goal: str,
    island_id: int,
    state_doc: dict[str, object],
    *,
    state_json: str | None = None,
) -> None:
    defaults = island_state_defaults(state_doc, state_json=state_json if state_json is not None else compact_json(state_doc))
    with SQLITE_SYNC_LOCK:
        close_old_connections()
        IslandState.objects.update_or_create(room=room, goal=goal, island_id=int(island_id), defaults=defaults)


def load_or_init_island(
    room: str,
    goal: str,
    island_id: int,
    *,
    task: str,
    pop_size: int,
    persist: bool = True,
) -> tuple[str, int]:
    """Load a persisted island from SQLite or lazily initialize a fresh deterministic one."""
    with SQLITE_SYNC_LOCK:
        close_old_connections()
        row = IslandState.objects.filter(room=room, goal=goal, island_id=island_id).first()
        pending = IslandMigrationPacket.objects.filter(
            room=room, goal=goal, dst_island=island_id, consumed=False
        ).count()
    if row is not None and row.state_json:
        if id_matches := _FAST_ID_RE.findall(row.state_json):
            sync_genome_counter(max(int(v) for v in id_matches))
        return row.state_json, pending

    genomes = create_island_population(task, pop_size, room=room, goal=goal, island_id=island_id)
    state_doc = build_island_state_doc(genomes, task=task, generation=0)
    state_json = compact_json(state_doc)
    if persist:
        persist_island_state_row(room, goal, island_id, state_doc, state_json=state_json)
    return state_json, pending


def flush_island_states() -> int:
    """Drain dirty per-island snapshots from Mummy and batch-upsert into ``IslandState``."""
    raw = mummy_ws.drain_dirty_island_states()
    if not raw or raw == "[]":
        return 0
    items = json.loads(raw)
    if not items:
        return 0
    now_ts = dj_timezone.now()
    objs = []
    for item in items:
        defaults = island_state_defaults(item, state_json=str(item.get("state_json") or "{}"))
        objs.append(
            IslandState(
                room=str(item["room"]),
                goal=str(item["goal"]),
                island_id=int(item["island_id"]),
                updated_at=now_ts,
                **defaults,
            )
        )
    with sqlite_atomic():
        IslandState.objects.bulk_create(
            objs,
            update_conflicts=True,
            unique_fields=["room", "goal", "island_id"],
            update_fields=[
                "generation",
                "phase",
                "sim_completed",
                "population_size",
                "head_uuid",
                "best_score",
                "migrants_sent",
                "migrants_received",
                "state_json",
                "updated_at",
            ],
        )
    return len(objs)


def restore_room_island_summaries(room: str) -> int:
    """Restore lightweight O(K) IslandSummary rows for ``room`` without loading ``state_json`` blobs."""
    with SQLITE_SYNC_LOCK:
        close_old_connections()
        rows = list(
            IslandState.objects.filter(room=room).values(
                "goal",
                "island_id",
                "generation",
                "phase",
                "sim_completed",
                "population_size",
                "head_uuid",
                "best_score",
                "migrants_sent",
                "migrants_received",
            )
        )
        inbox_rows = list(
            IslandMigrationPacket.objects.filter(room=room, consumed=False)
            .values("goal", "dst_island")
            .annotate(cnt=Count("id"))
        )

    inbox_map = {(str(r["goal"]), int(r["dst_island"])): int(r["cnt"]) for r in inbox_rows}
    by_goal: dict[str, list[dict[str, object]]] = {}
    max_pop, max_gen = 1, 0
    for r in rows:
        gname, iid = str(r["goal"]), int(r["island_id"])
        pop_sz, gen = max(1, int(r["population_size"] or 1)), max(0, int(r["generation"] or 0))
        max_pop, max_gen = max(max_pop, pop_sz), max(max_gen, gen)
        entry: dict[str, object] = {
            "island_id": iid,
            "generation": gen,
            "phase": str(r["phase"] or "voting"),
            "sim_completed": int(r["sim_completed"] or 0),
            "population_size": pop_sz,
            "head_uuid": str(r["head_uuid"] or ""),
            "migrants_sent": int(r["migrants_sent"] or 0),
            "migrants_received": int(r["migrants_received"] or 0),
            "pending_immigrants": inbox_map.get((gname, iid), 0),
        }
        if r["best_score"] is not None:
            entry["best_score"] = float(r["best_score"])
        by_goal.setdefault(gname, []).append(entry)

    for gname, summaries in by_goal.items():
        mummy_ws.restore_island_summaries(room, gname, compact_json(summaries))

    materialized = {(str(r["goal"]), int(r["island_id"])) for r in rows}
    for (gname, dst_iid), cnt in inbox_map.items():
        if (gname, dst_iid) not in materialized and cnt > 0:
            mummy_ws.update_island_inbox(room, gname, dst_iid, cnt, "")

    if rows:
        sync_genome_counter(len(rows) * max_pop * (max_gen + 2))
    return len(rows)


# lobby overrides & idempotent deploy split

def get_lobby_goal_island_overrides() -> dict[str, int]:
    raw = os.getenv("DET_LOBBY_GOAL_ISLANDS")
    if raw is None:
        from django.conf import settings as dj_settings

        raw = getattr(dj_settings, "LOBBY_GOAL_ISLANDS", "")
    return parse_lobby_goal_islands(raw)


def default_island_config_from_env() -> IslandConfig:
    from django.conf import settings as dj_settings

    base = IslandConfig.coerce(getattr(dj_settings, "DEFAULT_ISLAND_CONFIG", {}))
    return IslandConfig.from_mapping(
        {
            "migration_interval": os.getenv("DET_MIGRATION_INTERVAL"),
            "migration_count": os.getenv("DET_MIGRATION_COUNT"),
            "migration_frac": os.getenv("DET_MIGRATION_FRAC"),
            "migrant_selection": os.getenv("DET_MIGRANT_SELECTION"),
            "migrant_replacement": os.getenv("DET_MIGRANT_REPLACEMENT"),
            "migration_topology": os.getenv("DET_MIGRATION_TOPOLOGY"),
            "migration_direction": os.getenv("DET_MIGRATION_DIRECTION"),
            "migration_edges": os.getenv("DET_MIGRATION_EDGES"),
            "migration_mode": os.getenv("DET_MIGRATION_MODE"),
            "shard_strategy": os.getenv("DET_SHARD_STRATEGY"),
            "target_researchers_per_island": os.getenv("DET_TARGET_RESEARCHERS_PER_ISLAND"),
        },
        fallback=base,
    )


def get_lobby_goal_island_config(goal_name: str) -> IslandConfig | None:
    if (k := get_lobby_goal_island_overrides().get(goal_name)) and k > 1:
        return replace(default_island_config_from_env(), num_islands=k)
    return None


def _merge_lineage(existing_lineage: list[dict], island_genomes: list[dict], gen: int) -> list[dict]:
    by_id: dict[int, dict] = {
        int(n["id"]): n for n in existing_lineage if isinstance(n, dict) and isinstance(n.get("id"), int)
    }
    for node in build_lineage_from_genomes(island_genomes, gen=gen):
        by_id.setdefault(int(node["id"]), node)
    return list(by_id.values())


def split_goal_into_islands(
    room: str,
    goal_name: str,
    island_config: IslandConfig,
    *,
    default_pop_size: int | None = None,
) -> dict[str, object]:
    """Idempotently split an existing single-island goal into ``island_config.num_islands`` islands."""
    if not island_config.enabled:
        return {"status": "disabled", "room": room, "goal": goal_name, "num_islands": 1}

    with SQLITE_SYNC_LOCK:
        close_old_connections()
        row = RoomEvolutionState.objects.filter(room=room).first()
        existing_island_count = IslandState.objects.filter(room=room, goal=goal_name).count()
    if row is None:
        return {"status": "missing_room", "room": room, "goal": goal_name, "num_islands": island_config.num_islands}

    try:
        parsed = json.loads(row.state_json)
    except ValueError:
        return {"status": "invalid_state", "room": room, "goal": goal_name}
    goals = parsed.get("goals") if isinstance(parsed, dict) else None
    goal_doc = next((g for g in goals if isinstance(g, dict) and g.get("name") == goal_name), None) if isinstance(goals, list) else None
    if goal_doc is None:
        return {"status": "missing_goal", "room": room, "goal": goal_name, "num_islands": island_config.num_islands}

    cur_ic = IslandConfig.coerce(goal_doc.get("island_config") or (goal_doc.get("params") or {}).get("island_config"))
    if cur_ic.num_islands >= island_config.num_islands and existing_island_count > 0:
        return {"status": "already_sharded", "room": room, "goal": goal_name, "num_islands": cur_ic.num_islands}

    if id_matches := _FAST_ID_RE.findall(row.state_json):
        sync_genome_counter(max(int(v) for v in id_matches))

    task = normalize_task_id(str(goal_doc.get("task") or "image"))
    gen = max(0, int(goal_doc.get("generation", 0) or 0))
    phase = str(goal_doc.get("phase") or ("simulating" if get_task_spec(task).sim_phase_enabled else "voting"))
    sim_completed = max(0, int(goal_doc.get("sim_completed", 0) or 0))
    params = dict(goal_doc.get("params") or {}) if isinstance(goal_doc.get("params"), dict) else {}

    existing_genomes = [g for g in (goal_doc.get("genomes") or []) if isinstance(g, dict)]
    existing_lineage = [n for n in (goal_doc.get("lineage") or []) if isinstance(n, dict)]
    id_to_uuid = {int(g["id"]): ensure_genome_uuid(g) for g in existing_genomes if isinstance(g.get("id"), int)}
    for g in existing_genomes:
        ensure_genome_uuid(g)
    for node in existing_lineage:
        if not node.get("uuid"):
            gid = node.get("id")
            node["uuid"] = id_to_uuid[gid] if isinstance(gid, int) and gid in id_to_uuid else ensure_genome_uuid(node)

    pop_sz = clamp_pop_for_task(
        task, int(default_pop_size or len(existing_genomes) or goal_doc.get("island_pop_size") or default_pop_for_task(task))
    )
    island_pops = partition_population_into_islands(
        existing_genomes,
        island_config.num_islands,
        task=task,
        room=room,
        goal=goal_name,
        target_pop_size=pop_sz,
        mut_sigma=float(params.get("mut_sigma", 0.30)),
        crossover_rate=float(params.get("crossover_rate", 0.75)),
    )

    island_docs: list[tuple[int, dict[str, object], str]] = []
    for iid, isl_genomes in enumerate(island_pops):
        doc = build_island_state_doc(isl_genomes, task=task, generation=gen, phase=phase, sim_completed=sim_completed)
        if existing_lineage:
            doc["lineage"] = _merge_lineage(existing_lineage, isl_genomes, gen)
        island_docs.append((iid, doc, compact_json(doc)))

    ic_dict = island_config.to_dict()
    params["island_config"] = ic_dict
    goal_doc.update(params=params, island_config=ic_dict, island_pop_size=pop_sz, genomes=[], lineage=[])
    updated_room_json = compact_json(parsed)

    with sqlite_atomic():
        for iid, doc, raw_json in island_docs:
            IslandState.objects.update_or_create(
                room=room, goal=goal_name, island_id=iid, defaults=island_state_defaults(doc, state_json=raw_json)
            )
        RoomEvolutionState.objects.update_or_create(room=room, defaults={"state_json": updated_room_json})

    return {
        "status": "split",
        "room": room,
        "goal": goal_name,
        "generation": gen,
        "source_individuals": len(existing_genomes),
        "num_islands": island_config.num_islands,
        "island_pop_size": pop_sz,
        "topology": island_config.migration_topology,
        "selection": island_config.migrant_selection,
        "replacement": island_config.migrant_replacement,
        "migration_interval": island_config.migration_interval,
        "migration_count": island_config.migration_count,
    }


def ensure_lobby_goal_islands(*, default_pop_size: int | None = None) -> list[dict[str, object]]:
    """Enforce ``DET_LOBBY_GOAL_ISLANDS`` (e.g. ``Butterfly:4``) idempotently on the lobby DB."""
    return [
        split_goal_into_islands(
            "lobby", goal_name, replace(default_island_config_from_env(), num_islands=k), default_pop_size=default_pop_size
        )
        for goal_name, k in get_lobby_goal_island_overrides().items()
    ]
