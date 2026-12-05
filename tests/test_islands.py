"""Essential framework tests for island-model evolution, sharding, scale, and deploy splitting."""

from __future__ import annotations

from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import socket

from django.core.management import call_command
import pytest
from websockets.sync.client import connect

from direct_evolution_together import mummy_ws, ws_bridge
from direct_evolution_together.config import reload_config
from direct_evolution_together.cppn import create_random_population, evolve_population
from direct_evolution_together.islands import (
    MIGRANT_INTEGRATION_REGISTRY,
    MIGRANT_SELECTION_REGISTRY,
    MIGRATION_TOPOLOGY_REGISTRY,
    IslandConfig,
    create_island_population,
    distribute_migrants_to_targets,
    integrate_immigrants,
    register_migrant_integrator,
    register_migrant_selector,
    register_migration_topology,
    resolve_migration_sources,
    resolve_migration_targets,
    select_emigrants,
)
from direct_evolution_together.models import IslandMigrationPacket, IslandState, RoomEvolutionState


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _decode_ws(raw) -> dict:
    if isinstance(raw, bytes):
        raw = gzip.decompress(raw).decode("utf-8")
    return json.loads(raw)


def _recv_until(ws, pred, timeout: float = 8.0) -> dict:
    while True:
        msg = _decode_ws(ws.recv(timeout=timeout))
        if pred(msg):
            return msg


@contextmanager
def _ws_server(**kwargs):
    mummy_ws.clear_state()
    port = _free_port()
    ws_bridge.start_ws_server(host="127.0.0.1", port=port, **kwargs)
    try:
        yield port
    finally:
        ws_bridge.stop_ws_server()


def test_island_migration_mechanics():
    # Directed topologies, exact inverses (including partial-row torus_2d), and O(m) fanout at K=250
    for topo, k in (
        ("ring_cw", 6),
        ("ring_ccw", 6),
        ("ring_bidirectional", 6),
        ("torus_2d", 10),
        ("hypercube", 8),
        ("star_hub", 6),
        ("star_out", 6),
        ("star_in", 6),
        ("chain", 6),
        ("chain_reverse", 6),
        ("random", 6),
    ):
        for direction in ("forward", "reverse", "bidirectional"):
            ic = IslandConfig(num_islands=k, migration_topology=topo, migration_direction=direction)
            for src in range(k):
                for dst in resolve_migration_targets(src, ic, generation=1, max_targets=k):
                    assert dst != src
                    assert src in resolve_migration_sources(dst, ic, generation=1, max_sources=k)

    # Distinct topology behavior (prevent silent fallback regressions) and canonical aliases
    assert resolve_migration_targets(0, IslandConfig(num_islands=6, migration_topology="star_hub")) == [1, 2, 3, 4, 5]
    assert resolve_migration_targets(0, IslandConfig(num_islands=8, migration_topology="hypercube")) == [1, 2, 4]
    assert resolve_migration_targets(5, IslandConfig(num_islands=6, migration_topology="chain")) == []
    assert IslandConfig.from_mapping({"migration_topology": "ring"}).migration_topology == "ring_cw"
    assert IslandConfig.from_mapping({"migration_topology": "star"}).migration_topology == "star_hub"
    assert IslandConfig.from_mapping({"migration_topology": "fully_connected"}).migration_topology == "all_to_all"

    custom = IslandConfig(num_islands=4, migration_topology="custom", migration_edges=((0, 2), (2, 1), (1, 0)))
    assert resolve_migration_targets(0, custom) == [2]
    assert resolve_migration_targets(2, IslandConfig(**{**custom.to_dict(), "migration_direction": "reverse"})) == [0]

    big = IslandConfig(num_islands=250, migration_topology="all_to_all", migration_count=3)
    dispatches = distribute_migrants_to_targets(
        [{"id": i} for i in range(3)], resolve_migration_targets(0, big, generation=4, max_targets=8), epoch=1
    )
    assert sum(len(batch) for _, batch in dispatches) == 3
    assert len(dispatches) <= 3

    # Selectors + integrators on CPPN & PopuLoRA (shared frozen base_hash across islands)
    cppn_pop = create_island_population("image", 12, room="r", goal="g", island_id=0)
    fits = [float(len(cppn_pop) - i) for i in range(len(cppn_pop))]
    for sel in MIGRANT_SELECTION_REGISTRY:
        picks = select_emigrants(cppn_pop, fits, IslandConfig(num_islands=4, migration_count=2, migrant_selection=sel))
        assert len(picks) == 2 and len(set(picks)) == 2
    for rep in MIGRANT_INTEGRATION_REGISTRY:
        ic = IslandConfig(num_islands=4, migration_count=2, migrant_replacement=rep)
        merged, slots = integrate_immigrants(
            cppn_pop, fits, [{"genome": cppn_pop[0], "src_island": 3, "src_generation": 2}], ic, elite_frac=0.2
        )
        assert len(merged) == len(cppn_pop) and len(slots) == 1
        assert merged[slots[0]]["origin_island"] == 3

    lora_0 = create_island_population("lunarlander", 4, room="rl", goal="ll", island_id=0)
    lora_1 = create_island_population("lunarlander", 4, room="rl", goal="ll", island_id=1)
    assert lora_0[0]["base_hash"] == lora_1[0]["base_hash"]
    merged_lora, slots_lora = integrate_immigrants(
        lora_0,
        [10.0, 5.0, 2.0, 1.0],
        [{"genome": lora_1[0], "src_island": 1, "src_generation": 1}],
        IslandConfig(num_islands=4, migration_count=1, migrant_replacement="crossover_inject"),
        elite_frac=0.25,
    )
    assert len(slots_lora) == 1 and merged_lora[slots_lora[0]]["base_hash"] == lora_0[0]["base_hash"]

    # Pluggable decorator registries
    try:
        @register_migration_topology("_test_hop2")
        def _hop2(island_id: int, num_islands: int, generation: int, **kw) -> list[int]:
            return [(island_id + 2) % num_islands]

        @register_migrant_selector("_test_last")
        def _last(genomes, fitnesses, count, **kw):
            return [len(genomes) - 1][:count]

        @register_migrant_integrator("_test_tail")
        def _tail(genomes, fitnesses, immigrants, **kw):
            out = list(genomes)
            out[-1] = {**immigrants[0]["genome"], "origin_island": immigrants[0]["src_island"]}
            return out, [len(out) - 1]

        ic_plug = IslandConfig(
            num_islands=5,
            migration_count=1,
            migration_topology="_test_hop2",
            migrant_selection="_test_last",
            migrant_replacement="_test_tail",
        )
        assert resolve_migration_targets(1, ic_plug) == [3]
        assert select_emigrants(cppn_pop, fits, ic_plug) == [len(cppn_pop) - 1]
    finally:
        MIGRATION_TOPOLOGY_REGISTRY.pop("_test_hop2", None)
        MIGRANT_SELECTION_REGISTRY.pop("_test_last", None)
        MIGRANT_INTEGRATION_REGISTRY.pop("_test_tail", None)


@pytest.mark.django_db(transaction=True)
def test_islands_sharding_switching_migration_and_scale(client, settings, monkeypatch, request):
    settings.EVOLVE_NOW_TOKEN = "test-tok"
    request.addfinalizer(reload_config)
    monkeypatch.setenv("DET_LARGE_POP", "1")
    reload_config()

    # 1. Sharding, zone interest isolation, explicit switching, and custom directed migration (0 -> 2 -> 1)
    resp = client.post(
        "/api/rooms/",
        data=json.dumps(
            {
                "name": "Iso Reef",
                "task": "image",
                "population_size": 8,
                "min_votes": 1,
                "num_islands": 3,
                "migration_interval": 1,
                "migration_count": 1,
                "migration_topology": "custom",
                "migration_edges": [[0, 2], [2, 1], [1, 0]],
                "migrant_selection": "elites",
                "migrant_replacement": "replace_worst",
                "shard_strategy": "least_loaded",
            }
        ),
        content_type="application/json",
    )
    assert resp.status_code == 200
    slug = resp.json()["slug"]

    with _ws_server(seed=True, evolve_token="test-tok", max_hot_islands=4, island_idle_evict_ms=60_000) as port:
        base_ws = f"ws://127.0.0.1:{port}/ws/chat/{slug}/"
        with (
            connect(f"{base_ws}?username=alice&cid=cid-a&evolve_token=test-tok") as ws_a,
            connect(f"{base_ws}?username=bob&cid=cid-b&evolve_token=test-tok") as ws_b,
        ):
            state_a = _recv_until(ws_a, lambda m: m.get("type") == "evolution_state")
            state_b = _recv_until(ws_b, lambda m: m.get("type") == "evolution_state")

            isl_a = state_a["goals"][0]["island_id"]
            isl_b = state_b["goals"][0]["island_id"]
            assert isl_a == 0 and isl_b != isl_a
            # Small archipelagos include lightweight inline island_strip
            assert len(state_a["goals"][0].get("island_strip") or []) == 3

            # Zone isolation: cursor on island 0 must NOT reach bob on island 1
            ws_a.send(json.dumps({"type": "cursor", "x": 0.4, "y": 0.6}))
            ws_b.send(json.dumps({"type": "select_island", "goal": "Iso Reef", "island_id": 2}))
            seen_b = []
            while True:
                msg = _decode_ws(ws_b.recv(timeout=8.0))
                seen_b.append(msg)
                g = msg.get("goal")
                if msg.get("type") == "goal_updated" and isinstance(g, dict) and g.get("island_id") == 2 and g.get("genomes"):
                    break
            assert not any(m.get("type") == "cursor" for m in seen_b)

            # Evolve island 0 -> emits migrant to island 2's mailbox
            ws_a.send(json.dumps({"type": "evolve_now", "goal": "Iso Reef", "island_id": 0, "token": "test-tok"}))
            ev_a = _recv_until(
                ws_a,
                lambda m: m.get("type") == "goal_updated"
                and m["goal"].get("island_id") == 0
                and m["goal"].get("generation") == 1,
            )["goal"]
            assert ev_a["migrants_sent"] == 1
            assert IslandMigrationPacket.objects.filter(room=slug, src_island=0, dst_island=2, consumed=False).exists()

            # Evolve island 2 -> absorbs island 0's migrant with provenance and forwards to island 1
            ws_b.send(json.dumps({"type": "evolve_now", "goal": "Iso Reef", "island_id": 2, "token": "test-tok"}))
            ev_b = _recv_until(
                ws_b,
                lambda m: m.get("type") == "goal_updated"
                and m["goal"].get("island_id") == 2
                and m["goal"].get("generation") == 1,
            )["goal"]
            assert ev_b["migrants_received"] == 1
            assert any(g.get("origin_island") == 0 for g in ev_b["genomes"])

            overview = client.get(f"/api/rooms/{slug}/islands/?goal=Iso+Reef").json()
            assert overview["num_islands"] == 3 and overview["total_researchers"] == 2

    # 2. 250 x 250 = 62,500 individuals: lazy O(1) creation, bounded-RAM LRU eviction, and lossless SQLite thaw
    big_resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Mega 250", "task": "image", "population_size": 250, "num_islands": 250}),
        content_type="application/json",
    )
    assert big_resp.status_code == 200
    big_slug = big_resp.json()["slug"]
    assert len(RoomEvolutionState.objects.get(room=big_slug).state_json) < 16_384
    assert IslandState.objects.filter(room=big_slug).count() == 1

    with _ws_server(seed=True, max_hot_islands=4, island_idle_evict_ms=60_000) as port:
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{big_slug}/?username=scout&cid=cid-scout") as ws:
            st0 = _recv_until(ws, lambda m: m.get("type") == "evolution_state")
            g0 = st0["goals"][0]
            if not g0.get("genomes"):
                g0 = _recv_until(
                    ws,
                    lambda m: m.get("type") == "goal_updated"
                    and m["goal"].get("island_id") == 0
                    and len(m["goal"].get("genomes") or []) == 250,
                )["goal"]
            head0 = g0["genomes"][0]["uuid"]
            assert len(g0["genomes"]) == 250
            # Large archipelagos omit island_strip to keep payloads O(1)
            assert "island_strip" not in g0

            for target_iid in (1, 2, 3, 4, 5):
                ws.send(json.dumps({"type": "select_island", "goal": "Mega 250", "island_id": target_iid}))
                upd = _recv_until(
                    ws,
                    lambda m, iid=target_iid: m.get("type") == "goal_updated"
                    and m["goal"].get("island_id") == iid
                    and len(m["goal"].get("genomes") or []) == 250,
                )
                assert len(upd["goal"]["genomes"]) == 250

            ov = client.get(f"/api/rooms/{big_slug}/islands/?goal=Mega+250&limit=8").json()
            assert ov["num_islands"] == 250 and ov["hot_count"] <= 4

            # Island 0 was evicted to SQLite; selecting it thaws the exact original population
            ws.send(json.dumps({"type": "select_island", "goal": "Mega 250", "island_id": 0}))
            thawed = _recv_until(
                ws,
                lambda m: m.get("type") == "goal_updated"
                and m["goal"].get("island_id") == 0
                and len(m["goal"].get("genomes") or []) == 250,
            )["goal"]
            assert thawed["genomes"][0]["uuid"] == head0


@pytest.mark.django_db(transaction=True)
def test_deploy_splits_butterfly_into_four_islands(client, settings, monkeypatch):
    monkeypatch.setenv("DET_LOBBY_GOAL_ISLANDS", "Butterfly:4")

    # Seed an evolved single-island gen-3 lobby Butterfly
    genomes = create_random_population(12)
    lineage = list(ws_bridge._build_lineage_from_genomes(genomes, gen=0))
    for gen in range(1, 4):
        genomes, _ = evolve_population(genomes, [12 - i for i in range(len(genomes))], [1] * len(genomes), pop_size=12)
        lineage.extend(ws_bridge._build_lineage_from_genomes(genomes, gen=gen))
    orig_uuids = {g["uuid"]: g["weights"] for g in genomes}

    lobby_doc = {
        "default_params": {"max_votes_per_user": 20, "min_votes": 5, "mut_sigma": 0.3, "elite_frac": 0.2, "crossover_rate": 0.75, "brood_size": 1},
        "goals": [
            {
                "name": "Butterfly",
                "task": "image",
                "generation": 3,
                "genomes": genomes,
                "lineage": lineage,
                "params": {"max_votes_per_user": 20, "min_votes": 5, "mut_sigma": 0.3, "elite_frac": 0.2, "crossover_rate": 0.75, "brood_size": 1},
                "phase": "voting",
                "sim_completed": 0,
            }
        ],
    }
    RoomEvolutionState.objects.update_or_create(room="lobby", defaults={"state_json": json.dumps(lobby_doc)})

    # Run deploy split command twice -> first splits losslessly, second is idempotent no-op
    call_command("split_goal_islands", from_env=True)
    rows = list(IslandState.objects.filter(room="lobby", goal="Butterfly").order_by("island_id"))
    assert [r.island_id for r in rows] == [0, 1, 2, 3]
    assert all(r.generation == 3 and r.population_size == 12 for r in rows)

    preserved: dict[str, object] = {}
    for r in rows:
        doc = json.loads(r.state_json)
        assert len(doc["genomes"]) == 12 and len(doc["lineage"]) >= len(lineage)
        for g in doc["genomes"]:
            if g["uuid"] in orig_uuids:
                preserved[g["uuid"]] = g["weights"]
    assert preserved == orig_uuids

    # Permalink for an original evolved founder resolves to its island (including Island 0!)
    island0_doc = json.loads(rows[0].state_json)
    island0_uuid = next(g["uuid"] for g in island0_doc["genomes"] if g["uuid"] in orig_uuids)
    perm = client.get(f"/api/individuals/{island0_uuid}/")
    assert perm.status_code == 200 and perm.json()["island_id"] == 0 and perm.json()["num_islands"] == 4
    perm_html = client.get(f"/i/{island0_uuid}/").content.decode("utf-8")
    assert '<script id="det-initial-island" type="application/json">"0"</script>' in perm_html

    # Idempotent re-run leaves rows untouched
    call_command("split_goal_islands", from_env=True)
    assert IslandState.objects.filter(room="lobby", goal="Butterfly").count() == 4

    # Fresh DB boot seeds Butterfly with 4 islands and leaves other lobby goals single-island
    IslandState.objects.all().delete()
    RoomEvolutionState.objects.all().delete()
    with _ws_server(seed=True):
        lobby_state = json.loads(RoomEvolutionState.objects.get(room="lobby").state_json)
        by_name = {g["name"]: g for g in lobby_state["goals"]}
        assert IslandConfig.coerce(by_name["Butterfly"]["params"].get("island_config")).num_islands == 4
        assert all(
            IslandConfig.coerce(g["params"].get("island_config")).num_islands == 1
            for name, g in by_name.items()
            if name != "Butterfly"
        )

    # Verify fabfile deploy wires the default env & split command
    fab = (Path(__file__).resolve().parents[1] / "fabfile.py").read_text()
    assert "DET_LOBBY_GOAL_ISLANDS" in fab and "split_goal_islands --from-env" in fab
