from contextlib import contextmanager
import gzip
import io
import json
import os
import socket
import subprocess
import zipfile

import pytest
import torch
from websockets.sync.client import connect

from direct_evolution_together import mummy_ws, ws_bridge
from direct_evolution_together.cppn import CPPN, create_random_population, evolve_population
from direct_evolution_together.models import ChatMessage
from direct_evolution_together.ws_bridge import (
    flush_pending_messages,
    seed_from_db,
    start_ws_server,
    stop_ws_server,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _decode_ws_message(raw):
    if isinstance(raw, bytes):
        raw = gzip.decompress(raw).decode("utf-8")
    return json.loads(raw)


def _recv_until(ws, target_type: str, timeout: float = 5.0) -> dict:
    while True:
        msg = _decode_ws_message(ws.recv(timeout=timeout))
        if msg.get("type") == target_type:
            return msg


@contextmanager
def _ws_server(**kwargs):
    mummy_ws.clear_state()
    port = _free_port()
    start_ws_server(host="127.0.0.1", port=port, **kwargs)
    try:
        yield port
    finally:
        stop_ws_server()


@pytest.mark.django_db
def test_http_pages_health_and_subpath(client, settings):
    assert client.get("/health/").json() == {"status": "ok"}

    lobby_html = client.get("/").content.decode()
    assert "direct-evolution-together" in lobby_html
    assert 'id="reset-btn"' not in lobby_html
    assert "10.1145/1357054.1357328" in lobby_html

    priv = client.get("/p/p-testroom1/?pop=24&max_votes=7&sigma=0.45&elite_frac=0.20&crossover=0.60")
    assert priv.status_code == 200
    priv_html = priv.content.decode()
    assert "Start a goal" in priv_html
    assert 'id="det-initial-pop" type="application/json">24<' in priv_html
    assert 'id="det-initial-max-votes" type="application/json">7<' in priv_html
    assert 'id="det-initial-sigma" type="application/json">"0.45"<' in priv_html
    assert 'id="det-initial-elite" type="application/json">"0.20"<' in priv_html
    assert 'id="det-initial-crossover" type="application/json">"0.60"<' in priv_html

    settings.SUBPATH = "/evolver"
    settings.WS_VIA_PROXY = True
    sub_html = client.get("/p/p-demo123/").content.decode()
    assert '"/evolver"' in sub_html
    assert '<script id="det-ws-via-proxy" type="application/json">true</script>' in sub_html
    assert 'href="/evolver/"' in sub_html
    assert 'href="/evolver/"' in client.get("/reset/").content.decode()


@pytest.mark.django_db
def test_create_room_api_names_and_renders_header(client):
    resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Neon Orchid", "description": "Glowing flowers"}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    room = resp.json()
    assert room["slug"] == "neon-orchid"
    assert room["url"] == "/p/neon-orchid/"

    html = client.get(room["url"]).content.decode()
    assert "Neon Orchid" in html
    assert "Glowing flowers" in html

    duplicate = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Neon Orchid"}),
        content_type="application/json",
    ).json()
    assert duplicate["slug"] == "neon-orchid-2"

    reserved = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Lobby"}),
        content_type="application/json",
    ).json()
    assert reserved["slug"] != "lobby"

    assert (
        client.post(
            "/api/rooms/",
            data=json.dumps({"name": "  "}),
            content_type="application/json",
        ).status_code
        == 400
    )


def test_cppn_evolution_and_export_bundle(client, tmp_path):
    net = CPPN.random(42)
    restored = CPPN.from_dict(net.to_dict())
    coords = torch.tensor([[0.25, -0.5, 0.559, 1.0]])
    assert net.render(32).shape == (32, 32, 3)
    assert torch.allclose(net(coords), restored(coords), atol=5e-3)

    pop = create_random_population()
    assert len(pop) == 30
    scores = [-2, 0, 3, 1] + [0] * 26
    ups = [0, 0, 3, 1] + [0] * 26
    next_pop, top_score = evolve_population(pop, scores, ups, mut_sigma=0.3)
    assert top_score == 3 and len(next_pop) == 30
    assert next_pop[0]["weights"] == pop[2]["weights"] and next_pop[0]["op"] == "elite"
    assert next_pop[1]["weights"] == pop[3]["weights"] and next_pop[1]["op"] == "elite"

    resp = client.post(
        "/export/bundle/",
        data=json.dumps({"goal": "Butterfly", "generation": 2, "index": 3, "genome": net.to_dict()}),
        content_type="application/json",
    )
    assert resp.status_code == 200
    assert 'filename="butterfly_g2_3.zip"' in resp["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        assert set(zf.namelist()) == {"butterfly_g2_3/weights.pt", "butterfly_g2_3/run.py"}
        zf.extractall(tmp_path)

    extracted_dir = tmp_path / "butterfly_g2_3"
    proc = subprocess.run(
        ["uv", "run", "--no-project", "run.py"],
        cwd=extracted_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Voila!" in proc.stdout
    assert (extracted_dir / "out.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.django_db(transaction=True)
def test_e2e_chat_persistence_cursor_and_evolution():
    ChatMessage.objects.bulk_create(
        [ChatMessage(room="histroom", username="seed", message=f"m-{i}") for i in range(105)]
    )
    with _ws_server(seed=True, pop_size=12, max_votes=2) as port:
        seed_from_db(default_pop_size=12, default_max_votes=2)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/histroom/?username=viewer") as v:
            hist = _recv_until(v, "history")
            assert len(hist["messages"]) == 100
            assert hist["messages"][0]["message"] == "m-5"

        mummy_ws.set_round_config(2, 150)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as a1:
            assert _recv_until(a1, "identity")["username"] == "alice"
            evo0 = _recv_until(a1, "evolution_state")
            assert [g["name"] for g in evo0["goals"]] == [
                "Butterfly",
                "Galaxy",
                "Creature",
                "Lunar Lander",
                "Snake",
                "Microduck",
                "Unitree Go2",
                "SO-102 Arm",
                "HalfCheetah",
                "CartPole",
            ]
            by_name = {g["name"]: g for g in evo0["goals"]}
            assert evo0["goals"][0]["name"] == "Butterfly"
            assert evo0["goals"][0]["task"] == "image"
            assert evo0["goals"][0]["min_votes"] == 2
            assert len(evo0["goals"][0]["genomes"]) == 12
            assert by_name["Lunar Lander"]["task"] == "lunarlander"
            assert by_name["Lunar Lander"]["phase"] == "simulating"
            assert by_name["Lunar Lander"]["sim_phase_enabled"] is True
            assert by_name["Lunar Lander"]["min_votes"] == 2
            assert by_name["Lunar Lander"]["elite_frac"] == 0.25
            assert len(by_name["Lunar Lander"]["genomes"]) == 12
            assert by_name["Microduck"]["task"] == "microduck"
            assert by_name["Microduck"]["phase"] == "simulating"
            assert by_name["Microduck"]["sim_phase_enabled"] is True
            assert by_name["Microduck"]["elite_frac"] == 0.25
            assert len(by_name["Microduck"]["genomes"]) == 8
            assert by_name["Unitree Go2"]["task"] == "unitree_go2"
            assert by_name["Unitree Go2"]["phase"] == "simulating"
            assert by_name["Unitree Go2"]["sim_phase_enabled"] is True
            assert by_name["Unitree Go2"]["elite_frac"] == 0.25
            assert len(by_name["Unitree Go2"]["genomes"]) == 8
            assert by_name["SO-102 Arm"]["task"] == "so101"
            assert by_name["SO-102 Arm"]["phase"] == "simulating"
            assert by_name["SO-102 Arm"]["sim_phase_enabled"] is True
            assert by_name["SO-102 Arm"]["elite_frac"] == 0.25
            assert len(by_name["SO-102 Arm"]["genomes"]) == 8
            assert by_name["HalfCheetah"]["task"] == "halfcheetah"
            assert by_name["HalfCheetah"]["min_votes"] == 2
            assert by_name["HalfCheetah"]["elite_frac"] == 0.05
            assert len(by_name["HalfCheetah"]["genomes"]) == 12
            assert by_name["CartPole"]["task"] == "cartpole"
            assert by_name["CartPole"]["min_votes"] == 2
            assert by_name["CartPole"]["elite_frac"] == 0.0
            assert len(by_name["CartPole"]["genomes"]) == 12

            with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as a2:
                assert _recv_until(a2, "identity")["username"] == "alice-2"
                _recv_until(a2, "evolution_state")

                # Chat persists to SQLite across connections
                a1.send(json.dumps({"type": "chat", "message": "hello e2e"}))
                assert _recv_until(a2, "chat")["message"] == "hello e2e"
                flush_pending_messages()
                assert ChatMessage.objects.filter(room="lobby", message="hello e2e").exists()

                # Cursor broadcast + rename + close cleanup
                a1.send(json.dumps({"type": "cursor", "x": 0.4, "y": 0.7, "visible": True, "goal": "Butterfly"}))
                cur = _recv_until(a2, "cursor")
                assert cur["username"] == "alice" and cur["goal"] == "Butterfly"
                a1.send(json.dumps({"type": "rename", "username": "Alice"}))
                assert _recv_until(a2, "cursor_leave")["username"] == "alice"
                a1.send(json.dumps({"type": "rename", "username": "alice"}))
                _recv_until(a1, "identity")

                # Per-user vote cap (2) + throttle + flip + unvote reclaim + countdown -> gen 1
                a1.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 0, "vote": 1}))
                assert _recv_until(a1, "votes_updated")["total_votes"] == 1
                a1.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 1, "vote": 1}))
                _recv_until(a1, "votes_updated")
                a1.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 2, "vote": 1}))
                assert _recv_until(a1, "vote_throttled")["max_votes_per_user"] == 2
                a1.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 0, "vote": 1}))
                _recv_until(a1, "votes_updated")

                a2.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 2, "vote": 1}))
                upd = _recv_until(a1, "goal_updated", timeout=5.0)
                assert upd["goal"]["generation"] == 1
                assert upd["goal"]["lineage_total"] == 24
                assert len(upd["goal"]["lineage"]) < 24

                a1.send(json.dumps({"type": "lineage_all", "goal": "Butterfly"}))
                full = _recv_until(a1, "lineage_all")
                assert len(full["lineage"]) == 24


def test_ws_gzip_state_and_lazy_lineage():
    with _ws_server(seed=False, pop_size=6) as port:
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=gz&gzip=1") as ws:
            saw_binary = False
            while True:
                raw = ws.recv(timeout=10)
                if isinstance(raw, bytes):
                    saw_binary = True
                msg = _decode_ws_message(raw)
                if msg.get("type") == "evolution_state":
                    break
            assert saw_binary

            md_goal = next(g for g in msg["goals"] if g["task"] == "microduck")
            assert md_goal["task"] == "microduck"
            assert md_goal["lineage_total"] == len(md_goal["lineage"]) == 6
            assert all(node.get("kind") == "populora" and "adapters" not in node for node in md_goal["lineage"])

            goal = next(g for g in msg["goals"] if g["task"] == "image")
            assert goal["lineage_total"] == len(goal["lineage"]) == 6
            assert all("weights" not in node for node in goal["lineage"])

            ws.send(json.dumps({"type": "lineage_all", "goal": goal["name"]}))
            full = _recv_until(ws, "lineage_all")
            assert full["goal"] == goal["name"]
            assert full["lineage_total"] == len(full["lineage"]) == 6
            assert all("weights" in node for node in full["lineage"])


@pytest.mark.django_db(transaction=True)
def test_e2e_private_room_ga_and_admin_reset(client, monkeypatch, settings):
    with _ws_server(seed=False, pop_size=12, max_votes=3, admin_password="top-secret-pw") as port:
        mummy_ws.set_round_config(1, 150)
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port

        # Private room accepts custom pop & GA params while lobby ignores create_goal & reset_goal
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=pub") as pub,
            connect(
                f"ws://127.0.0.1:{port}/ws/chat/p-priv1/?username=bob&goal=Lotus&pop=8&max_votes=4&sigma=0.50&elite_frac=0.25&crossover=0.40"
            ) as priv,
        ):
            _recv_until(pub, "evolution_state")
            p_evo = _recv_until(priv, "evolution_state")
            lotus = p_evo["goals"][0]
            assert lotus["name"] == "Lotus" and lotus["population_size"] == 8
            assert lotus["max_votes_per_user"] == 4
            assert abs(lotus["mutation_sigma"] - 0.50) < 1e-6
            assert abs(lotus["elite_frac"] - 0.25) < 1e-6
            assert abs(lotus["crossover_rate"] - 0.40) < 1e-6

            priv.send(json.dumps({
                "type": "create_goal", "goal": "Beetle", "population_size": 6,
                "max_votes_per_user": 5, "mutation_sigma": 0.25, "elite_frac": 0.20, "crossover_rate": 0.90,
            }))
            beetle = {g["name"]: g for g in _recv_until(priv, "evolution_state")["goals"]}["Beetle"]
            assert beetle["population_size"] == 6 and beetle["max_votes_per_user"] == 5

            # Named private rooms (no p- prefix) start empty and accept goals
            with connect(f"ws://127.0.0.1:{port}/ws/chat/named-room/?username=carol") as named:
                assert _recv_until(named, "evolution_state")["goals"] == []
                named.send(json.dumps({"type": "create_goal", "goal": "Fern", "population_size": 4}))
                assert [g["name"] for g in _recv_until(named, "evolution_state")["goals"]] == ["Fern"]

            # Evolve lobby Butterfly -> gen 1
            pub.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "index": 0, "vote": 1}))
            assert _recv_until(pub, "goal_updated", timeout=5.0)["goal"]["generation"] == 1

            # Unauthenticated WS reset_goal is ignored
            pub.send(json.dumps({"type": "reset_goal", "goal": "Butterfly"}))
            with pytest.raises(TimeoutError):
                _recv_until(pub, "goal_updated", timeout=0.15)

            # Admin reset requires DET_ADMIN_PASSWORD (503 unset, 403 bad, 200 valid + IPC)
            monkeypatch.delenv("DET_ADMIN_PASSWORD", raising=False)
            assert client.post("/api/reset/", data=json.dumps({"password": "x"}), content_type="application/json").status_code == 503

            monkeypatch.setenv("DET_ADMIN_PASSWORD", "top-secret-pw")
            assert client.post("/api/reset/", data=json.dumps({"password": "bad"}), content_type="application/json").status_code == 403
            assert client.post("/reset/", {"room": "lobby", "goal": "Butterfly", "password": "bad"}).status_code == 403

            assert client.post(
                "/api/reset/",
                data=json.dumps({"password": "top-secret-pw", "room": "lobby", "goal": "Butterfly"}),
                content_type="application/json",
            ).status_code == 200
            assert _recv_until(pub, "goal_updated", timeout=3.0)["goal"]["generation"] == 0

            # Also verify separate uvicorn -> Mummy loopback HTTP bridge path
            monkeypatch.setattr(ws_bridge, "is_running", lambda: False)
            assert client.post(
                "/api/reset/",
                data=json.dumps({"password": "top-secret-pw", "room": "p-priv1", "goal": "Lotus"}),
                content_type="application/json",
            ).status_code == 200
            assert _recv_until(priv, "goal_updated", timeout=3.0)["goal"]["generation"] == 0


def test_cli_and_dotenv(tmp_path, monkeypatch):
    from direct_evolution_together.cli import check_nim_toolchain, open_browser_when_ready
    from direct_evolution_together.settings import load_dotenv

    assert check_nim_toolchain()[0] is True
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda url, new=0: opened.append((url, new)) or True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        t = open_browser_when_ready("0.0.0.0", srv.getsockname()[1], timeout=2.0)
        t.join(timeout=2.0)
    assert len(opened) == 1

    (tmp_path / ".env").write_text('# c\nDET_TEST_K="from_file"\nDET_TEST_E="no"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DET_TEST_K", raising=False)
    monkeypatch.setenv("DET_TEST_E", "yes")
    load_dotenv()
    assert os.environ.pop("DET_TEST_K", None) == "from_file"
    assert os.environ["DET_TEST_E"] == "yes"


def test_cppn_no_regression_on_ties_and_empty_likes():
    torch.manual_seed(7)
    pop = create_random_population(pop_size=12)
    parent_ids = {g["id"] for g in pop}

    # 4 candidates tied at top score (+1, 1 up) even though elite_frac=0.20 -> target_elites=2
    scores = [1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    ups = [1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    next_pop, top_score = evolve_population(pop, scores, ups, pop_size=12, elite_frac=0.20)
    assert top_score == 1 and len(next_pop) == 12
    for slot, src_idx in enumerate((0, 1, 5, 8)):
        assert next_pop[slot]["op"] == "elite"
        assert next_pop[slot]["weights"] == pop[src_idx]["weights"]
        assert next_pop[slot]["id"] != pop[src_idx]["id"]
        assert next_pop[slot]["id"] not in parent_ids

    # Empty-liked round (only downvotes + neutral zeros) must still preserve neutral elites
    neg_scores = [-2, -1, 0, 0, -1, -3, -1, -2, -1, -1, -2, -1]
    neg_ups = [0] * 12
    after_neg, neg_top = evolve_population(pop, neg_scores, neg_ups, pop_size=12, elite_frac=0.20)
    assert neg_top == 0 and len(after_neg) == 12
    assert after_neg[0]["op"] == "elite" and after_neg[0]["weights"] == pop[2]["weights"]
    assert after_neg[1]["op"] == "elite" and after_neg[1]["weights"] == pop[3]["weights"]

    # Multi-generation deterministic vision-style scorer must have 0 top-score regressions
    def vision_score(genome_dict):
        rgb = CPPN.from_dict(genome_dict).render(16).float() / 255.0
        sym = 1.0 - float(torch.abs(rgb - torch.flip(rgb, dims=[1])).mean())
        contrast = float(rgb.std())
        return sym + 0.5 * contrast

    torch.manual_seed(11)
    cur = create_random_population(pop_size=16)
    best_history = []
    for _ in range(15):
        vscores = [vision_score(g) for g in cur]
        best_now = max(vscores)
        if best_history:
            assert best_now >= best_history[-1] - 1e-6
        best_history.append(best_now)
        ranked = sorted(range(len(cur)), key=lambda i: -vscores[i])
        disc_scores = [0] * len(cur)
        disc_ups = [0] * len(cur)
        for i in ranked[:4]:
            disc_scores[i] = 1
            disc_ups[i] = 1
        for i in ranked[-6:]:
            disc_scores[i] = -1
        cur, _ = evolve_population(cur, disc_scores, disc_ups, pop_size=16)


def test_ws_voting_threshold_and_generation_guard():
    with _ws_server(seed=False, pop_size=10, max_votes=20) as port:
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as ws:
            evo = _recv_until(ws, "evolution_state")
            butterfly = next(g for g in evo["goals"] if g["name"] == "Butterfly")
            assert butterfly["min_votes"] == 5
            assert butterfly["max_votes_per_user"] == 20

            # 5 downvotes alone meet candidate count (5/10) but NOT likedCandidates >= 1
            for idx in range(5):
                ws.send(json.dumps({
                    "type": "cast_vote",
                    "goal": "Butterfly",
                    "generation": 0,
                    "index": idx,
                    "vote": -1,
                }))
                upd = _recv_until(ws, "votes_updated")
            assert upd["voted_candidates"] == 5
            assert upd["liked_candidates"] == 0
            assert upd["countdown_ms"] == 0

            # Flipping 1 downvote to an upvote triggers countdown
            ws.send(json.dumps({
                "type": "cast_vote",
                "goal": "Butterfly",
                "generation": 0,
                "index": 0,
                "vote": 1,
            }))
            started = _recv_until(ws, "votes_updated")
            assert started["voted_candidates"] == 5
            assert started["liked_candidates"] == 1
            assert started["countdown_ms"] > 0

        # Fast countdown run to verify generation evolution + stale-generation vote guard
        mummy_ws.set_round_config(5, 80)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=bob") as bob:
            _recv_until(bob, "evolution_state")
            for idx in range(5):
                bob.send(json.dumps({
                    "type": "cast_vote",
                    "goal": "Butterfly",
                    "generation": 0,
                    "index": idx,
                    "vote": 1 if idx == 0 else -1,
                }))
            ev1 = _recv_until(bob, "goal_updated", timeout=3.0)
            assert ev1["goal"]["generation"] == 1

            # Stale generation=0 vote must be dropped cleanly
            bob.send(json.dumps({
                "type": "cast_vote",
                "goal": "Butterfly",
                "generation": 0,
                "index": 1,
                "vote": 1,
            }))
            with pytest.raises(TimeoutError):
                _recv_until(bob, "votes_updated", timeout=0.2)

            # Matching generation=1 vote succeeds
            bob.send(json.dumps({
                "type": "cast_vote",
                "goal": "Butterfly",
                "generation": 1,
                "index": 1,
                "vote": 1,
            }))
            v_ok = _recv_until(bob, "votes_updated")
            assert v_ok["total_votes"] == 1 and v_ok["liked_candidates"] == 1

    # Public CPPN image room always lets one researcher vote up to required quorum (>= minVotes)
    with _ws_server(seed=False, pop_size=24, min_votes=20, max_votes=5) as port:
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=solo") as ws_solo:
            evo = _recv_until(ws_solo, "evolution_state")
            galaxy = next(g for g in evo["goals"] if g["name"] == "Galaxy")
            assert galaxy["min_votes"] == 20
            assert galaxy["max_votes_per_user"] == 20
            mummy_ws.set_round_config(20, 60)
            for idx in range(20):
                ws_solo.send(json.dumps({
                    "type": "cast_vote",
                    "goal": "Galaxy",
                    "generation": 0,
                    "index": idx,
                    "vote": 1 if idx == 0 else -1,
                }))
                _recv_until(ws_solo, "votes_updated")
            gen1 = _recv_until(ws_solo, "goal_updated", timeout=3.0)
            assert gen1["goal"]["name"] == "Galaxy" and gen1["goal"]["generation"] == 1


@pytest.mark.django_db(transaction=True)
def test_deploy_restart_restores_and_rebroadcasts_state():
    mummy_ws.clear_state()
    port1 = _free_port()
    ws_bridge.start_ws_server(host="127.0.0.1", port=port1, seed=True, pop_size=8, max_votes=4)
    try:
        mummy_ws.set_round_config(1, 60)
        with (
            connect(f"ws://127.0.0.1:{port1}/ws/chat/lobby/?username=alice") as lob1,
            connect(f"ws://127.0.0.1:{port1}/ws/chat/p-deploy1/?username=bob&goal=Orchid&pop=6&sigma=0.45") as priv1,
        ):
            _recv_until(lob1, "evolution_state")
            _recv_until(priv1, "evolution_state")
            lob1.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            lob_ev1 = _recv_until(lob1, "goal_updated", timeout=3.0)["goal"]
            assert lob_ev1["generation"] == 1

            priv1.send(json.dumps({"type": "cast_vote", "goal": "Orchid", "generation": 0, "index": 1, "vote": 1}))
            priv_ev1 = _recv_until(priv1, "goal_updated", timeout=3.0)["goal"]
            assert priv_ev1["generation"] == 1
            saved_bfly_id = lob_ev1["genomes"][0]["id"]
            saved_bfly_weights = lob_ev1["genomes"][0]["weights"]
            saved_orchid_id = priv_ev1["genomes"][0]["id"]
            saved_orchid_weights = priv_ev1["genomes"][0]["weights"]
    finally:
        ws_bridge.stop_ws_server()
        mummy_ws.clear_state()

    # Boot fresh server instance (simulating post-deploy restart)
    port2 = _free_port()
    ws_bridge.start_ws_server(host="127.0.0.1", port=port2, seed=True, pop_size=8, max_votes=4)
    try:
        with (
            connect(f"ws://127.0.0.1:{port2}/ws/chat/lobby/?username=alice") as lob2,
            connect(f"ws://127.0.0.1:{port2}/ws/chat/p-deploy1/?username=bob&goal=Orchid&pop=6&sigma=0.45") as priv2,
        ):
            lob_evo = _recv_until(lob2, "evolution_state")
            bfly2 = next(g for g in lob_evo["goals"] if g["name"] == "Butterfly")
            assert bfly2["generation"] == 1
            assert bfly2["lineage_total"] == 16
            assert bfly2["genomes"][0]["id"] == saved_bfly_id
            assert bfly2["genomes"][0]["weights"] == saved_bfly_weights

            priv_evo = _recv_until(priv2, "evolution_state")
            orchid2 = next(g for g in priv_evo["goals"] if g["name"] == "Orchid")
            assert orchid2["generation"] == 1
            assert orchid2["lineage_total"] == 12
            assert abs(orchid2["mutation_sigma"] - 0.45) < 1e-6
            assert orchid2["genomes"][0]["id"] == saved_orchid_id
            assert orchid2["genomes"][0]["weights"] == saved_orchid_weights

            # Evolve gen 1 -> gen 2 after restart and verify genome IDs never collide
            mummy_ws.set_round_config(1, 60)
            lob2.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 1, "index": 0, "vote": 1}))
            lob_ev2 = _recv_until(lob2, "goal_updated", timeout=3.0)["goal"]
            assert lob_ev2["generation"] == 2
            assert lob_ev2["genomes"][0]["id"] > max(saved_bfly_id, saved_orchid_id)
    finally:
        ws_bridge.stop_ws_server()
        mummy_ws.clear_state()


@pytest.mark.django_db(transaction=True)
def test_admin_clear_lobby_goal_and_private_room(client, monkeypatch, settings):
    from direct_evolution_together.models import RoomEvolutionState

    mummy_ws.clear_state()
    port = _free_port()
    ws_bridge.start_ws_server(
        host="127.0.0.1",
        port=port,
        seed=True,
        pop_size=6,
        max_votes=4,
        admin_password="pw-clear",
    )
    try:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        monkeypatch.setenv("DET_ADMIN_PASSWORD", "pw-clear")
        mummy_ws.set_round_config(1, 50)

        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as lob,
            connect(f"ws://127.0.0.1:{port}/ws/chat/p-clr1/?username=bob&goal=Lotus&pop=5") as priv,
        ):
            _recv_until(lob, "evolution_state")
            _recv_until(priv, "evolution_state")

            # Evolve Butterfly and Galaxy on lobby to gen 1, plus Lotus in private room to gen 1
            for gname in ("Butterfly", "Galaxy"):
                lob.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 0, "vote": 1}))
                assert _recv_until(lob, "goal_updated", timeout=3.0)["goal"]["generation"] == 1
            priv.send(json.dumps({"type": "cast_vote", "goal": "Lotus", "generation": 0, "index": 0, "vote": 1}))
            assert _recv_until(priv, "goal_updated", timeout=3.0)["goal"]["generation"] == 1

            # Clear ONLY Butterfly on lobby; Galaxy remains at gen 1
            resp = client.post(
                "/api/clear/",
                data=json.dumps({"password": "pw-clear", "room": "lobby", "goal": "Butterfly"}),
                content_type="application/json",
            )
            assert resp.status_code == 200
            upd = _recv_until(lob, "goal_updated", timeout=3.0)["goal"]
            assert upd["name"] == "Butterfly" and upd["generation"] == 0

            # Clear entire lobby via /api/clear/ (room="lobby", goal="")
            resp_all = client.post(
                "/api/clear/",
                data=json.dumps({"password": "pw-clear", "room": "lobby"}),
                content_type="application/json",
            )
            assert resp_all.status_code == 200
            lob_cleared = _recv_until(lob, "evolution_state", timeout=3.0)
            assert all(g["generation"] == 0 for g in lob_cleared["goals"])

            # Clear private room state via separate-process loopback HTTP path
            monkeypatch.setattr(ws_bridge, "is_running", lambda: False)
            resp_priv = client.post(
                "/api/clear/",
                data=json.dumps({"password": "pw-clear", "room": "p-clr1"}),
                content_type="application/json",
            )
            assert resp_priv.status_code == 200
            priv_cleared = _recv_until(priv, "evolution_state", timeout=3.0)
            assert priv_cleared["goals"] == []
            assert not RoomEvolutionState.objects.filter(room="p-clr1").exists()

            # Reset page renders quick-select room target
            reset_html = client.get("/reset/").content.decode()
            assert "Front Lobby" in reset_html and "Clear Room State" in reset_html
    finally:
        ws_bridge.stop_ws_server()
        mummy_ws.clear_state()


@pytest.mark.django_db
def test_weight_upload_validation_and_population_cap(client):
    from django.core.files.uploadedfile import SimpleUploadedFile

    from direct_evolution_together.cppn import save_cppn_bytes
    from direct_evolution_together.models import Room, RoomEvolutionState

    valid_net = CPPN.random(101)
    valid_pt = save_cppn_bytes(valid_net.to_dict())

    # 1. Corrupt .pt, unsupported extension, and zip without .pt must fail compatibility check
    for bad_file in (
        SimpleUploadedFile("corrupt.pt", b"not-a-pytorch-checkpoint"),
        SimpleUploadedFile("notes.txt", valid_pt),
        SimpleUploadedFile("bad.zip", b"not-a-zip"),
    ):
        r = client.post("/api/weights/validate/", {"weights": [bad_file]})
        assert r.status_code == 400 and r.json()["ok"] is False

    empty_zip_buf = io.BytesIO()
    with zipfile.ZipFile(empty_zip_buf, "w") as zf:
        zf.writestr("readme.txt", "hello")
    r_no_pt = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("empty.zip", empty_zip_buf.getvalue())]},
    )
    assert r_no_pt.status_code == 400 and "no .pt" in r_no_pt.json()["error"]

    # 2. Wrong architecture / wrong shape / NaN weights / invalid activation codes must fail
    wrong_arch_buf = io.BytesIO()
    torch.save({"model": torch.nn.Linear(4, 3).state_dict()}, wrong_arch_buf)
    r_arch = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("linear.pt", wrong_arch_buf.getvalue())]},
    )
    assert r_arch.status_code == 400 and "Incompatible network architecture" in r_arch.json()["error"]

    wrong_shape_sd = {k: v.clone() for k, v in valid_net.state_dict().items()}
    wrong_shape_sd["layers.0.weight"] = torch.zeros(8, 4)
    wrong_shape_buf = io.BytesIO()
    torch.save({"model": wrong_shape_sd}, wrong_shape_buf)
    r_shape = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("wrong_shape.pt", wrong_shape_buf.getvalue())]},
    )
    assert r_shape.status_code == 400 and "Incompatible shape" in r_shape.json()["error"]

    nan_sd = {k: v.clone() for k, v in valid_net.state_dict().items()}
    nan_sd["layers.1.bias"][0] = float("nan")
    nan_buf = io.BytesIO()
    torch.save({"model": nan_sd}, nan_buf)
    r_nan = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("nan.pt", nan_buf.getvalue())]},
    )
    assert r_nan.status_code == 400 and "NaN or Inf" in r_nan.json()["error"]

    bad_act_sd = {k: v.clone() for k, v in valid_net.state_dict().items()}
    bad_act_sd["activations"][0] = 99
    bad_act_buf = io.BytesIO()
    torch.save({"model": bad_act_sd}, bad_act_buf)
    r_act = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("bad_act.pt", bad_act_buf.getvalue())]},
    )
    assert r_act.status_code == 400 and "Activation codes out of range" in r_act.json()["error"]

    # 3. Zip containing macOS resource forks (__MACOSX / ._weights.pt) ignores junk and loads real .pt
    mac_zip_buf = io.BytesIO()
    with zipfile.ZipFile(mac_zip_buf, "w") as zf:
        zf.writestr("__MACOSX/strain_a/._weights.pt", b"appledouble-junk")
        zf.writestr("strain_a/._weights.pt", b"appledouble-junk")
        zf.writestr("strain_a/weights.pt", valid_pt)
    r_mac = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("strain_a.zip", mac_zip_buf.getvalue())]},
    )
    assert r_mac.status_code == 200
    mac_json = r_mac.json()
    assert mac_json["ok"] is True and len(mac_json["strains"]) == 1
    assert mac_json["strains"][0]["label"] == "strain_a"
    assert mac_json["strains"][0]["genome"]["weights"] == valid_net.to_dict()["weights"]

    # 4. Population size boundary checks: uploaded count allowed up to population_size, rejected above
    r_full = client.post(
        "/api/rooms/",
        {
            "name": "Full Seeded Dish",
            "population_size": "3",
            "weights": [SimpleUploadedFile(f"s{i}.pt", valid_pt) for i in range(3)],
        },
    )
    assert r_full.status_code == 200
    full_json = r_full.json()
    assert full_json["seeded"] == 3
    assert full_json["population_size"] == 3
    saved_full = json.loads(RoomEvolutionState.objects.get(room="full-seeded-dish").state_json)
    assert len(saved_full["goals"][0]["genomes"]) == 3
    assert all(g["op"] == "seed" for g in saved_full["goals"][0]["genomes"])

    r_cap = client.post(
        "/api/rooms/",
        {
            "name": "Overfull Dish",
            "population_size": "3",
            "weights": [SimpleUploadedFile(f"s{i}.pt", valid_pt) for i in range(4)],
        },
    )
    assert r_cap.status_code == 400
    assert "cannot exceed total population size" in r_cap.json()["error"]
    assert not Room.objects.filter(name="Overfull Dish").exists()
    assert not RoomEvolutionState.objects.filter(room="overfull-dish").exists()

    # Out-of-range population sizes (2 and 1025) are rejected explicitly
    for bad_pop in ("2", "1025", "abc"):
        r_pop = client.post(
            "/api/rooms/",
            {
                "name": "Bad Pop Dish",
                "population_size": bad_pop,
                "weights": [SimpleUploadedFile("s0.pt", valid_pt)],
            },
        )
        assert r_pop.status_code == 400
        assert not Room.objects.filter(name="Bad Pop Dish").exists()

    # 5. Server-side large-file, zip-bomb, internal .pt bomb, and entry-flood protections
    huge_pt = b"x" * (160 * 1024)  # > 128 KB per-checkpoint limit
    r_huge_val = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("huge.pt", huge_pt)]},
    )
    assert r_huge_val.status_code == 400
    assert "exceeds the 128 KB size limit" in r_huge_val.json()["error"]

    r_huge_room = client.post(
        "/api/rooms/",
        {"name": "Huge Dish", "weights": [SimpleUploadedFile("huge.pt", huge_pt)]},
    )
    assert r_huge_room.status_code == 400
    assert "exceeds the 128 KB size limit" in r_huge_room.json()["error"]
    assert not Room.objects.filter(name="Huge Dish").exists()

    # Oversized HTTP request body (> 4 MB Content-Length) rejected with 413 pre-multipart
    r_oversized_req = client.post(
        "/api/weights/validate/",
        data=b"0" * 32,
        content_type="multipart/form-data; boundary=xyz",
        CONTENT_LENGTH=str(5 * 1024 * 1024),
    )
    assert r_oversized_req.status_code == 413
    assert "exceeds the 4 MB maximum request size" in r_oversized_req.json()["error"]

    # Outer .zip decompression bomb: tiny compressed zip (< 2 KB) expanding to 512 KB .pt
    zip_bomb_buf = io.BytesIO()
    with zipfile.ZipFile(zip_bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb/weights.pt", b"\x00" * (512 * 1024))
    assert len(zip_bomb_buf.getvalue()) < 4096
    r_zip_bomb = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("bomb.zip", zip_bomb_buf.getvalue())]},
    )
    assert r_zip_bomb.status_code == 400
    assert "exceeds the 128 KB size limit" in r_zip_bomb.json()["error"]

    # Inner .pt zip decompression bomb: tiny .pt zip (< 2 KB) expanding to 512 KB internally
    pt_bomb_buf = io.BytesIO()
    with zipfile.ZipFile(pt_bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("archive/data/0", b"\x00" * (512 * 1024))
    assert len(pt_bomb_buf.getvalue()) < 4096
    r_pt_bomb = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("inner_bomb.pt", pt_bomb_buf.getvalue())]},
    )
    assert r_pt_bomb.status_code == 400
    assert "decompressed size exceeds the 256 KB safety limit" in r_pt_bomb.json()["error"]

    # Zip archive entry-count flood (> 256 entries) and nested .zip rejected
    flood_buf = io.BytesIO()
    with zipfile.ZipFile(flood_buf, "w") as zf:
        for idx in range(270):
            zf.writestr(f"junk/f{idx}.txt", b"a")
    r_flood = client.post(
        "/api/weights/validate/",
        {"weights": [SimpleUploadedFile("flood.zip", flood_buf.getvalue())]},
    )
    assert r_flood.status_code == 400
    assert "too many entries" in r_flood.json()["error"]


@pytest.mark.django_db(transaction=True)
def test_e2e_download_weights_reseed_new_room_and_evolve(client, monkeypatch):
    from django.core.files.uploadedfile import SimpleUploadedFile

    with _ws_server(seed=True, pop_size=8, max_votes=4) as port:
        mummy_ws.set_round_config(2, 60)

        # Step 1: Run a full 5-generation evolution in /lobby ("Butterfly"), archiving 2 strains along the way
        saved_gen2_genome = None
        saved_gen5_genome = None
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=archivist") as a_lob,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=breeder") as b_lob,
        ):
            lob_evo = _recv_until(a_lob, "evolution_state")
            _recv_until(b_lob, "evolution_state")
            cur_goal = {g["name"]: g for g in lob_evo["goals"]}["Butterfly"]
            assert cur_goal["generation"] == 0

            for expected_next_gen in range(1, 6):
                gen = cur_goal["generation"]
                a_lob.send(json.dumps({
                    "type": "cast_vote", "goal": "Butterfly", "generation": gen, "index": 0, "vote": 1,
                }))
                _recv_until(a_lob, "votes_updated")
                b_lob.send(json.dumps({
                    "type": "cast_vote", "goal": "Butterfly", "generation": gen, "index": 1, "vote": 1,
                }))
                cur_goal = _recv_until(a_lob, "goal_updated", timeout=4.0)["goal"]
                _recv_until(b_lob, "goal_updated", timeout=4.0)
                assert cur_goal["generation"] == expected_next_gen

                if expected_next_gen == 2:
                    # Save individual #1 midway through the run at Generation 2
                    saved_gen2_genome = cur_goal["genomes"][0]
                elif expected_next_gen == 5:
                    # Save individual #2 at the end of the 5-generation run (Generation 5)
                    saved_gen5_genome = cur_goal["genomes"][2]

            assert saved_gen2_genome is not None
            assert saved_gen5_genome is not None

            # Step 2: Export one as a .zip bundle (/export/bundle/) and one as raw .pt (/export/weights/)
            bundle_resp = client.post(
                "/export/bundle/",
                data=json.dumps({
                    "goal": "Butterfly",
                    "generation": 2,
                    "index": 0,
                    "genome": saved_gen2_genome,
                }),
                content_type="application/json",
            )
            assert bundle_resp.status_code == 200

            weights_resp = client.post(
                "/export/weights/",
                data=json.dumps({
                    "goal": "Butterfly",
                    "generation": 5,
                    "index": 2,
                    "genome": saved_gen5_genome,
                }),
                content_type="application/json",
            )
            assert weights_resp.status_code == 200

            # Step 3: Validate both archived downloads via /api/weights/validate/ (live UI preview path)
            val_resp = client.post(
                "/api/weights/validate/",
                {
                    "weights": [
                        SimpleUploadedFile("butterfly_g2_0.zip", bundle_resp.content),
                        SimpleUploadedFile("butterfly_g5_2.pt", weights_resp.content),
                    ]
                },
            )
            assert val_resp.status_code == 200
            preview_strains = val_resp.json()["strains"]
            assert [s["label"] for s in preview_strains] == ["butterfly_g2_0", "butterfly_g5_2"]
            assert preview_strains[0]["genome"]["weights"] == saved_gen2_genome["weights"]
            assert preview_strains[1]["genome"]["weights"] == saved_gen5_genome["weights"]

            # Step 4: Create a new room reseeded with the 2 archived strains (< pop_size=6)
            create_resp = client.post(
                "/api/rooms/",
                {
                    "name": "Petri Reseed",
                    "description": "Reseeded from Gen 2 & Gen 5 Butterfly strains",
                    "population_size": "6",
                    "max_votes_per_user": "4",
                    "mutation_sigma": "0.35",
                    "elite_frac": "0.35",
                    "crossover_rate": "0.80",
                    "weights": [
                        SimpleUploadedFile("butterfly_g2_0.zip", bundle_resp.content),
                        SimpleUploadedFile("butterfly_g5_2.pt", weights_resp.content),
                    ],
                },
            )
            assert create_resp.status_code == 200
            room_data = create_resp.json()
            assert room_data["ok"] is True
            assert room_data["slug"] == "petri-reseed"
            assert room_data["seeded"] == 2
            assert room_data["population_size"] == 6
            assert room_data["url"] == "/p/petri-reseed/"

            # Share the newly created room URL in chat and verify broadcast preserves full URL & room path
            invite_msg = "Reseeded Gen 2 + Gen 5 strains at http://127.0.0.1:8000/p/petri-reseed/ (/p/petri-reseed/)!"
            a_lob.send(json.dumps({"type": "chat", "message": invite_msg}))
            chat_evt = _recv_until(b_lob, "chat")
            assert chat_evt["username"] == "archivist"
            assert chat_evt["message"] == invite_msg

        page_html = client.get(room_data["url"]).content.decode()
        app_js = client.get("/assets/app.js").content.decode("utf-8")
        assert "Petri Reseed" in page_html
        assert "seed-dropzone" in page_html
        assert "Seed (S)" in page_html
        assert "appendLinkifiedText" in app_js
        assert "chat-link" in page_html

        # Step 5: Join the newly created room over WebSocket; verify Gen 0 has 2 seeded + 4 random = 6 total
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/petri-reseed/?username=alice") as a_ws,
            connect(f"ws://127.0.0.1:{port}/ws/chat/petri-reseed/?username=bob") as b_ws,
        ):
            reseed_evo = _recv_until(a_ws, "evolution_state")
            _recv_until(b_ws, "evolution_state")
            assert len(reseed_evo["goals"]) == 1
            dish = reseed_evo["goals"][0]
            assert dish["name"] == "Petri Reseed"
            assert dish["generation"] == 0
            assert dish["population_size"] == 6
            assert len(dish["genomes"]) == 6

            g0, g1 = dish["genomes"][0], dish["genomes"][1]
            assert g0["op"] == "seed" and g0["parents"] == []
            assert g1["op"] == "seed" and g1["parents"] == []
            assert g0["weights"] == saved_gen2_genome["weights"]
            assert g0["biases"] == saved_gen2_genome["biases"]
            assert g0["activations"] == saved_gen2_genome["activations"]
            assert g1["weights"] == saved_gen5_genome["weights"]
            assert g1["biases"] == saved_gen5_genome["biases"]
            assert g1["activations"] == saved_gen5_genome["activations"]
            assert all(g["op"] == "random" for g in dish["genomes"][2:])

            # Step 6: Collaboratively vote on the 2 seeded strains to evolve Gen 0 -> Gen 1
            a_ws.send(json.dumps({
                "type": "cast_vote", "goal": "Petri Reseed", "generation": 0, "index": 0, "vote": 1,
            }))
            _recv_until(a_ws, "votes_updated")
            b_ws.send(json.dumps({
                "type": "cast_vote", "goal": "Petri Reseed", "generation": 0, "index": 1, "vote": 1,
            }))
            gen1 = _recv_until(a_ws, "goal_updated", timeout=4.0)["goal"]
            assert gen1["generation"] == 1
            assert len(gen1["genomes"]) == 6
            seed_ids = {g0["id"], g1["id"]}
            elites = [g for g in gen1["genomes"] if g["op"] == "elite"]
            assert len(elites) >= 2
            assert {tuple(elites[0]["weights"]), tuple(elites[1]["weights"])} == {
                tuple(saved_gen2_genome["weights"]),
                tuple(saved_gen5_genome["weights"]),
            }
            assert all(set(e["parents"]) <= seed_ids for e in elites[:2])

            a_ws.send(json.dumps({"type": "lineage_all", "goal": "Petri Reseed"}))
            full_lin = _recv_until(a_ws, "lineage_all")
            gen0_ops = [n["op"] for n in full_lin["lineage"] if n["gen"] == 0]
            assert gen0_ops.count("seed") == 2 and gen0_ops.count("random") == 4

        # Step 7: Also verify separate-process (uvicorn + ws_server) DB handoff on init_room
        monkeypatch.setattr(ws_bridge, "is_running", lambda: False)
        async_resp = client.post(
            "/api/rooms/",
            {
                "name": "Async Dish",
                "population_size": "4",
                "weights": [SimpleUploadedFile("butterfly_g2_0.zip", bundle_resp.content)],
            },
        )
        assert async_resp.status_code == 200
        with connect(f"ws://127.0.0.1:{port}/ws/chat/async-dish/?username=carol") as c_ws:
            async_evo = _recv_until(c_ws, "evolution_state", timeout=4.0)
            async_goal = async_evo["goals"][0]
            assert async_goal["name"] == "Async Dish"
            assert len(async_goal["genomes"]) == 4
            assert async_goal["genomes"][0]["op"] == "seed"
            assert async_goal["genomes"][0]["weights"] == saved_gen2_genome["weights"]
            assert all(g["op"] == "random" for g in async_goal["genomes"][1:])


def test_cartpole_substrate_js_python_parity_and_convergence():
    from pathlib import Path
    import random as py_random
    from direct_evolution_together.environments import (
        cartpole_rollout,
        evaluate_control_genome,
        get_task_spec,
        mulberry32,
    )

    # 1. Exact Python <-> JS physics, PRNG, and HyperNEAT substrate rollout parity
    app_js_text = (
        Path(__file__).resolve().parent.parent
        / "direct_evolution_together"
        / "frontend"
        / "app.js"
    ).read_text(encoding="utf-8")
    p_start = app_js_text.index("function applyActivation(")
    p_end = app_js_text.index("const controlEvalCache =")
    js_core = "\n".join(
        [
            "const genomeFingerprints = new WeakMap();",
            'function genomeFingerprint(g) { return String((g && g.id) || "g0"); }',
            app_js_text[p_start:p_end],
            """
            const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
            const prng = mulberry32(input.seed);
            const prngSamples = [prng(), prng(), prng(), prng()];
            const ro = cartpoleRollout(input.genome, input.seed, input.maxSteps);
            process.stdout.write(JSON.stringify({ prngSamples, rollout: ro }));
            """,
        ]
    )

    pop = create_random_population(pop_size=4)
    for seed in (0, 7, 42):
        py_rng = mulberry32(seed)
        py_samples = [py_rng() for _ in range(4)]
        py_ro = cartpole_rollout(pop[0], seed=seed, max_steps=500)
        proc = subprocess.run(
            ["node", "-e", js_core],
            input=json.dumps({"genome": pop[0], "seed": seed, "max_steps": 500}),
            text=True,
            capture_output=True,
            check=True,
        )
        js_res = json.loads(proc.stdout)
        assert py_samples == pytest.approx(js_res["prngSamples"], abs=1e-12)
        assert py_ro["steps"] == js_res["rollout"]["steps"]
        for s_py, s_js in zip(py_ro["states"][:10], js_res["rollout"]["states"][:10]):
            assert list(s_py) == pytest.approx(s_js, abs=1e-5)

    # 2. Fast convergence with Stanley's CPPN + HyperNEAT (4->8->1) and zero elitism on pop=16 within 20 gens
    spec = get_task_spec("cartpole")
    assert spec.substrate_dims == (4, 8, 1)
    assert spec.default_pop_size == 30
    assert spec.max_pop_size == 32
    assert spec.default_min_votes == 20
    assert spec.default_elite_frac == 0.0

    saved_state = py_random.getstate()
    py_random.seed(2026)
    torch_state = torch.random.get_rng_state()
    torch.manual_seed(2026)
    try:
        evo_pop = create_random_population(pop_size=16)
        solved_gen = None
        best_heldout = None
        saw_zero_elitism = False
        for gen in range(20):
            ranked = sorted(
                (
                    (
                        evaluate_control_genome("cartpole", g, seeds=spec.eval_seeds),
                        i,
                    )
                    for i, g in enumerate(evo_pop)
                ),
                key=lambda item: (item[0]["mean_steps"], -item[0]["mean_abs_x"]),
                reverse=True,
            )
            top_candidate = evo_pop[ranked[0][1]]
            heldout = evaluate_control_genome("cartpole", top_candidate, seeds=tuple(range(100, 110)))
            best_heldout = heldout
            if heldout["min_steps"] >= 490 and gen > 0:
                solved_gen = gen
                break
            votes = [0] * len(evo_pop)
            up_counts = [0] * len(evo_pop)
            for rank_pos, (_, idx) in enumerate(ranked[:3]):
                votes[idx] = 3 - rank_pos
                up_counts[idx] = 1
            evo_pop, _ = evolve_population(
                evo_pop,
                votes,
                up_counts,
                mut_sigma=0.35,
                pop_size=16,
                elite_frac=0.0,
                crossover_rate=0.75,
            )
            assert all(g["op"] != "elite" for g in evo_pop)
            saw_zero_elitism = True
        assert saw_zero_elitism
        assert solved_gen is not None and solved_gen < 20, f"Did not solve in 20 gens: {best_heldout}"
        assert best_heldout["mean_steps"] >= 495.0
    finally:
        py_random.setstate(saved_state)
        torch.random.set_rng_state(torch_state)


@pytest.mark.django_db(transaction=True)
def test_control_room_api_ws_quorum_zero_elitism_and_resume(client):
    from direct_evolution_together.models import RoomEvolutionState

    # Legacy lobby DB row without CartPole automatically receives CartPole on seed_from_db
    legacy_state = json.dumps(
        [
            {"name": "Butterfly", "genomes": create_random_population(pop_size=8)},
            {"name": "Galaxy", "genomes": create_random_population(pop_size=8)},
            {"name": "Creature", "genomes": create_random_population(pop_size=8)},
        ]
    )
    RoomEvolutionState.objects.update_or_create(room="lobby", defaults={"state_json": legacy_state})

    # Control room pop cap enforcement (>32 rejected)
    bad_resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Too Big CartPole", "task": "cartpole", "population_size": 33}),
        content_type="application/json",
    )
    assert bad_resp.status_code == 400

    # Valid CartPole private room creation seeds Gen 0 immediately
    ok_resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "CartPole Lab", "task": "cartpole", "population_size": 16}),
        content_type="application/json",
    )
    assert ok_resp.status_code == 200
    room_data = ok_resp.json()
    assert room_data["task"] == "cartpole"
    assert room_data["population_size"] == 16
    from direct_evolution_together.environments import evaluate_control_genome

    page_html = client.get(room_data["url"]).content.decode()
    app_css = client.get("/assets/app.css").content.decode("utf-8")
    assert "CartPole" in page_html
    assert "advance-round-btn" not in page_html
    assert "Evolve now" not in page_html
    assert '<footer class="site-footer">' in page_html
    assert "justify-content: flex-end;" in app_css.split(".site-footer {", 1)[1].split("}", 1)[0]
    footer_part = page_html.split('<footer class="site-footer">', 1)[1].split("</footer>", 1)[0]
    header_part = page_html.split("<header>", 1)[1].split("</header>", 1)[0]
    assert "Picbreeder" in footer_part
    assert "Picbreeder" not in header_part
    assert '<form id="name-form" class="name-form">' in page_html
    name_form_html = page_html.split('<form id="name-form"', 1)[1].split("</form>", 1)[0]
    assert 'class="composer-box"' in name_form_html and 'id="name-btn"' in name_form_html
    assert 'id="new-room-min-votes"' in page_html and 'id="new-room-max-votes"' in page_html
    assert 'id="empty-min-votes-input"' in page_html and 'id="empty-max-votes-input"' in page_html

    split_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Quorum Split",
            "task": "cartpole",
            "population_size": 8,
            "min_votes": 12,
            "max_votes_per_user": 4,
        }),
        content_type="application/json",
    )
    assert split_resp.status_code == 200
    split_data = split_resp.json()

    with _ws_server(seed=True, pop_size=12, max_votes=6) as port:
        seed_from_db(default_pop_size=12, default_max_votes=6)
        # Check migrated lobby has CartPole prepended with zero elitism, high quorum, and no pre-solved Gen-0 founders
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=mig") as ws_lob:
            lob_state = _recv_until(ws_lob, "evolution_state")
            assert [g["name"] for g in lob_state["goals"]] == [
                "Butterfly",
                "Galaxy",
                "Creature",
                "Lunar Lander",
                "Snake",
                "Microduck",
                "Unitree Go2",
                "SO-102 Arm",
                "HalfCheetah",
                "CartPole",
            ]
            lob_by_name = {g["name"]: g for g in lob_state["goals"]}
            assert lob_state["goals"][0]["name"] == "Butterfly"
            assert lob_by_name["Lunar Lander"]["task"] == "lunarlander"
            assert lob_by_name["Lunar Lander"]["phase"] == "simulating"
            assert lob_by_name["Lunar Lander"]["sim_phase_enabled"] is True
            assert len(lob_by_name["Lunar Lander"]["genomes"]) == 12
            assert lob_by_name["Lunar Lander"]["min_votes"] == 4
            assert lob_by_name["Lunar Lander"]["elite_frac"] == 0.25
            assert lob_by_name["Microduck"]["task"] == "microduck"
            assert len(lob_by_name["Microduck"]["genomes"]) == 8
            assert lob_by_name["Microduck"]["min_votes"] == 4
            assert lob_by_name["Unitree Go2"]["task"] == "unitree_go2"
            assert len(lob_by_name["Unitree Go2"]["genomes"]) == 8
            assert lob_by_name["Unitree Go2"]["min_votes"] == 4
            assert lob_by_name["SO-102 Arm"]["task"] == "so101"
            assert len(lob_by_name["SO-102 Arm"]["genomes"]) == 8
            assert lob_by_name["SO-102 Arm"]["min_votes"] == 4
            assert lob_by_name["HalfCheetah"]["task"] == "halfcheetah"
            assert lob_by_name["HalfCheetah"]["elite_frac"] == 0.05
            assert lob_by_name["HalfCheetah"]["min_votes"] == 6
            assert all(
                evaluate_control_genome("halfcheetah", cand, seeds=(0, 1))["mean_distance"] < 4.5
                for cand in lob_by_name["HalfCheetah"]["genomes"]
            )
            assert lob_by_name["CartPole"]["task"] == "cartpole"
            assert lob_by_name["CartPole"]["elite_frac"] == 0.0
            assert lob_by_name["CartPole"]["min_votes"] == 6
            assert all(
                evaluate_control_genome("cartpole", cand, seeds=(0, 1, 2))["mean_steps"] < 60.0
                for cand in lob_by_name["CartPole"]["genomes"]
            )

        # CartPole quorum is capped by the per-person vote budget; image quorum stays independent
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{split_data['slug']}/?username=splituser") as ws_split:
            split_evo = _recv_until(ws_split, "evolution_state")
            assert split_evo["goals"][0]["min_votes"] == 4
            assert split_evo["goals"][0]["max_votes_per_user"] == 4

        with connect(
            f"ws://127.0.0.1:{port}/ws/chat/p-split-img/?username=imguser&goal=Prism&pop=8&min_votes=6&max_votes=2"
        ) as ws_img:
            img_evo = _recv_until(ws_img, "evolution_state")
            assert img_evo["goals"][0]["min_votes"] == 6
            assert img_evo["goals"][0]["max_votes_per_user"] == 2

        # Check pre-seeded CartPole room + create_goal + one-person quorum -> zero-elite Gen 1
        mummy_ws.set_round_config(10, 120)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{room_data['slug']}/?username=pilot") as ws:
            evo0 = _recv_until(ws, "evolution_state")
            goal = evo0["goals"][0]
            assert goal["task"] == "cartpole"
            assert goal["min_votes"] == 20
            assert goal["elite_frac"] == 0.0
            assert len(goal["genomes"]) == 16
            assert all(
                evaluate_control_genome("cartpole", cand, seeds=(0, 1, 2))["mean_steps"] < 60.0
                for cand in goal["genomes"]
            )

            # Create a second CartPole goal in the same private room
            ws.send(json.dumps({
                "type": "create_goal",
                "goal": "Pole Run 2",
                "task": "cartpole",
                "population_size": 8,
                "max_votes_per_user": 6,
            }))
            evo_after_create = _recv_until(ws, "evolution_state")
            created_goals = {g["name"]: g for g in evo_after_create["goals"]}
            assert "Pole Run 2" in created_goals
            created = created_goals["Pole Run 2"]
            assert created["task"] == "cartpole"
            assert created["min_votes"] == 6
            assert created["elite_frac"] == 0.0
            assert len(created["genomes"]) == 8

            # One person's full vote budget now satisfies the cartpole quorum
            for idx in range(6):
                ws.send(json.dumps({
                    "type": "cast_vote",
                    "goal": "Pole Run 2",
                    "generation": 0,
                    "index": idx,
                    "vote": 1,
                }))
                upd = _recv_until(ws, "votes_updated")
            assert upd["total_votes"] == 6
            assert upd["countdown_ms"] > 0
            gen1 = _recv_until(ws, "goal_updated", timeout=5.0)["goal"]

            assert gen1["name"] == "Pole Run 2"
            assert gen1["generation"] == 1
            assert gen1["task"] == "cartpole"
            assert gen1["elite_frac"] == 0.0
            assert all(g["op"] != "elite" for g in gen1["genomes"])

        # Download Gen 1 CartPole .pt weights directly and resume in a new private CartPole room
        from django.core.files.uploadedfile import SimpleUploadedFile

        champ_genome = gen1["genomes"][0]
        pt_resp = client.post(
            "/export/weights/",
            data=json.dumps({
                "goal": "Pole Run 2",
                "task": "cartpole",
                "generation": 1,
                "index": 0,
                "genome": champ_genome,
            }),
            content_type="application/json",
        )
        assert pt_resp.status_code == 200
        assert 'filename="pole_run_2_g1_0.pt"' in pt_resp["Content-Disposition"]

        resumed_resp = client.post(
            "/api/rooms/",
            {
                "name": "CartPole Resumed",
                "task": "cartpole",
                "population_size": "6",
                "weights": [SimpleUploadedFile("pole_run_2_g1_0.pt", pt_resp.content)],
            },
        )
        assert resumed_resp.status_code == 200
        resumed_data = resumed_resp.json()
        assert resumed_data["task"] == "cartpole"
        assert resumed_data["seeded"] == 1

        with connect(f"ws://127.0.0.1:{port}/ws/chat/{resumed_data['slug']}/?username=resumer") as r_ws:
            res_evo = _recv_until(r_ws, "evolution_state")
            res_goal = res_evo["goals"][0]
            assert res_goal["task"] == "cartpole"
            assert res_goal["min_votes"] == 20
            assert res_goal["elite_frac"] == 0.0
            assert len(res_goal["genomes"]) == 6
            assert res_goal["genomes"][0]["op"] == "seed"
            assert res_goal["genomes"][0]["weights"] == champ_genome["weights"]
            assert res_goal["genomes"][0]["biases"] == champ_genome["biases"]
            assert res_goal["genomes"][0]["activations"] == champ_genome["activations"]


@pytest.mark.django_db
def test_lazy_mp4_rendering_range_serving_gzip_exclusion_and_bundle(client, settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path / "media"
    genome = create_random_population(pop_size=1)[0]

    # Image task correctly rejects video render endpoint
    bad_video = client.post(
        "/api/render/video/",
        data=json.dumps({"task": "image", "genome": genome}),
        content_type="application/json",
    )
    assert bad_video.status_code == 400

    # Lazy render for CartPole produces MP4 + poster PNG
    render_resp = client.post(
        "/api/render/video/",
        data=json.dumps({"task": "cartpole", "genome": genome, "seed": 0}),
        content_type="application/json",
    )
    assert render_resp.status_code == 200
    payload = render_resp.json()
    assert payload["ok"] is True
    assert payload["video_url"].endswith(".mp4")
    assert payload["poster_url"].endswith(".png")
    assert payload["steps"] >= 1

    # Second identical request reuses cached content-addressed files
    render_resp2 = client.post(
        "/api/render/video/",
        data=json.dumps({"task": "cartpole", "genome": genome, "seed": 0}),
        content_type="application/json",
    )
    assert render_resp2.json()["video_url"] == payload["video_url"]

    # Full MP4 fetch must NOT be gzip-compressed and must advertise byte ranges & immutable cache
    mp4_resp = client.get(payload["video_url"], HTTP_ACCEPT_ENCODING="gzip, deflate")
    assert mp4_resp.status_code == 200
    assert mp4_resp["Content-Type"] == "video/mp4"
    assert mp4_resp["Accept-Ranges"] == "bytes"
    assert "immutable" in mp4_resp["Cache-Control"]
    assert not mp4_resp.has_header("Content-Encoding")
    raw_mp4 = b"".join(mp4_resp.streaming_content) if mp4_resp.streaming else mp4_resp.content
    assert b"ftyp" in raw_mp4[:64] and b"moov" in raw_mp4

    # Range request -> 206 Partial Content with exact Content-Range slice
    range_resp = client.get(
        payload["video_url"],
        HTTP_RANGE="bytes=0-127",
        HTTP_ACCEPT_ENCODING="gzip",
    )
    assert range_resp.status_code == 206
    assert range_resp["Content-Range"] == f"bytes 0-127/{len(raw_mp4)}"
    assert not range_resp.has_header("Content-Encoding")
    part_bytes = b"".join(range_resp.streaming_content) if range_resp.streaming else range_resp.content
    assert part_bytes == raw_mp4[:128]

    # Poster PNG fetch
    png_resp = client.get(payload["poster_url"], HTTP_ACCEPT_ENCODING="gzip")
    assert png_resp.status_code == 200
    assert png_resp["Content-Type"] == "image/png"
    assert not png_resp.has_header("Content-Encoding")
    raw_png = b"".join(png_resp.streaming_content) if png_resp.streaming else png_resp.content
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")

    # Control bundle export runs standalone via uv run --no-project run.py
    bundle_resp = client.post(
        "/export/bundle/",
        data=json.dumps({"goal": "CartPole", "task": "cartpole", "generation": 1, "index": 0, "genome": genome}),
        content_type="application/json",
    )
    assert bundle_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bundle_resp.content)) as zf:
        zf.extractall(tmp_path)
    run_dir = tmp_path / "cartpole_g1_0"
    proc = subprocess.run(
        ["uv", "run", "--no-project", "run.py"],
        cwd=run_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Evaluated 10 held-out episodes" in proc.stdout
    assert (run_dir / "out.mp4").is_file()


def test_nginx_conf_handles_media_and_compression_for_subpath_and_root():
    import fabfile

    base_cfg = fabfile.DeployConfig(
        host="example.com",
        user="ubuntu",
        app_name="direct-evolution-together",
        deploy_dir="/srv/det",
        domain="example.com",
        subpath="/evolution",
        http_port=8000,
        ws_port=8001,
        uvicorn_workers=2,
        python_version="3.11",
        cuda_visible_devices="",
        nginx_vhost_file="/etc/nginx/sites-enabled/det",
        secret_key="secret",
        admin_password="pw",
        allowed_hosts="*",
        csrf_trusted_origins="https://example.com",
        pop_size=30,
        min_votes="",
        max_votes=10,
        mut_sigma="0.35",
        elite_frac="0.10",
        crossover_rate="0.75",
    )
    assert base_cfg.media_dir == "/srv/det/data/media"
    sub_conf = fabfile._render_nginx_conf(base_cfg)
    assert "location ^~ /evolution/media/ {" in sub_conf
    assert "alias /srv/det/data/media/;" in sub_conf
    assert "gzip off;" in sub_conf
    assert "sendfile on;" in sub_conf
    assert "expires 365d;" in sub_conf
    assert 'add_header Cache-Control "public, max-age=31536000, immutable" always;' in sub_conf
    assert "client_max_body_size 4m;" in sub_conf
    assert "proxy_buffering off;" in sub_conf
    assert "proxy_send_timeout 86400;" in sub_conf
    assert "gzip on;" in sub_conf
    assert "text/html" not in sub_conf

    root_cfg = fabfile.DeployConfig(**{**base_cfg.__dict__, "subpath": "", "nginx_vhost_file": ""})
    root_conf = fabfile._render_nginx_conf(root_cfg)
    assert "location ^~ /media/ {" in root_conf
    assert "alias /srv/det/data/media/;" in root_conf
    assert "gzip off;" in root_conf
    assert "server {" in root_conf

    # Verify remote-only PM2 ecosystem generation & dual WS + HTTP health checks (no repo PM2 file)
    assert base_cfg.process_manager == "pm2"
    assert base_cfg.ecosystem_file == "/srv/det/ecosystem.config.cjs"
    eco_src = fabfile._render_pm2_ecosystem(base_cfg)
    eco_parsed = json.loads(
        subprocess.check_output(
            ["node", "-e", f"const m = {{}}; (function(module){{\n{eco_src}\n}})(m); console.log(JSON.stringify(m.exports));"],
            text=True,
        )
    )
    apps_by_name = {a["name"]: a for a in eco_parsed["apps"]}
    assert set(apps_by_name) == {"direct-evolution-together-ws", "direct-evolution-together-uvicorn"}
    ws_app = apps_by_name["direct-evolution-together-ws"]
    assert ws_app["script"] == "/srv/det/src/.venv/bin/python"
    assert ws_app["args"] == "-m direct_evolution_together.ws_server"
    assert ws_app["interpreter"] == "none"
    assert ws_app["instances"] == 1
    assert ws_app["env"]["MUMMY_WS_PORT"] == "8001"

    pm2_config = fabfile._step_supervisor_config(base_cfg)
    pm2_restart = fabfile._step_supervisor_restart(base_cfg)
    assert "systemctl disable --now direct-evolution-together-ws direct-evolution-together-uvicorn" in pm2_config
    assert "pm2 startOrRestart /srv/det/ecosystem.config.cjs --update-env" in pm2_restart

    systemd_cfg = fabfile.DeployConfig(**{**base_cfg.__dict__, "process_manager": "systemd"})
    sys_restart = fabfile._step_supervisor_restart(systemd_cfg)
    assert "systemctl restart direct-evolution-together-ws direct-evolution-together-uvicorn" in sys_restart

    health_snip = fabfile._step_health(base_cfg)
    assert "http://127.0.0.1:8001/health" in health_snip
    assert "http://127.0.0.1:8000/health/" in health_snip
    assert not list(fabfile.REPO_ROOT.glob("ecosystem.config.*"))


@pytest.mark.django_db
def test_halfcheetah_fk_parity_convergence_server_eval_and_video(client, settings, tmp_path):
    from pathlib import Path
    import random
    import mujoco
    from direct_evolution_together.environments import (
        TASK_SPECS,
        _cheetah_fk_segments,
        attach_halfcheetah_geoms,
        create_task_population,
        evaluate_control_batch,
        get_halfcheetah_model,
        get_substrate,
        halfcheetah_reset,
        halfcheetah_rollout,
    )

    settings.MEDIA_ROOT = tmp_path

    # 1. Verify HalfCheetah default pop cap & config
    hc_spec = TASK_SPECS["halfcheetah"]
    assert hc_spec.default_pop_size == 16
    assert hc_spec.max_pop_size == 24
    assert hc_spec.default_min_votes == 8
    too_big = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Huge Cheetah", "task": "halfcheetah", "population_size": 25}),
        content_type="application/json",
    )
    assert too_big.status_code == 400

    # 2. Verify 2D FK matches real MuJoCo geom_xpos and cheetah_renderer.js FK matches Python to 1e-9
    model = get_halfcheetah_model()
    data = mujoco.MjData(model)
    halfcheetah_reset(model, data, 7)
    for step in range(40):
        for a in range(6):
            data.ctrl[a] = 0.35 * ((step % 5) - 2) * 0.4
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    frame = [float(data.qpos[i]) for i in range(model.nq)] + [0.0, 0.0, 0.0]
    py_segs = {name: (p0, p1) for name, p0, p1 in _cheetah_fk_segments(frame)}

    def _geom_xz(gname: str):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        pos = data.geom_xpos[gid]
        return float(pos[0]), float(pos[2])

    for gname in ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot", "torso"):
        p0, p1 = py_segs[gname]
        mid_x = 0.5 * (p0[0] + p1[0])
        mid_z = 0.5 * (p0[1] + p1[1])
        gx, gz = _geom_xz(gname)
        assert abs(mid_x - gx) < 1e-4 and abs(mid_z - gz) < 1e-4

    renderer_js = (
        Path(__file__).resolve().parent.parent
        / "direct_evolution_together"
        / "frontend"
        / "cheetah_renderer.js"
    )
    fk_script = f"""
const fs = require('fs');
global.window = {{}};
eval(fs.readFileSync({json.dumps(str(renderer_js))}, 'utf8'));
const segs = window.DetCheetahRenderer.cheetahFkSegments({json.dumps(frame[:9])});
console.log(JSON.stringify(segs));
"""
    js_fk_out = json.loads(subprocess.check_output(["node", "-e", fk_script], text=True))
    js_segs = {item[0]: (tuple(item[1]), tuple(item[2])) for item in js_fk_out}
    assert set(js_segs) == set(py_segs)
    for k in py_segs:
        for pt_idx in range(2):
            for coord_idx in range(2):
                assert abs(py_segs[k][pt_idx][coord_idx] - js_segs[k][pt_idx][coord_idx]) < 1e-9

    # 3. Verify Python vs JS anatomical (21, 12, 6) HyperNEAT substrate weight decoding parity
    torch.manual_seed(1234)
    torch_free_genome = create_task_population("halfcheetah", 1)[0]
    substrate = get_substrate(hc_spec.substrate_dims, hc_spec.layer_coords)
    py_weights, py_biases = substrate.decode(torch_free_genome)
    net_viz_js = (
        Path(__file__).resolve().parent.parent
        / "direct_evolution_together"
        / "frontend"
        / "network_viz.js"
    )
    decode_script = f"""
const nv = require({json.dumps(str(net_viz_js))});
const dec = nv.decodeHyperNeatWeights({json.dumps(torch_free_genome)}, {json.dumps(list(hc_spec.substrate_dims))}, {json.dumps([list(c) if c is not None else None for c in hc_spec.layer_coords])});
console.log(JSON.stringify({{
  w0: Array.from(dec.layers[0].w),
  b0: Array.from(dec.layers[0].b),
  w1: Array.from(dec.layers[1].w),
  b1: Array.from(dec.layers[1].b),
}}));
"""
    js_dec = json.loads(subprocess.check_output(["node", "-e", decode_script], text=True))
    py_w0 = py_weights[0].reshape(-1).tolist()
    py_b0 = py_biases[0].reshape(-1).tolist()
    py_w1 = py_weights[1].reshape(-1).tolist()
    py_b1 = py_biases[1].reshape(-1).tolist()
    assert max(abs(a - b) for a, b in zip(py_w0, js_dec["w0"])) < 1e-5
    assert max(abs(a - b) for a, b in zip(py_b0, js_dec["b0"])) < 1e-5
    assert max(abs(a - b) for a, b in zip(py_w1, js_dec["w1"])) < 1e-5
    assert max(abs(a - b) for a, b in zip(py_b1, js_dec["b1"])) < 1e-5

    # 4. Verify pop=16 HalfCheetah converges to upright sprint >= 8.0m reliably within 20 gens
    import numpy as np
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    pop = create_task_population("halfcheetah", 16)
    best_summary = None
    best_genome = pop[0]
    for _gen in range(20):
        evals = evaluate_control_batch("halfcheetah", pop, seeds=(0, 1), include_primary_rollout=False)
        fits = [e["summary"]["primary_value"] * max(0.15, e["summary"]["mean_upright"]) for e in evals]
        top_idx = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        cur_best_i = top_idx[0]
        if best_summary is None or fits[cur_best_i] > best_summary["primary_value"] * max(0.15, best_summary["mean_upright"]):
            best_summary = evals[cur_best_i]["summary"]
            best_genome = pop[cur_best_i]
        if best_summary["mean_distance"] >= 8.0 and best_summary["mean_upright"] >= 0.40:
            break
        winners = set(top_idx[:4])
        scores = [max(1, 5 - top_idx[:4].index(i)) if i in winners else 0 for i in range(len(pop))]
        ups = [1 if i in winners else 0 for i in range(len(pop))]
        pop, _ = evolve_population(pop, scores, ups, mut_sigma=0.35, pop_size=16, elite_frac=0.05, crossover_rate=0.75)
    assert best_summary is not None
    assert best_summary["mean_distance"] >= 8.0
    assert best_summary["mean_upright"] >= 0.40

    # 5. Client-locked policy enforcement for HalfCheetah + direct attach_halfcheetah_geoms + CartPole server fallback
    locked_batch = client.post(
        "/api/sim/eval-batch/",
        data=json.dumps({"task": "halfcheetah", "genomes": [best_genome], "include_rollout": True}),
        content_type="application/json",
    )
    assert locked_batch.status_code == 400
    assert "locked" in locked_batch.json()["error"].lower()

    locked_ro = client.post(
        "/api/sim/rollout/",
        data=json.dumps({"task": "halfcheetah", "genome": best_genome, "seed": 0}),
        content_type="application/json",
    )
    assert locked_ro.status_code == 400
    assert "locked" in locked_ro.json()["error"].lower()

    direct_evals = evaluate_control_batch("halfcheetah", [best_genome], seeds=(0,), include_primary_rollout=True)
    assert direct_evals[0]["summary"]["mean_distance"] >= 8.0
    assert len(direct_evals[0]["primary_rollout"]["frames"]) == 201

    ro_direct = attach_halfcheetah_geoms(halfcheetah_rollout(best_genome, seed=0, max_steps=200, nudge="fwd"))
    assert len(ro_direct["geom_specs"]) == 8  # 8 non-plane capsules of half_cheetah.xml
    assert len(ro_direct["geom_poses"]) == 201 and len(ro_direct["geom_poses"][0]) == 8 * 12

    cp_genome = create_task_population("cartpole", 1)[0]
    cp_batch = client.post(
        "/api/sim/eval-batch/",
        data=json.dumps({"task": "cartpole", "genomes": [cp_genome], "include_rollout": True}),
        content_type="application/json",
    )
    assert cp_batch.status_code == 200 and cp_batch.json()["engine"] == "server"
    cp_ro = client.post(
        "/api/sim/rollout/",
        data=json.dumps({"task": "cartpole", "genome": cp_genome, "seed": 0, "nudge": "left"}),
        content_type="application/json",
    )
    assert cp_ro.status_code == 200 and cp_ro.json()["ok"] is True

    # 6. Lazy MP4 render + zip bundle export
    vid_resp = client.post(
        "/api/render/video/",
        data=json.dumps({"task": "halfcheetah", "genome": best_genome, "seed": 0}),
        content_type="application/json",
    )
    assert vid_resp.status_code == 200
    v_data = vid_resp.json()
    assert v_data["ok"] is True and v_data["video_url"].endswith(".mp4")
    assert v_data["poster_url"].endswith(".png")
    media_mp4 = client.get(v_data["video_url"])
    assert media_mp4.status_code == 200
    mp4_bytes = b"".join(media_mp4.streaming_content)
    assert b"ftyp" in mp4_bytes[:64]

    bun_resp = client.post(
        "/export/bundle/",
        data=json.dumps({
            "genome": best_genome,
            "goal": "HalfCheetah",
            "generation": 15,
            "index": 0,
            "task": "halfcheetah",
        }),
        content_type="application/json",
    )
    assert bun_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bun_resp.content)) as zf:
        names = set(zf.namelist())
        run_names = [n for n in names if n.endswith("/run.py")]
        assert len(run_names) == 1
        assert any(n.endswith("/weights.pt") for n in names)
        assert any(n.endswith("/half_cheetah.xml") for n in names)
        compile(zf.read(run_names[0]).decode("utf-8"), "run.py", "exec")


@pytest.mark.django_db(transaction=True)
def test_external_researcher_worker_api_and_ws_broadcast(client):
    import base64
    # Minimal valid 1x1 PNG bytes
    tiny_png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Duck Gait Lab", "task": "external", "population_size": 6}),
        content_type="application/json",
    )
    assert room_resp.status_code == 200
    rdata = room_resp.json()
    slug = rdata["slug"]
    token = rdata.get("worker_token") or ""
    assert len(token) >= 16

    # Reject missing or invalid worker token
    assert client.get(f"/api/rooms/{slug}/worker/jobs/").status_code == 403
    assert client.get(f"/api/rooms/{slug}/worker/jobs/", HTTP_AUTHORIZATION="Bearer wrong").status_code == 403

    # Downloadable worker script compiles cleanly
    ws_script_resp = client.get(f"/export/worker-script/?room={slug}")
    assert ws_script_resp.status_code == 200
    script_src = ws_script_resp.content.decode("utf-8")
    assert slug in script_src and "/worker/results/" in script_src
    compile(script_src, "worker.py", "exec")

    with _ws_server(seed=True, pop_size=6, max_votes=4) as port:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as h_resp:
            assert json.loads(h_resp.read().decode("utf-8")) == {"status": "ok", "service": "ws"}
        seed_from_db(default_pop_size=6, default_max_votes=4)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=researcher") as ws:
            evo = _recv_until(ws, "evolution_state")
            assert evo["goals"][0]["task"] == "external"

            jobs_resp = client.get(
                f"/api/rooms/{slug}/worker/jobs/",
                HTTP_AUTHORIZATION=f"Bearer {token}",
            )
            assert jobs_resp.status_code == 200
            jdata = jobs_resp.json()
            assert jdata["goal"] == evo["goals"][0]["name"]
            first_item = jdata["pending"][0]

            post_resp = client.post(
                f"/api/rooms/{slug}/worker/results/",
                data=json.dumps({
                    "goal": jdata["goal"],
                    "generation": 0,
                    "results": [{
                        "hash": first_item["hash"],
                        "summary": {
                            "primary_value": 12.34,
                            "primary_display": "12.3m",
                            "badge_text": "12.3m",
                            "tier": "solved",
                            "secondary_text": "custom microduck",
                        },
                        "poster_png_b64": base64.b64encode(tiny_png).decode("ascii"),
                        "topology": {
                            "nodes": [
                                {"id": "s0", "kind": "sensor", "label": "imu_pitch"},
                                {"id": "h0", "kind": "hidden", "activation": "sin"},
                                {"id": "o0", "kind": "output", "activation": "tanh"},
                            ],
                            "edges": [
                                {"from": "s0", "to": "h0", "weight": 1.25},
                                {"from": "h0", "to": "o0", "weight": -0.8},
                            ],
                        },
                    }],
                }),
                content_type="application/json",
                HTTP_AUTHORIZATION=f"Bearer {token}",
            )
            assert post_resp.status_code == 200

            ws_msg = _recv_until(ws, "worker_eval_updated")
            assert ws_msg["items"][0]["hash"] == first_item["hash"]
            assert ws_msg["items"][0]["summary"]["badge_text"] == "12.3m"
            assert ws_msg["items"][0]["topology"]["nodes"][0]["label"] == "imu_pitch"

    evals_resp = client.get(f"/api/rooms/{slug}/worker/evals/?goal={jdata['goal']}&generation=0")
    assert evals_resp.status_code == 200
    edata = evals_resp.json()
    assert len(edata["items"]) == 1
    assert edata["items"][0]["poster_data_url"].startswith("data:image/png;base64,")
    assert len(edata["items"][0]["topology"]["edges"]) == 2


@pytest.mark.django_db
def test_vendored_mujoco_assets_and_network_viz_dag(client):
    from pathlib import Path
    import re
    import tempfile

    # 1. Bundled frontend & vendored MuJoCo WASM assets serve cleanly with proper MIME types
    asset_checks = [
        ("/assets/cppn_core.js", "javascript"),
        ("/assets/sim_worker.js", "javascript"),
        ("/assets/cheetah_renderer.js", "javascript"),
        ("/assets/mujoco_gl.js", "javascript"),
        ("/assets/network_viz.js", "javascript"),
        ("/assets/half_cheetah.xml", "xml"),
        ("/assets/vendor/mujoco/mujoco.js", "javascript"),
        ("/assets/vendor/mujoco/mujoco.wasm", "wasm"),
    ]
    for url, kind in asset_checks:
        resp = client.get(url)
        assert resp.status_code == 200, f"{url} returned {resp.status_code}"
        ctype = resp["Content-Type"].lower()
        assert kind in ctype, f"{url} unexpected Content-Type {ctype}"
    assert client.get("/assets/../settings.py").status_code == 404

    # Verify gzip pre-compression, immutable caching, & ETag 304 Not Modified on vendored WASM
    wasm_gz = client.get("/assets/vendor/mujoco/mujoco.wasm", HTTP_ACCEPT_ENCODING="gzip")
    assert wasm_gz.status_code == 200
    assert wasm_gz.get("Content-Encoding") == "gzip"
    assert "immutable" in wasm_gz.get("Cache-Control", "")
    assert len(wasm_gz.content) < 5 * 1024 * 1024  # 11.2MB WASM compressed under 5MB
    wasm_304 = client.get(
        "/assets/vendor/mujoco/mujoco.wasm",
        HTTP_ACCEPT_ENCODING="gzip",
        HTTP_IF_NONE_MATCH=wasm_gz["ETag"],
    )
    assert wasm_304.status_code == 304

    # 2. Index template + externalized app.js/app.css expose local MuJoCo WASM URL, lazy/pooled loader, 3D GL canvas, & Network Inspector
    page_html = client.get("/").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")
    app_css = client.get("/assets/app.css").content.decode("utf-8")
    assert "/assets/vendor/mujoco/mujoco.js" in page_html
    assert "/assets/cppn_core.js" in page_html
    assert "/assets/mujoco_gl.js" in app_js
    assert "/assets/network_viz.js" in app_js
    assert "ensureAssetScript" in app_js
    assert "callSimWorkerPoolEval" in app_js
    assert "scheduleLazyLineageThumbs" in app_js
    assert 'id="sim-mode-bar"' in page_html
    assert 'id="crowd-trust-pill"' in page_html
    assert 'id="det-crowd-config"' in page_html
    assert 'bottom: 0;' in app_css and 'position: fixed;' in app_css
    assert 'id="fs-view-tabs"' in page_html
    assert 'id="fs-network-panel"' in page_html
    assert 'id="fs-gl-canvas"' in page_html
    assert 'value="halfcheetah"' in page_html and 'value="external"' in page_html

    # 3. Verify all JS assets (including externalized app.js) syntax-check cleanly under Node
    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"
    for fname in (
        "app.js",
        "cppn_core.js",
        "sim_worker.js",
        "cheetah_renderer.js",
        "lunar_renderer.js",
        "snake_renderer.js",
        "mujoco_gl.js",
        "network_viz.js",
        "scene_cache.js",
    ):
        subprocess.run(["node", "--check", str(pkg_dir / "frontend" / fname)], check=True)

    # 4. Verify DetNetworkViz handles HyperNEAT substrates, CPPN graphs, and arbitrary NEAT DAGs + cycles
    nv_path = str(pkg_dir / "frontend" / "network_viz.js")
    dag_check = f"""
const nv = require({json.dumps(nv_path)});
const neat = {{
  nodes: [
    {{ id: "in0", kind: "sensor", label: "z" }},
    {{ id: "in1", kind: "bias", label: "1" }},
    {{ id: "h1", kind: "hidden", activation: "sin", bias: 0.2 }},
    {{ id: "h2", kind: "hidden", activation: "gauss", bias: -0.1 }},
    {{ id: "out0", kind: "output", activation: "tanh", bias: 0.0 }}
  ],
  edges: [
    {{ from: "in0", to: "h1", weight: 1.5, enabled: true }},
    {{ from: "h1", to: "h2", weight: -0.7, enabled: true }},
    {{ from: "in0", to: "out0", weight: 0.4, enabled: true }},
    {{ from: "h2", to: "out0", weight: 1.2, enabled: true }},
    {{ from: "h2", to: "h1", weight: -0.5, enabled: true }}
  ]
}};
const g = nv.buildNeatDagGraph(neat, {{ obs_labels: ["z", "1"], action_labels: ["act"] }});
const byId = Object.fromEntries(g.nodes.map(n => [n.id, n]));
const rec = g.edges.filter(e => e.recurrent);
console.log(JSON.stringify({{
  dims: g.dims,
  layers: {{ in0: byId.in0.layer, h1: byId.h1.layer, h2: byId.h2.layer, out0: byId.out0.layer }},
  recurrentCount: rec.length,
  matrixShape: [g.matrices[0].dIn, g.matrices[0].dOut],
}}));
"""
    dag_res = json.loads(subprocess.check_output(["node", "-e", dag_check], text=True))
    assert dag_res["layers"]["in0"] == 0
    assert dag_res["layers"]["h1"] < dag_res["layers"]["h2"] < dag_res["layers"]["out0"]
    assert dag_res["recurrentCount"] == 1
    assert dag_res["matrixShape"] == [5, 5]


@pytest.mark.django_db
def test_centralized_config_client_lock_and_crowd_trust(client, monkeypatch, tmp_path):
    from django.test import Client
    from direct_evolution_together.config import reload_config
    from direct_evolution_together.environments import get_task_spec
    from direct_evolution_together.models import ContributorTrust, ExternalEvalResult

    # 1. Inspect default /api/config/ payload
    cfg_resp = client.get("/api/config/")
    assert cfg_resp.status_code == 200
    cdata = cfg_resp.json()
    assert cdata["ok"] is True
    assert cdata["trust"]["quorum"] == 2
    assert cdata["environments"]["halfcheetah"]["execution_policy"] == "client_locked"
    assert cdata["environments"]["halfcheetah"]["sim_modes"] == ["client"]
    assert cdata["environments"]["halfcheetah"]["crowd_contribute"] is True
    assert cdata["environments"]["external"]["enabled"] is True

    # 2. Centralized JSON file + env overrides via reload_config()
    cfg_file = tmp_path / "det_config.json"
    cfg_file.write_text(
        json.dumps({
            "trust": {"quorum": 3, "min_trusted_reputation": 0.4},
            "environments": {
                "halfcheetah": {"default_pop_size": 12},
                "external": {"enabled": False},
            },
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("DET_CONFIG_FILE", str(cfg_file))
    monkeypatch.setenv("DET_CROWD_QUORUM", "2")
    monkeypatch.setenv("DET_EXECUTION_POLICY_HALFCHEETAH", "client_preferred")
    monkeypatch.setenv("DET_MIN_VOTES_HALFCHEETAH", "12")
    try:
        reload_config()
        hc = get_task_spec("halfcheetah")
        ext = get_task_spec("external")
        assert hc.default_pop_size == 12
        assert hc.default_min_votes == 12
        assert hc.execution_policy == "client_preferred"
        assert hc.sim_modes == ("client", "server")
        assert ext.enabled is False

        cfg_override = client.get("/api/config/").json()
        assert cfg_override["trust"]["quorum"] == 2
        assert cfg_override["environments"]["external"]["enabled"] is False
    finally:
        monkeypatch.delenv("DET_CONFIG_FILE", raising=False)
        monkeypatch.delenv("DET_CROWD_QUORUM", raising=False)
        monkeypatch.delenv("DET_EXECUTION_POLICY_HALFCHEETAH", raising=False)
        monkeypatch.delenv("DET_MIN_VOTES_HALFCHEETAH", raising=False)
        reload_config()

    # 3. Crowd consensus + reputation reward/penalty + Byzantine quarantine across 3 sessions
    peer1, peer2, peer3 = Client(), Client(), Client()
    for p in (peer1, peer2, peer3):
        init = p.get("/api/rooms/lobby/crowd/evals/?goal=HalfCheetah&generation=0")
        assert init.status_code == 200 and len(init.json()["contributor_id"]) >= 8

    def _submit(peer, gh, val):
        return peer.post(
            "/api/rooms/lobby/crowd/results/",
            data=json.dumps({
                "goal": "HalfCheetah",
                "generation": 0,
                "results": [{
                    "hash": gh,
                    "summary": {
                        "primary_value": val,
                        "mean_distance": val,
                        "mean_upright": 0.72,
                        "primary_display": f"+{val:.1f}m",
                        "badge_text": f"+{val:.1f}m",
                        "tier": "mid",
                    },
                }],
            }),
            content_type="application/json",
        )

    gh1 = "aa11bb22cc33dd44ee55"
    r1 = _submit(peer1, gh1, 4.50).json()
    assert r1["verified_count"] == 0
    assert r1["items"][0]["trust"]["status"] == "pending"

    # Peer 2 submits Byzantine outlier (+99.9m) -> disputed
    r2 = _submit(peer2, gh1, 99.90).json()
    assert r2["verified_count"] == 0
    assert r2["items"][0]["trust"]["status"] == "disputed"

    # Peer 3 agrees with Peer 1 (+4.54m) -> quorum reached (median = 4.52), rewards Peer1/Peer3, penalizes Peer2
    r3 = _submit(peer3, gh1, 4.54).json()
    assert r3["verified_count"] == 1
    assert r3["items"][0]["trust"]["status"] == "verified"
    assert abs(r3["items"][0]["summary"]["primary_value"] - 4.52) < 1e-3
    assert r3["contributor_reputation"] > 0.80

    # Check trusted_only=1 returns only verified consensus
    trusted = peer1.get("/api/rooms/lobby/crowd/evals/?goal=HalfCheetah&generation=0&trusted_only=1").json()
    assert len(trusted["items"]) == 1 and trusted["items"][0]["hash"] == gh1

    # Two more outlier submissions quarantine Peer2 (0.80 - 0.18*3 = 0.26 < 0.35)
    for gh_k in ("bb11cc22dd33ee44ff55", "cc11dd22ee33ff44aa55"):
        _submit(peer1, gh_k, 3.0)
        _submit(peer2, gh_k, 88.0)
        _submit(peer3, gh_k, 3.04)

    peer2_check = _submit(peer2, "dd11ee22ff33aa44bb55", 55.0).json()
    assert peer2_check["quarantined"] is True
    assert peer2_check["accepted"] == 0
    assert not ExternalEvalResult.objects.filter(room="lobby", genome_hash="dd11ee22ff33aa44bb55").exists()
    assert ContributorTrust.objects.filter(room="lobby", quarantined=True).count() == 1


@pytest.mark.django_db(transaction=True)
def test_ws_cid_reload_no_duplicate_leave_and_ping_reaper():
    import base64
    import os
    import socket as py_socket
    import time

    with _ws_server(seed=True, pop_size=6, max_votes=4) as port:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as h_resp:
            assert json.loads(h_resp.read().decode("utf-8")) == {"status": "ok", "service": "ws"}
        seed_from_db(default_pop_size=6, default_max_votes=4)
        mummy_ws.set_round_config(2, 120)

        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=observer&cid=obscid000001") as obs:
            assert _recv_until(obs, "identity")["username"] == "observer"
            _recv_until(obs, "evolution_state")
            assert _recv_until(obs, "presence")["users"] == ["observer"]

            # 1. Tab connects with cid, casts vote, then reloads BEFORE old socket closes:
            #    must keep exact username "alice" (never "alice-2"), no duplicate presence, and preserve vote
            with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=alicecid0001") as ws1:
                assert _recv_until(ws1, "identity")["username"] == "alice"
                _recv_until(ws1, "evolution_state")
                pres1 = _recv_until(obs, "presence")
                assert sorted(pres1["users"]) == ["alice", "observer"]

                ws1.send(json.dumps({
                    "type": "cast_vote", "goal": "HalfCheetah", "generation": 0, "index": 0, "vote": 1,
                }))
                v1 = _recv_until(obs, "votes_updated")
                assert v1["total_votes"] == 1
                assert v1["votes"][0]["up_users"] == ["alice"]

                # Open replacement socket with same cid while ws1 is still open (reload race)
                with connect(
                    f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=alicecid0001&reconnect=1"
                ) as ws2:
                    assert _recv_until(ws2, "identity")["username"] == "alice"
                    evo2 = _recv_until(ws2, "evolution_state")
                    pres2 = _recv_until(ws2, "presence")
                    assert sorted(pres2["users"]) == ["alice", "observer"]
                    hc_goal = {g["name"]: g for g in evo2["goals"]}["HalfCheetah"]
                    assert hc_goal["votes"][0]["up_users"] == ["alice"]

                    # Idempotent unvote via vote=0 works on the transferred vote
                    ws2.send(json.dumps({
                        "type": "cast_vote", "goal": "HalfCheetah", "generation": 0, "index": 0, "vote": 0,
                    }))
                    v_cleared = _recv_until(ws2, "votes_updated")
                    assert v_cleared["total_votes"] == 0
                    assert v_cleared["votes"][0]["up_users"] == []

                    # 2. RFC 6455 Ping -> Pong and JSON ping -> pong
                    pong_waiter = ws2.ping(b"keepalive")
                    assert pong_waiter.wait(timeout=2.0)
                    ws2.send(json.dumps({"type": "ping"}))
                    assert _recv_until(ws2, "pong")["type"] == "pong"

            # 3. Explicit {"type": "leave"} disconnects user immediately before TCP close
            with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=bob&cid=bobcid000002") as ws_bob:
                assert _recv_until(ws_bob, "identity")["username"] == "bob"
                _recv_until(ws_bob, "evolution_state")
                while True:
                    p = _recv_until(obs, "presence")
                    if "bob" in p["users"]:
                        break

                ws_bob.send(json.dumps({"type": "leave"}))
                while True:
                    left_sys = _recv_until(obs, "system", timeout=2.0)
                    if left_sys["message"] == "bob left":
                        break
                p_after_leave = _recv_until(obs, "presence", timeout=2.0)
                assert "bob" not in p_after_leave["users"]

            # 4. Dead-socket reaper evicts silent half-open TCP clients while keeping responsive clients live
            mummy_ws.set_heartbeat_config(100, 350)
            raw_sock = py_socket.create_connection(("127.0.0.1", port), timeout=2.0)
            try:
                sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
                handshake = (
                    f"GET /ws/chat/lobby/?username=ghost&cid=ghostcid0003 HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{port}\r\n"
                    f"Upgrade: websocket\r\n"
                    f"Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {sec_key}\r\n"
                    f"Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                raw_sock.sendall(handshake)
                resp_bytes = raw_sock.recv(4096)
                assert b"101 Switching Protocols" in resp_bytes

                while True:
                    p = _recv_until(obs, "presence", timeout=2.0)
                    if "ghost" in p["users"]:
                        break

                # Do not read/reply on raw_sock; meanwhile obs answers Ping automatically via websockets
                deadline = time.monotonic() + 2.5
                evicted = False
                while time.monotonic() < deadline:
                    p = _recv_until(obs, "presence", timeout=2.0)
                    if "ghost" not in p["users"] and "observer" in p["users"]:
                        evicted = True
                        break
                assert evicted, "Unresponsive ghost socket was not reaped within timeout"
            finally:
                mummy_ws.set_heartbeat_config(20000, 60000)
                try:
                    raw_sock.close()
                except Exception:
                    pass


@pytest.mark.django_db(transaction=True)
def test_halfcheetah_fast_rollout_parity_and_fault_tolerant_evolve(monkeypatch):
    import time
    from pathlib import Path
    from direct_evolution_together import ws_bridge
    from direct_evolution_together.environments.adapters import HalfCheetahAdapter
    from direct_evolution_together.environments.substrate import HyperNEATSubstrate
    from direct_evolution_together.models import RoomEvolutionState

    # 1. Verify HyperNEAT NumPy decode parity vs PyTorch CPPN and HalfCheetah capture_frames=False parity
    import random
    random.seed(777)
    torch.manual_seed(777)
    genome = CPPN.random(777).to_dict()
    sub = HyperNEATSubstrate((21, 12, 6))
    sub._decode_cache.clear()
    layers_np = sub.decode(genome)
    layers_pt = sub.decode(CPPN.from_dict(genome))
    for (w_np, b_np), (w_pt, b_pt) in zip(layers_np, layers_pt):
        assert abs(float((w_np - w_pt).max())) < 1e-5
        assert abs(float((b_np - b_pt).max())) < 1e-5

    adapter = HalfCheetahAdapter()
    ro_full = adapter.rollout(genome, seed=0, max_steps=200, capture_frames=True)
    ro_fast = adapter.rollout(genome, seed=0, max_steps=200, capture_frames=False)
    assert len(ro_full["frames"]) == 201
    assert ro_fast["frames"] == []
    assert abs(ro_full["distance"] - ro_fast["distance"]) < 1e-12
    assert abs(ro_full["return"] - ro_fast["return"]) < 1e-12

    # Verify cheetah_renderer.js FK segment output is finite and well-formed
    renderer_js = str(
        Path(__file__).resolve().parent.parent / "direct_evolution_together" / "frontend" / "cheetah_renderer.js"
    )
    fk_out = json.loads(subprocess.check_output([
        "node", "-e",
        f"global.window = global; require({json.dumps(renderer_js)}); "
        f"const segs = window.DetCheetahRenderer.cheetahFkSegments({json.dumps(ro_full['frames'][-1])}); "
        f"console.log(JSON.stringify({{count: segs.length, names: segs.map(s => s[0])}}));",
    ], text=True))
    assert fk_out["count"] == 8
    assert fk_out["names"] == ["torso", "head", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"]

    # 2. Verify Lobby generation > 0 control goals still sync configured minVotes & eliteFrac on boot
    RoomEvolutionState.objects.update_or_create(
        room="lobby",
        defaults={
            "state_json": json.dumps({
                "default_params": {
                    "max_votes_per_user": 1,
                    "min_votes": 99,
                    "mut_sigma": 0.30,
                    "elite_frac": 0.25,
                    "crossover_rate": 0.75,
                },
                "goals": [
                    {
                        "name": "HalfCheetah",
                        "task": "halfcheetah",
                        "generation": 3,
                        "genomes": [
                            {**CPPN.random(100 + i).to_dict(), "id": i + 1, "gen": 3, "op": "mutation", "parents": []}
                            for i in range(6)
                        ],
                        "lineage": [],
                        "params": {
                            "max_votes_per_user": 1,
                            "min_votes": 99,
                            "mut_sigma": 0.30,
                            "elite_frac": 0.25,
                            "crossover_rate": 0.75,
                        },
                    }
                ],
            }),
        },
    )

    with _ws_server(seed=False, pop_size=6, max_votes=1) as port:
        seed_from_db(default_pop_size=6, default_max_votes=1)
        mummy_ws.set_round_config(1, 80)

        snap = json.loads(mummy_ws.get_room_snapshot_json("lobby"))
        hc_snap = {g["name"]: g for g in snap["goals"]}["HalfCheetah"]
        assert hc_snap["generation"] == 3

        # 3. Simulate a transient error during evolve_population: room must NOT stay wedged on evolving=True
        real_evolve = ws_bridge.evolve_population
        fail_once = {"boom": True}

        def flaky_evolve(*args, **kwargs):
            if fail_once["boom"]:
                fail_once["boom"] = False
                raise RuntimeError("transient evolution error")
            return real_evolve(*args, **kwargs)

        monkeypatch.setattr(ws_bridge, "evolve_population", flaky_evolve)

        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=tester&cid=testcid00001") as ws:
            _recv_until(ws, "identity")
            evo = _recv_until(ws, "evolution_state")
            hc_evo = {g["name"]: g for g in evo["goals"]}["HalfCheetah"]
            assert hc_evo["generation"] == 3
            assert hc_evo["elite_frac"] == 0.05

            ws.send(json.dumps({
                "type": "cast_vote", "goal": "HalfCheetah", "generation": 3, "index": 0, "vote": 1,
            }))
            # First countdown attempt triggers flaky_evolve -> cancel_goal_evolve resets evolving=False,
            # restarts countdown on preserved votes, and second attempt advances cleanly to generation 4!
            saw_recovery = False
            updated = None
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=2.0))
                if msg.get("type") == "votes_updated" and msg.get("goal") == "HalfCheetah":
                    if not fail_once["boom"] and msg.get("evolving") is False:
                        saw_recovery = True
                elif msg.get("type") == "goal_updated" and msg.get("goal", {}).get("name") == "HalfCheetah":
                    updated = msg["goal"]
                    break
            assert not fail_once["boom"], "flaky_evolve was never invoked"
            assert saw_recovery, "Failed evolve job did not reset goal.evolving to False"
            assert updated is not None and updated["generation"] == 4


@pytest.mark.django_db
def test_crowd_trust_changed_items_dedup_and_ws_nginx_timeout():
    from pathlib import Path
    from direct_evolution_together.crowd_trust import submit_eval_attestations

    r1 = submit_eval_attestations(
        room="lobby",
        goal="HalfCheetah",
        generation=0,
        contributor_id="peer_alpha_01",
        results=[{
            "hash": "11223344556677889900",
            "summary": {"primary_value": 5.2, "mean_distance": 5.2, "mean_upright": 0.8},
        }],
    )
    assert len(r1["changed_items"]) == 1
    assert r1["changed_items"][0]["trust"]["status"] == "pending"

    r2 = submit_eval_attestations(
        room="lobby",
        goal="HalfCheetah",
        generation=0,
        contributor_id="peer_beta_02",
        results=[{
            "hash": "11223344556677889900",
            "summary": {"primary_value": 5.2, "mean_distance": 5.2, "mean_upright": 0.8},
        }],
    )
    assert len(r2["changed_items"]) == 1
    assert r2["changed_items"][0]["trust"]["status"] == "verified"

    # Subsequent spot-check with identical consensus summary does not trigger redundant broadcast items
    r3 = submit_eval_attestations(
        room="lobby",
        goal="HalfCheetah",
        generation=0,
        contributor_id="peer_gamma_03",
        results=[{
            "hash": "11223344556677889900",
            "summary": {"primary_value": 5.2, "mean_distance": 5.2, "mean_upright": 0.8},
        }],
    )
    assert len(r3["items"]) == 1
    assert r3["changed_items"] == []

    nginx_tpl = (Path(__file__).resolve().parent.parent / "deploy" / "nginx.conf.tpl").read_text(encoding="utf-8")
    assert "proxy_read_timeout 120;" in nginx_tpl
    assert "proxy_send_timeout 86400;" in nginx_tpl


@pytest.mark.django_db
def test_general_scene_compiler_so101_and_microduck_assets(client, tmp_path):
    from pathlib import Path
    import struct
    import mujoco
    import numpy as np
    from direct_evolution_together.environments.scene_assets import (
        compile_mjcf_scene,
        unpack_vfs_entries,
    )

    # 1. Verify precompiled Microduck scene assets & endpoints serve cleanly with immutable ETag + gzip
    for url, kind in (
        ("/assets/scene_cache.js", "javascript"),
        ("/assets/scenes/microduck/manifest.json", "json"),
        ("/assets/scenes/microduck/physics.bin", "octet-stream"),
        ("/assets/scenes/microduck/visual.bin", "octet-stream"),
    ):
        resp = client.get(url, HTTP_ACCEPT_ENCODING="gzip")
        assert resp.status_code == 200, f"{url} returned {resp.status_code}"
        assert kind in resp["Content-Type"].lower()

    phys_gz = client.get("/assets/scenes/microduck/physics.bin", HTTP_ACCEPT_ENCODING="gzip")
    assert phys_gz.get("Content-Encoding") == "gzip"
    assert len(phys_gz.content) < 1_500_000  # ~1.1 MB gzipped down from 23 MB raw STLs
    phys_304 = client.get(
        "/assets/scenes/microduck/physics.bin",
        HTTP_ACCEPT_ENCODING="gzip",
        HTTP_IF_NONE_MATCH=phys_gz["ETag"],
    )
    assert phys_304.status_code == 304

    manifest = client.get("/api/sim/scene/microduck/").json()
    assert manifest["ok"] is True
    assert manifest["scene_id"] == "microduck"
    assert manifest["visual_stats"]["body_mesh_count"] == 15
    assert manifest["visual_stats"]["total_tris"] > 10_000

    # 2. Generalizability test: compile a synthetic so101-style 4-DOF robotic arm MJCF + binary STL
    #    WITHOUT explicit <inertial> tags -> verify inertial baking, visual mesh stripping, & 0.0 physics error!
    def _write_tetra_stl(stl_path: Path, scale: float) -> None:
        v = np.array(
            [
                [0.0, 0.0, 0.0],
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, scale],
            ],
            dtype=np.float32,
        )
        faces = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
        buf = bytearray(80)
        buf.extend(struct.pack("<I", len(faces)))
        for i0, i1, i2 in faces:
            n = np.cross(v[i1] - v[i0], v[i2] - v[i0])
            n /= max(1e-8, float(np.linalg.norm(n)))
            buf.extend(struct.pack("<12fH", *n, *v[i0], *v[i1], *v[i2], 0))
        stl_path.write_bytes(bytes(buf))

    src_dir = tmp_path / "so101_src"
    meshes_dir = src_dir / "meshes"
    meshes_dir.mkdir(parents=True)
    _write_tetra_stl(meshes_dir / "visual_housing.stl", 0.09)
    _write_tetra_stl(meshes_dir / "gripper_tip.stl", 0.03)

    entry_xml = src_dir / "so101_scene.xml"
    entry_xml.write_text(
        """<mujoco model="so101_arm">
  <compiler angle="radian" meshdir="meshes"/>
  <option timestep="0.005"/>
  <asset>
    <material name="orange_abs" rgba="0.95 0.45 0.12 1"/>
    <material name="dark_metal" rgba="0.18 0.20 0.24 1"/>
    <mesh name="housing_vis" file="visual_housing.stl"/>
    <mesh name="tip_col" file="gripper_tip.stl"/>
  </asset>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.05"/>
    <body name="shoulder_pan" pos="0 0 0.08">
      <joint name="j1" type="hinge" axis="0 0 1" damping="0.2"/>
      <geom type="mesh" mesh="housing_vis" material="orange_abs" contype="0" conaffinity="0" mass="0.25"/>
      <geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.02" material="dark_metal"/>
      <body name="upper_arm" pos="0 0 0.12">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0.15"/>
        <geom type="mesh" mesh="housing_vis" material="orange_abs" contype="0" conaffinity="0" mass="0.18"/>
        <geom type="box" pos="0 0 0.08" size="0.018 0.018 0.08" material="orange_abs"/>
        <body name="forearm" pos="0 0 0.16">
          <joint name="j3" type="hinge" axis="0 1 0" damping="0.10"/>
          <geom type="cylinder" pos="0 0 0.06" size="0.014 0.06" material="dark_metal"/>
          <body name="wrist_gripper" pos="0 0 0.12">
            <joint name="j4" type="hinge" axis="1 0 0" damping="0.05"/>
            <geom type="mesh" mesh="tip_col" material="dark_metal" contype="1" conaffinity="1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="15"/>
    <position name="a2" joint="j2" kp="15"/>
    <position name="a3" joint="j3" kp="10"/>
    <position name="a4" joint="j4" kp="5"/>
  </actuator>
</mujoco>
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "so101_compiled"
    so_manifest = compile_mjcf_scene("so101", entry_xml, out_dir)
    assert so_manifest["scene_id"] == "so101"
    assert so_manifest["nq"] == 4 and so_manifest["nu"] == 4
    assert so_manifest["visual_stats"]["body_mesh_count"] == 4

    vfs_files = unpack_vfs_entries((out_dir / "physics.bin").read_bytes())
    assert "meshes/visual_housing.stl" not in vfs_files  # visual-only STL stripped
    assert "meshes/gripper_tip.stl" in vfs_files  # collision STL preserved
    stripped_xml = vfs_files["so101_scene.xml"].decode("utf-8")
    assert "<inertial " in stripped_xml  # baked automatically from full MjModel!

    # Verify bit-exact physics parity between original MJCF and stripped DETVFS1 archive
    orig_m = mujoco.MjModel.from_xml_path(str(entry_xml))
    orig_d = mujoco.MjData(orig_m)
    unpacked_dir = tmp_path / "so101_vfs"
    for rel_p, payload in vfs_files.items():
        dst = unpacked_dir / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)
    comp_m = mujoco.MjModel.from_xml_path(str(unpacked_dir / "so101_scene.xml"))
    comp_d = mujoco.MjData(comp_m)
    for step in range(100):
        ctrl = np.array([0.4 * np.sin(0.1 * step + k) for k in range(4)], dtype=np.float64)
        orig_d.ctrl[:] = ctrl
        comp_d.ctrl[:] = ctrl
        mujoco.mj_step(orig_m, orig_d)
        mujoco.mj_step(comp_m, comp_d)
    assert float(np.max(np.abs(orig_d.qpos - comp_d.qpos))) < 1e-9
    assert float(np.max(np.abs(orig_d.qvel - comp_d.qvel))) < 1e-9

    # Verify scene_cache.js parseVisualMeshpack parses both so101 and microduck visual.bin cleanly
    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"
    scene_cache_js = str(pkg_dir / "frontend" / "scene_cache.js")
    so_vis_path = str(out_dir / "visual.bin")
    md_vis_path = str(pkg_dir / "assets" / "scenes" / "microduck" / "visual.bin")
    parse_check = f"""
const fs = require("fs");
const sc = require({json.dumps(scene_cache_js)});
const b1 = fs.readFileSync({json.dumps(so_vis_path)});
const b2 = fs.readFileSync({json.dumps(md_vis_path)});
const p1 = sc.parseVisualMeshpack(b1.buffer.slice(b1.byteOffset, b1.byteOffset + b1.byteLength), {{}});
const p2 = sc.parseVisualMeshpack(b2.buffer.slice(b2.byteOffset, b2.byteOffset + b2.byteLength), {json.dumps(manifest)});
console.log(JSON.stringify({{
  soBodies: p1.bodyMeshes.length,
  mdBodies: p2.bodyMeshes.length,
  mdTris: p2.bodyMeshes.reduce((a, b) => a + b.numTris, 0),
}}));
"""
    parsed = json.loads(subprocess.check_output(["node", "-e", parse_check], text=True))
    assert parsed["soBodies"] == 4
    assert parsed["mdBodies"] == 15
    assert parsed["mdTris"] == manifest["visual_stats"]["total_tris"]


@pytest.mark.django_db(transaction=True)
def test_populora_checkpoint_roundtrip_and_multi_round_crowd_evolution(client, settings):
    import time
    from django.core.files.uploadedfile import SimpleUploadedFile
    from django.test import Client

    # 1. Base model API + client-lock enforcement on server eval/rollout/video for microduck
    bm_resp = client.get("/api/sim/base-model/?task=microduck")
    assert bm_resp.status_code == 200
    base_model = bm_resp.json()
    assert base_model["ok"] is True
    assert base_model["arch"] == "gru_mlp"
    assert base_model["obs_dim"] == 55 and base_model["action_dim"] == 14
    assert len(base_model["base_hash"]) == 16

    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({"name": "Duck Crowd Lab", "task": "microduck", "population_size": 8}),
        content_type="application/json",
    )
    assert room_resp.status_code == 200
    rdata = room_resp.json()
    slug = rdata["slug"]
    assert rdata["task"] == "microduck"
    assert rdata["population_size"] == 8

    # Client-locked enforcement: server refuses heavy Microduck physics & video
    sample_resp = client.get(rdata["url"])
    assert sample_resp.status_code == 200
    assert 'id="auto-evolve-btn"' in sample_resp.content.decode("utf-8")

    # Export .pt & .zip from initial room state and validate/reseed in another room
    from direct_evolution_together.models import RoomEvolutionState

    init_state = json.loads(RoomEvolutionState.objects.get(room=slug).state_json)
    g0 = init_state["goals"][0]["genomes"][0]
    assert g0["kind"] == "populora" and g0["base_hash"] == base_model["base_hash"]

    for bad_ep, body in (
        ("/api/sim/eval-batch/", {"task": "microduck", "genomes": [g0]}),
        ("/api/sim/rollout/", {"task": "microduck", "genome": g0, "seed": 0}),
        ("/api/render/video/", {"task": "microduck", "genome": g0, "seed": 0}),
    ):
        r_lock = client.post(bad_ep, data=json.dumps(body), content_type="application/json")
        assert r_lock.status_code == 400

    pt_exp = client.post(
        "/export/weights/",
        data=json.dumps({"goal": "Duck Crowd Lab", "task": "microduck", "generation": 0, "index": 0, "genome": g0}),
        content_type="application/json",
    )
    assert pt_exp.status_code == 200

    zip_exp = client.post(
        "/export/bundle/",
        data=json.dumps({"goal": "Duck Crowd Lab", "task": "microduck", "generation": 0, "index": 0, "genome": g0}),
        content_type="application/json",
    )
    assert zip_exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_exp.content)) as zf:
        znames = zf.namelist()
        assert any(n.endswith("/weights.pt") for n in znames)
        run_py = [n for n in znames if n.endswith("/run.py")][0]
        compile(zf.read(run_py).decode("utf-8"), "run.py", "exec")

    val_resp = client.post(
        "/api/weights/validate/",
        {
            "task": "microduck",
            "weights": [
                SimpleUploadedFile("duck0.pt", pt_exp.content),
                SimpleUploadedFile("duck0_bundle.zip", zip_exp.content),
            ],
        },
    )
    assert val_resp.status_code == 200
    v_strains = val_resp.json()["strains"]
    assert len(v_strains) == 2
    assert v_strains[0]["genome"]["hash"] == v_strains[1]["genome"]["hash"]
    assert v_strains[0]["genome"]["base_hash"] == g0["base_hash"]

    # Verify exported merged state_dict loads cleanly with strict=True into GRUMLPPolicy
    import copy
    from direct_evolution_together.environments.microduck import MICRODUCK_POLICY_SPEC
    from direct_evolution_together.populora_engine import get_or_create_base_model, save_populora_checkpoint_bytes

    strict_policy = copy.deepcopy(get_or_create_base_model(MICRODUCK_POLICY_SPEC)[0])
    orig_sd = torch.load(io.BytesIO(pt_exp.content), map_location="cpu", weights_only=True)
    strict_policy.load_state_dict(orig_sd, strict=True)
    re_saved_sd = torch.load(
        io.BytesIO(save_populora_checkpoint_bytes(v_strains[0]["genome"], MICRODUCK_POLICY_SPEC)),
        map_location="cpu",
        weights_only=True,
    )
    for k in orig_sd:
        assert float((orig_sd[k].float() - re_saved_sd[k].float()).abs().max()) < 5e-3

    reseed_room = client.post(
        "/api/rooms/",
        {
            "name": "Duck Reseeded",
            "task": "microduck",
            "population_size": "8",
            "weights": [SimpleUploadedFile("duck0.pt", pt_exp.content)],
        },
    )
    assert reseed_room.status_code == 200 and reseed_room.json()["seeded"] == 1

    # 2. Live WebSocket + Crowd Simulation Phase + Multi-Round PopuLoRA Evolution (pop=8)
    with _ws_server(seed=True, pop_size=8, max_votes=4) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        seed_from_db(default_pop_size=8, default_max_votes=4)
        mummy_ws.set_round_config(2, 80)

        peer_a, peer_b = Client(), Client()

        def _submit_crowd_batch(http_peer, goal_name: str, gen: int, genomes: list[dict], offset: float = 0.0):
            results = []
            for idx, cand in enumerate(genomes):
                ret = 12.0 + 3.5 * idx + offset
                dist = 0.15 + 0.08 * idx
                traj = [[round(0.05 * (idx + 1) + 0.01 * t + 0.002 * d, 4) for d in range(16)] for t in range(12)]
                pose0 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] + [float(idx) * 0.02, 0.0, 0.14, 1.0, 0.0, 0.0, 0.0] + [0.0] * (14 * 7)
                results.append({
                    "hash": cand["hash"],
                    "summary": {
                        "return": ret,
                        "primary_value": ret,
                        "mean_distance": dist,
                        "min_distance": dist * 0.9,
                        "mean_steps": 220.0 + idx * 10.0,
                        "primary_display": f"{ret:+.1f} ret ({dist:+.2f}m)",
                        "badge_text": f"{dist:+.2f}m",
                        "tier": "mid",
                    },
                    "traj_sample": traj,
                    "replay": {"body_poses": [pose0, pose0], "pose_stride": 2, "vx_trace": [0.2, 0.25]},
                })
            resp = http_peer.post(
                f"/api/rooms/{slug}/crowd/results/",
                data=json.dumps({"goal": goal_name, "generation": gen, "results": results}),
                content_type="application/json",
            )
            assert resp.status_code == 200
            return resp.json()

        # Phase A: 2 peers connected -> adaptive quorum = 2; Phase 1 blocks blind votes, unlocks Phase 2 at 8/8!
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=alice&cid=alice0000001") as ws_a,
            connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=bob&cid=bob000000002") as ws_b,
        ):
            _recv_until(ws_a, "identity")
            evo0 = _recv_until(ws_a, "evolution_state")
            _recv_until(ws_b, "evolution_state")
            goal0 = evo0["goals"][0]
            gname = goal0["name"]
            assert goal0["generation"] == 0
            assert goal0["phase"] == "simulating"
            assert goal0["sim_phase_enabled"] is True
            assert goal0["auto_evolve"] is False
            assert len(goal0["genomes"]) == 8

            # Blind vote during Phase 1 ("simulating") must be rejected with simulations-running throttle
            ws_a.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 0, "vote": 1}))
            throttled = _recv_until(ws_a, "vote_throttled")
            assert "Simulations still running" in throttled["message"]

            # Peer A submits all 8 -> with 2 peers in room, quorum=2 so verifiedCount == 0 (still simulating)
            sub_a = _submit_crowd_batch(peer_a, gname, 0, goal0["genomes"], offset=0.0)
            assert sub_a["quorum"] == 2
            assert sub_a["verified_count"] == 0

            # Peer B corroborates all 8 -> quorum reached (8/8 verified) -> phase transitions to "voting"!
            sub_b = _submit_crowd_batch(peer_b, gname, 0, goal0["genomes"], offset=0.02)
            assert sub_b["quorum"] == 2
            assert sub_b["verified_count"] == 8

            unlocked = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws_a.recv(timeout=2.0))
                if msg.get("type") == "votes_updated" and msg.get("goal") == gname and msg.get("phase") == "voting":
                    unlocked = msg
                    break
            assert unlocked is not None
            assert unlocked["sim_completed"] == 8 and unlocked["sim_total"] == 8

            # Crowd evals endpoint returns peer 3D replay poses cleanly
            evals_g0 = peer_a.get(f"/api/rooms/{slug}/crowd/evals/?goal={gname}&generation=0").json()
            assert len(evals_g0["items"]) == 8
            assert "replay" in evals_g0["items"][0] and len(evals_g0["items"][0]["replay"]["body_poses"]) == 2

            # Cast 4 votes (half of pop=8) in Phase 2 -> triggers PopuLoRA evolution -> Gen 1!
            assert goal0["min_votes"] == 4
            ws_a.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 7, "vote": 1}))
            ws_b.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 6, "vote": 1}))
            ws_a.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 5, "vote": 1}))
            ws_b.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 4, "vote": 1}))
            gen1 = _recv_until(ws_a, "goal_updated", timeout=8.0)["goal"]
            assert gen1["generation"] == 1
            assert gen1["phase"] == "simulating"
            assert gen1["sim_completed"] == 0
            assert len(gen1["genomes"]) == 8
            assert all(g["kind"] == "populora" and g["base_hash"] == base_model["base_hash"] for g in gen1["genomes"])
            # Slot 0 champion backup preserves top candidate's weights/hash or evolves diverse LoRA deltas
            assert len({g["hash"] for g in gen1["genomes"]}) >= 6

        # Phase B: Solo client (only alice connected -> adaptive quorum = 1) + Auto-Evolve across 3 full rounds!
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=alice&cid=alice0000001") as ws_solo:
            _recv_until(ws_solo, "identity")
            cur_goal = _recv_until(ws_solo, "evolution_state")["goals"][0]
            assert cur_goal["generation"] == 1

            # Enable hands-free Auto-Evolve over WebSocket
            ws_solo.send(json.dumps({"type": "set_auto_evolve", "goal": gname, "enabled": True}))
            ae_upd = _recv_until(ws_solo, "votes_updated")
            assert ae_upd["auto_evolve"] is True

            # Simulate 3 consecutive generations (Gen 1 -> Gen 2 -> Gen 3 -> Gen 4) solo without casting manual votes!
            for expected_next_gen in (2, 3, 4):
                cur_gen = expected_next_gen - 1
                sub_solo = _submit_crowd_batch(peer_a, gname, cur_gen, cur_goal["genomes"])
                assert sub_solo["quorum"] == 1
                assert sub_solo["verified_count"] == 8

                next_goal = None
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    msg = _decode_ws_message(ws_solo.recv(timeout=3.0))
                    if msg.get("type") == "goal_updated" and msg.get("goal", {}).get("name") == gname:
                        next_goal = msg["goal"]
                        break
                assert next_goal is not None, f"Auto-Evolve did not advance to Gen {expected_next_gen}"
                assert next_goal["generation"] == expected_next_gen
                assert next_goal["auto_evolve"] is True
                assert next_goal["phase"] == "simulating"
                assert len(next_goal["genomes"]) == 8
                cur_goal = next_goal


def test_microduck_wasm_worker_and_populora_network_viz_in_node(tmp_path):
    from pathlib import Path
    from direct_evolution_together.environments import get_task_specs_payload
    from direct_evolution_together.environments.microduck import MICRODUCK_POLICY_SPEC
    from direct_evolution_together.populora_engine import (
        create_populora_population,
        get_or_create_base_model,
    )

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"
    _, base_hash, base_payload = get_or_create_base_model(MICRODUCK_POLICY_SPEC)
    genomes = create_populora_population("microduck", MICRODUCK_POLICY_SPEC, pop_size=8)
    assert len(genomes) == 8 and all(g["base_hash"] == base_hash for g in genomes)

    # 1. Verify DetNetworkViz builds low-rank PopuLoRA adapter graph + delta-W matrices
    nv_js = str(pkg_dir / "frontend" / "network_viz.js")
    specs = get_task_specs_payload()
    nv_check = f"""
const nv = require({json.dumps(nv_js)});
const model = nv.buildGraphModel({json.dumps(genomes[0])}, {json.dumps(specs["microduck"])});
console.log(JSON.stringify({{
  kind: model.kind,
  nodeCount: model.nodes.length,
  edgeCount: model.edges.length,
  matrixCount: model.matrices.length,
  firstMat: [model.matrices[0].dIn, model.matrices[0].dOut],
}}));
"""
    nv_out = json.loads(subprocess.check_output(["node", "-e", nv_check], text=True))
    assert nv_out["kind"] == "populora"
    assert nv_out["matrixCount"] == 4
    assert nv_out["firstMat"] == [16, 16]
    assert nv_out["edgeCount"] > 0

    # 2. Verify frontend/sim_worker.js executes all 8 PopuLoRA Microduck genomes in @mujoco/mujoco WASM
    worker_src = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    phys_bin = str(pkg_dir / "assets" / "scenes" / "microduck" / "physics.bin")
    wasm_js = (pkg_dir / "assets" / "vendor" / "mujoco" / "mujoco.js").as_uri()
    data_json = tmp_path / "worker_input.json"
    data_json.write_text(
        json.dumps({"baseModel": base_payload, "specs": specs, "genomes": genomes}),
        encoding="utf-8",
    )
    harness_mjs = tmp_path / "worker_harness.mjs"
    harness_mjs.write_text(
        f"""
import fs from "fs";
const physBuf = fs.readFileSync({json.dumps(phys_bin)});
const inp = JSON.parse(fs.readFileSync({json.dumps(str(data_json))}, "utf8"));
const responses = new Map();
let listener = null;
globalThis.self = {{
  location: {{ origin: "http://localhost:8000" }},
  addEventListener: (ev, fn) => {{ if (ev === "message") listener = fn; }},
  postMessage: (msg) => {{
    const r = responses.get(msg.reqId);
    if (r) r(msg);
  }},
}};
{worker_src}
function send(reqId, payload) {{
  return new Promise((resolve) => {{
    responses.set(reqId, resolve);
    listener({{ data: {{ reqId, ...payload }} }});
  }});
}}
const initRes = await send(1, {{
  type: "init",
  task_specs: inp.specs,
  mujoco_wasm_url: {json.dumps(wasm_js)},
  warmMujoco: true,
}});
if (!initRes.ok) throw new Error(initRes.error);
const batchRes = await send(2, {{
  type: "evalBatch",
  taskId: "microduck",
  genomes: inp.genomes,
  seeds: [0, 1],
  baseModel: inp.baseModel,
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!batchRes.ok) throw new Error(batchRes.error);
const roRes = await send(3, {{
  type: "rollout",
  taskId: "microduck",
  genome: inp.genomes[0],
  seed: 0,
  max_steps: 60,
  nudge: "fwd",
  includeActivations: true,
  include_geoms: true,
}});
if (!roRes.ok) throw new Error(roRes.error);
console.log(JSON.stringify({{
  engine: batchRes.engine,
  count: batchRes.items.length,
  hasTraj: batchRes.items.every((x) => Array.isArray(x.traj_sample) && x.traj_sample.length > 0),
  hasPoses: batchRes.items.every((x) => Array.isArray(x.primary_rollout.body_poses) && x.primary_rollout.body_poses[0].length === 15 * 7),
  roFrames: roRes.rollout.body_poses.length,
  roActLen: roRes.rollout.stepActivations.length,
  roActLayers: roRes.rollout.stepActivations[0].length,
}}));
""",
        encoding="utf-8",
    )
    wasm_out = json.loads(
        subprocess.check_output(["node", str(harness_mjs)], text=True)
    )
    assert wasm_out["engine"] == "client-wasm"
    assert wasm_out["count"] == 8
    assert wasm_out["hasTraj"] is True
    assert wasm_out["hasPoses"] is True
    assert wasm_out["roFrames"] >= 2
    assert wasm_out["roActLen"] >= 1
    assert wasm_out["roActLayers"] == 5


@pytest.mark.django_db
def test_unitree_go2_scene_assets_populora_and_wasm_worker(client, tmp_path):
    import math
    from pathlib import Path
    from django.core.files.uploadedfile import SimpleUploadedFile
    from direct_evolution_together.environments import (
        UNITREE_GO2_POLICY_SPEC,
        create_task_population,
        get_task_specs_payload,
        unpack_vfs_entries,
    )
    from direct_evolution_together.populora_engine import (
        evolve_populora_population,
        get_or_create_base_model,
        reset_populora_goal_runtime,
    )

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"

    # 1. Verify precompiled Unitree Go2 assets (27.7MB raw OBJs -> <20KB physics.bin + 13-body visual.bin)
    m_resp = client.get("/api/sim/scene/unitree_go2/")
    assert m_resp.status_code == 200
    manifest = m_resp.json()
    assert manifest["scene_id"] == "unitree_go2"
    assert manifest["physics_bytes"] < 20_000
    assert manifest["collision_meshes"] == []
    assert manifest["visual_stats"]["body_mesh_count"] == 13

    phys_resp = client.get(f"/assets/{manifest['physics_asset']}", HTTP_ACCEPT_ENCODING="gzip")
    vis_resp = client.get(f"/assets/{manifest['visual_asset']}", HTTP_ACCEPT_ENCODING="gzip")
    assert phys_resp.status_code == 200 and vis_resp.status_code == 200

    raw_phys = (pkg_dir / "assets" / "scenes" / "unitree_go2" / "physics.bin").read_bytes()
    vfs = unpack_vfs_entries(raw_phys)
    assert set(vfs.keys()) == {"go2_walk.xml", "scene_walk.xml"}
    assert not any(k.endswith(".obj") for k in vfs)

    # 2. Verify Unitree Go2 PopuLoRA base model, .pt export/upload roundtrip, & client_locked policy
    bm_resp = client.get("/api/sim/base-model/?task=unitree_go2&seed=1")
    assert bm_resp.status_code == 200
    bm_json = bm_resp.json()
    assert bm_json["obs_dim"] == 49
    assert bm_json["action_dim"] == 12

    torch.manual_seed(7)
    genomes = create_task_population("unitree_go2", 8)
    assert len(genomes) == 8
    assert all(g["kind"] == "populora" and g["task"] == "unitree_go2" for g in genomes)

    exp_resp = client.post(
        "/export/weights/",
        data=json.dumps({
            "genome": genomes[0],
            "goal": "Unitree Go2",
            "generation": 0,
            "index": 0,
            "task": "unitree_go2",
        }),
        content_type="application/json",
    )
    assert exp_resp.status_code == 200
    val_resp = client.post(
        "/api/weights/validate/",
        data={
            "task": "unitree_go2",
            "files": [SimpleUploadedFile("unitree_go2_gen0_0.pt", exp_resp.content)],
        },
    )
    assert val_resp.status_code == 200
    v_data = val_resp.json()
    assert v_data["ok"] is True
    assert v_data["strains"][0]["genome"]["task"] == "unitree_go2"

    # Server refuses server-side rollout & video for client_locked unitree_go2
    ro_deny = client.post(
        "/api/sim/rollout/",
        data=json.dumps({"task": "unitree_go2", "genome": genomes[0], "seed": 0}),
        content_type="application/json",
    )
    assert ro_deny.status_code == 400 and ro_deny.json()["ok"] is False

    # 3. Verify frontend/sim_worker.js evaluates all 8 Go2 PopuLoRA genomes in @mujoco/mujoco WASM
    _, _, base_payload = get_or_create_base_model(UNITREE_GO2_POLICY_SPEC, base_seed=1)
    specs = get_task_specs_payload()
    worker_src = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    phys_bin = str(pkg_dir / "assets" / "scenes" / "unitree_go2" / "physics.bin")
    wasm_js = (pkg_dir / "assets" / "vendor" / "mujoco" / "mujoco.js").as_uri()
    data_json = tmp_path / "go2_worker_input.json"
    data_json.write_text(
        json.dumps({"baseModel": base_payload, "specs": specs, "genomes": genomes}),
        encoding="utf-8",
    )
    harness_mjs = tmp_path / "go2_worker_harness.mjs"
    harness_mjs.write_text(
        f"""
import fs from "fs";
const physBuf = fs.readFileSync({json.dumps(phys_bin)});
const inp = JSON.parse(fs.readFileSync({json.dumps(str(data_json))}, "utf8"));
const responses = new Map();
let listener = null;
globalThis.self = {{
  location: {{ origin: "http://localhost:8000" }},
  addEventListener: (ev, fn) => {{ if (ev === "message") listener = fn; }},
  postMessage: (msg) => {{
    const r = responses.get(msg.reqId);
    if (r) r(msg);
  }},
}};
{worker_src}
function send(reqId, payload) {{
  return new Promise((resolve) => {{
    responses.set(reqId, resolve);
    listener({{ data: {{ reqId, ...payload }} }});
  }});
}}
const initRes = await send(1, {{
  type: "init",
  task_specs: inp.specs,
  mujoco_wasm_url: {json.dumps(wasm_js)},
  warmMujoco: true,
  warmTaskId: "unitree_go2",
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!initRes.ok) throw new Error(initRes.error);
const batchRes = await send(2, {{
  type: "evalBatch",
  taskId: "unitree_go2",
  genomes: inp.genomes,
  seeds: [0, 1],
  baseModel: inp.baseModel,
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!batchRes.ok) throw new Error(batchRes.error);
const roRes = await send(3, {{
  type: "rollout",
  taskId: "unitree_go2",
  genome: inp.genomes[0],
  seed: 0,
  max_steps: 60,
  nudge: "fwd",
  includeActivations: true,
}});
if (!roRes.ok) throw new Error(roRes.error);
console.log(JSON.stringify({{
  engine: batchRes.engine,
  count: batchRes.items.length,
  summaries: batchRes.items.map((x) => x.summary),
  trajs: batchRes.items.map((x) => x.traj_sample),
  poseRowLen: batchRes.items[0].primary_rollout.body_poses[0].length,
  roFrames: roRes.rollout.body_poses.length,
  roStepTraceLen: roRes.rollout.stepTrace[0].length,
  roActLayers: roRes.rollout.stepActivations[0].length,
}}));
""",
        encoding="utf-8",
    )
    wasm_out = json.loads(subprocess.check_output(["node", str(harness_mjs)], text=True))
    assert wasm_out["engine"] == "client-wasm"
    assert wasm_out["count"] == 8
    assert wasm_out["poseRowLen"] == 13 * 7
    assert wasm_out["roFrames"] >= 2
    assert wasm_out["roStepTraceLen"] == 5
    assert wasm_out["roActLayers"] == 5
    assert all(len(t) == 16 and len(t[0]) == 22 for t in wasm_out["trajs"])
    assert all(
        isinstance(s["return"], (int, float)) and math.isfinite(s["return"]) and s["min_steps"] > 0
        for s in wasm_out["summaries"]
    )

    # 4. Verify PopuLoRA evolution step accepts the 22-D WASM Go2 trajectories cleanly
    reset_populora_goal_runtime("lobby", "Unitree Go2")
    eval_map = {
        genomes[i]["hash"]: {
            "summary": wasm_out["summaries"][i],
            "traj_sample": wasm_out["trajs"][i],
        }
        for i in range(8)
    }
    next_genomes, top_score = evolve_populora_population(
        room="lobby",
        goal="Unitree Go2",
        task_id="unitree_go2",
        generation=0,
        policy_spec=UNITREE_GO2_POLICY_SPEC,
        genome_dicts=genomes,
        scores=[0] * 8,
        up_counts=[0] * 8,
        eval_by_hash=eval_map,
        pop_size=8,
        elite_frac=0.25,
    )
    assert len(next_genomes) == 8
    assert all(g["task"] == "unitree_go2" for g in next_genomes)
    assert isinstance(top_score, int) and top_score > -200


@pytest.mark.django_db
def test_so101_arm_scene_assets_populora_and_wasm_worker(client, tmp_path):
    import math
    from pathlib import Path
    from django.core.files.uploadedfile import SimpleUploadedFile
    from direct_evolution_together.environments import (
        SO101_POLICY_SPEC,
        create_task_population,
        get_task_specs_payload,
        unpack_vfs_entries,
    )
    from direct_evolution_together.populora_engine import (
        evolve_populora_population,
        get_or_create_base_model,
        reset_populora_goal_runtime,
    )
    from direct_evolution_together.ws_bridge import _ensure_lobby_default_goals

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"

    # 1. Verify _ensure_lobby_default_goals keeps Butterfly as default tab #0 and Lunar Lander + robotics in order
    partial_lobby = json.dumps({
        "default_params": {"max_votes_per_user": 20, "min_votes": 3, "mut_sigma": 0.3, "elite_frac": 0.25, "crossover_rate": 0.75},
        "goals": [
            {"name": "Unitree Go2", "task": "unitree_go2", "generation": 1, "genomes": create_task_population("unitree_go2", 8), "lineage": [], "params": {"max_votes_per_user": 20, "min_votes": 3, "mut_sigma": 0.3, "elite_frac": 0.25, "crossover_rate": 0.75}},
            {"name": "Microduck", "task": "microduck", "generation": 0, "genomes": create_task_population("microduck", 8), "lineage": [], "params": {"max_votes_per_user": 20, "min_votes": 3, "mut_sigma": 0.3, "elite_frac": 0.25, "crossover_rate": 0.75}},
        ],
    })
    upgraded_json, changed = _ensure_lobby_default_goals(partial_lobby, default_pop_size=8, default_max_votes=20)
    assert changed is True
    upgraded_names = [g["name"] for g in json.loads(upgraded_json)["goals"]]
    assert upgraded_names[:8] == [
        "Butterfly",
        "Galaxy",
        "Creature",
        "Lunar Lander",
        "Snake",
        "Microduck",
        "Unitree Go2",
        "SO-102 Arm",
    ]

    # 2. Verify precompiled SO-101 assets (17.9MB raw STLs -> <15KB physics.bin + 8-body visual.bin with cube)
    m_resp = client.get("/api/sim/scene/so101/")
    assert m_resp.status_code == 200
    manifest = m_resp.json()
    assert manifest["scene_id"] == "so101"
    assert manifest["physics_bytes"] < 15_000
    assert manifest["collision_meshes"] == []
    assert manifest["visual_stats"]["body_mesh_count"] == 8
    assert "cube" in manifest["body_names"]

    raw_phys = (pkg_dir / "assets" / "scenes" / "so101" / "physics.bin").read_bytes()
    vfs = unpack_vfs_entries(raw_phys)
    assert set(vfs.keys()) == {"scene_pick.xml", "so101_arm.xml"}
    assert not any(k.endswith(".stl") for k in vfs)

    # 3. Verify SO-101 PopuLoRA base model & .pt export/upload roundtrip
    bm_resp = client.get("/api/sim/base-model/?task=so101&seed=1")
    assert bm_resp.status_code == 200
    bm_json = bm_resp.json()
    assert bm_json["obs_dim"] == 33
    assert bm_json["action_dim"] == 6

    genomes = create_task_population("so101", 8)
    assert len(genomes) == 8
    assert all(g["kind"] == "populora" and g["task"] == "so101" for g in genomes)

    exp_resp = client.post(
        "/export/weights/",
        data=json.dumps({
            "genome": genomes[0],
            "goal": "SO-101 Arm",
            "generation": 0,
            "index": 0,
            "task": "so101",
        }),
        content_type="application/json",
    )
    assert exp_resp.status_code == 200
    val_resp = client.post(
        "/api/weights/validate/",
        data={
            "task": "so101",
            "files": [SimpleUploadedFile("so101_gen0_0.pt", exp_resp.content)],
        },
    )
    assert val_resp.status_code == 200
    assert val_resp.json()["strains"][0]["genome"]["task"] == "so101"

    # 4. Verify frontend/sim_worker.js evaluates all 8 SO-101 PopuLoRA genomes in @mujoco/mujoco WASM
    _, _, base_payload = get_or_create_base_model(SO101_POLICY_SPEC, base_seed=1)
    specs = get_task_specs_payload()
    worker_src = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    phys_bin = str(pkg_dir / "assets" / "scenes" / "so101" / "physics.bin")
    wasm_js = (pkg_dir / "assets" / "vendor" / "mujoco" / "mujoco.js").as_uri()
    data_json = tmp_path / "so101_worker_input.json"
    data_json.write_text(
        json.dumps({"baseModel": base_payload, "specs": specs, "genomes": genomes}),
        encoding="utf-8",
    )
    harness_mjs = tmp_path / "so101_worker_harness.mjs"
    harness_mjs.write_text(
        f"""
import fs from "fs";
const physBuf = fs.readFileSync({json.dumps(phys_bin)});
const inp = JSON.parse(fs.readFileSync({json.dumps(str(data_json))}, "utf8"));
const responses = new Map();
let listener = null;
globalThis.self = {{
  location: {{ origin: "http://localhost:8000" }},
  addEventListener: (ev, fn) => {{ if (ev === "message") listener = fn; }},
  postMessage: (msg) => {{
    const r = responses.get(msg.reqId);
    if (r) r(msg);
  }},
}};
{worker_src}
function send(reqId, payload) {{
  return new Promise((resolve) => {{
    responses.set(reqId, resolve);
    listener({{ data: {{ reqId, ...payload }} }});
  }});
}}
const initRes = await send(1, {{
  type: "init",
  task_specs: inp.specs,
  mujoco_wasm_url: {json.dumps(wasm_js)},
  warmMujoco: true,
  warmTaskId: "so101",
  env_params: {{ arm_model: "so101" }},
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!initRes.ok) throw new Error(initRes.error);
const batchRes = await send(2, {{
  type: "evalBatch",
  taskId: "so101",
  env_params: {{ arm_model: "so101" }},
  genomes: inp.genomes,
  seeds: [0, 1],
  baseModel: inp.baseModel,
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!batchRes.ok) throw new Error(batchRes.error);
const roRes = await send(3, {{
  type: "rollout",
  taskId: "so101",
  env_params: {{ arm_model: "so101" }},
  genome: inp.genomes[0],
  seed: 0,
  max_steps: 60,
  nudge: "left",
  includeActivations: true,
}});
if (!roRes.ok) throw new Error(roRes.error);
console.log(JSON.stringify({{
  engine: batchRes.engine,
  count: batchRes.items.length,
  summaries: batchRes.items.map((x) => x.summary),
  trajs: batchRes.items.map((x) => x.traj_sample),
  poseRowLen: batchRes.items[0].primary_rollout.body_poses[0].length,
  roFrames: roRes.rollout.body_poses.length,
  roStepTraceLen: roRes.rollout.stepTrace[0].length,
  roActLayers: roRes.rollout.stepActivations[0].length,
}}));
""",
        encoding="utf-8",
    )
    wasm_out = json.loads(subprocess.check_output(["node", str(harness_mjs)], text=True))
    assert wasm_out["engine"] == "client-wasm"
    assert wasm_out["count"] == 8
    assert wasm_out["poseRowLen"] == 8 * 7
    assert wasm_out["roFrames"] >= 2
    assert wasm_out["roStepTraceLen"] == 5
    assert wasm_out["roActLayers"] == 5
    assert all(len(t) == 16 and len(t[0]) == 15 for t in wasm_out["trajs"])
    assert all(
        isinstance(s["return"], (int, float)) and math.isfinite(s["return"])
        for s in wasm_out["summaries"]
    )

    # 5. Verify PopuLoRA evolution step accepts the 15-D WASM SO-101 trajectories cleanly
    reset_populora_goal_runtime("lobby", "SO-101 Arm")
    eval_map = {
        genomes[i]["hash"]: {
            "summary": wasm_out["summaries"][i],
            "traj_sample": wasm_out["trajs"][i],
        }
        for i in range(8)
    }
    next_genomes, _ = evolve_populora_population(
        room="lobby",
        goal="SO-101 Arm",
        task_id="so101",
        generation=0,
        policy_spec=SO101_POLICY_SPEC,
        genome_dicts=genomes,
        scores=[0] * 8,
        up_counts=[0] * 8,
        eval_by_hash=eval_map,
        pop_size=8,
        elite_frac=0.25,
    )
    assert len(next_genomes) == 8
    assert all(g["task"] == "so101" for g in next_genomes)


@pytest.mark.django_db(transaction=True)
def test_lazy_active_tab_ws_loading_and_compact_crowd_wire(client):
    import time
    from direct_evolution_together.crowd_trust import fetch_room_eval_map

    def _recv_raw_type(ws, target_type: str, timeout: float = 5.0) -> tuple[str, dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
            text = gzip.decompress(raw).decode("utf-8") if isinstance(raw, bytes) else raw
            msg = json.loads(text)
            if msg.get("type") == target_type:
                return text, msg
        raise AssertionError(f"Timed out waiting for {target_type}")

    with _ws_server(seed=True) as port:
        mummy_ws.set_round_config(2, 80)
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=eager", max_size=8 * 1024 * 1024) as ws_eager,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=lazy_def&lazy=1") as ws_lazy,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=lazy_bfly&lazy=1&focus=Butterfly") as ws_bfly,
        ):
            raw_eager, evo_eager = _recv_raw_type(ws_eager, "evolution_state")
            raw_lazy, evo_lazy = _recv_raw_type(ws_lazy, "evolution_state")
            raw_bfly, evo_bfly = _recv_raw_type(ws_bfly, "evolution_state")

            assert all(g["genomes_loaded"] is True and len(g["genomes"]) > 0 for g in evo_eager["goals"])
            assert len(raw_eager) > 950_000

            # Default lazy client loads ONLY active first tab ("Butterfly")
            assert evo_lazy["goals"][0]["name"] == "Butterfly"
            assert evo_lazy["goals"][0]["genomes_loaded"] is True
            assert len(evo_lazy["goals"][0]["genomes"]) == 30
            for stub in evo_lazy["goals"][1:]:
                assert stub["genomes_loaded"] is False
                assert stub["genomes"] == []
                assert stub["lineage"] == []
                assert stub["population_size"] >= 8
            assert len(raw_lazy) < 75_000

            # Focused lazy client loads ONLY "Butterfly" (< 75 KB raw vs > 950 KB eager)
            loaded_bfly = [g["name"] for g in evo_bfly["goals"] if g["genomes_loaded"]]
            assert loaded_bfly == ["Butterfly"]
            assert len(raw_bfly) < 75_000

            # Switching tab via select_goal hydrates "SO-102 Arm" on demand
            ws_lazy.send(json.dumps({"type": "select_goal", "goal": "SO-102 Arm", "need_genomes": True}))
            _, so_upd = _recv_raw_type(ws_lazy, "goal_updated")
            assert so_upd["goal"]["name"] == "SO-102 Arm"
            assert so_upd["goal"]["genomes_loaded"] is True
            assert len(so_upd["goal"]["genomes"]) == 8

            # Evolving "Butterfly" sends full Gen 1 to ws_bfly, but a tiny stub (< 650 B) to ws_lazy on "SO-102 Arm"
            ws_bfly.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            ws_eager.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 1, "vote": 1}))

            raw_stub_upd, msg_stub_upd = _recv_raw_type(ws_lazy, "goal_updated", timeout=6.0)
            raw_full_upd, msg_full_upd = _recv_raw_type(ws_bfly, "goal_updated", timeout=6.0)
            assert msg_stub_upd["goal"]["name"] == "Butterfly"
            assert msg_stub_upd["goal"]["generation"] == 1
            assert msg_stub_upd["goal"]["genomes_loaded"] is False
            assert msg_stub_upd["goal"]["genomes"] == []
            assert len(raw_stub_upd) < 650

            assert msg_full_upd["goal"]["name"] == "Butterfly"
            assert msg_full_upd["goal"]["generation"] == 1
            assert msg_full_upd["goal"]["genomes_loaded"] is True
            assert len(msg_full_upd["goal"]["genomes"]) == 30
            assert len(raw_full_upd) > 15_000

            # Compact crowd wire: 201-frame replay subsampled <= 32 keyframes, ACK omits replay/trajSample,
            # GET /crowd/evals omits server-only trajSample while server fetch_room_eval_map retains it.
            md_hash = next(g for g in evo_eager["goals"] if g["name"] == "Microduck")["genomes"][0]["hash"]
            dense_poses = [[float(k * 0.01 + j * 0.001) for j in range(105)] for k in range(201)]
            traj_sample = [[float(r * 0.1 + c * 0.01) for c in range(18)] for r in range(16)]
            post_resp = client.post(
                "/api/rooms/lobby/crowd/results/",
                data=json.dumps({
                    "goal": "Microduck",
                    "generation": 0,
                    "results": [{
                        "hash": md_hash,
                        "summary": {"primary_value": 124.5, "return": 124.5, "mean_distance": 1.42},
                        "traj_sample": traj_sample,
                        "replay": {"body_poses": dense_poses, "pose_stride": 2, "vx_trace": [0.4] * 200},
                    }],
                }),
                content_type="application/json",
            )
            assert post_resp.status_code == 200
            assert len(post_resp.content) < 2500
            ack_item = post_resp.json()["items"][0]
            assert "replay" not in ack_item and "traj_sample" not in ack_item

            get_resp = client.get("/api/rooms/lobby/crowd/evals/?goal=Microduck&generation=0")
            assert get_resp.status_code == 200
            fetched_item = next(x for x in get_resp.json()["items"] if x["hash"] == md_hash)
            assert "traj_sample" not in fetched_item
            assert len(fetched_item["replay"]["body_poses"]) <= 32
            assert fetched_item["replay"]["pose_stride"] >= 12
            assert len(fetched_item["replay"]["vx_trace"]) <= 48

            srv_map = fetch_room_eval_map("lobby", "Microduck", 0, trusted_only=False)
            assert len(srv_map[md_hash]["traj_sample"]) == 16


@pytest.mark.django_db
def test_public_assets_staging_nginx_template_and_static_base_model(client, settings, tmp_path):
    from direct_evolution_together.environments import SO101_POLICY_SPEC
    from direct_evolution_together.populora_engine import get_or_create_base_model
    from direct_evolution_together.public_assets import stage_public_assets
    import fabfile

    settings.MEDIA_ROOT = tmp_path / "media"

    staged_dir = tmp_path / "staged_assets"
    stats1 = stage_public_assets(staged_dir, precompress=True)
    assert stats1["total"] >= 12
    assert stats1["copied"] == stats1["total"]
    assert stats1["gzipped"] >= 8

    for rel in (
        "sim_worker.js",
        "mujoco_gl.js",
        "scene_cache.js",
        "scenes/microduck/physics.bin",
        "scenes/unitree_go2/visual.bin",
        "scenes/so101/visual.bin",
        "vendor/mujoco/mujoco.wasm",
    ):
        raw_p = staged_dir / rel
        gz_p = staged_dir / f"{rel}.gz"
        assert raw_p.is_file() and gz_p.is_file()
        assert gz_p.stat().st_size < raw_p.stat().st_size
        assert gz_p.stat().st_mtime_ns == raw_p.stat().st_mtime_ns
        assert gzip.decompress(gz_p.read_bytes()) == raw_p.read_bytes()

    stats2 = stage_public_assets(staged_dir, precompress=True)
    assert stats2["copied"] == 0 and stats2["gzipped"] == 0

    # Verify Nginx config renders /assets/ + /media/ static locations with gzip_static & immutable headers
    cfg = fabfile.DeployConfig(
        host="example.com",
        user="ubuntu",
        app_name="det",
        deploy_dir="/var/www/det",
        domain="example.com",
        subpath="/det",
        http_port=8000,
        ws_port=8001,
        uvicorn_workers=2,
        python_version="3.11",
        cuda_visible_devices="",
        nginx_vhost_file="",
        secret_key="s",
        admin_password="a",
        allowed_hosts="example.com",
        csrf_trusted_origins="https://example.com",
        pop_size=30,
        min_votes="20",
        max_votes=20,
        mut_sigma="0.30",
        elite_frac="0.20",
        crossover_rate="0.75",
    )
    nginx_conf = fabfile._render_nginx_conf(cfg)
    assert "location ^~ /det/assets/ {" in nginx_conf
    assert "alias /var/www/det/assets/;" in nginx_conf
    assert "gzip_static on;" in nginx_conf
    assert "application/wasm" in nginx_conf
    assert "application/octet-stream" in nginx_conf
    assert 'Cache-Control "public, max-age=31536000, immutable"' in nginx_conf

    # Verify PopuLoRA base model static JSON + .gz sidecar served via /media/base_models/<hash>.json
    _, b_hash, _ = get_or_create_base_model(SO101_POLICY_SPEC, base_seed=1)
    media_resp = client.get(f"/media/base_models/{b_hash}.json", HTTP_ACCEPT_ENCODING="gzip")
    assert media_resp.status_code == 200
    assert media_resp["Content-Encoding"] == "gzip"
    assert "immutable" in media_resp["Cache-Control"]
    decoded = json.loads(gzip.decompress(media_resp.content).decode("utf-8"))
    assert decoded["base_hash"] == b_hash and "tensors" in decoded


@pytest.mark.django_db(transaction=True)
def test_individual_short_uuid_permalinks_and_expandable_left_panel(client, settings):
    from direct_evolution_together.cppn import SHORT_UUID_RE
    from direct_evolution_together.environments import create_task_population

    # 1. Every CPPN & PopuLoRA individual gets a unique 8-char lowercase hex UUID
    cppn_pop = create_random_population(pop_size=6)
    pl_pop = create_task_population("microduck", 6)
    cppn_uuids = [g["uuid"] for g in cppn_pop]
    pl_uuids = [g["uuid"] for g in pl_pop]
    assert len(set(cppn_uuids)) == 6 and all(SHORT_UUID_RE.match(u) for u in cppn_uuids)
    assert len(set(pl_uuids)) == 6 and all(SHORT_UUID_RE.match(u) for u in pl_uuids)

    restored_cppn = CPPN.from_dict(cppn_pop[0])
    assert restored_cppn.uuid == cppn_pop[0]["uuid"]
    next_pop, _ = evolve_population(cppn_pop, [2, 1, 0, 0, 0, 0], [2, 1, 0, 0, 0, 0], pop_size=6)
    next_uuids = [g["uuid"] for g in next_pop]
    assert len(set(next_uuids)) == 6 and all(SHORT_UUID_RE.match(u) for u in next_uuids)
    assert set(next_uuids).isdisjoint(set(cppn_uuids))

    # 2. Index HTML renders expandable left-hand Individuals panel, hide/show controls, & UUID link badges
    lobby_html = client.get("/").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")
    for required_marker in (
        'id="individuals-panel"',
        'id="left-rail-expand-btn"',
        'id="left-rail-collapse-btn"',
        'id="individuals-list"',
        'id="ind-show-all-btn"',
        'id="ind-search-input"',
        'id="fs-uuid-badge"',
        'id="fs-copy-link-btn"',
        'id="det-initial-ind"',
    ):
        assert required_marker in lobby_html, f"Missing {required_marker} in index.html"
    for js_marker in ("toggleHideIndividual", "focusOrOpenIndividualByUuid"):
        assert js_marker in app_js, f"Missing {js_marker} in /assets/app.js"

    # 3. Live WS + HTTP permalinks (/i/<uuid>/, /p/<room>/i/<uuid>/) & JSON API for live and ancestor individuals
    with _ws_server(seed=True, pop_size=6, max_votes=4) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        seed_from_db(default_pop_size=6, default_max_votes=4)
        mummy_ws.set_round_config(1, 60)

        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as ws_lob,
            connect(f"ws://127.0.0.1:{port}/ws/chat/p-uuidroom/?username=bob&goal=Iris&pop=5") as ws_priv,
        ):
            evo_lob = _recv_until(ws_lob, "evolution_state")
            evo_priv = _recv_until(ws_priv, "evolution_state")

            bfly0 = next(g for g in evo_lob["goals"] if g["name"] == "Butterfly")
            founder_uuid = bfly0["genomes"][0]["uuid"]
            assert SHORT_UUID_RE.match(founder_uuid)

            priv_goal = evo_priv["goals"][0]
            priv_uuid = priv_goal["genomes"][2]["uuid"]
            assert SHORT_UUID_RE.match(priv_uuid)

            # Evolve Butterfly to Gen 1 so founder_uuid becomes an archived lineage ancestor
            ws_lob.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            bfly1 = _recv_until(ws_lob, "goal_updated", timeout=4.0)["goal"]
            assert bfly1["generation"] == 1
            live_gen1_uuid = bfly1["genomes"][0]["uuid"]
            assert SHORT_UUID_RE.match(live_gen1_uuid) and live_gen1_uuid != founder_uuid

            # Resolve live Gen 1 individual via global & room-scoped JSON API
            api_live = client.get(f"/api/individuals/{live_gen1_uuid}/").json()
            assert api_live["ok"] is True
            assert api_live["uuid"] == live_gen1_uuid
            assert api_live["room"] == "lobby" and api_live["goal"] == "Butterfly"
            assert api_live["generation"] == 1 and api_live["is_live"] is True
            assert api_live["permalink"] == f"/i/{live_gen1_uuid}/"
            assert len(api_live["genome"]["weights"]) > 100

            # Resolve archived Gen 0 founder from lineage via UUID!
            api_anc = client.get(f"/api/rooms/lobby/individuals/{founder_uuid}/").json()
            assert api_anc["ok"] is True
            assert api_anc["uuid"] == founder_uuid
            assert api_anc["generation"] == 0 and api_anc["is_live"] is False

            # Resolve private room individual + HTML permalinks
            api_priv = client.get(f"/api/rooms/p-uuidroom/individuals/{priv_uuid}/").json()
            assert api_priv["ok"] is True
            assert api_priv["room"] == "p-uuidroom" and api_priv["index"] == 2
            assert api_priv["permalink"] == f"/p/p-uuidroom/i/{priv_uuid}/"

            perm_lob = client.get(f"/i/{live_gen1_uuid}/")
            assert perm_lob.status_code == 200
            perm_lob_html = perm_lob.content.decode("utf-8")
            assert f'id="det-initial-ind" type="application/json">"{live_gen1_uuid}"<' in perm_lob_html
            assert 'id="det-initial-goal" type="application/json">"Butterfly"<' in perm_lob_html

            perm_priv = client.get(f"/p/p-uuidroom/i/{priv_uuid}/")
            assert perm_priv.status_code == 200
            perm_priv_html = perm_priv.content.decode("utf-8")
            assert f'id="det-initial-ind" type="application/json">"{priv_uuid}"<' in perm_priv_html
            assert 'id="det-initial-goal" type="application/json">"Iris"<' in perm_priv_html

            # Unknown UUID returns 404 cleanly
            assert client.get("/api/individuals/deadbeef/").status_code == 404
            assert client.get("/i/deadbeef/").status_code == 404


@pytest.mark.django_db(transaction=True)
def test_so102_arm_environment_hyperparameter_assets_and_wasm_worker(client, settings, tmp_path):
    import math
    from pathlib import Path
    from direct_evolution_together.environments import (
        SO101_POLICY_SPEC,
        create_task_population,
        evaluate_populora_genome,
        get_task_specs_payload,
        unpack_vfs_entries,
    )
    from direct_evolution_together.populora_engine import get_or_create_base_model
    from direct_evolution_together.public_assets import stage_public_assets

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"

    # 1. Task specs expose arm_model environment hyperparameter pointing at SO-102 URDF + STL files
    specs = get_task_specs_payload()
    so_spec = specs["so101"]
    assert so_spec["scene_id"] == "so102"
    assert so_spec["env_params"]["arm_model"] == "so102"
    hspecs = so_spec["hyperparam_specs"]
    assert len(hspecs) >= 1 and hspecs[0]["key"] == "arm_model" and hspecs[0]["default"] == "so102"
    opt_by_val = {o["value"]: o for o in hspecs[0]["options"]}
    assert set(opt_by_val) == {"so101", "so102"}
    assert opt_by_val["so102"]["scene_id"] == "so102"
    assert opt_by_val["so102"]["urdf_asset"] == "scenes/so102/so_arm_102.urdf"
    so102_var = so_spec["variants"]["so102"]
    assert so102_var["gripper_kind"] == "parallel"
    assert len(so102_var["stl_assets"]) == 8
    assert all(p.startswith("scenes/so102/meshes/") and p.endswith(".stl") for p in so102_var["stl_assets"])

    # 2. Verify SO-102 URDF, STL meshes, physics.bin, visual.bin, & public asset staging
    m_resp = client.get("/api/sim/scene/so102/")
    assert m_resp.status_code == 200
    manifest = m_resp.json()
    assert manifest["scene_id"] == "so102"
    assert manifest["nbody"] == 10
    assert manifest["nq"] == 14 and manifest["nv"] == 13 and manifest["nu"] == 6
    assert manifest["visual_stats"]["body_mesh_count"] == 9
    assert {"clamp_left", "clamp_right", "cube"} <= set(manifest["body_names"])

    for asset_url, expected_ct in (
        ("/assets/scenes/so102/so_arm_102.urdf", "xml"),
        ("/assets/scenes/so102/meshes/clamp1_1.stl", "stl"),
        ("/assets/scenes/so102/physics.bin", "octet-stream"),
        ("/assets/scenes/so102/visual.bin", "octet-stream"),
    ):
        a_resp = client.get(asset_url)
        assert a_resp.status_code == 200, f"{asset_url} returned {a_resp.status_code}"
        assert expected_ct in a_resp["Content-Type"].lower()

    vfs_so102 = unpack_vfs_entries((pkg_dir / "assets" / "scenes" / "so102" / "physics.bin").read_bytes())
    assert set(vfs_so102.keys()) == {"scene_pick.xml", "so102_arm.xml"}

    staged_dir = tmp_path / "staged_so102"
    stage_public_assets(staged_dir, precompress=True)
    assert (staged_dir / "scenes" / "so102" / "so_arm_102.urdf").is_file()
    assert (staged_dir / "scenes" / "so102" / "so_arm_102.urdf.gz").is_file()
    assert (staged_dir / "scenes" / "so102" / "meshes" / "clamp2_1.stl").is_file()

    # 3. Create room with arm_model="so102", verify WS envParams & bundle export with URDF + license
    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "SO102 Parallel Jaw Lab",
            "task": "so101",
            "env_params": {"arm_model": "so102"},
            "population_size": 6,
        }),
        content_type="application/json",
    )
    assert room_resp.status_code == 200
    rdata = room_resp.json()
    slug = rdata["slug"]
    assert rdata["env_params"]["arm_model"] == "so102"
    assert rdata["env_params"]["scene_id"] == "so102"

    with _ws_server(seed=True, pop_size=6, max_votes=4) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        seed_from_db(default_pop_size=6, default_max_votes=4)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=operator") as ws:
            evo = _recv_until(ws, "evolution_state")
            g_so102 = evo["goals"][0]
            assert g_so102["task"] == "so101"
            assert g_so102["env_params"]["arm_model"] == "so102"
            assert g_so102["env_params"]["scene_id"] == "so102"
            g0 = g_so102["genomes"][0]

    bun_resp = client.post(
        "/export/bundle/",
        data=json.dumps({
            "goal": "SO102 Parallel Jaw Lab",
            "task": "so101",
            "env_params": {"arm_model": "so102"},
            "generation": 0,
            "index": 0,
            "genome": g0,
        }),
        content_type="application/json",
    )
    assert bun_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(bun_resp.content)) as zf:
        znames = zf.namelist()
        assert any(n.endswith("/so_arm_102.urdf") for n in znames)
        assert any(n.endswith("/SCENE_LICENSE") for n in znames)
        run_py = [n for n in znames if n.endswith("/run.py")][0]
        run_src = zf.read(run_py).decode("utf-8")
        assert "so102" in run_src
        compile(run_src, "run.py", "exec")

    # 4. Verify BOTH native Python MuJoCo simulator & frontend/sim_worker.js WASM run SO-102 cleanly
    genomes = create_task_population("so101", 4)
    py_eval = evaluate_populora_genome("so101", genomes[0], env_params={"arm_model": "so102"})
    assert py_eval["summary"]["arm_model"] == "so102"
    assert math.isfinite(py_eval["summary"]["return"])
    assert len(py_eval["traj_sample"]) == 16 and len(py_eval["traj_sample"][0]) == 15

    _, _, base_payload = get_or_create_base_model(SO101_POLICY_SPEC, base_seed=1)
    worker_src = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    phys_bin = str(pkg_dir / "assets" / "scenes" / "so102" / "physics.bin")
    wasm_js = (pkg_dir / "assets" / "vendor" / "mujoco" / "mujoco.js").as_uri()
    data_json = tmp_path / "so102_worker_input.json"
    data_json.write_text(
        json.dumps({"baseModel": base_payload, "specs": specs, "genomes": genomes}),
        encoding="utf-8",
    )
    harness_mjs = tmp_path / "so102_worker_harness.mjs"
    harness_mjs.write_text(
        f"""
import fs from "fs";
const physBuf = fs.readFileSync({json.dumps(phys_bin)});
const inp = JSON.parse(fs.readFileSync({json.dumps(str(data_json))}, "utf8"));
const responses = new Map();
let listener = null;
globalThis.self = {{
  location: {{ origin: "http://localhost:8000" }},
  addEventListener: (ev, fn) => {{ if (ev === "message") listener = fn; }},
  postMessage: (msg) => {{
    const r = responses.get(msg.reqId);
    if (r) r(msg);
  }},
}};
{worker_src}
function send(reqId, payload) {{
  return new Promise((resolve) => {{
    responses.set(reqId, resolve);
    listener({{ data: {{ reqId, ...payload }} }});
  }});
}}
const initRes = await send(1, {{
  type: "init",
  task_specs: inp.specs,
  mujoco_wasm_url: {json.dumps(wasm_js)},
  warmMujoco: true,
  warmTaskId: "so101",
  env_params: {{ arm_model: "so102" }},
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!initRes.ok) throw new Error(initRes.error);
const batchRes = await send(2, {{
  type: "evalBatch",
  taskId: "so101",
  env_params: {{ arm_model: "so102" }},
  genomes: inp.genomes,
  seeds: [0, 1],
  baseModel: inp.baseModel,
  physicsBuffer: physBuf.buffer.slice(physBuf.byteOffset, physBuf.byteOffset + physBuf.byteLength),
}});
if (!batchRes.ok) throw new Error(batchRes.error);
const roRes = await send(3, {{
  type: "rollout",
  taskId: "so101",
  env_params: {{ arm_model: "so102" }},
  genome: inp.genomes[0],
  seed: 0,
  max_steps: 50,
  nudge: "fwd",
  includeActivations: true,
}});
if (!roRes.ok) throw new Error(roRes.error);
console.log(JSON.stringify({{
  engine: batchRes.engine,
  count: batchRes.items.length,
  summaries: batchRes.items.map((x) => x.summary),
  poseRowLen: batchRes.items[0].primary_rollout.body_poses[0].length,
  roArmModel: roRes.rollout.arm_model,
  roFrames: roRes.rollout.body_poses.length,
}}));
""",
        encoding="utf-8",
    )
    wasm_out = json.loads(subprocess.check_output(["node", str(harness_mjs)], text=True))
    assert wasm_out["engine"] == "client-wasm"
    assert wasm_out["count"] == 4
    assert wasm_out["poseRowLen"] == 9 * 7
    assert wasm_out["roArmModel"] == "so102"
    assert wasm_out["roFrames"] >= 2
    assert all(s["arm_model"] == "so102" and math.isfinite(s["return"]) for s in wasm_out["summaries"])


@pytest.mark.django_db(transaction=True)
def test_crowdsourced_large_population_sharding_ranking_and_evolution(client, settings):
    import time
    from django.test import Client
    from direct_evolution_together.environments import evaluate_populora_shard, rank_eval_items

    # Create a large MuJoCo population (pop=20 > crowd_shard_threshold=16) using SO-102 arm
    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Crowd Sharded Arm Swarm",
            "task": "so101",
            "env_params": {"arm_model": "so102"},
            "population_size": 20,
            "min_votes": 2,
            "max_votes_per_user": 10,
        }),
        content_type="application/json",
    )
    assert room_resp.status_code == 200
    rdata = room_resp.json()
    slug = rdata["slug"]
    assert rdata["population_size"] == 20

    # Standalone crowd_worker.py download endpoint serves valid PEP 723 runner script
    cw_resp = client.get(f"/export/crowd-worker/?room={slug}")
    assert cw_resp.status_code == 200
    cw_src = cw_resp.content.decode("utf-8")
    assert "/crowd/claim/" in cw_src and "/crowd/results/" in cw_src
    compile(cw_src, "crowd_worker.py", "exec")

    with _ws_server(seed=True, pop_size=20, max_votes=10) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        seed_from_db(default_pop_size=20, default_max_votes=10)
        mummy_ws.set_round_config(2, 80)

        with connect(f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=lead_researcher&cid=leadcid00001") as ws:
            _recv_until(ws, "identity")
            evo0 = _recv_until(ws, "evolution_state")
            goal0 = evo0["goals"][0]
            gname = goal0["name"]

            # 1. Because pop_size=20 > crowd_shard_threshold=16, WS omits bulky LoRA adapters!
            assert goal0["generation"] == 0
            assert goal0["phase"] == "simulating"
            assert goal0["genomes_sharded"] is True
            assert goal0["crowd_shard_threshold"] == 16
            assert len(goal0["genomes"]) == 20
            assert all("adapters" not in g and len(g["uuid"]) == 8 and g.get("hash") for g in goal0["genomes"])

            # Single-individual UUID endpoint hydrates full adapter weights on demand
            sample_uuid = goal0["genomes"][0]["uuid"]
            hyd_resp = client.get(f"/api/rooms/{slug}/individuals/{sample_uuid}/").json()
            assert hyd_resp["ok"] is True
            assert isinstance(hyd_resp["genome"].get("adapters"), dict) and len(hyd_resp["genome"]["adapters"]) == 6

            # Voting before crowd shards finish simulating is gated
            ws.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": 0, "vote": 1}))
            assert "Simulations still running" in _recv_until(ws, "vote_throttled")["message"]

            # 2. Three separate clients divvy up the 20 MuJoCo simulations, run local physics, rank, & report back
            workers = [("worker_alpha", Client()), ("worker_beta", Client()), ("worker_gamma", Client())]
            claimed_by_worker: dict[str, list[int]] = {name: [] for name, _ in workers}
            local_shard_rankings: dict[str, list[dict]] = {}

            # Round-robin shard claiming across 3 workers until all 20 individuals are simulated
            for _round in range(4):
                any_claimed = False
                for w_name, w_http in workers:
                    claim_res = w_http.post(
                        f"/api/rooms/{slug}/crowd/claim/",
                        data=json.dumps({"goal": gname, "batch_size": 3, "peer_id": w_name}),
                        content_type="application/json",
                    )
                    assert claim_res.status_code == 200
                    claim_data = claim_res.json()
                    assert claim_data["sharded"] is True
                    assert claim_data["env_params"]["arm_model"] == "so102"
                    shard = claim_data["shard"]
                    if not shard:
                        continue
                    any_claimed = True
                    claimed_by_worker[w_name].extend(int(s["index"]) for s in shard)

                    # Run real local MuJoCo SO-102 rollouts on the claimed shard & rank locally
                    evaluated = evaluate_populora_shard(
                        claim_data["task"],
                        shard,
                        seeds=(0,),
                        max_steps=40,
                        env_params=claim_data["env_params"],
                    )
                    eval_batch = evaluated["results"]
                    shard_ranked = evaluated["shard_ranking"]
                    assert rank_eval_items(eval_batch) == shard_ranked
                    local_shard_rankings.setdefault(w_name, []).extend(shard_ranked)
                    assert [it["rank"] for it in shard_ranked] == list(range(1, len(shard) + 1))

                    post_res = w_http.post(
                        f"/api/rooms/{slug}/crowd/results/",
                        data=json.dumps({
                            "goal": gname,
                            "generation": 0,
                            "peer_id": w_name,
                            "sharded": True,
                            "results": eval_batch,
                            "shard_ranking": shard_ranked,
                        }),
                        content_type="application/json",
                    )
                    assert post_res.status_code == 200
                    assert post_res.json()["ok"] is True
                if not any_claimed:
                    break

            # Verify all 3 clients participated and partitioned all 20 individuals with ZERO overlap!
            all_claimed = []
            for w_name, idxs in claimed_by_worker.items():
                assert len(idxs) > 0, f"{w_name} did not receive any shard"
                all_claimed.extend(idxs)
            assert len(all_claimed) == 20
            assert set(all_claimed) == set(range(20))

            # 3. Verify global rankings across all 20 individuals (ranks 1..20, sorted descending by primaryValue)
            evals_resp = client.get(f"/api/rooms/{slug}/crowd/evals/?goal={gname}&generation=0").json()
            assert evals_resp["ok"] is True
            assert evals_resp["sharded"] is True
            assert len(evals_resp["items"]) == 20
            rankings = evals_resp["rankings"]
            assert len(rankings) == 20
            assert [r["rank"] for r in rankings] == list(range(1, 21))
            primary_vals = [float(r["primary_value"]) for r in rankings]
            assert primary_vals == sorted(primary_vals, reverse=True)

            # 4. Verify WS transitioned to Phase 2 ("voting") once all 20/20 shards completed
            voting_ready = False
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=1.5))
                if msg.get("type") == "votes_updated" and msg.get("goal") == gname and msg.get("phase") == "voting":
                    assert msg["sim_completed"] == 20 and msg["sim_total"] == 20
                    voting_ready = True
                    break
            assert voting_ready, "Room did not transition to voting after 20/20 crowd shards finished"

            # 5. Researchers vote on the top-2 globally ranked individuals -> evolution advances to Generation 1!
            top1_idx = int(rankings[0]["index"])
            top2_idx = int(rankings[1]["index"])
            ws.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": top1_idx, "vote": 1}))
            ws.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": top2_idx, "vote": 1}))

            gen1_goal = None
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=3.0))
                if msg.get("type") == "goal_updated" and msg.get("goal", {}).get("name") == gname:
                    gen1_goal = msg["goal"]
                    break
            assert gen1_goal is not None, "Evolution did not advance to Generation 1"
            assert gen1_goal["generation"] == 1
            assert gen1_goal["phase"] == "simulating"
            assert gen1_goal["genomes_sharded"] is True
            assert len(gen1_goal["genomes"]) == 20
            assert gen1_goal["lineage_total"] == 40
            gen0_uuids = {g["uuid"] for g in goal0["genomes"]}
            gen1_uuids = {g["uuid"] for g in gen1_goal["genomes"]}
            assert len(gen1_uuids) == 20
            assert gen1_uuids.isdisjoint(gen0_uuids)


@pytest.mark.django_db(transaction=True)
def test_centralized_hyperparameters_and_population_scaling_constraints(client, monkeypatch):
    from direct_evolution_together.config import EnvPolicyConfig, build_config, get_config, reload_config
    from direct_evolution_together.environments import get_task_spec, sanitize_task_env_params

    # 1. Generic centralized env-var hyperparameter overrides (JSON + individual key) with bounds clamping
    monkeypatch.setenv("DET_HP_MICRODUCK_ACTION_SCALE", "2.5")
    monkeypatch.setenv("DET_HYPERPARAMS_UNITREE_GO2", json.dumps({"action_scale": 0.05}))
    monkeypatch.setenv("DET_HP_SO101_ARM_MODEL", "so101")
    cfg = build_config()
    assert cfg.get_env("unitree_go2").env_hyperparams["action_scale"] == 0.05
    assert cfg.get_env("so101").env_hyperparams["arm_model"] == "so101"
    reload_config()
    assert get_task_spec("microduck").env_params["action_scale"] == 0.85  # clamped to [0.20, 0.85]
    assert get_task_spec("unitree_go2").env_params["action_scale"] == 0.20  # clamped to [0.20, 0.75]
    assert get_task_spec("so101").env_params["arm_model"] == "so101"

    monkeypatch.delenv("DET_HP_MICRODUCK_ACTION_SCALE", raising=False)
    monkeypatch.delenv("DET_HYPERPARAMS_UNITREE_GO2", raising=False)
    monkeypatch.delenv("DET_HP_SO101_ARM_MODEL", raising=False)
    reload_config()

    # 2. Room creator hyperparameter overrides are validated and clamped to declared [min, max] bounds
    assert sanitize_task_env_params("microduck", {"action_scale": 99.0})["action_scale"] == 0.85
    assert sanitize_task_env_params("microduck", {"action_scale": -1.0})["action_scale"] == 0.20
    assert sanitize_task_env_params("unitree_go2", {"action_scale": 0.99})["action_scale"] == 0.75
    assert sanitize_task_env_params("so101", {})["arm_model"] == "so102"
    assert sanitize_task_env_params("so101", {"arm_model": "so101"})["arm_model"] == "so101"

    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Bounded Duck Swarm",
            "task": "microduck",
            "env_params": {"action_scale": 42.0},
            "population_size": 24,
            "min_votes": 50,
            "max_votes_per_user": 6,
        }),
        content_type="application/json",
    )
    assert room_resp.status_code == 200
    rdata = room_resp.json()
    assert rdata["population_size"] == 24
    assert rdata["env_params"]["action_scale"] == 0.85

    # 3. Population-scaling constraints: unsharded control policy caps effective_max_pop_size before scaling
    unsharded = EnvPolicyConfig(
        task="microduck",
        crowd_contribute=False,
        sim_phase_enabled=False,
        max_pop_size=128,
        crowd_shard_threshold=16,
    )
    assert unsharded.can_shard_population is False
    assert unsharded.effective_max_pop_size == 32
    assert unsharded.constrain_room_scale(80, 40, 10, is_control=True) == {
        "population_size": 32,
        "min_votes": 10,
        "max_votes_per_user": 10,
        "sharded": False,
        "crowd_shard_threshold": 16,
        "crowd_shard_size": 4,
    }

    sharded_spec = get_task_spec("so101")
    assert get_config().large_pop is False
    assert get_task_spec("microduck").default_pop_size == 8
    assert sharded_spec.max_pop_size == 128
    assert sharded_spec.crowd_shard_threshold == 16
    assert sharded_spec.crowd_shard_size == 4
    assert get_task_spec("image").max_pop_size == 64

    # Feature flag DET_LARGE_POP=1 unlocks 250-member Microduck Gait + 1,024 room population cap
    monkeypatch.setenv("DET_LARGE_POP", "1")
    cfg_lp = build_config()
    assert cfg_lp.large_pop is True
    assert cfg_lp.to_public_dict()["large_pop"] is True
    assert cfg_lp.get_env("microduck").default_pop_size == 250
    assert cfg_lp.get_env("microduck").max_pop_size == 1024
    assert cfg_lp.get_env("microduck").crowd_shard_size == 8
    assert cfg_lp.get_env("so101").max_pop_size == 1024
    assert cfg_lp.get_env("image").max_pop_size == 1024
    monkeypatch.delenv("DET_LARGE_POP", raising=False)

    # 2027 10k-scale ceiling via env override
    monkeypatch.setenv("DET_MAX_POP_SIZE_MICRODUCK", "10000")
    cfg_10k = build_config()
    assert cfg_10k.get_env("microduck").max_pop_size == 10_000
    assert cfg_10k.get_env("microduck").constrain_room_scale(10_000, 500, 100, is_control=True)["population_size"] == 10_000


@pytest.mark.django_db(transaction=True)
def test_client_asset_registry_and_lazy_wire_optimization(client, tmp_path):
    import re
    import time
    from direct_evolution_together.environments import (
        get_lean_task_specs_payload,
        get_task_specs_payload,
    )
    from direct_evolution_together.models import ChatMessage
    from direct_evolution_together.public_assets import stage_public_assets

    # 1. Initial HTML is lean (< 95 KB vs > 700 KB inline), uses only defer'd external scripts (zero render-blocking <script src>),
    #    embeds lean task specs (< 14 KB vs > 22 KB full), serves /assets/app.js, /assets/app.css, and
    #    /assets/deferred_ui.css with gzip + ETag, and hydrates full task specs via /api/config/?task_specs=1.
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.content.decode("utf-8")
    assert len(html) < 95_000, f"Expected lean HTML shell (<95KB), got {len(html)} bytes"
    script_src_tags = re.findall(r"<script\b[^>]*\bsrc=[^>]*>", html)
    assert len(script_src_tags) >= 1
    for tag in script_src_tags:
        assert "defer" in tag, f"Render-blocking script tag missing defer: {tag}"
    assert "/assets/app.css" in html
    assert "/assets/app.js" in html

    app_js_resp = client.get("/assets/app.js?v=test", HTTP_ACCEPT_ENCODING="gzip")
    assert app_js_resp.status_code == 200
    assert app_js_resp.get("Content-Encoding") == "gzip"
    assert "immutable" in app_js_resp.get("Cache-Control", "")
    app_css_resp = client.get("/assets/app.css?v=test", HTTP_ACCEPT_ENCODING="gzip")
    assert app_css_resp.status_code == 200
    assert app_css_resp.get("Content-Encoding") == "gzip"
    assert "immutable" in app_css_resp.get("Cache-Control", "")

    lean_raw = json.dumps(get_lean_task_specs_payload())
    full_raw = json.dumps(get_task_specs_payload())
    assert len(lean_raw) < 14_000
    assert len(full_raw) > 22_000
    assert len(lean_raw) < len(full_raw) * 0.45

    lean_m = re.search(
        r'<script id="det-task-specs" type="application/json">(.*?)</script>',
        html,
        flags=re.S,
    )
    assert lean_m is not None
    embedded_specs = json.loads(lean_m.group(1))
    assert set(embedded_specs.keys()) >= {"image", "lunarlander", "snake", "cartpole", "halfcheetah", "microduck", "unitree_go2", "so101"}
    for tid, spec in embedded_specs.items():
        assert spec.get("is_lean") is True, f"{tid} embedded spec should be lean"
        assert "policy_spec" not in spec
        assert "layer_coords" not in spec

    cfg_default = client.get("/api/config/").json()
    assert cfg_default["ok"] is True and "task_specs" not in cfg_default
    cfg_full = client.get("/api/config/?task_specs=1").json()
    assert cfg_full["ok"] is True and "task_specs" in cfg_full
    assert "policy_spec" in cfg_full["task_specs"]["microduck"]
    assert "nudges" in cfg_full["task_specs"]["microduck"]
    assert "layer_coords" in cfg_full["task_specs"]["cartpole"]

    css_resp = client.get("/assets/deferred_ui.css", HTTP_ACCEPT_ENCODING="gzip")
    assert css_resp.status_code == 200
    assert "text/css" in css_resp["Content-Type"].lower()
    assert css_resp.get("Content-Encoding") == "gzip"
    assert len(css_resp.content) < 7_000
    css_304 = client.get(
        "/assets/deferred_ui.css",
        HTTP_ACCEPT_ENCODING="gzip",
        HTTP_IF_NONE_MATCH=css_resp["ETag"],
    )
    assert css_304.status_code == 304

    staged_dir = tmp_path / "staged_lazy"
    stage_public_assets(staged_dir, precompress=True)
    assert (staged_dir / "deferred_ui.css").is_file()
    assert (staged_dir / "deferred_ui.css.gz").is_file()

    # 2. Execute window.DetClientAssets in Node to verify loaded/loading/unloaded tracking across all categories
    js_main = client.get("/assets/app.js").content.decode("utf-8")
    reg_start = js_main.index("const ASSET_URLS = {")
    reg_end = js_main.index("const loadedAssetScripts = new Map();")
    boot_start = js_main.index('DetClientAssets.register("wasm", "simWorker:0"')
    boot_end = js_main.index("function ensureFullTaskSpecs() {")
    registry_harness = tmp_path / "asset_registry_check.js"
    registry_harness.write_text(
        f"""
globalThis.window = globalThis;
const basePath = "";
const assetVer = "testver";
const mujocoWasmUrl = "/assets/vendor/mujoco/mujoco.js?v=testver";
const taskSpecs = {json.dumps(embedded_specs)};
{js_main[reg_start:reg_end]}
{js_main[boot_start:boot_end]}

(async () => {{
  const snap0 = window.DetClientAssets.snapshot();
  let calls = 0;
  const [a, b] = await Promise.all([
    window.DetClientAssets.loadOnce("visualPacks", "microduck", async () => {{
      calls += 1;
      return new Uint8Array(128);
    }}),
    window.DetClientAssets.loadOnce("visualPacks", "microduck", async () => {{
      calls += 1;
      return new Uint8Array(128);
    }}),
  ]);

  let failedOnce = false;
  try {{
    await window.DetClientAssets.loadOnce("scripts", "networkViz", async () => {{
      throw new Error("network glitch");
    }});
  }} catch (e) {{
    failedOnce = window.DetClientAssets.getStatus("scripts", "networkViz") === "error";
  }}
  await window.DetClientAssets.loadOnce("scripts", "networkViz", async () => true);

  window.DetClientAssets.syncGoalSnapshot({{
    name: "Microduck",
    generation: 0,
    population_size: 8,
    genomes_loaded: true,
    genomes_adapters_loaded: false,
    lineage_loaded: false,
    lineage: [],
    genomes: Array.from({{ length: 8 }}, (_, i) => ({{
      uuid: "0000000" + i,
      kind: "populora",
      hash: "h" + i,
      base_hash: "b0",
    }})),
  }});
  const goalDeferred = window.DetClientAssets.getGoalState("Microduck");
  const snapDeferred = window.DetClientAssets.snapshot();

  window.DetClientAssets.syncGoalSnapshot({{
    name: "Microduck",
    generation: 0,
    population_size: 8,
    genomes_loaded: true,
    genomes_adapters_loaded: true,
    lineage_loaded: true,
    lineage: [{{ gen: 0, idx: 0 }}],
    genomes: Array.from({{ length: 8 }}, (_, i) => ({{
      uuid: "0000000" + i,
      kind: "populora",
      hash: "h" + i,
      base_hash: "b0",
      adapters: {{ l0: {{ A: [1], B: [2] }} }},
    }})),
  }});
  const goalHydrated = window.DetClientAssets.getGoalState("Microduck");
  window.DetClientAssets.setHistoryState({{ status: "loaded", loadedCount: 10, total_count: 42, offset: 32, has_more: true }});
  const snapFinal = window.DetClientAssets.snapshot();

  console.log(JSON.stringify({{
    snap0Summary: snap0.summary,
    leanLoaded: window.DetClientAssets.isLoaded("data", "leanTaskSpecs"),
    fullUnloaded: window.DetClientAssets.getStatus("data", "fullTaskSpecs"),
    wasmUnloaded: window.DetClientAssets.getStatus("wasm", "mujocoWasm"),
    cssUnloaded: window.DetClientAssets.getStatus("styles", "deferredUi"),
    dedupCalls: calls,
    visBytes: snapFinal.visualPacks.microduck.bytes,
    failedOnce,
    netVizFinal: window.DetClientAssets.getStatus("scripts", "networkViz"),
    goalDeferred,
    indDeferred: snapDeferred.individuals,
    goalHydrated,
    indHydrated: snapFinal.individuals,
    history: snapFinal.history,
  }}));
}})();
""",
        encoding="utf-8",
    )
    reg_out = json.loads(subprocess.check_output(["node", str(registry_harness)], text=True))
    assert reg_out["snap0Summary"]["loadedCount"] == 1
    assert reg_out["snap0Summary"]["unloadedCount"] >= 16
    assert reg_out["leanLoaded"] is True
    assert reg_out["fullUnloaded"] == "unloaded"
    assert reg_out["wasmUnloaded"] == "unloaded"
    assert reg_out["cssUnloaded"] == "unloaded"
    assert reg_out["dedupCalls"] == 1
    assert reg_out["visBytes"] == 128
    assert reg_out["failedOnce"] is True
    assert reg_out["netVizFinal"] == "loaded"
    assert reg_out["goalDeferred"]["genomes_loaded"] is True
    assert reg_out["goalDeferred"]["adaptersLoaded"] is False
    assert reg_out["indDeferred"] == {"loadedCount": 0, "unloadedCount": 8, "totalTracked": 8}
    assert reg_out["goalHydrated"]["adaptersLoaded"] is True
    assert reg_out["goalHydrated"]["lineageActiveLoaded"] is True
    assert reg_out["indHydrated"] == {"loadedCount": 8, "unloadedCount": 0, "totalTracked": 8}
    assert reg_out["history"]["has_more"] is True and reg_out["history"]["loadedCount"] == 10

    # 3. WebSocket lazy wire flags: defer_adapters=1, defer_lineage=1, chat_limit, hydrate_genomes,
    #    lineage_active, and history_more (>150x smaller initial WS state on Microduck!)
    for idx in range(35):
        ChatMessage.objects.create(room="lobby", username="archivist", message=f"log-{idx:02d}")

    def _recv_raw_type(ws, target_type: str, timeout: float = 5.0) -> tuple[str, int, dict]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
            wire_len = len(raw) if isinstance(raw, bytes) else len(raw.encode("utf-8"))
            text = gzip.decompress(raw).decode("utf-8") if isinstance(raw, bytes) else raw
            msg = json.loads(text)
            if msg.get("type") == target_type:
                return text, wire_len, msg
        raise AssertionError(f"Timed out waiting for {target_type}")

    with _ws_server(seed=True) as port:
        mummy_ws.set_round_config(1, 60)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=eager_peer&gzip=1") as ws_eager:
            raw_eager, _wire_eager, evo_eager = _recv_raw_type(ws_eager, "evolution_state")
            assert len(raw_eager) > 950_000
            md_eager = next(g for g in evo_eager["goals"] if g["name"] == "Microduck")
            md_full_hashes = [g["hash"] for g in md_eager["genomes"]]
            # Evolve Butterfly once so it accumulates non-empty lineage history
            ws_eager.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            _, _, bfly_evolved = _recv_raw_type(ws_eager, "goal_updated", timeout=6.0)
            assert bfly_evolved["goal"]["generation"] == 1
            assert bfly_evolved["goal"]["lineage_total"] >= 30

        with connect(
            f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=ultralazy&gzip=1&lazy=1&focus=Microduck&defer_adapters=1&defer_lineage=1&chat_limit=10"
        ) as ws_ul:
            # Verify evolution_state arrives BEFORE history when defer_adapters=1
            seen_order = []
            evo_ul = None
            hist_ul = None
            raw_ul = ""
            wire_ul = 0
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and (evo_ul is None or hist_ul is None):
                raw = ws_ul.recv(timeout=2.0)
                wlen = len(raw) if isinstance(raw, bytes) else len(raw.encode("utf-8"))
                txt = gzip.decompress(raw).decode("utf-8") if isinstance(raw, bytes) else raw
                msg = json.loads(txt)
                mtype = msg.get("type")
                seen_order.append(mtype)
                if mtype == "evolution_state":
                    evo_ul = msg
                    raw_ul = txt
                    wire_ul = wlen
                elif mtype == "history":
                    hist_ul = msg

            assert seen_order.index("evolution_state") < seen_order.index("history")
            assert len(raw_ul) < 9_800
            assert wire_ul < 2_500
            assert len(raw_eager) / max(1, len(raw_ul)) > 120.0

            md_stub = next(g for g in evo_ul["goals"] if g["name"] == "Microduck")
            assert md_stub["name"] == "Microduck"
            assert md_stub["genomes_loaded"] is True
            assert md_stub["genomes_adapters_loaded"] is False
            assert md_stub["lineage_loaded"] is False
            assert md_stub["lineage"] == []
            assert len(md_stub["genomes"]) == 8
            assert [g["hash"] for g in md_stub["genomes"]] == md_full_hashes
            assert all("adapters" not in g for g in md_stub["genomes"])

            # Bounded chat history + history_more pagination
            assert len(hist_ul["messages"]) == 10
            assert hist_ul["total"] >= 35
            assert hist_ul["has_more"] is True
            ws_ul.send(json.dumps({"type": "history_more", "before": hist_ul["offset"], "limit": 12}))
            _, _, older = _recv_raw_type(ws_ul, "history_more")
            assert len(older["messages"]) == 12
            assert older["offset"] == hist_ul["offset"] - 12
            assert older["messages"][-1]["message"] != hist_ul["messages"][0]["message"]

            # On-demand PopuLoRA adapter hydration via hydrate_genomes (subset + full)
            ws_ul.send(json.dumps({"type": "hydrate_genomes", "goal": "Microduck", "indices": [2, 5]}))
            _, _, hyd_sub = _recv_raw_type(ws_ul, "genomes_hydrated")
            assert [it["index"] for it in hyd_sub["items"]] == [2, 5]
            assert all(len(it["genome"]["adapters"]) == 6 for it in hyd_sub["items"])

            ws_ul.send(json.dumps({"type": "hydrate_genomes", "goal": "Microduck"}))
            _, _, hydrated = _recv_raw_type(ws_ul, "genomes_hydrated")
            assert hydrated["goal"] == "Microduck"
            assert len(hydrated["items"]) == 8
            assert all(isinstance(it["genome"].get("adapters"), dict) and len(it["genome"]["adapters"]) == 6 for it in hydrated["items"])

            # Selecting evolved Butterfly with defer_lineage=1 omits lineage until lineage_active is requested
            ws_ul.send(json.dumps({"type": "select_goal", "goal": "Butterfly", "need_genomes": True}))
            _, _, bfly_sel = _recv_raw_type(ws_ul, "goal_updated")
            assert bfly_sel["goal"]["name"] == "Butterfly"
            assert bfly_sel["goal"]["genomes_loaded"] is True
            assert bfly_sel["goal"]["lineage_loaded"] is False
            assert bfly_sel["goal"]["lineage"] == []
            assert bfly_sel["goal"]["lineage_total"] >= 30

            ws_ul.send(json.dumps({"type": "lineage_active", "goal": "Butterfly"}))
            _, _, lin_act = _recv_raw_type(ws_ul, "lineage_active")
            assert lin_act["goal"] == "Butterfly"
            assert lin_act["generation"] == 1
            assert len(lin_act["lineage"]) > 0
            assert lin_act["lineage_total"] >= 30

        # 4. Crowd evals active-population hash filter (?active_only=1) + weak ETag 304 Not Modified
        live_hash = md_full_hashes[0]
        for h_val in (live_hash, "stale_dead_hash_0001", "stale_dead_hash_0002"):
            r_post = client.post(
                "/api/rooms/lobby/crowd/results/",
                data=json.dumps({
                    "goal": "Microduck",
                    "generation": 0,
                    "results": [{"hash": h_val, "summary": {"primary_value": 10.0, "return": 10.0}}],
                }),
                content_type="application/json",
            )
            assert r_post.status_code == 200

        all_evals = client.get("/api/rooms/lobby/crowd/evals/?goal=Microduck&generation=0")
        assert all_evals.status_code == 200
        all_hashes = {it["hash"] for it in all_evals.json()["items"]}
        assert {live_hash, "stale_dead_hash_0001", "stale_dead_hash_0002"} <= all_hashes

        act_evals = client.get("/api/rooms/lobby/crowd/evals/?goal=Microduck&generation=0&active_only=1")
        assert act_evals.status_code == 200
        assert "ETag" in act_evals
        act_hashes = {it["hash"] for it in act_evals.json()["items"]}
        assert live_hash in act_hashes
        assert "stale_dead_hash_0001" not in act_hashes
        assert "stale_dead_hash_0002" not in act_hashes

        act_304 = client.get(
            "/api/rooms/lobby/crowd/evals/?goal=Microduck&generation=0&active_only=1",
            HTTP_IF_NONE_MATCH=act_evals["ETag"],
        )
        assert act_304.status_code == 304
        assert len(act_304.content) == 0


@pytest.mark.django_db(transaction=True)
def test_handle_no_stacked_suffixes_and_refresh_cid_lifecycle(client):
    """Refreshing never appends -2/-2-2; collisions increment instead of stacking; client CID survives reloads."""
    from contextlib import ExitStack
    import re
    import subprocess
    import tempfile

    # 1. Server-side WebSocket tests against live Mummy server
    with _ws_server(seed=True, pop_size=6, max_votes=4) as port:
        seed_from_db(default_pop_size=6, default_max_votes=4)

        # (a) Repeated overlapping refreshes with same cid keep exact handle & notify superseded socket
        with ExitStack() as stack:
            prev_ws = stack.enter_context(
                connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=reloadcid00001")
            )
            assert _recv_until(prev_ws, "identity")["username"] == "alice"
            _recv_until(prev_ws, "evolution_state")

            for _ in range(5):
                next_ws = stack.enter_context(
                    connect(
                        f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=reloadcid00001&reconnect=1"
                    )
                )
                assert _recv_until(next_ws, "identity")["username"] == "alice"
                _recv_until(next_ws, "evolution_state")
                assert _recv_until(next_ws, "presence")["users"] == ["alice"]
                assert _recv_until(prev_ws, "replaced", timeout=2.0)["type"] == "replaced"
                prev_ws = next_ws

        # (b) Collisions increment (-2 -> -3), never stack (-2-2 / -2-2-2), even on explicit "-2" requests
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=usercid000001") as w1,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice&cid=usercid000002") as w2,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice-2&cid=usercid000003") as w3,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice-2-2&cid=usercid000004") as w4,
        ):
            assert _recv_until(w1, "identity")["username"] == "alice"
            assert _recv_until(w2, "identity")["username"] == "alice-2"
            assert _recv_until(w3, "identity")["username"] == "alice-3"
            id4 = _recv_until(w4, "identity")["username"]
            with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username={id4}&cid=usercid000005") as w5:
                id5 = _recv_until(w5, "identity")["username"]
                assert id5 == "alice-4"
                assert "-2-2" not in id5

            # (c) handle_rename always replies with identity even when desired name stays mapped to old_name
            w2.send(json.dumps({"type": "rename", "username": "alice"}))
            assert _recv_until(w2, "identity", timeout=2.0)["username"] == "alice-2"

        # (d) Auto-anon handles (anon-1234) and 3-digit handles (so-102) preserve base stem without stacking
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=anon-1234&cid=anoncid000001") as a1,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=anon-1234&cid=anoncid000002") as a2,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=anon-1234-2&cid=anoncid000003") as a3,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=so-102&cid=socid00000001") as s1,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=so-102&cid=socid00000002") as s2,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=so-102-2&cid=socid00000003") as s3,
        ):
            assert _recv_until(a1, "identity")["username"] == "anon-1234"
            assert _recv_until(a2, "identity")["username"] == "anon-1234-2"
            assert _recv_until(a3, "identity")["username"] == "anon-1234-3"
            assert _recv_until(s1, "identity")["username"] == "so-102"
            assert _recv_until(s2, "identity")["username"] == "so-102-2"
            assert _recv_until(s3, "identity")["username"] == "so-102-3"

    # 2. Client-side JS verification against actual served app.js helpers in Node
    resp = client.get("/assets/app.js")
    assert resp.status_code == 200
    html = resp.content.decode("utf-8")
    m_disambig = re.search(
        r"(function isDisambiguatedVariantOf\(actual, preferred\)\s*\{.*?\n      \})",
        html,
        flags=re.S,
    )
    m_cid_block = re.search(
        r"(const TAB_CID_KEY = .*?let clientCidReady = resolveClientCid\(\);)",
        html,
        flags=re.S,
    )
    assert m_disambig and m_cid_block
    extracted_js = (
        m_disambig.group(1)
        + "\n"
        + m_cid_block.group(1).replace("let clientCidReady = resolveClientCid();", "")
        + "\n"
        + """
        globalThis.__exports = {
          isDisambiguatedVariantOf,
          resolveClientCid,
          releaseCidLock,
          rotateClientCidForDuplicateTab,
          getState: () => ({ clientCid, reusedReloadCid }),
          markUnload: () => {
            releaseCidLock();
            sessionStorage.setItem(TAB_CID_KEY, clientCid);
            sessionStorage.setItem(UNLOAD_MARK_KEY, JSON.stringify({ room: roomName, ts: Date.now() }));
            recordTrackedRoomCid(clientCid);
          },
        };
        """
    )

    node_harness = f"""
const assert = require("assert");
const crypto = require("crypto");
const vm = require("vm");
const SOURCE = {json.dumps(extracted_js)};

function makeStorage(seed = {{}}) {{
  const map = new Map(Object.entries(seed));
  return {{
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(String(k), String(v)),
    removeItem: (k) => map.delete(k),
    snapshot: () => Object.fromEntries(map.entries()),
  }};
}}

function makeLockManager() {{
  const held = new Map();
  function acquire(name, cb) {{
    const entry = {{ waiters: [] }};
    held.set(name, entry);
    return Promise.resolve()
      .then(() => cb({{ name }}))
      .finally(() => {{
        const next = entry.waiters.shift();
        held.delete(name);
        if (next) next();
      }});
  }}
  return {{
    request(name, opts, cb) {{
      if (typeof opts === "function") {{ cb = opts; opts = {{}}; }}
      opts = opts || {{}};
      if (opts.ifAvailable) return held.has(name) ? Promise.resolve(cb(null)) : acquire(name, cb);
      if (!held.has(name)) return acquire(name, cb);
      return new Promise((resolve, reject) => {{
        const entry = held.get(name);
        const onGranted = () => acquire(name, cb).then(resolve, reject);
        entry.waiters.push(onGranted);
        if (opts.signal) {{
          const onAbort = () => {{
            const i = entry.waiters.indexOf(onGranted);
            if (i >= 0) entry.waiters.splice(i, 1);
            reject(new Error("AbortError"));
          }};
          if (opts.signal.aborted) return onAbort();
          opts.signal.addEventListener("abort", onAbort, {{ once: true }});
        }}
      }});
    }},
  }};
}}

function makeTab({{ roomName = "lobby", sessionSeed = {{}}, localStorage, locks, navType = "navigate" }}) {{
  const sessionStorage = makeStorage(sessionSeed);
  const ctx = {{
    roomName,
    sessionStorage,
    localStorage,
    window: {{ crypto: {{ randomUUID: () => crypto.randomUUID() }} }},
    navigator: {{ locks }},
    performance: {{ getEntriesByType: () => [{{ type: navType }}] }},
    AbortController,
    setTimeout,
    clearTimeout,
  }};
  vm.runInNewContext(SOURCE, ctx);
  return {{ ...ctx.__exports, sessionStorage }};
}}

(async () => {{
  const sharedLocal = makeStorage();
  const sharedLocks = makeLockManager();

  // Disambiguation variant checks
  const h = makeTab({{ localStorage: sharedLocal, locks: sharedLocks }});
  assert.strictEqual(h.isDisambiguatedVariantOf("alice-2", "alice"), true);
  assert.strictEqual(h.isDisambiguatedVariantOf("alice-3", "alice"), true);
  assert.strictEqual(h.isDisambiguatedVariantOf("alice", "alice"), false);
  assert.strictEqual(h.isDisambiguatedVariantOf("other-2", "alice"), false);
  assert.strictEqual(h.isDisambiguatedVariantOf("abcdefghijklmnopqrstuv-2", "abcdefghijklmnopqrstuvwx"), true);

  // Initial load -> normal reload -> crash reload (no beforeunload) -> 35ms delayed lock release
  const t1 = makeTab({{ localStorage: sharedLocal, locks: sharedLocks }});
  const cid1 = await t1.resolveClientCid();
  assert.ok(cid1.length >= 8);
  assert.strictEqual(t1.getState().reusedReloadCid, false);

  t1.markUnload();
  await new Promise((r) => setTimeout(r, 5));
  const t2 = makeTab({{ sessionSeed: t1.sessionStorage.snapshot(), localStorage: sharedLocal, locks: sharedLocks, navType: "reload" }});
  assert.strictEqual(await t2.resolveClientCid(), cid1);
  assert.strictEqual(t2.getState().reusedReloadCid, true);

  // Crash/Safari reload where beforeunload never fired
  t2.releaseCidLock();
  await new Promise((r) => setTimeout(r, 5));
  const t3 = makeTab({{ sessionSeed: t2.sessionStorage.snapshot(), localStorage: sharedLocal, locks: sharedLocks, navType: "reload" }});
  assert.strictEqual(await t3.resolveClientCid(), cid1);
  assert.strictEqual(t3.getState().reusedReloadCid, true);

  // Fast reload with 35ms lock-release delay
  setTimeout(() => t3.releaseCidLock(), 35);
  const t4 = makeTab({{ sessionSeed: t3.sessionStorage.snapshot(), localStorage: sharedLocal, locks: sharedLocks, navType: "reload" }});
  assert.strictEqual(await t4.resolveClientCid(), cid1);
  assert.strictEqual(t4.getState().reusedReloadCid, true);

  // Duplicate tab while t4 is live -> distinct cid (no kick loop)
  const dup = makeTab({{ sessionSeed: t4.sessionStorage.snapshot(), localStorage: sharedLocal, locks: sharedLocks }});
  assert.notStrictEqual(await dup.resolveClientCid(), cid1);

  // Close t4, open brand-new tab (empty sessionStorage) -> reclaims cid1 to evict lingering ghost socket
  t4.releaseCidLock();
  await new Promise((r) => setTimeout(r, 5));
  const reopened = makeTab({{ sessionSeed: {{}}, localStorage: sharedLocal, locks: sharedLocks }});
  assert.strictEqual(await reopened.resolveClientCid(), cid1);
  assert.strictEqual(reopened.getState().reusedReloadCid, false);

  reopened.releaseCidLock();
  dup.releaseCidLock();
}})().catch((err) => {{ console.error(err); process.exit(1); }});
"""
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(node_harness)
        harness_path = tf.name
    try:
        proc = subprocess.run(["node", harness_path], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"Node CID lifecycle harness failed:\n{proc.stderr}\n{proc.stdout}"
    finally:
        os.unlink(harness_path)


@pytest.mark.django_db
def test_network_inspector_loader_lifecycle_and_populora_rendering(client, tmp_path):
    """Verify DetCppnCore->DetNetworkViz sequencing, re-mounting after placeholders, and PopuLoRA/NEAT/CPPN inspector UI."""
    from pathlib import Path
    from direct_evolution_together.cppn import create_random_population
    from direct_evolution_together.environments import get_task_specs_payload
    from direct_evolution_together.environments.so101 import SO101_POLICY_SPEC
    from direct_evolution_together.populora_engine import create_populora_population

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"
    resp = client.get("/assets/app.js")
    assert resp.status_code == 200
    js_main = resp.content.decode("utf-8")

    # 1. Verify ensureNetworkViz sequences cppn_core -> network_viz and clears cache on init failure
    loader_start = js_main.index("const ASSET_URLS = {")
    loader_end = js_main.index("const wsViaProxy =")
    assert "ensureNetworkViz()" in js_main
    assert "upgradeFsSimRolloutForSplit(" in js_main
    assert "fsNetworkPanelEl.contains(fsNetInspector.root)" in js_main

    loader_harness = tmp_path / "netviz_loader_check.js"
    loader_harness.write_text(
        f"""
const assert = require("assert");
globalThis.window = globalThis;
const basePath = "";
const assetVer = "testver";
const loadEvents = [];
let failNetVizOnce = true;

globalThis.document = {{
  head: {{
    appendChild(el) {{
      loadEvents.push(el.src);
      setTimeout(() => {{
        if (el.src.includes("cppn_core.js")) {{
          window.DetCppnCore = {{ ok: true }};
        }} else if (el.src.includes("network_viz.js")) {{
          assert.ok(window.DetCppnCore, "network_viz.js must not load before DetCppnCore");
          if (!failNetVizOnce) {{
            window.DetNetworkViz = {{ ok: true }};
          }} else {{
            failNetVizOnce = false;
          }}
        }}
        if (typeof el.onload === "function") el.onload();
      }}, 5);
    }},
  }},
  createElement(tag) {{
    return {{ tagName: tag.toUpperCase(), src: "", rel: "", href: "", async: false }};
  }},
}};

{js_main[loader_start:loader_end]}

(async () => {{
  let firstFailed = false;
  try {{
    await ensureNetworkViz();
  }} catch (err) {{
    firstFailed = /DetNetworkViz failed to initialize/.test(String(err.message || err));
  }}
  assert.strictEqual(firstFailed, true);
  assert.strictEqual(DetClientAssets.getStatus("scripts", "networkViz"), "error");
  assert.strictEqual(loadEvents.length, 2);
  assert.ok(loadEvents[0].includes("cppn_core.js"));
  assert.ok(loadEvents[1].includes("network_viz.js"));

  await ensureNetworkViz();
  assert.strictEqual(DetClientAssets.getStatus("scripts", "networkViz"), "loaded");
  assert.ok(window.DetNetworkViz && window.DetNetworkViz.ok);
  assert.strictEqual(loadEvents.length, 3);
  assert.ok(loadEvents[2].includes("network_viz.js"));
}})().catch((err) => {{ console.error(err); process.exit(1); }});
""",
        encoding="utf-8",
    )
    proc = subprocess.run(["node", str(loader_harness)], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Loader sequencing test failed:\n{proc.stderr}\n{proc.stdout}"

    # 2. Exercise NetworkInspector DOM behavior across PopuLoRA (SO-102 + archived), NEAT, CartPole, & Image in Node
    specs = get_task_specs_payload()
    so102_genome = create_populora_population("so101", SO101_POLICY_SPEC, pop_size=2)[0]
    cppn_genome = create_random_population(1)[0]
    nv_path = str(pkg_dir / "frontend" / "network_viz.js")

    inspector_harness = tmp_path / "netviz_dom_check.js"
    inspector_harness.write_text(
        f"""
const assert = require("assert");

class FakeClassList {{
  constructor(el) {{ this.el = el; this.set = new Set(); }}
  add(c) {{ this.set.add(c); }}
  remove(c) {{ this.set.delete(c); }}
  toggle(c, force) {{
    const on = force !== undefined ? Boolean(force) : !this.set.has(c);
    if (on) this.set.add(c); else this.set.delete(c);
    return on;
  }}
  contains(c) {{ return this.set.has(c); }}
}}

class FakeNode {{
  constructor(tag) {{
    this.tagName = String(tag).toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attrs = {{}};
    this.style = {{}};
    this.dataset = {{}};
    this.listeners = {{}};
    this.hidden = false;
    this.value = "8";
    this.classList = new FakeClassList(this);
    this._textContent = "";
    this._innerHTML = "";
  }}
  get className() {{ return this.attrs.class || ""; }}
  set className(v) {{ this.attrs.class = String(v); }}
  get textContent() {{ return this._textContent; }}
  set textContent(v) {{ this._textContent = String(v); }}
  get innerHTML() {{ return this._innerHTML; }}
  set innerHTML(v) {{
    this._innerHTML = String(v);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }}
  appendChild(child) {{
    if (child.parentNode) {{
      const i = child.parentNode.children.indexOf(child);
      if (i >= 0) child.parentNode.children.splice(i, 1);
    }}
    child.parentNode = this;
    this.children.push(child);
    return child;
  }}
  replaceChildren(...nodes) {{
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    for (const n of nodes) this.appendChild(n);
  }}
  contains(node) {{
    let cur = node;
    while (cur) {{
      if (cur === this) return true;
      cur = cur.parentNode;
    }}
    return false;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  getAttribute(k) {{ return this.attrs[k]; }}
  removeAttribute(k) {{ delete this.attrs[k]; }}
  addEventListener(ev, fn) {{
    if (!this.listeners[ev]) this.listeners[ev] = [];
    this.listeners[ev].push(fn);
  }}
  dispatch(ev, payload = {{}}) {{
    for (const fn of this.listeners[ev] || []) fn(payload);
  }}
  getContext() {{
    return {{
      fillStyle: "",
      font: "",
      textAlign: "",
      textBaseline: "",
      fillRect() {{}},
      fillText() {{}},
      save() {{}},
      restore() {{}},
      translate() {{}},
      rotate() {{}},
      createImageData: (w, h) => ({{ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }}),
      putImageData() {{}},
    }};
  }}
}}

globalThis.document = {{
  createElement: (tag) => new FakeNode(tag),
  createElementNS: (_ns, tag) => new FakeNode(tag),
}};
globalThis.requestAnimationFrame = undefined;

const nv = require({json.dumps(nv_path)});
const specs = {json.dumps(specs)};
const so102Genome = {json.dumps(so102_genome)};
const cppnGenome = {json.dumps(cppn_genome)};

const container = new FakeNode("div");
const insp = new nv.NetworkInspector(container);

// 1. PopuLoRA SO-102: nodes have activationName, output torque bars exist, hover has act=tanh & live val, matrices skip bias
insp.setData(so102Genome, specs.so101);
assert.strictEqual(insp.viewMode, "substrate");
assert.strictEqual(insp.model.kind, "populora");
assert.strictEqual(insp.model.dims.join(","), "16,16,16,16,6");
assert.strictEqual(insp.model.nodes.every((n) => typeof n.activationName === "string" && n.activationName.length > 0), true);
assert.strictEqual(insp._outputBarDom.size, 6);
assert.strictEqual(insp.model.matrices.every((m) => m.hasBias === false), true);
assert.ok(insp.model.inLabelPx >= 90, "SO-102 long obs labels need dynamic left padding");
assert.ok(insp.model.outLabelPx >= 80, "SO-102 long action labels need dynamic right padding");

insp.updateActivations([
  Array(16).fill(0.25),
  Array(16).fill(0.5),
  Array(16).fill(-0.4),
  Array(16).fill(0.3),
  [0.8, -0.6, 0.2, -0.1, 0.4, -0.9],
]);
const firstOutId = insp.model.layersNodes[4][0].id;
const firstOutBar = insp._outputBarDom.get(firstOutId);
assert.ok(Number(firstOutBar.barFill.getAttribute("width")) > 10, "PopuLoRA output torque bar should animate");

insp._onHoverNode(insp.model.layersNodes[1][0]);
assert.ok(insp.detailBar.textContent.includes("act=tanh"), "Hidden PopuLoRA node hover must show act=tanh");
assert.ok(!insp.detailBar.textContent.includes("undefined"), "Hover text must never contain undefined");
assert.ok(insp.detailBar.textContent.includes("val=+0.500"), "Live activation value should appear in node hover");

// Matrices mode updates detail bar hint cleanly
insp.setMode("matrices");
assert.ok(insp.detailBar.textContent.includes("LoRA"));

// 2. Archived adapter-less PopuLoRA lineage node renders clean notice instead of crashing
const archivedPopulora = {{ id: 9, uuid: "deadbeef", kind: "populora", hash: "abc", base_hash: "def" }};
insp.setData(archivedPopulora, specs.so101);
assert.strictEqual(insp.model.hasAdapters, false);
assert.ok(insp.detailBar.textContent.includes("Archived PopuLoRA"));
insp.setMode("substrate");
assert.ok(insp.detailBar.textContent.includes("Archived PopuLoRA"));

// 3. Cross-mode switching: Image (CPPN) -> NEAT DAG must switch from hidden "cppn" to "substrate"
insp.setData(cppnGenome, specs.image);
assert.strictEqual(insp.viewMode, "cppn");
assert.strictEqual(insp.tabBtns.substrate.hidden, true);
assert.strictEqual(insp.tabBtns.cppn.hidden, false);

const neatTopo = {{
  nodes: [
    {{ id: "in0", kind: "input", label: "s0" }},
    {{ id: "h0", kind: "hidden", activation: "sin", bias: 0.1 }},
    {{ id: "out0", kind: "output", activation: "tanh", bias: -0.2 }},
  ],
  edges: [
    {{ from: "in0", to: "h0", weight: 0.9, enabled: true }},
    {{ from: "h0", to: "out0", weight: -0.7, enabled: true }},
  ],
}};
insp.setData(neatTopo, specs.external);
assert.strictEqual(insp.viewMode, "substrate");
assert.strictEqual(insp.tabBtns.substrate.hidden, false);
assert.strictEqual(insp.tabBtns.cppn.hidden, true);
assert.strictEqual(insp._outputBarDom.size, 1);

// 4. Placeholder clobber + re-attach simulation preserves inspector root & functionality
container.replaceChildren(new FakeNode("div"));
assert.strictEqual(container.contains(insp.root), false);
container.replaceChildren(insp.root);
assert.strictEqual(container.contains(insp.root), true);
insp.setData(cppnGenome, specs.cartpole);
assert.strictEqual(insp.model.kind, "substrate");
assert.strictEqual(insp.model.dims.join(","), "4,8,1");
""",
        encoding="utf-8",
    )
    proc2 = subprocess.run(["node", str(inspector_harness)], capture_output=True, text=True, timeout=15)
    assert proc2.returncode == 0, f"NetworkInspector DOM test failed:\n{proc2.stderr}\n{proc2.stdout}"


@pytest.mark.django_db(transaction=True)
def test_one_thousand_population_sharding_evolution_and_slice_hydration(client, settings, monkeypatch, request):
    """End-to-end 1,000-individual PopuLoRA scale test (behind `DET_LARGE_POP=1`): 250-duck lobby + 1k room evolution."""
    import time
    from django.test import Client
    from direct_evolution_together.config import reload_config
    from direct_evolution_together.environments import evaluate_populora_shard
    from direct_evolution_together.models import ContributorTrust

    request.addfinalizer(reload_config)
    monkeypatch.setenv("DET_LARGE_POP", "1")
    reload_config()

    pop_n = 1000
    t_create0 = time.perf_counter()
    room_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Kilopop Duck Fleet",
            "task": "microduck",
            "population_size": pop_n,
            "min_votes": 2,
            "max_votes_per_user": 32,
        }),
        content_type="application/json",
    )
    assert room_resp.status_code == 200, room_resp.content
    rdata = room_resp.json()
    slug = rdata["slug"]
    assert rdata["population_size"] == pop_n
    create_sec = time.perf_counter() - t_create0
    assert create_sec < 4.0, f"Creating 1,000-individual PopuLoRA room took too long: {create_sec:.2f}s"

    # Verify UI pagination & auto-sim controls are present in rendered room HTML + externalized app.js
    room_html = client.get(f"/p/{slug}/").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")
    assert 'id="grid-page-bar"' in room_html
    assert 'id="crowd-shard-auto-btn"' in room_html
    assert "const GRID_WINDOW_THRESHOLD = 96;" in app_js
    assert "const GRID_PAGE_SIZE = 60;" in app_js

    # Verify exported crowd_worker.py supports multi-threaded --workers and includeRankings=False
    cw_src = client.get(f"/export/crowd-worker/?room={slug}").content.decode("utf-8")
    assert "--workers" in cw_src
    assert "'include_rankings': False" in cw_src
    compile(cw_src, "crowd_worker_1k.py", "exec")

    with _ws_server(seed=True, pop_size=30, pop_size_override=False, max_votes=32) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        mummy_ws.set_round_config(2, 60)

        # Verify Lobby Microduck honors DET_LARGE_POP=1 (250 sharded individuals) even when image pop_size=30
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=lobby_probe&lazy=1&focus=Microduck") as ws_lob:
            _recv_until(ws_lob, "identity")
            lob_evo = _recv_until(ws_lob, "evolution_state")
            lob_md = next(g for g in lob_evo["goals"] if g["name"] == "Microduck")
            assert lob_md["name"] == "Microduck"
            assert lob_md["genomes_sharded"] is True
            assert len(lob_md["genomes"]) == 250

        with connect(
            f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=jeff_dean&cid=kilopopcid001",
            max_size=16 * 1024 * 1024,
        ) as ws:
            _recv_until(ws, "identity")
            evo0 = _recv_until(ws, "evolution_state")
            goal0 = evo0["goals"][0]
            gname = goal0["name"]

            # 1. Verify lightweight sharded stubs for all 1,000 individuals (zero bulky LoRA adapters on wire)
            assert goal0["generation"] == 0
            assert goal0["phase"] == "simulating"
            assert goal0["genomes_sharded"] is True
            assert len(goal0["genomes"]) == pop_n
            assert all("adapters" not in g and len(g["uuid"]) == 8 and g.get("hash") for g in goal0["genomes"])

            # 2. Verify zero-parseJson WS hydrate_genomes on boundary + middle indices [0, 500, 999]
            t_hyd0 = time.perf_counter()
            ws.send(json.dumps({"type": "hydrate_genomes", "goal": gname, "indices": [0, 500, 999]}))
            hyd_msg = _recv_until(ws, "genomes_hydrated")
            hyd_ms = (time.perf_counter() - t_hyd0) * 1000.0
            assert hyd_ms < 250.0, f"WS hydrate_genomes took too long at 1k: {hyd_ms:.1f}ms"
            hyd_items = hyd_msg["items"]
            assert [it["index"] for it in hyd_items] == [0, 500, 999]
            for it in hyd_items:
                expected_idx = int(it["index"])
                g_full = it["genome"]
                assert g_full["uuid"] == goal0["genomes"][expected_idx]["uuid"]
                assert isinstance(g_full.get("adapters"), dict) and len(g_full["adapters"]) == 6

            # 3. Verify O(1) UUID lookup endpoint for #999 (tail of 40 MB population)
            tail_uuid = goal0["genomes"][999]["uuid"]
            t_uuid0 = time.perf_counter()
            uuid_resp = client.get(f"/api/rooms/{slug}/individuals/{tail_uuid}/").json()
            uuid_ms = (time.perf_counter() - t_uuid0) * 1000.0
            assert uuid_resp["ok"] is True
            assert uuid_resp["index"] == 999
            assert uuid_resp["is_live"] is True
            assert len(uuid_resp["genome"]["adapters"]) == 6
            assert uuid_ms < 250.0, f"O(1) UUID lookup took too long at 1k: {uuid_ms:.1f}ms"

            # 4. Quarantined contributor cannot starve/lease shards
            ContributorTrust.objects.create(
                room=slug,
                contributor_id="cli_quarantined_bot",
                reputation=0.05,
                quarantined=True,
            )
            q_claim = Client().post(
                f"/api/rooms/{slug}/crowd/claim/",
                data=json.dumps({"goal": gname, "batch_size": 32, "peer_id": "quarantined_bot"}),
                content_type="application/json",
            ).json()
            assert q_claim["ok"] is True and q_claim["shard"] == []

            # 5. Four concurrent workers partition all 1,000 individuals in 250-item shards with ZERO overlap
            workers = [(f"fleet_w{i}", Client()) for i in range(4)]
            all_claimed: list[int] = []
            for w_idx, (w_name, w_http) in enumerate(workers):
                claim_res = w_http.post(
                    f"/api/rooms/{slug}/crowd/claim/",
                    data=json.dumps({"goal": gname, "batch_size": 250, "peer_id": w_name}),
                    content_type="application/json",
                )
                assert claim_res.status_code == 200
                cdata = claim_res.json()
                shard = cdata["shard"]
                assert len(shard) == 250, f"Worker {w_name} expected 250 items, got {len(shard)}"
                all_claimed.extend(int(s["index"]) for s in shard)

                # Run real multi-threaded MuJoCo rollout on first 4 items of worker 0 to exercise cached MjModel + ThreadPool
                results_payload = []
                if w_idx == 0:
                    real_eval = evaluate_populora_shard(
                        cdata["task"],
                        shard[:4],
                        seeds=(0,),
                        max_steps=20,
                        env_params=cdata["env_params"],
                        max_workers=2,
                    )
                    assert len(real_eval["results"]) == 4
                    results_payload.extend(real_eval["results"])
                    rem_shard = shard[4:]
                else:
                    rem_shard = shard

                for s in rem_shard:
                    idx_val = int(s["index"])
                    val = round(10.0 - idx_val * 0.005, 4)
                    results_payload.append({
                        "hash": s["hash"],
                        "uuid": s["uuid"],
                        "index": idx_val,
                        "summary": {
                            "task": "microduck",
                            "primary_value": val,
                            "primary_display": f"{val:+.2f}m",
                            "badge_text": f"{val:+.2f}m",
                            "mean_distance": val,
                            "mean_steps": 200,
                            "solved": val > 8.0,
                        },
                        "traj_sample": [round((idx_val % 17) * 0.05 + k * 0.01, 4) for k in range(16)],
                    })

                post_res = w_http.post(
                    f"/api/rooms/{slug}/crowd/results/",
                    data=json.dumps({
                        "goal": gname,
                        "generation": 0,
                        "peer_id": w_name,
                        "sharded": True,
                        "include_rankings": False,
                        "results": results_payload,
                    }),
                    content_type="application/json",
                )
                assert post_res.status_code == 200
                pdata = post_res.json()
                assert pdata["ok"] is True
                assert pdata["rankings"] == []  # fast worker path skips redundant O(P log P) ranking build

            assert len(all_claimed) == pop_n
            assert set(all_claimed) == set(range(pop_n))

            # 6. Verify all 1,000 evaluations & global 1..1000 rankings
            evals_resp = client.get(f"/api/rooms/{slug}/crowd/evals/?goal={gname}&generation=0").json()
            assert evals_resp["ok"] is True
            assert len(evals_resp["items"]) == pop_n
            assert len(evals_resp["rankings"]) == pop_n
            assert evals_resp["rankings"][0]["rank"] == 1
            assert evals_resp["rankings"][-1]["rank"] == pop_n

            # 7. Verify WS automatically unlocked Phase 2 ("voting") with simCompleted == 1000
            voting_ready = False
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=2.0))
                if msg.get("type") == "votes_updated" and msg.get("goal") == gname and msg.get("phase") == "voting":
                    assert msg["sim_completed"] == pop_n and msg["sim_total"] == pop_n
                    voting_ready = True
                    break
            assert voting_ready, "1,000-individual goal did not unlock voting after 1000/1000 shard evaluations"

            # 8. Vote on top-2 candidates and verify 1,000-individual PopuLoRA evolution completes rapidly (< 3.5s)
            top1_idx = int(evals_resp["rankings"][0]["index"])
            top2_idx = int(evals_resp["rankings"][1]["index"])
            t_evo0 = time.perf_counter()
            ws.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": top1_idx, "vote": 1}))
            ws.send(json.dumps({"type": "cast_vote", "goal": gname, "generation": 0, "index": top2_idx, "vote": 1}))

            gen1_goal = None
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=4.0))
                if msg.get("type") == "goal_updated" and msg.get("goal", {}).get("name") == gname:
                    gen1_goal = msg["goal"]
                    break
            evo_wall_sec = time.perf_counter() - t_evo0
            assert gen1_goal is not None, "1,000-individual PopuLoRA evolution did not complete"
            assert evo_wall_sec < 3.5, f"1,000-individual evolution round-trip took too long: {evo_wall_sec:.2f}s"
            assert gen1_goal["generation"] == 1
            assert gen1_goal["phase"] == "simulating"
            assert gen1_goal["genomes_sharded"] is True
            assert len(gen1_goal["genomes"]) == pop_n
            assert gen1_goal["lineage_total"] == pop_n * 2  # 2,000 total nodes (not truncated at old 300 cap!)

            # Verify active lineage preserves all 1,000 live Gen-1 nodes + their Gen-0 ancestors
            ws.send(json.dumps({"type": "lineage_active", "goal": gname}))
            lin_msg = _recv_until(ws, "lineage_active")
            gen1_lin_nodes = [n for n in lin_msg["lineage"] if n.get("gen") == 1]
            gen0_lin_nodes = [n for n in lin_msg["lineage"] if n.get("gen") == 0]
            assert len(gen1_lin_nodes) == pop_n
            assert len(gen0_lin_nodes) >= 1


@pytest.mark.django_db(transaction=True)
def test_non_crowdsourced_mode_and_legacy_production_migration(client, settings, monkeypatch, tmp_path):
    from direct_evolution_together.config import reload_config
    from direct_evolution_together.crowd_trust import fetch_room_evals
    from direct_evolution_together.environments import get_task_spec
    from direct_evolution_together.models import ExternalEvalResult
    from direct_evolution_together.populora_engine import _persist_base_model_static_json

    # 1. Disabling crowd trust or per-task crowd_contribute disables Phase 1 sim lock so voting never deadlocks
    monkeypatch.setenv("DET_CROWD_TRUST_ENABLED", "0")
    reload_config()
    try:
        spec = get_task_spec("microduck")
        assert spec.crowd_contribute is False
        assert spec.sim_phase_enabled is False
        app_js = client.get("/assets/app.js").content.decode("utf-8")
        assert 'const EVAL_DB_PREFIX = "eval:v2:";' in app_js
        assert "hasSceneReplayPoses" in app_js
    finally:
        monkeypatch.delenv("DET_CROWD_TRUST_ENABLED", raising=False)
        reload_config()

    monkeypatch.setenv("DET_CROWD_CONTRIBUTE_MICRODUCK", "0")
    reload_config()
    try:
        spec_no_crowd = get_task_spec("microduck")
        assert spec_no_crowd.crowd_contribute is False
        assert spec_no_crowd.sim_phase_enabled is False
    finally:
        monkeypatch.delenv("DET_CROWD_CONTRIBUTE_MICRODUCK", raising=False)
        reload_config()

    # 2. Legacy camelCase RoomEvolutionState JSON migrates seamlessly to snake_case keys
    legacy_state = json.dumps(
        {
            "params": {"minVotes": 4, "maxVotesPerUser": 12, "mutSigma": 0.35, "eliteFrac": 0.25, "crossoverRate": 0.75},
            "goals": [
                {
                    "name": "Microduck",
                    "task": "microduck",
                    "generation": 0,
                    "envParams": {"variant": "default"},
                    "simPhaseEnabled": True,
                    "genomes": [{"id": 1, "kind": "populora", "baseHash": "abcd1234", "baseSeed": 1, "lowRank": 8, "adapters": {}}],
                    "lineage": [{"id": 1, "gen": 0, "parents": [], "op": "random", "kind": "populora", "baseHash": "abcd1234"}],
                }
            ],
        }
    )
    migrated_raw, did_change = ws_bridge._ensure_state_uuids(legacy_state)
    assert did_change is True
    migrated = json.loads(migrated_raw)
    assert migrated["params"]["min_votes"] == 4
    assert migrated["params"]["max_votes_per_user"] == 12
    g0 = migrated["goals"][0]
    assert g0["env_params"] == {"variant": "default"}
    assert g0["sim_phase_enabled"] is True
    assert g0["genomes"][0]["base_hash"] == "abcd1234"
    assert g0["genomes"][0]["low_rank"] == 8
    assert g0["lineage"][0]["base_hash"] == "abcd1234"

    # 3. Legacy camelCase ExternalEvalResult rows normalize summary & replay keys on read
    ExternalEvalResult.objects.create(
        room="legacy_room",
        goal="Microduck",
        generation=0,
        genome_hash="deadbeef12345678",
        status="verified",
        attestations_json="[]",
        payload_json=json.dumps(
            {
                "hash": "deadbeef12345678",
                "summary": {
                    "primaryValue": 42.5,
                    "primaryDisplay": "+42 (+0.08m)",
                    "badgeText": "+42 · +0.08m",
                    "secondaryText": "steps 400/400",
                    "solved": False,
                },
                "replay": {
                    "bodyPoses": [[0.0, 0.0, 0.14, 1.0, 0.0, 0.0, 0.0]],
                    "poseStride": 2,
                    "vxTrace": [0.1, 0.2],
                },
                "trust": {"status": "verified", "attestations": 2, "quorum": 2},
            }
        ),
    )
    eval_items = fetch_room_evals("legacy_room", "Microduck", 0)
    assert len(eval_items) == 1
    assert eval_items[0]["summary"]["badge_text"] == "+42 · +0.08m"
    assert eval_items[0]["summary"]["primary_value"] == 42.5
    assert eval_items[0]["replay"]["body_poses"] == [[0.0, 0.0, 0.14, 1.0, 0.0, 0.0, 0.0]]
    assert eval_items[0]["replay"]["pose_stride"] == 2
    assert eval_items[0]["replay"]["vx_trace"] == [0.1, 0.2]

    # 4. Legacy camelCase media/base_models/<hash>.json is rewritten cleanly to snake_case on startup
    media_root = tmp_path / "media"
    settings.MEDIA_ROOT = media_root
    bm_dir = media_root / "base_models"
    bm_dir.mkdir(parents=True, exist_ok=True)
    stale_path = bm_dir / "abc12345.json"
    stale_path.write_text(json.dumps({"ok": True, "obsDim": 55, "actionDim": 14, "tensors": {}}))
    _persist_base_model_static_json(
        "abc12345",
        {"obs_dim": 55, "action_dim": 14, "hidden_dim": 128, "head_dim": 128, "low_rank": 8, "tensors": {}},
    )
    rewritten = json.loads(stale_path.read_text())
    assert rewritten["obs_dim"] == 55 and rewritten["action_dim"] == 14
    assert "obsDim" not in rewritten


@pytest.mark.django_db(transaction=True)
def test_lunarlander_js_python_parity_convergence_and_video(client, tmp_path, settings):
    """Verify faithful Gymnasium LunarLander-v3 parity (Box2D Python vs planck.js worker), API/MP4, & PopuLoRA."""
    from pathlib import Path
    import subprocess
    from direct_evolution_together.config import get_config
    from direct_evolution_together.environments import (
        LUNARLANDER_FPS,
        LUNARLANDER_GRAVITY,
        LUNARLANDER_MAIN_ENGINE_POWER,
        LUNARLANDER_MAX_STEPS,
        LUNARLANDER_POLICY_SPEC,
        LUNARLANDER_SCALE,
        LUNARLANDER_SIDE_ENGINE_POWER,
        LUNARLANDER_SOLVED_RETURN,
        create_task_population,
        evaluate_control_genome,
        evaluate_populora_genome,
        get_task_spec,
        lunarlander_heuristic,
        lunarlander_rollout,
        render_lunarlander_ascii,
        render_task_media,
    )
    from direct_evolution_together.populora_engine import get_or_create_base_model

    # 1. Default production lobby tab is Butterfly (image); LunarLander-v3 is registered right after image tabs
    lobby_specs = get_config().get_lobby_goal_specs()
    assert lobby_specs[0][0] == "Butterfly"
    assert lobby_specs[0][1] == "image"
    ll_entry = next((s for s in lobby_specs if s[1] == "lunarlander"), None)
    assert ll_entry == ("Lunar Lander", "lunarlander", 16)
    ll_spec = get_task_spec("lunarlander")
    assert ll_spec.genome_kind == "populora"
    assert ll_spec.default_pop_size == 16
    assert ll_spec.default_min_votes == 4
    assert ll_spec.default_elite_frac == 0.25
    assert ll_spec.max_steps == 1000
    assert LUNARLANDER_FPS == 50
    assert LUNARLANDER_SCALE == 30.0
    assert LUNARLANDER_GRAVITY == -10.0
    assert LUNARLANDER_MAIN_ENGINE_POWER == 13.0
    assert LUNARLANDER_SIDE_ENGINE_POWER == 0.6
    assert LUNARLANDER_SOLVED_RETURN == 200.0
    assert LUNARLANDER_MAX_STEPS == 1000

    # 2. Exact Python Box2D <-> Browser JS planck.js parity on official Gymnasium heuristic AND PopuLoRA WeightOnlyMLP
    py_heur0 = lunarlander_rollout(lunarlander_heuristic, seed=0, max_steps=1000)
    assert py_heur0["landed"] is True and py_heur0["on_pad"] is True
    assert py_heur0["return"] >= 260.0
    ascii_art = render_lunarlander_ascii(py_heur0)
    assert "LunarLander-v3" in ascii_art and "*" in ascii_art

    torch.manual_seed(17)
    genome = create_task_population("lunarlander", 3)[0]
    _, _, base_model_payload = get_or_create_base_model(
        LUNARLANDER_POLICY_SPEC, base_seed=int(genome["base_seed"]), base_hash=str(genome["base_hash"])
    )
    py_ro0 = lunarlander_rollout(genome, seed=0, max_steps=1000)
    py_ro_up = lunarlander_rollout(genome, seed=1, max_steps=1000, nudge="up")
    py_ev = evaluate_control_genome("lunarlander", genome, seeds=(0, 1, 2))
    py_pop_ev = evaluate_populora_genome("lunarlander", genome, seeds=(0, 1, 2))
    assert abs(py_pop_ev["summary"]["return"] - py_ev["return"]) < 1e-6

    repo_root = Path(__file__).resolve().parent.parent
    planck_path = str(repo_root / "direct_evolution_together/assets/vendor/planck/planck.min.js")
    lr_path = str(repo_root / "direct_evolution_together/frontend/lunar_renderer.js")
    worker_path = str(repo_root / "direct_evolution_together/frontend/sim_worker.js")
    js_script = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        f"const pl = require({json.dumps(planck_path)});\n"
        f"const lr = require({json.dumps(lr_path)});\n"
        f"const workerSrc = fs.readFileSync({json.dumps(worker_path)}, 'utf8');\n"
        "const sandbox = {\n"
        "  console, Math, Float32Array, Float64Array, Int32Array, Uint8Array, Uint32Array, Map, Set, Array, Object, Number, String, Boolean, JSON, Error, Promise, URL,\n"
        "  atob: (s) => Buffer.from(s, 'base64').toString('binary'),\n"
        "  importScripts: () => {},\n"
        "  self: { location: { href: 'http://localhost/' }, addEventListener: () => {}, postMessage: () => {}, planck: pl, DetLunarRenderer: lr },\n"
        "};\n"
        "vm.createContext(sandbox);\n"
        "vm.runInContext(workerSrc, sandbox);\n"
        "sandbox.lunarPlanckLoaded = true;\n"
        f"const g = {json.dumps(genome)};\n"
        f"const bm = {json.dumps(base_model_payload)};\n"
        "(async () => {\n"
        "  const heur0 = lr.lunarlanderRolloutPlanck(lr.lunarlanderHeuristic, { seed: 0, maxSteps: 1000, planck: pl });\n"
        "  const ro0 = await sandbox.lunarlanderRollout(g, 0, 1000, null, false, true, bm);\n"
        "  const roUp = await sandbox.lunarlanderRollout(g, 1, 1000, 'up', false, true, bm);\n"
        "  const ev = await sandbox.evaluateLunarLander(g, [0, 1, 2], bm);\n"
        "  console.log(JSON.stringify({\n"
        "    heur0: { steps: heur0.steps, ret: heur0.return, landed: heur0.landed, final_x: heur0.final_x },\n"
        "    ro0: { steps: ro0.steps, ret: ro0.return, outcome: ro0.outcome, final_x: ro0.final_x, terrain_y: ro0.terrain_y },\n"
        "    roUp: { steps: roUp.steps, ret: roUp.return, outcome: roUp.outcome },\n"
        "    ev: ev.summary,\n"
        "  }));\n"
        "})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    js_out = json.loads(subprocess.check_output(["node", "-e", js_script], text=True))
    assert js_out["heur0"]["steps"] == py_heur0["steps"]
    assert js_out["heur0"]["landed"] is True
    assert abs(js_out["heur0"]["ret"] - py_heur0["return"]) < 0.05
    assert abs(js_out["heur0"]["final_x"] - py_heur0["final_x"]) < 1e-3

    assert js_out["ro0"]["steps"] == py_ro0["steps"]
    assert js_out["ro0"]["outcome"] == py_ro0["outcome"]
    assert abs(js_out["ro0"]["ret"] - py_ro0["return"]) < 0.1
    assert abs(js_out["ro0"]["final_x"] - py_ro0["final_x"]) < 1e-2
    assert js_out["ro0"]["terrain_y"] == py_ro0["terrain_y"]
    assert js_out["roUp"]["steps"] == py_ro_up["steps"]
    assert abs(js_out["roUp"]["ret"] - py_ro_up["return"]) < 0.1
    assert abs(js_out["ev"]["return"] - py_ev["return"]) < 0.2

    # 3. Server rollout (including 'up' nudge), batch eval, lazy MP4 render, vendor planck asset, & HTML exposure
    pl_resp = client.get("/assets/vendor/planck/planck.min.js")
    assert pl_resp.status_code == 200 and len(pl_resp.content) > 100_000

    ro_resp = client.post(
        "/api/sim/rollout/",
        data=json.dumps({"task": "lunarlander", "genome": genome, "seed": 1, "nudge": "up"}),
        content_type="application/json",
    )
    assert ro_resp.status_code == 200
    assert ro_resp.json()["rollout"]["steps"] == py_ro_up["steps"]

    ev_resp = client.post(
        "/api/sim/eval-batch/",
        data=json.dumps({"task": "lunarlander", "genomes": [genome], "seeds": [0, 1, 2]}),
        content_type="application/json",
    )
    assert ev_resp.status_code == 200
    assert abs(ev_resp.json()["items"][0]["summary"]["return"] - py_ev["return"]) < 1e-3

    media_root = tmp_path / "media"
    settings.MEDIA_ROOT = media_root
    media = render_task_media("lunarlander", genome, seed=0, media_root=media_root)
    assert (media_root / media["mp4_rel"]).stat().st_size > 1000
    assert (media_root / media["png_rel"]).stat().st_size > 500

    html = client.get("/").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")
    assert "lunar_renderer.js" in app_js
    assert "LunarLander-v3" in html
    assert "Brood Selection" in html
    assert "10.1109/ICEC.1994.350030" in html


@pytest.mark.django_db(transaction=True)
def test_brood_selection_size_2_e2e(client, settings):
    """Verify Tackett & Carmi (1994) brood selection with brood_size=2 across unit, PopuLoRA, WS E2E, and DB restore."""
    from django.test import Client
    from direct_evolution_together.cppn import CPPN, evolve_population_broods
    from direct_evolution_together.environments import MICRODUCK_POLICY_SPEC, create_task_population
    from direct_evolution_together.models import RoomEvolutionState
    from direct_evolution_together.populora_engine import evolve_populora_broods, reset_populora_goal_runtime
    from direct_evolution_together.ws_bridge import flush_room_states

    # 1. CPPN unit test: brood_size=2 produces 2 distinct siblings per bred slot sharing parent(s)
    torch.manual_seed(123)
    pop6 = [CPPN.random().to_dict() for _ in range(6)]
    scores = [2, 1, 0, 0, 0, 0]
    ups = [2, 1, 0, 0, 0, 0]
    bundle, top_sc = evolve_population_broods(
        pop6, scores, ups, mut_sigma=0.30, pop_size=6, elite_frac=0.20, crossover_rate=0.75, brood_size=2
    )
    assert top_sc == 2
    assert bundle["brood_size"] == 2
    assert bundle["pop_size"] == 6
    assert len(bundle["fixed"]) >= 1
    assert len(bundle["broods"]) >= 1
    assert len(bundle["fixed"]) + len(bundle["broods"]) == 6
    all_slots = sorted([f["slot"] for f in bundle["fixed"]] + [b["slot"] for b in bundle["broods"]])
    assert all_slots == [0, 1, 2, 3, 4, 5]
    for grp in bundle["broods"]:
        assert len(grp["candidates"]) == 2
        c0, c1 = grp["candidates"]
        assert c0["id"] != c1["id"]
        assert c0["uuid"] != c1["uuid"]
        assert c0["weights"] != c1["weights"]
        assert c0["parents"] == c1["parents"]

    # 2. PopuLoRA unit test: brood_size=2 produces 2 distinct f16 LoRA siblings per culled crossover slot
    reset_populora_goal_runtime("brood_unit", "Microduck")
    md_pop = create_task_population("microduck", 6)
    md_bundle, _ = evolve_populora_broods(
        room="brood_unit",
        goal="Microduck",
        task_id="microduck",
        generation=0,
        policy_spec=MICRODUCK_POLICY_SPEC,
        genome_dicts=md_pop,
        scores=[2, 1, 0, 0, -1, -1],
        up_counts=[2, 1, 0, 0, 0, 0],
        pop_size=6,
        elite_frac=0.25,
        brood_size=2,
    )
    assert md_bundle["brood_size"] == 2
    assert len(md_bundle["broods"]) >= 1
    assert len(md_bundle["fixed"]) + len(md_bundle["broods"]) == 6
    for grp in md_bundle["broods"]:
        assert len(grp["candidates"]) == 2
        assert grp["candidates"][0]["hash"] != grp["candidates"][1]["hash"]

    # 3. Full E2E WS + Django + Nim test with brood_size=2 on Lunar Lander private room
    create_resp = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Lunar Brood Lab",
            "task": "lunarlander",
            "population_size": 6,
            "min_votes": 2,
            "max_votes_per_user": 6,
            "elite_frac": 0.20,
            "crossover_rate": 0.80,
            "brood_size": 2,
        }),
        content_type="application/json",
    )
    assert create_resp.status_code == 200
    room_slug = create_resp.json()["slug"]
    goal_name = create_resp.json()["goal"]

    with _ws_server(seed=True, countdown_ms=150) as port:
        settings.WS_HOST = "127.0.0.1"
        settings.WS_PORT = port
        seed_from_db()
        peer_a, peer_b = Client(), Client()
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/{room_slug}/?username=alice") as ws_a,
            connect(f"ws://127.0.0.1:{port}/ws/chat/{room_slug}/?username=bob") as ws_b,
        ):
            _recv_until(ws_a, "identity")
            evo0 = _recv_until(ws_a, "evolution_state")
            _recv_until(ws_b, "identity")
            _recv_until(ws_b, "evolution_state")

            g0 = evo0["goals"][0]
            assert g0["name"] == goal_name
            assert g0["task"] == "lunarlander"
            assert g0["generation"] == 0
            assert g0["brood_size"] == 2
            assert g0["phases"] == ["simulating", "voting", "brood"]
            assert g0["phase"] == "simulating"
            assert g0["phase_index"] == 0
            assert g0["phase_count"] == 3
            assert g0["brood"] is None

            # Phase 0 -> Phase 1: submit crowd eval results to unlock voting
            sim_items = [
                {
                    "hash": cg["hash"],
                    "uuid": cg["uuid"],
                    "summary": {
                        "primary_value": float(-100 + i * 25),
                        "badge_text": f"{-100 + i * 25:+d}",
                        "tier": "",
                    },
                }
                for i, cg in enumerate(g0["genomes"])
            ]
            for http_peer in (peer_a, peer_b):
                sim_resp = http_peer.post(
                    f"/api/rooms/{room_slug}/crowd/results/",
                    data=json.dumps({"goal": goal_name, "generation": 0, "results": sim_items}),
                    content_type="application/json",
                )
                assert sim_resp.status_code == 200
            v_open = _recv_until(ws_a, "votes_updated", timeout=5.0)
            while v_open.get("phase") != "voting":
                v_open = _recv_until(ws_a, "votes_updated", timeout=5.0)
            assert v_open["phase"] == "voting"
            assert v_open["phase_index"] == 1
            assert v_open["phases"] == ["simulating", "voting", "brood"]

            # Phase 1 (parent selection): vote on 2 parents -> triggers brood generation
            ws_a.send(json.dumps({"type": "cast_vote", "goal": goal_name, "generation": 0, "index": 0, "vote": 1}))
            ws_b.send(json.dumps({"type": "cast_vote", "goal": goal_name, "generation": 0, "index": 1, "vote": 1}))

            brood_upd = _recv_until(ws_a, "goal_updated", timeout=6.0)
            _recv_until(ws_b, "goal_updated", timeout=6.0)
            gb = brood_upd["goal"]
            assert gb["generation"] == 0  # still gen 0 until brood winners are committed
            assert gb["phase"] == "brood"
            assert gb["phase_index"] == 2
            assert gb["phases"] == ["simulating", "voting", "brood"]
            assert gb["brood"] is not None
            assert gb["brood"]["brood_size"] == 2
            groups = gb["brood"]["groups"]
            assert len(groups) >= 1
            for grp in groups:
                assert len(grp["candidates"]) == 2
                assert grp["candidates"][0]["uuid"] != grp["candidates"][1]["uuid"]

            # Regular cast_vote is cleanly blocked during brood phase
            ws_a.send(json.dumps({"type": "cast_vote", "goal": goal_name, "generation": 0, "index": 0, "vote": 1}))
            throttled = _recv_until(ws_a, "vote_throttled", timeout=3.0)
            assert "brood" in throttled["message"].lower()

            # Verify mid-brood DB persistence & restore roundtrip
            flush_room_states()
            saved = RoomEvolutionState.objects.get(room=room_slug)
            saved_doc = json.loads(saved.state_json)
            assert saved_doc["goals"][0]["phase"] == "brood"
            assert len(saved_doc["goals"][0]["brood_state"]["broods"]) == len(groups)

            # Vote on each brood: pick alternating sibling (cand 1 on even broods, cand 0 on odd broods)
            expected_winner_by_slot: dict[int, str] = {}
            rejected_uuids: set[str] = set()
            for bi, grp in enumerate(groups):
                want_ci = 1 if bi % 2 == 0 else 0
                lose_ci = 1 - want_ci
                expected_winner_by_slot[grp["slot"]] = grp["candidates"][want_ci]["uuid"]
                rejected_uuids.add(grp["candidates"][lose_ci]["uuid"])
                # First cast on wrong candidate then switch (verifying switch semantics) on brood 0
                if bi == 0:
                    ws_a.send(json.dumps({
                        "type": "cast_brood_vote",
                        "goal": goal_name,
                        "generation": 0,
                        "brood_index": bi,
                        "candidate_index": lose_ci,
                    }))
                    bv_first = _recv_until(ws_a, "brood_votes_updated", timeout=3.0)
                    assert bv_first["brood_votes"][0]["counts"][lose_ci] == 1
                ws_a.send(json.dumps({
                    "type": "cast_brood_vote",
                    "goal": goal_name,
                    "generation": 0,
                    "brood_index": bi,
                    "candidate_index": want_ci,
                }))
                bv = _recv_until(ws_a, "brood_votes_updated", timeout=3.0)
                assert bv["brood_votes"][bi]["leader"] == want_ci

            # Wait for brood countdown to finalize into Generation 1
            gen1_upd = _recv_until(ws_a, "goal_updated", timeout=6.0)
            g1 = gen1_upd["goal"]
            assert g1["generation"] == 1
            assert g1["phase"] == "simulating"
            assert g1["phase_index"] == 0
            assert g1["phases"] == ["simulating", "voting", "brood"]
            assert g1["brood"] is None
            assert len(g1["genomes"]) == 6

            # Every bred slot in Gen 1 MUST be the exact sibling chosen during brood voting!
            for slot, expected_uuid in expected_winner_by_slot.items():
                assert g1["genomes"][slot]["uuid"] == expected_uuid
            gen1_uuids = {g["uuid"] for g in g1["genomes"]}
            assert gen1_uuids.isdisjoint(rejected_uuids)
            lineage_uuids = {n.get("uuid") for n in g1["lineage"]}
            assert lineage_uuids.isdisjoint(rejected_uuids)


@pytest.mark.django_db
def test_swipe_voting_ui_semantics_and_ws_undo(client, tmp_path):
    """Verify swipe-to-vote UI markers, explicit set/flip/undo JS semantics, and live WS cast_vote undo."""
    html = client.get("/").content.decode("utf-8")
    js_main = client.get("/assets/app.js").content.decode("utf-8")
    for marker in (
        'id="view-grid-btn"',
        'id="view-swipe-btn"',
        'id="swipe-stage"',
        'id="swipe-deck-wrap"',
        'id="swipe-up-btn"',
        'id="swipe-down-btn"',
        'id="swipe-undo-btn"',
        'id="swipe-skip-btn"',
        'id="swipe-inspect-btn"',
        'id="fs-swipe-like"',
        'id="fs-swipe-nope"',
    ):
        assert marker in html, f"Missing swipe marker {marker} in index.html"
    for js_marker in (
        "function setExplicitVote(",
        "function attachGridCardSwipe(",
        "function commitSwipeDeckDecision(",
        "function undoSwipeDeckDecision(",
    ):
        assert js_marker in js_main, f"Missing swipe JS marker {js_marker} in /assets/app.js"

    # Extract and execute real voting helpers from /assets/app.js in Node
    fn_start = js_main.index("function getMyVote(goal, idx) {")
    fn_end = js_main.index("function applyCardFilter(refilter) {")
    vote_start = js_main.index("function canVoteOnGoal(goal, idx, targetVal) {")
    vote_end = js_main.index("const THUMB_UP_SVG =")

    harness = tmp_path / "swipe_vote_semantics.js"
    harness.write_text(
        f"""
const WebSocket = {{ OPEN: 1 }};
const myVotes = new Map();
const sent = [];
const notices = [];
let isConnected = true;
const initialMaxVotes = 2;
const savedUsername = "alice";
const nameInput = {{ value: "alice" }};
const socket = {{ readyState: 1, send(raw) {{ sent.push(JSON.parse(raw)); }} }};
function voteKey(goalName, generation, idx) {{ return `${{goalName}}:${{generation}}:${{idx}}`; }}
function showThrottleNotice(msg) {{ notices.push(msg); }}
function updateVoteCards() {{}}
function countMyActiveVotes(goal) {{
  let cnt = 0;
  for (let i = 0; i < goal.genomes.length; i++) if (hasMyVote(goal, i)) cnt += 1;
  return cnt;
}}
{js_main[fn_start:fn_end]}
{js_main[vote_start:vote_end]}

const goal = {{
  name: "Butterfly",
  generation: 0,
  evolving: false,
  phase: "voting",
  sim_phase_enabled: false,
  max_votes_per_user: 2,
  genomes: [{{}}, {{}}, {{}}],
  votes: [
    {{ up: 0, down: 0, score: 0, up_users: [], down_users: [] }},
    {{ up: 0, down: 0, score: 0, up_users: [], down_users: [] }},
    {{ up: 0, down: 0, score: 0, up_users: [], down_users: [] }},
  ],
}};

const r1 = setExplicitVote(goal, 0, 1);   // swipe right -> +1
const r2 = setExplicitVote(goal, 0, 1);   // swipe right again -> keeps +1, no redundant WS toggle
const r3 = setExplicitVote(goal, 0, -1);  // swipe left -> flips to -1
const r4 = setExplicitVote(goal, 1, 1);   // swipe right on #2 -> +1 (now at cap 2/2)
const r5 = setExplicitVote(goal, 2, 1);   // blocked by cap 2/2
const r6 = setExplicitVote(goal, 1, -1);  // flipping already-voted #2 is allowed at cap
const r7 = setExplicitVote(goal, 1, 0);   // undo #2 -> clears vote (frees slot)
const r8 = setExplicitVote(goal, 2, 1);   // now allowed after undo!
goal.phase = "simulating";
goal.sim_phase_enabled = true;
const r9 = setExplicitVote(goal, 0, 1);   // blocked while simulating

console.log(JSON.stringify({{
  r1, r2, r3, r4, r5, r6, r7, r8, r9,
  sentVotes: sent.map((m) => [m.index, m.vote]),
  finalVotes: [getMyVote(goal, 0), getMyVote(goal, 1), getMyVote(goal, 2)],
  noticeCount: notices.length,
}}));
""",
        encoding="utf-8",
    )
    out = json.loads(subprocess.check_output(["node", str(harness)], text=True))
    assert out["r1"] == {"ok": True, "prev": 0, "changed": True}
    assert out["r2"] == {"ok": True, "prev": 1, "changed": False}
    assert out["r3"] == {"ok": True, "prev": 1, "changed": True}
    assert out["r4"] == {"ok": True, "prev": 0, "changed": True}
    assert out["r5"]["ok"] is False
    assert out["r6"] == {"ok": True, "prev": 1, "changed": True}
    assert out["r7"] == {"ok": True, "prev": -1, "changed": True}
    assert out["r8"] == {"ok": True, "prev": 0, "changed": True}
    assert out["r9"]["ok"] is False
    assert out["sentVotes"] == [[0, 1], [0, -1], [1, 1], [1, -1], [1, 0], [2, 1]]
    assert out["finalVotes"] == [-1, 0, 1]
    assert out["noticeCount"] == 2

    # Verify live Nim WS server handles explicit swipe right (+1), flip (-1), and undo (0)
    with _ws_server(seed=True, pop_size=8, max_votes=2) as port:
        seed_from_db(default_pop_size=8, default_max_votes=2)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=swiper") as ws:
            _recv_until(ws, "identity")
            _recv_until(ws, "evolution_state")

            ws.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            v1 = _recv_until(ws, "votes_updated")
            assert v1["votes"][0]["up"] == 1 and v1["votes"][0]["down"] == 0

            ws.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": -1}))
            v2 = _recv_until(ws, "votes_updated")
            assert v2["votes"][0]["up"] == 0 and v2["votes"][0]["down"] == 1

            ws.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 0}))
            v3 = _recv_until(ws, "votes_updated")
            assert v3["votes"][0]["up"] == 0 and v3["votes"][0]["down"] == 0 and v3["total_votes"] == 0


@pytest.mark.django_db
def test_individuals_panel_no_load_jerk_and_mobile_rpg_vote_popups(client, tmp_path):
    """Verify zero-jerk initial hiding of #individuals-panel and mobile RPG +1/-1 peer vote popups."""
    html = client.get("/").content.decode("utf-8")
    app_css = client.get("/assets/app.css").content.decode("utf-8")
    js_main = client.get("/assets/app.js").content.decode("utf-8")

    # 1. Initial HTML/CSS prevents individuals panel flash/layout shift before population loads
    for marker in (
        '<script id="det-boot-layout">',
        '<aside id="individuals-panel" class="card left-rail is-collapsed" hidden',
        "body.is-population-loading .left-rail,",
        'id="rpg-vote-fx-layer"',
    ):
        assert marker in html, f"Missing expected marker {marker} in index.html"
    assert "body:not(.left-rail-collapsed) main," in app_css
    for js_marker in (
        "function collectPeerVoteEvents(",
        "function spawnMobileRpgVotePop(",
    ):
        assert js_marker in js_main, f"Missing expected JS marker {js_marker} in /assets/app.js"

    # 2. Extract and run real RPG vote popup helpers from /assets/app.js in Node
    start = js_main.index("const THUMB_UP_SVG =")
    end = js_main.index("function attachGridCardSwipe(")

    harness = tmp_path / "rpg_vote_popups.js"
    harness.write_text(
        f"""
class FakeEl {{
  constructor(tag) {{
    this.tagName = tag.toUpperCase();
    this.className = "";
    this.textContent = "";
    this.innerHTML = "";
    this.children = [];
    this.parent = null;
    this.isConnected = false;
    this.style = {{ props: {{}}, setProperty(k, v) {{ this.props[k] = v; }} }};
    this.listeners = {{}};
  }}
  get childElementCount() {{ return this.children.length; }}
  get firstElementChild() {{ return this.children[0] || null; }}
  appendChild(child) {{
    child.parent = this;
    child.isConnected = true;
    this.children.push(child);
    return child;
  }}
  remove() {{
    if (this.parent) {{
      const i = this.parent.children.indexOf(this);
      if (i >= 0) this.parent.children.splice(i, 1);
    }}
    this.parent = null;
    this.isConnected = false;
  }}
  addEventListener(type, fn) {{ (this.listeners[type] ||= []).push(fn); }}
}}

const fxLayer = new FakeEl("div");
fxLayer.isConnected = true;
globalThis.window = {{
  innerWidth: 390,
  matchMedia: () => ({{ matches: true }}),
}};
globalThis.document = {{
  hidden: false,
  getElementById: (id) => (id === "rpg-vote-fx-layer" ? fxLayer : null),
  createElement: (tag) => new FakeEl(tag),
}};
let fullscreenIdx = null;
const swipeState = {{ queue: [0] }};
function isSwipeViewActive() {{ return true; }}
function colorForUser(name) {{ return `hsl(${{name.length * 40}}, 82%, 66%)`; }}

{js_main[start:end]}

// Self votes must never emit events
const selfUp = collectPeerVoteEvents({{ vote_event: {{ username: "Alice", index: 0, vote: 1, prev_vote: 0 }} }}, [], "alice");
const selfDown = collectPeerVoteEvents({{ vote_event: {{ username: "alice", index: 1, vote: -1, prev_vote: 0 }} }}, [], "alice");
// Peer unvote (0) must never emit events
const peerUnvote = collectPeerVoteEvents({{ vote_event: {{ username: "bob", index: 0, vote: 0, prev_vote: 1 }} }}, [], "alice");
// Peer +1 and -1 emit exact events
const peerUp = collectPeerVoteEvents({{ vote_event: {{ username: "bob", index: 0, vote: 1, prev_vote: 0 }} }}, [], "alice");
const peerDown = collectPeerVoteEvents({{ vote_event: {{ username: "charlie_longname", index: 2, vote: -1, prev_vote: 0 }} }}, [], "alice");

// Fallback diff (without vote_event): detects peer vote, ignores self & handle rename
const prevVotes = [
  {{ up: 1, down: 0, up_users: ["bob"], down_users: [] }},
  {{ up: 0, down: 0, up_users: [], down_users: [] }},
];
const renameOnly = collectPeerVoteEvents({{
  votes: [
    {{ up: 1, down: 0, up_users: ["bob_renamed"], down_users: [] }},
    {{ up: 0, down: 0, up_users: [], down_users: [] }},
  ],
}}, prevVotes, "alice");
const fallbackPeerDown = collectPeerVoteEvents({{
  votes: [
    {{ up: 1, down: 0, up_users: ["bob"], down_users: [] }},
    {{ up: 0, down: 1, up_users: [], down_users: ["dave"] }},
  ],
}}, prevVotes, "alice");

const goal = {{ name: "Butterfly" }};
spawnMobileRpgVotePop(peerUp[0], goal);
spawnMobileRpgVotePop(peerDown[0], goal);
const mobileClasses = fxLayer.children.map((c) => c.className);
const mobileDeltas = fxLayer.children.map((c) => c.children[1].textContent);

// Rapid burst caps DOM count to MAX_RPG_VOTE_POPS (8)
for (let i = 0; i < 12; i++) {{
  spawnMobileRpgVotePop({{ vote: i % 2 === 0 ? 1 : -1, index: i, username: `peer${{i}}` }}, goal);
}}
const cappedCount = fxLayer.childElementCount;

// Desktop viewport must not spawn any mobile RPG popups
fxLayer.children.length = 0;
globalThis.window.innerWidth = 1440;
globalThis.window.matchMedia = () => ({{ matches: false }});
spawnMobileRpgVotePop(peerUp[0], goal);
const desktopCount = fxLayer.childElementCount;

console.log(JSON.stringify({{
  selfUp,
  selfDown,
  peerUnvote,
  peerUp,
  peerDown,
  renameOnly,
  fallbackPeerDown,
  mobileClasses,
  mobileDeltas,
  cappedCount,
  desktopCount,
}}));
process.exit(0);
""",
        encoding="utf-8",
    )
    out = json.loads(subprocess.check_output(["node", str(harness)], text=True))
    assert out["selfUp"] == []
    assert out["selfDown"] == []
    assert out["peerUnvote"] == []
    assert out["peerUp"] == [{"vote": 1, "index": 0, "username": "bob"}]
    assert out["peerDown"] == [{"vote": -1, "index": 2, "username": "charlie_longname"}]
    assert out["renameOnly"] == []
    assert out["fallbackPeerDown"] == [{"vote": -1, "index": 1, "username": "dave"}]
    assert out["mobileClasses"] == [
        "rpg-vote-pop is-up is-focused-target",
        "rpg-vote-pop is-down",
    ]
    assert out["mobileDeltas"] == ["+1", "-1"]
    assert out["cappedCount"] == 8
    assert out["desktopCount"] == 0

    # 3. Live Nim WS E2E: vote_event broadcasts voter/index/vote on cast_vote and omits it on rename
    with _ws_server(seed=True, pop_size=8, max_votes=4) as port:
        seed_from_db(default_pop_size=8, default_max_votes=4)
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=alice") as ws_a,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=bob") as ws_b,
        ):
            _recv_until(ws_a, "identity")
            _recv_until(ws_a, "evolution_state")
            _recv_until(ws_b, "identity")
            _recv_until(ws_b, "evolution_state")

            ws_a.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 1}))
            ev_b1 = _recv_until(ws_b, "votes_updated")
            _recv_until(ws_a, "votes_updated")
            assert ev_b1["vote_event"] == {"username": "alice", "index": 0, "vote": 1, "prev_vote": 0}

            ws_b.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 2, "vote": -1}))
            ev_a2 = _recv_until(ws_a, "votes_updated")
            _recv_until(ws_b, "votes_updated")
            assert ev_a2["vote_event"] == {"username": "bob", "index": 2, "vote": -1, "prev_vote": 0}

            ws_a.send(json.dumps({"type": "cast_vote", "goal": "Butterfly", "generation": 0, "index": 0, "vote": 0}))
            ev_b3 = _recv_until(ws_b, "votes_updated")
            _recv_until(ws_a, "votes_updated")
            assert ev_b3["vote_event"] == {"username": "alice", "index": 0, "vote": 0, "prev_vote": 1}

            # Handle rename rebroadcasts votes_updated WITHOUT vote_event so RPG popups never misfire
            ws_b.send(json.dumps({"type": "rename", "username": "bobby"}))
            ev_a_ren = _recv_until(ws_a, "votes_updated")
            assert "vote_event" not in ev_a_ren


@pytest.mark.django_db
def test_audit_fixes_crowd_trust_config_and_lunarlander_lora_graph(monkeypatch, tmp_path):
    """Regression coverage for crowd_trust max_attestations scoring, topology sanitization, config precedence, and LunarLander LoRA graph."""
    from pathlib import Path
    from direct_evolution_together.config import reload_config
    from direct_evolution_together.crowd_trust import sanitize_topology, submit_eval_attestations
    from direct_evolution_together.environments import create_task_population, get_task_specs_payload
    from direct_evolution_together.models import ContributorTrust

    # 1. Non-finite / non-numeric topology fields are sanitized cleanly without raising 500
    clean_topo = sanitize_topology({
        "nodes": [{"id": "n0", "bias": "not-a-num"}, {"id": "n1", "bias": float("nan")}],
        "edges": [{"from": "n0", "to": "n1", "weight": float("inf")}],
    })
    assert clean_topo is not None
    assert [n["bias"] for n in clean_topo["nodes"]] == [0.0, 0.0]
    assert clean_topo["edges"][0]["weight"] == 0.0

    # 2. The max_attestations-th contributor is scored exactly once (no double reputation delta)
    monkeypatch.setenv("DET_CROWD_MAX_ATTESTATIONS", "2")
    monkeypatch.setenv("DET_CROWD_QUORUM", "2")
    reload_config()
    try:
        item = {"hash": "abc1234567890def", "summary": {"primary_value": 12.0, "badge_text": "12"}}
        submit_eval_attestations(
            room="trust_room", goal="GoalA", generation=0, results=[item], contributor_id="peer_1", active_peers=2
        )
        submit_eval_attestations(
            room="trust_room", goal="GoalA", generation=0, results=[item], contributor_id="peer_2", active_peers=2
        )
        p1 = ContributorTrust.objects.get(room="trust_room", contributor_id="peer_1")
        p2 = ContributorTrust.objects.get(room="trust_room", contributor_id="peer_2")
        assert p1.submissions == 1 and p1.agreements == 1
        assert p2.submissions == 1 and p2.agreements == 1
        assert abs(p1.reputation - p2.reputation) < 1e-6

        # 3. DET_MUJOCO_WASM_URL env var overrides DET_CONFIG_FILE (matching file < env precedence)
        cfg_file = tmp_path / "det_cfg.json"
        cfg_file.write_text(json.dumps({"mujoco_wasm_url": "https://file.example/mujoco.js"}), encoding="utf-8")
        monkeypatch.setenv("DET_CONFIG_FILE", str(cfg_file))
        monkeypatch.setenv("DET_MUJOCO_WASM_URL", "https://env.example/mujoco.js")
        assert reload_config().mujoco_wasm_url == "https://env.example/mujoco.js"
    finally:
        monkeypatch.delenv("DET_CROWD_MAX_ATTESTATIONS", raising=False)
        monkeypatch.delenv("DET_CROWD_QUORUM", raising=False)
        monkeypatch.delenv("DET_CONFIG_FILE", raising=False)
        monkeypatch.delenv("DET_MUJOCO_WASM_URL", raising=False)
        reload_config()

    # 4. LunarLander weight_only_mlp LoRA graph preserves l0, l1, and head adapter matrices in network_viz.js
    ll_genome = create_task_population("lunarlander", 1)[0]
    ll_spec = get_task_specs_payload()["lunarlander"]
    nv_path = Path(__file__).resolve().parent.parent / "direct_evolution_together" / "frontend" / "network_viz.js"
    node_out = json.loads(
        subprocess.check_output(
            [
                "node",
                "-e",
                f"""
const nv = require({json.dumps(str(nv_path))});
const g = nv.buildGraphModel({json.dumps(ll_genome)}, {json.dumps(ll_spec)});
console.log(JSON.stringify({{
  matrices: g.matrices.map((m) => m.title),
  edgeCount: g.edges.length,
}}));
""",
            ],
            text=True,
        )
    )
    assert len(node_out["matrices"]) == 3
    assert "l0" in node_out["matrices"][0]
    assert "l1" in node_out["matrices"][1]
    assert "head" in node_out["matrices"][2]
    assert node_out["edgeCount"] > 0


@pytest.mark.django_db(transaction=True)
def test_snake_js_python_parity_evolution_and_video(client, tmp_path, settings):
    """Verify faithful 4x4 Snake parity (Python vs browser JS worker), PopuLoRA evolution, API/MP4, & network_viz."""
    from pathlib import Path
    import subprocess
    from direct_evolution_together.config import get_config
    from direct_evolution_together.environments import (
        SNAKE_EVAL_SEEDS,
        SNAKE_GRID_SIZE,
        SNAKE_MAX_STEPS,
        SNAKE_OBS_DIM,
        SNAKE_POLICY_SPEC,
        create_task_population,
        evaluate_control_genome,
        evaluate_populora_genome,
        get_task_spec,
        get_task_specs_payload,
        render_snake_ascii,
        render_task_media,
        snake_heuristic,
        snake_rollout,
    )
    from direct_evolution_together.populora_engine import (
        evolve_populora_population,
        get_or_create_base_model,
    )

    # 1. Lobby & centralized defaults: Snake has pop=32, min_votes=32, max_votes=32
    lobby_specs = get_config().get_lobby_goal_specs()
    snake_entry = next((s for s in lobby_specs if s[1] == "snake"), None)
    assert snake_entry == ("Snake", "snake", 32)
    s_spec = get_task_spec("snake")
    assert s_spec.genome_kind == "populora"
    assert s_spec.continuous is False
    assert s_spec.obs_dim == SNAKE_OBS_DIM == 52
    assert s_spec.action_dim == 4
    assert s_spec.default_pop_size == 32
    assert s_spec.default_min_votes == 32
    assert s_spec.default_max_votes == 32
    assert s_spec.default_elite_frac == 0.25
    assert s_spec.max_steps == SNAKE_MAX_STEPS == 40
    assert s_spec.crowd_shard_threshold == 64

    # 2. Exact Python <-> Browser JS parity on greedy heuristic AND PopuLoRA WeightOnlyMLP + nudges
    py_heur0 = snake_rollout(snake_heuristic, seed=0, max_steps=SNAKE_MAX_STEPS)
    assert py_heur0["apples"] >= 3
    assert py_heur0["return"] > 0.0
    ascii_art = render_snake_ascii(py_heur0)
    assert f"Snake {SNAKE_GRID_SIZE}x{SNAKE_GRID_SIZE}" in ascii_art and "H" in ascii_art

    torch.manual_seed(23)
    pop = create_task_population("snake", 6)
    genome = pop[0]
    _, _, base_model_payload = get_or_create_base_model(
        SNAKE_POLICY_SPEC, base_seed=int(genome["base_seed"]), base_hash=str(genome["base_hash"])
    )
    py_ro0 = snake_rollout(genome, seed=0)
    py_ro_apple = snake_rollout(genome, seed=1, nudge="apple")
    py_ro_left = snake_rollout(genome, seed=2, nudge="left")
    py_ev = evaluate_control_genome("snake", genome, seeds=SNAKE_EVAL_SEEDS)
    py_pop_ev = evaluate_populora_genome("snake", genome, seeds=SNAKE_EVAL_SEEDS)
    assert abs(py_pop_ev["summary"]["return"] - py_ev["return"]) < 1e-6
    assert py_pop_ev["summary"]["mean_apples"] == py_ev["mean_apples"]

    repo_root = Path(__file__).resolve().parent.parent
    sr_path = str(repo_root / "direct_evolution_together/frontend/snake_renderer.js")
    worker_path = str(repo_root / "direct_evolution_together/frontend/sim_worker.js")
    nv_path = str(repo_root / "direct_evolution_together/frontend/network_viz.js")
    js_script = (
        "const fs = require('fs');\n"
        "const vm = require('vm');\n"
        f"const sr = require({json.dumps(sr_path)});\n"
        f"const nv = require({json.dumps(nv_path)});\n"
        f"const workerSrc = fs.readFileSync({json.dumps(worker_path)}, 'utf8');\n"
        "const sandbox = {\n"
        "  console, Math, Float32Array, Float64Array, Int32Array, Uint8Array, Uint32Array, Map, Set, Array, Object, Number, String, Boolean, JSON, Error, Promise, URL,\n"
        "  atob: (s) => Buffer.from(s, 'base64').toString('binary'),\n"
        "  importScripts: () => {},\n"
        "  self: { location: { href: 'http://localhost/' }, addEventListener: () => {}, postMessage: () => {}, DetSnakeRenderer: sr },\n"
        "};\n"
        "vm.createContext(sandbox);\n"
        "vm.runInContext(workerSrc, sandbox);\n"
        "sandbox.snakeRendererLoaded = true;\n"
        f"const g = {json.dumps(genome)};\n"
        f"const bm = {json.dumps(base_model_payload)};\n"
        f"const sSpec = {json.dumps(get_task_specs_payload()['snake'])};\n"
        "(async () => {\n"
        "  const heur0 = sr.snakeRolloutSim(sr.snakeHeuristic, { seed: 0, maxSteps: 40 });\n"
        "  const ro0 = await sandbox.snakeRollout(g, 0, null, null, true, true, bm);\n"
        "  const roApple = await sandbox.snakeRollout(g, 1, null, 'apple', false, true, bm);\n"
        "  const roLeft = await sandbox.snakeRollout(g, 2, null, 'left', false, true, bm);\n"
        "  const ev = await sandbox.evaluateSnake(g, [0, 1, 2, 3], bm);\n"
        "  const graph = nv.buildGraphModel(g, sSpec);\n"
        "  console.log(JSON.stringify({\n"
        "    heur0: { steps: heur0.steps, apples: heur0.apples, ret: heur0.return, outcome: heur0.outcome, frames: heur0.frames },\n"
        "    ro0: { steps: ro0.steps, apples: ro0.apples, ret: ro0.return, outcome: ro0.outcome, frames: ro0.frames, actSteps: ro0.stepActivations.length },\n"
        "    roApple: { steps: roApple.steps, apples: roApple.apples, ret: roApple.return, outcome: roApple.outcome, frames: roApple.frames },\n"
        "    roLeft: { steps: roLeft.steps, apples: roLeft.apples, ret: roLeft.return, outcome: roLeft.outcome },\n"
        "    ev: ev.summary,\n"
        "    graphMats: graph.matrices.map((m) => m.title),\n"
        "  }));\n"
        "})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    js_out = json.loads(subprocess.check_output(["node", "-e", js_script], text=True))
    assert js_out["heur0"]["steps"] == py_heur0["steps"]
    assert js_out["heur0"]["apples"] == py_heur0["apples"]
    assert js_out["heur0"]["ret"] == py_heur0["return"]
    assert js_out["heur0"]["frames"] == py_heur0["frames"]

    assert js_out["ro0"]["steps"] == py_ro0["steps"]
    assert js_out["ro0"]["apples"] == py_ro0["apples"]
    assert js_out["ro0"]["ret"] == py_ro0["return"]
    assert js_out["ro0"]["outcome"] == py_ro0["outcome"]
    assert js_out["ro0"]["frames"] == py_ro0["frames"]
    assert js_out["ro0"]["actSteps"] == py_ro0["steps"]

    assert js_out["roApple"]["steps"] == py_ro_apple["steps"]
    assert js_out["roApple"]["ret"] == py_ro_apple["return"]
    assert js_out["roApple"]["frames"] == py_ro_apple["frames"]
    assert js_out["roLeft"]["steps"] == py_ro_left["steps"]
    assert js_out["roLeft"]["ret"] == py_ro_left["return"]
    assert js_out["ev"]["return"] == py_ev["return"]
    assert js_out["ev"]["mean_apples"] == py_ev["mean_apples"]
    assert len(js_out["graphMats"]) == 3

    # 3. PopuLoRA evolution with crowd evals + human votes + AURORA DNS runs cleanly
    eval_map = {}
    for g_item in pop:
        ev_item = evaluate_populora_genome("snake", g_item, seeds=SNAKE_EVAL_SEEDS, include_replay=False)
        eval_map[str(g_item["hash"])] = ev_item
    next_pop, _top = evolve_populora_population(
        room="test-snake-evo",
        goal="Snake",
        task_id="snake",
        generation=0,
        policy_spec=SNAKE_POLICY_SPEC,
        genome_dicts=pop,
        scores=[2, 1, 0, -1, 0, 1],
        up_counts=[2, 1, 0, 0, 0, 1],
        eval_by_hash=eval_map,
        pop_size=6,
        elite_frac=0.25,
        max_horizon=SNAKE_MAX_STEPS,
    )
    assert len(next_pop) == 6
    assert all(g["kind"] == "populora" and g["task"] == "snake" for g in next_pop)

    # 4. Server rollout API, batch eval API, base model API, lazy MP4 render, asset & HTML exposure
    sr_resp = client.get("/assets/snake_renderer.js")
    assert sr_resp.status_code == 200 and b"DetSnakeRenderer" in sr_resp.content

    bm_resp = client.get("/api/sim/base-model/?task=snake")
    assert bm_resp.status_code == 200
    bm_json = bm_resp.json()
    assert bm_json["ok"] is True and bm_json["obs_dim"] == 52 and bm_json["action_dist"] == "categorical"

    ro_resp = client.post(
        "/api/sim/rollout/",
        data=json.dumps({"task": "snake", "genome": genome, "seed": 1, "nudge": "apple"}),
        content_type="application/json",
    )
    assert ro_resp.status_code == 200
    assert ro_resp.json()["rollout"]["frames"] == py_ro_apple["frames"]

    ev_resp = client.post(
        "/api/sim/eval-batch/",
        data=json.dumps({"task": "snake", "genomes": [genome], "seeds": [0, 1, 2, 3]}),
        content_type="application/json",
    )
    assert ev_resp.status_code == 200
    assert ev_resp.json()["items"][0]["summary"]["return"] == py_ev["return"]

    media_root = tmp_path / "media"
    settings.MEDIA_ROOT = media_root
    media = render_task_media("snake", genome, seed=0, media_root=media_root)
    assert (media_root / media["mp4_rel"]).stat().st_size > 1000
    assert (media_root / media["png_rel"]).stat().st_size > 500

    html = client.get("/").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")
    assert "snake_renderer.js" in app_js
    assert "Snake (4" in html
    assert "snakeSharedSeedEnabled" in app_js

    # 5. Per-generation rotating seeds + shared_seed=True vs shared_seed=False (Python <-> JS parity)
    from direct_evolution_together.environments import (
        snake_effective_seeds_for_genome,
        snake_eval_seeds_for_generation,
        snake_individual_seed_offset,
        snake_shared_seed_enabled,
    )

    assert snake_eval_seeds_for_generation(0) == (0, 1, 2, 3)
    assert snake_eval_seeds_for_generation(1) == (4, 5, 6, 7)
    assert snake_eval_seeds_for_generation(2) == (8, 9, 10, 11)
    assert snake_shared_seed_enabled(None) is True
    assert snake_shared_seed_enabled({"shared_seed": True}) is True
    assert snake_shared_seed_enabled({"shared_seed": False}) is False

    g_a, g_b = pop[0], pop[1]
    assert g_a["uuid"] != g_b["uuid"]
    # shared_seed=True: both share generation seeds
    assert snake_effective_seeds_for_genome((4, 5, 6, 7), g_a, {"shared_seed": True}) == (4, 5, 6, 7)
    assert snake_effective_seeds_for_genome((4, 5, 6, 7), g_b, {"shared_seed": True}) == (4, 5, 6, 7)
    # shared_seed=False: each gets its own distinct deterministic seeds in the same gen AND rotates across gens
    seeds_a_g0 = snake_effective_seeds_for_genome((0, 1, 2, 3), g_a, {"shared_seed": False})
    seeds_b_g0 = snake_effective_seeds_for_genome((0, 1, 2, 3), g_b, {"shared_seed": False})
    seeds_a_g1 = snake_effective_seeds_for_genome((4, 5, 6, 7), g_a, {"shared_seed": False})
    assert seeds_a_g0 != seeds_b_g0
    assert seeds_a_g1 == tuple(s + 4 for s in seeds_a_g0)
    # respect_shared_seed=False (e.g. held-out test) keeps pinned seeds intact
    assert snake_effective_seeds_for_genome((100, 101), g_a, {"shared_seed": False}, respect_shared_seed=False) == (100, 101)

    # Verify JS DetSnakeRenderer computes identical per-individual offsets & effective seeds
    js_seed_script = f"""
    const sr = require({json.dumps(sr_path)});
    const gA = {json.dumps({'uuid': g_a['uuid'], 'id': g_a['id']})};
    const gB = {json.dumps({'uuid': g_b['uuid'], 'id': g_b['id']})};
    console.log(JSON.stringify({{
      gen1: sr.snakeEvalSeedsForGeneration(1),
      offA: sr.snakeIndividualSeedOffset(gA),
      offB: sr.snakeIndividualSeedOffset(gB),
      sharedA: sr.snakeEvalSeedsForGenome([4,5,6,7], gA, {{ shared_seed: true }}),
      indivA0: sr.snakeEvalSeedsForGenome([0,1,2,3], gA, {{ shared_seed: false }}),
      indivB0: sr.snakeEvalSeedsForGenome([0,1,2,3], gB, {{ shared_seed: false }}),
      indivA1: sr.snakeEvalSeedsForGenome([4,5,6,7], gA, {{ shared_seed: false }}),
      pinnedA: sr.snakeEvalSeedsForGenome([100,101], gA, {{ shared_seed: false }}, false),
    }}));
    """
    js_seeds_out = json.loads(subprocess.check_output(["node", "-e", js_seed_script], text=True))
    assert js_seeds_out["gen1"] == [4, 5, 6, 7]
    assert js_seeds_out["offA"] == snake_individual_seed_offset(g_a)
    assert js_seeds_out["offB"] == snake_individual_seed_offset(g_b)
    assert js_seeds_out["sharedA"] == [4, 5, 6, 7]
    assert tuple(js_seeds_out["indivA0"]) == seeds_a_g0
    assert tuple(js_seeds_out["indivB0"]) == seeds_b_g0
    assert tuple(js_seeds_out["indivA1"]) == seeds_a_g1
    assert js_seeds_out["pinnedA"] == [100, 101]

    # Server eval-batch honors shared_seed=False per individual
    ev_indiv_resp = client.post(
        "/api/sim/eval-batch/",
        data=json.dumps({
            "task": "snake",
            "genomes": [g_a, g_b],
            "seeds": [4, 5, 6, 7],
            "env_params": {"shared_seed": False},
        }),
        content_type="application/json",
    )
    assert ev_indiv_resp.status_code == 200
    ev_indiv_items = ev_indiv_resp.json()["items"]
    assert tuple(ev_indiv_items[0]["summary"]["seeds"]) == seeds_a_g1
    assert tuple(ev_indiv_items[1]["summary"]["seeds"]) == snake_effective_seeds_for_genome((4, 5, 6, 7), g_b, {"shared_seed": False})

    # Private Snake room persists env_params.shared_seed=False cleanly
    priv_indiv = client.post(
        "/api/rooms/",
        data=json.dumps({
            "name": "Snake Per-Indiv Seeds",
            "task": "snake",
            "env_params": {"shared_seed": False},
        }),
        content_type="application/json",
    )
    assert priv_indiv.status_code == 200
    assert priv_indiv.json()["env_params"]["shared_seed"] is False


@pytest.mark.django_db(transaction=True)
def test_snake_room_32_pop_32_votes_per_user_and_32_required_e2e(client, settings):
    """Verify production-like settings (MUMMY_POP_SIZE=30, MUMMY_MIN_VOTES=20, MUMMY_MAX_VOTES=20)
    still give Snake rooms population=32, max_votes_per_user=32, min_votes=32, and let one user cast all 32 votes."""
    from direct_evolution_together.models import RoomEvolutionState

    # Mirror production .env defaults: MUMMY_POP_SIZE=30, MUMMY_MIN_VOTES=20, MUMMY_MAX_VOTES=20
    settings.POPULATION_SIZE = 30
    settings.POPULATION_SIZE_OVERRIDE = False
    settings.MIN_VOTES = 20
    settings.MIN_VOTES_EXPLICIT = True
    settings.MIN_VOTES_OVERRIDE = False
    settings.MAX_VOTES_PER_USER = 20

    # 1. Existing legacy lobby state with max_votes_per_user=20 gets Snake seeded with 32/32/32
    legacy_lobby = json.dumps({
        "default_params": {
            "max_votes_per_user": 20,
            "min_votes": 20,
            "mut_sigma": 0.35,
            "elite_frac": 0.10,
            "crossover_rate": 0.75,
            "brood_size": 1,
        },
        "goals": [
            {
                "name": "Butterfly",
                "task": "image",
                "generation": 0,
                "genomes": [],
                "lineage": [],
                "params": {"max_votes_per_user": 20, "min_votes": 0},
            }
        ],
    })
    updated_lobby_json, lobby_changed = ws_bridge._ensure_lobby_default_goals(
        legacy_lobby, default_pop_size=None, default_max_votes=20
    )
    assert lobby_changed is True
    lobby_doc = json.loads(updated_lobby_json)
    snake_lobby = next(g for g in lobby_doc["goals"] if g["name"] == "Snake")
    assert snake_lobby["task"] == "snake"
    assert len(snake_lobby["genomes"]) == 32
    assert snake_lobby["params"]["min_votes"] == 32
    assert snake_lobby["params"]["max_votes_per_user"] == 32

    # 2. Private Snake room via /api/rooms/ defaults to 32/32/32 AND accepts explicit 32/32/32
    with _ws_server(
        seed=True,
        pop_size=30,
        pop_size_override=False,
        min_votes=20,
        min_votes_override=False,
        countdown_ms=150,
        max_votes=20,
    ) as port:
        settings.WS_PORT = port

        # Default private Snake room (omitting pop/min_votes/max_votes_per_user)
        def_resp = client.post(
            "/api/rooms/",
            data=json.dumps({"name": "Snake Defaults", "task": "snake"}),
            content_type="application/json",
        )
        assert def_resp.status_code == 200
        def_slug = def_resp.json()["slug"]
        assert def_resp.json()["population_size"] == 32
        def_state = json.loads(RoomEvolutionState.objects.get(room=def_slug).state_json)
        assert len(def_state["goals"][0]["genomes"]) == 32
        assert def_state["goals"][0]["params"]["min_votes"] == 32
        assert def_state["goals"][0]["params"]["max_votes_per_user"] == 32

        # Explicit 32-pop / 32-max-votes / 32-required Snake room
        room_resp = client.post(
            "/api/rooms/",
            data=json.dumps({
                "name": "Snake 32 Arena",
                "task": "snake",
                "population_size": 32,
                "min_votes": 32,
                "max_votes_per_user": 32,
            }),
            content_type="application/json",
        )
        assert room_resp.status_code == 200
        rdata = room_resp.json()
        slug = rdata["slug"]
        goal_name = rdata["goal"]
        assert rdata["population_size"] == 32

        persisted = json.loads(RoomEvolutionState.objects.get(room=slug).state_json)
        genomes = persisted["goals"][0]["genomes"]
        assert len(genomes) == 32
        crowd_items = [
            {
                "hash": g["hash"],
                "summary": {
                    "primary_value": float(i) * 0.25,
                    "return": float(i) * 0.25,
                    "mean_apples": round(float(i) * 0.25, 1),
                    "badge_text": f"+{i * 0.25:.1f} · {i * 0.25:.1f}a",
                    "primary_display": f"+{i * 0.25:.1f} ({i * 0.25:.1f} apples)",
                    "tier": "mid" if i >= 16 else "",
                },
                "traj_sample": [[0.0, 0.0, 1.0, 1.0, 0.25, 0.25, 0.125, 0.3333]],
            }
            for i, g in enumerate(genomes)
        ]

        # 3. Single WebSocket user joins, submits crowd sims, then casts all 32 votes (0 throttles, countdown on #32)
        uri = f"ws://127.0.0.1:{port}/ws/chat/{slug}/?username=alice"
        with connect(uri, max_size=8 * 1024 * 1024) as ws:
            init_state = _recv_until(ws, "evolution_state")
            g0 = next(g for g in init_state["goals"] if g["name"] == goal_name)
            assert g0["task"] == "snake"
            assert len(g0["genomes"]) == 32
            assert g0["min_votes"] == 32
            assert g0["max_votes_per_user"] == 32
            assert g0["phase"] == "simulating"

            # Solo connected peer completes all 32 simulations -> transitions phase to voting
            res_post = client.post(
                f"/api/rooms/{slug}/crowd/results/",
                data=json.dumps({
                    "goal": goal_name,
                    "generation": 0,
                    "peer_id": "snake_peer_1",
                    "results": crowd_items,
                }),
                content_type="application/json",
            )
            assert res_post.status_code == 200
            assert res_post.json()["completed_count"] == 32
            assert res_post.json()["phase"] == "voting"

            phase_msg = _recv_until(ws, "votes_updated")
            assert phase_msg["phase"] == "voting"
            assert phase_msg["min_votes"] == 32
            assert phase_msg["max_votes_per_user"] == 32

            # Cast 31 votes: must NOT trigger countdown and must NOT throttle
            last_vu = None
            for idx in range(31):
                ws.send(json.dumps({
                    "type": "cast_vote",
                    "goal": goal_name,
                    "index": idx,
                    "vote": 1 if idx % 2 == 0 else -1,
                    "generation": 0,
                }))
                msg = _decode_ws_message(ws.recv(timeout=5.0))
                assert msg["type"] != "vote_throttled", f"Unexpected throttle on vote {idx + 1}: {msg}"
                if msg["type"] == "votes_updated":
                    last_vu = msg
                else:
                    last_vu = _recv_until(ws, "votes_updated")
            assert last_vu is not None
            assert last_vu["total_votes"] == 31
            assert last_vu["min_votes"] == 32
            assert last_vu["max_votes_per_user"] == 32
            assert last_vu["countdown_ms"] == 0

            # Cast 32nd vote: reaches 32/32 and triggers countdown -> evolves to Gen 1
            ws.send(json.dumps({
                "type": "cast_vote",
                "goal": goal_name,
                "index": 31,
                "vote": 1,
                "generation": 0,
            }))
            vu32 = _recv_until(ws, "votes_updated")
            assert vu32["total_votes"] == 32
            assert vu32["min_votes"] == 32
            assert vu32["max_votes_per_user"] == 32
            assert vu32["countdown_ms"] > 0

            evolved_msg = _recv_until(ws, "goal_updated", timeout=15.0)
            evolved = evolved_msg["goal"]
            assert evolved["name"] == goal_name
            assert evolved["generation"] == 1
            assert len(evolved["genomes"]) == 32
            assert evolved["min_votes"] == 32
            assert evolved["max_votes_per_user"] == 32


@pytest.mark.django_db
def test_focus_mturk_mode_queue_balancing_and_completion(client, tmp_path):
    """Verify Focus / MTurk auto-swipe UI markers, balanced least-voted queue ordering, and deterministic completion codes."""
    html = client.get("/").content.decode("utf-8")
    app_css = client.get("/assets/app.css").content.decode("utf-8")
    app_js = client.get("/assets/app.js").content.decode("utf-8")

    for marker in (
        'id="view-focus-btn"',
        'id="focus-mode-bar"',
        'id="focus-exit-btn"',
        'id="focus-copy-link-btn"',
        'id="focus-top-progress"',
        'id="focus-gen-toast"',
        'id="mobile-bottom-nav"',
        'id="mobile-meta-toggle"',
    ):
        assert marker in html, f"Missing Focus/Mobile marker {marker} in index.html"

    for css_marker in (
        "body.is-focus-mode",
        "body.is-focus-mode.is-mturk-locked",
        ".focus-wait-card",
        ".focus-complete-card",
        ".mobile-bottom-nav",
    ):
        assert css_marker in app_css, f"Missing CSS marker {css_marker} in app.css"

    # Extract real computeFocusCompletionCode + buildSwipeQueueIndices from app.js and verify unbiased queue balancing
    code_start = app_js.index("function computeFocusCompletionCode(")
    code_end = app_js.index("function showFocusGenToast(")
    q_start = app_js.index("function buildSwipeQueueIndices(")
    q_end = app_js.index("function syncSwipeQueue(")

    harness = tmp_path / "focus_mode_check.js"
    harness.write_text(
        f"""
const assert = require("assert");
const roomName = "study-room";
const activeGoalName = "Butterfly";
const savedUsername = "A1MTURK99";
let focusMode = true;
let gridFilter = "all";
const myVoted = new Set([1]);
const hiddenSet = new Set([4]);
function goalTaskId(g) {{ return g.task || "image"; }}
function isGoalSharded() {{ return false; }}
function isControlGoal() {{ return false; }}
function getTaskSpec() {{ return {{}}; }}
function isIndividualHidden(_g, i) {{ return hiddenSet.has(i); }}
function hasMyVote(_g, i) {{ return myVoted.has(i); }}
function getGoalOrderedIndices(g) {{ return g.genomes.map((_, i) => i); }}

{app_js[code_start:code_end]}
{app_js[q_start:q_end]}

const goal = {{
  name: "Butterfly",
  task: "image",
  generation: 0,
  genomes: [{{}}, {{}}, {{}}, {{}}, {{}}, {{}}],
  votes: [
    {{ up: 5, down: 2 }}, // idx 0: 7 votes
    {{ up: 0, down: 0 }}, // idx 1: already voted by me -> excluded
    {{ up: 0, down: 0 }}, // idx 2: 0 votes (tier 0)
    {{ up: 1, down: 0 }}, // idx 3: 1 vote (tier 1)
    {{ up: 0, down: 0 }}, // idx 4: hidden -> excluded
    {{ up: 0, down: 0 }}, // idx 5: 0 votes (tier 0)
  ],
}};

const q = buildSwipeQueueIndices(goal, false);
assert.strictEqual(q.length, 4, "Should include only unvoted, non-hidden candidates");
assert.ok(!q.includes(1), "Must exclude already-voted index 1");
assert.ok(!q.includes(4), "Must exclude hidden index 4");
assert.deepStrictEqual(q.slice(0, 2).sort((a, b) => a - b), [2, 5], "Least-voted (0-vote) candidates must come first");
assert.strictEqual(q[2], 3, "1-vote candidate must precede 7-vote candidate");
assert.strictEqual(q[3], 0, "Most-voted candidate must come last");

const c1 = computeFocusCompletionCode(20);
const c2 = computeFocusCompletionCode(20);
const c3 = computeFocusCompletionCode(21);
assert.strictEqual(c1, c2, "Completion code must be deterministic");
assert.notStrictEqual(c1, c3, "Different vote counts must produce distinct codes");
assert.ok(/^DET-[0-9A-F]{{6}}-20$/.test(c1), "Unexpected code format: " + c1);
console.log(JSON.stringify({{ queue: q, code: c1 }}));
""",
        encoding="utf-8",
    )
    out = json.loads(subprocess.check_output(["node", str(harness)], text=True))
    assert out["queue"][-1] == 0 and out["code"].endswith("-20")


@pytest.mark.django_db
def test_asgi_adapter_normalizes_cookies_lifespan_and_h11_compatibility():
    """Verify asgi.application supports ASGI lifespan, strips Set-Cookie leading whitespace for strict h11,
    preserves X-Forwarded-Prefix, and closes Django WSGI responses cleanly."""
    import asyncio
    import h11
    from direct_evolution_together.asgi import application

    async def _run():
        # 1. Verify clean ASGI lifespan startup/shutdown
        lifespan_msgs = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])
        lifespan_sent: list[dict] = []

        async def ls_recv():
            return next(lifespan_msgs)

        async def ls_send(ev):
            lifespan_sent.append(ev)

        await application({"type": "lifespan"}, ls_recv, ls_send)
        assert [m["type"] for m in lifespan_sent] == [
            "lifespan.startup.complete",
            "lifespan.shutdown.complete",
        ]

        # 2. Verify GET / with cookies passes strict h11.Response header validation & X-Forwarded-Prefix
        sent: list[dict] = []
        req_sent = False

        async def http_recv():
            nonlocal req_sent
            if not req_sent:
                req_sent = True
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.disconnect"}

        async def http_send(ev):
            sent.append(ev)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "https",
            "path": "/",
            "root_path": "",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1"),
                (b"x-forwarded-prefix", b"/direct-evolution-together"),
            ],
            "client": ("127.0.0.1", 54321),
            "server": ("127.0.0.1", 8000),
        }
        await application(scope, http_recv, http_send)
        start = next(m for m in sent if m["type"] == "http.response.start")
        assert start["status"] == 200
        # Strict h11 validation (this previously crashed with LocalProtocolError on leading space in Set-Cookie!)
        h11_resp = h11.Response(status_code=start["status"], headers=start["headers"])
        set_cookies = [v for k, v in h11_resp.headers if k == b"set-cookie"]
        assert len(set_cookies) >= 1
        assert all(not v.startswith(b" ") for v in set_cookies)
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        assert b"/direct-evolution-together/assets/app.js" in body

    asyncio.run(_run())


def test_archipelago_same_gen_lineage_weights_and_cppn_webgl_guards(tmp_path):
    """Regression test for unrendered Butterfly individuals (e.g. d418a2ce after archipelago split):
    1. Nim compute_lean_lineage must seed active ancestry from live genome IDs and only strip weights
       from nodes present in live genomes — never from non-live same-gen nodes/ancestors.
    2. lineage_all must retain full weights for sibling-island same-gen nodes such as d418a2ce.
    3. Frontend cppn_core.js must clamp tanh/exp inputs in WebGL2 GLSL to avoid GPU NaN pixels on
       high-generation evolved CPPNs (|z| > 44.36), and app.js computeActiveLineageIds + hydration
       fallbacks must handle non-live same-gen nodes cleanly.
    """
    from pathlib import Path
    import re
    import subprocess
    from direct_evolution_together.cppn import create_random_population

    pkg_dir = Path(__file__).resolve().parent.parent / "direct_evolution_together"
    base_pop = create_random_population(5)

    def _mk(slot: int, gid: int, uuid_str: str, gen: int, parents: list[int], op: str = "elite") -> dict:
        g = dict(base_pop[slot])
        g["id"] = gid
        g["uuid"] = uuid_str
        g["gen"] = gen
        g["parents"] = parents
        g["op"] = op
        return g

    anc_428 = _mk(0, 12901, "aa001290", 428, [], "elite")
    d418_sib = _mk(1, 12931, "d418a2ce", 429, [12901], "elite")       # Non-live sibling-island node at gen=429
    same_gen_anc = _mk(2, 12999, "bb001299", 429, [12901], "mutate")  # Non-live same-gen ancestor of a live node
    live_a = _mk(3, 12932, "50f6a769", 429, [12901], "elite")
    live_b = _mk(4, 13322, "c3dfde90", 429, [12999], "mutate")

    state_doc = {
        "goals": [
            {
                "name": "Butterfly",
                "task": "image",
                "generation": 429,
                "phase": "voting",
                "genomes": [live_a, live_b],
                "lineage": [anc_428, d418_sib, same_gen_anc, live_a, live_b],
                "params": {"population_size": 2},
            }
        ]
    }

    with _ws_server(seed=False, pop_size=2) as port:
        mummy_ws.restore_room_state("p-archlin", json.dumps(state_doc))
        with connect(f"ws://127.0.0.1:{port}/ws/chat/p-archlin/?username=lincheck") as ws:
            evo = _recv_until(ws, "evolution_state")
            goal = next(g for g in evo["goals"] if g["name"] == "Butterfly")
            lean_by_id = {n["id"]: n for n in goal["lineage"]}

            # Active lean lineage seeds from live IDs: keeps live + their ancestors, excludes sibling d418a2ce
            assert set(lean_by_id) == {12932, 13322, 12999, 12901}
            assert 12931 not in lean_by_id
            # Live nodes strip weights (restored client-side via mergeLiveLineage from goal.genomes)
            assert "weights" not in lean_by_id[12932]
            assert "weights" not in lean_by_id[13322]
            # Non-live same-gen ancestor AND older ancestor MUST preserve full CPPN weights
            assert isinstance(lean_by_id[12999].get("weights"), list) and len(lean_by_id[12999]["weights"]) == 372
            assert isinstance(lean_by_id[12901].get("weights"), list) and len(lean_by_id[12901]["weights"]) == 372

            # Full lineage view (`lineage_all`) retains d418a2ce with complete weights
            ws.send(json.dumps({"type": "lineage_all", "goal": "Butterfly"}))
            full_msg = _recv_until(ws, "lineage_all")
            full_by_uuid = {n.get("uuid"): n for n in full_msg["lineage"]}
            assert "d418a2ce" in full_by_uuid
            assert isinstance(full_by_uuid["d418a2ce"].get("weights"), list)
            assert len(full_by_uuid["d418a2ce"]["weights"]) == 372

    # Verify WebGL2 shader safety guards in frontend/cppn_core.js
    cppn_js = (pkg_dir / "frontend" / "cppn_core.js").read_text(encoding="utf-8")
    assert "float safeTanh(float z)" in cppn_js
    assert "tanh(clamp(z, -15.0, 15.0))" in cppn_js
    assert "exp(-min(z * z, 80.0))" in cppn_js
    assert "gl.disable(gl.SCISSOR_TEST)" in cppn_js

    # Verify frontend/app.js active-lineage seeding and missing-weight hydration fallbacks
    app_js = (pkg_dir / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "function computeActiveLineageIds(nodes, currentGen, liveGenomes = null)" in app_js
    assert "const isLiveNode = liveIdToIdx.size > 0 ? liveIdToIdx.has(node.id)" in app_js
    assert "ensureGenomeObjectHydrated(node, goal)" in app_js
    assert "ensureGenomeObjectHydrated(node, nodeGoal)" in app_js

    m = re.search(
        r"function computeActiveLineageIds\(nodes, currentGen, liveGenomes = null\) \{[\s\S]*?\n      \}",
        app_js,
    )
    assert m is not None
    harness = tmp_path / "lineage_active_harness.mjs"
    harness.write_text(
        f"""
import assert from "node:assert";
{m.group(0)}
const nodes = [
  {{ id: 12901, gen: 428, parents: [] }},
  {{ id: 12931, gen: 429, parents: [12901] }}, // d418a2ce sibling-island non-live
  {{ id: 12999, gen: 429, parents: [12901] }}, // same-gen non-live parent
  {{ id: 12932, gen: 429, parents: [12901] }}, // live
  {{ id: 13322, gen: 429, parents: [12999] }}, // live
];
const active = Array.from(computeActiveLineageIds(nodes, 429, [{{ id: 12932 }}, {{ id: 13322 }}])).sort((a, b) => a - b);
assert.deepStrictEqual(active, [12901, 12932, 12999, 13322]);
const fallback = Array.from(computeActiveLineageIds(nodes, 429, null)).sort((a, b) => a - b);
assert.deepStrictEqual(fallback, [12901, 12931, 12932, 12999, 13322]);
console.log("OK");
""",
        encoding="utf-8",
    )
    assert subprocess.check_output(["node", str(harness)], text=True).strip() == "OK"


@pytest.mark.django_db(transaction=True)
def test_mobile_swipe_focus_snake_sim_phase_progression_and_quorum(client, settings, tmp_path):
    """Regression test for mobile Swipe/Focus Snake simulation freeze:
    1) Goal-scoped peer count ignores lazy peers on other tabs (e.g. Butterfly) so solo Snake peer has quorum=1.
    2) When a co-peer on Snake disconnects mid-simulation, uncontested pending evals promote on reconcile (disputed stay disputed)
       and advance phase from simulating -> voting.
    3) Frontend hydrateCrowdControlGoal runs & posts all genomes even with cardRefs=[] (Swipe/Focus mode),
       and handleActiveGoalPhaseSync dismisses the Focus wait card on simulating -> voting transitions.
    4) sim_worker.js awaits ensureSnakeRenderer() and app.js does not fetch mujoco.wasm for non-WASM tasks.
    """
    from pathlib import Path
    import time
    import urllib.request
    from direct_evolution_together.crowd_trust import reconcile_pending_evals_for_quorum, submit_eval_attestations
    from direct_evolution_together.models import ExternalEvalResult

    pkg_dir = Path(ws_bridge.__file__).resolve().parent
    sim_worker_js = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    app_js = (pkg_dir / "frontend" / "app.js").read_text(encoding="utf-8")

    # 1. Verify worker & WASM gating fixes
    assert "async function evaluateSnake(" in sim_worker_js
    ev_snake_start = sim_worker_js.index("async function evaluateSnake(")
    assert "await ensureSnakeRenderer();" in sim_worker_js[ev_snake_start : ev_snake_start + 220]
    assert "const sharedMod = (warmMujoco && mujocoWasmUrl)" in app_js

    # 2. Verify real Node execution of hydrateCrowdControlGoal (cardRefs=[]) & handleActiveGoalPhaseSync
    h_start = app_js.index("let crowdHydrateToken = 0;")
    h_end = app_js.index("function sortControlCardRefs(")
    p_start = app_js.index("function shouldShowFocusWaitCard(")
    p_end = app_js.index("function renderSwipeDeck(")

    harness = tmp_path / "swipe_sim_phase_harness.mjs"
    harness.write_text(
        f"""
import assert from "node:assert";
let activeGoalName = "Snake";
let activeGoalRenderToken = 1;
let focusMode = true;
let viewMode = "swipe";
const initialMaxVotes = 32;
const crowdConfig = {{ enabled: true, quorum: 1, spot_check_rate: 0.15, shard_shuffle: false }};
const crowdContributorState = {{ reputation: 0.8, quarantined: false }};
const crowdSubmittedKeys = new Set();
const simResultCache = new Map();
const crowdEvalCache = new Map();
const swipeState = {{ queue: [0, 1, 2, 3], dragging: false }};
const goalsByName = new Map();
const DetClientAssets = {{ isLoaded: () => false }};
const window = {{ innerHeight: 844 }};
const document = {{ documentElement: {{ clientHeight: 844 }} }};
let fullscreenIdx = null;
let fullscreenNode = null;
let activeHoverAnim = null;

function goalTaskId(g) {{ return g.task || "snake"; }}
function getGoalIslandId(g) {{ return Number(g?.island_id || 0); }}
function islandScopePrefix(gn, gen, iid = 0) {{ return `${{gn}}:${{iid}}:${{gen}}:`; }}
function goalEvalSeeds(_t, g) {{ return [g.generation * 4, g.generation * 4 + 1, g.generation * 4 + 2, g.generation * 4 + 3]; }}
function evalTaskCacheKey(t, _ep, seeds) {{ return `${{t}}@${{(seeds || []).join(",")}}`; }}
function isGoalSharded() {{ return false; }}
function isSceneTask() {{ return false; }}
function isWindowedGrid() {{ return false; }}
function isSwipeViewActive() {{ return true; }}
function clearGridCardObserver() {{}}
function hasGenomePayload(g) {{ return Boolean(g && g.adapters); }}
function getIndividualUuid(g) {{ return g?.uuid || ""; }}
function getKnownGenomeSha(g) {{ return g?.hash || ""; }}
async function ensureGenomeSha256(g) {{ return g?.hash || ""; }}
async function hydrateControlEvalsFromDb() {{}}
async function fetchCrowdRoomEvals() {{ return []; }}
function getCachedControlEntry(t, g, ep, seeds) {{ return simResultCache.get(`${{evalTaskCacheKey(t, ep, seeds)}}:${{g.hash}}`) || null; }}
function getCrowdTrustEntry(gn, gen, g) {{ return crowdEvalCache.get(`${{islandScopePrefix(gn, gen, 0)}}${{g.hash}}`) || null; }}
function hasSceneReplayPoses() {{ return true; }}
function buildCompactCrowdReplay() {{ return null; }}
function updateCrowdTrustPill() {{}}
function updateCrowdShardBanner() {{}}
function renderRoundStatus() {{}}
function renderIndividualsPanel() {{}}
function refreshControlLineageNodes() {{}}
function syncCrowdBadgesInDom() {{}}
function updateVoteCards() {{}}
function updateSwipeHudAndDock() {{}}
function hydrateSwipeDeckCards() {{}}
function countMyActiveVotes() {{ return 0; }}
function applySummaryToCardBadge() {{}}
function syncCardLoadingState() {{}}
function hasWindowedSliceChanged() {{ return false; }}
function sortControlCardRefs() {{}}
function applyCardFilter() {{}}
function renderActiveGoal() {{}}
function renderFullscreen() {{}}
function renderSwipeCardCanvas() {{}}
function startSwipeLiveAnim() {{}}

let hydratedIdxs = [];
async function ensureGoalGenomesHydrated(goal, idxs) {{
  hydratedIdxs.push(...idxs);
  for (const i of idxs) goal.genomes[i].adapters = {{ l0: {{ up: "AA", down: "AA" }} }};
}}

let evaluatedCount = 0;
async function evaluateControlGenomes(taskId, genomes, seeds, envParams) {{
  const tKey = evalTaskCacheKey(taskId, envParams, seeds);
  return genomes.map((g, i) => {{
    evaluatedCount += 1;
    const ent = {{
      fp: g.hash,
      summary: {{ primary_value: i + 1.0, badge_text: `+${{i + 1}}.0`, tier: "mid" }},
      primary_rollout: {{ frames: [[0, 0, 1, 0, 0, 0, 1, 0, 0]] }},
    }};
    simResultCache.set(`${{tKey}}:${{g.hash}}`, ent);
    return ent;
  }});
}}

let postedHashes = [];
async function postCrowdRoomResults(goal, batch) {{
  for (const it of batch) {{
    postedHashes.push(it.hash);
    crowdEvalCache.set(`${{islandScopePrefix(goal.name, goal.generation, 0)}}${{it.hash}}`, {{
      hash: it.hash,
      summary: it.summary,
      trust: {{ status: "verified", attestations: 1, quorum: 1 }},
    }});
  }}
  if (postedHashes.length >= goal.genomes.length) {{
    const prev = goal.phase;
    goal.sim_completed = goal.genomes.length;
    goal.phase = "voting";
    handleActiveGoalPhaseSync(goal, prev, false);
  }}
  return {{ ok: true, goal_verified_count: postedHashes.length, phase: goal.phase }};
}}

let waitCardMounted = true;
const swipeDeckWrapEl = {{
  querySelector(sel) {{
    if (sel === ".focus-wait-card") return waitCardMounted ? {{}} : null;
    return null;
  }},
}};
let renderSwipeDeckCalls = [];
function renderSwipeDeck(goal, forceRebuild) {{
  renderSwipeDeckCalls.push({{ gen: goal.generation, phase: goal.phase, forceRebuild }});
  if (goal.phase === "voting") waitCardMounted = false;
}}
let toasts = [];
function showFocusGenToast(msg) {{ toasts.push(msg); }}

{app_js[p_start:p_end]}
{app_js[h_start:h_end]}

const goal = {{
  name: "Snake",
  task: "snake",
  generation: 1,
  phase: "simulating",
  sim_phase_enabled: true,
  sim_completed: 0,
  evolving: false,
  population_size: 4,
  max_votes_per_user: 4,
  genomes: [0, 1, 2, 3].map((i) => ({{ id: i + 1, uuid: `0000000${{i}}`, hash: `snake_hash_${{i}}`, kind: "populora" }})),
}};
goalsByName.set("Snake", goal);

// Call hydrateCrowdControlGoal with empty cardRefs=[] (exact Swipe/Focus mode call)
await hydrateCrowdControlGoal(goal, [], {{ renderCard() {{}} }}, 40, {{ crowd_contribute: true, eval_seeds: [0, 1, 2, 3] }}, 1);
assert.strictEqual(hydratedIdxs.length, 4, "Must hydrate all deferred genomes even when cardRefs=[]");
assert.strictEqual(evaluatedCount, 4, "Must simulate all 4 genomes when cardRefs=[]");
assert.strictEqual(postedHashes.length, 4, "Must submit crowd attestations for all 4 genomes");
assert.strictEqual(goal.phase, "voting", "Goal must transition to voting");
assert.strictEqual(waitCardMounted, false, "Focus wait card must be dismissed when voting unlocks");
assert.strictEqual(renderSwipeDeckCalls.length, 1);
assert.strictEqual(renderSwipeDeckCalls[0].forceRebuild, true);
assert.ok(toasts.some((t) => t.includes("Gen 1 verified")), "Must show voting-open toast");
console.log("JS_HARNESS_OK");
""",
        encoding="utf-8",
    )
    assert subprocess.check_output(["node", str(harness)], text=True).strip() == "JS_HARNESS_OK"

    # 3. Backend: Goal-scoped peer count (lazy peer on Butterfly does not inflate Snake quorum)
    #    + co-peer disconnect auto-promotion via reconcile_pending_evals_for_quorum & api_crowd_evals
    admin_pw = "test-peer-admin-pw"
    settings.ADMIN_PASSWORD = admin_pw
    with _ws_server(seed=True, pop_size=6, max_votes=6, countdown_ms=200, admin_password=admin_pw) as port:
        settings.WS_PORT = port
        # Peer A connects as a lazy browser client on Butterfly (default lobby tab)
        with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=deskA&cid=cid_desk_aaa1&lazy=1&focus=Butterfly") as ws_a:
            _recv_until(ws_a, "evolution_state")
            # Peer B connects as a lazy mobile client on Snake
            with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=mobB&cid=cid_mob_bbb2&lazy=1&focus=Snake") as ws_b:
                evo_b = _recv_until(ws_b, "evolution_state")
                snake_g = next(g for g in evo_b["goals"] if g["name"] == "Snake")
                assert snake_g["phase"] == "simulating"

                # Room has 2 total peers, but ONLY 1 peer on Snake!
                assert mummy_ws.get_room_peer_count("lobby") == 2
                assert mummy_ws.get_island_peer_count("lobby", "Snake", 0) == 1
                assert mummy_ws.get_island_peer_count("lobby", "Butterfly", 0) == 1

                # Production multi-process HTTP endpoint /internal/room-peers/ respects ?goal=Snake
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/internal/room-peers/lobby?goal=Snake&island_id=0",
                    headers={"X-Admin-Password": admin_pw},
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    assert json.loads(resp.read().decode("utf-8")) == {"ok": True, "peers": 1}

                # Now Peer C ALSO joins Snake -> 2 active peers on Snake -> quorum=2
                with connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=mobC&cid=cid_mob_ccc3&lazy=1&focus=Snake") as ws_c:
                    _recv_until(ws_c, "evolution_state")
                    assert mummy_ws.get_island_peer_count("lobby", "Snake", 0) == 2

                    # Peer B submits all 32 Snake evals while Peer C is connected -> all stay pending (quorum=2)
                    crowd_items = [
                        {
                            "hash": g["hash"],
                            "summary": {
                                "primary_value": float(i) * 0.1,
                                "return": float(i) * 0.1,
                                "badge_text": f"+{i * 0.1:.1f}",
                                "primary_display": f"+{i * 0.1:.1f}",
                                "tier": "mid",
                            },
                        }
                        for i, g in enumerate(snake_g["genomes"])
                    ]
                    r_pending = client.post(
                        "/api/rooms/lobby/crowd/results/",
                        data=json.dumps({
                            "goal": "Snake",
                            "generation": 0,
                            "peer_id": "peer_mobB",
                            "results": crowd_items,
                        }),
                        content_type="application/json",
                    )
                    assert r_pending.status_code == 200
                    pdata = r_pending.json()
                    assert pdata["quorum"] == 2
                    assert pdata["verified_count"] == 0
                    assert pdata["phase"] == "simulating"

                # Wait briefly for Peer C's socket disconnect to register (leaving only Peer B on Snake)
                deadline = time.time() + 5.0
                while time.time() < deadline and mummy_ws.get_island_peer_count("lobby", "Snake", 0) != 1:
                    time.sleep(0.05)
                assert mummy_ws.get_island_peer_count("lobby", "Snake", 0) == 1

                # Poll GET /api/rooms/lobby/crowd/evals/ -> promotes pending rows & transitions Snake to voting!
                r_evals = client.get("/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
                assert r_evals.status_code == 200
                edata = r_evals.json()
                assert edata["quorum"] == 1
                assert edata["phase"] == "voting"
                assert edata["completed_count"] == len(snake_g["genomes"])

                vu = _recv_until(ws_b, "votes_updated", timeout=5.0)
                assert vu["goal"] == "Snake"
                assert vu["phase"] == "voting"

    # 4. Verify disputed evaluations (2 disagreeing peers) are NOT blindly promoted when quorum drops to 1
    disputed_hash = "disp1122334455667788"
    submit_eval_attestations(
        room="disp-room",
        goal="Snake",
        generation=0,
        results=[{"hash": disputed_hash, "summary": {"primary_value": 1.0, "badge_text": "+1.0"}}],
        contributor_id="peer_a",
        active_peers=2,
    )
    submit_eval_attestations(
        room="disp-room",
        goal="Snake",
        generation=0,
        results=[{"hash": disputed_hash, "summary": {"primary_value": 99.0, "badge_text": "+99.0"}}],
        contributor_id="peer_b",
        active_peers=2,
    )
    row_before = ExternalEvalResult.objects.get(room="disp-room", goal="Snake", genome_hash=disputed_hash)
    assert row_before.status == "disputed"
    promoted_disp = reconcile_pending_evals_for_quorum(
        room="disp-room", goal="Snake", generation=0, active_peers=1
    )
    assert promoted_disp == []
    row_after = ExternalEvalResult.objects.get(room="disp-room", goal="Snake", genome_hash=disputed_hash)
    assert row_after.status == "disputed"


def test_snake_multi_worker_uvicorn_and_ws_server_gen_advance(tmp_path):
    """End-to-end production-topology regression test:
    Spawns 1 standalone Nim Mummy ws_server process + 2 separate Uvicorn HTTP worker processes
    (matching `fabfile.py`'s `--workers 2`) sharing an on-disk SQLite WAL database.
    Verifies:
      1) Splitting Stage A GET + 3 chunks (12, 12, 8) across Worker A and Worker B transitions
         Snake Gen 0 from `simulating` -> `voting` (32/32) without split-brain `_GEN_EVAL_STATE` freeze.
      2) Voting all 32 Gen-0 Snake candidates advances to Gen 1 (`simulating`), and split-worker
         chunks across Worker A/B + transient WS disconnect (`peers == 0` on Chunk 3) still
         keep quorum=1 and unlock Gen 1 voting cleanly.
    """
    import http.cookiejar
    import os
    import socket
    import subprocess
    import sys
    import time
    import urllib.request
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent

    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _wait_health(url: str, proc: subprocess.Popen, timeout_s: float = 20.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_err = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Process exited early ({proc.returncode}): {out}")
            try:
                with urllib.request.urlopen(url, timeout=1.5) as r:
                    if r.status == 200:
                        return
            except Exception as exc:
                last_err = exc
            time.sleep(0.1)
        raise TimeoutError(f"Timed out waiting for {url}: {last_err}")

    db_path = tmp_path / "prod_multiworker.sqlite3"
    media_dir = tmp_path / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    ws_port = _free_port()
    w1_port = _free_port()
    w2_port = _free_port()
    admin_pw = "mw-test-admin-pw"

    base_env = {
        **os.environ,
        "DJANGO_DEBUG": "0",
        "DJANGO_SECRET_KEY": "mw-test-secret-key-not-for-prod",
        "DJANGO_ALLOWED_HOSTS": "127.0.0.1,localhost",
        "DET_DB_PATH": str(db_path),
        "DET_MEDIA_DIR": str(media_dir),
        "DET_ADMIN_PASSWORD": admin_pw,
        "DET_START_WS": "0",
        "MUMMY_WS_HOST": "127.0.0.1",
        "MUMMY_WS_PORT": str(ws_port),
        "MUMMY_COUNTDOWN_MS": "200",
        "DET_LOBBY_GOAL_ISLANDS": "",
        "PYTHONUNBUFFERED": "1",
    }

    subprocess.run(
        [sys.executable, "manage.py", "migrate", "--noinput"],
        cwd=str(repo_root),
        env=base_env,
        check=True,
        capture_output=True,
        text=True,
    )

    procs: list[subprocess.Popen] = []
    try:
        ws_proc = subprocess.Popen(
            [sys.executable, "-m", "direct_evolution_together.ws_server"],
            cwd=str(repo_root),
            env=base_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(ws_proc)
        _wait_health(f"http://127.0.0.1:{ws_port}/health", ws_proc)

        for port in (w1_port, w2_port):
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "direct_evolution_together.asgi:application",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                cwd=str(repo_root),
                env=base_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            procs.append(p)
            _wait_health(f"http://127.0.0.1:{port}/health/", p)

        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

        def _http_get(port: int, path: str) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                headers={"X-Crowd-Peer": "mw_snake_peer1"},
            )
            with opener.open(req, timeout=5.0) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        def _http_post(port: int, path: str, body: dict) -> dict:
            raw = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=raw,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "X-Crowd-Peer": "mw_snake_peer1",
                },
            )
            with opener.open(req, timeout=5.0) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        def _make_items(genomes: list[dict]) -> list[dict]:
            return [
                {
                    "hash": g["hash"],
                    "summary": {
                        "primary_value": round(float(i) * 0.25, 4),
                        "return": round(float(i) * 0.25, 4),
                        "mean_apples": round(float(i) * 0.1, 1),
                        "badge_text": f"+{i * 0.25:.1f}",
                        "primary_display": f"+{i * 0.25:.1f}",
                        "tier": "mid" if i >= 16 else "",
                    },
                    "traj_sample": [[0.0, 0.0, 1.0, 1.0, 0.25, 0.25, 0.125, 0.3333]],
                }
                for i, g in enumerate(genomes)
            ]

        ws_url = f"ws://127.0.0.1:{ws_port}/ws/chat/lobby/?username=prodUser&cid=cid_prod_mw01&lazy=1&focus=Snake&defer_adapters=1"
        with connect(ws_url, max_size=8 * 1024 * 1024) as ws:
            evo = _recv_until(ws, "evolution_state")
            snake_g0 = next(g for g in evo["goals"] if g["name"] == "Snake")
            assert snake_g0["generation"] == 0
            assert snake_g0["phase"] == "simulating"
            assert len(snake_g0["genomes"]) == 32

            # Stage A GET hits Worker 1 (warms Worker 1 with 0 rows!)
            ev0 = _http_get(w1_port, "/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
            assert ev0["ok"] is True and ev0["phase"] == "simulating" and ev0["completed_count"] == 0

            items0 = _make_items(snake_g0["genomes"])
            # Split 3 chunks (12, 12, 8) across Worker 2 -> Worker 1 -> Worker 2 (exact prod freeze path!)
            r1 = _http_post(w2_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 0, "results": items0[:12]})
            assert r1["completed_count"] == 12 and r1["phase"] == "simulating"

            r2 = _http_post(w1_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 0, "results": items0[12:24]})
            assert r2["completed_count"] == 24 and r2["phase"] == "simulating"

            r3 = _http_post(w2_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 0, "results": items0[24:]})
            assert r3["completed_count"] == 32
            assert r3["phase"] == "voting"
            assert len(r3["rankings"]) == 32

            # Worker 1 must also immediately see 32/32 and phase=="voting"
            ev_done = _http_get(w1_port, "/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
            assert ev_done["phase"] == "voting"
            assert len(ev_done["items"]) == 32
            assert len(ev_done["rankings"]) == 32

            # WS receives votes_updated unlocking voting with generation==0
            vu = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=2.0))
                if msg.get("type") == "votes_updated" and msg.get("goal") == "Snake" and msg.get("phase") == "voting":
                    vu = msg
                    break
            assert vu is not None
            assert vu["generation"] == 0
            assert vu["sim_completed"] == 32

            # Vote on all 32 Gen-0 Snake candidates -> triggers evolution to Gen 1!
            for idx in range(32):
                ws.send(json.dumps({
                    "type": "cast_vote",
                    "goal": "Snake",
                    "generation": 0,
                    "index": idx,
                    "vote": 1 if idx % 2 == 0 else -1,
                }))

            snake_g1 = None
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                msg = _decode_ws_message(ws.recv(timeout=4.0))
                if msg.get("type") == "goal_updated" and msg.get("goal", {}).get("name") == "Snake":
                    cand = msg["goal"]
                    if cand.get("generation") == 1:
                        snake_g1 = cand
                        break
            assert snake_g1 is not None, "Snake did not advance to Gen 1"
            assert snake_g1["phase"] == "simulating"
            assert snake_g1["sim_completed"] == 0
            assert len(snake_g1["genomes"]) == 32

            # Gen 1: Stage A GET hits Worker 2, Chunk 1 -> Worker 1, Chunk 2 -> Worker 2
            ev1 = _http_get(w2_port, "/api/rooms/lobby/crowd/evals/?goal=Snake&generation=1&active_only=1")
            assert ev1["phase"] == "simulating" and ev1["completed_count"] == 0
            items1 = _make_items(snake_g1["genomes"])
            g1_r1 = _http_post(w1_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 1, "results": items1[:12]})
            assert g1_r1["completed_count"] == 12 and g1_r1["phase"] == "simulating"
            g1_r2 = _http_post(w2_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 1, "results": items1[12:24]})
            assert g1_r2["completed_count"] == 24 and g1_r2["phase"] == "simulating"

        # Simulate transient mobile WS disconnect (peers == 0 on Snake) right before Chunk 3!
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            req = urllib.request.Request(
                f"http://127.0.0.1:{ws_port}/internal/room-peers/lobby?goal=Snake",
                headers={"X-Admin-Password": admin_pw},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                if json.loads(resp.read().decode("utf-8"))["peers"] == 0:
                    break
            time.sleep(0.05)

        # Even with 0 connected WS peers during reconnect, Chunk 3 must keep quorum=1 and unlock Gen 1 voting!
        g1_r3 = _http_post(w1_port, "/api/rooms/lobby/crowd/results/", {"goal": "Snake", "generation": 1, "results": items1[24:]})
        assert g1_r3["quorum"] == 1
        assert g1_r3["completed_count"] == 32
        assert g1_r3["phase"] == "voting"
        assert g1_r3["server_generation"] == 1

        # Also verify stale generation query reports server_generation == 1 so client self-heals!
        stale_ev = _http_get(w2_port, "/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
        assert stale_ev["server_generation"] == 1
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
        for p in reversed(procs):
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                p.kill()


@pytest.mark.django_db(transaction=True)
def test_snake_stale_copeer_promotion_and_frontend_sim_recovery(client, settings, tmp_path):
    """Verify:
    1) Stalled co-peer (quorum=2) uncontested pending rows auto-promote after `stale_pending_sec`,
       while disputed and quarantined rows are never promoted.
    2) Frontend JS recovery:
       - `isStale()` aborting `crowdPostChain` releases `crowdSubmittedKeys` so restart posts the final chunk.
       - Partial hydration (30/32 then 2/32 on retry) retries to completion and dismisses `.focus-wait-card`.
       - `countGoalCrowdProgress` handles duplicate genome hashes accurately.
       - `syncGoalPhaseFromCrowdResponse` triggers `requestGoalSelection` on `server_generation > goal.generation`.
       - `handleActiveGoalPhaseSync` rebuilds stale `swipeState.goalKey` so `.focus-wait-card` dismisses.
       - `sim_worker.js` cache-busts `snake_renderer.js` and `lunar_renderer.js` with `?v=${assetVer}`.
    """
    from datetime import timedelta
    from pathlib import Path
    from django.utils import timezone
    from direct_evolution_together.crowd_trust import reconcile_pending_evals_for_quorum, submit_eval_attestations
    from direct_evolution_together.models import ContributorTrust, ExternalEvalResult

    # 1. Stalled co-peer auto-promotion + disputed / quarantined protection
    admin_pw = "stale-copeer-admin-pw"
    settings.ADMIN_PASSWORD = admin_pw
    with _ws_server(seed=True, pop_size=6, max_votes=6, countdown_ms=200, admin_password=admin_pw) as port:
        settings.WS_PORT = port
        with (
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=pA&cid=cid_stale_aaa1&lazy=1&focus=Snake") as ws_a,
            connect(f"ws://127.0.0.1:{port}/ws/chat/lobby/?username=pB&cid=cid_stale_bbb2&lazy=1&focus=Snake") as ws_b,
        ):
            evo_a = _recv_until(ws_a, "evolution_state")
            _recv_until(ws_b, "evolution_state")
            snake_g = next(g for g in evo_a["goals"] if g["name"] == "Snake")
            assert snake_g["phase"] == "simulating"

            crowd_items = [
                {
                    "hash": g["hash"],
                    "summary": {
                        "primary_value": float(i) * 0.2,
                        "return": float(i) * 0.2,
                        "badge_text": f"+{i * 0.2:.1f}",
                        "primary_display": f"+{i * 0.2:.1f}",
                        "tier": "mid",
                    },
                }
                for i, g in enumerate(snake_g["genomes"])
            ]
            r_sub = client.post(
                "/api/rooms/lobby/crowd/results/",
                data=json.dumps({
                    "goal": "Snake",
                    "generation": 0,
                    "peer_id": "stale_peer_a",
                    "results": crowd_items,
                }),
                content_type="application/json",
            )
            assert r_sub.status_code == 200
            assert r_sub.json()["quorum"] == 2
            assert r_sub.json()["phase"] == "simulating"

            # Immediately polling before stale_pending_sec keeps them pending
            r_now = client.get("/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
            assert r_now.status_code == 200
            assert r_now.json()["phase"] == "simulating"
            assert r_now.json()["completed_count"] == 0

            # Simulate Peer B stalled/backgrounded for 20s without closing its WebSocket
            ExternalEvalResult.objects.filter(room="lobby", goal="Snake", generation=0).update(
                updated_at=timezone.now() - timedelta(seconds=20)
            )
            r_after = client.get("/api/rooms/lobby/crowd/evals/?goal=Snake&generation=0&active_only=1")
            assert r_after.status_code == 200
            adata = r_after.json()
            assert adata["phase"] == "voting"
            assert adata["completed_count"] == len(snake_g["genomes"])

            vu = _recv_until(ws_a, "votes_updated", timeout=5.0)
            assert vu["goal"] == "Snake" and vu["phase"] == "voting"

    # Quarantined contributor's stale pending row must NEVER be auto-promoted
    q_hash = "quar1122334455667788"
    submit_eval_attestations(
        room="q-room",
        goal="Snake",
        generation=0,
        results=[{"hash": q_hash, "summary": {"primary_value": 1.0, "badge_text": "+1.0"}}],
        contributor_id="bad_peer",
        active_peers=2,
    )
    ContributorTrust.objects.filter(room="q-room", contributor_id="bad_peer").update(quarantined=True, reputation=0.1)
    ExternalEvalResult.objects.filter(room="q-room", goal="Snake", genome_hash=q_hash).update(
        updated_at=timezone.now() - timedelta(seconds=30)
    )
    assert reconcile_pending_evals_for_quorum(
        room="q-room", goal="Snake", generation=0, active_peers=2, stale_pending_sec=15.0
    ) == []
    assert ExternalEvalResult.objects.get(room="q-room", goal="Snake", genome_hash=q_hash).status == "pending"

    # 2. Frontend JS recovery harness in real Node
    pkg_dir = Path(ws_bridge.__file__).resolve().parent
    sim_worker_js = (pkg_dir / "frontend" / "sim_worker.js").read_text(encoding="utf-8")
    app_js = (pkg_dir / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "snake_renderer.js${verQ}" in sim_worker_js
    assert "lunar_renderer.js${verQ}" in sim_worker_js

    c_start = app_js.index("function countGoalCrowdProgress(")
    c_end = app_js.index("function updateCrowdTrustPill(")
    s_start = app_js.index("function syncGoalPhaseFromCrowdResponse(")
    s_end = app_js.index("async function fetchCrowdRoomEvals(")
    p_start = app_js.index("function shouldShowFocusWaitCard(")
    p_end = app_js.index("function renderSwipeDeck(")
    h_start = app_js.index("let crowdHydrateToken = 0;")
    h_end = app_js.index("function sortControlCardRefs(")

    harness = tmp_path / "snake_recovery_harness.mjs"
    harness.write_text(
        f"""
import assert from "node:assert";
let activeGoalName = "Snake";
let activeGoalRenderToken = 1;
let focusMode = true;
const initialMaxVotes = 32;
const crowdConfig = {{ enabled: true, quorum: 1, spot_check_rate: 0.15, shard_shuffle: false }};
const crowdContributorState = {{ reputation: 0.8, quarantined: false }};
const crowdSubmittedKeys = new Set();
const simResultCache = new Map();
const crowdEvalCache = new Map();
const swipeState = {{ goalKey: "Snake:0", queue: [], dragging: false }};
const goalsByName = new Map();
const DetClientAssets = {{ isLoaded: () => false }};
const window = {{ innerHeight: 844 }};
const document = {{ documentElement: {{ clientHeight: 844 }} }};
let fullscreenIdx = null;
let fullscreenNode = null;
let activeHoverAnim = null;

function goalTaskId(g) {{ return g.task || "snake"; }}
function getGoalIslandId(g) {{ return Number(g?.island_id || 0); }}
function islandScopePrefix(gn, gen, iid = 0) {{ return `${{gn}}:${{iid}}:${{gen}}:`; }}
function goalEvalSeeds(_t, g) {{ return [g.generation * 4, g.generation * 4 + 1, g.generation * 4 + 2, g.generation * 4 + 3]; }}
function evalTaskCacheKey(t, _ep, seeds) {{ return `${{t}}@${{(seeds || []).join(",")}}`; }}
function isGoalSharded() {{ return false; }}
function isSceneTask() {{ return false; }}
function isWindowedGrid() {{ return false; }}
function isSwipeViewActive() {{ return true; }}
function clearGridCardObserver() {{}}
function hasGenomePayload(g) {{ return Boolean(g && g.adapters); }}
function getIndividualUuid(g) {{ return g?.uuid || ""; }}
function getKnownGenomeSha(g) {{ return g?.hash || ""; }}
async function ensureGenomeSha256(g) {{ return g?.hash || ""; }}
async function hydrateControlEvalsFromDb() {{}}
async function fetchCrowdRoomEvals() {{ return []; }}
function getCachedControlEntry(t, g, ep, seeds) {{ return simResultCache.get(`${{evalTaskCacheKey(t, ep, seeds)}}:${{g.hash}}`) || null; }}
function getCrowdTrustEntry(gn, gen, g, iid = 0) {{ return crowdEvalCache.get(`${{islandScopePrefix(gn, gen, iid)}}${{g.hash}}`) || null; }}
function hasSceneReplayPoses() {{ return true; }}
function buildCompactCrowdReplay() {{ return null; }}
function updateCrowdTrustPill() {{}}
function updateCrowdShardBanner() {{}}
function renderRoundStatus() {{}}
function renderIndividualsPanel() {{}}
function refreshControlLineageNodes() {{}}
function syncCrowdBadgesInDom() {{}}
function updateVoteCards() {{}}
function updateSwipeHudAndDock() {{}}
function hydrateSwipeDeckCards() {{}}
function countMyActiveVotes() {{ return 0; }}
function applySummaryToCardBadge() {{}}
function syncCardLoadingState() {{}}
function hasWindowedSliceChanged() {{ return false; }}
function sortControlCardRefs() {{}}
function applyCardFilter() {{}}
function renderActiveGoal() {{}}
function renderFullscreen() {{}}
function renderSwipeCardCanvas() {{}}
function startSwipeLiveAnim() {{}}
let syncQueueCalls = 0;
function syncSwipeQueue(goal) {{
  syncQueueCalls += 1;
  swipeState.goalKey = `${{goal.name}}:${{goal.generation}}`;
  swipeState.queue = goal.genomes.map((_, i) => i);
}}
let goalSelectReqs = [];
function requestGoalSelection(name, needGenomes) {{ goalSelectReqs.push({{ name, needGenomes }}); }}
let waitCardMounted = true;
const swipeDeckWrapEl = {{
  querySelector(sel) {{ return sel === ".focus-wait-card" && waitCardMounted ? {{}} : null; }},
}};
let renderSwipeDeckCalls = [];
function renderSwipeDeck(goal, forceRebuild) {{
  renderSwipeDeckCalls.push({{ gen: goal.generation, phase: goal.phase, forceRebuild }});
  if (goal.phase === "voting") waitCardMounted = false;
}}
function showFocusGenToast() {{}}

// Simulate partial hydration failure on pass 1 (last 2 fail), succeeding on pass 2!
let hydratePass = 0;
async function ensureGoalGenomesHydrated(goal, idxs) {{
  hydratePass += 1;
  const limit = hydratePass === 1 ? Math.max(0, idxs.length - 2) : idxs.length;
  for (let k = 0; k < limit; k++) {{
    goal.genomes[idxs[k]].adapters = {{ l0: {{ up: "AA", down: "AA" }} }};
  }}
}}

async function evaluateControlGenomes(taskId, genomes, seeds, envParams) {{
  const tKey = evalTaskCacheKey(taskId, envParams, seeds);
  return genomes.map((g, i) => {{
    const ent = {{
      fp: g.hash,
      summary: {{ primary_value: i + 1.0, badge_text: `+${{i + 1}}.0`, tier: "mid" }},
      primary_rollout: {{ frames: [[0, 0, 1, 0, 0, 0, 1, 0, 0]] }},
    }};
    simResultCache.set(`${{tKey}}:${{g.hash}}`, ent);
    return ent;
  }});
}}

let abortOnFirstPost = true;
let postedSet = new Set();
async function postCrowdRoomResults(goal, batch) {{
  // Trigger stale render during chunk 1 POST so chunk 2 is queued when isStale() flips!
  if (abortOnFirstPost) {{
    abortOnFirstPost = false;
    activeGoalRenderToken += 1;
    return null;
  }}
  const items = batch.map((it) => {{
    postedSet.add(it.hash);
    const rec = {{ hash: it.hash, summary: it.summary, trust: {{ status: "verified", attestations: 1, quorum: 1 }} }};
    crowdEvalCache.set(`${{islandScopePrefix(goal.name, goal.generation, 0)}}${{it.hash}}`, rec);
    return rec;
  }});
  const uniqueExpected = new Set(goal.genomes.map((g) => g.hash)).size;
  const doneNow = postedSet.size >= uniqueExpected;
  const data = {{
    ok: true,
    items,
    goal_verified_count: doneNow ? goal.genomes.length : postedSet.size,
    phase: doneNow ? "voting" : "simulating",
    server_generation: goal.generation,
  }};
  syncGoalPhaseFromCrowdResponse(goal, data, goal.generation, 0);
  return data;
}}

{app_js[c_start:c_end]}
{app_js[s_start:s_end]}
{app_js[p_start:p_end]}
{app_js[h_start:h_end]}

// 32 Snake genomes with 2 sharing an elite hash to verify duplicate-hash counting
const goal = {{
  name: "Snake",
  task: "snake",
  generation: 1,
  phase: "simulating",
  sim_phase_enabled: true,
  sim_completed: 0,
  evolving: false,
  population_size: 32,
  max_votes_per_user: 32,
  genomes: Array.from({{ length: 32 }}, (_, i) => ({{
    id: i + 1,
    uuid: i.toString(16).padStart(8, "0"),
    hash: i === 31 ? "snake_hash_0" : `snake_hash_${{i}}`,
    kind: "populora",
  }})),
}};
goalsByName.set("Snake", goal);

// Pass 1: hydrates only 30/32 AND aborts stale mid-POST; crowdSubmittedKeys must be released!
await hydrateCrowdControlGoal(goal, [], {{ renderCard() {{}} }}, 40, {{ crowd_contribute: true, eval_seeds: [4, 5, 6, 7] }}, activeGoalRenderToken);
assert.strictEqual(crowdSubmittedKeys.size, 0, "Stale/failed chunks must not leak crowdSubmittedKeys");
assert.strictEqual(goal.phase, "simulating");

// Pass 2: recovers the missing 2 hydrated genomes + all previously simulated chunks -> unlocks voting & dismisses wait card!
await hydrateCrowdControlGoal(goal, [], {{ renderCard() {{}} }}, 40, {{ crowd_contribute: true, eval_seeds: [4, 5, 6, 7] }}, activeGoalRenderToken);
assert.strictEqual(goal.phase, "voting", "Goal must unlock voting after recovery");
assert.strictEqual(waitCardMounted, false, "Focus wait card must dismiss even when swipeState.goalKey started stale");
assert.ok(syncQueueCalls >= 1, "handleActiveGoalPhaseSync must rebuild stale swipeState.goalKey");
const prog = countGoalCrowdProgress(goal);
assert.strictEqual(prog.verified, 32, "Duplicate elite hash must still count all 32 population slots");
assert.strictEqual(prog.done, 32);

// Verify server_generation > goal.generation triggers resync
syncGoalPhaseFromCrowdResponse(goal, {{ ok: true, server_generation: 2 }}, 1, 0);
assert.strictEqual(goalSelectReqs.length, 1);
assert.deepStrictEqual(goalSelectReqs[0], {{ name: "Snake", needGenomes: true }});
clearSimPhasePollTimer();
console.log("RECOVERY_HARNESS_OK");
""",
        encoding="utf-8",
    )
    assert subprocess.check_output(["node", str(harness)], text=True).strip() == "RECOVERY_HARNESS_OK"








