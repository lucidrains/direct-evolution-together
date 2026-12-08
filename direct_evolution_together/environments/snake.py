"""Faithful 4x4 Grid Snake simulation (ported from ~/dl/neat/train_snake.py), PopuLoRA runner, and rendering."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from direct_evolution_together._utils import (
    parse_bool,
    safe_clamped_float,
    safe_clamped_int,
    signed,
)
from direct_evolution_together.cppn import CPPN

from .policy_np import compile_populora_numpy_policy
from .rng import mulberry32
from .substrate import get_substrate

# Canonical 4x4 Snake constants matching ~/dl/neat/train_snake.py
SNAKE_GRID_SIZE = 4
SNAKE_MAX_LEN = SNAKE_GRID_SIZE * SNAKE_GRID_SIZE  # 16 cells
SNAKE_MAX_STEPS = 40
SNAKE_FPS = 8
SNAKE_DT = 1.0 / SNAKE_FPS  # 0.125s (8 steps/sec matching train_snake.py)

SNAKE_FOOD_REWARD = 1.0
SNAKE_HIT_WALL_PENALTY = -5.0
SNAKE_EXISTENCE_PENALTY = -0.01

# Direction order matches train_snake.py: 0=up, 1=right, 2=down, 3=left
SNAKE_DX: tuple[int, int, int, int] = (0, 1, 0, -1)
SNAKE_DY: tuple[int, int, int, int] = (-1, 0, 1, 0)

# Observation / Action / PopuLoRA WeightOnlyMLP policy spec
# 3 channels (food, head, body) over 4x4 grid + 4-dim direction one-hot = 52 inputs
SNAKE_OBS_DIM = 3 * SNAKE_GRID_SIZE * SNAKE_GRID_SIZE + 4  # 52
SNAKE_ACTION_DIM = 4
SNAKE_HIDDEN_DIM = 24
SNAKE_HEAD_DIM = 24
SNAKE_LOW_RANK = 8
SNAKE_LORA_TARGETS = ("l0", "l1", "head")

# Legacy HyperNEAT fallback dims (used only if a caller explicitly evaluates a CPPN genome)
SNAKE_HIDDEN_DIMS = (12,)
SNAKE_SUBSTRATE_DIMS = (SNAKE_OBS_DIM, *SNAKE_HIDDEN_DIMS, SNAKE_ACTION_DIM)

SNAKE_OBS_LABELS: tuple[str, ...] = (
    *(f"f{x}{y}" for y in range(SNAKE_GRID_SIZE) for x in range(SNAKE_GRID_SIZE)),
    *(f"h{x}{y}" for y in range(SNAKE_GRID_SIZE) for x in range(SNAKE_GRID_SIZE)),
    *(f"b{x}{y}" for y in range(SNAKE_GRID_SIZE) for x in range(SNAKE_GRID_SIZE)),
    "up",
    "right",
    "down",
    "left",
)
SNAKE_ACTION_LABELS: tuple[str, ...] = ("up", "right", "down", "left")

SNAKE_EVAL_SEEDS: tuple[int, ...] = (0, 1, 2, 3)
SNAKE_SEED_ROTATION_STRIDE = 4
SNAKE_SEED_ROTATION_MOD = 1024

SNAKE_SOLVED_APPLES = 8.0
SNAKE_SOLVED_RETURN = 7.0
SNAKE_TIER_MID_APPLES = 2.0
SNAKE_TIER_MID_RETURN = 0.5

SNAKE_POLICY_SPEC: dict[str, object] = {
    "arch": "weight_only_mlp",
    "obs_dim": SNAKE_OBS_DIM,
    "action_dim": SNAKE_ACTION_DIM,
    "hidden_dim": SNAKE_HIDDEN_DIM,
    "head_dim": SNAKE_HEAD_DIM,
    "low_rank": SNAKE_LOW_RANK,
    "lora_targets": list(SNAKE_LORA_TARGETS),
    "action_dist": "categorical",
    "action_bounds": [-1.0, 1.0],
    "oscillatory_init": False,
    "init_std_up": None,
    "adaptive_epsilon": True,
    "epsilon_init": 0.15,
    "sigma_granularity": "weight",
    "survive_frac": 0.50,
    "max_num_elites": 2,
    "eta_min": 1.0,
    "eta_max": 1.5,
    "weight_decay": 1e-3,
    "use_dns": True,
    "use_swarm": True,
    "use_champ_backup": False,
}

SNAKE_ENV_PARAMS: dict[str, object] = {
    "max_steps": SNAKE_MAX_STEPS,
    "food_reward": SNAKE_FOOD_REWARD,
    "hit_wall_penalty": SNAKE_HIT_WALL_PENALTY,
    "existence_penalty": SNAKE_EXISTENCE_PENALTY,
    "shared_seed": True,
}

SNAKE_HYPERPARAM_SPECS: tuple[dict[str, object], ...] = (
    {
        "key": "shared_seed",
        "label": "Shared Seed per Gen",
        "type": "bool",
        "default": True,
        "description": "All individuals in a generation share the same starting board/seed (rotating each generation); uncheck to give each individual its own distinct seed.",
    },
    {
        "key": "max_steps",
        "label": "Max Steps",
        "type": "int",
        "default": SNAKE_MAX_STEPS,
        "min": 16,
        "max": 160,
        "step": 4,
        "description": "Episode step horizon per Snake rollout (40 default from train_snake.py).",
    },
    {
        "key": "food_reward",
        "label": "Apple Reward",
        "type": "float",
        "default": SNAKE_FOOD_REWARD,
        "min": 0.1,
        "max": 10.0,
        "step": 0.1,
        "description": "Reward for eating an apple (+1.0 default).",
    },
    {
        "key": "hit_wall_penalty",
        "label": "Crash Penalty",
        "type": "float",
        "default": SNAKE_HIT_WALL_PENALTY,
        "min": -20.0,
        "max": 0.0,
        "step": 0.5,
        "description": "Terminal penalty for colliding with a wall or body (-5.0 default).",
    },
    {
        "key": "existence_penalty",
        "label": "Step Cost",
        "type": "float",
        "default": SNAKE_EXISTENCE_PENALTY,
        "min": -0.5,
        "max": 0.1,
        "step": 0.01,
        "description": "Per-step living penalty encouraging fast foraging (-0.01 default).",
    },
)


def snake_eval_seeds_for_generation(generation: int = 0) -> tuple[int, int, int, int]:
    """Generation-rotating seeds so every generation starts from fresh board/apple spawns."""
    s0 = (max(0, int(generation)) * SNAKE_SEED_ROTATION_STRIDE) % SNAKE_SEED_ROTATION_MOD
    return (s0, s0 + 1, s0 + 2, s0 + 3)


def snake_shared_seed_enabled(env_params: Mapping[str, Any] | None = None) -> bool:
    """Return True when all snakes in a generation share the same seed set (default True)."""
    if not isinstance(env_params, Mapping):
        return True
    return parse_bool(env_params.get("shared_seed"), fallback=True)


def snake_individual_seed_offset(genome: Mapping[str, Any] | None) -> int:
    """Deterministic per-individual seed offset matching JS `snakeIndividualSeedOffset`."""
    if not isinstance(genome, Mapping):
        return 0
    raw_uuid = str(genome.get("uuid") or "").strip()
    if raw_uuid:
        try:
            return (int(raw_uuid[:8], 16) & 0xFFF) * SNAKE_SEED_ROTATION_STRIDE
        except ValueError:
            pass
    raw_id = genome.get("id")
    if raw_id is not None:
        try:
            return (abs(int(raw_id)) & 0xFFF) * SNAKE_SEED_ROTATION_STRIDE
        except (TypeError, ValueError):
            pass
    return 0


def snake_effective_seeds_for_genome(
    base_seeds: Sequence[int] | None,
    genome: Mapping[str, Any] | None,
    env_params: Mapping[str, Any] | None = None,
    *,
    respect_shared_seed: bool = True,
) -> tuple[int, ...]:
    """Resolve effective eval seeds for one Snake genome, honoring `shared_seed` when enabled."""
    eff_base = tuple(int(s) for s in (SNAKE_EVAL_SEEDS if base_seeds is None else base_seeds))
    if not eff_base:
        eff_base = SNAKE_EVAL_SEEDS
    if not respect_shared_seed or snake_shared_seed_enabled(env_params):
        return eff_base
    offset = snake_individual_seed_offset(genome)
    return tuple(s + offset for s in eff_base)


def _resolve_snake_env_params(
    env_params: Mapping[str, Any] | None = None,
) -> tuple[int, float, float, float]:
    p = env_params if isinstance(env_params, Mapping) else {}
    return (
        safe_clamped_int(p.get("max_steps"), SNAKE_MAX_STEPS, 16, 160),
        safe_clamped_float(p.get("food_reward"), SNAKE_FOOD_REWARD, 0.1, 10.0),
        safe_clamped_float(p.get("hit_wall_penalty"), SNAKE_HIT_WALL_PENALTY, -20.0, 0.0),
        safe_clamped_float(p.get("existence_penalty"), SNAKE_EXISTENCE_PENALTY, -0.5, 0.1),
    )


def snake_obs_from_state(
    snake: Sequence[tuple[int, int]],
    food: tuple[int, int],
    direction: int,
    grid_size: int = SNAKE_GRID_SIZE,
) -> list[float]:
    """Exact 52D observation matching ~/dl/neat/train_snake.py: 3xGxG (food, head, body) + 4D dir one-hot."""
    area = grid_size * grid_size
    obs = [0.0] * (3 * area + 4)
    fx, fy = food
    if 0 <= fx < grid_size and 0 <= fy < grid_size:
        obs[fy * grid_size + fx] = 1.0
    if snake:
        hx, hy = snake[0]
        if 0 <= hx < grid_size and 0 <= hy < grid_size:
            obs[area + hy * grid_size + hx] = 1.0
        for sx, sy in snake[1:]:
            if 0 <= sx < grid_size and 0 <= sy < grid_size:
                obs[2 * area + sy * grid_size + sx] = 1.0
    d = int(direction) % 4
    obs[3 * area + d] = 1.0
    return obs


def snake_heuristic(obs: Sequence[float]) -> tuple[float, float, float, float]:
    """Greedy safe-move heuristic over the 52D Snake observation (used for parity & sanity tests)."""
    g = SNAKE_GRID_SIZE
    area = g * g
    fx = fy = 0
    hx = hy = 0
    body: set[tuple[int, int]] = set()
    for idx in range(area):
        x = idx % g
        y = idx // g
        if obs[idx] > 0.5:
            fx, fy = x, y
        if obs[area + idx] > 0.5:
            hx, hy = x, y
        if obs[2 * area + idx] > 0.5:
            body.add((x, y))
    cur_dir = 0
    for d in range(4):
        if obs[3 * area + d] > 0.5:
            cur_dir = d
            break

    best_act = cur_dir
    best_score = -1e9
    for act in range(4):
        eff_dir = cur_dir if abs(act - cur_dir) == 2 else act
        nx = hx + SNAKE_DX[eff_dir]
        ny = hy + SNAKE_DY[eff_dir]
        oob = nx < 0 or nx >= g or ny < 0 or ny >= g
        hit_body = (nx, ny) in body
        if oob or hit_body:
            score = -1000.0
        else:
            dist = abs(nx - fx) + abs(ny - fy)
            score = 100.0 - float(dist)
            if abs(act - cur_dir) == 2:
                score -= 0.1
        if score > best_score:
            best_score = score
            best_act = act

    logits = [0.0, 0.0, 0.0, 0.0]
    logits[best_act] = 1.0
    return (logits[0], logits[1], logits[2], logits[3])


class SnakeSim:
    """Deterministic 4x4 Grid Snake simulator matching ~/dl/neat/train_snake.py with mulberry32 RNG."""

    def __init__(
        self,
        *,
        grid_size: int = SNAKE_GRID_SIZE,
        max_steps: int = SNAKE_MAX_STEPS,
        food_reward: float = SNAKE_FOOD_REWARD,
        hit_wall_penalty: float = SNAKE_HIT_WALL_PENALTY,
        existence_penalty: float = SNAKE_EXISTENCE_PENALTY,
    ) -> None:
        self.grid_size = int(grid_size)
        self.max_len = self.grid_size * self.grid_size
        self.max_steps = max(1, int(max_steps))
        self.food_reward = float(food_reward)
        self.hit_wall_penalty = float(hit_wall_penalty)
        self.existence_penalty = float(existence_penalty)

        self.rng = mulberry32(0)
        self.steps = 0
        self.apples = 0
        self.done = False
        self.outcome = "playing"
        self.direction = 0
        self.snake: list[tuple[int, int]] = [(0, 0)]
        self.food: tuple[int, int] = (1, 0)

    def _rand_int(self, n: int) -> int:
        if n <= 1:
            return 0
        return int(math.floor(self.rng() * n)) % n

    def _place_food(self, *, avoid: tuple[int, int] | None = None) -> bool:
        occupied = set(self.snake)
        empty: list[tuple[int, int]] = []
        for y in range(self.grid_size):
            for x in range(self.grid_size):
                if (x, y) not in occupied:
                    empty.append((x, y))
        if not empty:
            return False
        if avoid is not None and len(empty) > 1:
            filtered = [cell for cell in empty if cell != avoid]
            if filtered:
                empty = filtered
        self.food = empty[self._rand_int(len(empty))]
        return True

    def reset(self, seed: int = 0) -> list[float]:
        self.rng = mulberry32(int(seed))
        self.steps = 0
        self.apples = 0
        self.done = False
        self.outcome = "playing"

        hx = self._rand_int(self.grid_size)
        hy = self._rand_int(self.grid_size)
        self.snake = [(hx, hy)]
        self.direction = self._rand_int(4)
        self._place_food()
        return self.extract_obs()

    def extract_obs(self) -> list[float]:
        return snake_obs_from_state(self.snake, self.food, self.direction, self.grid_size)

    def apply_nudge(self, nudge: str) -> None:
        if self.done:
            return
        if nudge == "left":
            self.direction = (self.direction + 3) % 4
        elif nudge == "right":
            self.direction = (self.direction + 1) % 4
        elif nudge in ("apple", "up"):
            self._place_food(avoid=self.food)

    def step(self, action: int) -> tuple[list[float], float, bool, bool, bool, bool]:
        if self.done:
            return self.extract_obs(), 0.0, True, False, False, False

        self.steps += 1
        act = int(action) % 4
        if abs(act - self.direction) != 2:
            self.direction = act

        hx, hy = self.snake[0]
        nx = hx + SNAKE_DX[self.direction]
        ny = hy + SNAKE_DY[self.direction]

        oob = nx < 0 or nx >= self.grid_size or ny < 0 or ny >= self.grid_size
        ate_food = (not oob) and (nx == self.food[0] and ny == self.food[1])

        # Tail cell vacates unless eating food (matches train_snake.py line 172)
        occupied = self.snake if ate_food else self.snake[:-1]
        self_collision = (not oob) and ((nx, ny) in occupied)
        terminated = oob or self_collision

        won = False
        if not terminated:
            self.snake = [(nx, ny)] + (list(self.snake) if ate_food else list(self.snake[:-1]))
            if ate_food:
                self.apples += 1
                won = len(self.snake) >= self.max_len
                if not won:
                    self._place_food()

        truncated = (self.steps >= self.max_steps) or won

        if terminated:
            reward = self.hit_wall_penalty
            self.outcome = "wall" if oob else "self"
        elif ate_food:
            reward = self.food_reward
            self.outcome = "won" if won else ("timeout" if truncated else "playing")
        else:
            reward = self.existence_penalty
            self.outcome = "timeout" if truncated else "playing"

        self.done = terminated or truncated
        return self.extract_obs(), float(reward), terminated, truncated, ate_food, won

    def capture_frame(self, cum_ret: float, crashed: bool = False) -> list[float]:
        # Compact frame: [food_x, food_y, dir, cum_ret, apples, crashed(0/1), len, x0, y0, ...]
        row: list[float] = [
            int(self.food[0]),
            int(self.food[1]),
            int(self.direction),
            round(float(cum_ret), 2),
            int(self.apples),
            1 if crashed else 0,
            len(self.snake),
        ]
        for sx, sy in self.snake:
            row.append(int(sx))
            row.append(int(sy))
        return row

    def behavior_vec(self) -> list[float]:
        """Compact 8D behavioral descriptor per step for PopuLoRA AURORA DNS."""
        denom = float(max(1, self.grid_size - 1))
        hx, hy = self.snake[0]
        fx, fy = self.food
        return [
            round(hx / denom, 4),
            round(hy / denom, 4),
            round(fx / denom, 4),
            round(fy / denom, 4),
            round((fx - hx) / float(self.grid_size), 4),
            round((fy - hy) / float(self.grid_size), 4),
            round(len(self.snake) / float(self.max_len), 4),
            round(self.direction / 3.0, 4),
        ]


def _compile_populora_snake_policy(
    genome: Mapping[str, Any],
    base_model_payload: Mapping[str, Any] | None = None,
) -> Callable[[Sequence[float]], tuple[float, float, float, float]]:
    fwd = compile_populora_numpy_policy(
        "snake",
        genome,
        policy_spec=SNAKE_POLICY_SPEC,
        base_model_payload=base_model_payload,
        squash_output=False,
    )
    return lambda obs: fwd(obs)  # type: ignore[return-value]


def _compile_policy(
    policy: Mapping[str, Any] | CPPN | Callable[[Sequence[float]], Sequence[float]],
    base_model_payload: Mapping[str, Any] | None = None,
) -> Callable[[Sequence[float]], tuple[float, float, float, float]]:
    if callable(policy) and not isinstance(policy, CPPN):
        def fwd_call(obs: Sequence[float]) -> tuple[float, float, float, float]:
            act = policy(obs)
            return float(act[0]), float(act[1]), float(act[2]), float(act[3])

        return fwd_call
    if isinstance(policy, Mapping) and policy.get("kind") == "populora":
        return _compile_populora_snake_policy(policy, base_model_payload=base_model_payload)
    substrate = get_substrate(SNAKE_SUBSTRATE_DIMS)
    weights, biases = substrate.decode(policy)  # type: ignore[arg-type]

    def fwd_cppn(obs: Sequence[float]) -> tuple[float, float, float, float]:
        act = substrate.forward(weights, biases, obs)
        return float(act[0]), float(act[1]), float(act[2]), float(act[3])

    return fwd_cppn


def _argmax4(logits: Sequence[float]) -> int:
    best_i = 0
    best_v = float(logits[0])
    for i in range(1, 4):
        v = float(logits[i])
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def snake_rollout(
    genome_or_policy: Mapping[str, Any] | CPPN | Callable[[Sequence[float]], Sequence[float]],
    *,
    seed: int = 0,
    max_steps: int | None = None,
    nudge: str | None = None,
    capture_frames: bool = True,
    capture_poses: bool | None = None,
    pose_stride: int = 1,
    env_params: Mapping[str, Any] | None = None,
    base_model_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one deterministic 4x4 Snake episode and return trace + telemetry."""
    if capture_poses is not None:
        capture_frames = bool(capture_poses)
    stride = max(1, int(pose_stride))
    hp_steps, food_reward, hit_wall_penalty, existence_penalty = _resolve_snake_env_params(env_params)
    eff_max = hp_steps if max_steps is None else max(1, min(160, int(max_steps)))

    fwd = _compile_policy(genome_or_policy, base_model_payload=base_model_payload)
    sim = SnakeSim(
        grid_size=SNAKE_GRID_SIZE,
        max_steps=eff_max,
        food_reward=food_reward,
        hit_wall_penalty=hit_wall_penalty,
        existence_penalty=existence_penalty,
    )
    obs = sim.reset(int(seed))

    total_ret = 0.0
    frames: list[list[float]] = []
    traj_sample: list[list[float]] = []
    if capture_frames:
        frames.append(sim.capture_frame(0.0, crashed=False))
    traj_sample.append(sim.behavior_vec())

    nudge_step = min(6, max(1, eff_max // 6))
    traj_stride = max(1, eff_max // 24)
    crashed = False
    won = False

    for step_idx in range(eff_max):
        if nudge and step_idx == nudge_step:
            sim.apply_nudge(nudge)
            obs = sim.extract_obs()
        logits = fwd(obs)
        action = _argmax4(logits)
        obs, reward, terminated, truncated, _ate_food, step_won = sim.step(action)
        total_ret += reward
        if terminated:
            crashed = True
        if step_won:
            won = True

        if (step_idx + 1) % traj_stride == 0 and len(traj_sample) < 32:
            traj_sample.append(sim.behavior_vec())

        if capture_frames and (terminated or truncated or sim.steps == eff_max or (sim.steps % stride == 0)):
            frames.append(sim.capture_frame(total_ret, crashed=terminated))

        if terminated or truncated:
            break

    return {
        "task": "snake",
        "grid_size": SNAKE_GRID_SIZE,
        "seed": int(seed),
        "steps": int(sim.steps),
        "max_steps": eff_max,
        "return": round(float(total_ret), 2),
        "apples": int(sim.apples),
        "final_length": len(sim.snake),
        "outcome": sim.outcome,
        "won": bool(won),
        "crashed": bool(crashed),
        "pose_stride": stride,
        "frames": frames,
        "traj_sample": traj_sample,
        "nudge": nudge,
    }


def _summarize_snake_rollouts(rollouts: Sequence[Mapping[str, Any]], seeds: Sequence[int]) -> dict[str, Any]:
    n = max(1, len(rollouts))
    returns = [float(r["return"]) for r in rollouts]
    apples = [int(r["apples"]) for r in rollouts]
    steps = [int(r["steps"]) for r in rollouts]
    max_horizon = int(rollouts[0].get("max_steps", SNAKE_MAX_STEPS)) if rollouts else SNAKE_MAX_STEPS

    mean_ret = round(sum(returns) / n, 2)
    min_ret = round(min(returns), 2)
    max_ret = round(max(returns), 2)
    mean_apples = round(sum(apples) / n, 1)
    max_apples = max(apples) if apples else 0
    mean_steps = round(sum(steps) / n, 1)
    won_count = sum(1 for r in rollouts if r.get("won"))
    crashed_count = sum(1 for r in rollouts if r.get("crashed"))

    solved = (mean_apples >= SNAKE_SOLVED_APPLES and mean_ret >= SNAKE_SOLVED_RETURN) or won_count >= max(1, n // 2)
    tier = (
        "solved"
        if solved
        else ("mid" if (mean_apples >= SNAKE_TIER_MID_APPLES or mean_ret >= SNAKE_TIER_MID_RETURN) else "")
    )
    disp = signed(mean_ret, ".1f")
    apples_txt = f"{mean_apples:.1f}"
    return {
        "task": "snake",
        "seeds": [int(s) for s in seeds],
        "returns_per_seed": [round(v, 2) for v in returns],
        "apples_per_seed": apples,
        "return": mean_ret,
        "min_return": min_ret,
        "max_return": max_ret,
        "mean_apples": mean_apples,
        "max_apples": max_apples,
        "mean_steps": mean_steps,
        "won_count": won_count,
        "crashed_count": crashed_count,
        "solved": solved,
        "primary_value": mean_ret,
        "primary_display": f"{disp} ({apples_txt} apples)",
        "badge_text": f"{disp} · {apples_txt}a",
        "tier": tier,
        "secondary_text": (
            f"mean {mean_ret:+.2f} · {apples_txt} apples (max {max_apples}) · "
            f"{mean_steps:.0f}/{max_horizon} steps"
        ),
    }


def _render_snake_frame(
    rollout: Mapping[str, Any],
    frame_idx: int,
    max_steps: int,
    width: int = 480,
    height: int = 320,
) -> np.ndarray:
    """Render one crisp 4x4 Snake frame as an RGB uint8 numpy array."""
    grid_size = int(rollout.get("grid_size", SNAKE_GRID_SIZE))
    frames = rollout.get("frames") or []
    idx = min(max(0, int(frame_idx)), max(0, len(frames) - 1))
    fr = frames[idx] if frames else [1, 0, 1, 0.0, 0, 0, 1, 0, 0]

    fx, fy = int(fr[0]), int(fr[1])
    direction = int(fr[2]) % 4
    cum_ret = float(fr[3])
    apples = int(fr[4])
    crashed = bool(fr[5])
    slen = int(fr[6])
    segs: list[tuple[int, int]] = []
    for i in range(slen):
        off = 7 + i * 2
        if off + 1 < len(fr):
            segs.append((int(fr[off]), int(fr[off + 1])))

    img = Image.new("RGB", (width, height), (9, 10, 16))
    draw = ImageDraw.Draw(img)

    hud_h = 34 if height >= 200 else 0
    pad = 16 if width >= 200 else 6
    board_px = min(width - 2 * pad, height - hud_h - 2 * pad)
    cell = max(8, board_px // grid_size)
    board_actual = cell * grid_size
    bx0 = (width - board_actual) // 2
    by0 = hud_h + (height - hud_h - board_actual) // 2

    # Board frame & cells
    border_col = (248, 113, 113) if crashed else ((52, 211, 153) if slen >= grid_size * grid_size else (48, 54, 72))
    draw.rounded_rectangle(
        [bx0 - 3, by0 - 3, bx0 + board_actual + 2, by0 + board_actual + 2],
        radius=6,
        fill=(14, 16, 24),
        outline=border_col,
        width=2,
    )
    for gy in range(grid_size):
        for gx in range(grid_size):
            x0 = bx0 + gx * cell + 2
            y0 = by0 + gy * cell + 2
            x1 = bx0 + (gx + 1) * cell - 2
            y1 = by0 + (gy + 1) * cell - 2
            draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=(20, 23, 34), outline=(32, 36, 52), width=1)

    # Apple (red, matching train_snake.py)
    if 0 <= fx < grid_size and 0 <= fy < grid_size and slen < grid_size * grid_size:
        inset = max(3, cell // 6)
        ax0 = bx0 + fx * cell + inset
        ay0 = by0 + fy * cell + inset
        ax1 = bx0 + (fx + 1) * cell - inset
        ay1 = by0 + (fy + 1) * cell - inset
        draw.ellipse([ax0, ay0, ax1, ay1], fill=(239, 68, 68), outline=(252, 165, 165), width=max(1, cell // 24))

    # Snake body + head (bright green head + darker green body + white heading strip matching train_snake.py)
    for i in range(len(segs) - 1, -1, -1):
        sx, sy = segs[i]
        is_head = i == 0
        inset = max(2, cell // (10 if is_head else 7))
        x0 = bx0 + sx * cell + inset
        y0 = by0 + sy * cell + inset
        x1 = bx0 + (sx + 1) * cell - inset
        y1 = by0 + (sy + 1) * cell - inset
        if is_head:
            fill_col = (248, 113, 113) if crashed else (74, 222, 128)
        else:
            t = i / max(1, len(segs) - 1)
            g_val = int(205 - 55 * t)
            fill_col = (22, g_val, 88)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=max(3, cell // 6), fill=fill_col)

        if is_head:
            bar = max(2, cell // 10)
            if direction == 0:
                draw.rectangle([x0 + 2, y0, x1 - 2, y0 + bar], fill=(255, 255, 255))
            elif direction == 1:
                draw.rectangle([x1 - bar, y0 + 2, x1, y1 - 2], fill=(255, 255, 255))
            elif direction == 2:
                draw.rectangle([x0 + 2, y1 - bar, x1 - 2, y1], fill=(255, 255, 255))
            else:
                draw.rectangle([x0, y0 + 2, x0 + bar, y1 - 2], fill=(255, 255, 255))

    if hud_h > 0:
        draw.text(
            (pad, 10),
            f"step {idx}/{max_steps}  apples {apples}  len {slen}/{grid_size * grid_size}  ret {cum_ret:+.2f}",
            fill=(203, 213, 225),
        )
    return np.asarray(img, dtype=np.uint8)


def render_snake_ascii(rollout: Mapping[str, Any]) -> str:
    """Compact ASCII snapshot of a Snake rollout's final frame for debugging/tests."""
    grid_size = int(rollout.get("grid_size", SNAKE_GRID_SIZE))
    frames = rollout.get("frames") or []
    fr = frames[-1] if frames else [1, 0, 1, 0.0, 0, 0, 1, 0, 0]
    fx, fy = int(fr[0]), int(fr[1])
    slen = int(fr[6])
    segs = [(int(fr[7 + 2 * i]), int(fr[8 + 2 * i])) for i in range(slen) if 8 + 2 * i < len(fr)]
    board = [["." for _ in range(grid_size)] for _ in range(grid_size)]
    if 0 <= fx < grid_size and 0 <= fy < grid_size:
        board[fy][fx] = "A"
    for idx, (sx, sy) in enumerate(segs):
        if 0 <= sx < grid_size and 0 <= sy < grid_size:
            board[sy][sx] = "H" if idx == 0 else "o"
    lines = [
        f"Snake {grid_size}x{grid_size} | steps={rollout.get('steps', 0)} apples={rollout.get('apples', 0)} ret={rollout.get('return', 0):+.2f} ({rollout.get('outcome', '')})"
    ]
    for row in board:
        lines.append(" ".join(row))
    return "\n".join(lines)


class SnakeAdapter:
    task_id = "snake"

    def rollout(
        self,
        genome_or_net: dict | CPPN,
        *,
        seed: int = 0,
        max_steps: int | None = None,
        nudge: str | None = None,
        env_params: Mapping[str, Any] | None = None,
    ) -> dict[str, object]:
        return snake_rollout(
            genome_or_net,
            seed=seed,
            max_steps=max_steps,
            nudge=nudge,
            env_params=env_params,
        )

    def evaluate(
        self,
        genome_or_net: dict | CPPN,
        *,
        seeds: Sequence[int] | None = None,
        env_params: Mapping[str, Any] | None = None,
        respect_shared_seed: bool = True,
    ) -> dict[str, object]:
        eval_seeds = snake_effective_seeds_for_genome(
            SNAKE_EVAL_SEEDS if seeds is None else seeds,
            genome_or_net if isinstance(genome_or_net, Mapping) else None,
            env_params,
            respect_shared_seed=respect_shared_seed,
        )
        rollouts = [
            snake_rollout(
                genome_or_net,
                seed=int(s),
                capture_frames=(i == 0),
                env_params=env_params,
            )
            for i, s in enumerate(eval_seeds)
        ]
        return _summarize_snake_rollouts(rollouts, eval_seeds)

    def is_gen0_presolved(self, summary: dict[str, object]) -> bool:
        return bool(summary.get("solved"))

    def render_frame(
        self,
        rollout: dict[str, object],
        step_idx: int,
        max_steps: int,
        width: int,
        height: int,
    ) -> np.ndarray:
        return _render_snake_frame(rollout, step_idx, max_steps, width=width, height=height)
