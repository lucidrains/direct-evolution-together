"""Unified NumPy PopuLoRA policy compilation and base64 tensor decoding.

Shared by `snake.py`, `lunarlander.py`, and `scene_sim.py` (Microduck, Unitree Go2, SO-101/102)
so base-model decoding, LoRA weight merging, and forward execution live in one place.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
import threading
from typing import Any

import numpy as np

from direct_evolution_together._utils import default, exists
from direct_evolution_together.populora_engine import get_or_create_base_model


# helpers

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _linear(layer: tuple[np.ndarray, np.ndarray | None], x: np.ndarray) -> np.ndarray:
    w, b = layer
    out = w @ x
    return out + b if exists(b) else out


def _linear_tanh(layer: tuple[np.ndarray, np.ndarray | None], x: np.ndarray) -> np.ndarray:
    return np.tanh(_linear(layer, x))


def decode_f16_np(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.frombuffer(raw, dtype="<f2").astype(np.float32)


def decode_f32_np(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32).copy()


def decode_base_tensor_np(entry: Mapping[str, Any]) -> np.ndarray:
    shape = tuple(int(d) for d in entry["shape"])
    b64 = str(entry["b64"])
    arr = decode_f32_np(b64) if entry.get("dtype") == "f32" else decode_f16_np(b64).copy()
    return arr.reshape(shape)


# decoded base-model cache

_BASE_CACHE_LOCK = threading.Lock()
_DECODED_BASE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def parse_base_model_tensors(
    task_id: str,
    genome: Mapping[str, Any],
    supplied_payload: Mapping[str, Any] | None = None,
    *,
    policy_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    req_hash = str(
        (supplied_payload.get("base_hash") if exists(supplied_payload) else None)
        or genome.get("base_hash")
        or ""
    )
    if req_hash:
        with _BASE_CACHE_LOCK:
            cached = _DECODED_BASE_CACHE.get((task_id, req_hash))
        if exists(cached):
            return cached

    if exists(supplied_payload) and isinstance(supplied_payload.get("tensors"), Mapping):
        raw: Mapping[str, Any] = supplied_payload
    else:
        spec_dict = policy_spec
        if not exists(spec_dict):
            from .registry import get_task_spec

            spec_dict = get_task_spec(task_id).policy_spec
        if not spec_dict:
            raise ValueError(f"Task '{task_id}' has no PopuLoRA policy_spec.")
        _, _, raw = get_or_create_base_model(
            spec_dict,
            base_seed=int(genome.get("base_seed", 1) or 1),
            base_hash=str(genome.get("base_hash") or "") or None,
        )

    tensors_raw = raw.get("tensors") or {}
    decoded: dict[str, np.ndarray] = {}
    if isinstance(tensors_raw, Mapping):
        for name, entry in tensors_raw.items():
            if isinstance(entry, Mapping):
                decoded[str(name)] = decode_base_tensor_np(entry)

    out_bm = {
        "arch": str(raw.get("arch") or "gru_mlp"),
        "obs_dim": int(raw["obs_dim"]),
        "action_dim": int(raw["action_dim"]),
        "hidden_dim": int(raw.get("hidden_dim") or 128),
        "head_dim": int(raw.get("head_dim") or 128),
        "low_rank": int(raw.get("low_rank") or 8),
        "action_dist": str(raw.get("action_dist") or "squashed_gaussian"),
        "tensors": decoded,
    }

    resolved_hash = str(raw.get("base_hash") or req_hash)
    if resolved_hash:
        with _BASE_CACHE_LOCK:
            if len(_DECODED_BASE_CACHE) > 32:
                _DECODED_BASE_CACHE.clear()
            _DECODED_BASE_CACHE[(task_id, resolved_hash)] = out_bm
    return out_bm


# compiled policy runner

class CompiledPopuloraPolicy:
    """Fast NumPy PopuLoRA policy runner matching `sim_worker.js` for all architectures."""

    def __init__(
        self,
        base_model: Mapping[str, Any],
        genome: Mapping[str, Any],
        *,
        squash_output: bool | None = None,
    ) -> None:
        self.arch = str(base_model["arch"])
        obs_dim = int(base_model["obs_dim"])
        act_dim = int(base_model["action_dim"])
        hidden_dim = int(base_model["hidden_dim"])
        head_dim = int(base_model["head_dim"])
        action_dist = str(base_model.get("action_dist") or "squashed_gaussian")
        self.squash_output = default(squash_output, action_dist != "categorical")

        r = int(genome.get("low_rank") or base_model.get("low_rank") or 8)
        tensors: Mapping[str, np.ndarray] = base_model["tensors"]
        adapters = genome.get("adapters") if isinstance(genome.get("adapters"), Mapping) else {}

        def merge(
            path: str,
            out_d: int | None = None,
            in_d: int | None = None,
            has_bias: bool = True,
        ) -> tuple[np.ndarray, np.ndarray | None]:
            bw = tensors.get(f"{path}.weight")
            if exists(bw):
                w = (bw.reshape(out_d, in_d) if exists(out_d) and exists(in_d) else bw).copy()
            else:
                assert exists(out_d) and exists(in_d)
                w = np.zeros((out_d, in_d), dtype=np.float32)

            eff_out, eff_in = w.shape
            bb = tensors.get(f"{path}.bias") if has_bias else None
            b = bb.reshape(eff_out).copy() if exists(bb) else None

            ad = adapters.get(path.replace(".", "_")) if isinstance(adapters, Mapping) else None
            if isinstance(ad, Mapping) and ad.get("down") and ad.get("up"):
                down = decode_f16_np(str(ad["down"])).reshape(eff_in, r)
                up = decode_f16_np(str(ad["up"])).reshape(eff_out, r)
                w += (up @ down.T).astype(np.float32)
            return np.ascontiguousarray(w, dtype=np.float32), b

        self.hidden_dim = hidden_dim
        self._ones = np.ones((1,), dtype=np.float32)

        if self.arch == "weight_only_mlp":
            self.l0 = merge("l0", has_bias=False)
            self.l1 = merge("l1", has_bias=False)
            self.head = merge("head", has_bias=False)
            self._pad0 = np.ones((int(self.l0[0].shape[1]),), dtype=np.float32)
            self._pad1 = np.ones((int(self.l1[0].shape[1]),), dtype=np.float32)
            self._pad2 = np.ones((int(self.head[0].shape[1]),), dtype=np.float32)
            self.init_mem = np.zeros(hidden_dim, dtype=np.float32)
        elif self.arch == "mlp":
            self.enc0 = merge("encoder.0", hidden_dim, obs_dim, True)
            self.enc2 = merge("encoder.2", head_dim, hidden_dim, True)
            self.head = merge("head", act_dim, head_dim, True)
            self.init_mem = np.zeros(hidden_dim, dtype=np.float32)
        else:
            init_m = tensors.get("init_memory")
            self.init_mem = (
                init_m.reshape(-1)[:hidden_dim].copy()
                if exists(init_m)
                else np.zeros(hidden_dim, dtype=np.float32)
            )
            self.enc0 = merge("net.encoder.0", hidden_dim, obs_dim, True)
            self.enc2 = merge("net.encoder.2", hidden_dim, hidden_dim, True)
            self.ih = merge("net.cell.linear_ih", 3 * hidden_dim, hidden_dim, True)
            self.hh = merge("net.cell.linear_hh", 3 * hidden_dim, hidden_dim, False)
            self.dec0 = merge("net.decoder.0", head_dim, hidden_dim, True)
            self.dec2 = merge("net.decoder.2", act_dim, head_dim, True)

        self.mem = self.init_mem.copy()

    def reset(self) -> None:
        self.mem = self.init_mem.copy()

    def step(self, obs: Sequence[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)

        if self.arch == "weight_only_mlp":
            self._pad0[:-1] = x
            h0 = self.l0[0] @ self._pad0
            np.maximum(h0, 0.0, out=h0)
            self._pad1[:-1] = h0
            h1 = self.l1[0] @ self._pad1
            np.maximum(h1, 0.0, out=h1)
            self._pad2[:-1] = h1
            out = self.head[0] @ self._pad2
            return np.tanh(out) if self.squash_output else out

        if self.arch == "mlp":
            h = _linear_tanh(self.enc2, _linear_tanh(self.enc0, x))
            out = _linear(self.head, h)
            return np.tanh(out) if self.squash_output else out

        h_dim = self.hidden_dim
        enc = _linear_tanh(self.enc2, _linear_tanh(self.enc0, x))
        g_ih = _linear(self.ih, enc)
        g_hh = _linear(self.hh, self.mem)
        r_gate = _sigmoid(g_ih[:h_dim] + g_hh[:h_dim])
        z_gate = _sigmoid(g_ih[h_dim : 2 * h_dim] + g_hh[h_dim : 2 * h_dim])
        n_cand = np.tanh(g_ih[2 * h_dim :] + r_gate * g_hh[2 * h_dim :])
        self.mem = (1.0 - z_gate) * n_cand + z_gate * self.mem
        out = _linear(self.dec2, _linear_tanh(self.dec0, self.mem))
        return np.tanh(out) if self.squash_output else out


def compile_populora_numpy_policy(
    task_id: str,
    genome: Mapping[str, Any],
    *,
    policy_spec: Mapping[str, Any],
    base_model_payload: Mapping[str, Any] | None = None,
    squash_output: bool | None = None,
) -> Callable[[Sequence[float]], tuple[float, ...]]:
    """Compile a feedforward PopuLoRA genome into a fast NumPy action/logit callable."""
    bm = parse_base_model_tensors(task_id, genome, base_model_payload, policy_spec=policy_spec)
    runner = CompiledPopuloraPolicy(bm, genome, squash_output=squash_output)

    def fwd(obs: Sequence[float]) -> tuple[float, ...]:
        return tuple(float(v) for v in runner.step(obs))

    return fwd
