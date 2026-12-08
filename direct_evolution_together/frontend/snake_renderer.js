// Faithful 4x4 Grid Snake (ported from ~/dl/neat/train_snake.py) simulator & crisp 2D canvas renderer.
(function (global) {
  "use strict";

  const GRID_SIZE = 4;
  const MAX_LEN = GRID_SIZE * GRID_SIZE; // 16
  const MAX_STEPS = 40;
  const FPS = 8;
  const DT = 1.0 / FPS;

  const FOOD_REWARD = 1.0;
  const HIT_WALL_PENALTY = -5.0;
  const EXISTENCE_PENALTY = -0.01;

  // Direction order matches train_snake.py: 0=up, 1=right, 2=down, 3=left
  const DX = [0, 1, 0, -1];
  const DY = [-1, 0, 1, 0];
  const DIR_NAMES = ["up", "right", "down", "left"];

  const SOLVED_APPLES = 8.0;
  const SOLVED_RETURN = 7.0;
  const TIER_MID_APPLES = 2.0;
  const TIER_MID_RETURN = 0.5;
  const SEED_ROTATION_STRIDE = 4;
  const SEED_ROTATION_MOD = 1024;

  function snakeEvalSeedsForGeneration(gen) {
    const s0 = (Math.max(0, Math.floor(Number(gen) || 0)) * SEED_ROTATION_STRIDE) % SEED_ROTATION_MOD;
    return [s0, s0 + 1, s0 + 2, s0 + 3];
  }

  function snakeSharedSeedEnabled(envParams) {
    if (!envParams || typeof envParams !== "object" || envParams.shared_seed === undefined || envParams.shared_seed === null) {
      return true;
    }
    if (typeof envParams.shared_seed === "boolean") return envParams.shared_seed;
    const s = String(envParams.shared_seed).trim().toLowerCase();
    return !(s === "0" || s === "false" || s === "no" || s === "off");
  }

  function snakeIndividualSeedOffset(genome) {
    if (!genome || typeof genome !== "object") return 0;
    const rawUuid = String(genome.uuid || "").trim();
    if (rawUuid && /^[0-9a-fA-F]+/.test(rawUuid)) {
      const parsed = parseInt(rawUuid.slice(0, 8), 16);
      if (Number.isFinite(parsed)) {
        return ((parsed >>> 0) & 0xfff) * SEED_ROTATION_STRIDE;
      }
    }
    if (genome.id !== undefined && genome.id !== null) {
      const n = Math.abs(parseInt(genome.id, 10));
      if (Number.isFinite(n)) {
        return (n & 0xfff) * SEED_ROTATION_STRIDE;
      }
    }
    return 0;
  }

  function snakeEvalSeedsForGenome(baseSeeds, genome, envParams, respectSharedSeed = true) {
    const seeds = Array.isArray(baseSeeds) && baseSeeds.length
      ? baseSeeds.map((s) => Number(s) | 0)
      : [0, 1, 2, 3];
    if (!respectSharedSeed || snakeSharedSeedEnabled(envParams)) {
      return seeds;
    }
    const off = snakeIndividualSeedOffset(genome);
    return seeds.map((s) => s + off);
  }

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    };
  }

  function clampFinite(raw, fallback, lo, hi, roundInt = false) {
    const num = Number(raw);
    if (!Number.isFinite(num)) return fallback;
    const v = roundInt ? Math.round(num) : num;
    return Math.max(lo, Math.min(hi, v));
  }

  function resolveSnakeEnvParams(envParams) {
    const p = envParams && typeof envParams === "object" ? envParams : {};
    return {
      maxSteps: clampFinite(p.max_steps, MAX_STEPS, 16, 160, true),
      foodReward: clampFinite(p.food_reward, FOOD_REWARD, 0.1, 10.0),
      hitWallPenalty: clampFinite(p.hit_wall_penalty, HIT_WALL_PENALTY, -20.0, 0.0),
      existencePenalty: clampFinite(p.existence_penalty, EXISTENCE_PENALTY, -0.5, 0.1),
      sharedSeed: snakeSharedSeedEnabled(p),
    };
  }

  function snakeObsFromState(snake, food, direction, gridSize = GRID_SIZE) {
    const area = gridSize * gridSize;
    const obs = new Float32Array(3 * area + 4);
    if (food && food[0] >= 0 && food[0] < gridSize && food[1] >= 0 && food[1] < gridSize) {
      obs[food[1] * gridSize + food[0]] = 1.0;
    }
    if (snake && snake.length > 0) {
      const head = snake[0];
      if (head[0] >= 0 && head[0] < gridSize && head[1] >= 0 && head[1] < gridSize) {
        obs[area + head[1] * gridSize + head[0]] = 1.0;
      }
      for (let i = 1; i < snake.length; i++) {
        const seg = snake[i];
        if (seg[0] >= 0 && seg[0] < gridSize && seg[1] >= 0 && seg[1] < gridSize) {
          obs[2 * area + seg[1] * gridSize + seg[0]] = 1.0;
        }
      }
    }
    const d = ((direction | 0) % 4 + 4) % 4;
    obs[3 * area + d] = 1.0;
    return obs;
  }

  function snakeObsFromFrame(frame, gridSize = GRID_SIZE) {
    if (!frame || frame.length < 7) return new Float32Array(3 * gridSize * gridSize + 4);
    const food = [frame[0] | 0, frame[1] | 0];
    const dir = frame[2] | 0;
    const slen = frame[6] | 0;
    const snake = [];
    for (let i = 0; i < slen; i++) {
      const off = 7 + i * 2;
      if (off + 1 < frame.length) snake.push([frame[off] | 0, frame[off + 1] | 0]);
    }
    return snakeObsFromState(snake, food, dir, gridSize);
  }

  function snakeHeuristic(obs) {
    const g = GRID_SIZE;
    const area = g * g;
    let fx = 0;
    let fy = 0;
    let hx = 0;
    let hy = 0;
    const bodySet = new Set();
    for (let idx = 0; idx < area; idx++) {
      const x = idx % g;
      const y = (idx / g) | 0;
      if (obs[idx] > 0.5) {
        fx = x;
        fy = y;
      }
      if (obs[area + idx] > 0.5) {
        hx = x;
        hy = y;
      }
      if (obs[2 * area + idx] > 0.5) {
        bodySet.add(`${x},${y}`);
      }
    }
    let curDir = 0;
    for (let d = 0; d < 4; d++) {
      if (obs[3 * area + d] > 0.5) {
        curDir = d;
        break;
      }
    }

    let bestAct = curDir;
    let bestScore = -1e9;
    for (let act = 0; act < 4; act++) {
      const effDir = Math.abs(act - curDir) === 2 ? curDir : act;
      const nx = hx + DX[effDir];
      const ny = hy + DY[effDir];
      const oob = nx < 0 || nx >= g || ny < 0 || ny >= g;
      const hitBody = bodySet.has(`${nx},${ny}`);
      let score;
      if (oob || hitBody) {
        score = -1000.0;
      } else {
        const dist = Math.abs(nx - fx) + Math.abs(ny - fy);
        score = 100.0 - dist;
        if (Math.abs(act - curDir) === 2) score -= 0.1;
      }
      if (score > bestScore) {
        bestScore = score;
        bestAct = act;
      }
    }
    const logits = [0.0, 0.0, 0.0, 0.0];
    logits[bestAct] = 1.0;
    return logits;
  }

  function createSnakeSim(envParams = null, explicitMaxSteps = null) {
    const cfg = resolveSnakeEnvParams(envParams);
    const effMaxSteps =
      explicitMaxSteps !== null && explicitMaxSteps !== undefined && Number.isFinite(Number(explicitMaxSteps))
        ? Math.max(1, Math.min(160, Math.round(Number(explicitMaxSteps))))
        : cfg.maxSteps;

    const sim = {
      gridSize: GRID_SIZE,
      maxLen: MAX_LEN,
      maxSteps: effMaxSteps,
      foodReward: cfg.foodReward,
      hitWallPenalty: cfg.hitWallPenalty,
      existencePenalty: cfg.existencePenalty,
      rng: mulberry32(0),
      steps: 0,
      apples: 0,
      done: false,
      outcome: "playing",
      direction: 0,
      snake: [[0, 0]],
      food: [1, 0],

      randInt(n) {
        if (n <= 1) return 0;
        return Math.floor(this.rng() * n) % n;
      },

      placeFood(avoid = null) {
        const occ = new Set();
        for (let i = 0; i < this.snake.length; i++) {
          occ.add(`${this.snake[i][0]},${this.snake[i][1]}`);
        }
        let empty = [];
        for (let y = 0; y < this.gridSize; y++) {
          for (let x = 0; x < this.gridSize; x++) {
            if (!occ.has(`${x},${y}`)) empty.push([x, y]);
          }
        }
        if (!empty.length) return false;
        if (avoid && empty.length > 1) {
          const filtered = empty.filter((c) => c[0] !== avoid[0] || c[1] !== avoid[1]);
          if (filtered.length) empty = filtered;
        }
        this.food = empty[this.randInt(empty.length)];
        return true;
      },

      reset(seed = 0) {
        this.rng = mulberry32(seed >>> 0);
        this.steps = 0;
        this.apples = 0;
        this.done = false;
        this.outcome = "playing";
        const hx = this.randInt(this.gridSize);
        const hy = this.randInt(this.gridSize);
        this.snake = [[hx, hy]];
        this.direction = this.randInt(4);
        this.placeFood(null);
        return this.extractObs();
      },

      extractObs() {
        return snakeObsFromState(this.snake, this.food, this.direction, this.gridSize);
      },

      applyNudge(nudge) {
        if (this.done) return;
        if (nudge === "left") {
          this.direction = (this.direction + 3) % 4;
        } else if (nudge === "right") {
          this.direction = (this.direction + 1) % 4;
        } else if (nudge === "apple" || nudge === "up") {
          this.placeFood(this.food);
        }
      },

      step(action) {
        if (this.done) {
          return { obs: this.extractObs(), reward: 0.0, terminated: true, truncated: false, ateFood: false, won: false };
        }
        this.steps += 1;
        const act = ((action | 0) % 4 + 4) % 4;
        if (Math.abs(act - this.direction) !== 2) {
          this.direction = act;
        }

        const hx = this.snake[0][0];
        const hy = this.snake[0][1];
        const nx = hx + DX[this.direction];
        const ny = hy + DY[this.direction];

        const oob = nx < 0 || nx >= this.gridSize || ny < 0 || ny >= this.gridSize;
        const ateFood = !oob && nx === this.food[0] && ny === this.food[1];

        const occLen = ateFood ? this.snake.length : this.snake.length - 1;
        let selfCollision = false;
        if (!oob) {
          for (let i = 0; i < occLen; i++) {
            if (this.snake[i][0] === nx && this.snake[i][1] === ny) {
              selfCollision = true;
              break;
            }
          }
        }
        const terminated = oob || selfCollision;

        let won = false;
        if (!terminated) {
          const nextSnake = [[nx, ny]];
          const keepLen = ateFood ? this.snake.length : this.snake.length - 1;
          for (let i = 0; i < keepLen; i++) nextSnake.push(this.snake[i]);
          this.snake = nextSnake;
          if (ateFood) {
            this.apples += 1;
            won = this.snake.length >= this.maxLen;
            if (!won) this.placeFood(null);
          }
        }

        const truncated = this.steps >= this.maxSteps || won;
        let reward;
        if (terminated) {
          reward = this.hitWallPenalty;
          this.outcome = oob ? "wall" : "self";
        } else if (ateFood) {
          reward = this.foodReward;
          this.outcome = won ? "won" : truncated ? "timeout" : "playing";
        } else {
          reward = this.existencePenalty;
          this.outcome = truncated ? "timeout" : "playing";
        }
        this.done = terminated || truncated;
        return { obs: this.extractObs(), reward, terminated, truncated, ateFood, won };
      },

      captureFrame(cumRet, crashed = false) {
        const row = [
          this.food[0],
          this.food[1],
          this.direction,
          Math.round(cumRet * 100) / 100,
          this.apples,
          crashed ? 1 : 0,
          this.snake.length,
        ];
        for (let i = 0; i < this.snake.length; i++) {
          row.push(this.snake[i][0], this.snake[i][1]);
        }
        return row;
      },

      behaviorVec() {
        const denom = Math.max(1, this.gridSize - 1);
        const hx = this.snake[0][0];
        const hy = this.snake[0][1];
        const fx = this.food[0];
        const fy = this.food[1];
        return [
          Math.round((hx / denom) * 10000) / 10000,
          Math.round((hy / denom) * 10000) / 10000,
          Math.round((fx / denom) * 10000) / 10000,
          Math.round((fy / denom) * 10000) / 10000,
          Math.round(((fx - hx) / this.gridSize) * 10000) / 10000,
          Math.round(((fy - hy) / this.gridSize) * 10000) / 10000,
          Math.round((this.snake.length / this.maxLen) * 10000) / 10000,
          Math.round((this.direction / 3.0) * 10000) / 10000,
        ];
      },
    };
    return sim;
  }

  function argmax4(logits) {
    let bestI = 0;
    let bestV = Number(logits[0]);
    for (let i = 1; i < 4; i++) {
      const v = Number(logits[i]);
      if (v > bestV) {
        bestV = v;
        bestI = i;
      }
    }
    return bestI;
  }

  function snakeRolloutSim(policyFn, opts = {}) {
    const seed = Number(opts.seed ?? 0);
    const nudge = opts.nudge || null;
    const captureFrames = opts.captureFrames !== false;
    const stride = Math.max(1, Number(opts.poseStride ?? 1));
    const explicitSteps =
      opts.maxSteps !== undefined && opts.maxSteps !== null ? Number(opts.maxSteps) : null;
    const sim = createSnakeSim(opts.envParams || null, explicitSteps);
    const effMax = sim.maxSteps;
    let obs = sim.reset(seed);

    let totalRet = 0.0;
    const frames = captureFrames ? [sim.captureFrame(0.0, false)] : [];
    const trajSample = [sim.behaviorVec()];
    const nudgeStep = Math.min(6, Math.max(1, Math.floor(effMax / 6)));
    const trajStride = Math.max(1, Math.floor(effMax / 24));
    let crashed = false;
    let won = false;

    for (let stepIdx = 0; stepIdx < effMax; stepIdx++) {
      if (nudge && stepIdx === nudgeStep) {
        sim.applyNudge(nudge);
        obs = sim.extractObs();
      }
      const logits = policyFn(obs, stepIdx);
      const act = argmax4(logits);
      const res = sim.step(act);
      obs = res.obs;
      totalRet += res.reward;
      if (res.terminated) crashed = true;
      if (res.won) won = true;

      if ((stepIdx + 1) % trajStride === 0 && trajSample.length < 32) {
        trajSample.push(sim.behaviorVec());
      }
      if (captureFrames && (res.terminated || res.truncated || sim.steps === effMax || sim.steps % stride === 0)) {
        frames.push(sim.captureFrame(totalRet, res.terminated));
      }
      if (res.terminated || res.truncated) break;
    }

    return {
      task: "snake",
      grid_size: GRID_SIZE,
      seed,
      steps: sim.steps,
      max_steps: effMax,
      return: Math.round(totalRet * 100) / 100,
      apples: sim.apples,
      final_length: sim.snake.length,
      outcome: sim.outcome,
      won,
      crashed,
      pose_stride: stride,
      frames,
      traj_sample: trajSample,
      nudge,
    };
  }

  // --- Crisp 2D Canvas Renderers ---

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function parseFrame(frame) {
    if (!Array.isArray(frame) || frame.length < 7) {
      return { fx: 1, fy: 0, dir: 1, cumRet: 0, apples: 0, crashed: false, segs: [[0, 0]] };
    }
    const slen = Math.max(0, frame[6] | 0);
    const segs = [];
    for (let i = 0; i < slen; i++) {
      const off = 7 + i * 2;
      if (off + 1 < frame.length) segs.push([frame[off] | 0, frame[off + 1] | 0]);
    }
    return {
      fx: frame[0] | 0,
      fy: frame[1] | 0,
      dir: ((frame[2] | 0) % 4 + 4) % 4,
      cumRet: Number(frame[3] || 0),
      apples: frame[4] | 0,
      crashed: Boolean(frame[5]),
      segs: segs.length ? segs : [[0, 0]],
    };
  }

  function drawSnakeScene(ctx, w, h, rollout, frameIdx, maxSteps, opts = {}) {
    const gridSize = Number(rollout && rollout.grid_size) || GRID_SIZE;
    const frames = (rollout && Array.isArray(rollout.frames) && rollout.frames) || [];
    const idx = Math.max(0, Math.min(frames.length - 1, frameIdx | 0));
    const parsed = parseFrame(frames[idx]);
    const tiny = w <= 48;
    const compact = w < 220;
    const showHud = !tiny && opts.showHud !== false;
    const topSpace = showHud ? (compact ? 22 : 30) : (tiny ? 2 : 6);
    const padX = tiny ? 2 : (compact ? 10 : 18);
    const padBot = tiny ? 2 : (compact && showHud ? 18 : 14);

    // Deep obsidian background
    ctx.fillStyle = "#090a10";
    ctx.fillRect(0, 0, w, h);

    const availW = Math.max(16, w - padX * 2);
    const availH = Math.max(16, h - topSpace - padBot);
    const cell = Math.max(4, Math.floor(Math.min(availW, availH) / gridSize));
    const boardPx = cell * gridSize;
    const bx0 = Math.floor((w - boardPx) * 0.5);
    const by0 = Math.floor(topSpace + (availH - boardPx) * 0.5);

    const isWon = parsed.segs.length >= gridSize * gridSize;
    const borderColor = parsed.crashed ? "#f87171" : (isWon ? "#34d399" : "#2b3044");

    // Outer board container
    drawRoundedRect(ctx, bx0 - 2, by0 - 2, boardPx + 4, boardPx + 4, tiny ? 2 : 6);
    ctx.fillStyle = "#0e1018";
    ctx.fill();
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = tiny ? 1 : (parsed.crashed || isWon ? 2 : 1.5);
    ctx.stroke();

    // Grid cells
    const gap = tiny ? 0.6 : Math.max(1.5, cell * 0.055);
    for (let gy = 0; gy < gridSize; gy++) {
      for (let gx = 0; gx < gridSize; gx++) {
        const cx = bx0 + gx * cell + gap;
        const cy = by0 + gy * cell + gap;
        const cw = Math.max(2, cell - gap * 2);
        drawRoundedRect(ctx, cx, cy, cw, cw, tiny ? 1 : Math.max(2, cell * 0.14));
        ctx.fillStyle = ((gx + gy) & 1) === 0 ? "#141724" : "#171b2a";
        ctx.fill();
      }
    }

    // Optional subtle head-path breadcrumb trail on static preview cards
    if (opts.showTrail && frames.length > 1 && !tiny) {
      ctx.save();
      ctx.strokeStyle = "rgba(74, 222, 128, 0.28)";
      ctx.lineWidth = Math.max(1.5, cell * 0.12);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= idx; i++) {
        const fr = frames[i];
        if (!Array.isArray(fr) || fr.length < 9) continue;
        const tx = bx0 + (fr[7] + 0.5) * cell;
        const ty = by0 + (fr[8] + 0.5) * cell;
        if (!started) {
          ctx.moveTo(tx, ty);
          started = true;
        } else {
          ctx.lineTo(tx, ty);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // Apple (bright red matching train_snake.py)
    if (!isWon && parsed.fx >= 0 && parsed.fx < gridSize && parsed.fy >= 0 && parsed.fy < gridSize) {
      const acx = bx0 + (parsed.fx + 0.5) * cell;
      const acy = by0 + (parsed.fy + 0.5) * cell;
      const ar = Math.max(2, cell * (tiny ? 0.36 : 0.32));
      ctx.fillStyle = "#ef4444";
      ctx.beginPath();
      ctx.arc(acx, acy, ar, 0, Math.PI * 2);
      ctx.fill();
      if (!tiny) {
        ctx.fillStyle = "rgba(254, 202, 202, 0.72)";
        ctx.beginPath();
        ctx.arc(acx - ar * 0.28, acy - ar * 0.28, Math.max(1.2, ar * 0.25), 0, Math.PI * 2);
        ctx.fill();
        if (cell >= 24) {
          ctx.strokeStyle = "#4ade80";
          ctx.lineWidth = Math.max(1.5, cell * 0.05);
          ctx.beginPath();
          ctx.moveTo(acx, acy - ar * 0.85);
          ctx.quadraticCurveTo(acx + ar * 0.35, acy - ar * 1.25, acx + ar * 0.55, acy - ar * 0.95);
          ctx.stroke();
        }
      }
    }

    // Connected snake body connectors (bridges adjacent segments smoothly)
    const segs = parsed.segs;
    if (segs.length > 1) {
      ctx.save();
      ctx.strokeStyle = parsed.crashed ? "rgba(248, 113, 113, 0.55)" : "#19b355";
      ctx.lineWidth = Math.max(2, cell * (tiny ? 0.55 : 0.58));
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let i = 0; i < segs.length; i++) {
        const sx = bx0 + (segs[i][0] + 0.5) * cell;
        const sy = by0 + (segs[i][1] + 0.5) * cell;
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Snake segments (tail -> head)
    for (let i = segs.length - 1; i >= 0; i--) {
      const [sx, sy] = segs[i];
      const isHead = i === 0;
      const inset = tiny ? 0.8 : Math.max(2, cell * (isHead ? 0.11 : 0.17));
      const x0 = bx0 + sx * cell + inset;
      const y0 = by0 + sy * cell + inset;
      const sz = Math.max(2, cell - inset * 2);
      drawRoundedRect(ctx, x0, y0, sz, sz, tiny ? 1 : Math.max(3, cell * (isHead ? 0.22 : 0.2)));
      if (isHead) {
        ctx.fillStyle = parsed.crashed ? "#f87171" : "#4ade80";
      } else {
        const t = i / Math.max(1, segs.length - 1);
        const gCh = Math.round(206 - 58 * t);
        ctx.fillStyle = `rgb(22, ${gCh}, 90)`;
      }
      ctx.fill();

      if (isHead) {
        // White forward-facing strip faithfully inspired by train_snake.py lines 220-226
        const bar = Math.max(1.5, cell * 0.1);
        ctx.fillStyle = "#ffffff";
        if (parsed.dir === 0) {
          ctx.fillRect(x0 + sz * 0.14, y0, sz * 0.72, bar);
        } else if (parsed.dir === 1) {
          ctx.fillRect(x0 + sz - bar, y0 + sz * 0.14, bar, sz * 0.72);
        } else if (parsed.dir === 2) {
          ctx.fillRect(x0 + sz * 0.14, y0 + sz - bar, sz * 0.72, bar);
        } else {
          ctx.fillRect(x0, y0 + sz * 0.14, bar, sz * 0.72);
        }

        // Crisp eyes facing movement direction when large enough
        if (cell >= 24) {
          const cx = x0 + sz * 0.5;
          const cy = y0 + sz * 0.5;
          const fwd = sz * 0.16;
          const lat = sz * 0.2;
          const eyeR = Math.max(1.6, cell * 0.065);
          const dx = DX[parsed.dir];
          const dy = DY[parsed.dir];
          const px = -dy;
          const py = dx;
          ctx.fillStyle = "#090a10";
          for (const sgn of [-1, 1]) {
            ctx.beginPath();
            ctx.arc(cx + dx * fwd + px * lat * sgn, cy + dy * fwd + py * lat * sgn, eyeR, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
    }

    // Compact top HUD bar
    if (showHud) {
      const outcome = String((rollout && rollout.outcome) || "playing");
      const isFinal = idx >= frames.length - 1;
      const summary = opts.summary || null;
      if (compact) {
        // On compact grid cards, top-left (#slot) and top-right (return/apples) are rendered by DOM pills;
        // render the outcome/live status cleanly at bottom-left below the board with zero overlap.
        const applesVal = summary && typeof summary.mean_apples === "number" ? summary.mean_apples : parsed.apples;
        const tag = isFinal
          ? (outcome === "won" ? "WIN!" : outcome === "wall" ? "WALL" : outcome === "self" ? "SELF" : `${applesVal}a`)
          : `s${idx} \u00b7 ${parsed.apples}a`;
        const tagCol = outcome === "won"
          ? "#34d399"
          : (parsed.crashed ? "#f87171" : (applesVal >= TIER_MID_APPLES ? "#fbbf24" : "#94a3b8"));
        ctx.font = "600 9px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = tagCol;
        ctx.fillText(tag, bx0, h - 5);
      } else {
        const effMax = Number(maxSteps || (rollout && rollout.max_steps) || MAX_STEPS);
        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(
          `step ${idx}/${effMax}  \u00b7  apples ${parsed.apples}  \u00b7  len ${segs.length}/${gridSize * gridSize}  \u00b7  dir ${DIR_NAMES[parsed.dir]}`,
          padX,
          19
        );
        const retTxt = `ret ${parsed.cumRet >= 0 ? "+" : ""}${parsed.cumRet.toFixed(2)}`;
        ctx.fillStyle = parsed.cumRet >= SOLVED_RETURN ? "#34d399" : (parsed.cumRet >= TIER_MID_RETURN ? "#fbbf24" : "#cbd5e1");
        const tw = ctx.measureText(retTxt).width;
        ctx.fillText(retTxt, w - padX - tw, 19);
      }
    }
  }

  function renderSnakeStaticCanvas(canvas, rollout, summary, maxSteps) {
    if (!canvas || !rollout || !Array.isArray(rollout.frames) || !rollout.frames.length) return;
    const ctx = canvas.getContext("2d");
    const lastIdx = rollout.frames.length - 1;
    drawSnakeScene(ctx, canvas.width, canvas.height, rollout, lastIdx, maxSteps, {
      showTrail: true,
      showHud: true,
      summary,
    });
  }

  function renderSnakeLiveFrame(canvas, rollout, frameIdx, maxSteps) {
    if (!canvas || !rollout || !Array.isArray(rollout.frames) || !rollout.frames.length) return;
    const ctx = canvas.getContext("2d");
    drawSnakeScene(ctx, canvas.width, canvas.height, rollout, frameIdx, maxSteps, {
      showTrail: false,
      showHud: true,
    });
  }

  function renderSnakeLineageThumb(canvas, rollout, summary) {
    if (!canvas || !rollout || !Array.isArray(rollout.frames) || !rollout.frames.length) return;
    const ctx = canvas.getContext("2d");
    drawSnakeScene(ctx, canvas.width, canvas.height, rollout, rollout.frames.length - 1, MAX_STEPS, {
      showTrail: false,
      showHud: false,
      summary,
    });
  }

  const api = {
    GRID_SIZE,
    MAX_LEN,
    MAX_STEPS,
    FPS,
    DT,
    FOOD_REWARD,
    HIT_WALL_PENALTY,
    EXISTENCE_PENALTY,
    DX,
    DY,
    DIR_NAMES,
    SOLVED_APPLES,
    SOLVED_RETURN,
    TIER_MID_APPLES,
    TIER_MID_RETURN,
    SEED_ROTATION_STRIDE,
    SEED_ROTATION_MOD,
    mulberry32,
    resolveSnakeEnvParams,
    snakeEvalSeedsForGeneration,
    snakeSharedSeedEnabled,
    snakeIndividualSeedOffset,
    snakeEvalSeedsForGenome,
    snakeObsFromState,
    snakeObsFromFrame,
    snakeHeuristic,
    createSnakeSim,
    snakeRolloutSim,
    renderSnakeStaticCanvas,
    renderSnakeLiveFrame,
    renderSnakeLineageThumb,
  };

  global.DetSnakeRenderer = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof self !== "undefined" ? self : globalThis);
