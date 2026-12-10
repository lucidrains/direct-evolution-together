      const basePath = JSON.parse(document.getElementById("det-base-path").textContent) || "";
      const assetVer = JSON.parse(document.getElementById("det-asset-ver")?.textContent || "\"\"") || "";
      const ASSET_URLS = {
        cppnCore: `${basePath}/assets/cppn_core.js?v=${assetVer}`,
        cheetahRenderer: `${basePath}/assets/cheetah_renderer.js?v=${assetVer}`,
        lunarRenderer: `${basePath}/assets/lunar_renderer.js?v=${assetVer}`,
        snakeRenderer: `${basePath}/assets/snake_renderer.js?v=${assetVer}`,
        sceneCache: `${basePath}/assets/scene_cache.js?v=${assetVer}`,
        mujocoGl: `${basePath}/assets/mujoco_gl.js?v=${assetVer}`,
        networkViz: `${basePath}/assets/network_viz.js?v=${assetVer}`,
        deferredUi: `${basePath}/assets/deferred_ui.css?v=${assetVer}`,
      };
      const ASSET_KEY_BY_URL = new Map(Object.entries(ASSET_URLS).map(([k, v]) => [v, k]));

      // Explicit client-side registry tracking loaded vs. unloaded vs. loading state across all wire assets.
      const DetClientAssets = (() => {
        const categories = {
          scripts: new Map(),
          styles: new Map(),
          data: new Map(),
          wasm: new Map(),
          visualPacks: new Map(),
          physicsPacks: new Map(),
          baseModels: new Map(),
          goals: new Map(),
          individuals: new Map(),
        };
        const historyState = {
          status: "unloaded",
          loadedCount: 0,
          total_count: 0,
          offset: 0,
          has_more: false,
        };
        const listeners = new Set();

        function notify(evt) {
          for (const fn of listeners) {
            try { fn(evt); } catch {}
          }
        }

        function ensureEntry(category, key, meta = {}) {
          const map = categories[category];
          if (!map) throw new Error(`Unknown asset category: ${category}`);
          let rec = map.get(key);
          if (!rec) {
            rec = {
              status: "unloaded",
              url: meta.url || "",
              bytes: typeof meta.bytes === "number" ? meta.bytes : null,
              loadedAt: null,
              error: null,
              promise: null,
              value: undefined,
            };
            if (meta.sha256) rec.sha256 = meta.sha256;
            map.set(key, rec);
          } else {
            if (meta.url && !rec.url) rec.url = meta.url;
            if (typeof meta.bytes === "number") rec.bytes = meta.bytes;
            if (meta.sha256) rec.sha256 = meta.sha256;
          }
          return rec;
        }

        function register(category, key, meta = {}) {
          return ensureEntry(category, key, meta);
        }

        function getStatus(category, key) {
          const map = categories[category];
          if (!map || !map.has(key)) return "unloaded";
          return map.get(key).status;
        }

        function isLoaded(category, key) {
          return getStatus(category, key) === "loaded";
        }

        function markLoading(category, key, meta = {}) {
          const rec = ensureEntry(category, key, meta);
          if (rec.status !== "loaded") {
            rec.status = "loading";
            rec.error = null;
            notify({ category, key, status: "loading" });
          }
          return rec;
        }

        function markLoaded(category, key, meta = {}) {
          const rec = ensureEntry(category, key, meta);
          rec.status = "loaded";
          rec.error = null;
          if (!rec.loadedAt) rec.loadedAt = Date.now();
          if (meta.value !== undefined) rec.value = meta.value;
          notify({ category, key, status: "loaded" });
          return rec;
        }

        function markError(category, key, err) {
          const rec = ensureEntry(category, key);
          rec.status = "error";
          rec.error = err ? String(err.message || err) : "error";
          rec.promise = null;
          notify({ category, key, status: "error", error: rec.error });
          return rec;
        }

        function loadOnce(category, key, loaderFn, meta = {}) {
          const rec = ensureEntry(category, key, meta);
          if (rec.status === "loaded" && rec.value !== undefined) {
            return Promise.resolve(rec.value);
          }
          if (rec.promise) return rec.promise;
          rec.status = "loading";
          rec.error = null;
          notify({ category, key, status: "loading" });
          const p = Promise.resolve()
            .then(() => loaderFn())
            .then((val) => {
              rec.status = "loaded";
              rec.loadedAt = Date.now();
              rec.value = val;
              if (val && typeof val.byteLength === "number") rec.bytes = val.byteLength;
              notify({ category, key, status: "loaded" });
              return val;
            })
            .catch((err) => {
              rec.status = "error";
              rec.error = err ? String(err.message || err) : "load failed";
              rec.promise = null;
              notify({ category, key, status: "error", error: rec.error });
              throw err;
            });
          rec.promise = p;
          return p;
        }

        function setGoalState(goalName, patch = {}) {
          if (!goalName) return null;
          const prev = categories.goals.get(goalName) || {
            stubLoaded: false,
            genomes_loaded: false,
            adaptersLoaded: false,
            evalsLoaded: false,
            lineageActiveLoaded: false,
            lineageAllLoaded: false,
            generation: 0,
          };
          const next = { ...prev, ...patch };
          categories.goals.set(goalName, next);
          notify({ category: "goals", key: goalName, state: next });
          return next;
        }

        function getGoalState(goalName) {
          return categories.goals.get(goalName) || null;
        }

        function syncGoalSnapshot(goal) {
          if (!goal || !goal.name) return;
          const genomes = Array.isArray(goal.genomes) ? goal.genomes : [];
          const genomesLoaded = goal.genomes_loaded !== false;
          let payloadCount = 0;
          for (let i = 0; i < genomes.length; i++) {
            const g = genomes[i];
            if (!g || typeof g !== "object") continue;
            const hasP = Array.isArray(g.weights) || (
              g.kind === "populora" && g.adapters && typeof g.adapters === "object" && Object.keys(g.adapters).length > 0
            );
            if (hasP) payloadCount += 1;
            const indKey = String(g.uuid || `${goal.name}:g${goal.generation}:${i}`);
            categories.individuals.set(indKey, {
              status: hasP ? "loaded" : "unloaded",
              hasPayload: Boolean(hasP),
              kind: g.kind || "cppn",
              goal: goal.name,
              generation: Number(goal.generation || 0),
            });
          }
          const adaptersLoaded = genomesLoaded && (
            genomes.length === 0
              ? Boolean(goal.genomes_adapters_loaded)
              : payloadCount === genomes.length
          );
          const lineageArr = Array.isArray(goal.lineage) ? goal.lineage : [];
          const lineageActiveLoaded = goal.lineage_loaded !== false && lineageArr.length > 0;
          setGoalState(goal.name, {
            stubLoaded: true,
            genomes_loaded: genomesLoaded,
            adaptersLoaded,
            hydratedIndividuals: payloadCount,
            population_size: Number(goal.population_size || genomes.length || 0),
            lineageActiveLoaded,
            lineageAllLoaded: Boolean(goal._lineageFull),
            generation: Number(goal.generation || 0),
          });
        }

        function setHistoryState(patch = {}) {
          Object.assign(historyState, patch);
          notify({ category: "history", state: { ...historyState } });
        }

        function getHistoryState() {
          return { ...historyState };
        }

        function serializeAssetMap(map) {
          const out = {};
          for (const [k, v] of map.entries()) {
            out[k] = {
              status: v.status,
              url: v.url || undefined,
              bytes: v.bytes !== null ? v.bytes : undefined,
              loadedAt: v.loadedAt || undefined,
              error: v.error || undefined,
            };
          }
          return out;
        }

        function snapshot() {
          const assetCats = ["scripts", "styles", "data", "wasm", "visualPacks", "physicsPacks", "baseModels"];
          let loadedCount = 0;
          let unloadedCount = 0;
          let loadingCount = 0;
          for (const c of assetCats) {
            for (const rec of categories[c].values()) {
              if (rec.status === "loaded") loadedCount += 1;
              else if (rec.status === "loading") loadingCount += 1;
              else if (rec.status === "unloaded") unloadedCount += 1;
            }
          }
          let indLoaded = 0;
          let indUnloaded = 0;
          for (const rec of categories.individuals.values()) {
            if (rec.hasPayload) indLoaded += 1;
            else indUnloaded += 1;
          }
          const goalsOut = {};
          for (const [gName, gState] of categories.goals.entries()) {
            goalsOut[gName] = { ...gState };
          }
          return {
            summary: { loadedCount, loadingCount, unloadedCount },
            scripts: serializeAssetMap(categories.scripts),
            styles: serializeAssetMap(categories.styles),
            data: serializeAssetMap(categories.data),
            wasm: serializeAssetMap(categories.wasm),
            visualPacks: serializeAssetMap(categories.visualPacks),
            physicsPacks: serializeAssetMap(categories.physicsPacks),
            baseModels: serializeAssetMap(categories.baseModels),
            goals: goalsOut,
            individuals: {
              loadedCount: indLoaded,
              unloadedCount: indUnloaded,
              totalTracked: indLoaded + indUnloaded,
            },
            history: { ...historyState },
          };
        }

        return {
          register,
          getStatus,
          isLoaded,
          markLoading,
          markLoaded,
          markError,
          loadOnce,
          setGoalState,
          getGoalState,
          syncGoalSnapshot,
          setHistoryState,
          getHistoryState,
          onChange(fn) {
            listeners.add(fn);
            return () => listeners.delete(fn);
          },
          snapshot,
        };
      })();
      if (typeof window !== "undefined") window.DetClientAssets = DetClientAssets;

      for (const [k, url] of Object.entries(ASSET_URLS)) {
        if (k === "deferredUi") DetClientAssets.register("styles", k, { url });
        else DetClientAssets.register("scripts", k, { url });
      }
      DetClientAssets.markLoaded("data", "leanTaskSpecs", { value: true });
      DetClientAssets.register("data", "fullTaskSpecs", { url: `${basePath}/api/config/?task_specs=1` });

      const loadedAssetScripts = new Map();
      function ensureAssetScript(url, keyHint = "") {
        if (!url) return Promise.resolve();
        const key = keyHint || ASSET_KEY_BY_URL.get(url) || url;
        if (loadedAssetScripts.has(url)) return loadedAssetScripts.get(url);
        const p = DetClientAssets.loadOnce("scripts", key, () => new Promise((resolve, reject) => {
          const s = document.createElement("script");
          s.src = url;
          s.async = true;
          s.onload = () => resolve(true);
          s.onerror = () => {
            loadedAssetScripts.delete(url);
            reject(new Error(`Failed to load ${url}`));
          };
          document.head.appendChild(s);
        }), { url });
        loadedAssetScripts.set(url, p);
        return p;
      }

      function ensureDeferredUiStyles() {
        const url = ASSET_URLS.deferredUi;
        if (!url || DetClientAssets.isLoaded("styles", "deferredUi")) return Promise.resolve(true);
        return DetClientAssets.loadOnce("styles", "deferredUi", () => new Promise((resolve) => {
          const link = document.createElement("link");
          link.rel = "stylesheet";
          link.href = url;
          link.onload = () => resolve(true);
          link.onerror = () => resolve(false);
          document.head.appendChild(link);
        }), { url });
      }

      function makeGlobalScriptLoader(globalName, assetKey) {
        return function () {
          if (window[globalName]) {
            DetClientAssets.markLoaded("scripts", assetKey, { url: ASSET_URLS[assetKey], value: true });
            return Promise.resolve(true);
          }
          return ensureAssetScript(ASSET_URLS[assetKey], assetKey);
        };
      }

      const ensureCppnCore = makeGlobalScriptLoader("DetCppnCore", "cppnCore");
      const ensureCheetahRenderer = makeGlobalScriptLoader("DetCheetahRenderer", "cheetahRenderer");
      const ensureLunarRenderer = makeGlobalScriptLoader("DetLunarRenderer", "lunarRenderer");
      const ensureSnakeRenderer = makeGlobalScriptLoader("DetSnakeRenderer", "snakeRenderer");
      const ensureSceneCache = makeGlobalScriptLoader("DetSceneCache", "sceneCache");

      function ensureNetworkViz() {
        if (window.DetNetworkViz) {
          DetClientAssets.markLoaded("scripts", "networkViz", { url: ASSET_URLS.networkViz, value: true });
          return Promise.resolve(true);
        }
        return ensureCppnCore().then(() => {
          if (!window.DetCppnCore) {
            loadedAssetScripts.delete(ASSET_URLS.cppnCore);
            const err = new Error("DetCppnCore failed to initialize");
            DetClientAssets.markError("scripts", "cppnCore", err);
            throw err;
          }
          if (window.DetNetworkViz) {
            DetClientAssets.markLoaded("scripts", "networkViz", { url: ASSET_URLS.networkViz, value: true });
            return true;
          }
          return ensureAssetScript(ASSET_URLS.networkViz, "networkViz").then(() => {
            if (!window.DetNetworkViz) {
              loadedAssetScripts.delete(ASSET_URLS.networkViz);
              const err = new Error("DetNetworkViz failed to initialize");
              DetClientAssets.markError("scripts", "networkViz", err);
              throw err;
            }
            return true;
          });
        });
      }
      const wsViaProxy = Boolean(JSON.parse(document.getElementById("det-ws-via-proxy").textContent));
      const roomName = JSON.parse(document.getElementById("det-room-name").textContent);
      const isPrivateRoom = Boolean(JSON.parse(document.getElementById("det-is-private").textContent));
      const evolveToken = JSON.parse(document.getElementById("det-evolve-token").textContent) || "";
      let canEvolveNow = Boolean(evolveToken);
      const initialGoal = JSON.parse(document.getElementById("det-initial-goal").textContent);
      let pendingInitialInd = String(JSON.parse(document.getElementById("det-initial-ind")?.textContent || '""') || "").trim().toLowerCase();
      const initialEnvParams = JSON.parse(document.getElementById("det-initial-env-params")?.textContent || "{}") || {};
      const initialTask = JSON.parse(document.getElementById("det-initial-task").textContent) || "image";
      const taskSpecs = JSON.parse(document.getElementById("det-task-specs").textContent) || {};
      const crowdConfig = JSON.parse(document.getElementById("det-crowd-config")?.textContent || "{}") || {};
      const mujocoWasmUrl = JSON.parse(document.getElementById("det-mujoco-wasm-url").textContent) || "";
      const roomHasWorker = Boolean(JSON.parse(document.getElementById("det-room-has-worker").textContent));
      DetClientAssets.register("wasm", "simWorker:0", { url: `${basePath}/assets/sim_worker.js?v=${assetVer}` });
      DetClientAssets.register("wasm", "mujocoWasm", { url: mujocoWasmUrl });
      DetClientAssets.register("wasm", "halfCheetahXml", { url: `${basePath}/assets/half_cheetah.xml?v=${assetVer}` });
      (function registerSceneAssetsFromSpecs() {
        const registerManifest = (m) => {
          if (!m || !m.scene_id) return;
          if (m.visual_asset) {
            const vVer = String(m.visual_sha256 || "").slice(0, 12);
            DetClientAssets.register("visualPacks", m.scene_id, {
              url: `${basePath}/assets/${m.visual_asset}${vVer ? `?v=${vVer}` : ""}`,
              sha256: m.visual_sha256 || "",
            });
          }
          if (m.physics_asset) {
            const pVer = String(m.physics_sha256 || "").slice(0, 12);
            DetClientAssets.register("physicsPacks", m.scene_id, {
              url: `${basePath}/assets/${m.physics_asset}${pVer ? `?v=${pVer}` : ""}`,
              sha256: m.physics_sha256 || "",
            });
          }
        };
        for (const sp of Object.values(taskSpecs)) {
          if (!sp || typeof sp !== "object") continue;
          if (sp.scene_manifest) registerManifest(sp.scene_manifest);
          if (sp.variants && typeof sp.variants === "object") {
            for (const vv of Object.values(sp.variants)) {
              if (vv && vv.scene_manifest) registerManifest(vv.scene_manifest);
            }
          }
        }
      })();
      if (Object.values(taskSpecs).every((sp) => !sp || !sp.is_lean)) {
        DetClientAssets.markLoaded("data", "fullTaskSpecs", { value: taskSpecs });
      }
      function ensureFullTaskSpecs() {
        if (DetClientAssets.isLoaded("data", "fullTaskSpecs")) {
          return Promise.resolve(taskSpecs);
        }
        const url = `${basePath}/api/config/?task_specs=1`;
        return DetClientAssets.loadOnce("data", "fullTaskSpecs", async () => {
          const res = await fetch(url, { cache: "no-cache" });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.ok || !data.task_specs || typeof data.task_specs !== "object") {
            throw new Error("Failed to hydrate full task specs");
          }
          for (const [k, fullSpec] of Object.entries(data.task_specs)) {
            if (taskSpecs[k] && typeof taskSpecs[k] === "object") {
              Object.assign(taskSpecs[k], fullSpec);
              delete taskSpecs[k].is_lean;
            } else {
              taskSpecs[k] = fullSpec;
            }
          }
          return taskSpecs;
        }, { url });
      }
      let simExecutionMode = localStorage.getItem("det_sim_mode") === "server" ? "server" : "client";
      let simEngineStatus = simExecutionMode === "server" ? "server" : "client-ready";
      const initialPop = Math.max(3, Math.min(10000, Number(JSON.parse(document.getElementById("det-initial-pop").textContent)) || 30));
      const initialMinVotes = Math.max(1, Math.min(1024, Number(JSON.parse(document.getElementById("det-initial-min-votes").textContent)) || 20));
      const initialMinVotesExplicit = Boolean(JSON.parse(document.getElementById("det-initial-min-votes-explicit").textContent));
      const defaultMinVotes = Math.max(1, Math.min(1024, Number(JSON.parse(document.getElementById("det-default-min-votes").textContent)) || 20));
      const initialMaxVotes = Math.max(1, Math.min(256, Number(JSON.parse(document.getElementById("det-initial-max-votes").textContent)) || 20));
      const initialMutSigma = Math.max(0.05, Math.min(1.0, Number(JSON.parse(document.getElementById("det-initial-sigma").textContent)) || 0.30));
      const initialEliteFrac = Math.max(0.0, Math.min(0.5, Number(JSON.parse(document.getElementById("det-initial-elite").textContent)) ?? 0.20));
      const initialCrossoverRate = Math.max(0.0, Math.min(1.0, Number(JSON.parse(document.getElementById("det-initial-crossover").textContent)) ?? 0.75));
      const initialBroodSize = Math.max(1, Math.min(8, Number(JSON.parse(document.getElementById("det-initial-brood").textContent)) || 1));
      const initialIslandRaw = JSON.parse(document.getElementById("det-initial-island").textContent) || "";
      const initialIslandConfig = JSON.parse(document.getElementById("det-initial-island-config").textContent) || {};
      const islandOptions = JSON.parse(document.getElementById("det-island-options").textContent) || {};
      const selectedIslandByGoal = new Map();
      let pendingIslandSwitch = null;
      let islandToastTimer = null;
      const baseDocumentTitle = document.title;

      function islandHue(iid) {
        return Math.round((Math.max(0, Number(iid) || 0) * 137.508 + 195) % 360);
      }

      function getGoalIslandId(goalOrName) {
        if (goalOrName && typeof goalOrName === "object") {
          return Math.max(0, Number(goalOrName.island_id || 0));
        }
        if (typeof goalOrName === "string" && typeof goalsByName !== "undefined") {
          const g = goalsByName.get(goalOrName);
          if (g) return Math.max(0, Number(g.island_id || 0));
          if (selectedIslandByGoal.has(goalOrName)) return Math.max(0, Number(selectedIslandByGoal.get(goalOrName) || 0));
        }
        return 0;
      }

      function getGoalNumIslands(goal) {
        if (!goal || typeof goal !== "object") return 1;
        return Math.max(
          1,
          Number(goal.num_islands || (goal.island_config && goal.island_config.num_islands) || 1)
        );
      }

      function islandScopePrefix(goalName, generation, islandId = getGoalIslandId(goalName)) {
        return islandId > 0 ? `${goalName}#${islandId}:${generation}:` : `${goalName}:${generation}:`;
      }
      const csrfToken = document.querySelector('meta[name="csrf-token"]')?.getAttribute("content") || "";
      const CANVAS_SIZE = 64;
      const CONTROL_CARD_SIZE = 160;
      const LINEAGE_CANVAS_SIZE = 32;
      const FULLSCREEN_CANVAS_SIZE = 512;
      const FULLSCREEN_SIM_WIDTH = 512;
      const FULLSCREEN_SIM_HEIGHT = 340;
      const supportsGzip = typeof DecompressionStream === "function";
      const coordCache = new Map();

      function syncHeaderHeightVar() {
        const hdr = document.querySelector("header");
        if (!hdr) return;
        const h = Math.max(48, Math.round(hdr.getBoundingClientRect().height));
        document.documentElement.style.setProperty("--header-h", `${h}px`);
      }
      syncHeaderHeightVar();
      if (typeof ResizeObserver === "function") {
        const hdrEl = document.querySelector("header");
        if (hdrEl) new ResizeObserver(syncHeaderHeightVar).observe(hdrEl);
      }
      window.addEventListener("resize", syncHeaderHeightVar);

      function getTaskSpec(taskId) {
        return taskSpecs[taskId] || taskSpecs.image || {
          task: "image",
          kind: "image",
          label: "Image (Picbreeder)",
          default_pop_size: 30,
          max_pop_size: 1024,
          default_min_votes: 0,
        };
      }

      function populateTaskSelects() {
        const isTaskEnabled = (k) => taskSpecs[k] && taskSpecs[k].enabled !== false;
        let keys = Object.keys(taskSpecs)
          .filter(isTaskEnabled)
          .sort((a, b) => (taskSpecs[a].lobby_order ?? 99) - (taskSpecs[b].lobby_order ?? 99));
        if (!keys.length && taskSpecs.image) keys = ["image"];
        if (!keys.length) return;
        ["empty-task-select", "new-room-task"].forEach((id) => {
          const sel = document.getElementById(id);
          if (!sel) return;
          const cur = sel.value;
          sel.replaceChildren();
          for (const k of keys) {
            const opt = document.createElement("option");
            opt.value = k;
            opt.textContent = taskSpecs[k].label || k;
            sel.appendChild(opt);
          }
          if (cur && keys.includes(cur)) sel.value = cur;
        });
      }
      populateTaskSelects();

      function goalTaskId(goal) {
        return (goal && goal.task && taskSpecs[goal.task]) ? goal.task : "image";
      }

      function isControlGoal(goal) {
        return getTaskSpec(goalTaskId(goal)).kind === "control";
      }

      function isSceneTask(taskId) {
        return Boolean(getTaskSpec(taskId).scene_manifest);
      }

      function isWasmSimTask(taskId) {
        return taskId === "halfcheetah" || isSceneTask(taskId);
      }

      function isPopuloraTask(taskId) {
        return getTaskSpec(taskId).genome_kind === "populora";
      }

      function hasGenomePayload(genome) {
        if (!genome || typeof genome !== "object") return false;
        if (Array.isArray(genome.weights)) return true;
        if (genome.kind === "populora" && genome.adapters && typeof genome.adapters === "object") {
          return Array.isArray(genome.adapters) ? genome.adapters.length > 0 : Object.keys(genome.adapters).length > 0;
        }
        return false;
      }

      const SHORT_UUID_RE = /^[0-9a-f]{8}$/;
      function getIndividualUuid(obj) {
        if (!obj || typeof obj !== "object") return "";
        const raw = String(obj.uuid || "").trim().toLowerCase();
        return SHORT_UUID_RE.test(raw) ? raw : "";
      }

      function individualPermalinkPath(indUuid) {
        const clean = String(indUuid || "").trim().toLowerCase();
        if (!SHORT_UUID_RE.test(clean)) return "";
        if (isPrivateRoom && roomName && roomName !== "lobby") {
          return `${basePath}/p/${encodeURIComponent(roomName)}/i/${clean}/`;
        }
        return `${basePath}/i/${clean}/`;
      }

      function individualPermalinkUrl(indUuid) {
        const rel = individualPermalinkPath(indUuid);
        return rel ? `${window.location.origin}${rel}` : "";
      }

      function matchHyperparamOption(hSpec, rawVal) {
        const norm = String(rawVal ?? "").trim().toLowerCase().replace(/-/g, "_");
        if (!norm || !Array.isArray(hSpec.options)) return "";
        for (const opt of hSpec.options) {
          const val = String(opt.value || "").trim().toLowerCase();
          const aliases = Array.isArray(opt.aliases) ? opt.aliases.map((a) => String(a).trim().toLowerCase()) : [];
          if (norm === val || aliases.includes(norm)) return val;
        }
        return "";
      }

      function resolveTaskVariantParams(taskId, envParams = null) {
        const spec = getTaskSpec(taskId);
        let merged = spec.env_params ? { ...spec.env_params } : {};
        const ov = (envParams && typeof envParams === "object") ? envParams : {};
        const hSpecs = Array.isArray(spec.hyperparam_specs) ? spec.hyperparam_specs : [];
        if (spec.variants && typeof spec.variants === "object") {
          for (const h of hSpecs) {
            const keys = [h.key, ...(Array.isArray(h.aliases) ? h.aliases : [])].filter(Boolean);
            const raw = keys.map((k) => ov[k]).find((v) => v !== undefined && v !== null && v !== "")
              ?? merged[h.key]
              ?? h.default;
            const matched = matchHyperparamOption(h, raw);
            if (matched && spec.variants[matched]) {
              merged = { ...merged, ...spec.variants[matched] };
              break;
            }
          }
        }
        for (const h of hSpecs) {
          const keys = [h.key, ...(Array.isArray(h.aliases) ? h.aliases : [])].filter(Boolean);
          const raw = keys.map((k) => ov[k]).find((v) => v !== undefined && v !== null && v !== "");
          if (raw === undefined) continue;
          const hType = String(h.type || "select").toLowerCase();
          if (hType === "select") {
            const matched = matchHyperparamOption(h, raw);
            if (matched) merged[h.key] = matched;
          } else if (hType === "float" || hType === "number" || hType === "int") {
            let num = Number(raw);
            if (Number.isFinite(num)) {
              if (typeof h.min === "number") num = Math.max(h.min, num);
              if (typeof h.max === "number") num = Math.min(h.max, num);
              merged[h.key] = hType === "int" ? Math.round(num) : Math.round(num * 10000) / 10000;
            }
          } else if (hType === "bool") {
            merged[h.key] = raw === true || raw === "true" || raw === "1";
          }
        }
        return merged;
      }

      function resolveSceneManifest(taskId, envParams = null) {
        const spec = getTaskSpec(taskId);
        const resolved = resolveTaskVariantParams(taskId, envParams);
        if (resolved && resolved.scene_manifest) return resolved.scene_manifest;
        if (spec.variants && typeof spec.variants === "object") {
          for (const [vk, vv] of Object.entries(spec.variants)) {
            if (vv && vv.scene_id && resolved && resolved.scene_id === vv.scene_id && vv.scene_manifest) {
              return vv.scene_manifest;
            }
            if (resolved && Object.values(resolved).includes(vk) && vv && vv.scene_manifest) {
              return vv.scene_manifest;
            }
          }
        }
        return spec.scene_manifest || null;
      }

      function resolveSceneKey(taskId, envParams = null) {
        const manifest = resolveSceneManifest(taskId, envParams);
        if (manifest && manifest.scene_id) return String(manifest.scene_id);
        const spec = getTaskSpec(taskId);
        return String(spec.scene_id || taskId);
      }

      function lunarEvalSeedsForGen(gen) {
        const s0 = (Math.max(0, Number(gen) || 0) * 3) % 60;
        return [s0, s0 + 1, s0 + 2];
      }

      function snakeEvalSeedsForGen(gen) {
        const s0 = (Math.max(0, Number(gen) || 0) * 4) % 1024;
        return [s0, s0 + 1, s0 + 2, s0 + 3];
      }

      function snakeSharedSeedEnabled(envParams = null) {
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
            return ((parsed >>> 0) & 0xfff) * 4;
          }
        }
        if (genome.id !== undefined && genome.id !== null) {
          const n = Math.abs(parseInt(genome.id, 10));
          if (Number.isFinite(n)) return (n & 0xfff) * 4;
        }
        return 0;
      }

      function effectiveSeedsForGenome(taskId, baseSeeds, genome, envParams = null, respectSharedSeed = true) {
        const seeds = Array.isArray(baseSeeds) && baseSeeds.length ? baseSeeds.map((s) => Number(s) | 0) : [0, 1];
        if (taskId === "snake" && respectSharedSeed && !snakeSharedSeedEnabled(envParams)) {
          const off = snakeIndividualSeedOffset(genome);
          return seeds.map((s) => s + off);
        }
        return seeds;
      }

      function goalEvalSeeds(taskId, goal = null) {
        if (taskId === "lunarlander") {
          const g = goal || goalsByName.get(activeGoalName) || null;
          return lunarEvalSeedsForGen(g ? g.generation : 0);
        }
        if (taskId === "snake") {
          const g = goal || goalsByName.get(activeGoalName) || null;
          return snakeEvalSeedsForGen(g ? g.generation : 0);
        }
        return null;
      }

      function evalTaskCacheKey(taskId, envParams = null, evalSeeds = null) {
        if (taskId === "lunarlander") {
          const sKey = Array.isArray(evalSeeds) && evalSeeds.length ? evalSeeds.join(",") : "0,1,2";
          const ep = envParams && typeof envParams === "object"
            ? `${envParams.gravity ?? -10}:${envParams.enable_wind ? 1 : 0}:${envParams.wind_power ?? 15}:${envParams.turbulence_power ?? 1.5}`
            : "";
          return ep ? `${taskId}@${sKey}@${ep}` : `${taskId}@${sKey}`;
        }
        if (taskId === "snake") {
          const sKey = Array.isArray(evalSeeds) && evalSeeds.length ? evalSeeds.join(",") : "0,1,2,3";
          const ss = snakeSharedSeedEnabled(envParams) ? 1 : 0;
          const ep = envParams && typeof envParams === "object"
            ? `${envParams.max_steps ?? 40}:${envParams.food_reward ?? 1}:${envParams.hit_wall_penalty ?? -5}:${envParams.existence_penalty ?? -0.01}:${ss}`
            : `40:1:-5:-0.01:${ss}`;
          return `${taskId}@${sKey}@${ep}`;
        }
        if (!isSceneTask(taskId)) return taskId;
        const sceneKey = resolveSceneKey(taskId, envParams);
        return sceneKey && sceneKey !== taskId ? `${taskId}@${sceneKey}` : taskId;
      }

      function isGoalSharded(goal) {
        if (!goal) return false;
        const spec = getTaskSpec(goalTaskId(goal));
        const crowdActive = Boolean(spec.crowd_contribute && crowdConfig.enabled);
        if (!crowdActive) return false;
        if (goal.genomes_sharded === true) return true;
        const pop = typeof goal.population_size === "number"
          ? goal.population_size
          : (goal.genomes ? goal.genomes.length : 0);
        const thresh = Number(goal.crowd_shard_threshold || spec.crowd_shard_threshold || 16);
        return Boolean(spec.sim_phase_enabled && pop > thresh);
      }

      // Rendered images are content-addressed so elites and page reloads reuse them.
      const RENDER_CACHE_DB = "det-render-cache-v1";
      const RENDER_CACHE_STORE = "images";
      const RENDER_CACHE_MAX = 4096;
      const IMAGE_MEMORY_MAX = 900;
      const LARGE_IMAGE_MEMORY_MAX = 6;
      const imageMemory = new Map();
      const largeImageMemory = new Map();
      const genomeFingerprints = new WeakMap();
      const pendingImageWrites = new Map();
      let imageFlushTimer = null;
      let renderDbPromise = null;
      let renderDbDisabled = false;

      function hashText(text, seed) {
        let h = seed >>> 0;
        for (let i = 0; i < text.length; i++) {
          h ^= text.charCodeAt(i);
          h = Math.imul(h, 16777619) >>> 0;
        }
        return h >>> 0;
      }

      function genomeFingerprint(genome) {
        if (!genome || typeof genome !== "object") return "0";
        const memo = genomeFingerprints.get(genome);
        if (memo) return memo;
        if (genome.kind === "populora") {
          const fp = genome.hash
            ? String(genome.hash).slice(0, 16)
            : (window.DetCppnCore && typeof window.DetCppnCore.genomeFingerprint === "function"
                ? window.DetCppnCore.genomeFingerprint(genome)
                : `pl_${genome.id || 0}`);
          genomeFingerprints.set(genome, fp);
          return fp;
        }
        const w = Array.isArray(genome.weights) ? genome.weights : [];
        const b = Array.isArray(genome.biases) ? genome.biases : [];
        const a = Array.isArray(genome.activations) ? genome.activations : [];
        const text = w.join(",") + "|" + b.join(",") + "|" + a.join(",");
        const fp =
          hashText(text, 0x811c9dc5).toString(16).padStart(8, "0") +
          hashText(text, 0x9e3779b9).toString(16).padStart(8, "0");
        genomeFingerprints.set(genome, fp);
        return fp;
      }

      function openRenderDb() {
        if (renderDbPromise) return renderDbPromise;
        renderDbPromise = new Promise((resolve) => {
          if (!("indexedDB" in window)) {
            renderDbDisabled = true;
            resolve(null);
            return;
          }
          let req;
          try {
            req = indexedDB.open(RENDER_CACHE_DB, 1);
          } catch (_) {
            renderDbDisabled = true;
            resolve(null);
            return;
          }
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains(RENDER_CACHE_STORE)) {
              const store = db.createObjectStore(RENDER_CACHE_STORE, { keyPath: "key" });
              store.createIndex("createdAt", "createdAt");
            }
          };
          req.onsuccess = () => {
            const db = req.result;
            db.onversionchange = () => db.close();
            resolve(db);
            pruneRenderCache(db);
          };
          req.onerror = () => {
            renderDbDisabled = true;
            resolve(null);
          };
          req.onblocked = () => {
            renderDbDisabled = true;
            resolve(null);
          };
        });
        return renderDbPromise;
      }

      async function pruneRenderCache(db) {
        try {
          const count = await new Promise((resolve, reject) => {
            const req = db
              .transaction(RENDER_CACHE_STORE, "readonly")
              .objectStore(RENDER_CACHE_STORE)
              .count();
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error);
          });
          let excess = count - RENDER_CACHE_MAX;
          if (excess <= 0) return;
          const tx = db.transaction(RENDER_CACHE_STORE, "readwrite");
          const cursorReq = tx
            .objectStore(RENDER_CACHE_STORE)
            .index("createdAt")
            .openCursor();
          cursorReq.onsuccess = () => {
            const cursor = cursorReq.result;
            if (!cursor || excess <= 0) return;
            cursor.delete();
            excess -= 1;
            cursor.continue();
          };
        } catch (_) {}
      }

      function rememberImage(key, img) {
        const large = img.width > CANVAS_SIZE;
        const map = large ? largeImageMemory : imageMemory;
        const limit = large ? LARGE_IMAGE_MEMORY_MAX : IMAGE_MEMORY_MAX;
        if (map.has(key)) map.delete(key);
        map.set(key, img);
        while (map.size > limit) {
          map.delete(map.keys().next().value);
        }
      }

      function getRememberedImage(key, large) {
        const map = large ? largeImageMemory : imageMemory;
        const img = map.get(key);
        if (!img) return null;
        map.delete(key);
        map.set(key, img);
        return img;
      }

      async function preloadImages(genomes, size) {
        if (!Array.isArray(genomes) || genomes.length === 0) return;
        const large = size > CANVAS_SIZE;
        const keys = [];
        const seen = new Set();
        for (const genome of genomes) {
          if (!genome || !Array.isArray(genome.weights)) continue;
          const key = `${size}:${genomeFingerprint(genome)}`;
          if (seen.has(key) || getRememberedImage(key, large)) continue;
          seen.add(key);
          keys.push(key);
        }
        if (keys.length === 0) return;

        const db = await openRenderDb();
        if (!db || renderDbDisabled) return;
        await new Promise((resolve) => {
          let tx;
          try {
            tx = db.transaction(RENDER_CACHE_STORE, "readonly");
          } catch (_) {
            resolve();
            return;
          }
          const store = tx.objectStore(RENDER_CACHE_STORE);
          let remaining = keys.length;
          let settled = false;
          const finish = () => {
            remaining -= 1;
            if (remaining <= 0 && !settled) {
              settled = true;
              resolve();
            }
          };
          tx.onabort = tx.onerror = () => {
            if (!settled) {
              settled = true;
              resolve();
            }
          };
          for (const key of keys) {
            let req;
            try {
              req = store.get(key);
            } catch (_) {
              finish();
              continue;
            }
            req.onsuccess = () => {
              const record = req.result;
              if (record && record.data) {
                try {
                  const img = new ImageData(
                    new Uint8ClampedArray(record.data),
                    record.size,
                    record.size
                  );
                  rememberImage(key, img);
                } catch (_) {}
              }
              finish();
            };
            req.onerror = finish;
          }
        });
      }

      function queueImagePersist(key, img) {
        pendingImageWrites.set(key, {
          key,
          size: img.width,
          data: img.data,
          createdAt: Date.now(),
        });
        if (imageFlushTimer !== null) return;
        imageFlushTimer = setTimeout(flushImageWrites, 250);
      }

      async function flushImageWrites() {
        imageFlushTimer = null;
        if (pendingImageWrites.size === 0) return;
        if (renderDbDisabled) {
          pendingImageWrites.clear();
          return;
        }
        const db = await openRenderDb();
        if (!db || renderDbDisabled) {
          pendingImageWrites.clear();
          return;
        }
        const records = Array.from(pendingImageWrites.values());
        pendingImageWrites.clear();
        let tx;
        try {
          tx = db.transaction(RENDER_CACHE_STORE, "readwrite");
        } catch (_) {
          return;
        }
        const store = tx.objectStore(RENDER_CACHE_STORE);
        for (const record of records) {
          try {
            store.put(record);
          } catch (_) {}
        }
      }

      const EVAL_DB_PREFIX = "eval:v2:";
      function evalDbKey(taskId, seeds, fp) {
        return `${EVAL_DB_PREFIX}${taskId}:${(seeds || []).join(",")}:${fp}`;
      }

      function normalizeClientRollout(ro) {
        if (!ro || typeof ro !== "object") return null;
        const bodyPoses = ro.body_poses || ro.bodyPoses || null;
        const poseStride = ro.pose_stride ?? ro.poseStride;
        const vxTrace = ro.vx_trace || ro.vxTrace || null;
        if (!ro.bodyPoses && !ro.poseStride && !ro.vxTrace) return ro;
        return {
          ...ro,
          ...(bodyPoses ? { body_poses: bodyPoses } : {}),
          ...(poseStride !== undefined ? { pose_stride: poseStride } : {}),
          ...(vxTrace ? { vx_trace: vxTrace } : {}),
        };
      }

      function normalizeClientEvalEntry(entry) {
        if (!entry || typeof entry !== "object") return null;
        const rawRo = entry.primary_rollout || entry.primaryRollout || entry.replay || null;
        const ro = normalizeClientRollout(rawRo);
        const rawSum = entry.summary;
        let summary = rawSum;
        if (rawSum && typeof rawSum === "object" && (
          rawSum.primaryValue !== undefined || rawSum.badgeText !== undefined || rawSum.primaryDisplay !== undefined
        )) {
          summary = {
            ...rawSum,
            primary_value: rawSum.primary_value ?? rawSum.primaryValue,
            primary_display: rawSum.primary_display ?? rawSum.primaryDisplay,
            badge_text: rawSum.badge_text ?? rawSum.badgeText,
            secondary_text: rawSum.secondary_text ?? rawSum.secondaryText,
            mean_distance: rawSum.mean_distance ?? rawSum.meanDistance,
            mean_steps: rawSum.mean_steps ?? rawSum.meanSteps,
            min_steps: rawSum.min_steps ?? rawSum.minSteps,
          };
        }
        return {
          ...entry,
          summary,
          primary_rollout: ro,
          traj_sample: entry.traj_sample || entry.trajSample || null,
        };
      }

      function hasSceneReplayPoses(entry) {
        const ro = entry && entry.primary_rollout;
        return Boolean(ro && Array.isArray(ro.body_poses) && ro.body_poses.length > 0);
      }

      function queueControlEvalPersist(taskId, seeds, entry) {
        if (renderDbDisabled || !entry || !entry.summary) return;
        const ro = entry.primary_rollout ? {
          seed: entry.primary_rollout.seed,
          steps: entry.primary_rollout.steps,
          distance: entry.primary_rollout.distance,
          mean_vx: entry.primary_rollout.mean_vx,
          mean_upright: entry.primary_rollout.mean_upright,
          frames: entry.primary_rollout.frames,
          vx_trace: entry.primary_rollout.vx_trace,
          body_poses: entry.primary_rollout.body_poses,
          pose_stride: entry.primary_rollout.pose_stride,
          stepTrace: entry.primary_rollout.stepTrace,
        } : null;
        pendingImageWrites.set(evalDbKey(taskId, seeds, entry.fp), {
          key: evalDbKey(taskId, seeds, entry.fp),
          size: 0,
          val: {
            fp: entry.fp,
            summary: entry.summary,
            primary_rollout: ro,
            traj_sample: entry.traj_sample || null,
            engine: entry.engine,
          },
          createdAt: Date.now(),
        });
        if (imageFlushTimer === null) imageFlushTimer = setTimeout(flushImageWrites, 200);
      }

      async function hydrateControlEvalsFromDb(taskId, genomes, seeds, targetMap, altSeeds = null) {
        if (renderDbDisabled || !Array.isArray(genomes) || !genomes.length) return;
        const db = await openRenderDb();
        if (!db || renderDbDisabled) return;
        const checks = [];
        const seen = new Set();
        for (const g of genomes) {
          if (!hasGenomePayload(g)) continue;
          const fp = genomeFingerprint(g);
          const mapKey = `${taskId}:${fp}`;
          if (seen.has(mapKey) || targetMap.has(mapKey)) continue;
          seen.add(mapKey);
          const primaryKey = evalDbKey(taskId, seeds, fp);
          const fallbackKey = Array.isArray(altSeeds) && altSeeds.length ? evalDbKey(taskId, altSeeds, fp) : "";
          checks.push({ mapKey, dbKey: primaryKey, altDbKey: fallbackKey !== primaryKey ? fallbackKey : "" });
        }
        if (!checks.length) return;
        await new Promise((resolve) => {
          let tx;
          try {
            tx = db.transaction(RENDER_CACHE_STORE, "readonly");
          } catch (_) {
            resolve();
            return;
          }
          const store = tx.objectStore(RENDER_CACHE_STORE);
          let rem = checks.length;
          let settled = false;
          const done = () => { if (--rem <= 0 && !settled) { settled = true; resolve(); } };
          tx.onabort = tx.onerror = () => { if (!settled) { settled = true; resolve(); } };
          checks.forEach(({ mapKey, dbKey, altDbKey }) => {
            try {
              const req = store.get(dbKey);
              req.onsuccess = () => {
                const v = normalizeClientEvalEntry(req.result && req.result.val);
                if (v && v.summary) {
                  targetMap.set(mapKey, v);
                  done();
                  return;
                }
                if (!altDbKey) {
                  done();
                  return;
                }
                try {
                  const req2 = store.get(altDbKey);
                  req2.onsuccess = () => {
                    const v2 = normalizeClientEvalEntry(req2.result && req2.result.val);
                    if (v2 && v2.summary) targetMap.set(mapKey, v2);
                    done();
                  };
                  req2.onerror = done;
                } catch (_) {
                  done();
                }
              };
              req.onerror = done;
            } catch (_) {
              done();
            }
          });
        });
      }

      function getCoords(size) {
        if (coordCache.has(size)) return coordCache.get(size);
        const total = size * size;
        const coordX = new Float32Array(total);
        const coordY = new Float32Array(total);
        const coordR = new Float32Array(total);
        for (let py = 0; py < size; py++) {
          const y = (py / (size - 1)) * 2 - 1;
          for (let px = 0; px < size; px++) {
            const x = (px / (size - 1)) * 2 - 1;
            const idx = py * size + px;
            coordX[idx] = x;
            coordY[idx] = y;
            coordR[idx] = Math.hypot(x, y);
          }
        }
        const entry = { size, total, coordX, coordY, coordR };
        coordCache.set(size, entry);
        return entry;
      }

      function applyActivation(z, code) {
        switch (code) {
          case 0: return Math.tanh(z);
          case 1: return Math.sin(z * 1.5);
          case 2: return Math.exp(-z * z);
          case 3: return Math.abs(z) - 0.5;
          default: return z > 0 ? z : 0.1 * z;
        }
      }

      function evalCppnPoint(genome, x0, x1, x2, x3, h1, h2, h3, outRgb) {
        const w = genome.weights;
        const b = genome.biases;
        const acts = genome.activations;

        for (let j = 0; j < 12; j++) {
          const wo = j * 4;
          const z = w[wo] * x0 + w[wo + 1] * x1 + w[wo + 2] * x2 + w[wo + 3] * x3 + b[j];
          h1[j] = applyActivation(z, acts[j]);
        }

        for (let j = 0; j < 12; j++) {
          const wo = 48 + j * 12;
          let z = b[12 + j];
          for (let i = 0; i < 12; i++) z += w[wo + i] * h1[i];
          h2[j] = applyActivation(z, acts[12 + j]);
        }

        for (let j = 0; j < 12; j++) {
          const wo = 192 + j * 12;
          let z = b[24 + j];
          for (let i = 0; i < 12; i++) z += w[wo + i] * h2[i];
          h3[j] = applyActivation(z, acts[24 + j]);
        }

        for (let c = 0; c < 3; c++) {
          const wo = 336 + c * 12;
          let z = b[36 + c];
          for (let i = 0; i < 12; i++) z += w[wo + i] * h3[i];
          outRgb[c] = 0.5 + 0.5 * Math.tanh(z);
        }
      }

      function renderCppnImageData(genome, size = CANVAS_SIZE) {
        const { total, coordX, coordY, coordR } = getCoords(size);
        const img = new ImageData(size, size);
        const data = img.data;

        const h1 = new Float32Array(12);
        const h2 = new Float32Array(12);
        const h3 = new Float32Array(12);
        const outRgb = new Float32Array(3);

        for (let p = 0; p < total; p++) {
          evalCppnPoint(genome, coordX[p], coordY[p], coordR[p], 1.0, h1, h2, h3, outRgb);
          const outIdx = p * 4;
          data[outIdx] = Math.round(outRgb[0] * 255);
          data[outIdx + 1] = Math.round(outRgb[1] * 255);
          data[outIdx + 2] = Math.round(outRgb[2] * 255);
          data[outIdx + 3] = 255;
        }

        return img;
      }

      function renderCppnToCanvas(genome, canvas, size = CANVAS_SIZE) {
        if (!genome || !Array.isArray(genome.weights)) return;
        // 400x-4000x faster GPU WebGL2 fragment shader path (crisp Retina cards, zero IDB RGBA cache!)
        if (window.DetCppnCore && typeof window.DetCppnCore.renderCppnWebGL2 === "function") {
          const glSize = size <= CANVAS_SIZE ? Math.max(size, 160) : size;
          if (window.DetCppnCore.renderCppnWebGL2(genome, canvas, glSize)) {
            return;
          }
        }
        const large = size > CANVAS_SIZE;
        const key = `${size}:${genomeFingerprint(genome)}`;
        let img = getRememberedImage(key, large);
        if (!img) {
          img = renderCppnImageData(genome, size);
          rememberImage(key, img);
          if (!large) queueImagePersist(key, img);
        }
        if (canvas.width !== size || canvas.height !== size) {
          canvas.width = size;
          canvas.height = size;
        }
        canvas.getContext("2d").putImageData(img, 0, 0);
      }

      // --- Continuous Control Environments (HyperNEAT on top of Stanley's CPPN) ---
      const CARTPOLE_GRAVITY = 9.8;
      const CARTPOLE_MASS_CART = 1.0;
      const CARTPOLE_MASS_POLE = 0.1;
      const CARTPOLE_TOTAL_MASS = CARTPOLE_MASS_CART + CARTPOLE_MASS_POLE;
      const CARTPOLE_HALF_LENGTH = 0.5;
      const CARTPOLE_POLEMASS_LENGTH = CARTPOLE_MASS_POLE * CARTPOLE_HALF_LENGTH;
      const CARTPOLE_FORCE_MAG = 10.0;
      const CARTPOLE_TAU = 0.02;
      const CARTPOLE_THETA_THRESHOLD = (12.0 * 2.0 * Math.PI) / 360.0;
      const CARTPOLE_X_THRESHOLD = 2.4;
      const CARTPOLE_MAX_STEPS = 500;
      const CARTPOLE_EVAL_SEEDS = [0, 1, 2];

      function mulberry32(seed) {
        let a = seed >>> 0;
        return function () {
          a = (a + 0x6D2B79F5) >>> 0;
          let t = Math.imul(a ^ (a >>> 15), 1 | a);
          t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
          return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
      }

      function linspace(lo, hi, count) {
        if (count <= 1) return [0.0];
        const out = new Array(count);
        for (let i = 0; i < count; i++) {
          out[i] = lo + ((hi - lo) * i) / (count - 1);
        }
        return out;
      }

      const substrateSpecCache = new Map();
      function getSubstrateSpec(dims) {
        const key = dims.join(",");
        if (substrateSpecCache.has(key)) return substrateSpecCache.get(key);
        const numLayers = dims.length - 1;
        const zs = linspace(-1.0, 1.0, numLayers + 1);
        const layerXs = dims.map((d) => linspace(-1.0, 1.0, d));
        const queries = [];
        const layers = [];
        for (let l = 0; l < numLayers; l++) {
          const dIn = dims[l];
          const dOut = dims[l + 1];
          const zMid = 0.5 * (zs[l] + zs[l + 1]);
          const wIdx = new Int32Array(dIn * dOut);
          for (let i = 0; i < dIn; i++) {
            for (let j = 0; j < dOut; j++) {
              wIdx[i * dOut + j] = queries.length;
              queries.push([layerXs[l][i], layerXs[l + 1][j], zMid, 1.0]);
            }
          }
          const bIdx = new Int32Array(dOut);
          for (let j = 0; j < dOut; j++) {
            bIdx[j] = queries.length;
            queries.push([0.0, layerXs[l + 1][j], zs[l + 1], -1.0]);
          }
          layers.push({ dIn, dOut, wIdx, bIdx });
        }
        const entry = { dims, queries, layers };
        substrateSpecCache.set(key, entry);
        return entry;
      }

      const decodedSubstrateCache = new Map();
      function decodeHyperNeatWeights(genome, dims = [4, 8, 1]) {
        const cacheKey = `${dims.join(",")}:${genomeFingerprint(genome)}`;
        const cached = decodedSubstrateCache.get(cacheKey);
        if (cached) return cached;

        const spec = getSubstrateSpec(dims);
        const h1 = new Float32Array(12);
        const h2 = new Float32Array(12);
        const h3 = new Float32Array(12);
        const outRgb = new Float32Array(3);
        const raw = new Float64Array(spec.queries.length);

        for (let q = 0; q < spec.queries.length; q++) {
          const pt = spec.queries[q];
          evalCppnPoint(genome, pt[0], pt[1], pt[2], pt[3], h1, h2, h3, outRgb);
          raw[q] = outRgb[0] * 2.0 - 1.0;
        }

        const decoded = spec.layers.map((layer) => {
          const wLen = layer.dIn * layer.dOut;
          const w = new Float64Array(wLen);
          let sum = 0.0;
          for (let k = 0; k < wLen; k++) {
            const val = raw[layer.wIdx[k]];
            w[k] = val;
            sum += val;
          }
          const mean = sum / wLen;
          let varSum = 0.0;
          for (let k = 0; k < wLen; k++) {
            const diff = w[k] - mean;
            varSum += diff * diff;
          }
          const std = Math.sqrt(varSum / wLen);
          const scale = Math.sqrt(1.0 / layer.dIn) / (std + 1e-6);
          for (let k = 0; k < wLen; k++) {
            w[k] = (w[k] - mean) * scale;
          }
          const b = new Float64Array(layer.dOut);
          for (let j = 0; j < layer.dOut; j++) {
            b[j] = raw[layer.bIdx[j]] * 0.1;
          }
          return { dIn: layer.dIn, dOut: layer.dOut, w, b };
        });

        if (decodedSubstrateCache.size > 1000) decodedSubstrateCache.clear();
        decodedSubstrateCache.set(cacheKey, decoded);
        return decoded;
      }

      function forwardHyperNeatPolicy(decoded, obs) {
        let h = obs;
        for (let l = 0; l < decoded.length; l++) {
          const layer = decoded[l];
          const next = new Float64Array(layer.dOut);
          for (let j = 0; j < layer.dOut; j++) {
            let z = layer.b[j];
            for (let i = 0; i < layer.dIn; i++) {
              z += h[i] * layer.w[i * layer.dOut + j];
            }
            next[j] = Math.tanh(z);
          }
          h = next;
        }
        return h;
      }

      function cartpoleReset(seed) {
        const rng = mulberry32(seed);
        return [
          (rng() * 2.0 - 1.0) * 0.05,
          (rng() * 2.0 - 1.0) * 0.05,
          (rng() * 2.0 - 1.0) * 0.05,
          (rng() * 2.0 - 1.0) * 0.05,
        ];
      }

      function cartpoleStep(state, actionU) {
        const x = state[0];
        const xDot = state[1];
        const theta = state[2];
        const thetaDot = state[3];
        const u = Math.max(-1.0, Math.min(1.0, actionU));
        const force = u * CARTPOLE_FORCE_MAG;
        const costheta = Math.cos(theta);
        const sintheta = Math.sin(theta);

        const temp = (force + CARTPOLE_POLEMASS_LENGTH * thetaDot * thetaDot * sintheta) / CARTPOLE_TOTAL_MASS;
        const thetaacc =
          (CARTPOLE_GRAVITY * sintheta - costheta * temp) /
          (CARTPOLE_HALF_LENGTH * (4.0 / 3.0 - (CARTPOLE_MASS_POLE * costheta * costheta) / CARTPOLE_TOTAL_MASS));
        const xacc = temp - (CARTPOLE_POLEMASS_LENGTH * thetaacc * costheta) / CARTPOLE_TOTAL_MASS;

        const nx = x + CARTPOLE_TAU * xDot;
        const nxDot = xDot + CARTPOLE_TAU * xacc;
        const ntheta = theta + CARTPOLE_TAU * thetaDot;
        const nthetaDot = thetaDot + CARTPOLE_TAU * thetaacc;
        const terminated =
          nx < -CARTPOLE_X_THRESHOLD ||
          nx > CARTPOLE_X_THRESHOLD ||
          ntheta < -CARTPOLE_THETA_THRESHOLD ||
          ntheta > CARTPOLE_THETA_THRESHOLD;

        return { nextState: [nx, nxDot, ntheta, nthetaDot], force, terminated };
      }

      function cartpolePolicyAction(decoded, state) {
        const obs = [
          state[0] / CARTPOLE_X_THRESHOLD,
          state[1] / 3.0,
          state[2] / CARTPOLE_THETA_THRESHOLD,
          state[3] / 3.0,
        ];
        return forwardHyperNeatPolicy(decoded, obs)[0];
      }

      function cartpoleRollout(genome, seed = 0, maxSteps = CARTPOLE_MAX_STEPS) {
        const decoded = decodeHyperNeatWeights(genome, [4, 8, 1]);
        let state = cartpoleReset(seed);
        const states = [state];
        const forces = [];
        let absXSum = 0.0;

        for (let s = 0; s < maxSteps; s++) {
          const u = cartpolePolicyAction(decoded, state);
          const res = cartpoleStep(state, u);
          absXSum += Math.abs(state[0]);
          forces.push(res.force);
          states.push(res.nextState);
          state = res.nextState;
          if (res.terminated) break;
        }
        const steps = forces.length;
        return {
          seed,
          steps,
          mean_abs_x: absXSum / Math.max(1, steps),
          states,
          forces,
        };
      }

      const controlEvalCache = new Map();
      function evaluateCartpoleSummary(genome, seeds = CARTPOLE_EVAL_SEEDS) {
        const isDefault = seeds === CARTPOLE_EVAL_SEEDS;
        const key = isDefault ? `cartpole:${genomeFingerprint(genome)}` : null;
        if (key && controlEvalCache.has(key)) return controlEvalCache.get(key);

        let sumSteps = 0;
        let minSteps = CARTPOLE_MAX_STEPS;
        let sumAbsX = 0;
        let primaryRollout = null;
        const perSeed = [];
        for (let i = 0; i < seeds.length; i++) {
          const ro = cartpoleRollout(genome, seeds[i], CARTPOLE_MAX_STEPS);
          if (i === 0) primaryRollout = ro;
          perSeed.push(ro.steps);
          sumSteps += ro.steps;
          if (ro.steps < minSteps) minSteps = ro.steps;
          sumAbsX += ro.mean_abs_x;
        }
        const meanSteps = Math.round((sumSteps / seeds.length) * 10) / 10;
        const summary = {
          mean_steps: meanSteps,
          min_steps: minSteps,
          perSeed,
          mean_abs_x: sumAbsX / seeds.length,
          solved: minSteps >= 490,
          primary_rollout: primaryRollout,
        };
        if (key) {
          if (controlEvalCache.size > 2000) controlEvalCache.clear();
          controlEvalCache.set(key, summary);
        }
        return summary;
      }

      const simModeBarEl = document.getElementById("sim-mode-bar");
      const simEngineDotEl = document.getElementById("sim-engine-dot");
      const simEngineLabelEl = document.getElementById("sim-engine-label");
      const simModeClientBtn = document.getElementById("sim-mode-client-btn");
      const simModeServerBtn = document.getElementById("sim-mode-server-btn");
      const crowdTrustPillEl = document.getElementById("crowd-trust-pill");
      const autoEvolveBtn = document.getElementById("auto-evolve-btn");
      const workerBannerEl = document.getElementById("worker-banner");
      const workerStatusPillEl = document.getElementById("worker-status-pill");
      const workerCmdTextEl = document.getElementById("worker-cmd-text");
      const workerTokenPillEl = document.getElementById("worker-token-pill");
      const workerTokenValEl = document.getElementById("worker-token-val");
      const workerDlScriptBtn = document.getElementById("worker-dl-script-btn");
      const workerCopyCmdBtn = document.getElementById("worker-copy-cmd-btn");
      const crowdShardBannerEl = document.getElementById("crowd-shard-banner");
      const crowdShardStatusEl = document.getElementById("crowd-shard-status");
      const crowdShardCmdEl = document.getElementById("crowd-shard-cmd");
      const crowdShardSimBtn = document.getElementById("crowd-shard-sim-btn");
      const crowdShardAutoBtn = document.getElementById("crowd-shard-auto-btn");
      const crowdShardDlBtn = document.getElementById("crowd-shard-dl-btn");
      const crowdShardCopyBtn = document.getElementById("crowd-shard-copy-btn");
      const gridPageBarEl = document.getElementById("grid-page-bar");
      const gridPageSummaryEl = document.getElementById("grid-page-summary");
      const gridPagePrevBtn = document.getElementById("grid-page-prev");
      const gridPageLabelEl = document.getElementById("grid-page-label");
      const gridPageNextBtn = document.getElementById("grid-page-next");

      const GRID_WINDOW_THRESHOLD = 96;
      const GRID_PAGE_SIZE = 60;
      const IND_PANEL_STEP = 120;
      const MAX_LINEAGE_COL_NODES = 64;
      const goalGridPageMap = new Map();
      let indPanelRenderLimit = IND_PANEL_STEP;
      let crowdAutoSimActive = false;
      let windowedResortTimer = null;

      const sceneVisualPackCache = new Map(); // sceneKey -> parsed DETVIS1 visualPack
      const sceneVisualLoadPromises = new Map(); // sceneKey -> Promise<visualPack|null>

      function ensureSceneVisualResources(taskId, envParams = null) {
        if (!isSceneTask(taskId)) return Promise.resolve(null);
        const sceneKey = resolveSceneKey(taskId, envParams);
        if (sceneVisualPackCache.has(sceneKey) && window.DetMujocoGL) {
          DetClientAssets.markLoaded("visualPacks", sceneKey, { value: sceneVisualPackCache.get(sceneKey) });
          return Promise.resolve(sceneVisualPackCache.get(sceneKey));
        }
        if (sceneVisualLoadPromises.has(sceneKey)) return sceneVisualLoadPromises.get(sceneKey);
        const manifest = resolveSceneManifest(taskId, envParams);
        const p = DetClientAssets.loadOnce("visualPacks", sceneKey, async () => {
          await Promise.all([
            ensureSceneCache(),
            ensureAssetScript(ASSET_URLS.mujocoGl, "mujocoGl"),
          ]);
          const pack = (window.DetSceneCache && manifest)
            ? await window.DetSceneCache.loadSceneVisualPack(basePath, manifest)
            : null;
          if (!pack) throw new Error(`Visual meshpack unavailable for ${sceneKey}`);
          sceneVisualPackCache.set(sceneKey, pack);
          return pack;
        }).catch(() => null).finally(() => {
          sceneVisualLoadPromises.delete(sceneKey);
        });
        sceneVisualLoadPromises.set(sceneKey, p);
        return p;
      }

      const simResultCache = new Map(); // `${taskId}:${fp}` -> { fp, summary, primaryRollout, trajSample, engine }
      const lineageThumbCache = new Map(); // `${taskId}:${fp}` -> { fp, summary, primaryRollout }
      const externalEvalCache = new Map(); // `${goal}:${gen}:${shaOrFp}` -> { hash, summary, posterDataUrl, topology }
      const crowdEvalCache = new Map(); // `${goal}:${gen}:${sha}` -> { hash, summary, trust, primaryRollout }
      const crowdSubmittedKeys = new Set();
      let crowdContributorState = {
        reputation: typeof crowdConfig.initial_reputation === "number" ? crowdConfig.initial_reputation : 0.8,
        quarantined: false,
      };
      const genomeShaCache = new WeakMap();

      function getKnownGenomeSha(genome) {
        if (!genome) return "";
        if (genome.hash) return String(genome.hash);
        return genomeShaCache.get(genome) || "";
      }

      async function ensureGenomeSha256(genome) {
        if (!genome) return "";
        const cached = getKnownGenomeSha(genome);
        if (cached) return cached;
        if (!window.DetCppnCore) {
          await ensureCppnCore().catch(() => {});
        }
        if (window.DetCppnCore && typeof window.DetCppnCore.genomeSha256Hex === "function") {
          const hex = await window.DetCppnCore.genomeSha256Hex(genome);
          if (hex) genomeShaCache.set(genome, hex);
          return hex;
        }
        return genomeFingerprint(genome);
      }

      function getExternalEvalEntry(goalName, generation, genome, islandId = getGoalIslandId(goalName)) {
        if (!genome) return null;
        const pfx = islandScopePrefix(goalName, generation, islandId);
        const sha = getKnownGenomeSha(genome);
        if (sha) {
          const hit = externalEvalCache.get(`${pfx}${sha}`);
          if (hit) return hit;
        }
        return externalEvalCache.get(`${pfx}${genomeFingerprint(genome)}`) || null;
      }

      function decodePolicyForTask(genome, taskId) {
        if (!genome || genome.kind === "populora" || isPopuloraTask(taskId)) return null;
        const spec = getTaskSpec(taskId);
        const dims = [spec.obs_dim || 4, ...(spec.hidden_dims || [8]), spec.action_dim || 1];
        if (window.DetCppnCore && typeof window.DetCppnCore.decodeHyperNeatWeights === "function") {
          return window.DetCppnCore.decodeHyperNeatWeights(genome, dims, spec.layer_coords || null).layers;
        }
        if (window.DetNetworkViz && typeof window.DetNetworkViz.decodeHyperNeatWeights === "function") {
          return window.DetNetworkViz.decodeHyperNeatWeights(genome, dims, spec.layer_coords || null).layers;
        }
        return decodeHyperNeatWeights(genome, dims);
      }

      function forwardPolicyWithTrace(decoded, obs) {
        if (window.DetCppnCore && typeof window.DetCppnCore.forwardPolicyWithTrace === "function") {
          return window.DetCppnCore.forwardPolicyWithTrace(decoded, obs);
        }
        let h = obs;
        const activations = [Array.from(obs)];
        for (let l = 0; l < decoded.length; l++) {
          const layer = decoded[l];
          const next = new Float64Array(layer.dOut);
          for (let j = 0; j < layer.dOut; j++) {
            let z = layer.b[j];
            for (let i = 0; i < layer.dIn; i++) {
              z += h[i] * layer.w[i * layer.dOut + j];
            }
            next[j] = Math.tanh(z);
          }
          h = next;
          activations.push(Array.from(next));
        }
        return { action: h, activations };
      }

      function getEffectiveSimMode(taskId) {
        const spec = getTaskSpec(taskId);
        const modes = Array.isArray(spec.sim_modes) && spec.sim_modes.length ? spec.sim_modes : ["client"];
        if (modes.includes(simExecutionMode)) return simExecutionMode;
        return spec.default_sim_mode || modes[0] || "client";
      }

      const HC_FRAME_OBS_SCALE = [0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 2.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
      function cheetahObsFromFrames(frames, stepIdx, dt = 0.05, freq = 2.0) {
        const cur = frames[stepIdx] || frames[0] || [];
        const prev = stepIdx > 0 ? (frames[stepIdx - 1] || cur) : cur;
        const obs = new Array(21).fill(0);
        // [rootz-0.7, pitch, 6 joints] normalized by HC_OBS_SCALE
        obs[0] = (Number(cur[1] || 0) - 0.7) / HC_FRAME_OBS_SCALE[0];
        for (let k = 1; k < 8; k++) obs[k] = Number(cur[k + 1] || 0) / HC_FRAME_OBS_SCALE[k];
        // [vx, vz, omega_y, 6 joint vels] finite difference scaled identically to environments.py
        const invDt = stepIdx > 0 ? 1.0 / Math.max(1e-4, dt) : 0.0;
        for (let k = 0; k < 9; k++) obs[8 + k] = ((Number(cur[k] || 0) - Number(prev[k] || 0)) * invDt) / HC_FRAME_OBS_SCALE[8 + k];
        const phase = 2.0 * Math.PI * freq * stepIdx * dt;
        obs[17] = Math.sin(phase);
        obs[18] = Math.cos(phase);
        obs[19] = Math.sin(2.0 * phase);
        obs[20] = Math.cos(2.0 * phase);
        return obs;
      }

      function normalizeControlSummary(raw, taskId, seedCountHint = 2) {
        if (!raw) return null;
        const spec = getTaskSpec(taskId);
        if (taskId === "cartpole") {
          const maxSteps = spec.max_steps || 500;
          const perSeed = raw.steps_per_seed || raw.perSeed || [];
          const meanSteps = typeof raw.mean_steps === "number" ? raw.mean_steps : Number(raw.primary_value || 0);
          const minSteps = typeof raw.min_steps === "number" ? raw.min_steps : (perSeed.length ? Math.min(...perSeed) : meanSteps);
          const solved = Boolean(raw.solved || minSteps >= 490);
          return {
            ...raw,
            task: "cartpole",
            perSeed,
            steps_per_seed: perSeed,
            mean_steps: meanSteps,
            min_steps: minSteps,
            mean_abs_x: typeof raw.mean_abs_x === "number" ? raw.mean_abs_x : 0,
            solved,
            primary_value: meanSteps,
            primary_display: raw.primary_display || `${meanSteps}/${maxSteps}`,
            badge_text: raw.badge_text || formatStepBadge(meanSteps, maxSteps),
            tier: raw.tier !== undefined ? raw.tier : (solved ? "solved" : (meanSteps >= 150 ? "mid" : "")),
          };
        }
        const meanDist = typeof raw.mean_distance === "number" ? raw.mean_distance : Number(raw.primary_value || 0);
        const solved = Boolean(raw.solved);
        return {
          ...raw,
          task: taskId,
          primary_value: typeof raw.primary_value === "number" ? raw.primary_value : meanDist,
          primary_display: raw.primary_display || `${meanDist >= 0 ? "+" : ""}${meanDist.toFixed(1)}m`,
          badge_text: raw.badge_text || (taskId === "halfcheetah" ? `${meanDist >= 0 ? "+" : ""}${meanDist.toFixed(1)}m` : String(raw.primary_value ?? "ready")),
          tier: raw.tier !== undefined ? raw.tier : (solved ? "solved" : (taskId === "halfcheetah" && meanDist >= 2.5 && (raw.mean_upright ?? 1) >= 0.2 ? "mid" : "")),
        };
      }

      function getStoredRoomWorkerToken() {
        try {
          const raw = sessionStorage.getItem(`det_worker_token_${roomName}`);
          return raw || "";
        } catch {
          return "";
        }
      }

      function updateWorkerBanner(goal) {
        if (!workerBannerEl) return;
        const taskId = goal ? goalTaskId(goal) : initialTask;
        const tok = getStoredRoomWorkerToken();
        const show = taskId === "external" || roomHasWorker || Boolean(tok);
        workerBannerEl.hidden = !show;
        if (!show) return;
        ensureDeferredUiStyles();

        const originUrl = window.location.origin + (basePath || "");
        const tokenArg = tok || "<YOUR_WORKER_TOKEN>";
        if (workerCmdTextEl) {
          workerCmdTextEl.textContent = `uv run --with httpx python worker_${roomName}.py --url ${originUrl} --token ${tokenArg}`;
        }
        if (workerTokenPillEl && workerTokenValEl) {
          workerTokenPillEl.hidden = !tok;
          if (tok) workerTokenValEl.textContent = tok;
        }
        if (workerStatusPillEl && goal) {
          const pop = (goal.genomes || []).length;
          let done = 0;
          for (const g of goal.genomes || []) {
            if (getExternalEvalEntry(goal.name, goal.generation, g)) done += 1;
          }
          workerStatusPillEl.textContent = `${done}/${pop} evaluated`;
        }
      }

      if (workerDlScriptBtn) {
        workerDlScriptBtn.addEventListener("click", () => {
          window.location.assign(`${basePath}/export/worker-script/?room=${encodeURIComponent(roomName)}`);
        });
      }
      if (workerCopyCmdBtn) {
        workerCopyCmdBtn.addEventListener("click", async () => {
          const text = workerCmdTextEl ? workerCmdTextEl.textContent : "";
          if (!text) return;
          try {
            await navigator.clipboard.writeText(text);
            workerCopyCmdBtn.textContent = "Copied!";
            setTimeout(() => { workerCopyCmdBtn.textContent = "Copy command"; }, 1400);
          } catch {}
        });
      }

      function getCrowdTrustEntry(goalName, generation, genome, islandId = getGoalIslandId(goalName)) {
        if (!genome) return null;
        const sha = getKnownGenomeSha(genome);
        if (!sha) return null;
        return crowdEvalCache.get(`${islandScopePrefix(goalName, generation, islandId)}${sha}`) || null;
      }

      function countGoalCrowdProgress(goal) {
        if (!goal) return { total: 0, verified: 0, done: 0 };
        const genomes = Array.isArray(goal.genomes) ? goal.genomes : [];
        const total = typeof goal.population_size === "number"
          ? goal.population_size
          : genomes.length;
        const iid = getGoalIslandId(goal);
        const prefix = islandScopePrefix(goal.name, goal.generation, iid);
        let cacheVerified = 0;
        let cacheDone = 0;
        if (genomes.length > 0 && goal.genomes_loaded !== false) {
          for (let i = 0; i < genomes.length; i++) {
            const ent = getCrowdTrustEntry(goal.name, goal.generation, genomes[i], iid);
            if (!ent) continue;
            if (ent.summary) cacheDone += 1;
            if (ent.trust && ent.trust.status === "verified") cacheVerified += 1;
          }
        } else {
          for (const [k, ent] of crowdEvalCache.entries()) {
            if (!k.startsWith(prefix) || !ent) continue;
            if (ent.summary) cacheDone += 1;
            if (ent.trust && ent.trust.status === "verified") cacheVerified += 1;
          }
        }
        const serverDone = Math.max(0, Number(goal.sim_completed || 0));
        const verified = Math.min(total, Math.max(cacheVerified, serverDone));
        const done = Math.min(total, Math.max(cacheDone, verified));
        return { total, verified, done };
      }

      function updateCrowdTrustPill(goal, specOverride = null) {
        if (!crowdTrustPillEl) return;
        const spec = specOverride || (goal ? getTaskSpec(goalTaskId(goal)) : null);
        if (!spec || !spec.crowd_contribute || !crowdConfig.enabled) {
          crowdTrustPillEl.hidden = true;
          return;
        }
        crowdTrustPillEl.hidden = false;
        const quorum = Number(crowdConfig.quorum || 2);
        const repPct = Math.round(Number(crowdContributorState.reputation ?? 0.8) * 100);
        if (crowdContributorState.quarantined) {
          crowdTrustPillEl.className = "crowd-trust-pill is-quarantined";
          crowdTrustPillEl.textContent = "Quarantined";
          crowdTrustPillEl.title = `Your contributor trust (${repPct}%) fell below quorum threshold; local evaluations remain isolated.`;
          return;
        }
        const { total, verified } = countGoalCrowdProgress(goal);
        const allVerified = total > 0 && verified === total;
        crowdTrustPillEl.className = "crowd-trust-pill" + (allVerified ? "" : " is-pending");
        crowdTrustPillEl.textContent = total > 0
          ? (allVerified ? `Crowd ${verified}/${total} \u2713` : `Crowd ${verified}/${total} \u00b7 q${quorum}`)
          : `Crowd q${quorum}`;
        crowdTrustPillEl.title = `Crowd WASM/WebGPU consensus: ${verified}/${total} verified (quorum ${quorum}, peer trust ${repPct}%)`;
      }

      function syncAutoEvolveUI(goal, specOverride = null) {
        if (!autoEvolveBtn) return;
        const spec = specOverride || (goal ? getTaskSpec(goalTaskId(goal)) : null);
        const supported = Boolean((goal && goal.sim_phase_enabled) || (spec && spec.sim_phase_enabled));
        autoEvolveBtn.hidden = !supported;
        if (!supported) return;
        const enabled = Boolean(goal && goal.auto_evolve);
        autoEvolveBtn.classList.toggle("is-active", enabled);
        autoEvolveBtn.disabled = !isConnected || !goal;
        autoEvolveBtn.textContent = enabled ? "Auto-evolve: On" : "Auto-evolve: Off";
        autoEvolveBtn.title = enabled
          ? "Auto-evolve ON — immediately breeds next PopuLoRA generation once all browser simulations verify (click for Two-Phase voting)"
          : "Two-Phase mode — Phase 1 simulates in browser WASM, Phase 2 opens voting (click to enable hands-free Auto-evolve)";
      }

      if (autoEvolveBtn) {
        autoEvolveBtn.addEventListener("click", () => {
          const goal = goalsByName.get(activeGoalName);
          if (!goal || !socket || socket.readyState !== WebSocket.OPEN) return;
          const nextEnabled = !goal.auto_evolve;
          goal.auto_evolve = nextEnabled;
          syncAutoEvolveUI(goal);
          renderRoundStatus();
          socket.send(JSON.stringify({
            type: "set_auto_evolve",
            goal: goal.name,
            island_id: getGoalIslandId(goal),
            enabled: nextEnabled,
          }));
        });
      }

      function syncSimModeUI(taskId) {
        const spec = getTaskSpec(taskId);
        if (!simModeBarEl) return;
        const modes = Array.isArray(spec.sim_modes) && spec.sim_modes.length ? spec.sim_modes : ["client"];
        const showBar = spec.kind === "control" && taskId !== "external";
        simModeBarEl.hidden = !showBar;
        if (!showBar) {
          if (crowdTrustPillEl) crowdTrustPillEl.hidden = true;
          if (autoEvolveBtn) autoEvolveBtn.hidden = true;
          return;
        }
        const isClientLocked = modes.length === 1 && modes[0] === "client";
        const effMode = getEffectiveSimMode(taskId);
        const wasmTask = isWasmSimTask(taskId);
        simModeBarEl.classList.toggle("is-locked", isClientLocked);
        if (simModeClientBtn) {
          simModeClientBtn.hidden = false;
          simModeClientBtn.classList.toggle("active", effMode === "client" && !isClientLocked);
          simModeClientBtn.disabled = isClientLocked;
          simModeClientBtn.textContent = isClientLocked
            ? (wasmTask ? "Local \u00b7 WASM" : "Local \u00b7 JS")
            : "Client";
        }
        if (simModeServerBtn) {
          simModeServerBtn.hidden = !modes.includes("server");
          simModeServerBtn.classList.toggle("active", effMode === "server");
        }
        if (simEngineDotEl) {
          simEngineDotEl.className = "sim-engine-dot" + (
            effMode === "server"
              ? " is-server"
              : (simEngineStatus === "fallback" ? " is-fallback" : "")
          );
        }
        if (simEngineLabelEl) {
          simEngineLabelEl.hidden = isClientLocked;
          if (effMode === "server") simEngineLabelEl.textContent = "Server";
          else if (simEngineStatus === "fallback") simEngineLabelEl.textContent = "Fallback";
          else simEngineLabelEl.textContent = "Sim";
        }
        const g = goalsByName.get(activeGoalName);
        const activeG = g && goalTaskId(g) === taskId ? g : null;
        updateCrowdTrustPill(activeG, spec);
        syncAutoEvolveUI(activeG, spec);
      }

      const isConstrainedMobile =
        typeof navigator !== "undefined" &&
        (/iPhone|iPad|iPod|Android/i.test(navigator.userAgent || "") ||
          (typeof navigator.deviceMemory === "number" && navigator.deviceMemory <= 4));
      const SIM_POOL_MAX = isConstrainedMobile
        ? 1
        : Math.min(4, Math.max(2, Math.floor((Number(navigator.hardwareConcurrency) || 4) / 2)));
      const simPool = [];
      let simWorkerNextId = 1;
      let sharedMujocoWasmModulePromise = null;

      function getSharedMujocoWasmModule() {
        if (!mujocoWasmUrl || typeof WebAssembly !== "object") return Promise.resolve(null);
        if (!sharedMujocoWasmModulePromise) {
          sharedMujocoWasmModulePromise = (async () => {
            try {
              const jsUrlObj = new URL(mujocoWasmUrl, window.location.href);
              const wasmBinUrl = new URL("mujoco.wasm" + (jsUrlObj.search || ""), jsUrlObj).href;
              const resp = await fetch(wasmBinUrl, { cache: "force-cache" });
              if (!resp.ok) return null;
              if (typeof WebAssembly.compileStreaming === "function") {
                try {
                  return await WebAssembly.compileStreaming(resp.clone());
                } catch {}
              }
              const bytes = await resp.arrayBuffer();
              return await WebAssembly.compile(bytes);
            } catch {
              return null;
            }
          })();
        }
        return sharedMujocoWasmModulePromise;
      }

      function resetSimWorkerSlot(slot, reason) {
        if (!slot) return;
        if (slot.worker) {
          try { slot.worker.terminate(); } catch {}
          slot.worker = null;
        }
        slot.initPromise = null;
        if (typeof slot.slotIdx === "number") {
          DetClientAssets.markError("wasm", `simWorker:${slot.slotIdx}`, reason || "reset");
        }
        if (slot.mountedScenes) slot.mountedScenes.clear();
        if (slot.loadedBaseHashes) slot.loadedBaseHashes.clear();
        for (const { reject, timer } of slot.pending.values()) {
          clearTimeout(timer);
          reject(new Error(reason || "Simulation worker reset"));
        }
        slot.pending.clear();
      }

      function callSimWorkerSlot(slot, type, payload, timeoutMs = 25000) {
        return new Promise((resolve, reject) => {
          if (!slot || !slot.worker) {
            reject(new Error("Sim worker unavailable"));
            return;
          }
          const reqId = simWorkerNextId++;
          const timer = setTimeout(() => {
            slot.pending.delete(reqId);
            reject(new Error(`Sim worker timeout (${type})`));
          }, timeoutMs);
          slot.pending.set(reqId, { resolve, reject, timer });
          slot.worker.postMessage({ reqId, type, ...(payload || {}) });
        });
      }

      function ensureSimWorkerSlot(idx = 0, warmMujoco = false, warmTaskId = "") {
        if (typeof Worker !== "function") {
          return Promise.reject(new Error("Web Workers unsupported in this browser."));
        }
        while (simPool.length <= idx) {
          simPool.push({
            slotIdx: simPool.length,
            worker: null,
            initPromise: null,
            pending: new Map(),
            mountedScenes: new Set(),
            loadedBaseHashes: new Set(),
          });
        }
        const slot = simPool[idx];
        if (slot.initPromise) return slot.initPromise;
        const workerUrl = `${basePath}/assets/sim_worker.js?v=${assetVer}`;
        const workerKey = `simWorker:${idx}`;
        DetClientAssets.markLoading("wasm", workerKey, { url: workerUrl });
        if (warmMujoco && mujocoWasmUrl) {
          DetClientAssets.markLoading("wasm", "mujocoWasm", { url: mujocoWasmUrl });
          if (!warmTaskId || warmTaskId === "halfcheetah") {
            DetClientAssets.markLoading("wasm", "halfCheetahXml");
          }
        }
        slot.initPromise = (async () => {
          await ensureFullTaskSpecs().catch(() => {});
          const w = new Worker(workerUrl, { type: "module" });
          slot.worker = w;
          w.addEventListener("message", (ev) => {
            const msg = ev.data || {};
            const entry = slot.pending.get(msg.reqId);
            if (!entry) return;
            clearTimeout(entry.timer);
            slot.pending.delete(msg.reqId);
            if (msg.ok) entry.resolve(msg);
            else entry.reject(new Error(msg.error || "Worker simulation failed"));
          });
          w.addEventListener("error", (ev) => {
            resetSimWorkerSlot(slot, ev.message || "Worker runtime error");
          });
          const sharedMod = (warmMujoco && mujocoWasmUrl) ? await getSharedMujocoWasmModule().catch(() => null) : null;
          const res = await callSimWorkerSlot(slot, "init", {
            task_specs: taskSpecs,
            basePath,
            assetVer,
            mujoco_wasm_url: mujocoWasmUrl,
            cheetahXmlUrl: `${basePath}/assets/half_cheetah.xml?v=${assetVer}`,
            wasmModule: sharedMod || null,
            warmMujoco,
            warmTaskId: warmTaskId || "",
          }, warmMujoco ? 45000 : 25000);
          DetClientAssets.markLoaded("wasm", workerKey, { url: workerUrl, value: true });
          if (warmMujoco && mujocoWasmUrl) {
            DetClientAssets.markLoaded("wasm", "mujocoWasm", { url: mujocoWasmUrl, value: true });
            if (!warmTaskId || warmTaskId === "halfcheetah") {
              DetClientAssets.markLoaded("wasm", "halfCheetahXml", { value: true });
            }
          }
          return res;
        })().catch((err) => {
          DetClientAssets.markError("wasm", workerKey, err);
          if (warmMujoco && mujocoWasmUrl && !DetClientAssets.isLoaded("wasm", "mujocoWasm")) {
            DetClientAssets.markError("wasm", "mujocoWasm", err);
          }
          resetSimWorkerSlot(slot, err && err.message ? err.message : "Worker init failed");
          throw err;
        });
        return slot.initPromise;
      }

      async function prepareSharedSimAssets(taskId, genomes, envParams = null) {
        const out = { baseModel: null, base_hash: "", physicsBuffer: null, scene_id: "" };
        const needsBase = isPopuloraTask(taskId);
        const manifest = resolveSceneManifest(taskId, envParams);
        if (!needsBase && !(manifest && manifest.scene_id)) return out;
        await ensureSceneCache().catch(() => {});
        if (!window.DetSceneCache) return out;
        const tasks = [];
        if (needsBase) {
          const first = Array.isArray(genomes) ? genomes.find((g) => g && (g.base_hash || g.baseHash)) : null;
          const bHash = first ? String(first.base_hash || first.baseHash) : "";
          const bmKey = `${taskId}:${bHash || "seed1"}`;
          tasks.push(
            DetClientAssets.loadOnce("baseModels", bmKey, () =>
              window.DetSceneCache.loadPopuloraBaseModel(basePath, taskId, bHash),
              { url: bHash ? `${basePath}/media/base_models/${bHash}.json?v=2` : `${basePath}/api/sim/base-model/?task=${taskId}` }
            ).then((bm) => {
              out.baseModel = bm;
              out.base_hash = (bm && (bm.base_hash || bm.baseHash)) || bHash;
            })
          );
        }
        if (manifest && manifest.scene_id) {
          out.scene_id = String(manifest.scene_id);
          tasks.push(
            DetClientAssets.loadOnce("physicsPacks", out.scene_id, () =>
              window.DetSceneCache.loadScenePhysicsBuffer(basePath, manifest)
            ).then((buf) => {
              out.physicsBuffer = buf;
            })
          );
        }
        if (tasks.length) await Promise.all(tasks);
        return out;
      }

      function slotExtraAssets(slot, shared) {
        const extra = {};
        if (!slot || !shared) return extra;
        if (shared.baseModel && shared.base_hash && !slot.loadedBaseHashes.has(shared.base_hash)) {
          extra.baseModel = shared.baseModel;
        }
        if (shared.physicsBuffer && shared.scene_id && !slot.mountedScenes.has(shared.scene_id)) {
          extra.physicsBuffer = shared.physicsBuffer;
        }
        return extra;
      }

      function markSlotAssetsLoaded(slot, shared) {
        if (!slot || !shared) return;
        if (shared.baseModel && shared.base_hash) slot.loadedBaseHashes.add(shared.base_hash);
        if (shared.physicsBuffer && shared.scene_id) slot.mountedScenes.add(shared.scene_id);
      }

      async function callSimWorkerPoolEval(taskId, genomes, evalSeeds, timeoutMs = 60000, envParams = null, respectSharedSeed = true) {
        const wasmTask = isWasmSimTask(taskId);
        const poolCount = genomes.length >= 2 ? Math.min(SIM_POOL_MAX, genomes.length) : 1;
        const [shared] = await Promise.all([
          prepareSharedSimAssets(taskId, genomes, envParams),
          ensureSimWorkerSlot(0, wasmTask, taskId),
        ]);
        if (poolCount === 1) {
          const slot0 = simPool[0];
          const extra0 = slotExtraAssets(slot0, shared);
          const resp0 = await callSimWorkerSlot(slot0, "evalBatch", { taskId, genomes, seeds: evalSeeds, env_params: envParams, respect_shared_seed: respectSharedSeed, ...extra0 }, timeoutMs);
          markSlotAssetsLoaded(slot0, shared);
          return resp0;
        }
        try {
          // Slot 0 already warmed mujoco.wasm into HTTP immutable cache; spin up parallel worker slots concurrently.
          await Promise.all(Array.from({ length: poolCount - 1 }, (_, k) => ensureSimWorkerSlot(k + 1, wasmTask, taskId)));
          const buckets = Array.from({ length: poolCount }, () => []);
          const bucketIdx = Array.from({ length: poolCount }, () => []);
          genomes.forEach((g, i) => {
            const wIdx = i % poolCount;
            buckets[wIdx].push(g);
            bucketIdx[wIdx].push(i);
          });
          const responses = await Promise.all(
            buckets.map(async (sub, k) => {
              const slot = simPool[k];
              const extra = slotExtraAssets(slot, shared);
              const r = await callSimWorkerSlot(slot, "evalBatch", { taskId, genomes: sub, seeds: evalSeeds, env_params: envParams, respect_shared_seed: respectSharedSeed, ...extra }, timeoutMs);
              markSlotAssetsLoaded(slot, shared);
              return r;
            })
          );
          const merged = new Array(genomes.length);
          let engine = "";
          responses.forEach((resp, k) => {
            if (resp.engine) engine = resp.engine;
            resp.items.forEach((it, bi) => { merged[bucketIdx[k][bi]] = it; });
          });
          return { ok: true, items: merged, engine };
        } catch (poolErr) {
          console.warn("Parallel WASM worker pool failed; falling back to single worker:", poolErr);
          await ensureSimWorkerSlot(0, wasmTask, taskId);
          const slot0 = simPool[0];
          const extra0 = slotExtraAssets(slot0, shared);
          const resp0 = await callSimWorkerSlot(slot0, "evalBatch", { taskId, genomes, seeds: evalSeeds, env_params: envParams, respect_shared_seed: respectSharedSeed, ...extra0 }, timeoutMs * 2);
          markSlotAssetsLoaded(slot0, shared);
          return resp0;
        }
      }

      async function fetchServerEvalBatch(taskId, genomes, seeds = null, includeRollout = true, envParams = null, respectSharedSeed = true) {
        const res = await fetch(`${basePath}/api/sim/eval-batch/`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          },
          body: JSON.stringify({
            task: taskId,
            genomes,
            seeds,
            include_rollout: includeRollout,
            env_params: envParams,
            respect_shared_seed: respectSharedSeed,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.ok || !Array.isArray(data.items)) {
          throw new Error(data.error || "Server evaluation failed.");
        }
        return data.items;
      }

      async function fetchServerRollout(taskId, genome, seed, maxSteps, nudge, includeGeoms = true, envParams = null) {
        const res = await fetch(`${basePath}/api/sim/rollout/`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          },
          body: JSON.stringify({
            task: taskId,
            genome,
            seed,
            max_steps: maxSteps,
            nudge,
            include_geoms: includeGeoms,
            env_params: envParams,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.ok || !data.rollout) {
          throw new Error(data.error || "Server rollout failed.");
        }
        return data.rollout;
      }

      const simInFlightBatches = new Map();

      function getCachedControlEntry(taskId, genome, envParams = null, evalSeeds = null) {
        const fp = genomeFingerprint(genome);
        const effSeeds = evalSeeds || goalEvalSeeds(taskId);
        const tKey = evalTaskCacheKey(taskId, envParams, effSeeds);
        const key = `${tKey}:${fp}`;
        if (simResultCache.has(key)) return simResultCache.get(key);
        if (taskId === "cartpole" && getEffectiveSimMode("cartpole") === "client") {
          if (!hasGenomePayload(genome)) return null;
          const s = evaluateCartpoleSummary(genome);
          const norm = normalizeControlSummary(s, "cartpole");
          const entry = { fp, summary: norm, primary_rollout: s.primary_rollout, engine: "client-js" };
          simResultCache.set(key, entry);
          return entry;
        }
        return null;
      }

      async function evaluateControlGenomes(taskId, genomes, seeds = null, envParams = null, opts = null) {
        const spec = getTaskSpec(taskId);
        const effMode = getEffectiveSimMode(taskId);
        const allowServer = Array.isArray(spec.sim_modes) && spec.sim_modes.includes("server");
        const autoSeeds = (!seeds && (taskId === "lunarlander" || taskId === "snake")) ? goalEvalSeeds(taskId) : null;
        const evalSeeds = Array.isArray(seeds) && seeds.length ? seeds : (autoSeeds || spec.eval_seeds || [0, 1]);
        const isDefault = !seeds || Boolean(autoSeeds) || Boolean(opts && opts.respectSharedSeed);
        const respectSharedSeed = !Array.isArray(seeds) || !seeds.length || Boolean(opts && opts.respectSharedSeed);
        const tKey = evalTaskCacheKey(taskId, envParams, evalSeeds);

        const wasmTask = isWasmSimTask(taskId);
        if (isDefault && effMode === "client" && wasmTask) {
          await hydrateControlEvalsFromDb(tKey, genomes, evalSeeds, simResultCache);
        }

        const missing = [];
        const missingIdx = [];
        const results = new Array(genomes.length).fill(null);

        genomes.forEach((g, idx) => {
          const fp = genomeFingerprint(g);
          const key = `${tKey}:${fp}`;
          if (isDefault && simResultCache.has(key)) {
            results[idx] = simResultCache.get(key);
          } else if (hasGenomePayload(g) || getIndividualUuid(g)) {
            missing.push(g);
            missingIdx.push({ idx, fp });
          }
        });

        if (missing.length === 0) return results;

        const stubGenomes = missing.filter((g) => !hasGenomePayload(g) && (getIndividualUuid(g) || g.kind === "populora"));
        if (stubGenomes.length > 0) {
          const curGoal = goalsByName.get(activeGoalName) || null;
          if (curGoal && Array.isArray(curGoal.genomes)) {
            const stubIdxs = [];
            for (const sg of stubGenomes) {
              const gIdx = curGoal.genomes.indexOf(sg);
              if (gIdx >= 0) stubIdxs.push(gIdx);
            }
            if (stubIdxs.length > 0) {
              await ensureGoalGenomesHydrated(curGoal, stubIdxs);
            }
          }
          const stillStubs = stubGenomes.filter((g) => !hasGenomePayload(g) && getIndividualUuid(g));
          if (stillStubs.length > 0) {
            await Promise.all(stillStubs.map((g) => ensureGenomeObjectHydrated(g, curGoal)));
          }
          for (let k = missing.length - 1; k >= 0; k--) {
            if (!hasGenomePayload(missing[k])) {
              missing.splice(k, 1);
              missingIdx.splice(k, 1);
            } else {
              missingIdx[k].fp = genomeFingerprint(missing[k]);
            }
          }
          if (missing.length === 0) return results;
        }

        if (taskId === "cartpole" && effMode === "client") {
          missing.forEach((g, mIdx) => {
            const raw = evaluateCartpoleSummary(g, evalSeeds);
            const norm = normalizeControlSummary(raw, "cartpole");
            const entry = { fp: missingIdx[mIdx].fp, summary: norm, primary_rollout: raw.primary_rollout, engine: "client-js" };
            if (isDefault) simResultCache.set(`${tKey}:${entry.fp}`, entry);
            results[missingIdx[mIdx].idx] = entry;
          });
          simEngineStatus = "client-ready";
          syncSimModeUI(taskId);
          return results;
        }

        const batchKey = isDefault ? `${effMode}:${tKey}:${missingIdx.map((m) => m.fp).join(",")}` : null;
        if (batchKey && simInFlightBatches.has(batchKey)) {
          await simInFlightBatches.get(batchKey);
          missingIdx.forEach(({ idx, fp }) => {
            results[idx] = simResultCache.get(`${tKey}:${fp}`) || null;
          });
          return results;
        }

        const runPromise = (async () => {
          let items = null;
          let engineUsed = effMode === "server" ? "server" : (wasmTask ? "client-wasm" : "client-js");
          if (effMode === "client") {
            try {
              const resp = await callSimWorkerPoolEval(taskId, missing, evalSeeds, 60000, envParams, respectSharedSeed);
              items = resp.items;
              engineUsed = resp.engine || engineUsed;
              simEngineStatus = engineUsed;
            } catch (err) {
              if (!allowServer) {
                simEngineStatus = "error";
                syncSimModeUI(taskId);
                throw err;
              }
              console.warn("Client simulation worker failed; falling back to server:", err);
              simEngineStatus = "fallback";
              engineUsed = "server";
              items = await fetchServerEvalBatch(taskId, missing, evalSeeds, isDefault, envParams, respectSharedSeed);
            }
          } else {
            simEngineStatus = "server";
            items = await fetchServerEvalBatch(taskId, missing, evalSeeds, isDefault, envParams, respectSharedSeed);
          }

          items.forEach((it, mIdx) => {
            const norm = normalizeControlSummary(it.summary, taskId);
            const entry = {
              fp: missingIdx[mIdx].fp,
              summary: norm,
              primary_rollout: it.primary_rollout || null,
              traj_sample: it.traj_sample || null,
              engine: engineUsed,
            };
            if (isDefault) {
              if (simResultCache.size > 2000) simResultCache.clear();
              simResultCache.set(`${tKey}:${entry.fp}`, entry);
              if (wasmTask && engineUsed !== "server") {
                queueControlEvalPersist(tKey, evalSeeds, entry);
              }
            }
            results[missingIdx[mIdx].idx] = entry;
          });
          syncSimModeUI(taskId);
        })();

        if (batchKey) {
          simInFlightBatches.set(batchKey, runPromise);
          try {
            await runPromise;
          } finally {
            simInFlightBatches.delete(batchKey);
          }
        } else {
          await runPromise;
        }
        return results;
      }

      async function fetchTaskRollout(taskId, genome, seed, maxSteps, nudge = null, includeActivations = true, includeGeoms = false, envParams = null) {
        if (genome && !hasGenomePayload(genome)) {
          await ensureGenomeObjectHydrated(genome, goalsByName.get(activeGoalName) || null);
        }
        const spec = getTaskSpec(taskId);
        const effMode = getEffectiveSimMode(taskId);
        const allowServer = Array.isArray(spec.sim_modes) && spec.sim_modes.includes("server");
        if (taskId === "cartpole" && effMode === "client") {
          const decoded = decodePolicyForTask(genome, "cartpole");
          const ro = cartpoleRollout(genome, seed, maxSteps);
          if (nudge === "left" || nudge === "right") {
            const sgn = nudge === "left" ? -1 : 1;
            let state = cartpoleReset(seed);
            state = [state[0], state[1] + sgn * 0.35, state[2], state[3] + sgn * 0.55];
            const states = [state];
            const forces = [];
            for (let t = 0; t < maxSteps; t++) {
              const u = cartpolePolicyAction(decoded, state);
              const res = cartpoleStep(state, u);
              forces.push(res.force);
              state = res.nextState;
              states.push(state);
              if (res.terminated) break;
            }
            ro.states = states;
            ro.forces = forces;
            ro.steps = forces.length;
          }
          if (includeActivations) {
            ro.stepActivations = ro.states.slice(0, -1).map((st) => {
              const obs = [
                st[0] / CARTPOLE_X_THRESHOLD,
                st[1] / 3.0,
                st[2] / CARTPOLE_THETA_THRESHOLD,
                st[3] / 3.0,
              ];
              return forwardPolicyWithTrace(decoded, obs).activations;
            });
          }
          return ro;
        }
        if (effMode === "client" && taskId !== "external") {
          try {
            const [shared] = await Promise.all([
              prepareSharedSimAssets(taskId, [genome], envParams),
              ensureSimWorkerSlot(0, isWasmSimTask(taskId), taskId),
            ]);
            const slot0 = simPool[0];
            const extra0 = slotExtraAssets(slot0, shared);
            const resp = await callSimWorkerSlot(slot0, "rollout", {
              taskId,
              genome,
              seed,
              max_steps: maxSteps,
              nudge,
              includeActivations,
              include_geoms: includeGeoms,
              env_params: envParams,
              ...extra0,
            }, 45000);
            markSlotAssetsLoaded(slot0, shared);
            simEngineStatus = resp.engine || "client-wasm";
            syncSimModeUI(taskId);
            return resp.rollout;
          } catch (err) {
            if (!allowServer) throw err;
            console.warn("Client rollout failed; falling back to server:", err);
            simEngineStatus = "fallback";
            syncSimModeUI(taskId);
          }
        }
        return fetchServerRollout(taskId, genome, seed, maxSteps, nudge, includeGeoms, envParams);
      }

      function ingestCrowdEvalItems(goalName, generation, items, quorumHint = null, islandId = getGoalIslandId(goalName)) {
        if (!Array.isArray(items)) return;
        if (typeof quorumHint === "number" && quorumHint > 0) crowdConfig.quorum = quorumHint;
        const pfx = islandScopePrefix(goalName, generation, islandId);
        for (const it of items) {
          if (!it || !it.hash) continue;
          const stored = normalizeClientEvalEntry(it);
          if (stored) crowdEvalCache.set(`${pfx}${it.hash}`, stored);
        }
      }

      function syncGoalPhaseFromCrowdResponse(goal, data, reqGen, reqIid) {
        if (!goal || !data || !data.ok) return;
        if (goal.generation !== reqGen || getGoalIslandId(goal) !== reqIid) return;
        if (typeof data.server_generation === "number" && data.server_generation > Number(goal.generation || 0)) {
          if (typeof requestGoalSelection === "function") {
            requestGoalSelection(goal.name, true);
          }
          return;
        }
        const prevPhase = goal.phase;
        const prevEvolving = Boolean(goal.evolving);
        const srvDone = typeof data.goal_verified_count === "number"
          ? data.goal_verified_count
          : (typeof data.completed_count === "number" ? data.completed_count : null);
        if (srvDone !== null && srvDone > Number(goal.sim_completed || 0)) {
          goal.sim_completed = srvDone;
        }
        if (typeof data.phase === "string" && data.phase) {
          if (data.phase === "voting" && goal.phase === "simulating") {
            goal.phase = "voting";
          } else if (data.phase === "evolving" && !goal.evolving) {
            goal.phase = "evolving";
            goal.evolving = true;
          }
        }
        if (goal === goalsByName.get(activeGoalName)) {
          handleActiveGoalPhaseSync(goal, prevPhase, prevEvolving);
        }
      }

      async function fetchCrowdRoomEvals(goal) {
        if (!goal) return [];
        const reqGen = goal.generation;
        const iid = getGoalIslandId(goal);
        const url = `${basePath}/api/rooms/${encodeURIComponent(roomName)}/crowd/evals/?goal=${encodeURIComponent(goal.name)}&island_id=${encodeURIComponent(iid)}&generation=${encodeURIComponent(reqGen)}&active_only=1`;
        try {
          const fetchOpts = {};
          if (goal.phase === "simulating") fetchOpts.cache = "no-store";
          if (typeof clientCid === "string" && clientCid) {
            fetchOpts.headers = { "X-Crowd-Peer": clientCid };
          }
          const res = await fetch(url, fetchOpts);
          const data = await res.json().catch(() => ({}));
          if (res.ok && data.ok && Array.isArray(data.items)) {
            goal._lastCrowdFetchGen = reqGen;
            goal._lastCrowdFetchPerf = performance.now();
            ingestCrowdEvalItems(goal.name, reqGen, data.items, data.quorum, iid);
            if (Array.isArray(data.rankings)) goal._crowdRankings = data.rankings;
            DetClientAssets.setGoalState(goal.name, { evalsLoaded: true, generation: Number(reqGen || 0) });
            syncGoalPhaseFromCrowdResponse(goal, data, reqGen, iid);
            return data.items;
          }
        } catch {}
        return [];
      }

      async function postCrowdRoomResults(goal, results) {
        if (!goal || !Array.isArray(results) || !results.length || crowdContributorState.quarantined) return null;
        const reqGen = goal.generation;
        const iid = getGoalIslandId(goal);
        try {
          const headers = {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          };
          if (typeof clientCid === "string" && clientCid) {
            headers["X-Crowd-Peer"] = clientCid;
          }
          const res = await fetch(`${basePath}/api/rooms/${encodeURIComponent(roomName)}/crowd/results/`, {
            method: "POST",
            headers,
            body: JSON.stringify({
              goal: goal.name,
              island_id: iid,
              generation: reqGen,
              results,
            }),
          });
          const data = await res.json().catch(() => ({}));
          if (res.ok && data.ok) {
            if (typeof data.contributor_reputation === "number") {
              crowdContributorState.reputation = data.contributor_reputation;
            }
            crowdContributorState.quarantined = Boolean(data.quarantined);
            if (Array.isArray(data.items)) {
              ingestCrowdEvalItems(goal.name, reqGen, data.items, data.quorum, iid);
            }
            if (Array.isArray(data.rankings)) {
              goal._crowdRankings = data.rankings;
            }
            if (goal.name === activeGoalName) {
              updateCrowdTrustPill(goal);
              updateCrowdShardBanner(goal);
            }
            syncGoalPhaseFromCrowdResponse(goal, data, reqGen, iid);
            return data;
          }
        } catch {}
        return null;
      }

      function updateCrowdShardBanner(goal) {
        if (!crowdShardBannerEl) return;
        const show = Boolean(goal && isGoalSharded(goal));
        crowdShardBannerEl.hidden = !show;
        if (!show) return;
        ensureDeferredUiStyles();
        const { total: pop, done: simDone } = countGoalCrowdProgress(goal);
        const spec = getTaskSpec(goalTaskId(goal));
        const thresh = Number(goal.crowd_shard_threshold || spec.crowd_shard_threshold || 16);
        const shardSize = Number(spec.crowd_shard_size || 4);
        if (crowdShardStatusEl) {
          crowdShardStatusEl.textContent = `${simDone}/${pop} simulated \u00b7 sharded (> ${thresh})`;
        }
        const shardFillEl = document.getElementById("crowd-shard-fill");
        if (shardFillEl) {
          const pct = pop > 0 ? Math.min(100, Math.round((simDone / pop) * 100)) : 0;
          shardFillEl.style.width = `${pct}%`;
        }
        const originUrl = window.location.origin + (basePath || "");
        const recBatch = pop >= 128 ? Math.max(shardSize, Math.min(32, Math.floor(pop / 32))) : shardSize;
        if (crowdShardCmdEl) {
          const islandFlag = getGoalNumIslands(goal) > 1 ? ` --island ${getGoalIslandId(goal)}` : "";
          crowdShardCmdEl.textContent = `uv run crowd_worker_${roomName}.py --url ${originUrl} --room ${roomName} --goal "${goal.name}"${islandFlag} --batch-size ${recBatch}`;
        }
        if (crowdShardSimBtn && !crowdShardSimBtn.dataset.busy) {
          crowdShardSimBtn.disabled = simDone >= pop;
          crowdShardSimBtn.textContent = simDone >= pop ? "All shards simulated" : "Simulate 1 shard";
        }
        if (crowdShardAutoBtn) {
          if (simDone >= pop && crowdAutoSimActive) {
            crowdAutoSimActive = false;
          }
          crowdShardAutoBtn.disabled = simDone >= pop;
          crowdShardAutoBtn.textContent = crowdAutoSimActive ? "Auto-sim: On" : "Auto-sim: Off";
          crowdShardAutoBtn.classList.toggle("active", crowdAutoSimActive);
        }
      }

      async function claimAndRunBrowserShard(goal) {
        if (!goal || !crowdShardSimBtn || crowdShardSimBtn.dataset.busy === "1") return 0;
        const taskId = goalTaskId(goal);
        const spec = getTaskSpec(taskId);
        const shardSize = Number(spec.crowd_shard_size || 4);
        const claimBatch = crowdAutoSimActive ? Math.max(shardSize, SIM_POOL_MAX * 2) : shardSize;
        const envParams = goal.env_params || null;
        crowdShardSimBtn.dataset.busy = "1";
        crowdShardSimBtn.disabled = true;
        crowdShardSimBtn.textContent = "Claiming shard...";
        let ranCount = 0;
        try {
          const res = await fetch(`${basePath}/api/rooms/${encodeURIComponent(roomName)}/crowd/claim/`, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": csrfToken,
            },
            body: JSON.stringify({
              goal: goal.name,
              island_id: getGoalIslandId(goal),
              batch_size: claimBatch,
            }),
          });
          const data = await res.json().catch(() => ({}));
          const shard = (res.ok && data.ok && Array.isArray(data.shard)) ? data.shard : [];
          if (!shard.length) {
            await fetchCrowdRoomEvals(goal);
            syncCrowdBadgesInDom(goal);
            updateCrowdShardBanner(goal);
            return 0;
          }
          crowdShardSimBtn.textContent = `Simulating ${shard.length}...`;
          const shardGenomes = shard.map((s) => s.genome);
          shard.forEach((s) => {
            if (typeof s.index === "number" && goal.genomes && goal.genomes[s.index] && s.genome) {
              Object.assign(goal.genomes[s.index], s.genome);
            }
          });
          const entries = await evaluateControlGenomes(taskId, shardGenomes, data.eval_seeds || null, data.env_params || envParams, { respectSharedSeed: true });
          const resultsPayload = [];
          shard.forEach((s, i) => {
            const ent = entries[i];
            if (!ent || !ent.summary) return;
            const item = { hash: s.hash, uuid: s.uuid, summary: ent.summary };
            if (Array.isArray(ent.traj_sample) && ent.traj_sample.length) item.traj_sample = ent.traj_sample;
            const replay = buildCompactCrowdReplay(ent);
            if (replay) item.replay = replay;
            resultsPayload.push(item);
          });
          if (resultsPayload.length) {
            await postCrowdRoomResults(goal, resultsPayload);
          }
          ranCount = resultsPayload.length;
          syncCrowdBadgesInDom(goal);
        } catch (err) {
          crowdAutoSimActive = false;
          showThrottleNotice(err.message || "Shard simulation failed.");
        } finally {
          delete crowdShardSimBtn.dataset.busy;
          updateCrowdShardBanner(goal);
        }
        return ranCount;
      }

      async function runCrowdAutoSimLoop() {
        while (crowdAutoSimActive) {
          const g = goalsByName.get(activeGoalName);
          if (!g || !isGoalSharded(g) || g.evolving || g.phase === "voting") {
            crowdAutoSimActive = false;
            updateCrowdShardBanner(g || null);
            break;
          }
          const n = await claimAndRunBrowserShard(g);
          if (!n) {
            crowdAutoSimActive = false;
            updateCrowdShardBanner(g);
            break;
          }
          await new Promise((r) => setTimeout(r, 40));
        }
      }

      if (crowdShardSimBtn) {
        crowdShardSimBtn.addEventListener("click", () => {
          const g = goalsByName.get(activeGoalName);
          if (g) claimAndRunBrowserShard(g);
        });
      }
      if (crowdShardAutoBtn) {
        crowdShardAutoBtn.addEventListener("click", () => {
          const g = goalsByName.get(activeGoalName);
          if (!g) return;
          crowdAutoSimActive = !crowdAutoSimActive;
          updateCrowdShardBanner(g);
          if (crowdAutoSimActive) runCrowdAutoSimLoop();
        });
      }
      if (crowdShardDlBtn) {
        crowdShardDlBtn.addEventListener("click", () => {
          const g = goalsByName.get(activeGoalName);
          const gParam = g ? `&goal=${encodeURIComponent(g.name)}` : "";
          window.location.assign(`${basePath}/export/crowd-worker/?room=${encodeURIComponent(roomName)}${gParam}`);
        });
      }
      if (crowdShardCopyBtn) {
        crowdShardCopyBtn.addEventListener("click", async () => {
          const text = crowdShardCmdEl ? crowdShardCmdEl.textContent : "";
          if (!text) return;
          try {
            await navigator.clipboard.writeText(text);
            crowdShardCopyBtn.textContent = "Copied!";
            setTimeout(() => { crowdShardCopyBtn.textContent = "Copy command"; }, 1400);
          } catch {}
        });
      }

      function ingestExternalEvalItems(goalName, generation, items, islandId = getGoalIslandId(goalName)) {
        if (!Array.isArray(items)) return;
        const pfx = islandScopePrefix(goalName, generation, islandId);
        for (const it of items) {
          if (!it || !it.hash) continue;
          const key = `${pfx}${it.hash}`;
          externalEvalCache.set(key, it);
        }
      }

      async function fetchExternalRoomEvals(goal) {
        if (!goal) return [];
        const iid = getGoalIslandId(goal);
        const url = `${basePath}/api/rooms/${encodeURIComponent(roomName)}/worker/evals/?goal=${encodeURIComponent(goal.name)}&island_id=${encodeURIComponent(iid)}&generation=${encodeURIComponent(goal.generation)}`;
        try {
          const res = await fetch(url);
          const data = await res.json().catch(() => ({}));
          if (res.ok && data.ok && Array.isArray(data.items)) {
            ingestExternalEvalItems(goal.name, goal.generation, data.items, iid);
            return data.items;
          }
        } catch {}
        return [];
      }

      function setSimExecutionMode(nextMode) {
        const mode = nextMode === "server" ? "server" : "client";
        if (simExecutionMode === mode) return;
        simExecutionMode = mode;
        localStorage.setItem("det_sim_mode", mode);
        simEngineStatus = mode === "server" ? "server" : "client-ready";
        simResultCache.clear();
        const goal = goalsByName.get(activeGoalName);
        if (goal) {
          syncSimModeUI(goalTaskId(goal));
          renderActiveGoal(true);
        }
      }
      if (simModeClientBtn) simModeClientBtn.addEventListener("click", () => setSimExecutionMode("client"));
      if (simModeServerBtn) simModeServerBtn.addEventListener("click", () => setSimExecutionMode("server"));

      function drawCartpolePose(ctx, state, force, width, height, trackY, scale, alpha, colorOverride) {
        if (!state) return;
        const x = state[0];
        const theta = state[2];
        const cx = width * 0.5 + x * scale;
        const cartW = Math.max(16, Math.round(width * 0.11));
        const cartH = Math.max(8, Math.round(cartW * 0.48));
        const poleLen = height * 0.34;
        const pivotY = trackY - cartH * 0.15;
        const tipX = cx + Math.sin(theta) * poleLen;
        const tipY = pivotY - Math.cos(theta) * poleLen;

        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.fillStyle = colorOverride || "#e4e4e7";
        ctx.beginPath();
        if (ctx.roundRect) {
          ctx.roundRect(cx - cartW * 0.5, trackY - cartH * 0.5, cartW, cartH, 3);
        } else {
          ctx.rect(cx - cartW * 0.5, trackY - cartH * 0.5, cartW, cartH);
        }
        ctx.fill();

        const poleColor = colorOverride || (
          Math.abs(theta) < 0.08 ? "#34d399" : (Math.abs(theta) < 0.16 ? "#f5c451" : "#fb7185")
        );
        ctx.strokeStyle = poleColor;
        ctx.lineWidth = Math.max(2, Math.round(width * 0.015));
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, pivotY);
        ctx.lineTo(tipX, tipY);
        ctx.stroke();

        ctx.fillStyle = "#09090b";
        ctx.strokeStyle = colorOverride || "#fafafa";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(cx, pivotY, Math.max(2, width * 0.01), 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        if (!colorOverride && Math.abs(force) > 0.25) {
          const arrowLen = (force / CARTPOLE_FORCE_MAG) * Math.max(14, width * 0.09);
          const ay = trackY + cartH * 0.5 + 8;
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cx, ay);
          ctx.lineTo(cx + arrowLen, ay);
          ctx.stroke();
        }
        ctx.restore();
      }

      function renderCartpoleStaticCanvas(genome, canvas, size = CONTROL_CARD_SIZE) {
        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;
        const summary = evaluateCartpoleSummary(genome);
        const ro = summary.primary_rollout;
        const states = ro.states;
        const steps = ro.steps;

        ctx.fillStyle = "#09090b";
        ctx.fillRect(0, 0, w, h);

        // Compact lineage thumbnail rendering
        if (w <= 40) {
          const pct = Math.min(1.0, summary.mean_steps / CARTPOLE_MAX_STEPS);
          const barColor = summary.solved ? "#34d399" : (summary.mean_steps >= 150 ? "#f5c451" : "#fb7185");
          const trackY = h * 0.62;
          const scale = (w - 8) / (2.0 * CARTPOLE_X_THRESHOLD);
          ctx.strokeStyle = "#3f3f46";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(4, trackY);
          ctx.lineTo(w - 4, trackY);
          ctx.stroke();
          const midState = states[Math.floor((states.length - 1) * 0.5)] || states[0];
          const cx = w * 0.5 + midState[0] * scale;
          const tipX = cx + Math.sin(midState[2]) * (h * 0.42);
          const tipY = trackY - Math.cos(midState[2]) * (h * 0.42);
          ctx.strokeStyle = barColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cx, trackY);
          ctx.lineTo(tipX, tipY);
          ctx.stroke();
          ctx.fillStyle = "#27272a";
          ctx.fillRect(3, h - 5, w - 6, 3);
          ctx.fillStyle = barColor;
          ctx.fillRect(3, h - 5, Math.max(2, Math.round((w - 6) * pct)), 3);
          return summary;
        }

        const margin = Math.round(w * 0.08);
        const usableW = w - 2 * margin;
        const trackY = Math.round(h * 0.56);
        const scale = usableW / (2.0 * CARTPOLE_X_THRESHOLD);

        // Subtle grid & bounds
        ctx.strokeStyle = "#18181f";
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
          const gx = margin + (usableW * g) / 4;
          ctx.beginPath();
          ctx.moveTo(gx, 16);
          ctx.lineTo(gx, trackY + 12);
          ctx.stroke();
        }
        ctx.strokeStyle = "#3f3f46";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(margin, trackY);
        ctx.lineTo(w - margin, trackY);
        ctx.stroke();
        ctx.strokeStyle = "rgba(251, 113, 133, 0.55)";
        for (const bx of [margin, w - margin]) {
          ctx.beginPath();
          ctx.moveTo(bx, trackY - 7);
          ctx.lineTo(bx, trackY + 7);
          ctx.stroke();
        }

        // Pole-tip trajectory path
        const poleLen = h * 0.34;
        ctx.strokeStyle = summary.solved ? "rgba(52, 211, 153, 0.38)" : "rgba(245, 196, 81, 0.35)";
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        const stride = Math.max(1, Math.floor(states.length / 60));
        for (let i = 0; i < states.length; i += stride) {
          const st = states[i];
          const tx = w * 0.5 + st[0] * scale + Math.sin(st[2]) * poleLen;
          const ty = trackY - Math.cos(st[2]) * poleLen;
          if (i === 0) ctx.moveTo(tx, ty);
          else ctx.lineTo(tx, ty);
        }
        ctx.stroke();

        // Ghost snapshots along trajectory
        const snaps = [0, 0.25, 0.5, 0.75];
        for (const frac of snaps) {
          const si = Math.min(states.length - 1, Math.floor((states.length - 1) * frac));
          drawCartpolePose(ctx, states[si], 0, w, h, trackY, scale, 0.22, "#71717a");
        }
        const finalState = states[states.length - 1];
        const finalForce = ro.forces.length > 0 ? ro.forces[ro.forces.length - 1] : 0;
        drawCartpolePose(ctx, finalState, finalForce, w, h, trackY, scale, 0.96, null);

        // Theta(t) stability waveform strip along bottom
        const waveTop = Math.round(h * 0.71);
        const waveH = Math.round(h * 0.23);
        const waveMidY = waveTop + waveH * 0.5;
        ctx.fillStyle = "#111116";
        ctx.fillRect(margin, waveTop, usableW, waveH);
        ctx.strokeStyle = "#27272a";
        ctx.lineWidth = 1;
        ctx.strokeRect(margin, waveTop, usableW, waveH);
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.beginPath();
        ctx.moveTo(margin, waveMidY);
        ctx.lineTo(w - margin, waveMidY);
        ctx.stroke();

        ctx.strokeStyle = summary.solved ? "#34d399" : (summary.mean_steps >= 150 ? "#f5c451" : "#fb7185");
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        const plotLen = Math.max(2, states.length);
        for (let i = 0; i < states.length; i += stride) {
          const px = margin + (i / (plotLen - 1)) * usableW;
          const normTh = Math.max(-1, Math.min(1, states[i][2] / CARTPOLE_THETA_THRESHOLD));
          const py = waveMidY - normTh * (waveH * 0.42);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
        return summary;
      }

      function renderCartpoleLiveFrame(canvas, state, force, stepIdx, maxSteps) {
        if (!state) return;
        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;
        const margin = Math.round(w * 0.08);
        const usableW = w - 2 * margin;
        const trackY = Math.round(h * 0.68);
        const scale = usableW / (2.0 * CARTPOLE_X_THRESHOLD);

        ctx.fillStyle = "#09090b";
        ctx.fillRect(0, 0, w, h);

        ctx.strokeStyle = "#18181f";
        ctx.lineWidth = 1;
        for (let g = 0; g <= 8; g++) {
          const gx = margin + (usableW * g) / 8;
          ctx.beginPath();
          ctx.moveTo(gx, 24);
          ctx.lineTo(gx, trackY + 18);
          ctx.stroke();
        }
        ctx.strokeStyle = "#52525b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(margin, trackY);
        ctx.lineTo(w - margin, trackY);
        ctx.stroke();
        ctx.strokeStyle = "#71717a";
        ctx.beginPath();
        ctx.moveTo(w * 0.5, trackY - 6);
        ctx.lineTo(w * 0.5, trackY + 6);
        ctx.stroke();
        ctx.strokeStyle = "#fb7185";
        for (const bx of [margin, w - margin]) {
          ctx.beginPath();
          ctx.moveTo(bx, trackY - 12);
          ctx.lineTo(bx, trackY + 12);
          ctx.stroke();
        }

        // Top progress bar
        ctx.fillStyle = "#1f1f26";
        ctx.fillRect(margin, 12, usableW, 5);
        ctx.fillStyle = stepIdx >= 490 ? "#34d399" : "#f5c451";
        ctx.fillRect(margin, 12, Math.round(usableW * Math.min(1, stepIdx / maxSteps)), 5);

        drawCartpolePose(ctx, state, force, w, h, trackY, scale, 1.0, null);
      }

      function make2DTaskRenderer({
        taskId,
        ensureLoader,
        getRenderer,
        drawCard,
        drawThumb,
        bg = "#090a10",
        passEnvParams = true,
        requireRollout = true,
        keepLargerCanvas = false,
      }) {
        const fillBg = (canvas) => {
          const ctx = canvas.getContext("2d");
          ctx.fillStyle = bg;
          ctx.fillRect(0, 0, canvas.width, canvas.height);
        };
        return {
          preload(genomes) {
            const g = passEnvParams ? (goalsByName.get(activeGoalName) || null) : null;
            return Promise.all([
              ensureLoader().catch(() => {}),
              evaluateControlGenomes(taskId, genomes || [], null, g ? g.env_params : null).catch(() => []),
            ]).then(([, entries]) => entries);
          },
          renderCard(genome, canvas, evalEntry) {
            if (!keepLargerCanvas || !canvas.width || canvas.width < CONTROL_CARD_SIZE) {
              canvas.width = CONTROL_CARD_SIZE;
              canvas.height = CONTROL_CARD_SIZE;
            }
            const ready = !requireRollout || Boolean(evalEntry && evalEntry.primary_rollout);
            const r = getRenderer();
            if (r && ready) return drawCard(r, canvas, evalEntry);
            fillBg(canvas);
            ensureLoader().then(() => {
              const r2 = getRenderer();
              if (canvas.isConnected && r2 && ready) drawCard(r2, canvas, evalEntry);
            }).catch(() => {});
          },
          renderLineageNode(node, canvas) {
            canvas.width = LINEAGE_CANVAS_SIZE;
            canvas.height = LINEAGE_CANVAS_SIZE;
            const cached = getControlLineageEntry(taskId, node);
            const r = getRenderer();
            if (r && (!requireRollout || (cached && cached.primary_rollout))) {
              return drawThumb(r, canvas, cached);
            }
            fillBg(canvas);
            ensureLoader().then(() => {
              const r2 = getRenderer();
              if (!canvas.isConnected || !r2) return;
              const c2 = getControlLineageEntry(taskId, node);
              if (!requireRollout || (c2 && c2.primary_rollout)) drawThumb(r2, canvas, c2);
            }).catch(() => {});
          },
        };
      }

      const TaskRenderers = {
        image: {
          preload(genomes, size) {
            return preloadImages(genomes, size);
          },
          renderCard(genome, canvas) {
            canvas.width = CANVAS_SIZE;
            canvas.height = CANVAS_SIZE;
            renderCppnToCanvas(genome, canvas, CANVAS_SIZE);
          },
          renderLineageNode(node, canvas) {
            canvas.width = LINEAGE_CANVAS_SIZE;
            canvas.height = LINEAGE_CANVAS_SIZE;
            renderCppnToCanvas(node, canvas, LINEAGE_CANVAS_SIZE);
          },
        },
        cartpole: {
          preload() {
            return Promise.resolve();
          },
          renderCard(genome, canvas) {
            const dim = Math.max(CONTROL_CARD_SIZE, canvas.width || 0);
            if (canvas.width !== dim || canvas.height !== dim) {
              canvas.width = dim;
              canvas.height = dim;
            }
            return renderCartpoleStaticCanvas(genome, canvas, dim);
          },
          renderLineageNode(node, canvas) {
            canvas.width = LINEAGE_CANVAS_SIZE;
            canvas.height = LINEAGE_CANVAS_SIZE;
            return renderCartpoleStaticCanvas(node, canvas, LINEAGE_CANVAS_SIZE);
          },
        },
        lunarlander: make2DTaskRenderer({
          taskId: "lunarlander",
          ensureLoader: ensureLunarRenderer,
          getRenderer: () => window.DetLunarRenderer,
          keepLargerCanvas: true,
          drawCard: (r, canvas, ev) =>
            r.renderLunarStaticCanvas(canvas, ev.primary_rollout, ev.summary || null, getTaskSpec("lunarlander").max_steps || 1000),
          drawThumb: (r, canvas, c) =>
            r.renderLunarLineageThumb(canvas, c.primary_rollout, c.summary || null),
        }),
        snake: make2DTaskRenderer({
          taskId: "snake",
          ensureLoader: ensureSnakeRenderer,
          getRenderer: () => window.DetSnakeRenderer,
          keepLargerCanvas: true,
          drawCard: (r, canvas, ev) => {
            const maxSteps = ev.primary_rollout?.max_steps || getTaskSpec("snake").max_steps || 40;
            return r.renderSnakeStaticCanvas(canvas, ev.primary_rollout, ev.summary || null, maxSteps);
          },
          drawThumb: (r, canvas, c) =>
            r.renderSnakeLineageThumb(canvas, c.primary_rollout, c.summary || null),
        }),
        halfcheetah: make2DTaskRenderer({
          taskId: "halfcheetah",
          ensureLoader: ensureCheetahRenderer,
          getRenderer: () => window.DetCheetahRenderer,
          keepLargerCanvas: true,
          bg: "#09090b",
          passEnvParams: false,
          requireRollout: false,
          drawCard: (r, canvas, ev) =>
            r.renderCheetahStaticCanvas(ev ? ev.summary : null, ev ? ev.primary_rollout : null, canvas),
          drawThumb: (r, canvas, c) =>
            r.renderCheetahStaticCanvas(c ? c.summary : null, c ? c.primary_rollout : null, canvas),
        }),
        external: {
          preload() {
            return Promise.resolve();
          },
          renderCard(genome, canvas, extEntry) {
            canvas.width = CONTROL_CARD_SIZE;
            canvas.height = CONTROL_CARD_SIZE;
            const ctx = canvas.getContext("2d");
            if (extEntry && extEntry.poster_data_url) {
              const img = new Image();
              img.onload = () => {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
              };
              img.src = extEntry.poster_data_url;
              return;
            }
            ctx.fillStyle = "#09090b";
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            ctx.strokeStyle = "#18181f";
            ctx.lineWidth = 1;
            for (let g = 24; g < canvas.width; g += 24) {
              ctx.beginPath(); ctx.moveTo(g, 0); ctx.lineTo(g, canvas.height); ctx.stroke();
              ctx.beginPath(); ctx.moveTo(0, g); ctx.lineTo(canvas.width, g); ctx.stroke();
            }
            ctx.fillStyle = extEntry ? "#7dd3fc" : "#71717a";
            ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.textAlign = "center";
            const label = extEntry && extEntry.summary && extEntry.summary.primary_display
              ? extEntry.summary.primary_display
              : "Awaiting worker";
            ctx.fillText(label, canvas.width * 0.5, canvas.height * 0.5);
          },
          renderLineageNode(node, canvas) {
            canvas.width = LINEAGE_CANVAS_SIZE;
            canvas.height = LINEAGE_CANVAS_SIZE;
            renderCppnToCanvas(node, canvas, LINEAGE_CANVAS_SIZE);
          },
        },
      };

      function renderPopuloraThumb(genome, canvas) {
        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;
        ctx.fillStyle = "#0b0b10";
        ctx.fillRect(0, 0, w, h);
        const seedHex = String((genome && (genome.hash || genome.base_hash)) || "a5c3f190");
        let seed = 0x811c9dc5;
        for (let i = 0; i < seedHex.length; i++) {
          seed = Math.imul(seed ^ seedHex.charCodeAt(i), 16777619) >>> 0;
        }
        const cols = 4;
        const pad = Math.max(2, Math.round(w * 0.1));
        const cell = (w - pad * 2) / cols;
        for (let r = 0; r < cols; r++) {
          for (let c = 0; c < cols; c++) {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            const v = ((seed >>> 16) & 0xff) / 255;
            ctx.fillStyle = (seed & 1)
              ? `rgba(52, 211, 153, ${(0.18 + 0.72 * v).toFixed(2)})`
              : `rgba(56, 189, 248, ${(0.16 + 0.68 * v).toFixed(2)})`;
            ctx.fillRect(pad + c * cell + 0.5, pad + r * cell + 0.5, Math.max(1, cell - 1), Math.max(1, cell - 1));
          }
        }
      }

      function isCardVisualReady(taskId, evalEntry, envParams = null) {
        if (taskId === "image" || taskId === "cartpole") return true;
        if (taskId === "external") return Boolean(evalEntry);
        if (taskId === "halfcheetah" || taskId === "lunarlander" || taskId === "snake") return Boolean(evalEntry && evalEntry.primary_rollout);
        if (isSceneTask(taskId)) {
          const sKey = resolveSceneKey(taskId, envParams);
          return Boolean(hasSceneReplayPoses(evalEntry) && sceneVisualPackCache.has(sKey));
        }
        return Boolean(evalEntry);
      }

      function syncCardLoadingState(card, taskId, evalEntry, envParams = null, isPendingShard = false) {
        if (!card) return;
        const ready = isCardVisualReady(taskId, evalEntry, envParams);
        card.classList.toggle("is-sharded-pending", Boolean(isPendingShard && !evalEntry));
        card.classList.toggle("is-awaiting-eval", Boolean(!ready && !(isPendingShard && !evalEntry)));
        const pill = card.querySelector(".sim-play-pill");
        if (pill) {
          pill.textContent = (!evalEntry && isPendingShard) ? "\u25b6 preview" : "\u25b6 live";
        }
      }

      function buildSkeletonGridFragment(count, isCtrl = false) {
        const safeCount = Math.max(1, Math.min(GRID_PAGE_SIZE, Number(count) || 8));
        const frag = document.createDocumentFragment();
        for (let i = 0; i < safeCount; i++) {
          const card = document.createElement("div");
          card.className = "genome-card is-skeleton-card";
          card.setAttribute("aria-hidden", "true");

          if (isCtrl) {
            const slotBadge = document.createElement("span");
            slotBadge.className = "sim-slot-badge";
            slotBadge.textContent = `#${i + 1}`;
            card.appendChild(slotBadge);

            const simBadge = document.createElement("span");
            simBadge.className = "sim-badge";
            const pillSkel = document.createElement("span");
            pillSkel.className = "skel-bar";
            pillSkel.style.setProperty("--skel-w", "52px");
            pillSkel.style.setProperty("--skel-h", "7px");
            simBadge.appendChild(pillSkel);
            card.appendChild(simBadge);
          }

          const thumb = document.createElement("span");
          thumb.className = "skel-thumb";
          card.appendChild(thumb);

          const footer = document.createElement("div");
          footer.className = "genome-footer";
          const score = document.createElement("span");
          score.className = "skel-bar";
          score.style.setProperty("--skel-w", "22px");
          score.style.setProperty("--skel-h", "8px");
          footer.appendChild(score);

          const btns = document.createElement("span");
          btns.className = "vote-btns";
          for (let b = 0; b < 4; b++) {
            const chip = document.createElement("span");
            chip.className = "skel-bar";
            chip.style.setProperty("--skel-w", b < 2 ? "20px" : "15px");
            chip.style.setProperty("--skel-h", "8px");
            btns.appendChild(chip);
          }
          footer.appendChild(btns);
          card.appendChild(footer);
          frag.appendChild(card);
        }
        return frag;
      }

      function renderLineageSkeleton(goal) {
        if (!lineagePanelEl) return;
        clearLineageThumbObserver();
        const total = Math.max(Number(goal && goal.lineage_total) || 0, Number(goal && goal.population_size) || 0);
        if (!goal || total <= 0) {
          lineagePanelEl.hidden = true;
          return;
        }
        lineagePanelEl.hidden = false;
        lineageViewportEl.hidden = lineageCollapsed;
        lineageToggleBtn.textContent = lineageCollapsed ? "Show" : "Hide";
        const genNum = Number(goal.generation || 0);
        lineageStatsEl.textContent = `${genNum + 1} gen${genNum === 0 ? "" : "s"} \u00b7 ${total} nodes`;
        if (lineageCollapsed) return;

        lineageSvgEl.replaceChildren();
        const col = document.createElement("div");
        col.className = "lineage-col current-gen";
        const hdr = document.createElement("div");
        hdr.className = "lineage-col-header";
        hdr.textContent = `Gen ${genNum} \u00b7 live`;
        col.appendChild(hdr);
        const nodeCount = Math.min(12, Math.max(3, Number(goal.population_size) || 8));
        for (let i = 0; i < nodeCount; i++) {
          const el = document.createElement("div");
          el.className = "lineage-node is-live";
          el.setAttribute("aria-hidden", "true");
          const th = document.createElement("span");
          th.className = "skel-thumb";
          th.style.borderRadius = "3px";
          el.appendChild(th);
          const meta = document.createElement("div");
          meta.className = "lineage-node-meta";
          const bar = document.createElement("span");
          bar.className = "skel-bar";
          bar.style.setProperty("--skel-w", "28px");
          bar.style.setProperty("--skel-h", "6px");
          meta.appendChild(bar);
          el.appendChild(meta);
          col.appendChild(el);
        }
        lineageColumnsEl.replaceChildren(col);
      }

      function renderLightweightSceneCardPreview(canvas, summary, rollout) {
        const ctx = canvas.getContext("2d");
        const w = canvas.width;
        const h = canvas.height;
        const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
        bgGrad.addColorStop(0, "#0b0b10");
        bgGrad.addColorStop(1, "#08080b");
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, w, h);

        const groundY = Math.round(h * 0.72);
        const gridStep = Math.max(16, Math.round(w / 6));
        ctx.strokeStyle = "rgba(255, 255, 255, 0.032)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let gx = gridStep; gx < w; gx += gridStep) {
          ctx.moveTo(gx + 0.5, 0);
          ctx.lineTo(gx + 0.5, h);
        }
        for (let gy = gridStep; gy < h; gy += gridStep) {
          ctx.moveTo(0, gy + 0.5);
          ctx.lineTo(w, gy + 0.5);
        }
        ctx.stroke();

        const poses = (rollout && rollout.body_poses) || [];
        const poseRow = poses.length ? poses[Math.min(poses.length - 1, Math.floor(poses.length * 0.75))] : null;
        if (!summary && !poseRow) {
          ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(10, groundY + 0.5);
          ctx.lineTo(w - 10, groundY + 0.5);
          ctx.stroke();

          const cx = Math.round(w * 0.5);
          const cy = Math.round(h * 0.46);
          const r = Math.max(12, Math.round(w * 0.12));
          ctx.strokeStyle = "rgba(161, 161, 170, 0.22)";
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = "rgba(161, 161, 170, 0.42)";
          ctx.beginPath();
          ctx.moveTo(cx - r * 0.24, cy - r * 0.34);
          ctx.lineTo(cx + r * 0.38, cy);
          ctx.lineTo(cx - r * 0.24, cy + r * 0.34);
          ctx.closePath();
          ctx.fill();

          if (w >= 110) {
            ctx.fillStyle = "rgba(161, 161, 170, 0.52)";
            ctx.font = `500 ${Math.max(9, Math.round(w * 0.064))}px ui-monospace, SFMono-Regular, Menlo, monospace`;
            ctx.textAlign = "center";
            ctx.fillText("hover / click 3D", cx, Math.round(h * 0.87));
            ctx.textAlign = "start";
          }
          return;
        }
        const solved = Boolean(summary && summary.solved);
        const ret = summary && typeof summary.return === "number" ? summary.return : (summary && summary.primary_value !== undefined ? Number(summary.primary_value) : -1);
        const accent = solved ? "#34d399" : (ret >= 20 ? "#f5c451" : "#fb7185");
        ctx.strokeStyle = "#3f3f46";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(8, groundY);
        ctx.lineTo(w - 8, groundY);
        ctx.stroke();
        if (poseRow && poseRow.length >= 7) {
          const tx = poseRow[0];
          const pxPerM = h * 1.9;
          ctx.fillStyle = accent;
          const nBodies = Math.floor(poseRow.length / 7);
          for (let b = 0; b < nBodies; b++) {
            const bx = poseRow[b * 7];
            const bz = poseRow[b * 7 + 2];
            const sx = w * 0.48 + (bx - tx) * pxPerM;
            const sy = groundY - bz * pxPerM;
            ctx.beginPath();
            ctx.arc(sx, sy, b === 0 ? Math.max(4, w * 0.04) : Math.max(2.5, w * 0.022), 0, Math.PI * 2);
            ctx.fill();
          }
        }
        const vxs = (rollout && rollout.vx_trace) || [];
        if (w > 60 && vxs.length >= 2) {
          const margin = Math.round(w * 0.07);
          const usableW = w - 2 * margin;
          const waveH = Math.round(h * 0.17);
          const waveTop = h - waveH - Math.round(h * 0.04);
          const midY = waveTop + waveH * 0.5;
          ctx.fillStyle = "rgba(12, 12, 16, 0.78)";
          ctx.fillRect(margin, waveTop, usableW, waveH);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
          ctx.lineWidth = 1;
          ctx.strokeRect(margin, waveTop, usableW, waveH);
          ctx.strokeStyle = accent;
          ctx.lineWidth = 1.35;
          ctx.beginPath();
          const stride = Math.max(1, Math.floor(vxs.length / 50));
          for (let i = 0; i < vxs.length; i += stride) {
            const px = margin + (i / (vxs.length - 1)) * usableW;
            const normV = Math.max(-1, Math.min(1, vxs[i] / 0.35));
            const py = midY - normV * (waveH * 0.42);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
        }
      }

      let sceneCardVisualObserver = null;
      const pendingVisualCanvases = new WeakMap();
      function observeSceneCardFor3dUpgrade(canvas, taskId, envParams, renderCallback) {
        pendingVisualCanvases.set(canvas, { taskId, env_params: envParams, renderCallback });
        if (typeof IntersectionObserver !== "function") {
          ensureSceneVisualResources(taskId, envParams).then((loaded) => {
            if (loaded && canvas.isConnected) renderCallback();
          });
          return;
        }
        if (!sceneCardVisualObserver) {
          sceneCardVisualObserver = new IntersectionObserver((entries) => {
            for (const entry of entries) {
              if (!entry.isIntersecting) continue;
              const cvs = entry.target;
              sceneCardVisualObserver.unobserve(cvs);
              const meta = pendingVisualCanvases.get(cvs);
              if (!meta) continue;
              ensureSceneVisualResources(meta.taskId, meta.env_params).then((loaded) => {
                if (loaded && cvs.isConnected) meta.renderCallback();
              });
            }
          }, { root: null, rootMargin: "160px" });
        }
        sceneCardVisualObserver.observe(canvas);
      }

      const sceneTaskRenderers = new Map();
      function getSceneTaskRenderer(taskId, envParams = null) {
        const sceneKey = resolveSceneKey(taskId, envParams);
        const cacheKey = `${taskId}@${sceneKey}`;
        if (sceneTaskRenderers.has(cacheKey)) return sceneTaskRenderers.get(cacheKey);
        const r = {
          preload(genomes) {
            return evaluateControlGenomes(taskId, genomes || [], null, envParams).catch(() => []);
          },
          renderCard(genome, canvas, evalEntry) {
            // Preserve SWIPE_SIM_SIZE (320px+) on Swipe cards instead of clobbering back to 160px!
            if (!canvas.width || canvas.width < CONTROL_CARD_SIZE) {
              canvas.width = CONTROL_CARD_SIZE;
              canvas.height = CONTROL_CARD_SIZE;
            }
            canvas._detEvalEntry = evalEntry || null;
            canvas._detGenome = genome || null;
            const pack = sceneVisualPackCache.get(sceneKey) || null;
            const parentCard = canvas.closest ? canvas.closest(".genome-card") : null;
            const activeGoalForCard = goalsByName.get(activeGoalName);
            const hasPoses = hasSceneReplayPoses(evalEntry);
            const pendingShard = Boolean(!evalEntry && activeGoalForCard && isGoalSharded(activeGoalForCard));
            if (pack && hasPoses && window.DetMujocoGL && typeof window.DetMujocoGL.renderSceneCardStatic === "function") {
              window.DetMujocoGL.renderSceneCardStatic(
                canvas,
                pack,
                evalEntry ? evalEntry.summary : null,
                evalEntry ? evalEntry.primary_rollout : null
              );
              syncCardLoadingState(parentCard, taskId, evalEntry, envParams, false);
              return;
            }
            renderLightweightSceneCardPreview(
              canvas,
              evalEntry ? evalEntry.summary : null,
              hasPoses ? evalEntry.primary_rollout : null
            );
            if (hasPoses) {
              if (parentCard) parentCard.classList.remove("is-awaiting-eval", "is-sharded-pending");
              observeSceneCardFor3dUpgrade(canvas, taskId, envParams, () => {
                if (canvas.isConnected && window.DetMujocoGL && sceneVisualPackCache.has(sceneKey)) {
                  const latest = canvas._detEvalEntry || evalEntry;
                  if (hasSceneReplayPoses(latest)) {
                    window.DetMujocoGL.renderSceneCardStatic(
                      canvas,
                      sceneVisualPackCache.get(sceneKey),
                      latest ? latest.summary : null,
                      latest ? latest.primary_rollout : null
                    );
                  }
                  syncCardLoadingState(canvas.closest(".genome-card"), taskId, latest, envParams, false);
                }
              });
            } else {
              syncCardLoadingState(parentCard, taskId, evalEntry, envParams, pendingShard);
            }
          },
          renderLineageNode(node, canvas) {
            canvas.width = LINEAGE_CANVAS_SIZE;
            canvas.height = LINEAGE_CANVAS_SIZE;
            const cached = getControlLineageEntry(taskId, node, envParams);
            const pack = sceneVisualPackCache.get(sceneKey) || null;
            if (cached && pack && window.DetMujocoGL && typeof window.DetMujocoGL.renderSceneCardStatic === "function") {
              window.DetMujocoGL.renderSceneCardStatic(canvas, pack, cached.summary, cached.primary_rollout);
              return;
            }
            renderPopuloraThumb(node, canvas);
          },
        };
        sceneTaskRenderers.set(cacheKey, r);
        return r;
      }

      function getTaskRenderer(goalOrTask) {
        const isObj = goalOrTask && typeof goalOrTask === "object";
        const tid = isObj ? goalTaskId(goalOrTask) : String(goalOrTask || "image");
        if (TaskRenderers[tid]) return TaskRenderers[tid];
        if (isSceneTask(tid)) return getSceneTaskRenderer(tid, isObj ? (goalOrTask.env_params || null) : null);
        return TaskRenderers.image;
      }

      const PREFERRED_USERNAME_KEY = "det_username";
      function normalizeAnonHandleBase(name) {
        const s = String(name || "").trim().slice(0, 24);
        return /^anon-[0-9a-f]{4}(?:-[2-9]\d*)+$/i.test(s) ? s.slice(0, 9) : s;
      }
      function isDisambiguatedVariantOf(actual, preferred) {
        const a = String(actual || "").trim().toLowerCase();
        const p = String(preferred || "").trim().toLowerCase();
        const m = a && p && a !== p ? a.match(/^(.+)-([2-9]\d*)$/) : null;
        if (!m) return false;
        return m[1] === p.slice(0, Math.max(1, 24 - m[2].length - 1));
      }

      const urlBootParams = (() => {
        try { return new URLSearchParams(window.location.search || ""); }
        catch { return new URLSearchParams(); }
      })();
      const initialMturkLocked = ["1", "true", "yes"].includes(
        String(urlBootParams.get("mturk") || urlBootParams.get("lock_focus") || urlBootParams.get("kiosk") || "").toLowerCase()
      );
      const initialFocusMode = initialMturkLocked || ["1", "true", "yes"].includes(
        String(urlBootParams.get("focus_mode") || urlBootParams.get("focus") || "").toLowerCase()
      ) || String(urlBootParams.get("mode") || "").toLowerCase() === "focus";
      const focusTargetVotes = Math.max(0, parseInt(urlBootParams.get("target_votes") || "0", 10) || 0);
      const focusAutoSwitch = ["1", "true", "yes"].includes(
        String(urlBootParams.get("auto_switch") || "").toLowerCase()
      );
      const urlWorkerHandle = (() => {
        const raw = (
          urlBootParams.get("workerId") ||
          urlBootParams.get("PROLIFIC_PID") ||
          urlBootParams.get("username") ||
          ""
        ).trim().slice(0, 24);
        return raw ? normalizeAnonHandleBase(raw) : "";
      })();

      let preferredUsername = (() => {
        if (urlWorkerHandle) return urlWorkerHandle;
        try {
          const raw = (localStorage.getItem(PREFERRED_USERNAME_KEY) || "").trim().slice(0, 24);
          const cleaned = normalizeAnonHandleBase(raw);
          if (cleaned !== raw) localStorage.setItem(PREFERRED_USERNAME_KEY, cleaned);
          return cleaned;
        } catch {
          return "";
        }
      })();
      const nameInput = document.getElementById("name-input");
      let savedUsername = preferredUsername;
      let pendingExplicitRename = false;
      let lastAutoReclaimAt = 0;
      nameInput.value = preferredUsername;

      const messagesEl = document.getElementById("messages");
      const chatForm = document.getElementById("chat-form");
      const chatInput = document.getElementById("chat-input");
      const sendBtn = document.getElementById("send-btn");
      const nameForm = document.getElementById("name-form");
      const nameBtn = document.getElementById("name-btn");
      let populationReady = false;

      function syncNameDirty() {
        const cur = nameInput.value.trim();
        const isDirty = populationReady && Boolean(cur) && cur !== savedUsername;
        nameForm.classList.toggle("is-dirty", isDirty);
        if (nameBtn) nameBtn.disabled = !isDirty;
      }
      syncNameDirty();
      const usersList = document.getElementById("users-list");
      const onlineCount = document.getElementById("online-count");
      const statusDot = document.getElementById("status-dot");
      const statusText = document.getElementById("status-text");

      const evoPanelEl = document.getElementById("evo-panel");
      const cursorLayerEl = document.getElementById("cursor-layer");
      const panelLoadingSheenEl = document.getElementById("panel-loading-sheen");
      const handleSectionEl = document.querySelector(".handle-section");
      const handleLoadingOverlayEl = document.getElementById("handle-loading-overlay");
      const goalTabsEl = document.getElementById("goal-tabs");
      const addGoalBtn = document.getElementById("add-goal-btn");
      const newRoomBtn = document.getElementById("new-room-btn");
      const newRoomModalEl = document.getElementById("new-room-modal");
      const newRoomForm = document.getElementById("new-room-form");
      const newRoomNameInput = document.getElementById("new-room-name");
      const newRoomTaskSelect = document.getElementById("new-room-task");
      const newRoomDescriptionInput = document.getElementById("new-room-description");
      const newRoomPopInput = document.getElementById("new-room-pop");
      const newRoomPopRangeEl = newRoomModalEl
        ? newRoomModalEl.querySelector(".seed-pop-ctrl .ga-param-range")
        : null;
      const newRoomMinVotesInput = document.getElementById("new-room-min-votes");
      const newRoomMaxVotesInput = document.getElementById("new-room-max-votes");
      const newRoomSigmaInput = document.getElementById("new-room-sigma");
      const newRoomEliteInput = document.getElementById("new-room-elite");
      const newRoomCrossoverInput = document.getElementById("new-room-crossover");
      const newRoomBroodInput = document.getElementById("new-room-brood");
      const seedFileInput = document.getElementById("seed-file-input");
      const seedDropzoneEl = document.getElementById("seed-dropzone");
      const seedDropzoneMainEl = document.getElementById("seed-dropzone-main");
      const seedCapacityHintEl = document.getElementById("seed-capacity-hint");
      const seedTrayWrapEl = document.getElementById("seed-tray-wrap");
      const seedTrayTitleEl = document.getElementById("seed-tray-title");
      const seedTrayEl = document.getElementById("seed-tray");
      const seedClearBtn = document.getElementById("seed-clear-btn");
      const newRoomErrorEl = document.getElementById("new-room-error");
      const newRoomSubmitBtn = document.getElementById("new-room-submit");
      const newRoomCloseBtn = document.getElementById("new-room-close");
      const newRoomCancelBtn = document.getElementById("new-room-cancel");
      const activeGoalTitle = document.getElementById("active-goal-title");
      const activeGoalGen = document.getElementById("active-goal-gen");
      const phaseStepperEl = document.getElementById("phase-stepper");
      const roundVoteText = document.getElementById("round-vote-text");
      const userVoteBudgetEl = document.getElementById("user-vote-budget");
      const throttleBannerEl = document.getElementById("throttle-banner");
      const roundTimerEl = document.getElementById("round-timer");
      const evolveNowBtn = document.getElementById("evolve-now-btn");
      const roundProgressEl = document.getElementById("round-progress");
      const tabAllBtn = document.getElementById("tab-all");
      const tabUnvotedBtn = document.getElementById("tab-unvoted");
      const tabAllCountEl = document.getElementById("tab-all-count");
      const tabUnvotedCountEl = document.getElementById("tab-unvoted-count");
      const viewGridBtn = document.getElementById("view-grid-btn");
      const viewSwipeBtn = document.getElementById("view-swipe-btn");
      const viewFocusBtn = document.getElementById("view-focus-btn");
      const focusModeBarEl = document.getElementById("focus-mode-bar");
      const focusConnDotEl = document.getElementById("focus-conn-dot");
      const focusGoalNameEl = document.getElementById("focus-goal-name");
      const focusGenPillEl = document.getElementById("focus-gen-pill");
      const focusSessionPillEl = document.getElementById("focus-session-pill");
      const focusRoundPillEl = document.getElementById("focus-round-pill");
      const focusCopyLinkBtn = document.getElementById("focus-copy-link-btn");
      const focusExitBtn = document.getElementById("focus-exit-btn");
      const focusTopProgressEl = document.getElementById("focus-top-progress");
      const focusTopProgressFillEl = document.getElementById("focus-top-progress-fill");
      const focusGenToastEl = document.getElementById("focus-gen-toast");
      const sortTabsEl = document.getElementById("sort-tabs");
      const sortStepsBtn = document.getElementById("sort-steps-btn");
      const sortSlotBtn = document.getElementById("sort-slot-btn");
      const nextUnvotedBtn = document.getElementById("next-unvoted-btn");
      const genomeGridEl = document.getElementById("genome-grid");
      const swipeStageEl = document.getElementById("swipe-stage");
      const swipeAmbientEl = document.getElementById("swipe-ambient");
      const swipeHudPosEl = document.getElementById("swipe-hud-pos");
      const swipeHudFillEl = document.getElementById("swipe-hud-fill");
      const swipeTallyUpEl = document.getElementById("swipe-tally-up");
      const swipeTallyDownEl = document.getElementById("swipe-tally-down");
      const swipeLockNoteEl = document.getElementById("swipe-lock-note");
      const swipeDeckWrapEl = document.getElementById("swipe-deck-wrap");
      const swipeUndoBtn = document.getElementById("swipe-undo-btn");
      const swipeDownBtn = document.getElementById("swipe-down-btn");
      const swipeSkipBtn = document.getElementById("swipe-skip-btn");
      const swipeUpBtn = document.getElementById("swipe-up-btn");
      const swipeInspectBtn = document.getElementById("swipe-inspect-btn");
      const fsSwipeLikeEl = document.getElementById("fs-swipe-like");
      const fsSwipeNopeEl = document.getElementById("fs-swipe-nope");
      const evoWorkspaceEl = document.getElementById("evo-workspace");
      const privateEmptyStateEl = document.getElementById("private-empty-state");
      const emptyCancelBtn = document.getElementById("empty-cancel-btn");
      const emptyGoalForm = document.getElementById("empty-goal-form");
      const emptyTaskSelect = document.getElementById("empty-task-select");
      const emptyGoalInput = document.getElementById("empty-goal-input");
      const emptyPopInput = document.getElementById("empty-pop-input");
      const emptyPopRangeEl = emptyPopInput && emptyPopInput.closest(".ga-param-card")
        ? emptyPopInput.closest(".ga-param-card").querySelector(".ga-param-range")
        : null;
      const emptyMinVotesInput = document.getElementById("empty-min-votes-input");
      const emptyMaxVotesInput = document.getElementById("empty-max-votes-input");
      const emptySigmaInput = document.getElementById("empty-sigma-input");
      const emptyEliteInput = document.getElementById("empty-elite-input");
      const emptyCrossoverInput = document.getElementById("empty-crossover-input");
      const emptyBroodInput = document.getElementById("empty-brood-input");
      const newRoomEnvHyperparamsEl = document.getElementById("new-room-env-hyperparams");
      const emptyEnvHyperparamsEl = document.getElementById("empty-env-hyperparams");
      const individualsPanelEl = document.getElementById("individuals-panel");
      const individualsListEl = document.getElementById("individuals-list");
      const indPanelCountEl = document.getElementById("ind-panel-count");
      const indShowAllBtn = document.getElementById("ind-show-all-btn");
      const indHiddenSummaryEl = document.getElementById("ind-hidden-summary");
      const indSearchInput = document.getElementById("ind-search-input");
      const leftRailExpandBtn = document.getElementById("left-rail-expand-btn");
      const leftRailCollapseBtn = document.getElementById("left-rail-collapse-btn");

      const newRoomFormCtrls = {
        popInput: newRoomPopInput,
        popRangeEl: newRoomPopRangeEl,
        minVotesInput: newRoomMinVotesInput,
        maxVotesInput: newRoomMaxVotesInput,
        eliteInput: newRoomEliteInput,
        envHyperparamsEl: newRoomEnvHyperparamsEl,
        popTouched: false,
        minVotesTouched: false,
        maxVotesTouched: false,
        eliteTouched: false,
      };
      const emptyFormCtrls = {
        popInput: emptyPopInput,
        popRangeEl: emptyPopRangeEl,
        minVotesInput: emptyMinVotesInput,
        maxVotesInput: emptyMaxVotesInput,
        eliteInput: emptyEliteInput,
        envHyperparamsEl: emptyEnvHyperparamsEl,
        popTouched: false,
        minVotesTouched: false,
        maxVotesTouched: false,
        eliteTouched: false,
      };
      const lineagePanelEl = document.getElementById("lineage-panel");
      const lineageStatsEl = document.getElementById("lineage-stats");
      const lineageViewportEl = document.getElementById("lineage-viewport");
      const lineageCanvasWrapEl = document.getElementById("lineage-canvas-wrap");
      const lineageSvgEl = document.getElementById("lineage-svg");
      const lineageColumnsEl = document.getElementById("lineage-columns");
      const lineageModeActiveBtn = document.getElementById("lineage-mode-active");
      const lineageModeAllBtn = document.getElementById("lineage-mode-all");
      const lineageToggleBtn = document.getElementById("lineage-toggle-btn");

      function renderEnvHyperparamFields(taskId, containerEl) {
        if (!containerEl) return;
        const spec = getTaskSpec(taskId);
        const hSpecs = Array.isArray(spec.hyperparam_specs) ? spec.hyperparam_specs : [];
        if (!hSpecs.length) {
          containerEl.hidden = true;
          containerEl.replaceChildren();
          return;
        }
        const prevValues = {};
        containerEl.querySelectorAll("[data-env-param]").forEach((el) => {
          prevValues[el.dataset.envParam] = el.type === "checkbox" ? String(el.checked) : el.value;
        });
        containerEl.replaceChildren();
        for (const h of hSpecs) {
          const key = String(h.key || "");
          if (!key) continue;
          const hType = String(h.type || "select").toLowerCase();
          const wrap = document.createElement("label");
          wrap.className = "env-hyperparam-field";
          const lbl = document.createElement("span");
          lbl.className = "env-hyperparam-label";
          const rangeHint = (typeof h.min === "number" && typeof h.max === "number") ? ` (${h.min}\u2013${h.max})` : "";
          lbl.textContent = `${h.label || key}${rangeHint}`;
          wrap.appendChild(lbl);

          const initRaw = prevValues[key] !== undefined
            ? prevValues[key]
            : (initialEnvParams[key] !== undefined ? initialEnvParams[key] : h.default);

          if (hType === "select") {
            const sel = document.createElement("select");
            sel.className = "task-select";
            sel.dataset.envParam = key;
            sel.dataset.envType = "select";
            const options = Array.isArray(h.options) ? h.options : [];
            for (const optDef of options) {
              const opt = document.createElement("option");
              opt.value = String(optDef.value);
              opt.textContent = String(optDef.label || optDef.value);
              sel.appendChild(opt);
            }
            const cand = String(initRaw ?? "");
            if (cand && Array.from(sel.options).some((o) => o.value === cand)) {
              sel.value = cand;
            }
            wrap.appendChild(sel);
          } else if (hType === "float" || hType === "number" || hType === "int") {
            const inp = document.createElement("input");
            inp.type = "number";
            inp.className = "pop-input";
            inp.style.width = "100%";
            inp.style.textAlign = "left";
            inp.style.padding = "0.36rem 0.52rem";
            inp.dataset.envParam = key;
            inp.dataset.envType = hType;
            if (typeof h.min === "number") inp.min = String(h.min);
            if (typeof h.max === "number") inp.max = String(h.max);
            if (typeof h.step === "number") inp.step = String(h.step);
            inp.value = String(initRaw ?? "");
            wrap.appendChild(inp);
          } else if (hType === "bool") {
            const inp = document.createElement("input");
            inp.type = "checkbox";
            inp.dataset.envParam = key;
            inp.dataset.envType = "bool";
            inp.checked = initRaw === true || initRaw === "true" || initRaw === "1";
            wrap.appendChild(inp);
          }

          if (h.description) {
            const desc = document.createElement("span");
            desc.className = "env-hyperparam-desc";
            desc.textContent = String(h.description);
            wrap.appendChild(desc);
          }
          containerEl.appendChild(wrap);
        }
        containerEl.hidden = false;
      }

      function collectEnvHyperparams(containerEl) {
        const out = {};
        if (!containerEl || containerEl.hidden) return out;
        containerEl.querySelectorAll("[data-env-param]").forEach((el) => {
          const k = el.dataset.envParam;
          if (!k) return;
          const t = el.dataset.envType || "select";
          if (t === "bool") {
            out[k] = Boolean(el.checked);
          } else if (t === "float" || t === "number" || t === "int") {
            let num = Number(el.value);
            if (Number.isFinite(num)) {
              if (el.min !== "") num = Math.max(Number(el.min), num);
              if (el.max !== "") num = Math.min(Number(el.max), num);
              out[k] = t === "int" ? Math.round(num) : Math.round(num * 10000) / 10000;
            }
          } else if (el.value) {
            out[k] = el.value;
          }
        });
        return out;
      }

      function parseClampedInt(inputEl, minVal, maxVal, fallback) {
        if (!inputEl) return Math.max(minVal, Math.min(maxVal, fallback));
        const val = parseInt(inputEl.value, 10);
        if (Number.isNaN(val)) return Math.max(minVal, Math.min(maxVal, fallback));
        return Math.max(minVal, Math.min(maxVal, val));
      }

      function parsePopValue(inputEl, fallback = initialPop, maxVal = 1024, minVal = 3) {
        return parseClampedInt(inputEl, minVal, maxVal, fallback);
      }

      function applyTaskDefaults(taskId, ctrls) {
        const spec = getTaskSpec(taskId);
        const minPop = spec.min_pop_size || 3;
        const maxPop = spec.max_pop_size || 1024;
        if (ctrls.envHyperparamsEl) {
          renderEnvHyperparamFields(taskId, ctrls.envHyperparamsEl);
        }
        if (ctrls.popInput) {
          ctrls.popInput.min = String(minPop);
          ctrls.popInput.max = String(maxPop);
          if (!ctrls.popTouched) {
            const nextDefault = spec.kind === "control"
              ? (spec.default_pop_size || 30)
              : Math.min(maxPop, Math.max(minPop, initialPop));
            ctrls.popInput.value = String(nextDefault);
          } else {
            const cur = parseInt(ctrls.popInput.value, 10);
            if (!Number.isNaN(cur)) {
              ctrls.popInput.value = String(Math.max(minPop, Math.min(maxPop, cur)));
            }
          }
        }
        if (ctrls.minVotesInput && !ctrls.minVotesTouched) {
          const nextMinVotes = spec.default_min_votes > 0
            ? spec.default_min_votes
            : (initialTask === "image" ? initialMinVotes : defaultMinVotes);
          ctrls.minVotesInput.value = String(nextMinVotes);
        }
        if (ctrls.maxVotesInput && !ctrls.maxVotesTouched) {
          const nextMaxVotes = (typeof spec.default_max_votes === "number" && spec.default_max_votes > 0)
            ? spec.default_max_votes
            : initialMaxVotes;
          ctrls.maxVotesInput.value = String(nextMaxVotes);
        }
        if (ctrls.eliteInput && !ctrls.eliteTouched) {
          const nextElite = typeof spec.default_elite_frac === "number"
            ? spec.default_elite_frac
            : initialEliteFrac;
          ctrls.eliteInput.value = nextElite.toFixed(2);
        }
        if (ctrls.popRangeEl) {
          ctrls.popRangeEl.textContent = `${minPop}\u2013${maxPop}`;
        }
      }

      function parseMinVotesValue(inputEl, fallback = initialMinVotes) {
        return parseClampedInt(inputEl, 1, 1024, fallback);
      }

      function parseMaxVotesValue(inputEl, fallback = initialMaxVotes) {
        return parseClampedInt(inputEl, 1, 256, fallback);
      }

      function parseClampedFloat(inputEl, minVal, maxVal, fallback) {
        if (!inputEl) return Math.max(minVal, Math.min(maxVal, fallback));
        const val = parseFloat(inputEl.value);
        if (Number.isNaN(val)) return Math.max(minVal, Math.min(maxVal, fallback));
        return Math.round(Math.max(minVal, Math.min(maxVal, val)) * 100) / 100;
      }

      function parseSigmaValue(inputEl, fallback = initialMutSigma) {
        return parseClampedFloat(inputEl, 0.05, 1.0, fallback);
      }

      function parseEliteValue(inputEl, fallback = initialEliteFrac) {
        return parseClampedFloat(inputEl, 0.0, 0.5, fallback);
      }

      function parseCrossoverValue(inputEl, fallback = initialCrossoverRate) {
        return parseClampedFloat(inputEl, 0.0, 1.0, fallback);
      }

      function parseBroodSizeValue(inputEl, fallback = initialBroodSize) {
        return parseClampedInt(inputEl, 1, 8, fallback);
      }

      const TAB_CID_KEY = "det_tab_cid";
      const UNLOAD_MARK_KEY = "det_tab_unload";
      const ROOM_CIDS_KEY = `det_room_cids_${roomName}`;
      const isValidCid = (val) => typeof val === "string" && /^[a-zA-Z0-9_-]{8,40}$/.test(val);

      function generateClientCid() {
        if (window.crypto?.randomUUID) return window.crypto.randomUUID().replace(/-/g, "");
        return Array.from({ length: 4 }, () => Math.floor((Math.random() + 1) * 0x100000000).toString(16).slice(1)).join("");
      }

      function readTrackedRoomCids() {
        try {
          const parsed = JSON.parse(localStorage.getItem(ROOM_CIDS_KEY) || "[]");
          const cutoff = Date.now() - 300000;
          return Array.isArray(parsed)
            ? parsed.filter((e) => e && isValidCid(e.cid) && Number(e.ts || 0) > cutoff).slice(0, 8)
            : [];
        } catch {
          return [];
        }
      }

      function recordTrackedRoomCid(cid) {
        if (!isValidCid(cid)) return;
        try {
          const next = [{ cid, ts: Date.now() }, ...readTrackedRoomCids().filter((e) => e.cid !== cid)].slice(0, 8);
          localStorage.setItem(ROOM_CIDS_KEY, JSON.stringify(next));
        } catch {}
      }

      let clientCid = "";
      let reusedReloadCid = false;
      let releaseCidLockFn = null;
      let connectInFlight = false;

      function releaseCidLock() {
        const fn = releaseCidLockFn;
        releaseCidLockFn = null;
        if (fn) try { fn(); } catch {}
      }

      function commitClientCid(cid, isReload = false) {
        clientCid = cid;
        reusedReloadCid = isReload;
        try { sessionStorage.setItem(TAB_CID_KEY, cid); } catch {}
        recordTrackedRoomCid(cid);
        return cid;
      }

      function tryAcquireCidLock(cid, waitMs = 0) {
        if (!isValidCid(cid)) return Promise.resolve(false);
        if (!navigator.locks?.request) return Promise.resolve(true);

        return new Promise((resolve) => {
          let done = false;
          const finish = (ok) => { if (!done) { done = true; resolve(ok); } };
          const ctrl = waitMs > 0 && typeof AbortController === "function" ? new AbortController() : null;
          const timer = waitMs > 0 ? setTimeout(() => { ctrl?.abort(); finish(false); }, waitMs) : null;
          const opts = waitMs <= 0 ? { ifAvailable: true } : (ctrl ? { signal: ctrl.signal } : {});

          navigator.locks.request(`det_tab_cid_${cid}`, opts, (lock) => {
            if (timer) clearTimeout(timer);
            if (!lock || done) return finish(false);
            return new Promise((release) => {
              releaseCidLock();
              releaseCidLockFn = release;
              finish(true);
            });
          }).catch(() => {
            if (timer) clearTimeout(timer);
            finish(waitMs <= 0);
          });
        });
      }

      async function resolveClientCid() {
        let sessionCid = "";
        let justUnloaded = false;
        let sameRoomUnload = false;
        try {
          const rawMark = sessionStorage.getItem(UNLOAD_MARK_KEY);
          if (rawMark) {
            sessionStorage.removeItem(UNLOAD_MARK_KEY);
            const mark = JSON.parse(rawMark);
            if (mark && Date.now() - Number(mark.ts || 0) < 30000) {
              justUnloaded = true;
              sameRoomUnload = mark.room === roomName;
            }
          }
          const stored = sessionStorage.getItem(TAB_CID_KEY);
          if (isValidCid(stored)) sessionCid = stored;
        } catch {}

        const isReload = (() => {
          try { return performance.getEntriesByType?.("navigation")?.[0]?.type === "reload"; }
          catch { return false; }
        })();

        // 1. Reuse this tab's persistent sessionStorage cid across reloads/navigations (brief lock grace window on reload).
        if (sessionCid) {
          let ok = await tryAcquireCidLock(sessionCid, 0);
          if (!ok && (justUnloaded || isReload)) ok = await tryAcquireCidLock(sessionCid, 180);
          if (ok) return commitClientCid(sessionCid, isReload || sameRoomUnload);
        } else if (navigator.locks?.request) {
          // 2. Fresh tab: reclaim an unlocked cid from a recently-closed tab so any lingering server socket is evicted.
          for (const entry of readTrackedRoomCids()) {
            if (await tryAcquireCidLock(entry.cid, 0)) return commitClientCid(entry.cid, false);
          }
        }

        // 3. Independent live tab (or duplicated tab whose lock is held): mint a distinct cid.
        const fresh = generateClientCid();
        await tryAcquireCidLock(fresh, 0);
        return commitClientCid(fresh, false);
      }

      function rotateClientCidForDuplicateTab() {
        releaseCidLock();
        const fresh = commitClientCid(generateClientCid(), false);
        tryAcquireCidLock(fresh, 0);
      }

      let clientCidReady = resolveClientCid();

      let socket = null;
      let isConnected = false;
      let isPageUnloading = false;
      let clientHeartbeatTimer = null;
      let lastServerMsgAt = 0;
      let goalsByName = new Map();
      let goalOrder = [];
      let activeGoalName = null;
      let activeGoalRenderToken = 0;
      let gridFilter = "all";
      let focusMode = initialFocusMode;
      const mturkLocked = initialMturkLocked;
      let preFocusViewMode = "grid";
      let focusSessionVotes = 0;
      let focusTargetDismissed = false;
      let focusCompleteNotified = false;
      let focusGenToastTimer = 0;
      let viewMode = (() => {
        if (initialFocusMode) return "swipe";
        try {
          const saved = localStorage.getItem("det_view_mode");
          if (saved === "swipe" || saved === "grid") return saved;
        } catch {}
        try {
          if (typeof window !== "undefined" && window.innerWidth < 640 && window.matchMedia && window.matchMedia("(pointer: coarse)").matches) {
            return "swipe";
          }
        } catch {}
        return "grid";
      })();
      if (focusMode) {
        document.body.classList.add("is-focus-mode");
        if (mturkLocked) document.body.classList.add("is-mturk-locked");
      }
      let controlSortMode = "steps";
      let activeHoverAnim = null;
      let swipeLiveAnim = null;
      const SWIPE_IMAGE_SIZE = 256;
      const SWIPE_SIM_SIZE = 320;
      const swipeState = {
        goalKey: "",
        queue: [],
        history: [],
        dragging: false,
        hydrateToken: 0,
      };
      let addingExtraGoal = false;
      let lineageFilter = "active";
      let lineageCollapsed = (() => {
        try { return localStorage.getItem("det_lineage_open") !== "1"; } catch { return true; }
      })();
      let throttleTimer = null;
      let roundStatusTimer = null;
      let lastJumpIdx = -1;
      // Track local client's thumbs-up/down highlights per "goal:generation:index" -> -1|0|1
      const myVotes = new Map();
      // Track individuals hidden by researcher per "${goalName}:${generation}:${uuidOrIdx}"
      const hiddenIndividuals = new Set();
      let individualsPanelCollapsed = (() => {
        if (typeof window !== "undefined" && window.innerWidth < 1060) return true;
        try {
          const saved = localStorage.getItem("det_ind_panel_v2");
          if (saved === "1") return true;
          if (saved === "0") return false;
        } catch {}
        return false;
      })();

      const leftRailBackdropEl = document.getElementById("left-rail-backdrop");
      const mobileBottomNavEl = document.getElementById("mobile-bottom-nav");
      const mobileMetaToggleEl = document.getElementById("mobile-meta-toggle");
      const mobileNavIndCntEl = document.getElementById("mobile-nav-ind-cnt");
      const mobileNavOnlineCntEl = document.getElementById("mobile-nav-online-cnt");
      const mobileNavChatDotEl = document.getElementById("mobile-nav-chat-dot");
      const gridUnvotedEmptyEl = document.getElementById("grid-unvoted-empty");
      const gridShowAllBtnEl = document.getElementById("grid-show-all-btn");
      const swipeSrStatusEl = document.getElementById("swipe-sr-status");
      let activeMobileTab = "evolve";
      document.body.dataset.mobileTab = activeMobileTab;

      function announceSwipeStatus(msg) {
        if (!swipeSrStatusEl || !msg) return;
        swipeSrStatusEl.textContent = "";
        requestAnimationFrame(() => {
          if (swipeSrStatusEl) swipeSrStatusEl.textContent = msg;
        });
      }

      function syncBodyModalLock() {
        const fsModal = document.getElementById("fullscreen-modal");
        const nrModal = document.getElementById("new-room-modal");
        const isModal = document.getElementById("islands-modal");
        const anyModalOpen = Boolean(
          (fsModal && !fsModal.hidden) ||
          (nrModal && !nrModal.hidden) ||
          (isModal && !isModal.hidden) ||
          (window.innerWidth < 1060 && populationReady && !individualsPanelCollapsed)
        );
        document.body.classList.toggle("modal-open", anyModalOpen);
      }

      function syncMobileBottomNavUI() {
        if (!mobileBottomNavEl) return;
        const indOpen = window.innerWidth < 768 && populationReady && !individualsPanelCollapsed;
        mobileBottomNavEl.querySelectorAll(".mobile-nav-btn[data-mobile-tab]").forEach((btn) => {
          const tab = btn.dataset.mobileTab;
          const isActive = tab === "individuals" ? indOpen : (!indOpen && tab === activeMobileTab);
          btn.classList.toggle("active", isActive);
          if (isActive) btn.setAttribute("aria-current", "page");
          else btn.removeAttribute("aria-current");
        });
      }

      function setMobileTab(tab) {
        if (tab === "individuals") {
          if (!populationReady) return;
          setIndividualsPanelCollapsed(!individualsPanelCollapsed);
          return;
        }
        if (window.innerWidth < 768 && !individualsPanelCollapsed) {
          setIndividualsPanelCollapsed(true);
        }
        activeMobileTab = tab === "chat" || tab === "lineage" ? tab : "evolve";
        document.body.dataset.mobileTab = activeMobileTab;
        if (activeMobileTab === "chat") {
          if (mobileNavChatDotEl) mobileNavChatDotEl.hidden = true;
          requestAnimationFrame(() => {
            if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
          });
        } else if (activeMobileTab === "lineage") {
          ensureDeferredUiStyles();
          if (lineageCollapsed) {
            lineageCollapsed = false;
            try { localStorage.setItem("det_lineage_collapsed", "0"); } catch {}
          }
          const g = goalsByName.get(activeGoalName);
          if (g) {
            renderLineageTree(g);
            requestAnimationFrame(() => drawLineageEdges(g));
          }
        }
        syncMobileBottomNavUI();
      }

      if (mobileMetaToggleEl) {
        mobileMetaToggleEl.addEventListener("click", () => {
          const open = document.body.classList.toggle("mobile-controls-open");
          mobileMetaToggleEl.setAttribute("aria-expanded", open ? "true" : "false");
        });
      }
      if (mobileBottomNavEl) {
        mobileBottomNavEl.addEventListener("click", (e) => {
          const btn = e.target && e.target.closest(".mobile-nav-btn[data-mobile-tab]");
          if (!btn) return;
          setMobileTab(btn.dataset.mobileTab);
        });
      }
      if (gridShowAllBtnEl) {
        gridShowAllBtnEl.addEventListener("click", () => {
          if (tabAllBtn) tabAllBtn.click();
        });
      }

      function syncIndividualsPanelCollapsed() {
        const ready = populationReady;
        const isNarrow = window.innerWidth < 1060;
        const hidePanel = !ready || individualsPanelCollapsed;
        if (individualsPanelEl) {
          individualsPanelEl.hidden = hidePanel;
          individualsPanelEl.classList.toggle("is-collapsed", hidePanel);
        }
        if (leftRailExpandBtn) {
          leftRailExpandBtn.hidden = !ready || !individualsPanelCollapsed;
        }
        if (leftRailBackdropEl) {
          leftRailBackdropEl.hidden = !ready || individualsPanelCollapsed || !isNarrow;
        }
        document.body.classList.toggle("left-rail-collapsed", individualsPanelCollapsed);
        document.body.classList.toggle("left-rail-open", !individualsPanelCollapsed);
        syncBodyModalLock();
        syncMobileBottomNavUI();
      }
      syncIndividualsPanelCollapsed();
      let lastLeftRailWasNarrow = typeof window !== "undefined" && window.innerWidth < 1060;
      window.addEventListener("resize", () => {
        const isNarrow = window.innerWidth < 1060;
        if (isNarrow !== lastLeftRailWasNarrow) {
          lastLeftRailWasNarrow = isNarrow;
          if (isNarrow) {
            individualsPanelCollapsed = true;
          } else {
            try {
              individualsPanelCollapsed = localStorage.getItem("det_ind_panel_v2") === "1";
            } catch {
              individualsPanelCollapsed = false;
            }
          }
        }
        syncIndividualsPanelCollapsed();
      });

      function setIndividualsPanelCollapsed(collapsed) {
        individualsPanelCollapsed = Boolean(collapsed);
        if (window.innerWidth >= 1060) {
          try { localStorage.setItem("det_ind_panel_v2", individualsPanelCollapsed ? "1" : "0"); } catch {}
        }
        syncIndividualsPanelCollapsed();
        if (!individualsPanelCollapsed) {
          renderIndividualsPanel(goalsByName.get(activeGoalName));
        }
      }

      if (leftRailCollapseBtn) {
        leftRailCollapseBtn.addEventListener("click", () => setIndividualsPanelCollapsed(true));
      }
      if (leftRailExpandBtn) {
        leftRailExpandBtn.addEventListener("click", () => setIndividualsPanelCollapsed(false));
      }
      if (leftRailBackdropEl) {
        leftRailBackdropEl.addEventListener("click", () => setIndividualsPanelCollapsed(true));
      }

      function hiddenIndividualKey(goal, idx) {
        if (!goal) return "";
        const g = goal.genomes && goal.genomes[idx];
        const u = getIndividualUuid(g);
        return `${goal.name}:${goal.generation}:${u || idx}`;
      }

      function isIndividualHidden(goal, idx) {
        const k = hiddenIndividualKey(goal, idx);
        return k ? hiddenIndividuals.has(k) : false;
      }

      function toggleHideIndividual(goal, idx) {
        const k = hiddenIndividualKey(goal, idx);
        if (!k) return;
        if (hiddenIndividuals.has(k)) hiddenIndividuals.delete(k);
        else hiddenIndividuals.add(k);
        if (isWindowedGrid(goal)) {
          renderActiveGoal(true);
        } else {
          applyCardFilter(true);
          updateVoteCards();
          renderIndividualsPanel(goal);
        }
      }

      function showAllHiddenIndividuals(goal) {
        if (!goal) return;
        const prefix = `${goal.name}:${goal.generation}:`;
        for (const k of Array.from(hiddenIndividuals)) {
          if (k.startsWith(prefix)) hiddenIndividuals.delete(k);
        }
        if (isWindowedGrid(goal)) {
          renderActiveGoal(true);
        } else {
          applyCardFilter(true);
          updateVoteCards();
          renderIndividualsPanel(goal);
        }
      }

      if (indShowAllBtn) {
        indShowAllBtn.addEventListener("click", () => {
          showAllHiddenIndividuals(goalsByName.get(activeGoalName));
        });
      }
      if (indSearchInput) {
        indSearchInput.addEventListener("input", () => {
          indPanelRenderLimit = IND_PANEL_STEP;
          renderIndividualsPanel(goalsByName.get(activeGoalName));
        });
      }

      function isWindowedGrid(goal) {
        return Boolean(goal && Array.isArray(goal.genomes) && goal.genomes.length > GRID_WINDOW_THRESHOLD);
      }

      function goalPageKey(goal) {
        return goal ? `${goal.name}:${goal.generation ?? 0}` : "";
      }

      function getGoalGridPage(goal, totalItems) {
        const k = goalPageKey(goal);
        const maxPage = Math.max(0, Math.ceil(Math.max(0, totalItems) / GRID_PAGE_SIZE) - 1);
        const raw = k && goalGridPageMap.has(k) ? Number(goalGridPageMap.get(k) || 0) : 0;
        const clamped = Math.max(0, Math.min(maxPage, Number.isFinite(raw) ? raw : 0));
        if (k) goalGridPageMap.set(k, clamped);
        return clamped;
      }

      function setGoalGridPage(goal, page, totalItems = null) {
        const k = goalPageKey(goal);
        if (!k) return 0;
        const capItems = totalItems !== null ? totalItems : (goal && Array.isArray(goal.genomes) ? goal.genomes.length : 0);
        const maxPage = Math.max(0, Math.ceil(Math.max(0, capItems) / GRID_PAGE_SIZE) - 1);
        const clamped = Math.max(0, Math.min(maxPage, Math.floor(Number(page) || 0)));
        goalGridPageMap.set(k, clamped);
        return clamped;
      }

      function getGoalEvalEntry(goal, genome) {
        if (!goal || !genome) return null;
        const taskId = goalTaskId(goal);
        if (taskId === "external") {
          return getExternalEvalEntry(goal.name, goal.generation, genome);
        }
        const envParams = goal.env_params || null;
        const localEnt = getCachedControlEntry(taskId, genome, envParams);
        if (localEnt) return localEnt;
        const spec = getTaskSpec(taskId);
        return spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, genome) : null;
      }

      function compareControlSummaries(sa, sb, ia, ib) {
        const va = sa ? Number(sa.primary_value ?? -1e9) : -1e9;
        const vb = sb ? Number(sb.primary_value ?? -1e9) : -1e9;
        if (vb !== va) return vb - va;
        if (sa && sb && typeof sa.mean_abs_x === "number" && typeof sb.mean_abs_x === "number" && sa.mean_abs_x !== sb.mean_abs_x) {
          return sa.mean_abs_x - sb.mean_abs_x;
        }
        return ia - ib;
      }

      function getGoalOrderedIndices(goal, includeHidden = false, ignoreFilter = false) {
        if (!goal || !Array.isArray(goal.genomes)) return [];
        const indices = [];
        for (let i = 0; i < goal.genomes.length; i++) {
          if (!includeHidden && isIndividualHidden(goal, i)) continue;
          if (!ignoreFilter && gridFilter === "unvoted" && hasMyVote(goal, i)) continue;
          indices.push(i);
        }
        if (isControlGoal(goal) && controlSortMode === "steps" && indices.length > 1) {
          const summaries = new Map(indices.map((i) => [i, getGoalEvalEntry(goal, goal.genomes[i])?.summary || null]));
          indices.sort((a, b) => compareControlSummaries(summaries.get(a), summaries.get(b), a, b));
        }
        return indices;
      }

      function getGoalPageSlice(goal) {
        const ordered = getGoalOrderedIndices(goal);
        const curPage = getGoalGridPage(goal, ordered.length);
        const startPos = curPage * GRID_PAGE_SIZE;
        return {
          ordered,
          curPage,
          totalPages: Math.max(1, Math.ceil(ordered.length / GRID_PAGE_SIZE)),
          startPos,
          endPos: Math.min(ordered.length, startPos + GRID_PAGE_SIZE),
          slice: ordered.slice(startPos, startPos + GRID_PAGE_SIZE),
        };
      }

      function hasWindowedSliceChanged(goal, cardRefs) {
        if (!isWindowedGrid(goal) || controlSortMode !== "steps") return false;
        const { slice } = getGoalPageSlice(goal);
        return slice.length !== cardRefs.length || slice.some((idxVal, pos) => cardRefs[pos]?.idx !== idxVal);
      }

      function stepGridPage(delta) {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isWindowedGrid(goal)) return;
        const { ordered, curPage, totalPages } = getGoalPageSlice(goal);
        const nextPage = curPage + delta;
        if (nextPage < 0 || nextPage >= totalPages) return;
        setGoalGridPage(goal, nextPage, ordered.length);
        renderActiveGoal(true);
        if (gridPageBarEl) gridPageBarEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }

      if (gridPagePrevBtn) gridPagePrevBtn.addEventListener("click", () => stepGridPage(-1));
      if (gridPageNextBtn) gridPageNextBtn.addEventListener("click", () => stepGridPage(1));

      function focusCardInGrid(idx, openModal = false) {
        const goal = goalsByName.get(activeGoalName);
        if (!goal) return;
        if (window.innerWidth < 768) {
          if (activeMobileTab !== "evolve") setMobileTab("evolve");
          if (!individualsPanelCollapsed) setIndividualsPanelCollapsed(true);
        }
        let needsRerender = false;
        if (isIndividualHidden(goal, idx)) {
          hiddenIndividuals.delete(hiddenIndividualKey(goal, idx));
          if (isWindowedGrid(goal)) needsRerender = true;
          else applyCardFilter(true);
        }
        if (isSwipeViewActive(goal)) {
          focusIndexInSwipeDeck(goal, idx);
          renderIndividualsPanel(goal);
          if (openModal) openFullscreen(idx);
          return;
        }
        if (isWindowedGrid(goal)) {
          if (gridFilter === "unvoted" && hasMyVote(goal, idx)) {
            gridFilter = "all";
            if (tabAllBtn) tabAllBtn.classList.add("active");
            if (tabUnvotedBtn) tabUnvotedBtn.classList.remove("active");
            needsRerender = true;
          }
          const ordered = getGoalOrderedIndices(goal);
          const pos = ordered.indexOf(idx);
          if (pos >= 0) {
            const targetPage = Math.floor(pos / GRID_PAGE_SIZE);
            if (targetPage !== getGoalGridPage(goal, ordered.length) || !genomeGridEl.querySelector(`.genome-card[data-idx="${idx}"]`)) {
              setGoalGridPage(goal, targetPage, ordered.length);
              needsRerender = true;
            }
          }
          if (needsRerender) renderActiveGoal(true);
        }
        const card = genomeGridEl.querySelector(`.genome-card[data-idx="${idx}"]`);
        if (card) {
          card.hidden = false;
          card.scrollIntoView({ behavior: "smooth", block: "nearest" });
          genomeGridEl.querySelectorAll(".genome-card").forEach((c) => c.classList.remove("jump-focus"));
          card.classList.add("jump-focus");
          setTimeout(() => card.classList.remove("jump-focus"), 1300);
        }
        renderIndividualsPanel(goal);
        if (openModal) openFullscreen(idx);
      }

      function renderIndividualsPanel(goal) {
        if (!individualsListEl) return;
        const totalCnt = goal && Array.isArray(goal.genomes) && goal.genomes_loaded !== false ? goal.genomes.length : 0;
        if (indPanelCountEl) indPanelCountEl.textContent = String(totalCnt);
        if (leftRailExpandBtn) {
          const spanCnt = leftRailExpandBtn.querySelector(".left-rail-fab-label");
          if (spanCnt) spanCnt.textContent = `Individuals (${totalCnt})`;
        }
        if (mobileNavIndCntEl) {
          mobileNavIndCntEl.textContent = String(totalCnt);
          mobileNavIndCntEl.hidden = totalCnt <= 0;
        }
        // Skip expensive ~600-node DOM rebuild on every peer vote while drawer is collapsed!
        if (individualsPanelCollapsed) return;
        if (!goal || !Array.isArray(goal.genomes) || goal.genomes_loaded === false) {
          if (indPanelCountEl) indPanelCountEl.textContent = "0";
          if (indShowAllBtn) indShowAllBtn.hidden = true;
          if (indHiddenSummaryEl) indHiddenSummaryEl.hidden = true;
          individualsListEl.replaceChildren();
          return;
        }
        const taskId = goalTaskId(goal);
        const isCtrl = isControlGoal(goal);
        const query = indSearchInput ? indSearchInput.value.trim().toLowerCase().replace(/^#/, "") : "";
        const total = goal.genomes.length;
        let hiddenCount = 0;
        const matchedIndices = [];

        for (let idx = 0; idx < total; idx++) {
          const g = goal.genomes[idx];
          if (!g) continue;
          if (isIndividualHidden(goal, idx)) hiddenCount += 1;
          if (query) {
            const indUuid = getIndividualUuid(g);
            const slotText = `${idx + 1}`;
            const matchUuid = indUuid && indUuid.includes(query);
            const matchSlot = slotText === query || `#${slotText}`.includes(query);
            const matchId = g.id !== undefined && String(g.id) === query;
            if (!matchUuid && !matchSlot && !matchId) continue;
          }
          matchedIndices.push(idx);
        }

        const frag = document.createDocumentFragment();
        const renderCap = Math.min(matchedIndices.length, Math.max(IND_PANEL_STEP, indPanelRenderLimit));
        for (let m = 0; m < renderCap; m++) {
          const idx = matchedIndices[m];
          const g = goal.genomes[idx];
          const indUuid = getIndividualUuid(g);
          const hidden = isIndividualHidden(goal, idx);

          const row = document.createElement("div");
          const isSwipeTop = isSwipeViewActive(goal) && swipeState.queue.length > 0 && swipeState.queue[0] === idx;
          row.className = "ind-row"
            + (hidden ? " is-hidden-ind" : "")
            + ((fullscreenIdx === idx || isSwipeTop) ? " is-active" : "");
          row.setAttribute("role", "listitem");
          row.dataset.idx = String(idx);
          if (indUuid) row.dataset.uuid = indUuid;

          const main = document.createElement("div");
          main.className = "ind-row-main";

          const slotSpan = document.createElement("span");
          slotSpan.className = "ind-slot";
          slotSpan.textContent = `#${idx + 1}`;
          main.appendChild(slotSpan);

          const uuidSpan = document.createElement("span");
          uuidSpan.className = "ind-uuid";
          uuidSpan.textContent = indUuid ? indUuid : `id:${g.id ?? idx}`;
          main.appendChild(uuidSpan);

          const metricSpan = document.createElement("span");
          metricSpan.className = "ind-metric";
          if (isCtrl) {
            const ent = taskId === "external"
              ? getExternalEvalEntry(goal.name, goal.generation, g)
              : (getCachedControlEntry(taskId, g, goal.env_params || null) || getCrowdTrustEntry(goal.name, goal.generation, g));
            const disp = ent && ent.summary ? (ent.summary.badge_text || ent.summary.primary_display || "") : "";
            metricSpan.textContent = disp;
          } else {
            const v = goal.votes && goal.votes[idx];
            if (v && v.score !== 0) metricSpan.textContent = v.score > 0 ? `+${v.score}` : String(v.score);
          }
          main.appendChild(metricSpan);
          row.appendChild(main);

          const actions = document.createElement("div");
          actions.className = "ind-row-actions";

          if (indUuid) {
            const linkBtn = document.createElement("button");
            linkBtn.type = "button";
            linkBtn.className = "ind-icon-btn ind-link-btn";
            linkBtn.title = `Copy link to #${indUuid}`;
            linkBtn.textContent = "\u29c9";
            linkBtn.addEventListener("click", (ev) => {
              ev.stopPropagation();
              copyIndividualLink(indUuid, linkBtn);
            });
            actions.appendChild(linkBtn);
          }

          const inspectBtn = document.createElement("button");
          inspectBtn.type = "button";
          inspectBtn.className = "ind-icon-btn ind-inspect-btn";
          inspectBtn.title = "Inspect individual in full screen";
          inspectBtn.textContent = "\u2922";
          inspectBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            openFullscreen(idx);
          });
          actions.appendChild(inspectBtn);

          const hideBtn = document.createElement("button");
          hideBtn.type = "button";
          hideBtn.className = "ind-icon-btn ind-hide-btn" + (hidden ? " is-hidden-state" : "");
          hideBtn.setAttribute("aria-pressed", hidden ? "true" : "false");
          hideBtn.title = hidden ? "Unhide individual in grid" : "Hide individual from grid";
          hideBtn.textContent = hidden ? "show" : "hide";
          hideBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            toggleHideIndividual(goal, idx);
          });
          actions.appendChild(hideBtn);

          row.appendChild(actions);
          row.addEventListener("click", (ev) => {
            if (ev.shiftKey) {
              toggleHideIndividual(goal, idx);
              return;
            }
            if (window.innerWidth < 1060) {
              setIndividualsPanelCollapsed(true);
            }
            focusCardInGrid(idx, false);
          });
          row.addEventListener("dblclick", () => openFullscreen(idx));
          frag.appendChild(row);
        }

        if (matchedIndices.length > renderCap) {
          const moreBtn = document.createElement("button");
          moreBtn.type = "button";
          moreBtn.className = "ind-more-btn";
          moreBtn.textContent = `Show more (${renderCap} / ${matchedIndices.length})`;
          moreBtn.addEventListener("click", () => {
            indPanelRenderLimit = renderCap + IND_PANEL_STEP;
            renderIndividualsPanel(goal);
          });
          frag.appendChild(moreBtn);
        }

        individualsListEl.replaceChildren(frag);
        if (indPanelCountEl) {
          indPanelCountEl.textContent = hiddenCount > 0 ? `${total - hiddenCount}/${total}` : String(total);
        }
        if (indShowAllBtn) {
          indShowAllBtn.hidden = hiddenCount === 0;
        }
        if (indHiddenSummaryEl) {
          indHiddenSummaryEl.hidden = hiddenCount === 0;
          if (hiddenCount > 0) {
            indHiddenSummaryEl.textContent = `${hiddenCount} hidden from grid`;
          }
        }
        if (leftRailExpandBtn) {
          const spanCnt = leftRailExpandBtn.querySelector(".left-rail-fab-label");
          if (spanCnt) spanCnt.textContent = `Individuals (${total})`;
        }
      }
      // Track remote player cursors by username -> { el, goal, x, y, visible }
      const remoteCursors = new Map();
      let lastCursorSentAt = 0;
      let lastLocalCursor = null;
      let cursorLayerW = 0;
      let cursorLayerH = 0;

      function syncCursorLayerSize() {
        if (!cursorLayerEl) return;
        cursorLayerW = cursorLayerEl.clientWidth || 0;
        cursorLayerH = cursorLayerEl.clientHeight || 0;
      }
      if (typeof ResizeObserver === "function" && cursorLayerEl) {
        new ResizeObserver(() => {
          syncCursorLayerSize();
          for (const entry of remoteCursors.values()) {
            applyCursorPosition(entry);
          }
        }).observe(cursorLayerEl);
      }

      function colorForUser(username) {
        let hash = 2166136261;
        for (let i = 0; i < username.length; i++) {
          hash ^= username.charCodeAt(i);
          hash = Math.imul(hash, 16777619);
        }
        const hue = Math.abs(hash) % 360;
        return `hsl(${hue}, 82%, 66%)`;
      }

      function applyCursorPosition(entry) {
        if (!entry.visible || (entry.goal && activeGoalName && entry.goal !== activeGoalName)) {
          entry.el.style.display = "none";
          return;
        }
        entry.el.style.display = "inline-flex";
        if (!cursorLayerW || !cursorLayerH) syncCursorLayerSize();
        if (cursorLayerW > 0 && cursorLayerH > 0) {
          const px = (entry.x * cursorLayerW).toFixed(1);
          const py = (entry.y * cursorLayerH).toFixed(1);
          entry.el.style.transform = `translate3d(${px}px, ${py}px, 0)`;
        } else {
          entry.el.style.left = `${(entry.x * 100).toFixed(2)}%`;
          entry.el.style.top = `${(entry.y * 100).toFixed(2)}%`;
        }
      }

      function renderCursor(username, x, y, visible, goal) {
        if (!username) return;
        if (!visible) {
          removeCursor(username);
          return;
        }
        let entry = remoteCursors.get(username);
        if (!entry) {
          const color = colorForUser(username);
          const el = document.createElement("div");
          el.className = "remote-cursor";

          const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
          svg.setAttribute("viewBox", "0 0 16 16");
          svg.setAttribute("class", "remote-cursor-arrow");
          const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
          path.setAttribute("d", "M1 1 L13 7.5 L7.5 9 L5.5 14.5 Z");
          path.setAttribute("fill", color);
          path.setAttribute("stroke", "#0b1120");
          path.setAttribute("stroke-width", "1.2");
          svg.appendChild(path);

          const label = document.createElement("span");
          label.className = "remote-cursor-label";
          label.style.background = color;
          label.textContent = username;

          el.appendChild(svg);
          el.appendChild(label);
          cursorLayerEl.appendChild(el);
          entry = { el, x, y, visible, goal: goal || "" };
          remoteCursors.set(username, entry);
        } else {
          entry.x = x;
          entry.y = y;
          entry.visible = visible;
          entry.goal = goal || "";
        }
        applyCursorPosition(entry);
      }

      function removeCursor(username) {
        const entry = remoteCursors.get(username);
        if (entry) {
          entry.el.remove();
          remoteCursors.delete(username);
        }
      }

      function clearAllCursors() {
        for (const entry of remoteCursors.values()) {
          entry.el.remove();
        }
        remoteCursors.clear();
      }

      function refreshAllCursorsVisibility() {
        for (const entry of remoteCursors.values()) {
          applyCursorPosition(entry);
        }
      }

      function sendCursor(x, y, visible) {
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        socket.send(JSON.stringify({
          type: "cursor",
          x,
          y,
          visible,
          goal: activeGoalName || "",
          island_id: getGoalIslandId(activeGoalName || ""),
        }));
      }

      const myBroodVotes = new Map();

      function voteKey(goalName, generation, idx, islandId = getGoalIslandId(goalName)) {
        return `${islandScopePrefix(goalName, generation, islandId)}${idx}`;
      }

      function broodVoteKey(goalName, generation, broodIdx, islandId = getGoalIslandId(goalName)) {
        return `${islandScopePrefix(goalName, generation, islandId)}b${broodIdx}`;
      }

      function isBroodPhaseGoal(goal) {
        return Boolean(
          goal &&
          goal.phase === "brood" &&
          goal.brood &&
          Array.isArray(goal.brood.groups) &&
          goal.brood.groups.length > 0
        );
      }

      function goalPhaseList(goal) {
        if (goal && Array.isArray(goal.phases) && goal.phases.length > 0) return goal.phases;
        const list = [];
        if (goal && goal.sim_phase_enabled) list.push("simulating");
        list.push("voting");
        if (goal && ((Number(goal.brood_size) || 1) > 1 || goal.phase === "brood")) list.push("brood");
        return list;
      }

      const PHASE_LABELS = {
        simulating: "Simulate",
        voting: "Select Parents",
        brood: "Pick Brood",
      };

      function renderPhaseStepper(goal) {
        if (!phaseStepperEl) return;
        if (!goal) {
          phaseStepperEl.hidden = true;
          phaseStepperEl._detKey = "";
          return;
        }
        const phases = goalPhaseList(goal);
        if (phases.length <= 1) {
          phaseStepperEl.hidden = true;
          phaseStepperEl._detKey = "";
          return;
        }
        const curPhase = goal.evolving ? phases[phases.length - 1] : (goal.phase || phases[0]);
        const bSize = Number((goal.brood && goal.brood.brood_size) || goal.brood_size || 1);
        const stepKey = `${phases.join(",")}|${curPhase}|${bSize}`;
        if (phaseStepperEl._detKey === stepKey && !phaseStepperEl.hidden) {
          return;
        }
        phaseStepperEl._detKey = stepKey;
        const curIdx = Math.max(0, phases.indexOf(curPhase));
        phaseStepperEl.replaceChildren();
        phases.forEach((ph, idx) => {
          if (idx > 0) {
            const sep = document.createElement("span");
            sep.className = "phase-sep";
            sep.textContent = "\u2192";
            phaseStepperEl.appendChild(sep);
          }
          const pill = document.createElement("span");
          pill.className = "phase-step" + (idx < curIdx ? " is-done" : (idx === curIdx ? " is-active" : ""));
          const label = PHASE_LABELS[ph] || ph;
          pill.textContent = `${idx + 1}. ${label}`;
          phaseStepperEl.appendChild(pill);
        });
        if (bSize > 1) {
          const chip = document.createElement("a");
          chip.className = "phase-brood-chip";
          chip.href = "https://doi.org/10.1109/ICEC.1994.350030";
          chip.target = "_blank";
          chip.rel = "noopener noreferrer";
          chip.title = "Tackett & Carmi (1994) brood selection — vote on the strongest sibling per bred child";
          chip.textContent = `brood \u00d7${bSize}`;
          phaseStepperEl.appendChild(chip);
        }
        phaseStepperEl.hidden = false;
      }

      function syncGoalDeadline(goal) {
        if (goal.countdown_ms > 0) {
          goal._deadlinePerfMs = performance.now() + goal.countdown_ms;
        } else {
          goal._deadlinePerfMs = 0;
        }
      }

      function syncTextInputAccess() {
        nameInput.disabled = !populationReady;
        chatInput.disabled = !populationReady;
        syncNameDirty();
        if (sendBtn) sendBtn.disabled = !populationReady || !isConnected;
      }

      function setPopulationLoading(loading) {
        populationReady = !loading;
        document.body.classList.toggle("is-population-loading", loading);
        syncIndividualsPanelCollapsed();
        if (panelLoadingSheenEl) panelLoadingSheenEl.hidden = !loading;
        if (handleLoadingOverlayEl) handleLoadingOverlayEl.hidden = !loading;
        if (handleSectionEl) handleSectionEl.setAttribute("aria-busy", loading ? "true" : "false");
        if (evoPanelEl) {
          evoPanelEl.setAttribute("aria-busy", loading ? "true" : "false");
          evoPanelEl.querySelectorAll("[aria-busy]").forEach((el) => {
            el.setAttribute("aria-busy", loading ? "true" : "false");
          });
        }
        if (!loading) {
          document.querySelectorAll(".goal-tab.is-skeleton").forEach((el) => el.remove());
        }
        syncNameDirty();
        syncTextInputAccess();
      }

      function setConnected(connected) {
        isConnected = connected;
        statusDot.classList.toggle("connected", connected);
        statusText.textContent = connected ? "live" : "offline";
        syncTextInputAccess();
      }

      function requestGoalSelection(goalName, needGenomes = false) {
        if (!goalName || !socket || socket.readyState !== WebSocket.OPEN) return false;
        const msg = {
          type: "select_goal",
          goal: goalName,
          need_genomes: Boolean(needGenomes),
        };
        if (selectedIslandByGoal.has(goalName)) {
          msg.island_id = Math.max(0, Number(selectedIslandByGoal.get(goalName) || 0));
        }
        socket.send(JSON.stringify(msg));
        return true;
      }

      function activateGoalTab(name) {
        addingExtraGoal = false;
        if (emptyCancelBtn) emptyCancelBtn.hidden = true;
        if (activeGoalName !== name) {
          indPanelRenderLimit = IND_PANEL_STEP;
        }
        activeGoalName = name;
        renderGoalTabs();
        refreshAllCursorsVisibility();
        if (lastLocalCursor) {
          sendCursor(lastLocalCursor.x, lastLocalCursor.y, true);
        }
        const target = goalsByName.get(name);
        if (!target) return;
        if (target.genomes_loaded === false) {
          activeGoalRenderToken += 1;
          renderActiveGoal(true);
          requestGoalSelection(name, true);
        } else {
          requestGoalSelection(name, false);
          renderActiveGoalCached();
        }
      }

      function normalizeGoalLabelToken(s) {
        return String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
      }

      function isGoalNameMatchingTask(goalName, taskId, spec, resolvedEnv) {
        const gNorm = normalizeGoalLabelToken(goalName);
        if (!gNorm) return false;
        const candidates = [
          taskId,
          spec && spec.short_label,
          spec && spec.label ? spec.label.split("(")[0] : "",
          resolvedEnv && resolvedEnv.short_label,
          resolvedEnv && resolvedEnv.scene_id,
        ];
        for (const cand of candidates) {
          const cNorm = normalizeGoalLabelToken(cand);
          if (cNorm && (gNorm === cNorm || gNorm.includes(cNorm) || cNorm.includes(gNorm))) {
            return true;
          }
        }
        return false;
      }

      function syncGoalTabsOverflow() {
        if (!goalTabsEl) return;
        const maxScroll = Math.max(0, goalTabsEl.scrollWidth - goalTabsEl.clientWidth);
        const left = goalTabsEl.scrollLeft > 4;
        const right = maxScroll - goalTabsEl.scrollLeft > 4;
        goalTabsEl.classList.toggle("is-overflow-both", left && right);
        goalTabsEl.classList.toggle("is-overflow-left", left && !right);
        goalTabsEl.classList.toggle("is-overflow-right", !left && right);
      }
      if (goalTabsEl) {
        goalTabsEl.addEventListener("scroll", syncGoalTabsOverflow, { passive: true });
      }
      window.addEventListener("resize", syncGoalTabsOverflow);

      function renderGoalTabs() {
        goalTabsEl.replaceChildren();
        for (const name of goalOrder) {
          const goal = goalsByName.get(name);
          if (!goal) continue;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "goal-tab" + (name === activeGoalName ? " active" : "");

          const label = document.createElement("span");
          label.textContent = name;
          btn.appendChild(label);

          if (isControlGoal(goal)) {
            const tid = goalTaskId(goal);
            const spec = getTaskSpec(tid);
            const resolvedTabEnv = resolveTaskVariantParams(tid, goal.env_params);
            if (!isGoalNameMatchingTask(name, tid, spec, resolvedTabEnv)) {
              const tp = document.createElement("span");
              tp.className = "task-pill";
              tp.textContent = String(
                resolvedTabEnv.short_label
                || spec.short_label
                || (spec.label ? spec.label.split(" ")[0] : tid)
              );
              btn.appendChild(tp);
            }
          }

          const tabNumIsl = getGoalNumIslands(goal);
          if (tabNumIsl > 1) {
            const tabDot = document.createElement("span");
            tabDot.className = "tab-island-dot";
            tabDot.style.setProperty("--island-hue", String(islandHue(getGoalIslandId(goal))));
            tabDot.setAttribute("aria-hidden", "true");
            btn.appendChild(tabDot);
            btn.title = `${name} · Island #${getGoalIslandId(goal)} of ${tabNumIsl}`;
          }

          const gen = document.createElement("span");
          gen.className = "gen-pill";
          gen.textContent = `g${goal.generation}`;
          btn.appendChild(gen);

          btn.addEventListener("click", () => activateGoalTab(name));
          goalTabsEl.appendChild(btn);
        }
        requestAnimationFrame(syncGoalTabsOverflow);
      }

      function stopRoundStatusTimer() {
        if (!roundStatusTimer) return;
        clearInterval(roundStatusTimer);
        roundStatusTimer = null;
      }

      function startRoundStatusTimer() {
        if (roundStatusTimer) return;
        roundStatusTimer = setInterval(() => {
          if (!renderRoundStatus()) stopRoundStatusTimer();
        }, 100);
      }

      function renderRoundStatus() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || addingExtraGoal) {
          stopRoundStatusTimer();
          return false;
        }

        const minVotes = goal.min_votes || 20;
        const popLen = typeof goal.population_size === "number"
          ? goal.population_size
          : (goal.genomes ? goal.genomes.length : 0);
        const countByTotalVotes = isControlGoal(goal) || minVotes > popLen;
        const totalVotes = goal.total_votes || 0;
        const votedCandidates = typeof goal.voted_candidates === "number" ? goal.voted_candidates : totalVotes;
        const likedCandidates = typeof goal.liked_candidates === "number" ? goal.liked_candidates : 1;
        const durMs = goal.countdown_duration_ms || 8000;
        const countdownActive = !goal.evolving && Boolean(goal._deadlinePerfMs && goal._deadlinePerfMs > 0);
        const progressCount = countByTotalVotes ? totalVotes : votedCandidates;
        const isCompactPhone = typeof window !== "undefined" && window.innerWidth < 430;
        const progressLabel = isCompactPhone
          ? (countByTotalVotes ? `Votes ${totalVotes}/${minVotes}` : `Voted ${votedCandidates}/${minVotes}`)
          : (countByTotalVotes
            ? `Votes: ${totalVotes} / ${minVotes} (${votedCandidates} cards)`
            : `Voted: ${votedCandidates} / ${minVotes} (${totalVotes} votes)`);

        const showEvolveNow = canEvolveNow && isConnected && !goal.evolving;
        if (evolveNowBtn) {
          if (!evolveNowBtn.dataset.baseLabel) {
            evolveNowBtn.dataset.baseLabel = evolveNowBtn.textContent || "";
          }
          evolveNowBtn.hidden = !showEvolveNow;
          evolveNowBtn.disabled = !showEvolveNow;
          evolveNowBtn.textContent = isBroodPhaseGoal(goal)
            ? "Finalize brood"
            : evolveNowBtn.dataset.baseLabel;
        }
        renderPhaseStepper(goal);
        syncAutoEvolveUI(goal);

        if (goal.evolving || goal.phase === "evolving") {
          roundVoteText.textContent = goal.auto_evolve
            ? `PopuLoRA evolving Gen ${goal.generation + 1}...`
            : ((Number(goal.brood_size) || 1) > 1 ? `Generating broods for Gen ${goal.generation + 1}...` : progressLabel);
          roundTimerEl.textContent = (Number(goal.brood_size) || 1) > 1
            ? "Breeding sibling broods..."
            : "Evolving next generation...";
          roundTimerEl.className = "round-timer";
          roundProgressEl.style.width = "100%";
          roundProgressEl.classList.add("counting");
          syncFocusBar(goal, { roundPill: "Breeding...", statusText: roundTimerEl.textContent, pct: 100, counting: true });
          stopRoundStatusTimer();
          return false;
        }

        const phases = goalPhaseList(goal);
        const phasePos = Math.max(0, phases.indexOf(goal.phase || phases[0])) + 1;
        const phasePrefix = phases.length > 1 ? (isCompactPhone ? `P${phasePos}/${phases.length} \u00b7 ` : `Phase ${phasePos}/${phases.length} \u00b7 `) : "";

        if (goal.sim_phase_enabled && goal.phase === "simulating") {
          const simTotal = Math.max(1, Number(goal.sim_total || popLen || 1));
          const { verified: crowdVerified, done: crowdDone } = countGoalCrowdProgress(goal);
          const simDone = Math.min(simTotal, crowdVerified);
          const simPct = Math.max(4, Math.min(100, (simDone / simTotal) * 100));
          const pendingSuffix = crowdDone > simDone ? ` \u00b7 ${crowdDone}/${simTotal} local` : "";
          roundVoteText.textContent = `${phasePrefix}Simulating (${simDone}/${simTotal} verified${pendingSuffix})`;
          roundTimerEl.textContent = goal.auto_evolve
            ? "Auto-evolving once verified..."
            : "Voting unlocks when verified";
          roundTimerEl.className = "round-timer waiting";
          roundProgressEl.style.width = `${simPct}%`;
          roundProgressEl.classList.remove("counting");
          const waitText = crowdDone > simDone
            ? `Simulating candidates (${simDone}/${simTotal} verified \u00b7 ${crowdDone}/${simTotal} simulated)...`
            : `Simulating candidates (${simDone}/${simTotal} verified)...`;
          syncFocusBar(goal, { roundPill: `Sim ${simDone}/${simTotal}`, statusText: waitText, pct: simPct, counting: false });
          stopRoundStatusTimer();
          return false;
        }

        if (isBroodPhaseGoal(goal)) {
          const totalBroods = goal.brood.groups.length;
          const reqBroods = Math.max(1, Number(goal.brood_required || goal.brood.required || totalBroods));
          const decidedBroods = typeof goal.brood_decided === "number"
            ? goal.brood_decided
            : goal.brood.groups.filter((grp) => grp.votes && Number(grp.votes.total || 0) > 0).length;
          if (countdownActive) {
            const remMs = Math.max(0, goal._deadlinePerfMs - performance.now());
            const pct = Math.max(0, Math.min(100, (remMs / durMs) * 100));
            roundVoteText.textContent = `${phasePrefix}Brood selection ready (${decidedBroods}/${totalBroods} broods decided)`;
            roundTimerEl.textContent = remMs <= 50
              ? `Committing Gen ${goal.generation + 1}...`
              : `Committing winners in ${(remMs / 1000).toFixed(1)}s`;
            roundTimerEl.className = "round-timer";
            roundProgressEl.style.width = remMs <= 50 ? "100%" : `${pct}%`;
            roundProgressEl.classList.add("counting");
            if (remMs > 0) {
              startRoundStatusTimer();
              return true;
            }
            stopRoundStatusTimer();
            return false;
          }
          const remBroods = Math.max(0, reqBroods - decidedBroods);
          const pct = Math.max(0, Math.min(100, (decidedBroods / reqBroods) * 100));
          roundVoteText.textContent = `${phasePrefix}Brood selection: ${decidedBroods} / ${reqBroods} broods decided`;
          roundTimerEl.textContent = remBroods === 1
            ? "Pick 1 more brood winner"
            : `Pick ${remBroods} more brood winners`;
          roundTimerEl.className = "round-timer waiting";
          roundProgressEl.style.width = `${pct}%`;
          roundProgressEl.classList.remove("counting");
          stopRoundStatusTimer();
          return false;
        }

        if (countdownActive) {
          const remMs = Math.max(0, goal._deadlinePerfMs - performance.now());
          const pct = Math.max(0, Math.min(100, (remMs / durMs) * 100));
          roundVoteText.textContent = `${phasePrefix}Countdown active (${votedCandidates} cards, ${totalVotes} votes)`;
          roundTimerEl.textContent = remMs <= 50
            ? ((Number(goal.brood_size) || 1) > 1 ? "Breeding sibling broods..." : "Evolving next generation...")
            : `Advancing in ${(remMs / 1000).toFixed(1)}s`;
          roundTimerEl.className = "round-timer";
          roundProgressEl.style.width = remMs <= 50 ? "100%" : `${pct}%`;
          roundProgressEl.classList.add("counting");
          syncFocusBar(goal, {
            roundPill: remMs <= 50 ? "Evolving..." : `Next in ${(remMs / 1000).toFixed(1)}s`,
            statusText: roundTimerEl.textContent,
            pct: remMs <= 50 ? 100 : pct,
            counting: true,
          });
          if (remMs > 0) {
            startRoundStatusTimer();
            return true;
          }
          stopRoundStatusTimer();
          return false;
        } else {
          const remaining = Math.max(0, minVotes - progressCount);
          const pct = Math.max(0, Math.min(100, (progressCount / minVotes) * 100));
          roundVoteText.textContent = `${phasePrefix}${progressLabel}`;
          if (remaining === 0 && likedCandidates < 1) {
            roundTimerEl.textContent = isCompactPhone ? "Need 1 like" : "Need at least 1 positive vote";
          } else if (countByTotalVotes) {
            roundTimerEl.textContent = isCompactPhone
              ? `${remaining} left`
              : (remaining === 1 ? "Need 1 more vote" : `Need ${remaining} more votes`);
          } else {
            roundTimerEl.textContent = isCompactPhone
              ? `${remaining} left`
              : (remaining === 1 ? "Need 1 more card voted" : `Need ${remaining} more cards voted`);
          }
          roundTimerEl.className = "round-timer waiting";
          roundProgressEl.style.width = `${pct}%`;
          roundProgressEl.classList.remove("counting");
          syncFocusBar(goal, {
            roundPill: `${progressCount}/${minVotes}`,
            statusText: remaining === 0 && likedCandidates < 1
              ? "Waiting for at least 1 positive vote..."
              : `Room quorum: ${progressCount} / ${minVotes} (${remaining} more needed)`,
            pct,
            counting: false,
          });
        }
        stopRoundStatusTimer();
        return false;
      }

      function cardGoalIndex(card, fallback) {
        const parsed = card && card.dataset && card.dataset.idx !== undefined ? Number(card.dataset.idx) : NaN;
        return Number.isNaN(parsed) ? fallback : parsed;
      }

      function syncMyBroodVotesFromGoal(goal) {
        if (!goal) return;
        const prefix = `${goal.name}:`;
        const activePrefix = `${goal.name}:${goal.generation}:`;
        for (const key of Array.from(myBroodVotes.keys())) {
          if (key.startsWith(prefix) && !key.startsWith(activePrefix)) {
            myBroodVotes.delete(key);
          }
        }
        if (!isBroodPhaseGoal(goal)) return;
        const me = (savedUsername || nameInput.value || "").trim();
        if (!me) return;
        goal.brood.groups.forEach((grp, bi) => {
          const k = broodVoteKey(goal.name, goal.generation, bi);
          const voters = grp && grp.votes && Array.isArray(grp.votes.voters) ? grp.votes.voters : [];
          let foundCi = -1;
          for (let ci = 0; ci < voters.length; ci++) {
            if (Array.isArray(voters[ci]) && voters[ci].includes(me)) {
              foundCi = ci;
              break;
            }
          }
          if (foundCi >= 0) myBroodVotes.set(k, foundCi);
          else myBroodVotes.delete(k);
        });
      }

      function myBroodPick(goal, broodIdx) {
        const k = broodVoteKey(goal.name, goal.generation, broodIdx);
        if (myBroodVotes.has(k)) return myBroodVotes.get(k);
        const grp = isBroodPhaseGoal(goal) ? goal.brood.groups[broodIdx] : null;
        const me = (savedUsername || nameInput.value || "").trim();
        if (!grp || !me || !grp.votes || !Array.isArray(grp.votes.voters)) return -1;
        for (let ci = 0; ci < grp.votes.voters.length; ci++) {
          if (Array.isArray(grp.votes.voters[ci]) && grp.votes.voters[ci].includes(me)) return ci;
        }
        return -1;
      }

      function sendBroodVote(goal, broodIdx, candIdx) {
        if (!socket || socket.readyState !== WebSocket.OPEN || !isBroodPhaseGoal(goal) || goal.evolving) return;
        const k = broodVoteKey(goal.name, goal.generation, broodIdx);
        const prev = myBroodPick(goal, broodIdx);
        if (prev === candIdx) myBroodVotes.delete(k);
        else myBroodVotes.set(k, candIdx);
        updateBroodCards();
        socket.send(JSON.stringify({
          type: "cast_brood_vote",
          goal: goal.name,
          island_id: Number(goal && goal.island_id || 0),
          generation: goal.generation,
          brood_index: broodIdx,
          candidate_index: candIdx,
        }));
      }

      function updateBroodCards() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isBroodPhaseGoal(goal)) return;
        const groups = goal.brood.groups;
        let myPickCount = 0;
        let unpickedCount = 0;
        const groupEls = genomeGridEl.querySelectorAll(".brood-group[data-brood-idx]");
        groupEls.forEach((groupEl) => {
          const bi = Number(groupEl.dataset.broodIdx);
          const grp = groups[bi];
          if (!grp) return;
          const v = grp.votes || { counts: [], voters: [], total: 0, leader: -1 };
          const mine = myBroodPick(goal, bi);
          const hasPick = mine >= 0;
          if (hasPick) myPickCount += 1;
          else unpickedCount += 1;
          groupEl.classList.toggle("is-picked", hasPick);
          if (gridFilter === "unvoted") {
            groupEl.classList.toggle("voted-done", hasPick && !groupEl.hidden);
          } else {
            groupEl.classList.remove("voted-done");
          }
          const pill = groupEl.querySelector(".brood-status-pill");
          if (pill) {
            const decided = Number(v.total || 0) > 0;
            pill.classList.toggle("is-decided", decided);
            pill.textContent = decided ? `decided (${v.total})` : "pick 1";
          }
          const candEls = groupEl.querySelectorAll(".brood-cand[data-cand-idx]");
          candEls.forEach((candEl) => {
            const ci = Number(candEl.dataset.candIdx);
            const cnt = Array.isArray(v.counts) ? Number(v.counts[ci] || 0) : 0;
            const voters = Array.isArray(v.voters) && Array.isArray(v.voters[ci]) ? v.voters[ci] : [];
            const isMine = mine === ci;
            const isLeader = Number(v.total || 0) > 0 && Number(v.leader) === ci;
            candEl.classList.toggle("is-mine", isMine);
            candEl.classList.toggle("is-leader", isLeader);
            const btn = candEl.querySelector(".brood-pick-btn");
            if (btn) {
              const letter = String.fromCharCode(65 + ci);
              btn.classList.toggle("active-pick", isMine);
              btn.disabled = !isConnected || goal.evolving;
              const lbl = btn.querySelector(".pick-lbl");
              const cntEl = btn.querySelector(".cnt");
              if (lbl) lbl.textContent = isMine ? `Selected ${letter} \u2713` : `Select ${letter}`;
              if (cntEl) cntEl.textContent = String(cnt);
              const tip = voters.length > 0 ? `Picked by: ${voters.join(", ")}` : `Pick sibling ${letter} for next generation`;
              btn.title = tip;
            }
          });
        });
        if (userVoteBudgetEl) {
          userVoteBudgetEl.textContent = `Your picks: ${myPickCount} / ${groups.length}`;
          userVoteBudgetEl.classList.toggle("at-cap", myPickCount >= groups.length);
        }
        tabAllCountEl.textContent = String(groups.length);
        tabUnvotedCountEl.textContent = String(unpickedCount);
        if (nextUnvotedBtn) nextUnvotedBtn.disabled = unpickedCount === 0;
        renderRoundStatus();
      }

      function syncMyVotesFromGoal(goal) {
        if (!goal) return;
        syncMyBroodVotesFromGoal(goal);
        if (!Array.isArray(goal.votes)) return;
        const prefix = `${goal.name}:`;
        const activePrefix = `${goal.name}:${goal.generation}:`;
        for (const key of Array.from(myVotes.keys())) {
          if (key.startsWith(prefix) && !key.startsWith(activePrefix)) {
            myVotes.delete(key);
          }
        }
        const me = (savedUsername || nameInput.value || "").trim();
        if (!me) return;
        for (let i = 0; i < goal.votes.length; i++) {
          const v = goal.votes[i];
          const k = voteKey(goal.name, goal.generation, i);
          if (v && Array.isArray(v.up_users) && v.up_users.includes(me)) {
            myVotes.set(k, 1);
          } else if (v && Array.isArray(v.down_users) && v.down_users.includes(me)) {
            myVotes.set(k, -1);
          } else {
            myVotes.delete(k);
          }
        }
      }

      function getMyVote(goal, idx) {
        if (!goal) return 0;
        const k = voteKey(goal.name, goal.generation, idx);
        if (myVotes.has(k)) return myVotes.get(k) || 0;
        const v = (goal.votes && goal.votes[idx]) || null;
        const me = (savedUsername || nameInput.value || "").trim();
        if (!v || !me) return 0;
        if (Array.isArray(v.up_users) && v.up_users.includes(me)) return 1;
        if (Array.isArray(v.down_users) && v.down_users.includes(me)) return -1;
        return 0;
      }

      function hasMyVote(goal, idx) {
        return getMyVote(goal, idx) !== 0;
      }

      function applyCardFilter(refilter) {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || goal.genomes_loaded === false) return;
        if (isBroodPhaseGoal(goal)) {
          const groupEls = genomeGridEl.querySelectorAll(".brood-group[data-brood-idx]");
          groupEls.forEach((groupEl) => {
            const bi = Number(groupEl.dataset.broodIdx);
            const picked = myBroodPick(goal, bi) >= 0;
            if (gridFilter === "unvoted") {
              if (refilter) {
                groupEl.hidden = picked;
                groupEl.classList.remove("voted-done");
              } else {
                groupEl.classList.toggle("voted-done", picked && !groupEl.hidden);
              }
            } else {
              groupEl.hidden = false;
              groupEl.classList.remove("voted-done");
            }
          });
          return;
        }
        const cards = genomeGridEl.querySelectorAll(".genome-card[data-idx]");
        let visibleCards = 0;
        cards.forEach((card, domPos) => {
          const idx = cardGoalIndex(card, domPos);
          const userHidden = isIndividualHidden(goal, idx);
          if (userHidden) {
            card.hidden = true;
            card.classList.remove("voted-done");
            return;
          }
          const voted = hasMyVote(goal, idx);
          if (gridFilter === "unvoted") {
            if (refilter) {
              card.hidden = voted;
              card.classList.remove("voted-done");
            } else {
              card.classList.toggle("voted-done", voted && !card.hidden);
            }
          } else {
            card.hidden = false;
            card.classList.remove("voted-done");
          }
          if (!card.hidden) visibleCards += 1;
        });
        if (gridUnvotedEmptyEl) {
          gridUnvotedEmptyEl.hidden = !(
            gridFilter === "unvoted" &&
            !isSwipeViewActive(goal) &&
            cards.length > 0 &&
            visibleCards === 0
          );
        }
      }

      function scrollToNextUnvoted() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || goal.genomes_loaded === false) return;
        if (isSwipeViewActive(goal)) {
          const nextInQueue = swipeState.queue.find((idx) => !hasMyVote(goal, idx));
          if (nextInQueue !== undefined) {
            focusIndexInSwipeDeck(goal, nextInQueue);
            return;
          }
          const allVisible = getGoalOrderedIndices(goal, false, true);
          const unvoted = allVisible.find((idx) => !hasMyVote(goal, idx));
          if (unvoted !== undefined) {
            focusIndexInSwipeDeck(goal, unvoted);
          }
          return;
        }
        if (isBroodPhaseGoal(goal)) {
          const groups = Array.from(genomeGridEl.querySelectorAll(".brood-group[data-brood-idx]"));
          if (gridFilter === "unvoted") applyCardFilter(true);
          const unpickedPos = [];
          groups.forEach((el, pos) => {
            if (myBroodPick(goal, Number(el.dataset.broodIdx)) < 0) unpickedPos.push(pos);
          });
          if (!unpickedPos.length) return;
          let targetPos = unpickedPos.find((pos) => pos > lastJumpIdx);
          if (targetPos === undefined) targetPos = unpickedPos[0];
          lastJumpIdx = targetPos;
          const targetEl = groups[targetPos];
          if (!targetEl) return;
          targetEl.hidden = false;
          targetEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
          groups.forEach((g) => g.classList.remove("jump-focus"));
          targetEl.classList.add("jump-focus");
          setTimeout(() => targetEl.classList.remove("jump-focus"), 1100);
          return;
        }
        if (isWindowedGrid(goal)) {
          const allVisible = getGoalOrderedIndices(goal, false, true);
          const unvoted = allVisible.filter((idx) => !hasMyVote(goal, idx));
          if (unvoted.length === 0) return;
          const prevPos = unvoted.indexOf(lastJumpIdx);
          const nextIdx = prevPos >= 0 && prevPos + 1 < unvoted.length ? unvoted[prevPos + 1] : unvoted[0];
          lastJumpIdx = nextIdx;
          focusCardInGrid(nextIdx, false);
          return;
        }
        const cards = Array.from(genomeGridEl.querySelectorAll(".genome-card[data-idx]"));
        if (gridFilter === "unvoted") {
          applyCardFilter(true);
        }
        const unvotedPositions = [];
        cards.forEach((card, domPos) => {
          const idx = cardGoalIndex(card, domPos);
          if (!hasMyVote(goal, idx)) unvotedPositions.push(domPos);
        });
        if (unvotedPositions.length === 0) return;

        let targetPos = unvotedPositions.find((pos) => pos > lastJumpIdx);
        if (targetPos === undefined) targetPos = unvotedPositions[0];
        lastJumpIdx = targetPos;

        const targetCard = cards[targetPos];
        if (!targetCard) return;
        targetCard.hidden = false;
        targetCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
        cards.forEach((c) => c.classList.remove("jump-focus"));
        targetCard.classList.add("jump-focus");
        setTimeout(() => targetCard.classList.remove("jump-focus"), 1100);
      }

      function countMyActiveVotes(goal) {
        if (!goal || !goal.genomes) return 0;
        let cnt = 0;
        for (let i = 0; i < goal.genomes.length; i++) {
          if (hasMyVote(goal, i)) cnt += 1;
        }
        return cnt;
      }

      function showThrottleNotice(message) {
        if (!throttleBannerEl) return;
        throttleBannerEl.textContent = message;
        throttleBannerEl.hidden = false;
        if (throttleTimer) clearTimeout(throttleTimer);
        throttleTimer = setTimeout(() => {
          throttleBannerEl.hidden = true;
        }, 3200);
      }

      function updateVoteCards() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal) return;
        if (isBroodPhaseGoal(goal)) {
          updateBroodCards();
          return;
        }
        const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
        const activeMine = countMyActiveVotes(goal);
        const atLimit = activeMine >= maxVotesPerUser;
        if (userVoteBudgetEl) {
          const isNarrow = typeof window !== "undefined" && window.innerWidth < 430;
          userVoteBudgetEl.textContent = isNarrow
            ? `You ${activeMine}/${maxVotesPerUser}`
            : `Your votes: ${activeMine} / ${maxVotesPerUser}`;
          userVoteBudgetEl.classList.toggle("at-cap", atLimit);
        }
        if (goal.genomes_loaded === false) {
          if (nextUnvotedBtn) nextUnvotedBtn.disabled = true;
          renderRoundStatus();
          return;
        }

        const cards = genomeGridEl.querySelectorAll(".genome-card[data-idx]");
        let unvotedCount = 0;
        cards.forEach((card, domPos) => {
          const idx = cardGoalIndex(card, domPos);
          const v = goal.votes[idx] || { up: 0, down: 0, score: 0 };
          const mine = myVotes.get(voteKey(goal.name, goal.generation, idx)) || 0;
          const voted = hasMyVote(goal, idx);
          if (!voted) unvotedCount += 1;

          card.classList.toggle("positive", v.score > 0);
          card.classList.toggle("negative", v.score < 0);
          if (gridFilter === "unvoted") {
            card.classList.toggle("voted-done", voted && !card.hidden);
          } else {
            card.classList.remove("voted-done");
          }

          const scoreEl = card.querySelector(".score-badge");
          scoreEl.textContent = v.score > 0 ? `+${v.score}` : String(v.score);
          scoreEl.className = "score-badge" + (v.score > 0 ? " pos" : v.score < 0 ? " neg" : "");

          const upBtn = card.querySelector(".up-btn");
          const downBtn = card.querySelector(".down-btn");
          const upUsers = Array.isArray(v.up_users) ? v.up_users : [];
          const downUsers = Array.isArray(v.down_users) ? v.down_users : [];
          const simPhaseLocked = Boolean(goal.sim_phase_enabled && goal.phase === "simulating");
          const simLockNote = "Phase 1 simulating in browser WASM \u2014 voting opens once verified";
          const capBlocked = !voted && atLimit;
          const capNote = `Max ${maxVotesPerUser} active votes per round — unvote one to switch`;
          const upTooltip = simPhaseLocked
            ? simLockNote
            : capBlocked
              ? capNote
              : (upUsers.length > 0 ? `Likes: ${upUsers.join(", ")}` : "Like (+1)");
          const downTooltip = simPhaseLocked
            ? simLockNote
            : capBlocked
              ? capNote
              : (downUsers.length > 0 ? `Dislikes: ${downUsers.join(", ")}` : "Dislike (-1)");
          upBtn.setAttribute("title", upTooltip);
          upBtn.setAttribute("data-tooltip", upTooltip);
          downBtn.setAttribute("title", downTooltip);
          downBtn.setAttribute("data-tooltip", downTooltip);
          upBtn.querySelector(".cnt").textContent = String(v.up);
          downBtn.querySelector(".cnt").textContent = String(v.down);
          upBtn.classList.toggle("active-up", mine === 1);
          downBtn.classList.toggle("active-down", mine === -1);
          upBtn.disabled = !isConnected || goal.evolving || simPhaseLocked || capBlocked;
          downBtn.disabled = !isConnected || goal.evolving || simPhaseLocked || capBlocked;
        });

        if (isWindowedGrid(goal) || isSwipeViewActive(goal)) {
          let totalAll = 0;
          let totalUnvoted = 0;
          for (let i = 0; i < goal.genomes.length; i++) {
            if (isIndividualHidden(goal, i)) continue;
            totalAll += 1;
            if (!hasMyVote(goal, i)) totalUnvoted += 1;
          }
          tabAllCountEl.textContent = String(totalAll);
          tabUnvotedCountEl.textContent = String(totalUnvoted);
          nextUnvotedBtn.disabled = totalUnvoted === 0;
        } else {
          tabAllCountEl.textContent = String(cards.length);
          tabUnvotedCountEl.textContent = String(unvotedCount);
          nextUnvotedBtn.disabled = unvotedCount === 0;
        }

        renderFullscreenVotes();
        renderRoundStatus();
        renderIndividualsPanel(goal);
        if (isSwipeViewActive(goal)) {
          refreshSwipeDeckLiveVotes(goal);
        }
      }

      function canVoteOnGoal(goal, idx, targetVal) {
        if (!goal || !isConnected || !socket || socket.readyState !== WebSocket.OPEN || goal.evolving) {
          return { ok: false, prev: 0, reason: !isConnected ? "Offline — reconnecting..." : "" };
        }
        if (goal.sim_phase_enabled && goal.phase === "simulating") {
          return {
            ok: false,
            prev: 0,
            reason: "Client simulation phase in progress — voting unlocks once candidates are verified.",
          };
        }
        if (goal.phase === "brood") {
          return {
            ok: false,
            prev: 0,
            reason: "Brood selection is active — pick the strongest sibling in each brood.",
          };
        }
        const prev = getMyVote(goal, idx);
        const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
        if (prev === 0 && targetVal !== 0 && countMyActiveVotes(goal) >= maxVotesPerUser) {
          return {
            ok: false,
            prev,
            reason: `Vote cap reached (${maxVotesPerUser} active votes/round) — undo or click an existing vote to free a slot.`,
          };
        }
        return { ok: true, prev, reason: "" };
      }

      function setExplicitVote(goal, idx, targetVal) {
        const check = canVoteOnGoal(goal, idx, targetVal);
        if (!check.ok) {
          if (check.reason) showThrottleNotice(check.reason);
          return { ok: false, prev: check.prev, changed: false };
        }
        const prev = check.prev;
        if (prev === targetVal) {
          return { ok: true, prev, changed: false };
        }
        const k = voteKey(goal.name, goal.generation, idx);
        myVotes.set(k, targetVal);
        updateVoteCards();
        socket.send(JSON.stringify({
          type: "cast_vote",
          goal: goal.name,
          island_id: Number(goal && goal.island_id || 0),
          generation: goal.generation,
          index: idx,
          vote: targetVal,
        }));
        return { ok: true, prev, changed: true };
      }

      function sendVote(goal, idx, val) {
        const prev = getMyVote(goal, idx);
        const nextVote = prev === val ? 0 : val;
        setExplicitVote(goal, idx, nextVote);
      }

      const THUMB_UP_SVG =
        '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 7v6H2.5a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1H5Zm0 0 2.6-4.4a1.3 1.3 0 0 1 2.3.8V6h3.1a1.2 1.2 0 0 1 1.2 1.4l-.8 4.4a1.3 1.3 0 0 1-1.3 1.2H5"/></svg>';
      const THUMB_DOWN_SVG =
        '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 9V3H2.5a1 1 0 0 0-1 1v4a1 1 0 0 0 1 1H5Zm0 0 2.6 4.4a1.3 1.3 0 0 0 2.3-.8V10h3.1a1.2 1.2 0 0 0 1.2-1.4l-.8-4.4A1.3 1.3 0 0 0 12.1 3H5"/></svg>';

      const rpgVoteFxLayerEl = document.getElementById("rpg-vote-fx-layer");
      const MAX_RPG_VOTE_POPS = 8;
      const RPG_VOTE_X_LANES = [0, 32, 12, 46];
      const RPG_VOTE_Y_LANES = [0, 22, 10, 30];
      const RPG_VOTE_DRIFTS = [-8, 6, -12, 4];
      let rpgVotePopSeq = 0;

      function isMobileRpgViewport() {
        if (typeof window === "undefined") return false;
        if (window.innerWidth <= 1059) return true;
        if (typeof window.matchMedia === "function") {
          return window.matchMedia("(max-width: 1059px), (hover: none) and (pointer: coarse)").matches;
        }
        return false;
      }

      function collectPeerVoteEvents(data, prevVotes, myUsername) {
        const me = String(myUsername || "").trim().toLowerCase();
        if (!me || !data || typeof data !== "object") return [];

        const rawEv = data.vote_event;
        if (rawEv && typeof rawEv === "object") {
          const val = Number(rawEv.vote);
          if (val !== 1 && val !== -1) return [];
          const actor = String(rawEv.username || "").trim();
          if (!actor || actor.toLowerCase() === me) return [];
          const idx = Number(rawEv.index);
          return [{
            vote: val,
            index: Number.isInteger(idx) && idx >= 0 ? idx : -1,
            username: actor,
          }];
        }

        // Fallback diff when vote_event is omitted (e.g. legacy payload): require count increase so renames never false-trigger
        if (!Array.isArray(prevVotes) || prevVotes.length === 0 || !Array.isArray(data.votes)) {
          return [];
        }
        const events = [];
        const len = Math.min(prevVotes.length, data.votes.length);
        for (let i = 0; i < len; i++) {
          const prev = prevVotes[i] || {};
          const next = data.votes[i] || {};
          if (Number(next.up || 0) > Number(prev.up || 0)) {
            const prevUps = new Set(Array.isArray(prev.up_users) ? prev.up_users : []);
            const nextUps = Array.isArray(next.up_users) ? next.up_users : [];
            for (const u of nextUps) {
              const actor = String(u || "").trim();
              if (actor && !prevUps.has(u) && actor.toLowerCase() !== me) {
                events.push({ vote: 1, index: i, username: actor });
              }
            }
          }
          if (Number(next.down || 0) > Number(prev.down || 0)) {
            const prevDowns = new Set(Array.isArray(prev.down_users) ? prev.down_users : []);
            const nextDowns = Array.isArray(next.down_users) ? next.down_users : [];
            for (const u of nextDowns) {
              const actor = String(u || "").trim();
              if (actor && !prevDowns.has(u) && actor.toLowerCase() !== me) {
                events.push({ vote: -1, index: i, username: actor });
              }
            }
          }
        }
        return events;
      }

      function spawnMobileRpgVotePop(ev, goal) {
        if (!rpgVoteFxLayerEl || document.hidden || !isMobileRpgViewport()) return;
        if (!ev || (ev.vote !== 1 && ev.vote !== -1)) return;

        while (rpgVoteFxLayerEl.childElementCount >= MAX_RPG_VOTE_POPS) {
          rpgVoteFxLayerEl.firstElementChild.remove();
        }

        const isUp = ev.vote === 1;
        const lane = rpgVotePopSeq % RPG_VOTE_X_LANES.length;
        rpgVotePopSeq += 1;
        const jitterX = Math.round((Math.random() - 0.5) * 10);
        const xPx = Math.max(0, RPG_VOTE_X_LANES[lane] + jitterX);
        const yPx = RPG_VOTE_Y_LANES[lane];
        const driftPx = RPG_VOTE_DRIFTS[lane];

        const pop = document.createElement("div");
        const isFocused = ev.index >= 0 && (
          fullscreenIdx === ev.index ||
          (goal && isSwipeViewActive(goal) && swipeState.queue.length > 0 && swipeState.queue[0] === ev.index)
        );
        pop.className = "rpg-vote-pop " + (isUp ? "is-up" : "is-down") + (isFocused ? " is-focused-target" : "");
        pop.style.setProperty("--rpg-x", `${xPx}px`);
        pop.style.setProperty("--rpg-y", `${yPx}px`);
        pop.style.setProperty("--rpg-drift", `${driftPx}px`);

        const icon = document.createElement("span");
        icon.className = "rpg-vote-icon";
        icon.innerHTML = isUp ? THUMB_UP_SVG : THUMB_DOWN_SVG;
        pop.appendChild(icon);

        const delta = document.createElement("span");
        delta.className = "rpg-vote-delta";
        delta.textContent = isUp ? "+1" : "-1";
        pop.appendChild(delta);

        if (ev.username || ev.index >= 0) {
          const meta = document.createElement("span");
          meta.className = "rpg-vote-meta";
          if (ev.username) {
            const dot = document.createElement("span");
            dot.className = "rpg-vote-dot";
            dot.style.background = colorForUser(ev.username);
            meta.appendChild(dot);
          }
          if (ev.index >= 0) {
            const slot = document.createElement("span");
            slot.className = "rpg-vote-slot";
            slot.textContent = `#${ev.index + 1}`;
            meta.appendChild(slot);
          }
          if (ev.username) {
            const user = document.createElement("span");
            user.className = "rpg-vote-user";
            user.textContent = ev.username.length > 10 ? `${ev.username.slice(0, 9)}\u2026` : ev.username;
            meta.appendChild(user);
          }
          pop.appendChild(meta);
        }

        rpgVoteFxLayerEl.appendChild(pop);

        let cleaned = false;
        const cleanup = () => {
          if (cleaned) return;
          cleaned = true;
          if (pop.isConnected) pop.remove();
        };
        pop.addEventListener("animationend", (e) => {
          if (e.target === pop) cleanup();
        });
        setTimeout(cleanup, 1900);
      }

      function attachGridCardSwipe(card, mediaWrap, goal, idx) {
        const washEl = document.createElement("div");
        washEl.className = "card-swipe-wash";
        washEl.setAttribute("aria-hidden", "true");
        mediaWrap.appendChild(washEl);

        const likeStamp = document.createElement("span");
        likeStamp.className = "card-swipe-stamp is-like";
        likeStamp.setAttribute("aria-hidden", "true");
        likeStamp.innerHTML = `${THUMB_UP_SVG}<span>LIKE</span>`;
        mediaWrap.appendChild(likeStamp);

        const nopeStamp = document.createElement("span");
        nopeStamp.className = "card-swipe-stamp is-nope";
        nopeStamp.setAttribute("aria-hidden", "true");
        nopeStamp.innerHTML = `${THUMB_DOWN_SVG}<span>DISLIKE</span>`;
        mediaWrap.appendChild(nopeStamp);

        let tracking = false;
        let swiping = false;
        let pointerId = null;
        let startX = 0;
        let startY = 0;
        let lastX = 0;
        let lastDx = 0;
        let lastDy = 0;
        let baseWidth = 160;
        let samples = [];
        let cleanupTimer = 0;

        function clearVisualState() {
          card.classList.remove("is-swiping", "is-swipe-spring", "is-swipe-exit", "is-swipe-like", "is-swipe-nope");
          card.style.transform = "";
          card.style.opacity = "";
          likeStamp.style.opacity = "0";
          likeStamp.style.transform = "rotate(-12deg) scale(0.9)";
          nopeStamp.style.opacity = "0";
          nopeStamp.style.transform = "rotate(12deg) scale(0.9)";
          washEl.style.opacity = "0";
          washEl.style.background = "";
        }

        function updateDragVisuals(dx, dy) {
          const w = Math.max(120, baseWidth || 160);
          const threshold = Math.min(64, Math.max(44, w * 0.32));
          const progress = Math.min(1, Math.max(0, (Math.abs(dx) - 8) / threshold));
          const clampedDx = Math.sign(dx) * Math.min(Math.abs(dx), w * 0.95);
          const clampedDy = Math.max(-24, Math.min(24, dy * 0.14));
          const rot = Math.max(-14, Math.min(14, clampedDx * 0.085));
          card.style.transform = `translate3d(${clampedDx.toFixed(1)}px, ${clampedDy.toFixed(1)}px, 0) rotate(${rot.toFixed(2)}deg)`;

          const isRight = dx > 0;
          card.classList.toggle("is-swipe-like", isRight && progress > 0.14);
          card.classList.toggle("is-swipe-nope", !isRight && progress > 0.14);
          if (isRight) {
            likeStamp.style.opacity = String(progress.toFixed(3));
            likeStamp.style.transform = `rotate(-12deg) scale(${(0.88 + progress * 0.16).toFixed(3)})`;
            nopeStamp.style.opacity = "0";
            washEl.style.background = "linear-gradient(125deg, rgba(52, 211, 153, 0.28) 0%, transparent 68%)";
            washEl.style.opacity = String((progress * 0.95).toFixed(3));
          } else {
            nopeStamp.style.opacity = String(progress.toFixed(3));
            nopeStamp.style.transform = `rotate(12deg) scale(${(0.88 + progress * 0.16).toFixed(3)})`;
            likeStamp.style.opacity = "0";
            washEl.style.background = "linear-gradient(235deg, rgba(251, 113, 133, 0.28) 0%, transparent 68%)";
            washEl.style.opacity = String((progress * 0.95).toFixed(3));
          }
        }

        function springBack() {
          card.classList.remove("is-swiping");
          card.classList.add("is-swipe-spring");
          card.style.transform = "";
          card.classList.remove("is-swipe-like", "is-swipe-nope");
          likeStamp.style.opacity = "0";
          nopeStamp.style.opacity = "0";
          washEl.style.opacity = "0";
          if (cleanupTimer) clearTimeout(cleanupTimer);
          cleanupTimer = setTimeout(() => {
            cleanupTimer = 0;
            clearVisualState();
          }, 340);
        }

        card.addEventListener("pointerdown", (e) => {
          if (e.pointerType === "mouse" && e.button !== 0) return;
          if (e.target && e.target.closest("button, a, input, select, textarea")) return;
          if (card.classList.contains("is-swipe-exit")) return;
          if (cleanupTimer) {
            clearTimeout(cleanupTimer);
            cleanupTimer = 0;
            clearVisualState();
          }
          tracking = true;
          swiping = false;
          pointerId = e.pointerId;
          startX = e.clientX;
          startY = e.clientY;
          lastX = e.clientX;
          lastDx = 0;
          lastDy = 0;
          baseWidth = Math.max(120, card.offsetWidth || card.getBoundingClientRect().width || 160);
          samples = [{ x: e.clientX, t: performance.now() }];
        });

        card.addEventListener("pointermove", (e) => {
          if (!tracking || e.pointerId !== pointerId) return;
          const dx = e.clientX - startX;
          const dy = e.clientY - startY;
          lastDx = dx;
          lastDy = dy;
          lastX = e.clientX;
          const now = performance.now();
          samples.push({ x: e.clientX, t: now });
          while (samples.length > 2 && now - samples[0].t > 90) samples.shift();

          if (!swiping) {
            if (Math.abs(dy) >= 12 && Math.abs(dy) >= Math.abs(dx)) {
              tracking = false;
              pointerId = null;
              return;
            }
            if (Math.abs(dx) < 10 || Math.abs(dx) <= Math.abs(dy) * 1.15) return;
            swiping = true;
            stopCardHoverAnim();
            card._suppressClickUntil = now + 420;
            card.classList.add("is-swiping");
            try { card.setPointerCapture(pointerId); } catch {}
          }
          e.preventDefault();
          updateDragVisuals(dx, dy);
        });

        function finishPointer(e, cancelled) {
          if (!tracking || e.pointerId !== pointerId) return;
          tracking = false;
          const pid = pointerId;
          pointerId = null;
          if (!swiping) return;
          swiping = false;
          try { if (card.hasPointerCapture(pid)) card.releasePointerCapture(pid); } catch {}
          card._suppressClickUntil = performance.now() + 420;

          if (cancelled) {
            springBack();
            return;
          }

          const now = performance.now();
          const first = samples[0] || { x: startX, t: now - 16 };
          const dt = Math.max(12, now - first.t);
          const vx = (lastX - first.x) / dt;
          const w = Math.max(120, baseWidth || 160);
          const threshold = Math.min(64, Math.max(44, w * 0.32));
          const committed = Math.abs(lastDx) >= threshold || (Math.abs(vx) >= 0.42 && Math.abs(lastDx) >= 26);

          if (!committed) {
            springBack();
            return;
          }

          const dir = lastDx > 0 ? 1 : -1;
          const activeGoal = goalsByName.get(activeGoalName);
          const targetGoal = activeGoal && activeGoal.name === goal.name && activeGoal.generation === goal.generation
            ? activeGoal
            : goal;
          const res = setExplicitVote(targetGoal, idx, dir);
          if (!res.ok) {
            springBack();
            return;
          }
          if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
            try { navigator.vibrate(8); } catch {}
          }

          const activeStamp = dir > 0 ? likeStamp : nopeStamp;
          const otherStamp = dir > 0 ? nopeStamp : likeStamp;
          activeStamp.style.opacity = "1";
          activeStamp.style.transform = `rotate(${dir > 0 ? -12 : 12}deg) scale(1.06)`;
          otherStamp.style.opacity = "0";
          card.classList.remove("is-swiping");

          if (gridFilter === "unvoted") {
            card.classList.add("is-swipe-exit");
            card.style.transform = `translate3d(${(dir * (w + 72)).toFixed(0)}px, ${(lastDy * 0.14 + 14).toFixed(0)}px, 0) rotate(${dir * 16}deg)`;
            card.style.opacity = "0";
            if (cleanupTimer) clearTimeout(cleanupTimer);
            cleanupTimer = setTimeout(() => {
              cleanupTimer = 0;
              clearVisualState();
              if (goalsByName.get(activeGoalName) === targetGoal) {
                applyCardFilter(true);
                updateVoteCards();
              }
            }, 235);
          } else {
            card.classList.add("is-swipe-spring");
            card.style.transform = `translate3d(${dir * 16}px, 0, 0) rotate(${dir * 3}deg)`;
            setTimeout(() => {
              if (!card.isConnected) return;
              card.style.transform = "";
              washEl.style.opacity = "0";
            }, 95);
            if (cleanupTimer) clearTimeout(cleanupTimer);
            cleanupTimer = setTimeout(() => {
              cleanupTimer = 0;
              clearVisualState();
            }, 380);
          }
        }

        card.addEventListener("pointerup", (e) => finishPointer(e, false));
        card.addEventListener("pointercancel", (e) => finishPointer(e, true));
      }

      function isSwipeViewActive(goal) {
        return Boolean((viewMode === "swipe" || focusMode) && goal && !isBroodPhaseGoal(goal));
      }

      function stopSwipeLiveAnim() {
        if (!swipeLiveAnim) return;
        cancelAnimationFrame(swipeLiveAnim.raf);
        swipeLiveAnim = null;
      }

      function setSwipeAmbient(dir, progress) {
        if (!swipeAmbientEl) return;
        if (!dir || progress <= 0.04) {
          swipeAmbientEl.style.opacity = "0";
          return;
        }
        swipeAmbientEl.style.background = dir > 0
          ? "radial-gradient(ellipse 72% 60% at 78% 44%, rgba(52, 211, 153, 0.14), transparent 72%)"
          : "radial-gradient(ellipse 72% 60% at 22% 44%, rgba(251, 113, 133, 0.14), transparent 72%)";
        swipeAmbientEl.style.opacity = String(Math.min(1, progress).toFixed(3));
      }

      function setSwipeDockArmed(dir) {
        if (swipeUpBtn) swipeUpBtn.classList.toggle("is-armed", dir === 1);
        if (swipeDownBtn) swipeDownBtn.classList.toggle("is-armed", dir === -1);
      }

      function computeFocusCompletionCode(votesCount) {
        const payload = `${roomName}|${activeGoalName || ""}|${savedUsername || "worker"}|${votesCount}`;
        let h = 2166136261;
        for (let i = 0; i < payload.length; i++) {
          h ^= payload.charCodeAt(i);
          h = Math.imul(h, 16777619);
        }
        const hex = (h >>> 0).toString(16).toUpperCase().padStart(8, "0").slice(0, 6);
        return `DET-${hex}-${votesCount}`;
      }

      function showFocusGenToast(msg) {
        if (!focusGenToastEl || !focusMode || !msg) return;
        focusGenToastEl.textContent = msg;
        focusGenToastEl.hidden = false;
        if (focusGenToastTimer) clearTimeout(focusGenToastTimer);
        focusGenToastTimer = setTimeout(() => {
          focusGenToastTimer = 0;
          if (focusGenToastEl) focusGenToastEl.hidden = true;
        }, 2500);
      }

      function syncFocusBar(goal, roundSummary = null) {
        if (focusModeBarEl) focusModeBarEl.hidden = !focusMode;
        if (focusTopProgressEl) focusTopProgressEl.hidden = !focusMode;
        if (!focusMode) return;
        if (focusConnDotEl) {
          focusConnDotEl.className = isConnected ? "dot connected" : "dot";
        }
        if (goal) {
          if (focusGoalNameEl) focusGoalNameEl.textContent = goal.name || "Evolve";
          if (focusGenPillEl) focusGenPillEl.textContent = `Gen ${Number(goal.generation || 0)}`;
        }
        if (focusSessionPillEl) {
          focusSessionPillEl.textContent = focusTargetVotes > 0
            ? `${focusSessionVotes} / ${focusTargetVotes} rated`
            : `${focusSessionVotes} rated`;
        }
        if (roundSummary) {
          if (focusRoundPillEl && roundSummary.roundPill) {
            focusRoundPillEl.textContent = roundSummary.roundPill;
          }
          if (focusTopProgressFillEl) {
            const pct = focusTargetVotes > 0
              ? Math.min(100, Math.round((focusSessionVotes / focusTargetVotes) * 100))
              : Math.max(0, Math.min(100, Number(roundSummary.pct || 0)));
            focusTopProgressFillEl.style.width = `${pct}%`;
            focusTopProgressFillEl.classList.toggle("is-counting", Boolean(roundSummary.counting) && focusTargetVotes <= 0);
          }
          const waitStatusEl = document.getElementById("focus-wait-status");
          const waitFillEl = document.getElementById("focus-wait-fill");
          if (waitStatusEl && roundSummary.statusText) {
            waitStatusEl.textContent = roundSummary.statusText;
          }
          if (waitFillEl && typeof roundSummary.pct === "number") {
            waitFillEl.style.width = `${Math.max(4, Math.min(100, roundSummary.pct))}%`;
          }
        }
      }

      function buildFocusShareUrl() {
        const u = new URL(window.location.href);
        u.searchParams.set("focus_mode", "1");
        if (activeGoalName) u.searchParams.set("goal", activeGoalName);
        const g = goalsByName.get(activeGoalName);
        if (g && getGoalNumIslands(g) > 1) {
          u.searchParams.set("island", String(getGoalIslandId(g.name)));
        }
        return u.toString();
      }

      function setFocusMode(enabled) {
        if (!enabled && mturkLocked) return;
        const next = Boolean(enabled);
        if (next === focusMode) {
          syncFocusBar(goalsByName.get(activeGoalName));
          return;
        }
        if (next) {
          preFocusViewMode = viewMode;
          focusMode = true;
          viewMode = "swipe";
          document.body.classList.add("is-focus-mode");
          document.body.classList.toggle("is-mturk-locked", mturkLocked);
          document.body.classList.remove("mobile-controls-open");
          if (!individualsPanelCollapsed && window.innerWidth < 1060) {
            setIndividualsPanelCollapsed(true);
          }
          if (activeMobileTab !== "evolve") setMobileTab("evolve");
          stopCardHoverAnim();
        } else {
          focusMode = false;
          document.body.classList.remove("is-focus-mode", "is-mturk-locked");
          if (focusGenToastEl) focusGenToastEl.hidden = true;
          viewMode = preFocusViewMode === "swipe" ? "swipe" : "grid";
          if (viewMode === "grid") stopSwipeLiveAnim();
        }
        const goal = goalsByName.get(activeGoalName);
        if (goal) {
          syncSwipeQueue(goal, true);
        }
        activeGoalRenderToken += 1;
        renderActiveGoal(true);
        syncFocusBar(goal);
        if (goal) renderIndividualsPanel(goal);
      }

      if (focusExitBtn) {
        focusExitBtn.addEventListener("click", () => setFocusMode(false));
      }
      if (focusCopyLinkBtn) {
        focusCopyLinkBtn.addEventListener("click", async () => {
          const link = buildFocusShareUrl();
          try {
            await navigator.clipboard.writeText(link);
            showFocusGenToast("Copied Focus link \u00b7 add &mturk=1&target_votes=20 for locked HITs");
          } catch {
            showThrottleNotice(link);
          }
        });
      }

      function syncViewModeUI(goal) {
        const inBrood = Boolean(goal && isBroodPhaseGoal(goal));
        const swipeActive = Boolean(goal && (viewMode === "swipe" || focusMode) && !inBrood);
        if (viewGridBtn) {
          viewGridBtn.classList.toggle("active", !swipeActive && !focusMode);
          viewGridBtn.setAttribute("aria-selected", !swipeActive && !focusMode ? "true" : "false");
        }
        if (viewSwipeBtn) {
          viewSwipeBtn.disabled = inBrood;
          viewSwipeBtn.classList.toggle("active", swipeActive && !focusMode);
          viewSwipeBtn.setAttribute("aria-selected", swipeActive && !focusMode ? "true" : "false");
          viewSwipeBtn.title = inBrood
            ? "Brood sibling selection uses grid picker"
            : "Swipe deck (swipe right for thumbs up, left for thumbs down)";
        }
        if (viewFocusBtn) {
          viewFocusBtn.classList.toggle("active", focusMode);
          viewFocusBtn.setAttribute("aria-selected", focusMode ? "true" : "false");
        }
        if (genomeGridEl) genomeGridEl.hidden = swipeActive;
        if (swipeStageEl) swipeStageEl.hidden = !swipeActive;
        if (swipeActive && gridPageBarEl) gridPageBarEl.hidden = true;
        if (swipeActive && gridUnvotedEmptyEl) gridUnvotedEmptyEl.hidden = true;
        syncFocusBar(goal);
        if (!swipeActive) {
          stopSwipeLiveAnim();
          setSwipeAmbient(0, 0);
          setSwipeDockArmed(0);
        }
      }

      function setViewMode(nextMode) {
        if (nextMode === "focus") {
          setFocusMode(true);
          return;
        }
        if (focusMode && !mturkLocked) {
          focusMode = false;
          document.body.classList.remove("is-focus-mode", "is-mturk-locked");
        }
        const normalized = nextMode === "swipe" ? "swipe" : "grid";
        if (viewMode === normalized) return;
        viewMode = normalized;
        try { localStorage.setItem("det_view_mode", viewMode); } catch {}
        const goal = goalsByName.get(activeGoalName);
        if (viewMode === "swipe") {
          stopCardHoverAnim();
        } else {
          stopSwipeLiveAnim();
        }
        activeGoalRenderToken += 1;
        renderActiveGoal(true);
        if (goal) renderIndividualsPanel(goal);
      }

      if (viewGridBtn) viewGridBtn.addEventListener("click", () => setViewMode("grid"));
      if (viewSwipeBtn) viewSwipeBtn.addEventListener("click", () => setViewMode("swipe"));
      if (viewFocusBtn) viewFocusBtn.addEventListener("click", () => setFocusMode(true));

      function buildSwipeQueueIndices(goal, includeVotedOverride = false) {
        if (!goal || !Array.isArray(goal.genomes)) return [];
        if (focusMode && !includeVotedOverride) {
          // Focus / MTurk mode: strictly unvoted visible candidates, balanced by least room votes first
          // with randomized tie-breaking so parallel crowd workers cover the entire population evenly!
          const taskId = goalTaskId(goal);
          const sharded = isGoalSharded(goal);
          const envParams = goal.env_params || null;
          const spec = getTaskSpec(taskId);
          const scored = [];
          for (let i = 0; i < goal.genomes.length; i++) {
            if (isIndividualHidden(goal, i) || hasMyVote(goal, i)) continue;
            const v = (goal.votes && goal.votes[i]) || { up: 0, down: 0 };
            const roomVotes = Number(v.up || 0) + Number(v.down || 0);
            let readyTier = 0;
            if (sharded && isControlGoal(goal)) {
              const g = goal.genomes[i];
              const localEnt = g && hasGenomePayload(g) ? getCachedControlEntry(taskId, g, envParams) : null;
              const crowdEnt = g && spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, g) : null;
              if (!(localEnt && localEnt.primary_rollout) && !(crowdEnt && crowdEnt.primary_rollout)) {
                readyTier = 1;
              }
            }
            scored.push({ idx: i, readyTier, roomVotes, rnd: Math.random() });
          }
          scored.sort((a, b) => (
            (a.readyTier - b.readyTier) ||
            (a.roomVotes - b.roomVotes) ||
            (a.rnd - b.rnd)
          ));
          return scored.map((s) => s.idx);
        }
        const includeAll = includeVotedOverride || gridFilter !== "unvoted";
        const ordered = getGoalOrderedIndices(goal, false, includeAll);
        if (!includeAll) return ordered;
        const unvoted = [];
        const voted = [];
        for (const idx of ordered) {
          if (hasMyVote(goal, idx)) voted.push(idx);
          else unvoted.push(idx);
        }
        return unvoted.concat(voted);
      }

      function syncSwipeQueue(goal, forceRebuild = false, includeVotedOverride = false) {
        if (!goal || !Array.isArray(goal.genomes)) {
          swipeState.goalKey = "";
          swipeState.queue = [];
          swipeState.history = [];
          return;
        }
        const gKey = `${goal.name}:${goal.generation}`;
        if (forceRebuild || swipeState.goalKey !== gKey) {
          if (swipeState.goalKey !== gKey) {
            swipeState.history = [];
          }
          swipeState.goalKey = gKey;
          swipeState.queue = buildSwipeQueueIndices(goal, includeVotedOverride);
          return;
        }
        swipeState.queue = swipeState.queue.filter((idx) => (
          idx >= 0 && idx < goal.genomes.length && !isIndividualHidden(goal, idx)
        ));
      }

      function focusIndexInSwipeDeck(goal, idx) {
        if (!goal || !Array.isArray(goal.genomes) || idx < 0 || idx >= goal.genomes.length) return;
        syncSwipeQueue(goal, false);
        swipeState.queue = [idx, ...swipeState.queue.filter((i) => i !== idx)];
        renderSwipeDeck(goal, false);
      }

      function startSwipeLiveAnim(genome, canvas, maxSteps, taskId, envParams = null) {
        stopSwipeLiveAnim();
        if (!genome || !canvas || taskId === "external") return;
        const spec = getTaskSpec(taskId);
        const dt = spec.dt || 0.02;
        const sceneTask = isSceneTask(taskId);
        const sceneKey = resolveSceneKey(taskId, envParams);
        const activeGoal = goalsByName.get(activeGoalName);
        const crowdFallback = activeGoal && goalTaskId(activeGoal) === taskId
          ? getCrowdTrustEntry(activeGoal.name, activeGoal.generation, genome)
          : null;
        const cached = getCachedControlEntry(taskId, genome, envParams) || crowdFallback;
        const stateObj = {
          raf: 0,
          genome,
          canvas,
          taskId,
          env_params: envParams,
          rollout: cached && cached.primary_rollout ? cached.primary_rollout : null,
          summary: cached && cached.summary ? cached.summary : null,
          elapsedMs: 0,
          lastTickPerf: performance.now(),
        };
        swipeLiveAnim = stateObj;

        if (sceneTask) ensureSceneVisualResources(taskId, envParams).catch(() => {});
        else if (taskId === "halfcheetah") ensureCheetahRenderer().catch(() => {});
        else if (taskId === "lunarlander") ensureLunarRenderer().catch(() => {});
        else if (taskId === "snake") ensureSnakeRenderer().catch(() => {});

        if (!stateObj.rollout && hasGenomePayload(genome)) {
          const baseSeeds = goalEvalSeeds(taskId) || spec.eval_seeds || [0];
          const seed = effectiveSeedsForGenome(taskId, baseSeeds, genome, envParams, true)[0] ?? 0;
          fetchTaskRollout(taskId, genome, seed, maxSteps, null, false, false, envParams)
            .then((ro) => {
              if (swipeLiveAnim === stateObj && canvas.isConnected && ro) {
                stateObj.rollout = ro;
              }
            })
            .catch(() => {});
        }

        let lastFrameIdx = -1;
        function tick(now) {
          if (swipeLiveAnim !== stateObj || !canvas.isConnected) return;
          const deltaMs = Math.min(100, Math.max(0, now - stateObj.lastTickPerf));
          stateObj.lastTickPerf = now;
          if (document.hidden || swipeState.dragging || !fullscreenModalEl.hidden) {
            stateObj.raf = requestAnimationFrame(tick);
            return;
          }
          stateObj.elapsedMs += deltaMs;
          const ro = stateObj.rollout;
          if (!ro) {
            stateObj.raf = requestAnimationFrame(tick);
            return;
          }
          if (sceneTask && Array.isArray(ro.body_poses) && ro.body_poses.length > 0 && window.DetMujocoGL) {
            const pack = sceneVisualPackCache.get(sceneKey);
            if (pack) {
              const frameDt = dt * Math.max(1, Number(ro.pose_stride || 1));
              const floatIdx = ((stateObj.elapsedMs / 1000) / frameDt) % ro.body_poses.length;
              window.DetMujocoGL.renderSceneCardLiveFrame(canvas, pack, ro, floatIdx, maxSteps, stateObj.summary || null);
            }
          } else if (taskId === "lunarlander" && ro.frames && ro.frames.length > 0 && window.DetLunarRenderer) {
            const frameIdx = Math.floor((stateObj.elapsedMs / 1000) / dt) % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetLunarRenderer.renderLunarLiveFrame(canvas, ro, frameIdx, maxSteps);
            }
          } else if (taskId === "snake" && ro.frames && ro.frames.length > 0 && window.DetSnakeRenderer) {
            const frameIdx = Math.floor((stateObj.elapsedMs / 1000) / dt) % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetSnakeRenderer.renderSnakeLiveFrame(canvas, ro, frameIdx, ro.max_steps || maxSteps);
            }
          } else if (taskId === "halfcheetah" && ro.frames && ro.frames.length > 0 && window.DetCheetahRenderer) {
            const frameIdx = Math.floor((stateObj.elapsedMs / 1000) / dt) % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetCheetahRenderer.renderCheetahLiveFrame(canvas, ro.frames, frameIdx, maxSteps);
            }
          } else if (ro.states && ro.states.length > 0) {
            const frameIdx = Math.floor((stateObj.elapsedMs / 1000) / dt) % ro.states.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              const frame = ro.states[frameIdx];
              if (frame) {
                const force = ro.forces && ro.forces.length > 0
                  ? ro.forces[Math.min(frameIdx, ro.forces.length - 1)]
                  : 0;
                renderCartpoleLiveFrame(canvas, frame, force, frameIdx, maxSteps);
              }
            }
          }
          stateObj.raf = requestAnimationFrame(tick);
        }
        stateObj.raf = requestAnimationFrame(tick);
      }

      function renderSwipeCardCanvas(goal, genome, canvas, entry, isTopCard) {
        const isCtrl = isControlGoal(goal);
        const taskId = goalTaskId(goal);
        const renderer = getTaskRenderer(goal);
        if (!isCtrl) {
          const size = isTopCard ? SWIPE_IMAGE_SIZE : 128;
          canvas.width = size;
          canvas.height = size;
          if (hasGenomePayload(genome)) {
            renderCppnToCanvas(genome, canvas, size);
          } else {
            const ctx = canvas.getContext("2d");
            ctx.fillStyle = "#111116";
            ctx.fillRect(0, 0, size, size);
          }
          return;
        }
        canvas.width = SWIPE_SIM_SIZE;
        canvas.height = SWIPE_SIM_SIZE;
        renderer.renderCard(genome, canvas, entry);
      }

      function updateSwipeHudAndDock(goal) {
        if (!goal || !swipeStageEl || swipeStageEl.hidden) return;
        const total = Array.isArray(goal.genomes) ? goal.genomes.length : 0;
        let visibleTotal = 0;
        let myUps = 0;
        let myDowns = 0;
        let unvotedTotal = 0;
        for (let i = 0; i < total; i++) {
          if (isIndividualHidden(goal, i)) continue;
          visibleTotal += 1;
          const mv = getMyVote(goal, i);
          if (mv === 1) myUps += 1;
          else if (mv === -1) myDowns += 1;
          else unvotedTotal += 1;
        }
        const votedTotal = myUps + myDowns;
        const rem = swipeState.queue.length;
        if (swipeHudPosEl) {
          swipeHudPosEl.textContent = rem > 0
            ? `${rem} in deck \u00b7 ${unvotedTotal} unvoted`
            : `All ${visibleTotal} reviewed \u00b7 ${votedTotal} voted`;
        }
        if (swipeHudFillEl) {
          const pct = visibleTotal > 0 ? Math.min(100, Math.round((votedTotal / visibleTotal) * 100)) : 0;
          swipeHudFillEl.style.width = `${pct}%`;
        }
        if (swipeTallyUpEl) swipeTallyUpEl.querySelector(".cnt").textContent = String(myUps);
        if (swipeTallyDownEl) swipeTallyDownEl.querySelector(".cnt").textContent = String(myDowns);

        const hasTop = rem > 0;
        const topIdx = hasTop ? swipeState.queue[0] : -1;
        const simPhaseLocked = Boolean(goal.sim_phase_enabled && goal.phase === "simulating");
        const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
        const topMyVote = hasTop ? getMyVote(goal, topIdx) : 0;
        const capBlocked = hasTop && topMyVote === 0 && votedTotal >= maxVotesPerUser;
        const focusTargetDone = Boolean(focusMode && focusTargetVotes > 0 && !focusTargetDismissed && focusSessionVotes >= focusTargetVotes);
        const focusWaiting = Boolean(focusMode && (goal.evolving || goal.phase === "evolving" || simPhaseLocked || votedTotal >= maxVotesPerUser || rem === 0));
        const voteDisabled = !hasTop || !isConnected || goal.evolving || simPhaseLocked || capBlocked || focusTargetDone || focusWaiting;

        if (swipeLockNoteEl) {
          if (focusMode) {
            swipeLockNoteEl.hidden = true;
          } else if (simPhaseLocked) {
            swipeLockNoteEl.textContent = "Phase 1 simulations running \u2014 thumbs up/down unlocks once verified";
            swipeLockNoteEl.hidden = false;
          } else if (capBlocked) {
            swipeLockNoteEl.textContent = `Vote limit reached (${votedTotal}/${maxVotesPerUser}) \u2014 press Undo (Z) or switch an existing vote`;
            swipeLockNoteEl.hidden = false;
          } else {
            swipeLockNoteEl.hidden = true;
          }
        }
        const swipeDockEl = document.getElementById("swipe-dock");
        if (swipeDockEl) swipeDockEl.hidden = focusTargetDone;
        if (swipeUndoBtn) swipeUndoBtn.disabled = swipeState.history.length === 0 || !isConnected || goal.evolving || focusTargetDone;
        if (swipeDownBtn) swipeDownBtn.disabled = voteDisabled;
        if (swipeUpBtn) swipeUpBtn.disabled = voteDisabled;
        if (swipeSkipBtn) swipeSkipBtn.disabled = rem <= 1 || focusTargetDone || focusWaiting;
        if (swipeInspectBtn) swipeInspectBtn.disabled = !hasTop || focusTargetDone || focusWaiting;
      }

      function refreshSwipeDeckLiveVotes(goal) {
        if (!goal || !swipeDeckWrapEl || swipeStageEl.hidden) return;
        updateSwipeHudAndDock(goal);
        const cards = swipeDeckWrapEl.querySelectorAll(".swipe-card:not(.is-outgoing)[data-idx]");
        cards.forEach((cardEl) => {
          const idx = Number(cardEl.dataset.idx);
          const v = (goal.votes && goal.votes[idx]) || { up: 0, down: 0, score: 0 };
          const mine = getMyVote(goal, idx);
          const scoreEl = cardEl.querySelector(".score-badge");
          if (scoreEl) {
            scoreEl.textContent = v.score > 0 ? `+${v.score}` : String(v.score);
            scoreEl.className = "score-badge" + (v.score > 0 ? " pos" : v.score < 0 ? " neg" : "");
          }
          const upCntEl = cardEl.querySelector(".swipe-crowd-up");
          const downCntEl = cardEl.querySelector(".swipe-crowd-down");
          if (upCntEl) upCntEl.textContent = `\u25b2 ${v.up}`;
          if (downCntEl) downCntEl.textContent = `\u25bc ${v.down}`;
          const myPill = cardEl.querySelector(".swipe-my-vote-pill");
          if (myPill) {
            if (mine === 1) {
              myPill.className = "swipe-pill is-my-up swipe-my-vote-pill";
              myPill.textContent = "Liked";
              myPill.hidden = false;
            } else if (mine === -1) {
              myPill.className = "swipe-pill is-my-down swipe-my-vote-pill";
              myPill.textContent = "Disliked";
              myPill.hidden = false;
            } else {
              myPill.hidden = true;
            }
          }
        });
      }

      function bindSwipeTopCardDrag(cardEl, goal, idx) {
        const likeStamp = cardEl.querySelector(".swipe-stamp.is-like");
        const nopeStamp = cardEl.querySelector(".swipe-stamp.is-nope");
        const washEl = cardEl.querySelector(".swipe-card-wash");

        let tracking = false;
        let dragging = false;
        let pointerId = null;
        let startX = 0;
        let startY = 0;
        let lastX = 0;
        let lastDx = 0;
        let lastDy = 0;
        let baseWidth = 340;
        let torqueSign = 1;
        let armedHapticDir = 0;
        let dragRaf = 0;
        let cachedNextCard = null;
        let samples = [];

        function getSecondCard() {
          return swipeDeckWrapEl ? swipeDeckWrapEl.querySelector('.swipe-card[data-depth="1"]:not(.is-outgoing)') : null;
        }

        function resetSecondCard() {
          const nextCard = cachedNextCard || getSecondCard();
          cachedNextCard = null;
          if (!nextCard) return;
          nextCard.style.transition = "";
          nextCard.style.transform = "";
          nextCard.style.opacity = "";
        }

        function updateDragVisuals(dx, dy) {
          const w = baseWidth;
          const threshold = Math.min(115, Math.max(72, w * 0.28));
          const progress = Math.min(1, Math.max(0, (Math.abs(dx) - 10) / threshold));
          const dampedDy = Math.max(-75, Math.min(75, dy * 0.26));
          const rot = Math.max(-20, Math.min(20, dx * 0.052 * torqueSign));
          cardEl.style.transform = `translate3d(${dx.toFixed(1)}px, ${dampedDy.toFixed(1)}px, 0) rotate(${rot.toFixed(2)}deg)`;

          const isRight = dx > 0;
          cardEl.classList.toggle("is-like-border", isRight && progress > 0.16);
          cardEl.classList.toggle("is-nope-border", !isRight && progress > 0.16);

          if (likeStamp && nopeStamp) {
            if (isRight) {
              likeStamp.style.opacity = String(progress.toFixed(3));
              likeStamp.style.transform = `rotate(-12deg) scale(${(0.86 + progress * 0.18).toFixed(3)})`;
              nopeStamp.style.opacity = "0";
            } else {
              nopeStamp.style.opacity = String(progress.toFixed(3));
              nopeStamp.style.transform = `rotate(12deg) scale(${(0.86 + progress * 0.18).toFixed(3)})`;
              likeStamp.style.opacity = "0";
            }
          }
          if (washEl) {
            washEl.style.background = isRight
              ? "linear-gradient(125deg, rgba(52, 211, 153, 0.22) 0%, transparent 62%)"
              : "linear-gradient(235deg, rgba(251, 113, 133, 0.22) 0%, transparent 62%)";
            washEl.style.opacity = String((progress * 0.95).toFixed(3));
          }
          setSwipeAmbient(isRight ? 1 : -1, progress);
          const nextArmed = progress >= 0.45 ? (isRight ? 1 : -1) : 0;
          if (nextArmed !== 0 && nextArmed !== armedHapticDir) {
            try { if (navigator.vibrate) navigator.vibrate(8); } catch {}
          }
          armedHapticDir = nextArmed;
          setSwipeDockArmed(nextArmed);

          const nextCard = cachedNextCard;
          if (nextCard) {
            const s = 0.955 + progress * 0.045;
            const ty = 10 * (1 - progress);
            const op = 0.72 + progress * 0.28;
            nextCard.style.transition = "none";
            nextCard.style.transform = `translate3d(0, ${ty.toFixed(1)}px, 0) scale(${s.toFixed(4)})`;
            nextCard.style.opacity = String(op.toFixed(3));
          }
        }

        function springBack() {
          if (dragRaf) { cancelAnimationFrame(dragRaf); dragRaf = 0; }
          armedHapticDir = 0;
          cardEl.classList.remove("is-dragging", "is-like-border", "is-nope-border");
          cardEl.classList.add("is-spring");
          cardEl.style.transform = "";
          if (likeStamp) likeStamp.style.opacity = "0";
          if (nopeStamp) nopeStamp.style.opacity = "0";
          if (washEl) washEl.style.opacity = "0";
          setSwipeAmbient(0, 0);
          setSwipeDockArmed(0);
          resetSecondCard();
          setTimeout(() => {
            cardEl.classList.remove("is-spring");
          }, 380);
        }

        cardEl.addEventListener("pointerdown", (e) => {
          if (e.pointerType === "mouse" && e.button !== 0) return;
          if (e.target && e.target.closest("button, a, input, select, textarea")) return;
          if (cardEl.classList.contains("is-outgoing")) return;
          tracking = true;
          dragging = false;
          pointerId = e.pointerId;
          startX = e.clientX;
          startY = e.clientY;
          lastX = e.clientX;
          lastDx = 0;
          lastDy = 0;
          armedHapticDir = 0;
          baseWidth = Math.max(220, cardEl.offsetWidth || 340);
          const rect = cardEl.getBoundingClientRect();
          // Natural torque: grabbing lower half tilts slightly opposite to top half
          torqueSign = (e.clientY - rect.top) > rect.height * 0.65 ? 0.78 : 1.0;
          cachedNextCard = getSecondCard();
          samples = [{ x: e.clientX, y: e.clientY, t: performance.now() }];
        });

        cardEl.addEventListener("pointermove", (e) => {
          if (!tracking || e.pointerId !== pointerId) return;
          const dx = e.clientX - startX;
          const dy = e.clientY - startY;
          lastDx = dx;
          lastDy = dy;
          lastX = e.clientX;
          const now = performance.now();
          samples.push({ x: e.clientX, y: e.clientY, t: now });
          while (samples.length > 2 && now - samples[0].t > 90) samples.shift();

          if (!dragging) {
            if (Math.abs(dy) >= 14 && Math.abs(dy) > Math.abs(dx) * 1.2) {
              tracking = false;
              pointerId = null;
              return;
            }
            if (Math.abs(dx) < 8) return;
            dragging = true;
            swipeState.dragging = true;
            cardEl.classList.remove("is-spring");
            cardEl.classList.add("is-dragging");
            try { cardEl.setPointerCapture(pointerId); } catch {}
          }
          e.preventDefault();
          if (!dragRaf) {
            dragRaf = requestAnimationFrame(() => {
              dragRaf = 0;
              if (dragging) updateDragVisuals(lastDx, lastDy);
            });
          }
        });

        function finishDrag(e, cancelled) {
          if (!tracking || e.pointerId !== pointerId) return;
          tracking = false;
          const pid = pointerId;
          pointerId = null;
          if (dragRaf) { cancelAnimationFrame(dragRaf); dragRaf = 0; }
          if (!dragging) return;
          dragging = false;
          swipeState.dragging = false;
          try { if (cardEl.hasPointerCapture(pid)) cardEl.releasePointerCapture(pid); } catch {}

          if (cancelled) {
            springBack();
            return;
          }

          const now = performance.now();
          const first = samples[0] || { x: startX, y: startY, t: now - 16 };
          const dt = Math.max(12, now - first.t);
          const vx = (lastX - first.x) / dt;
          const vy = ((e.clientY || startY) - first.y) / dt;
          const w = baseWidth;
          const threshold = Math.min(115, Math.max(72, w * 0.28));
          const committed = Math.abs(lastDx) >= threshold || (Math.abs(vx) >= 0.48 && Math.abs(lastDx) >= 34);

          if (!committed) {
            springBack();
            return;
          }

          const dir = lastDx > 0 ? 1 : -1;
          try { if (navigator.vibrate) navigator.vibrate(14); } catch {}
          const ok = commitSwipeDeckDecision(dir, { cardEl, dx: lastDx, dy: lastDy * 0.26, vx, vy, baseWidth: w });
          if (!ok) {
            springBack();
          }
        }

        cardEl.addEventListener("pointerup", (e) => finishDrag(e, false));
        cardEl.addEventListener("pointercancel", (e) => finishDrag(e, true));
      }

      function buildSwipeCardElement(goal, idx, depth) {
        const genome = goal.genomes[idx];
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const isCtrl = isControlGoal(goal);
        const maxSteps = spec.max_steps || CARTPOLE_MAX_STEPS;
        const indUuid = getIndividualUuid(genome);
        const entry = isCtrl
          ? (taskId === "external"
            ? getExternalEvalEntry(goal.name, goal.generation, genome)
            : (getCachedControlEntry(taskId, genome, envParams, goalEvalSeeds(taskId, goal)) || (spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, genome) : null)))
          : null;
        const summary = entry ? entry.summary : null;
        const v = (goal.votes && goal.votes[idx]) || { up: 0, down: 0, score: 0 };
        const mine = getMyVote(goal, idx);
        const opKey = LINEAGE_OP_META[genome.op] ? genome.op : "random";
        const opMeta = LINEAGE_OP_META[opKey];

        const cardEl = document.createElement("div");
        cardEl.className = "swipe-card";
        cardEl.dataset.idx = String(idx);
        cardEl.dataset.depth = String(depth);
        cardEl.dataset.goalGen = `${goal.name}:${goal.generation}`;
        if (indUuid) cardEl.dataset.uuid = indUuid;

        const mediaEl = document.createElement("div");
        mediaEl.className = "swipe-card-media";

        const canvas = document.createElement("canvas");
        renderSwipeCardCanvas(goal, genome, canvas, entry, depth === 0);
        mediaEl.appendChild(canvas);

        const scrim = document.createElement("div");
        scrim.className = "swipe-card-scrim";
        scrim.setAttribute("aria-hidden", "true");
        mediaEl.appendChild(scrim);

        const wash = document.createElement("div");
        wash.className = "swipe-card-wash";
        wash.setAttribute("aria-hidden", "true");
        mediaEl.appendChild(wash);

        const topBadges = document.createElement("div");
        topBadges.className = "swipe-card-top-badges";

        const leftBadges = document.createElement("div");
        leftBadges.className = "swipe-badge-group";
        const slotPill = document.createElement("span");
        slotPill.className = "swipe-pill";
        slotPill.textContent = `#${idx + 1}`;
        leftBadges.appendChild(slotPill);
        if (genome.op === "seed") {
          const seedPill = document.createElement("span");
          seedPill.className = "swipe-pill is-seed";
          seedPill.textContent = "seed";
          leftBadges.appendChild(seedPill);
        }
        if (depth === 0 && isCtrl && taskId !== "external") {
          const livePill = document.createElement("span");
          livePill.className = "swipe-pill is-live";
          livePill.textContent = "LIVE";
          leftBadges.appendChild(livePill);
        }
        topBadges.appendChild(leftBadges);

        const rightBadges = document.createElement("div");
        rightBadges.className = "swipe-badge-group";
        if (isCtrl) {
          const metricPill = document.createElement("span");
          const tierCls = summary && summary.tier === "solved"
            ? " is-metric-solved"
            : (summary && summary.tier === "mid" ? " is-metric-mid" : " is-muted");
          metricPill.className = "swipe-pill swipe-metric-pill" + tierCls;
          metricPill.textContent = summary
            ? (summary.badge_text || summary.primary_display || "ready")
            : (isGoalSharded(goal) ? "pending shard" : "evaluating...");
          rightBadges.appendChild(metricPill);
        }
        const myVotePill = document.createElement("span");
        myVotePill.className = "swipe-pill swipe-my-vote-pill" + (mine === 1 ? " is-my-up" : mine === -1 ? " is-my-down" : "");
        myVotePill.textContent = mine === 1 ? "Liked" : (mine === -1 ? "Disliked" : "");
        myVotePill.hidden = mine === 0;
        rightBadges.appendChild(myVotePill);
        topBadges.appendChild(rightBadges);
        mediaEl.appendChild(topBadges);

        const likeStamp = document.createElement("span");
        likeStamp.className = "swipe-stamp is-like";
        likeStamp.setAttribute("aria-hidden", "true");
        likeStamp.innerHTML = `${THUMB_UP_SVG}<span>LIKE</span>`;
        mediaEl.appendChild(likeStamp);

        const nopeStamp = document.createElement("span");
        nopeStamp.className = "swipe-stamp is-nope";
        nopeStamp.setAttribute("aria-hidden", "true");
        nopeStamp.innerHTML = `${THUMB_DOWN_SVG}<span>DISLIKE</span>`;
        mediaEl.appendChild(nopeStamp);

        cardEl.appendChild(mediaEl);

        const bodyEl = document.createElement("div");
        bodyEl.className = "swipe-card-body";

        const headEl = document.createElement("div");
        headEl.className = "swipe-card-head";

        const idGroup = document.createElement("div");
        idGroup.className = "swipe-card-id-group";
        const titleSpan = document.createElement("span");
        titleSpan.className = "swipe-card-title";
        titleSpan.textContent = `Individual #${idx + 1}`;
        idGroup.appendChild(titleSpan);
        if (indUuid) {
          const uuidBtn = document.createElement("button");
          uuidBtn.type = "button";
          uuidBtn.className = "uuid-chip";
          uuidBtn.dataset.copyLabel = "1";
          uuidBtn.textContent = `#${indUuid}`;
          uuidBtn.title = `Copy direct link (/i/${indUuid}/)`;
          uuidBtn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            copyIndividualLink(indUuid, uuidBtn);
          });
          idGroup.appendChild(uuidBtn);
        }
        const opBadge = document.createElement("span");
        opBadge.className = "swipe-op-badge";
        const migOriginText = (opKey === "migrant" && typeof genome.origin_island === "number")
          ? ` \u2190 #${genome.origin_island}`
          : "";
        opBadge.innerHTML = `<span class="legend-dot ${opKey}"></span><span>Gen ${goal.generation} \u00b7 ${opKey}${migOriginText}</span>`;
        opBadge.title = opMeta.title;
        idGroup.appendChild(opBadge);
        headEl.appendChild(idGroup);

        const tallyEl = document.createElement("div");
        tallyEl.className = "swipe-card-tally";
        const pairEl = document.createElement("span");
        pairEl.className = "tally-pair";
        pairEl.innerHTML = `<span class="swipe-crowd-up">\u25b2 ${v.up}</span><span class="swipe-crowd-down">\u25bc ${v.down}</span>`;
        const scoreEl = document.createElement("span");
        scoreEl.className = "score-badge" + (v.score > 0 ? " pos" : v.score < 0 ? " neg" : "");
        scoreEl.textContent = v.score > 0 ? `+${v.score}` : String(v.score);
        tallyEl.appendChild(pairEl);
        tallyEl.appendChild(scoreEl);
        headEl.appendChild(tallyEl);
        bodyEl.appendChild(headEl);

        const footEl = document.createElement("div");
        footEl.className = "swipe-card-foot";
        const subEl = document.createElement("span");
        subEl.className = "swipe-card-sub";
        if (isCtrl && summary && summary.secondary_text) {
          subEl.textContent = `${summary.primary_display || ""} \u00b7 ${summary.secondary_text}`;
        } else if (Array.isArray(genome.parents) && genome.parents.length > 0) {
          subEl.textContent = `Parents: ${genome.parents.map((p) => `#${p}`).join(" \u00d7 ")}`;
        } else {
          subEl.textContent = "Swipe \u2190 dislike \u00b7 like \u2192";
        }
        footEl.appendChild(subEl);

        const quickEl = document.createElement("div");
        quickEl.className = "swipe-card-quick";

        const netBtn = document.createElement("button");
        netBtn.type = "button";
        netBtn.className = "vote-btn net-btn";
        netBtn.title = "Inspect network structure";
        netBtn.innerHTML =
          '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" aria-hidden="true"><circle cx="3" cy="4" r="1.5"/><circle cx="3" cy="12" r="1.5"/><circle cx="8" cy="8" r="1.5"/><circle cx="13" cy="4" r="1.5"/><circle cx="13" cy="12" r="1.5"/><path d="M4.4 4.7 6.7 7.1M4.4 11.3 6.7 8.9M9.3 7.1 11.6 4.7M9.3 8.9 11.6 11.3"/></svg>';
        netBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          openFullscreen(idx, "net");
        });

        const dlBtn = document.createElement("button");
        dlBtn.type = "button";
        dlBtn.className = "vote-btn dl-btn";
        dlBtn.title = "Download weights + uv runner (.zip)";
        dlBtn.innerHTML =
          '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.5v8m0 0-3-3m3 3 3-3M2.5 13h11"/></svg>';
        dlBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          downloadPolicy(goal, idx);
        });

        const hideBtn = document.createElement("button");
        hideBtn.type = "button";
        hideBtn.className = "card-hide-btn";
        hideBtn.title = "Hide individual";
        hideBtn.textContent = "hide";
        hideBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          toggleHideIndividual(goal, idx);
        });

        quickEl.appendChild(netBtn);
        quickEl.appendChild(dlBtn);
        quickEl.appendChild(hideBtn);
        footEl.appendChild(quickEl);
        bodyEl.appendChild(footEl);
        cardEl.appendChild(bodyEl);

        if (depth === 0) {
          bindSwipeTopCardDrag(cardEl, goal, idx);
          cardEl._detSwipeBound = true;
          if (isCtrl && taskId !== "external") {
            startSwipeLiveAnim(genome, canvas, maxSteps, taskId, envParams);
          }
        }
        return cardEl;
      }

      async function hydrateSwipeDeckCards(goal) {
        if (!goal || !isSwipeViewActive(goal) || !swipeState.queue.length) return;
        const token = ++swipeState.hydrateToken;
        const goalName = goal.name;
        const gen = goal.generation;
        const topIdxs = swipeState.queue.slice(0, focusMode ? 5 : 3);
        const isCtrl = isControlGoal(goal);
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const sharded = isGoalSharded(goal);
        const isStale = () => (
          token !== swipeState.hydrateToken ||
          !isSwipeViewActive(goalsByName.get(activeGoalName)) ||
          activeGoalName !== goalName ||
          (goalsByName.get(activeGoalName)?.generation !== gen)
        );

        const needWeights = topIdxs.filter((i) => goal.genomes[i] && !hasGenomePayload(goal.genomes[i]));
        if (needWeights.length > 0) {
          await ensureGoalGenomesHydrated(goal, needWeights);
          if (isStale()) return;
        }

        if (!isCtrl) {
          topIdxs.forEach((idx, depth) => {
            const cardEl = swipeDeckWrapEl.querySelector(`.swipe-card:not(.is-outgoing)[data-idx="${idx}"]`);
            const cvs = cardEl && cardEl.querySelector("canvas");
            if (cvs && goal.genomes[idx]) {
              renderSwipeCardCanvas(goal, goal.genomes[idx], cvs, null, depth === 0);
            }
          });
          return;
        }

        if (taskId === "external") {
          await Promise.all([
            fetchExternalRoomEvals(goal),
            Promise.all(topIdxs.map((i) => goal.genomes[i]).filter(Boolean).map(ensureGenomeSha256)),
          ]);
          if (isStale()) return;
          topIdxs.forEach((idx, depth) => {
            const g = goal.genomes[idx];
            const cardEl = swipeDeckWrapEl.querySelector(`.swipe-card:not(.is-outgoing)[data-idx="${idx}"]`);
            const cvs = cardEl && cardEl.querySelector("canvas");
            const ext = g ? getExternalEvalEntry(goal.name, goal.generation, g) : null;
            if (cvs && g) renderSwipeCardCanvas(goal, g, cvs, ext, depth === 0);
          });
          return;
        }

        const evalSeeds = goalEvalSeeds(taskId, goal) || spec.eval_seeds || [0, 1];
        const tKey = evalTaskCacheKey(taskId, envParams, evalSeeds);
        const topGenomes = topIdxs.map((i) => goal.genomes[i]).filter(Boolean);
        await Promise.all([
          spec.crowd_contribute ? Promise.all(topGenomes.map(ensureGenomeSha256)) : Promise.resolve(),
          sharded ? Promise.resolve() : hydrateControlEvalsFromDb(tKey, topGenomes, evalSeeds, simResultCache),
        ]);
        if (isStale()) return;

        const crowdBgActive = Boolean(
          spec.crowd_contribute &&
          crowdConfig.enabled &&
          !sharded &&
          goal.sim_phase_enabled &&
          goal.phase === "simulating"
        );
        const missingIdxs = (sharded || crowdBgActive) ? [] : topIdxs.filter((idx) => {
          const g = goal.genomes[idx];
          if (!g || !hasGenomePayload(g)) return false;
          const localEnt = getCachedControlEntry(taskId, g, envParams, evalSeeds);
          if (localEnt && (!isSceneTask(taskId) || hasSceneReplayPoses(localEnt))) return false;
          const crowdEnt = spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, g) : null;
          return !(crowdEnt && crowdEnt.primary_rollout);
        });

        if (missingIdxs.length > 0) {
          try {
            await evaluateControlGenomes(taskId, missingIdxs.map((i) => goal.genomes[i]), evalSeeds, envParams, { respectSharedSeed: true });
          } catch {}
          if (isStale()) return;
        }

        const maxSteps = spec.max_steps || CARTPOLE_MAX_STEPS;
        topIdxs.forEach((idx, depth) => {
          const g = goal.genomes[idx];
          const cardEl = swipeDeckWrapEl.querySelector(`.swipe-card:not(.is-outgoing)[data-idx="${idx}"]`);
          const cvs = cardEl && cardEl.querySelector("canvas");
          if (!g || !cardEl || !cvs) return;
          const ent = getCachedControlEntry(taskId, g, envParams, evalSeeds)
            || (spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, g) : null);
          renderSwipeCardCanvas(goal, g, cvs, ent, depth === 0);
          const metricPill = cardEl.querySelector(".swipe-metric-pill");
          if (metricPill && ent && ent.summary) {
            metricPill.textContent = ent.summary.badge_text || ent.summary.primary_display || "ready";
            metricPill.className = "swipe-pill swipe-metric-pill" + (
              ent.summary.tier === "solved" ? " is-metric-solved" : ent.summary.tier === "mid" ? " is-metric-mid" : " is-muted"
            );
          }
          const subEl = cardEl.querySelector(".swipe-card-sub");
          if (subEl && ent && ent.summary && ent.summary.secondary_text) {
            subEl.textContent = `${ent.summary.primary_display || ""} \u00b7 ${ent.summary.secondary_text}`;
          }
          if (depth === 0 && ent && ent.primary_rollout) {
            startSwipeLiveAnim(g, cvs, maxSteps, taskId, envParams);
          }
        });
      }

      function shouldShowFocusWaitCard(goal) {
        if (!focusMode || !goal) return false;
        const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
        const atVoteCap = countMyActiveVotes(goal) >= maxVotesPerUser;
        const simLocked = Boolean(goal.sim_phase_enabled && goal.phase === "simulating");
        return Boolean(goal.evolving || goal.phase === "evolving" || simLocked || atVoteCap || swipeState.queue.length === 0);
      }

      function handleActiveGoalPhaseSync(goal, prevPhase, prevEvolving) {
        if (!goal || goal !== goalsByName.get(activeGoalName)) return;
        updateVoteCards();
        if (!isSwipeViewActive(goal)) return;
        const expectedGoalKey = `${goal.name}:${goal.generation}`;
        if (typeof syncSwipeQueue === "function" && swipeState.goalKey !== expectedGoalKey) {
          syncSwipeQueue(goal, true);
        }
        const unlockedVoting = prevPhase === "simulating" && goal.phase === "voting";
        const phaseChanged = prevPhase !== goal.phase || prevEvolving !== Boolean(goal.evolving);
        const hasWaitCard = Boolean(swipeDeckWrapEl && swipeDeckWrapEl.querySelector(".focus-wait-card"));
        const wantWaitCard = shouldShowFocusWaitCard(goal);
        if (unlockedVoting || (focusMode && (phaseChanged || hasWaitCard !== wantWaitCard))) {
          renderSwipeDeck(goal, unlockedVoting || (focusMode && hasWaitCard && !wantWaitCard));
          if (focusMode && unlockedVoting) {
            showFocusGenToast(`Gen ${goal.generation} verified \u2014 voting open!`);
          }
        } else if (phaseChanged && !focusMode) {
          updateSwipeHudAndDock(goal);
          if (!swipeState.dragging) hydrateSwipeDeckCards(goal);
        }
      }

      function renderSwipeDeck(goal, forceRebuild = false, rewindFromDir = 0) {
        if (!swipeDeckWrapEl || !goal || !isSwipeViewActive(goal)) return;
        stopSwipeLiveAnim();
        setSwipeAmbient(0, 0);
        setSwipeDockArmed(0);

        if (goal.genomes_loaded === false) {
          swipeDeckWrapEl.innerHTML =
            '<div class="swipe-skeleton-card" aria-hidden="true">' +
              '<div class="skel-thumb"></div>' +
              '<div class="swipe-skeleton-body">' +
                '<span class="skel-bar" style="--skel-w: 58%; --skel-h: 12px;"></span>' +
                '<span class="skel-bar" style="--skel-w: 36%; --skel-h: 9px;"></span>' +
              '</div>' +
            '</div>';
          updateSwipeHudAndDock(goal);
          return;
        }

        syncSwipeQueue(goal, forceRebuild);

        // Focus / MTurk mode automated states: Target Complete, Phase 1 Simulating, Evolving, or Round Cap / Done auto-wait
        if (focusMode) {
          const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
          const myActiveVotes = countMyActiveVotes(goal);
          const atVoteCap = myActiveVotes >= maxVotesPerUser;
          const simLocked = Boolean(goal.sim_phase_enabled && goal.phase === "simulating");
          const targetDone = focusTargetVotes > 0 && !focusTargetDismissed && focusSessionVotes >= focusTargetVotes;

          if (targetDone) {
            const code = computeFocusCompletionCode(focusSessionVotes);
            if (!focusCompleteNotified) {
              focusCompleteNotified = true;
              try {
                if (window.parent && window.parent !== window) {
                  window.parent.postMessage({
                    type: "det_focus_complete",
                    room: roomName,
                    goal: goal.name,
                    username: savedUsername,
                    votes: focusSessionVotes,
                    code,
                  }, "*");
                }
              } catch {}
            }
            const card = document.createElement("div");
            card.className = "focus-complete-card";
            card.innerHTML =
              '<div class="swipe-empty-icon" aria-hidden="true">' +
                '<svg width="24" height="24" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8.5 6.4 11.8 13.2 4.5" /></svg>' +
              '</div>' +
              '<h3>Session target complete</h3>' +
              `<p class="focus-wait-sub">Thank you! You rated ${focusSessionVotes} individuals in this session.</p>` +
              '<div class="focus-code-box">' +
                '<span class="focus-code-label">Completion code</span>' +
                `<code class="focus-code-val">${code}</code>` +
              '</div>';
            const acts = document.createElement("div");
            acts.className = "swipe-empty-actions";
            const copyCodeBtn = document.createElement("button");
            copyCodeBtn.type = "button";
            copyCodeBtn.textContent = "Copy code";
            copyCodeBtn.addEventListener("click", async () => {
              try {
                await navigator.clipboard.writeText(code);
                copyCodeBtn.textContent = "Copied!";
                setTimeout(() => { copyCodeBtn.textContent = "Copy code"; }, 1400);
              } catch {}
            });
            const contBtn = document.createElement("button");
            contBtn.type = "button";
            contBtn.className = "ghost";
            contBtn.textContent = "Keep rating";
            contBtn.addEventListener("click", () => {
              focusTargetDismissed = true;
              renderSwipeDeck(goal, true);
            });
            acts.appendChild(copyCodeBtn);
            acts.appendChild(contBtn);
            card.appendChild(acts);
            swipeDeckWrapEl.replaceChildren(card);
            updateSwipeHudAndDock(goal);
            syncFocusBar(goal);
            return;
          }

          if (goal.evolving || goal.phase === "evolving" || simLocked || atVoteCap || swipeState.queue.length === 0) {
            if (focusAutoSwitch && (atVoteCap || swipeState.queue.length === 0) && !goal.evolving) {
              const nextGoalName = goalOrder.find((gn) => {
                if (gn === goal.name) return false;
                const cand = goalsByName.get(gn);
                if (!cand || cand.evolving || (cand.sim_phase_enabled && cand.phase === "simulating")) return false;
                if (cand.genomes_loaded === false) return true;
                const cap = cand.max_votes_per_user || initialMaxVotes || 5;
                if (countMyActiveVotes(cand) >= cap) return false;
                return cand.genomes.some((_, i) => !isIndividualHidden(cand, i) && !hasMyVote(cand, i));
              });
              if (nextGoalName) {
                activeGoalName = nextGoalName;
                showFocusGenToast(`Switched to ${nextGoalName}`);
                requestGoalSelection(nextGoalName, false);
                activeGoalRenderToken += 1;
                renderActiveGoal(true);
                return;
              }
            }

            const shardedWait = simLocked && isGoalSharded(goal);
            const title = goal.evolving || goal.phase === "evolving"
              ? `Breeding Generation ${Number(goal.generation || 0) + 1}...`
              : simLocked
                ? `Simulating Generation ${Number(goal.generation || 0)}...`
                : atVoteCap
                  ? `Round complete (${myActiveVotes}/${maxVotesPerUser})`
                  : `All caught up for Gen ${Number(goal.generation || 0)}`;
            const sub = shardedWait
              ? "Large population is sharded across peers. Tap below to help simulate shards in your browser, or wait for peers to finish."
              : simLocked
                ? "Running browser simulations in the background. The next card will appear automatically once verified."
                : "Stay on this screen \u2014 the next generation will load automatically as soon as the round advances.";
            const waitCard = document.createElement("div");
            waitCard.className = "focus-wait-card";
            waitCard.innerHTML =
              '<div class="focus-wait-spinner" aria-hidden="true"></div>' +
              `<h3>${title}</h3>` +
              `<div id="focus-wait-status" class="focus-wait-status">${roundTimerEl ? roundTimerEl.textContent : "Waiting for next generation..."}</div>` +
              '<div class="focus-wait-track" aria-hidden="true"><div id="focus-wait-fill" class="focus-wait-fill"></div></div>' +
              `<p class="focus-wait-sub">${sub}</p>`;
            if (shardedWait) {
              const shardActions = document.createElement("div");
              shardActions.className = "swipe-empty-actions";
              const simShardBtn = document.createElement("button");
              simShardBtn.type = "button";
              simShardBtn.textContent = crowdAutoSimActive ? "Auto-sim running..." : "Auto-sim shards";
              simShardBtn.disabled = crowdAutoSimActive;
              simShardBtn.addEventListener("click", () => {
                if (!crowdAutoSimActive) {
                  crowdAutoSimActive = true;
                  simShardBtn.textContent = "Auto-sim running...";
                  simShardBtn.disabled = true;
                  updateCrowdShardBanner(goal);
                  runCrowdAutoSimLoop();
                }
              });
              shardActions.appendChild(simShardBtn);
              waitCard.appendChild(shardActions);
            }
            const outgoing = Array.from(swipeDeckWrapEl.querySelectorAll(".swipe-card.is-outgoing"));
            const f = document.createDocumentFragment();
            f.appendChild(waitCard);
            outgoing.forEach((el) => f.appendChild(el));
            swipeDeckWrapEl.replaceChildren(f);
            updateSwipeHudAndDock(goal);
            renderRoundStatus();
            return;
          }
        }

        // Preserve any currently flying outgoing card so rapid swipes animate cleanly
        const goalGenKey = `${goal.name}:${goal.generation}`;
        const visible = swipeState.queue.slice(0, 3);
        const canPromoteInPlace = !forceRebuild && rewindFromDir === 0 && visible.length > 0;
        if (canPromoteInPlace) {
          const existingByIdx = new Map();
          const staleNodes = [];
          for (const child of Array.from(swipeDeckWrapEl.children)) {
            if (child.classList.contains("is-outgoing")) continue;
            if (
              child.classList.contains("swipe-card") &&
              child.dataset.goalGen === goalGenKey &&
              child.dataset.idx !== undefined
            ) {
              const cIdx = Number(child.dataset.idx);
              if (visible.includes(cIdx)) {
                existingByIdx.set(cIdx, child);
                continue;
              }
            }
            staleNodes.push(child);
          }
          if (existingByIdx.size > 0) {
            staleNodes.forEach((n) => n.remove());
            const isCtrl = isControlGoal(goal);
            const taskId = goalTaskId(goal);
            const envParams = goal.env_params || null;
            const maxSteps = getTaskSpec(taskId).max_steps || CARTPOLE_MAX_STEPS;
            // Insert any newly entering bottom cards before existing cards, and promote kept cards in place
            // so CSS transitions depth 1->0 without detaching or re-painting the canvas.
            for (let d = visible.length - 1; d >= 0; d--) {
              const idx = visible[d];
              let cardEl = existingByIdx.get(idx);
              if (cardEl) {
                cardEl.dataset.depth = String(d);
                cardEl.style.transform = "";
                cardEl.style.opacity = "";
                cardEl.style.transition = "";
                if (d === 0) {
                  if (!cardEl._detSwipeBound) {
                    bindSwipeTopCardDrag(cardEl, goal, idx);
                    cardEl._detSwipeBound = true;
                  }
                  if (isCtrl && taskId !== "external") {
                    const cvs = cardEl.querySelector("canvas");
                    if (cvs && goal.genomes[idx]) {
                      startSwipeLiveAnim(goal.genomes[idx], cvs, maxSteps, taskId, envParams);
                    }
                  }
                }
              } else {
                cardEl = buildSwipeCardElement(goal, idx, d);
                swipeDeckWrapEl.insertBefore(cardEl, swipeDeckWrapEl.firstChild);
              }
            }
            updateSwipeHudAndDock(goal);
            renderIndividualsPanel(goal);
            hydrateSwipeDeckCards(goal);
            return;
          }
        }

        const outgoingEls = Array.from(swipeDeckWrapEl.querySelectorAll(".swipe-card.is-outgoing"));
        const frag = document.createDocumentFragment();

        if (swipeState.queue.length === 0) {
          let myUps = 0;
          let myDowns = 0;
          for (let i = 0; i < goal.genomes.length; i++) {
            const mv = getMyVote(goal, i);
            if (mv === 1) myUps += 1;
            else if (mv === -1) myDowns += 1;
          }
          const emptyEl = document.createElement("div");
          emptyEl.className = "swipe-empty";
          emptyEl.innerHTML =
            '<div class="swipe-empty-icon" aria-hidden="true">' +
              '<svg width="22" height="22" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 8.5 6.4 11.8 13.2 4.5" /></svg>' +
            '</div>' +
            '<h3>Deck complete</h3>' +
            `<p>You voted on ${myUps + myDowns} individual${myUps + myDowns === 1 ? "" : "s"} this round (${myUps} liked, ${myDowns} disliked).</p>`;

          const actions = document.createElement("div");
          actions.className = "swipe-empty-actions";

          const reviewBtn = document.createElement("button");
          reviewBtn.type = "button";
          reviewBtn.textContent = "Review all again";
          reviewBtn.addEventListener("click", () => {
            if (gridFilter === "unvoted") {
              gridFilter = "all";
              tabAllBtn.classList.add("active");
              tabUnvotedBtn.classList.remove("active");
            }
            syncSwipeQueue(goal, true, true);
            renderSwipeDeck(goal, false);
          });

          const gridBtn = document.createElement("button");
          gridBtn.type = "button";
          gridBtn.className = "ghost";
          gridBtn.textContent = "Back to Grid";
          gridBtn.addEventListener("click", () => setViewMode("grid"));

          actions.appendChild(reviewBtn);
          actions.appendChild(gridBtn);
          emptyEl.appendChild(actions);
          frag.appendChild(emptyEl);
        } else {
          const visible = swipeState.queue.slice(0, 3);
          for (let d = visible.length - 1; d >= 0; d--) {
            const cardEl = buildSwipeCardElement(goal, visible[d], d);
            if (d === 0 && rewindFromDir !== 0) {
              cardEl.style.transition = "none";
              cardEl.style.transform = `translate3d(${rewindFromDir * 240}px, 14px, 0) rotate(${rewindFromDir * 14}deg)`;
              cardEl.style.opacity = "0";
              requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                  if (!cardEl.isConnected) return;
                  cardEl.style.transition = "";
                  cardEl.style.transform = "";
                  cardEl.style.opacity = "";
                });
              });
            }
            frag.appendChild(cardEl);
          }
        }

        outgoingEls.forEach((el) => frag.appendChild(el));
        swipeDeckWrapEl.replaceChildren(frag);
        updateSwipeHudAndDock(goal);
        renderIndividualsPanel(goal);
        hydrateSwipeDeckCards(goal);
      }

      function commitSwipeDeckDecision(dir, dragInfo = null) {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isSwipeViewActive(goal) || swipeState.queue.length === 0) return false;
        const idx = swipeState.queue[0];
        const res = setExplicitVote(goal, idx, dir);
        if (!res.ok) return false;

        swipeState.history.push({ idx, prevVote: res.prev, dir, skipped: false });
        swipeState.queue.shift();
        if (focusMode && res.prev === 0 && dir !== 0) {
          focusSessionVotes += 1;
          syncFocusBar(goal);
        }
        announceSwipeStatus(`${dir > 0 ? "Liked" : "Disliked"} candidate #${idx + 1}`);

        const cardEl = (dragInfo && dragInfo.cardEl)
          || swipeDeckWrapEl.querySelector('.swipe-card[data-depth="0"]:not(.is-outgoing)');
        if (cardEl && cardEl.isConnected) {
          const w = Math.max(260, (dragInfo && dragInfo.baseWidth) || cardEl.offsetWidth || 360);
          const stamp = cardEl.querySelector(dir > 0 ? ".swipe-stamp.is-like" : ".swipe-stamp.is-nope");
          const other = cardEl.querySelector(dir > 0 ? ".swipe-stamp.is-nope" : ".swipe-stamp.is-like");
          if (stamp) {
            stamp.style.opacity = "1";
            stamp.style.transform = `rotate(${dir > 0 ? -12 : 12}deg) scale(1.06)`;
          }
          if (other) other.style.opacity = "0";
          cardEl.classList.remove("is-dragging", "is-spring");
          cardEl.classList.toggle("is-like-border", dir > 0);
          cardEl.classList.toggle("is-nope-border", dir < 0);
          cardEl.classList.add("is-outgoing");
          const startY = dragInfo ? Number(dragInfo.dy || 0) : 0;
          const vyBoost = dragInfo && typeof dragInfo.vy === "number" ? Math.max(-140, Math.min(140, dragInfo.vy * 180)) : 26;
          const exitX = dir * (w + 200);
          const exitY = startY + vyBoost;
          requestAnimationFrame(() => {
            if (!cardEl.isConnected) return;
            cardEl.style.transform = `translate3d(${exitX.toFixed(0)}px, ${exitY.toFixed(0)}px, 0) rotate(${dir * 22}deg)`;
            cardEl.style.opacity = "0";
          });
          setTimeout(() => {
            if (cardEl.isConnected) cardEl.remove();
          }, 290);
        }

        renderSwipeDeck(goal, false);
        return true;
      }

      function skipSwipeDeckCard() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isSwipeViewActive(goal) || swipeState.queue.length <= 1) return;
        const idx = swipeState.queue.shift();
        swipeState.queue.push(idx);
        swipeState.history.push({ idx, prevVote: null, dir: 0, skipped: true });
        announceSwipeStatus(`Skipped candidate #${idx + 1}`);
        renderSwipeDeck(goal, false);
      }

      function undoSwipeDeckDecision() {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isSwipeViewActive(goal) || swipeState.history.length === 0) return;
        const last = swipeState.history.pop();
        if (!last.skipped && typeof last.prevVote === "number") {
          setExplicitVote(goal, last.idx, last.prevVote);
          if (focusMode && last.prevVote === 0 && focusSessionVotes > 0) {
            focusSessionVotes -= 1;
            syncFocusBar(goal);
          }
        }
        swipeState.queue = [last.idx, ...swipeState.queue.filter((i) => i !== last.idx)];
        announceSwipeStatus(`Undid candidate #${last.idx + 1}`);
        renderSwipeDeck(goal, false, last.dir || 0);
      }

      if (swipeUpBtn) swipeUpBtn.addEventListener("click", () => commitSwipeDeckDecision(1));
      if (swipeDownBtn) swipeDownBtn.addEventListener("click", () => commitSwipeDeckDecision(-1));
      if (swipeSkipBtn) swipeSkipBtn.addEventListener("click", () => skipSwipeDeckCard());
      if (swipeUndoBtn) swipeUndoBtn.addEventListener("click", () => undoSwipeDeckDecision());
      if (swipeInspectBtn) {
        swipeInspectBtn.addEventListener("click", () => {
          const goal = goalsByName.get(activeGoalName);
          if (goal && isSwipeViewActive(goal) && swipeState.queue.length > 0) {
            openFullscreen(swipeState.queue[0]);
          }
        });
      }

      const dlToast = document.getElementById("dl-toast");
      const dlToastLabel = document.getElementById("dl-toast-label");
      const dlToastCmd = document.getElementById("dl-toast-cmd");
      const dlToastCopy = document.getElementById("dl-toast-copy");
      const dlToastClose = document.getElementById("dl-toast-close");

      dlToastClose.addEventListener("click", () => {
        dlToast.hidden = true;
      });

      dlToastCopy.addEventListener("click", async () => {
        if (!dlToastCmd.textContent) return;
        await navigator.clipboard.writeText(dlToastCmd.textContent);
        dlToastCopy.textContent = "Copied";
        setTimeout(() => { dlToastCopy.textContent = "Copy"; }, 1400);
      });

      const RECENT_DOWNLOADS_KEY = "det_recent_downloads_v1";
      const MAX_RECENT_DOWNLOADS = 8;

      function loadRecentDownloads() {
        try {
          const raw = sessionStorage.getItem(RECENT_DOWNLOADS_KEY);
          if (!raw) return [];
          const parsed = JSON.parse(raw);
          return Array.isArray(parsed) ? parsed.filter((x) => x && x.label && x.genome) : [];
        } catch (_) {
          return [];
        }
      }

      let recentDownloads = loadRecentDownloads();

      function rememberDownloadedStrain(stem, goalName, generation, idx, genome, taskId = "image") {
        const fp = genomeFingerprint(genome);
        recentDownloads = [
          {
            label: stem,
            fp,
            goal: goalName,
            task: taskId || "image",
            generation,
            index: idx,
            genome,
          },
          ...recentDownloads.filter((item) => item.fp !== fp && item.label !== stem),
        ].slice(0, MAX_RECENT_DOWNLOADS);
        try {
          sessionStorage.setItem(RECENT_DOWNLOADS_KEY, JSON.stringify(recentDownloads));
        } catch (_) {}
        renderRecentDownloads();
      }

      function triggerBlobDownload(blob, filename) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      }

      async function copyIndividualLink(indUuid, triggerEl = null) {
        const url = individualPermalinkUrl(indUuid);
        if (!url) return;
        try {
          await navigator.clipboard.writeText(url);
        } catch (_) {}
        if (dlToast && dlToastLabel && dlToastCmd) {
          ensureDeferredUiStyles();
          dlToastLabel.textContent = `Individual #${indUuid}:`;
          dlToastCmd.textContent = url;
          dlToastCopy.textContent = "Copied";
          dlToast.hidden = false;
        }
        if (triggerEl) {
          const orig = triggerEl.textContent;
          triggerEl.classList.add("copied");
          if (triggerEl.dataset.copyLabel) triggerEl.textContent = "Copied!";
          setTimeout(() => {
            triggerEl.classList.remove("copied");
            if (triggerEl.dataset.copyLabel) triggerEl.textContent = orig;
          }, 1200);
        }
      }

      const genomeHydrateInFlight = new Map();
      const pendingWsGenomeHydrations = new Map();

      async function ensureGenomeObjectHydrated(genomeObj, goalToMerge = null) {
        if (!genomeObj || typeof genomeObj !== "object") return null;
        if (hasGenomePayload(genomeObj)) return genomeObj;
        const indUuid = getIndividualUuid(genomeObj);
        if (!indUuid) return genomeObj;
        const inflightKey = `${roomName}:${indUuid}`;
        if (genomeHydrateInFlight.has(inflightKey)) {
          return genomeHydrateInFlight.get(inflightKey);
        }
        const p = (async () => {
          try {
            let res = await fetch(`${basePath}/api/rooms/${encodeURIComponent(roomName)}/individuals/${encodeURIComponent(indUuid)}/`);
            if (!res.ok) {
              res = await fetch(`${basePath}/api/individuals/${encodeURIComponent(indUuid)}/`);
            }
            const data = await res.json().catch(() => ({}));
            if (res.ok && data.ok && data.genome && typeof data.genome === "object") {
              Object.assign(genomeObj, data.genome);
              if (goalToMerge) {
                mergeLiveLineage(goalToMerge);
                DetClientAssets.syncGoalSnapshot(goalToMerge);
              }
              return genomeObj;
            }
          } catch (_) {}
          return genomeObj;
        })().finally(() => {
          genomeHydrateInFlight.delete(inflightKey);
        });
        genomeHydrateInFlight.set(inflightKey, p);
        return p;
      }

      async function ensureFullGenomeHydrated(goal, idx) {
        if (!goal || !Array.isArray(goal.genomes) || idx < 0 || idx >= goal.genomes.length) return null;
        if (hasGenomePayload(goal.genomes[idx])) return goal.genomes[idx];
        await ensureGoalGenomesHydrated(goal, [idx]);
        if (hasGenomePayload(goal.genomes[idx])) return goal.genomes[idx];
        return ensureGenomeObjectHydrated(goal.genomes[idx], goal);
      }

      async function ensureGoalGenomesHydrated(goal, indices = null, chunkSize = 16, timeoutMs = 4000) {
        if (!goal || !Array.isArray(goal.genomes) || goal.genomes.length === 0) return [];
        const targetIdxs = Array.isArray(indices) && indices.length
          ? indices.filter((i) => i >= 0 && i < goal.genomes.length && !hasGenomePayload(goal.genomes[i]))
          : goal.genomes.map((g, i) => (!hasGenomePayload(g) ? i : -1)).filter((i) => i >= 0);
        if (!targetIdxs.length) return goal.genomes;

        if (socket && socket.readyState === WebSocket.OPEN) {
          for (let off = 0; off < targetIdxs.length; off += chunkSize) {
            const chunk = targetIdxs.slice(off, off + chunkSize);
            const wsKey = `${goal.name}:${goal.generation}:${chunk.join(",")}`;
            if (pendingWsGenomeHydrations.has(wsKey)) {
              await pendingWsGenomeHydrations.get(wsKey).promise;
              continue;
            }
            let resolveFn;
            const promise = new Promise((resolve) => { resolveFn = resolve; });
            const timer = setTimeout(() => {
              pendingWsGenomeHydrations.delete(wsKey);
              resolveFn(false);
            }, timeoutMs);
            pendingWsGenomeHydrations.set(wsKey, {
              goal: goal.name,
              generation: goal.generation,
              indices: chunk,
              promise,
              resolve: (ok) => {
                clearTimeout(timer);
                pendingWsGenomeHydrations.delete(wsKey);
                resolveFn(ok);
              },
            });
            try {
              socket.send(JSON.stringify({
                type: "hydrate_genomes",
                goal: goal.name,
                island_id: getGoalIslandId(goal),
                generation: goal.generation,
                indices: chunk,
              }));
              await promise;
            } catch {
              clearTimeout(timer);
              pendingWsGenomeHydrations.delete(wsKey);
            }
          }
        }

        const stillMissing = targetIdxs.filter((i) => !hasGenomePayload(goal.genomes[i]));
        if (stillMissing.length > 0) {
          await Promise.all(stillMissing.map((i) => ensureGenomeObjectHydrated(goal.genomes[i], goal)));
        }
        DetClientAssets.syncGoalSnapshot(goal);
        return goal.genomes;
      }

      async function focusOrOpenIndividualByUuid(rawUuid, openModal = true) {
        const clean = String(rawUuid || "").trim().toLowerCase().replace(/^#/, "");
        if (!SHORT_UUID_RE.test(clean)) return false;
        const searchOrder = [];
        if (activeGoalName && goalsByName.has(activeGoalName)) {
          searchOrder.push(goalsByName.get(activeGoalName));
        }
        for (const g of goalsByName.values()) {
          if (!searchOrder.includes(g)) searchOrder.push(g);
        }
        for (const g of searchOrder) {
          if (Array.isArray(g.genomes)) {
            const liveIdx = g.genomes.findIndex((ind) => getIndividualUuid(ind) === clean);
            if (liveIdx >= 0) {
              if (g.name !== activeGoalName) activateGoalTab(g.name);
              focusCardInGrid(liveIdx, openModal);
              return true;
            }
          }
          if (Array.isArray(g.lineage)) {
            const node = g.lineage.find((n) => getIndividualUuid(n) === clean);
            if (node) {
              if (g.name !== activeGoalName) activateGoalTab(g.name);
              if (openModal) openFullscreenNode(g, node);
              return true;
            }
          }
        }
        try {
          let res = await fetch(`${basePath}/api/rooms/${encodeURIComponent(roomName)}/individuals/${encodeURIComponent(clean)}/`);
          if (!res.ok) {
            res = await fetch(`${basePath}/api/individuals/${encodeURIComponent(clean)}/`);
          }
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.ok || !data.genome) return false;
          if (data.room && data.room !== roomName && data.permalink) {
            window.location.assign(data.permalink);
            return true;
          }
          const targetGoal = data.goal ? goalsByName.get(data.goal) : null;
          if (targetGoal && targetGoal.name !== activeGoalName) {
            activateGoalTab(targetGoal.name);
          }
          if (targetGoal && data.is_live && typeof data.index === "number" && targetGoal.genomes && targetGoal.genomes[data.index]) {
            Object.assign(targetGoal.genomes[data.index], data.genome);
            focusCardInGrid(data.index, openModal);
            return true;
          }
          if (openModal) {
            const pseudoGoal = targetGoal || {
              name: data.goal || "Archive",
              task: data.task || "image",
              env_params: data.env_params || null,
            };
            openFullscreenNode(pseudoGoal, data.genome);
          }
          return true;
        } catch (_) {
          return false;
        }
      }

      async function downloadExportedPolicy(goal, idx, format) {
        let genome = goal.genomes && goal.genomes[idx];
        if (!genome) return;
        if (!hasGenomePayload(genome)) {
          genome = await ensureFullGenomeHydrated(goal, idx);
        }
        if (!genome || !hasGenomePayload(genome)) return;
        const isWeightsOnly = format === "pt";
        const endpoint = isWeightsOnly ? "export/weights" : "export/bundle";
        const ext = isWeightsOnly ? "pt" : "zip";
        const taskId = goalTaskId(goal);
        const res = await fetch(`${basePath}/${endpoint}/`, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": csrfToken,
          },
          body: JSON.stringify({
            goal: goal.name,
            task: taskId,
            env_params: goal.env_params || null,
            generation: goal.generation,
            index: idx,
            genome,
          }),
        });
        if (!res.ok) return;
        const disp = res.headers.get("Content-Disposition") || "";
        const match = /filename="([^"]+)"/.exec(disp);
        const filename = match ? match[1] : `policy_g${goal.generation}_${idx}.${ext}`;
        const stem = filename.replace(/\.(zip|pt)$/i, "");
        triggerBlobDownload(await res.blob(), filename);

        rememberDownloadedStrain(stem, goal.name, goal.generation, idx, genome, taskId);

        ensureDeferredUiStyles();
        dlToastLabel.textContent = `${filename}:`;
        dlToastCmd.textContent = isWeightsOnly
          ? `Re-upload ${filename} in "New room -> Reseed petri dish" to resume`
          : `unzip ${filename} && cd ${stem} && uv run run.py`;
        dlToastCopy.textContent = "Copy";
        dlToast.hidden = false;
      }

      function downloadPolicy(goal, idx) {
        return downloadExportedPolicy(goal, idx, "zip");
      }

      function stopCardHoverAnim() {
        if (!activeHoverAnim) return;
        cancelAnimationFrame(activeHoverAnim.raf);
        const { genome, canvas, taskId, env_params: envParams } = activeHoverAnim;
        activeHoverAnim = null;
        if (canvas && canvas.isConnected && genome) {
          canvas.width = CONTROL_CARD_SIZE;
          canvas.height = CONTROL_CARD_SIZE;
          const activeGoal = goalsByName.get(activeGoalName);
          const crowdFallback = activeGoal && goalTaskId(activeGoal) === taskId
            ? getCrowdTrustEntry(activeGoal.name, activeGoal.generation, genome)
            : null;
          const entry = getCachedControlEntry(taskId || "cartpole", genome, envParams) || crowdFallback;
          const renderer = isSceneTask(taskId || "cartpole")
            ? getSceneTaskRenderer(taskId, envParams)
            : getTaskRenderer(taskId || "cartpole");
          renderer.renderCard(genome, canvas, entry);
        }
      }

      function startCardHoverAnim(genome, canvas, maxSteps = 500, taskId = "cartpole", envParams = null) {
        stopCardHoverAnim();
        const spec = getTaskSpec(taskId);
        const dt = spec.dt || 0.02;
        const startPerf = performance.now();
        const sceneKey = resolveSceneKey(taskId, envParams);
        const stateObj = { raf: 0, genome, canvas, taskId, env_params: envParams, rollout: null };
        activeHoverAnim = stateObj;

        const sceneTask = isSceneTask(taskId);
        if (sceneTask) ensureSceneVisualResources(taskId, envParams).catch(() => {});
        else if (taskId === "halfcheetah") ensureCheetahRenderer().catch(() => {});
        else if (taskId === "lunarlander") ensureLunarRenderer().catch(() => {});
        else if (taskId === "snake") ensureSnakeRenderer().catch(() => {});
        const activeGoal = goalsByName.get(activeGoalName);
        const crowdFallback = activeGoal && goalTaskId(activeGoal) === taskId
          ? getCrowdTrustEntry(activeGoal.name, activeGoal.generation, genome)
          : null;
        const cached = getCachedControlEntry(taskId, genome, envParams) || crowdFallback;
        if (cached && cached.primary_rollout) {
          stateObj.rollout = cached.primary_rollout;
          stateObj.summary = cached.summary || null;
        } else {
          const baseSeeds = goalEvalSeeds(taskId, activeGoal) || spec.eval_seeds || [0];
          const seed = effectiveSeedsForGenome(taskId, baseSeeds, genome, envParams, true)[0] ?? 0;
          ensureGenomeObjectHydrated(genome, activeGoal)
            .then((hydrated) => {
              if (!hydrated || !hasGenomePayload(hydrated) || activeHoverAnim !== stateObj) return null;
              return fetchTaskRollout(taskId, hydrated, seed, maxSteps, null, false, false, envParams);
            })
            .then((ro) => {
              if (activeHoverAnim === stateObj && canvas.isConnected && ro) {
                stateObj.rollout = ro;
              }
            })
            .catch(() => {});
        }

        let lastFrameIdx = -1;
        function tick(now) {
          if (activeHoverAnim !== stateObj || !canvas.isConnected) return;
          if (document.hidden) {
            stateObj.raf = requestAnimationFrame(tick);
            return;
          }
          const ro = stateObj.rollout;
          if (!ro) {
            stateObj.raf = requestAnimationFrame(tick);
            return;
          }
          if (sceneTask && Array.isArray(ro.body_poses) && ro.body_poses.length > 0 && window.DetMujocoGL) {
            const pack = sceneVisualPackCache.get(sceneKey);
            if (pack) {
              const frameDt = dt * Math.max(1, Number(ro.pose_stride || 1));
              const elapsedFrames = Math.max(0, Math.floor(((now - startPerf) / 1000) / frameDt));
              const frameIdx = elapsedFrames % ro.body_poses.length;
              if (frameIdx !== lastFrameIdx) {
                lastFrameIdx = frameIdx;
                window.DetMujocoGL.renderSceneCardLiveFrame(
                  canvas,
                  pack,
                  ro,
                  frameIdx,
                  maxSteps,
                  stateObj.summary || null
                );
              }
            }
          } else if (taskId === "lunarlander" && ro.frames && ro.frames.length > 0 && window.DetLunarRenderer) {
            const elapsedSteps = Math.max(0, Math.floor(((now - startPerf) / 1000) / dt));
            const frameIdx = elapsedSteps % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetLunarRenderer.renderLunarLiveFrame(canvas, ro, frameIdx, maxSteps);
            }
          } else if (taskId === "snake" && ro.frames && ro.frames.length > 0 && window.DetSnakeRenderer) {
            const elapsedSteps = Math.max(0, Math.floor(((now - startPerf) / 1000) / dt));
            const frameIdx = elapsedSteps % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetSnakeRenderer.renderSnakeLiveFrame(canvas, ro, frameIdx, ro.max_steps || maxSteps);
            }
          } else if (taskId === "halfcheetah" && ro.frames && ro.frames.length > 0 && window.DetCheetahRenderer) {
            const elapsedSteps = Math.max(0, Math.floor(((now - startPerf) / 1000) / dt));
            const frameIdx = elapsedSteps % ro.frames.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              window.DetCheetahRenderer.renderCheetahLiveFrame(canvas, ro.frames, frameIdx, maxSteps);
            }
          } else if (ro.states && ro.states.length > 0) {
            const elapsedSteps = Math.max(0, Math.floor(((now - startPerf) / 1000) / dt));
            const frameIdx = elapsedSteps % ro.states.length;
            if (frameIdx !== lastFrameIdx) {
              lastFrameIdx = frameIdx;
              const frame = ro.states[frameIdx];
              if (frame) {
                const force = ro.forces && ro.forces.length > 0
                  ? ro.forces[Math.min(frameIdx, ro.forces.length - 1)]
                  : 0;
                renderCartpoleLiveFrame(canvas, frame, force, frameIdx, maxSteps);
              }
            }
          }
          stateObj.raf = requestAnimationFrame(tick);
        }
        stateObj.raf = requestAnimationFrame(tick);
      }

      function formatStepBadge(meanSteps, maxSteps) {
        const val = Number.isInteger(meanSteps) ? String(meanSteps) : meanSteps.toFixed(1).replace(/\.0$/, "");
        return `${val}/${maxSteps}`;
      }

      function applySummaryToCardBadge(simBadge, summary, taskId, maxSteps, spec, trust = null) {
        if (!simBadge) return;
        if (!summary) {
          simBadge.className = "sim-badge";
          simBadge.textContent = taskId === "external" ? "pending" : "evaluating...";
          simBadge.title = taskId === "external" ? "Awaiting external worker evaluation" : "Evaluating policy...";
          return;
        }
        const trustStatus = trust && trust.status ? trust.status : "";
        const trustCls = trustStatus === "verified"
          ? " is-crowd-verified"
          : (trustStatus === "disputed" ? " is-crowd-disputed" : "");
        simBadge.className = "sim-badge" + (summary.tier ? ` ${summary.tier}` : "") + trustCls;
        const baseText = summary.badge_text || (taskId === "cartpole" ? formatStepBadge(summary.mean_steps || 0, maxSteps) : String(summary.primary_display || "ready"));
        const trustMark = trustStatus === "verified" ? " \u2713" : (trustStatus === "disputed" ? " ?" : "");
        simBadge.textContent = `${baseText}${trustMark}`;
        const baseTitle = summary.secondary_text ? `${spec.label}: ${summary.primary_display || baseText} (${summary.secondary_text})` : (summary.primary_display || baseText);
        if (trustStatus === "verified") {
          const attCount = trust.attestations || 1;
          const q = trust.quorum || crowdConfig.quorum || 2;
          simBadge.title = `${baseTitle} \u00b7 Verified by crowd (${attCount}/${q})`;
        } else if (trustStatus === "disputed") {
          simBadge.title = `${baseTitle} \u00b7 Crowd disagreement — awaiting tie-break quorum`;
        } else {
          simBadge.title = baseTitle;
        }
      }

      function shuffleIntList(arr) {
        const out = arr.slice();
        for (let i = out.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          const tmp = out[i];
          out[i] = out[j];
          out[j] = tmp;
        }
        return out;
      }

      function syncCrowdBadgesInDom(goal) {
        if (!goal || goal.name !== activeGoalName) return;
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const maxSteps = spec.max_steps || CARTPOLE_MAX_STEPS;
        if (!spec.crowd_contribute) return;
        updateCrowdTrustPill(goal, spec);
        updateCrowdShardBanner(goal);
        renderRoundStatus();
        const renderer = getTaskRenderer(goal);
        const sharded = isGoalSharded(goal);
        const cards = Array.from(genomeGridEl.querySelectorAll(".genome-card[data-idx]"));
        const cardRefsForSort = [];
        const summariesByIdx = {};
        cards.forEach((card) => {
          const idx = Number(card.dataset.idx);
          const g = goal.genomes[idx];
          if (!g) return;
          const badge = card.querySelector(".sim-badge");
          if (!badge) return;
          const localEnt = getCachedControlEntry(taskId, g, envParams);
          const crowdEnt = getCrowdTrustEntry(goal.name, goal.generation, g);
          const eff = localEnt || crowdEnt;
          summariesByIdx[idx] = eff ? eff.summary : null;
          cardRefsForSort.push({ idx, card });
          if (!eff && badge.dataset.queued === "1" && !sharded) return;
          delete badge.dataset.queued;
          if (!eff && sharded) {
            badge.className = "sim-badge is-pending-shard";
            badge.textContent = "pending shard";
            badge.title = "Large population sharded — run crowd_worker.py or click 'Simulate 1 shard'";
          } else {
            applySummaryToCardBadge(badge, eff ? eff.summary : null, taskId, maxSteps, spec, crowdEnt ? crowdEnt.trust : null);
          }
          if (!localEnt && crowdEnt && crowdEnt.primary_rollout) {
            const cvs = card.querySelector("canvas");
            if (cvs && card.dataset.peerRendered !== "1") {
              card.dataset.peerRendered = "1";
              renderer.renderCard(g, cvs, crowdEnt);
            }
          }
          syncCardLoadingState(card, taskId, eff, envParams, sharded && !eff);
        });
        if (sharded && controlSortMode === "steps") {
          if (hasWindowedSliceChanged(goal, cardRefsForSort)) {
            if (!windowedResortTimer) {
              windowedResortTimer = setTimeout(() => {
                windowedResortTimer = null;
                if (goalsByName.get(activeGoalName) === goal && !activeHoverAnim) renderActiveGoal(true);
              }, 140);
            }
          } else if (cardRefsForSort.length > 1) {
            sortControlCardRefs(cardRefsForSort, summariesByIdx);
            applyCardFilter(false);
          }
        }
        renderIndividualsPanel(goal);
        if (isSwipeViewActive(goal) && !swipeState.dragging) {
          hydrateSwipeDeckCards(goal);
        }
      }

      function getControlLineageEntry(taskId, node, envParams = null) {
        if (!node) return null;
        const tKey = evalTaskCacheKey(taskId, envParams);
        return getCachedControlEntry(taskId, node, envParams) || lineageThumbCache.get(`${tKey}:${genomeFingerprint(node)}`) || null;
      }

      function refreshControlLineageNodes(goal) {
        if (!goal || goal.name !== activeGoalName || !lineageColumnsEl) return;
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        if (!isWasmSimTask(taskId)) return;
        const spec = getTaskSpec(taskId);
        const renderer = getTaskRenderer(goal);
        lineageColumnsEl.querySelectorAll(".lineage-node[data-fp]").forEach((el) => {
          const node = el._detNode;
          const cvs = el._detCanvas;
          if (!node || !cvs) return;
          const ent = getControlLineageEntry(taskId, node, envParams);
          if (!ent || !ent.summary || el.dataset.thumbDone === "1") return;
          el.dataset.thumbDone = "1";
          renderer.renderLineageNode(node, cvs);
          if (ent.summary.primary_display && !el.title.includes(ent.summary.primary_display)) {
            const opLabel = el.dataset.opTitle || spec.label;
            const uTag = getIndividualUuid(node) ? ` · #${getIndividualUuid(node)}` : "";
            const parents = Array.isArray(node.parents) && node.parents.length
              ? ` · parents: ${node.parents.map((p) => `#${p}`).join(", ")}`
              : "";
            el.title = `#${node.id}${uTag} · Gen ${node.gen} · ${opLabel} · ${ent.summary.primary_display}${parents}`;
          }
        });
      }

      let gridCardObserver = null;
      let lineageThumbObserver = null;

      function clearGridCardObserver() {
        if (gridCardObserver) {
          gridCardObserver.disconnect();
          gridCardObserver = null;
        }
      }

      function clearLineageThumbObserver() {
        if (lineageThumbObserver) {
          lineageThumbObserver.disconnect();
          lineageThumbObserver = null;
        }
      }

      const CROWD_REPLAY_MAX_FRAMES = 24;

      function buildCompactCrowdReplay(entry) {
        if (!entry || !entry.primary_rollout) return null;
        const ro = entry.primary_rollout;
        if (!Array.isArray(ro.body_poses) || !ro.body_poses.length) return null;
        const origLen = ro.body_poses.length;
        let sampledPoses = ro.body_poses;
        let effStride = ro.pose_stride || 1;
        if (origLen > CROWD_REPLAY_MAX_FRAMES) {
          sampledPoses = [];
          for (let k = 0; k < CROWD_REPLAY_MAX_FRAMES; k++) {
            const idx = Math.round((k * (origLen - 1)) / (CROWD_REPLAY_MAX_FRAMES - 1));
            sampledPoses.push(ro.body_poses[idx]);
          }
          effStride = Math.max(1, Math.round(effStride * ((origLen - 1) / (CROWD_REPLAY_MAX_FRAMES - 1))));
        }
        const compactPoses = sampledPoses.map((row) =>
          Array.isArray(row) ? row.map((v) => Math.round(Number(v) * 1000) / 1000) : row
        );
        const rawVx = Array.isArray(ro.vx_trace) ? ro.vx_trace : [];
        let compactVx = rawVx;
        if (rawVx.length > 48) {
          compactVx = [];
          for (let k = 0; k < 48; k++) {
            compactVx.push(Math.round(Number(rawVx[Math.round((k * (rawVx.length - 1)) / 47)]) * 1000) / 1000);
          }
        }
        return {
          body_poses: compactPoses,
          pose_stride: effStride,
          vx_trace: compactVx,
        };
      }

      let crowdHydrateToken = 0;
      let crowdHydrateInFlight = false;
      let simPhasePollTimer = 0;

      function clearSimPhasePollTimer() {
        if (simPhasePollTimer) {
          clearTimeout(simPhasePollTimer);
          simPhasePollTimer = 0;
        }
      }

      async function hydrateCrowdControlGoal(goalSnap, cardRefs, renderer, maxSteps, spec, renderTokenSnap, retryAttempt = 0) {
        const hydrateToken = ++crowdHydrateToken;
        crowdHydrateInFlight = true;
        clearSimPhasePollTimer();
        try {
        const taskId = goalTaskId(goalSnap);
        const envParams = goalSnap.env_params || null;
        const evalSeeds = goalEvalSeeds(taskId, goalSnap) || spec.eval_seeds || [0, 1];
        const tKey = evalTaskCacheKey(taskId, envParams, evalSeeds);
        const crowdEnabled = Boolean(spec.crowd_contribute && crowdConfig.enabled);
        const sharded = isGoalSharded(goalSnap);
        const sceneTask = isSceneTask(taskId);
        const hasDomCards = Array.isArray(cardRefs) && cardRefs.length > 0;
        const evalRefs = hasDomCards
          ? cardRefs
          : (Array.isArray(goalSnap.genomes)
            ? goalSnap.genomes.map((genome, idx) => ({ idx, genome, card: null, canvas: null, simBadge: null }))
            : []);
        const isStale = () => (
          hydrateToken !== crowdHydrateToken ||
          renderTokenSnap !== activeGoalRenderToken ||
          goalsByName.get(activeGoalName) !== goalSnap
        );
        clearGridCardObserver();

        // Stage A: Lightweight SHA + IndexedDB + Crowd Room Evals ONLY (zero WASM / physics / baseModel downloads!)
        const windowed = isWindowedGrid(goalSnap);
        const shaTargets = (windowed && hasDomCards) ? cardRefs.map((r) => r.genome) : goalSnap.genomes;
        const recentFetch = goalSnap._lastCrowdFetchGen === goalSnap.generation
          && (performance.now() - Number(goalSnap._lastCrowdFetchPerf || 0)) < 800;
        await Promise.all([
          crowdEnabled ? Promise.all(shaTargets.map(ensureGenomeSha256)) : Promise.resolve(),
          sharded ? Promise.resolve() : hydrateControlEvalsFromDb(tKey, shaTargets, evalSeeds, simResultCache),
          (crowdEnabled && !recentFetch) ? fetchCrowdRoomEvals(goalSnap) : Promise.resolve([]),
        ]);
        if (isStale()) return;

        const scopePfx = islandScopePrefix(goalSnap.name, goalSnap.generation, getGoalIslandId(goalSnap));
        const pendingCrowdPosts = [];
        const maybeQueueCrowdPost = (genome, localEnt, crowdEnt) => {
          const summary = localEnt && localEnt.summary;
          if (!summary || !crowdEnabled || crowdContributorState.quarantined) return;
          const sha = getKnownGenomeSha(genome);
          if (!sha) return;
          const subKey = `${scopePfx}${sha}`;
          if (crowdSubmittedKeys.has(subKey)) return;
          const isVerified = Boolean(crowdEnt && crowdEnt.trust && crowdEnt.trust.status === "verified");
          const rate = Number(crowdConfig.spot_check_rate ?? 0.15);
          if (!isVerified || Math.random() < rate) {
            crowdSubmittedKeys.add(subKey);
            const item = { hash: sha, uuid: getIndividualUuid(genome) || undefined, summary };
            if (Array.isArray(localEnt.traj_sample) && localEnt.traj_sample.length) {
              item.traj_sample = localEnt.traj_sample;
            }
            const replay = buildCompactCrowdReplay(localEnt);
            if (replay) item.replay = replay;
            pendingCrowdPosts.push({ item, subKey });
          }
        };

        evalRefs.forEach((r) => {
          const localEnt = getCachedControlEntry(taskId, r.genome, envParams, evalSeeds);
          const crowdEnt = crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome) : null;
          const eff = localEnt || crowdEnt;
          if (eff && (!sceneTask || hasSceneReplayPoses(eff))) {
            if (r.simBadge) {
              delete r.simBadge.dataset.queued;
              applySummaryToCardBadge(r.simBadge, eff.summary, taskId, maxSteps, spec, crowdEnt ? crowdEnt.trust : null);
            }
            if (r.canvas) renderer.renderCard(r.genome, r.canvas, eff);
          } else if (r.simBadge) {
            if (sharded) {
              delete r.simBadge.dataset.queued;
              r.simBadge.className = "sim-badge is-pending-shard";
              r.simBadge.textContent = "pending shard";
              r.simBadge.title = "Large population sharded — run crowd_worker.py or click 'Simulate 1 shard'";
            } else {
              r.simBadge.dataset.queued = "1";
              r.simBadge.textContent = "evaluating...";
              r.simBadge.title = "Evaluating policy locally...";
            }
          }
          if (r.card) syncCardLoadingState(r.card, taskId, eff, envParams, sharded && !eff);
          if (localEnt) {
            maybeQueueCrowdPost(r.genome, localEnt, crowdEnt);
          }
        });
        updateCrowdTrustPill(goalSnap, spec);
        updateCrowdShardBanner(goalSnap);
        renderRoundStatus();
        renderIndividualsPanel(goalSnap);
        refreshControlLineageNodes(goalSnap);

        const refreshMountedSwipeCardsForIndices = (indices) => {
          if (hasDomCards || !isSwipeViewActive(goalSnap) || swipeState.dragging || !swipeDeckWrapEl) return;
          const idxSet = new Set(indices);
          const visible = swipeState.queue.slice(0, 3);
          visible.forEach((vIdx, depth) => {
            if (!idxSet.has(vIdx)) return;
            const g = goalSnap.genomes[vIdx];
            const cardEl = swipeDeckWrapEl.querySelector(`.swipe-card:not(.is-outgoing)[data-idx="${vIdx}"]`);
            const cvs = cardEl && cardEl.querySelector("canvas");
            if (!g || !cardEl || !cvs) return;
            const ent = getCachedControlEntry(taskId, g, envParams, evalSeeds)
              || (crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, g) : null);
            if (!ent) return;
            renderSwipeCardCanvas(goalSnap, g, cvs, ent, depth === 0);
            const metricPill = cardEl.querySelector(".swipe-metric-pill");
            if (metricPill && ent.summary) {
              metricPill.textContent = ent.summary.badge_text || ent.summary.primary_display || "ready";
              metricPill.className = "swipe-pill swipe-metric-pill" + (
                ent.summary.tier === "solved" ? " is-metric-solved" : ent.summary.tier === "mid" ? " is-metric-mid" : " is-muted"
              );
            }
            const subEl = cardEl.querySelector(".swipe-card-sub");
            if (subEl && ent.summary && ent.summary.secondary_text) {
              subEl.textContent = `${ent.summary.primary_display || ""} \u00b7 ${ent.summary.secondary_text}`;
            }
            if (depth === 0 && ent.primary_rollout) {
              startSwipeLiveAnim(g, cvs, maxSteps, taskId, envParams);
            }
          });
        };

        const sortAndFinalize = () => {
          if (isStale()) return;
          if (hasDomCards) {
            if (hasWindowedSliceChanged(goalSnap, cardRefs) && !activeHoverAnim) {
              renderActiveGoal(true);
              return;
            }
            const summariesByIdx = {};
            cardRefs.forEach((r) => {
              const ent = getCachedControlEntry(taskId, r.genome, envParams, evalSeeds)
                || (crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome) : null);
              summariesByIdx[r.idx] = ent ? ent.summary : null;
            });
            if (controlSortMode === "steps") {
              sortControlCardRefs(cardRefs, summariesByIdx);
              applyCardFilter(false);
            }
          }
          renderRoundStatus();
          renderIndividualsPanel(goalSnap);
          if (!hasDomCards && isSwipeViewActive(goalSnap) && !swipeState.dragging && swipeDeckWrapEl && swipeDeckWrapEl.querySelector(".swipe-card")) {
            hydrateSwipeDeckCards(goalSnap);
          }
          if (fullscreenIdx !== null || fullscreenNode !== null) renderFullscreen();
        };

        let crowdPostChain = Promise.resolve();
        let hadPostFailure = false;
        const flushCrowdPostsAsync = () => {
          if (!crowdEnabled || !pendingCrowdPosts.length) return;
          const entries = pendingCrowdPosts.splice(0, pendingCrowdPosts.length);
          const batch = entries.map((e) => e.item);
          crowdPostChain = crowdPostChain.then(async () => {
            if (isStale()) {
              for (const e of entries) crowdSubmittedKeys.delete(e.subKey);
              return;
            }
            const ack = await postCrowdRoomResults(goalSnap, batch);
            if (!ack) {
              hadPostFailure = true;
              for (const e of entries) crowdSubmittedKeys.delete(e.subKey);
              return;
            }
            if (!ack.quarantined && Array.isArray(ack.items)) {
              const ackHashes = new Set(ack.items.map((it) => it && it.hash).filter(Boolean));
              for (const e of entries) {
                if (!ackHashes.has(e.item.hash)) {
                  hadPostFailure = true;
                  crowdSubmittedKeys.delete(e.subKey);
                }
              }
            }
            if (!isStale()) syncCrowdBadgesInDom(goalSnap);
          }).catch(() => {
            hadPostFailure = true;
            for (const e of entries) crowdSubmittedKeys.delete(e.subKey);
          });
        };

        const scheduleSimPhaseWatch = () => {
          if (isStale() || !crowdEnabled || !goalSnap.sim_phase_enabled || goalSnap.phase !== "simulating" || sharded) return;
          if (hadPostFailure) {
            const delayMs = Math.min(8000, 1500 * (retryAttempt + 1));
            simPhasePollTimer = setTimeout(() => {
              simPhasePollTimer = 0;
              if (isStale() || goalSnap.phase !== "simulating") return;
              hydrateCrowdControlGoal(goalSnap, cardRefs, renderer, maxSteps, spec, renderTokenSnap, retryAttempt + 1).catch(() => {});
            }, delayMs);
            return;
          }
          // Poll crowd evals while awaiting multi-peer quorum or server phase reconciliation,
          // and auto-heal if any candidates are missing on the server (e.g. after a dropped post/reconnect).
          const pollOnce = async () => {
            simPhasePollTimer = 0;
            if (isStale() || goalSnap.phase !== "simulating") return;
            await fetchCrowdRoomEvals(goalSnap);
            if (isStale() || goalSnap.phase !== "simulating") return;
            syncCrowdBadgesInDom(goalSnap);
            if (!crowdContributorState.quarantined && Array.isArray(evalRefs) && evalRefs.length > 0) {
              let missingFromServer = false;
              for (const r of evalRefs) {
                const ce = getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome);
                if (!ce || !ce.summary) {
                  const sha = getKnownGenomeSha(r.genome);
                  if (sha) crowdSubmittedKeys.delete(`${scopePfx}${sha}`);
                  missingFromServer = true;
                }
              }
              if (missingFromServer) {
                hydrateCrowdControlGoal(goalSnap, cardRefs, renderer, maxSteps, spec, renderTokenSnap, retryAttempt + 1).catch(() => {});
                return;
              }
            }
            simPhasePollTimer = setTimeout(pollOnce, 2500);
          };
          simPhasePollTimer = setTimeout(pollOnce, 2500);
        };

        if (sharded) {
          sortAndFinalize();
          flushCrowdPostsAsync();
          await crowdPostChain;
          return;
        }

        // Stage B: Determine whether any candidate actually needs local WASM simulation.
        // Never cold-boot 15MB+ WASM/physics/adapters solely to random spot-check already-verified candidates!
        const wasmAlreadyWarm = DetClientAssets.isLoaded("wasm", "mujocoWasm");
        const missingRefs = evalRefs.filter((r) => {
          if (!hasGenomePayload(r.genome) && !getIndividualUuid(r.genome) && r.genome.kind !== "populora") return false;
          const cachedLocal = getCachedControlEntry(taskId, r.genome, envParams, evalSeeds);
          if (cachedLocal && (!sceneTask || hasSceneReplayPoses(cachedLocal))) return false;
          const ce = crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome) : null;
          if (ce && ce.trust && ce.trust.status === "verified" && (!sceneTask || hasSceneReplayPoses(ce)) && ce.primary_rollout) {
            if (!wasmAlreadyWarm) return false;
            const rate = Number(crowdConfig.spot_check_rate ?? 0.15);
            return Math.random() < rate;
          }
          return true;
        });
        if (!missingRefs.length) {
          sortAndFinalize();
          flushCrowdPostsAsync();
          await crowdPostChain;
          scheduleSimPhaseWatch();
          return;
        }

        // Stage C: Hydrate deferred genome weights/adapters ONLY for candidates requiring simulation.
        const unhydratedIdxs = missingRefs
          .filter((r) => !hasGenomePayload(r.genome))
          .map((r) => r.idx);
        if (unhydratedIdxs.length > 0) {
          await ensureGoalGenomesHydrated(goalSnap, unhydratedIdxs);
          if (isStale()) return;
        }

        const runnableRefs = missingRefs.filter((r) => hasGenomePayload(r.genome));
        if (runnableRefs.length < missingRefs.length) {
          hadPostFailure = true;
        }
        if (!runnableRefs.length) {
          missingRefs.forEach((r) => {
            if (r.simBadge) {
              delete r.simBadge.dataset.queued;
              r.simBadge.textContent = "hydration failed";
              r.simBadge.title = "Could not load policy weights from server — reload to retry";
            }
            if (r.card) r.card.classList.remove("is-awaiting-eval");
          });
          hadPostFailure = true;
          sortAndFinalize();
          flushCrowdPostsAsync();
          await crowdPostChain;
          scheduleSimPhaseWatch();
          return;
        }

        // Prioritize cards currently in or near the viewport (or front of Swipe deck) first, then immediately
        // evaluate any remaining candidates so sorting and Phase 1 crowd consensus complete promptly.
        const viewH = window.innerHeight || document.documentElement.clientHeight || 900;
        const swipeFrontSet = (!hasDomCards && Array.isArray(swipeState.queue))
          ? new Set(swipeState.queue.slice(0, 5))
          : null;
        const nearViewport = [];
        const offViewport = [];
        for (const r of runnableRefs) {
          if (r.card && r.card.isConnected) {
            const rect = r.card.getBoundingClientRect();
            if (rect.bottom >= -180 && rect.top <= viewH + 180) nearViewport.push(r);
            else offViewport.push(r);
          } else if (swipeFrontSet && swipeFrontSet.has(r.idx)) {
            nearViewport.push(r);
          } else {
            offViewport.push(r);
          }
        }
        const orderGroup = (group) => {
          const unverified = [];
          const verified = [];
          for (const r of group) {
            const ce = crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome) : null;
            if (ce && ce.trust && ce.trust.status === "verified") verified.push(r);
            else unverified.push(r);
          }
          return ((crowdConfig.shard_shuffle !== false) ? shuffleIntList(unverified) : unverified).concat(verified);
        };
        const ordered = orderGroup(nearViewport).concat(orderGroup(offViewport));

        const CHUNK = sceneTask ? 8 : 12;
        for (let offset = 0; offset < ordered.length; offset += CHUNK) {
          if (isStale()) return;
          const chunk = ordered.slice(offset, offset + CHUNK);
          chunk.forEach((r) => {
            if (r.simBadge) {
              delete r.simBadge.dataset.queued;
              if (!crowdEnabled || !getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome)) {
                r.simBadge.textContent = "evaluating...";
              }
            }
          });
          let chunkEntries = [];
          let chunkErr = null;
          try {
            chunkEntries = await evaluateControlGenomes(
              taskId,
              chunk.map((r) => r.genome),
              evalSeeds,
              envParams,
              { respectSharedSeed: true }
            );
          } catch (err) {
            chunkErr = err;
            hadPostFailure = true;
            console.error(`WASM evaluation failed for ${taskId}:`, err);
          }
          if (isStale()) return;
          chunk.forEach((r, ci) => {
            const ent = chunkEntries[ci];
            const crowdEnt = crowdEnabled ? getCrowdTrustEntry(goalSnap.name, goalSnap.generation, r.genome) : null;
            const eff = ent || crowdEnt;
            if (eff) {
              if (r.simBadge) {
                applySummaryToCardBadge(r.simBadge, eff.summary, taskId, maxSteps, spec, crowdEnt ? crowdEnt.trust : null);
              }
              if (r.canvas) renderer.renderCard(r.genome, r.canvas, eff);
            } else if (chunkErr && r.simBadge) {
              r.simBadge.className = "sim-badge";
              r.simBadge.textContent = "sim failed";
              r.simBadge.title = (chunkErr && chunkErr.message) ? String(chunkErr.message) : "WASM simulation failed";
              if (r.card) r.card.classList.remove("is-awaiting-eval");
              return;
            } else if (!eff) {
              hadPostFailure = true;
            }
            if (r.card) syncCardLoadingState(r.card, taskId, eff, envParams);
            if (ent) {
              maybeQueueCrowdPost(r.genome, ent, crowdEnt);
            }
          });
          refreshMountedSwipeCardsForIndices(chunk.map((r) => r.idx));
          // Flush each chunk's attestations promptly so live peer progress updates in real time!
          flushCrowdPostsAsync();
          renderRoundStatus();
          refreshControlLineageNodes(goalSnap);
          if (offset + CHUNK < ordered.length) {
            await new Promise((resolve) => setTimeout(resolve, 0));
          }
        }

        if (!isStale()) {
          sortAndFinalize();
          flushCrowdPostsAsync();
          await crowdPostChain;
          scheduleSimPhaseWatch();
        }
        } finally {
          if (hydrateToken === crowdHydrateToken) crowdHydrateInFlight = false;
        }
      }

      function sortControlCardRefs(cardRefs, summariesByIdx) {
        const ordered = cardRefs.slice().sort((a, b) =>
          compareControlSummaries(summariesByIdx[a.idx], summariesByIdx[b.idx], a.idx, b.idx)
        );
        const frag = document.createDocumentFragment();
        ordered.forEach((r) => frag.appendChild(r.card));
        genomeGridEl.replaceChildren(frag);
      }

      function renderActiveGoal(rerenderCanvases) {
        clearGridCardObserver();
        const goal = goalsByName.get(activeGoalName);
        if (!goal || addingExtraGoal) {
          stopCardHoverAnim();
          stopSwipeLiveAnim();
          syncViewModeUI(null);
          if (gridPageBarEl) gridPageBarEl.hidden = true;
          syncSimModeUI("image");
          renderArchipelagoUI(null);
          updateWorkerBanner(null);
          updateCrowdShardBanner(null);
          renderIndividualsPanel(null);
          if (!goal && lineagePanelEl) lineagePanelEl.hidden = true;
          if (isPrivateRoom) {
            ensureDeferredUiStyles();
            evoWorkspaceEl.hidden = true;
            privateEmptyStateEl.hidden = false;
            if (emptyCancelBtn) emptyCancelBtn.hidden = !(addingExtraGoal && goal);
            if (
              emptyGoalInput &&
              document.activeElement !== emptyGoalInput &&
              !(window.matchMedia && window.matchMedia("(pointer: coarse)").matches)
            ) {
              emptyGoalInput.focus();
            }
          } else if (!goal) {
            evoWorkspaceEl.hidden = false;
            activeGoalTitle.textContent = "No goals yet";
            activeGoalGen.textContent = "waiting for a goal";
            roundVoteText.textContent = "No active round";
            userVoteBudgetEl.textContent = "Your votes: 0 / 0";
            roundTimerEl.textContent = "Waiting for a goal";
            roundTimerEl.className = "round-timer waiting";
            roundProgressEl.style.width = "0%";
            tabAllCountEl.textContent = "0";
            tabUnvotedCountEl.textContent = "0";
            genomeGridEl.replaceChildren();
          }
          return;
        }
        if (emptyCancelBtn) emptyCancelBtn.hidden = true;
        privateEmptyStateEl.hidden = true;
        evoWorkspaceEl.hidden = false;

        const isCtrl = isControlGoal(goal);
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const maxSteps = spec.max_steps || CARTPOLE_MAX_STEPS;
        const popSize = typeof goal.population_size === "number" ? goal.population_size : goal.genomes.length;
        const sigma = typeof goal.mutation_sigma === "number" ? goal.mutation_sigma.toFixed(2) : "0.35";
        const elitePct = typeof goal.elite_frac === "number" ? Math.round(goal.elite_frac * 100) : Math.round(initialEliteFrac * 100);
        const crossPct = typeof goal.crossover_rate === "number" ? Math.round(goal.crossover_rate * 100) : Math.round(initialCrossoverRate * 100);
        activeGoalTitle.textContent = goal.name;
        const mvLimit = goal.max_votes_per_user || initialMaxVotes || 5;
        const resolvedGoalEnv = resolveTaskVariantParams(taskId, envParams);
        const baseTaskLabel = String(resolvedGoalEnv.short_label || spec.short_label || spec.label.split(" ")[0]);
        const omitTaskPrefix = !isCtrl || isGoalNameMatchingTask(goal.name, taskId, spec, resolvedGoalEnv);
        const taskPrefix = omitTaskPrefix ? "" : `${baseTaskLabel} \u00b7 `;
        const broodSizeMeta = Number(goal.brood_size || 1);
        const broodSuffix = broodSizeMeta > 1 ? ` \u00b7 brood \u00d7${broodSizeMeta}` : "";
        let seedSuffix = "";
        if (taskId === "snake") {
          const gSeeds = snakeEvalSeedsForGen(goal.generation);
          seedSuffix = snakeSharedSeedEnabled(envParams)
            ? ` \u00b7 seeds ${gSeeds[0]}\u2013${gSeeds[gSeeds.length - 1]} (shared)`
            : ` \u00b7 per-indiv seeds (+${gSeeds[0]})`;
        }
        activeGoalGen.textContent = `${taskPrefix}gen ${goal.generation} \u00b7 pop ${popSize} \u00b7 cap ${mvLimit}v \u00b7 \u03c3 ${sigma} \u00b7 elite ${elitePct}% \u00b7 cross ${crossPct}%${broodSuffix}${seedSuffix}`;
        renderArchipelagoUI(goal);
        const migrantLegendEl = document.getElementById("lineage-legend-migrant");
        if (migrantLegendEl) {
          const hasMigrantNodes = getGoalNumIslands(goal) > 1
            || (Array.isArray(goal.lineage) && goal.lineage.some((n) => n && n.op === "migrant"))
            || (Array.isArray(goal.genomes) && goal.genomes.some((n) => n && n.op === "migrant"));
          migrantLegendEl.hidden = !hasMigrantNodes;
        }

        const inBroodPhase = isBroodPhaseGoal(goal);
        genomeGridEl.classList.toggle("is-brood-grid", inBroodPhase);
        syncViewModeUI(goal);

        syncSimModeUI(taskId);
        updateWorkerBanner(goal);
        updateCrowdShardBanner(goal);

        if (sortTabsEl) {
          sortTabsEl.hidden = !isCtrl || inBroodPhase;
          if (sortStepsBtn) {
            sortStepsBtn.textContent = `${spec.sort_label || "Steps"} \u2193`;
            sortStepsBtn.classList.toggle("active", controlSortMode === "steps");
          }
          if (sortSlotBtn) sortSlotBtn.classList.toggle("active", controlSortMode === "slot");
        }

        if (inBroodPhase) {
          if (gridPageBarEl) gridPageBarEl.hidden = true;
          if (populationReady && panelLoadingSheenEl) panelLoadingSheenEl.hidden = true;
          if (rerenderCanvases) {
            stopCardHoverAnim();
            const renderer = getTaskRenderer(goal);
            const frag = document.createDocumentFragment();
            const broodCandRefs = [];
            goal.brood.groups.forEach((grp, bi) => {
              const groupEl = document.createElement("div");
              groupEl.className = "brood-group";
              groupEl.dataset.broodIdx = String(bi);

              const head = document.createElement("div");
              head.className = "brood-group-head";
              const titleWrap = document.createElement("span");
              titleWrap.className = "brood-group-title";
              const titleTxt = document.createElement("span");
              titleTxt.textContent = `Brood #${bi + 1}`;
              titleWrap.appendChild(titleTxt);
              const opTag = document.createElement("span");
              opTag.className = "brood-op-tag";
              opTag.textContent = grp.op || "crossover";
              titleWrap.appendChild(opTag);
              if (Array.isArray(grp.parents) && grp.parents.length) {
                const pSpan = document.createElement("span");
                pSpan.style.fontWeight = "400";
                pSpan.style.color = "var(--dim)";
                pSpan.textContent = grp.parents.map((pid) => `#${pid}`).join(" \u00d7 ");
                titleWrap.appendChild(pSpan);
              }
              head.appendChild(titleWrap);
              const statusPill = document.createElement("span");
              statusPill.className = "brood-status-pill";
              statusPill.textContent = "pick 1";
              head.appendChild(statusPill);
              groupEl.appendChild(head);

              const siblingsWrap = document.createElement("div");
              const cands = Array.isArray(grp.candidates) ? grp.candidates : [];
              siblingsWrap.className = "brood-siblings" + (cands.length > 2 ? " is-multi" : "");

              cands.forEach((candGenome, ci) => {
                const candEl = document.createElement("div");
                candEl.className = "brood-cand";
                candEl.dataset.candIdx = String(ci);

                const mediaWrap = document.createElement("div");
                mediaWrap.className = "card-media";
                const letter = String.fromCharCode(65 + ci);
                const slotBadge = document.createElement("span");
                slotBadge.className = "sim-slot-badge";
                slotBadge.textContent = letter;
                mediaWrap.appendChild(slotBadge);

                let simBadge = null;
                let entry = null;
                if (isCtrl) {
                  entry = taskId === "external"
                    ? getExternalEvalEntry(goal.name, goal.generation, candGenome)
                    : getCachedControlEntry(taskId, candGenome, envParams);
                  simBadge = document.createElement("span");
                  applySummaryToCardBadge(simBadge, entry ? entry.summary : null, taskId, maxSteps, spec);
                  mediaWrap.appendChild(simBadge);
                  if (taskId !== "external") {
                    const playPill = document.createElement("span");
                    playPill.className = "sim-play-pill";
                    playPill.textContent = "\u25b6 live";
                    mediaWrap.appendChild(playPill);
                  }
                }

                const canvas = document.createElement("canvas");
                canvas.width = isCtrl ? CONTROL_CARD_SIZE : CANVAS_SIZE;
                canvas.height = isCtrl ? CONTROL_CARD_SIZE : CANVAS_SIZE;
                canvas.style.cursor = "zoom-in";
                canvas.title = isCtrl
                  ? "Hover for live rollout \u00b7 tap to inspect full screen"
                  : "Tap to inspect full screen & CPPN network";
                renderer.renderCard(candGenome, canvas, entry);
                canvas.addEventListener("click", () => {
                  const previewNode = Object.assign({ gen: goal.generation + 1 }, candGenome);
                  openFullscreenNode(goal, previewNode);
                });
                if (isCtrl && taskId !== "external") {
                  candEl.addEventListener("mouseenter", () => startCardHoverAnim(candGenome, canvas, maxSteps, taskId, envParams));
                  candEl.addEventListener("mouseleave", () => stopCardHoverAnim());
                }
                mediaWrap.appendChild(canvas);
                candEl.appendChild(mediaWrap);

                const pickBtn = document.createElement("button");
                pickBtn.type = "button";
                pickBtn.className = "brood-pick-btn";
                pickBtn.innerHTML = `<span class="pick-lbl">Select ${letter}</span><span class="cnt">0</span>`;
                pickBtn.addEventListener("click", () => sendBroodVote(goal, bi, ci));
                candEl.appendChild(pickBtn);

                siblingsWrap.appendChild(candEl);
                broodCandRefs.push({ genome: candGenome, canvas, simBadge, entry });
              });

              groupEl.appendChild(siblingsWrap);
              frag.appendChild(groupEl);
            });
            genomeGridEl.replaceChildren(frag);
            lastJumpIdx = -1;
            applyCardFilter(true);
            renderLineageTree(goal);
            renderIndividualsPanel(goal);

            const renderTokenSnap = activeGoalRenderToken;
            const goalSnap = goal;
            if (isCtrl && taskId !== "external") {
              const missingRefs = broodCandRefs.filter((r) => !r.entry || !r.entry.primary_rollout);
              if (missingRefs.length > 0) {
                const prep = taskId === "lunarlander"
                  ? ensureLunarRenderer().catch(() => {})
                  : (taskId === "snake"
                    ? ensureSnakeRenderer().catch(() => {})
                    : (taskId === "halfcheetah" ? ensureCheetahRenderer().catch(() => {}) : Promise.resolve()));
                prep.then(() => evaluateControlGenomes(taskId, missingRefs.map((r) => r.genome), null, envParams))
                  .then((entries) => {
                    if (renderTokenSnap !== activeGoalRenderToken || goalsByName.get(activeGoalName) !== goalSnap) return;
                    missingRefs.forEach((r, idx) => {
                      const ent = entries && entries[idx];
                      if (!ent) return;
                      applySummaryToCardBadge(r.simBadge, ent.summary, taskId, maxSteps, spec);
                      renderer.renderCard(r.genome, r.canvas, ent);
                    });
                  })
                  .catch(() => {});
              }
            }
          }
          updateBroodCards();
          return;
        }

        if (goal.genomes_loaded === false) {
          stopCardHoverAnim();
          if (gridPageBarEl) gridPageBarEl.hidden = true;
          if (panelLoadingSheenEl) panelLoadingSheenEl.hidden = false;
          genomeGridEl.replaceChildren(buildSkeletonGridFragment(popSize || spec.default_pop_size || 8, isCtrl));
          if (isSwipeViewActive(goal)) renderSwipeDeck(goal, false);
          renderLineageSkeleton(goal);
          renderIndividualsPanel(null);
          tabAllCountEl.textContent = String(popSize || 0);
          tabUnvotedCountEl.textContent = String(popSize || 0);
          if (nextUnvotedBtn) nextUnvotedBtn.disabled = true;
          renderRoundStatus();
          roundTimerEl.textContent = "Loading tab population...";
          return;
        }
        if (populationReady && panelLoadingSheenEl) {
          panelLoadingSheenEl.hidden = true;
        }

        const swipeActiveNow = isSwipeViewActive(goal);
        if (rerenderCanvases && swipeActiveNow) {
          // Skip building all 30-60 hidden #genome-grid DOM nodes & canvases while in Swipe mode!
          stopCardHoverAnim();
          if (gridPageBarEl) gridPageBarEl.hidden = true;
          genomeGridEl._detStale = true;
          genomeGridEl.replaceChildren();
          renderLineageTree(goal);
          renderIndividualsPanel(goal);
          if (isCtrl && taskId !== "external" && ((spec.crowd_contribute && crowdConfig.enabled) || (goal.sim_phase_enabled && goal.phase === "simulating"))) {
            const renderTokenSnap = activeGoalRenderToken;
            hydrateCrowdControlGoal(goal, [], getTaskRenderer(goal), maxSteps, spec, renderTokenSnap).catch((err) => {
              console.error("Swipe/Focus control goal hydration failed:", err);
            });
          }
        } else if (rerenderCanvases || (genomeGridEl._detStale && !swipeActiveNow)) {
          genomeGridEl._detStale = false;
          stopCardHoverAnim();
          const cardFrag = document.createDocumentFragment();
          const sharded = isGoalSharded(goal);
          const windowed = isWindowedGrid(goal);
          const evalEntries = isCtrl
            ? goal.genomes.map((g) => {
                if (taskId === "external") {
                  return getExternalEvalEntry(goal.name, goal.generation, g);
                }
                const localEnt = getCachedControlEntry(taskId, g, envParams);
                if (localEnt) return localEnt;
                return spec.crowd_contribute ? getCrowdTrustEntry(goal.name, goal.generation, g) : null;
              })
            : null;
          let visibleIndices;
          if (windowed) {
            const { ordered: filteredOrdered, curPage, totalPages, startPos, endPos, slice } = getGoalPageSlice(goal);
            const totalFiltered = filteredOrdered.length;
            visibleIndices = slice;
            if (gridPageBarEl) {
              gridPageBarEl.hidden = isSwipeViewActive(goal);
              if (gridPageSummaryEl) {
                gridPageSummaryEl.textContent = totalFiltered > 0
                  ? `Showing ${startPos + 1}\u2013${endPos} of ${totalFiltered}${totalFiltered < goal.genomes.length ? ` (${goal.genomes.length} total)` : ""}`
                  : `0 matching (${goal.genomes.length} total)`;
              }
              if (gridPageLabelEl) gridPageLabelEl.textContent = `Page ${curPage + 1} / ${totalPages}`;
              if (gridPagePrevBtn) gridPagePrevBtn.disabled = curPage <= 0;
              if (gridPageNextBtn) gridPageNextBtn.disabled = curPage >= totalPages - 1;
            }
          } else {
            if (gridPageBarEl) gridPageBarEl.hidden = true;
            visibleIndices = goal.genomes.map((_, i) => i);
            if (isCtrl && controlSortMode === "steps" && evalEntries) {
              visibleIndices.sort((a, b) =>
                compareControlSummaries(evalEntries[a]?.summary, evalEntries[b]?.summary, a, b)
              );
            }
          }

          const renderer = getTaskRenderer(goal);
          const cardRefs = [];
          const hasAllEval = isCtrl && evalEntries && visibleIndices.every((idx) => Boolean(evalEntries[idx]));

          visibleIndices.forEach((idx) => {
            const genome = goal.genomes[idx];
            const indUuid = getIndividualUuid(genome);
            const entry = evalEntries ? evalEntries[idx] : null;
            const summary = entry ? entry.summary : null;
            const card = document.createElement("div");
            card.className = "genome-card" + (genome.op === "seed" ? " is-seed" : "");
            card.dataset.idx = String(idx);
            if (indUuid) card.dataset.uuid = indUuid;

            const mediaWrap = document.createElement("div");
            mediaWrap.className = "card-media";

            if (genome.op === "seed") {
              const seedBadge = document.createElement("span");
              seedBadge.className = "seed-badge";
              seedBadge.textContent = "seed";
              seedBadge.title = "Seeded from uploaded weights";
              mediaWrap.appendChild(seedBadge);
            }

            let simBadge = null;
            if (isCtrl) {
              const slotBadge = document.createElement("span");
              slotBadge.className = "sim-slot-badge";
              slotBadge.textContent = `#${idx + 1}`;
              mediaWrap.appendChild(slotBadge);

              simBadge = document.createElement("span");
              const crowdTrust = (taskId !== "external" && spec.crowd_contribute)
                ? getCrowdTrustEntry(goal.name, goal.generation, genome)
                : null;
              if (!summary && sharded) {
                simBadge.className = "sim-badge is-pending-shard";
                simBadge.textContent = "pending shard";
                simBadge.title = "Large population sharded — run crowd_worker.py or click 'Simulate 1 shard'";
              } else {
                applySummaryToCardBadge(simBadge, summary, taskId, maxSteps, spec, crowdTrust ? crowdTrust.trust : null);
              }
              mediaWrap.appendChild(simBadge);

              if (taskId !== "external") {
                const playPill = document.createElement("span");
                playPill.className = "sim-play-pill";
                playPill.textContent = (!summary && sharded) ? "\u25b6 preview" : "\u25b6 live";
                mediaWrap.appendChild(playPill);
              }
            }

            const canvas = document.createElement("canvas");
            canvas.width = isCtrl ? CONTROL_CARD_SIZE : CANVAS_SIZE;
            canvas.height = isCtrl ? CONTROL_CARD_SIZE : CANVAS_SIZE;
            canvas.style.cursor = "zoom-in";
            canvas.title = isCtrl
              ? (taskId === "external" ? "Swipe right to like \u00b7 left to dislike \u00b7 click for network & telemetry" : "Swipe right to like \u00b7 left to dislike \u00b7 hover for live rollout \u00b7 click to inspect")
              : "Swipe right to like \u00b7 left to dislike \u00b7 click for full screen & CPPN network";
            renderer.renderCard(genome, canvas, entry);
            syncCardLoadingState(card, taskId, entry, envParams, sharded && !entry);
            canvas.addEventListener("click", () => {
              if (card._suppressClickUntil && performance.now() < card._suppressClickUntil) return;
              openFullscreen(idx);
            });
            if (isCtrl && taskId !== "external") {
              card.addEventListener("mouseenter", () => {
                if (card.classList.contains("is-swiping")) return;
                startCardHoverAnim(genome, canvas, maxSteps, taskId, envParams);
              });
              card.addEventListener("mouseleave", () => stopCardHoverAnim());
            }
            mediaWrap.appendChild(canvas);
            attachGridCardSwipe(card, mediaWrap, goal, idx);
            card.appendChild(mediaWrap);

            const metaRow = document.createElement("div");
            metaRow.className = "card-meta-row";
            if (indUuid) {
              const uuidBtn = document.createElement("button");
              uuidBtn.type = "button";
              uuidBtn.className = "uuid-chip";
              uuidBtn.dataset.copyLabel = "1";
              uuidBtn.textContent = `#${indUuid}`;
              uuidBtn.title = `Copy direct researcher link (/i/${indUuid}/)`;
              uuidBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                copyIndividualLink(indUuid, uuidBtn);
              });
              metaRow.appendChild(uuidBtn);
            } else {
              metaRow.appendChild(document.createElement("span"));
            }

            if (genome && genome.op === "migrant" && typeof genome.origin_island === "number") {
              const migBadge = document.createElement("button");
              migBadge.type = "button";
              migBadge.className = "migrant-origin-badge";
              const srcIsl = genome.origin_island;
              migBadge.textContent = `\u2190 #${srcIsl}`;
              migBadge.title = `Migrated from Island #${srcIsl}${typeof genome.origin_gen === "number" ? ` (gen ${genome.origin_gen})` : ""} — click to visit Island #${srcIsl}`;
              migBadge.addEventListener("click", (ev) => {
                ev.stopPropagation();
                switchToIsland(goal.name, srcIsl);
              });
              metaRow.appendChild(migBadge);
            }

            const hideCardBtn = document.createElement("button");
            hideCardBtn.type = "button";
            hideCardBtn.className = "card-hide-btn";
            hideCardBtn.title = "Hide individual from grid (restore in Individuals panel)";
            hideCardBtn.textContent = "hide";
            hideCardBtn.addEventListener("click", (ev) => {
              ev.stopPropagation();
              toggleHideIndividual(goal, idx);
            });
            metaRow.appendChild(hideCardBtn);
            card.appendChild(metaRow);

            const footer = document.createElement("div");
            footer.className = "genome-footer";

            const scoreSpan = document.createElement("span");
            scoreSpan.className = "score-badge";
            scoreSpan.textContent = "0";
            footer.appendChild(scoreSpan);

            const btns = document.createElement("div");
            btns.className = "vote-btns";

            const upBtn = document.createElement("button");
            upBtn.type = "button";
            upBtn.className = "vote-btn up-btn";
            upBtn.innerHTML =
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 7v6H2.5a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1H5Zm0 0 2.6-4.4a1.3 1.3 0 0 1 2.3.8V6h3.1a1.2 1.2 0 0 1 1.2 1.4l-.8 4.4a1.3 1.3 0 0 1-1.3 1.2H5"/></svg><span class="cnt">0</span>';
            upBtn.addEventListener("click", () => sendVote(goal, idx, 1));

            const downBtn = document.createElement("button");
            downBtn.type = "button";
            downBtn.className = "vote-btn down-btn";
            downBtn.innerHTML =
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 9V3H2.5a1 1 0 0 0-1 1v4a1 1 0 0 0 1 1H5Zm0 0 2.6 4.4a1.3 1.3 0 0 0 2.3-.8V10h3.1a1.2 1.2 0 0 0 1.2-1.4l-.8-4.4A1.3 1.3 0 0 0 12.1 3H5"/></svg><span class="cnt">0</span>';
            downBtn.addEventListener("click", () => sendVote(goal, idx, -1));

            const netBtn = document.createElement("button");
            netBtn.type = "button";
            netBtn.className = "vote-btn net-btn";
            netBtn.setAttribute("title", "Inspect network structure");
            netBtn.setAttribute("data-tooltip", "Inspect network");
            netBtn.innerHTML =
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" aria-hidden="true"><circle cx="3" cy="4" r="1.5"/><circle cx="3" cy="12" r="1.5"/><circle cx="8" cy="8" r="1.5"/><circle cx="13" cy="4" r="1.5"/><circle cx="13" cy="12" r="1.5"/><path d="M4.4 4.7 6.7 7.1M4.4 11.3 6.7 8.9M9.3 7.1 11.6 4.7M9.3 8.9 11.6 11.3"/></svg>';
            netBtn.addEventListener("click", () => openFullscreen(idx, "net"));

            const dlBtn = document.createElement("button");
            dlBtn.type = "button";
            dlBtn.className = "vote-btn dl-btn";
            dlBtn.setAttribute("title", "Download weights + uv runner");
            dlBtn.setAttribute("data-tooltip", "Download .zip (weights + run.py)");
            dlBtn.innerHTML =
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.5v8m0 0-3-3m3 3 3-3M2.5 13h11"/></svg>';
            dlBtn.addEventListener("click", () => downloadPolicy(goal, idx));

            const fsBtn = document.createElement("button");
            fsBtn.type = "button";
            fsBtn.className = "vote-btn fs-btn";
            fsBtn.setAttribute("title", "Full screen");
            fsBtn.setAttribute("data-tooltip", "Full screen");
            fsBtn.innerHTML =
              '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10"/></svg>';
            fsBtn.addEventListener("click", () => openFullscreen(idx));

            btns.appendChild(upBtn);
            btns.appendChild(downBtn);
            btns.appendChild(netBtn);
            btns.appendChild(fsBtn);
            btns.appendChild(dlBtn);
            footer.appendChild(btns);
            card.appendChild(footer);

            cardRefs.push({ idx, card, canvas, simBadge, genome });
            cardFrag.appendChild(card);
          });
          genomeGridEl.replaceChildren(cardFrag);
          lastJumpIdx = -1;
          applyCardFilter(true);
          renderLineageTree(goal);
          renderIndividualsPanel(goal);

          // Hydrate async evaluations (Crowd WASM/Shards, Server mode, or External Worker) without blocking render
          if (isCtrl && (!hasAllEval || (spec.crowd_contribute && crowdConfig.enabled))) {
            const renderTokenSnap = activeGoalRenderToken;
            const goalSnap = goal;
            if (taskId === "external") {
              const extShaTargets = windowed ? cardRefs.map((r) => r.genome) : goalSnap.genomes;
              Promise.all([
                fetchExternalRoomEvals(goalSnap),
                Promise.all(extShaTargets.map(ensureGenomeSha256)),
              ]).then(() => {
                if (renderTokenSnap !== activeGoalRenderToken || goalsByName.get(activeGoalName) !== goalSnap) return;
                if (hasWindowedSliceChanged(goalSnap, cardRefs)) {
                  renderActiveGoal(true);
                  return;
                }
                const summariesByIdx = {};
                cardRefs.forEach((r) => {
                  const ext = getExternalEvalEntry(goalSnap.name, goalSnap.generation, r.genome);
                  summariesByIdx[r.idx] = ext ? normalizeControlSummary(ext.summary, "external") : null;
                  applySummaryToCardBadge(r.simBadge, summariesByIdx[r.idx], "external", maxSteps, spec);
                  renderer.renderCard(r.genome, r.canvas, ext);
                  syncCardLoadingState(r.card, "external", ext);
                });
                updateWorkerBanner(goalSnap);
                if (controlSortMode === "steps") {
                  sortControlCardRefs(cardRefs, summariesByIdx);
                  applyCardFilter(false);
                }
                renderIndividualsPanel(goalSnap);
                if (fullscreenIdx !== null || fullscreenNode !== null) renderFullscreen();
              });
            } else {
              hydrateCrowdControlGoal(goalSnap, cardRefs, renderer, maxSteps, spec, renderTokenSnap).catch((err) => {
                console.error("Control goal hydration failed:", err);
              });
            }
          }
        }
        if (isSwipeViewActive(goal)) {
          renderSwipeDeck(goal, Boolean(rerenderCanvases));
        }
        updateVoteCards();
        if (fullscreenIdx !== null || fullscreenNode !== null) {
          renderFullscreen();
        }
      }

      function renderActiveGoalCached() {
        const token = ++activeGoalRenderToken;
        const goal = goalsByName.get(activeGoalName);
        if (goal && !isControlGoal(goal) && Array.isArray(goal.genomes) && goal.genomes.length > 0) {
          const checkGenomes = isWindowedGrid(goal)
            ? getGoalPageSlice(goal).slice.map((i) => goal.genomes[i])
            : goal.genomes;
          const needsWarmup = checkGenomes.some(
            (g) => g && Array.isArray(g.weights) && !getRememberedImage(`${CANVAS_SIZE}:${genomeFingerprint(g)}`, false)
          );
          if (needsWarmup) {
            stopCardHoverAnim();
            if (panelLoadingSheenEl) panelLoadingSheenEl.hidden = false;
            genomeGridEl.replaceChildren(buildSkeletonGridFragment(checkGenomes.length, false));
          }
        }
        preloadGoalImages(goal).then(() => {
          if (token === activeGoalRenderToken) renderActiveGoal(true);
        });
      }

      const LINEAGE_OP_META = {
        elite: { label: "E", title: "Elite carry-over" },
        crossover: { label: "X", title: "Crossover + mutation" },
        mutation: { label: "M", title: "Mutation" },
        seed: { label: "S", title: "Seeded archive strain" },
        migrant: { label: "G", title: "Migrant from another island" },
        random: { label: "R", title: "Random founder / immigrant" },
      };

      let lastLineageEdges = [];
      let lastLineageNodeEls = new Map();

      function computeActiveLineageIds(nodes, currentGen, liveGenomes = null) {
        const byId = new Map(nodes.map((n) => [n.id, n]));
        const keep = new Set();
        const queue = [];
        if (Array.isArray(liveGenomes) && liveGenomes.length > 0) {
          for (const g of liveGenomes) {
            if (g && typeof g.id === "number" && byId.has(g.id) && !keep.has(g.id)) {
              keep.add(g.id);
              queue.push(g.id);
            }
          }
        }
        if (queue.length === 0) {
          for (const n of nodes) {
            if (n.gen === currentGen) {
              keep.add(n.id);
              queue.push(n.id);
            }
          }
        }
        for (let q = 0; q < queue.length; q++) {
          const cur = byId.get(queue[q]);
          if (!cur || !Array.isArray(cur.parents)) continue;
          for (const pid of cur.parents) {
            if (!keep.has(pid) && byId.has(pid)) {
              keep.add(pid);
              queue.push(pid);
            }
          }
        }
        return keep;
      }

      function highlightLineageChain(focusId, nodesById, childrenById) {
        if (focusId === null) {
          lastLineageNodeEls.forEach((el) => {
            el.classList.remove("highlighted", "dimmed");
          });
          lineageSvgEl.querySelectorAll(".lineage-edge").forEach((p) => {
            p.classList.remove("highlighted", "dimmed");
          });
          return;
        }
        const related = new Set([focusId]);
        const upQueue = [focusId];
        for (let i = 0; i < upQueue.length; i++) {
          const n = nodesById.get(upQueue[i]);
          if (!n || !Array.isArray(n.parents)) continue;
          for (const pid of n.parents) {
            if (!related.has(pid) && nodesById.has(pid)) {
              related.add(pid);
              upQueue.push(pid);
            }
          }
        }
        const downQueue = [focusId];
        for (let i = 0; i < downQueue.length; i++) {
          const kids = childrenById.get(downQueue[i]) || [];
          for (const cid of kids) {
            if (!related.has(cid)) {
              related.add(cid);
              downQueue.push(cid);
            }
          }
        }
        lastLineageNodeEls.forEach((el, gid) => {
          const isRel = related.has(gid);
          el.classList.toggle("highlighted", isRel);
          el.classList.toggle("dimmed", !isRel);
        });
        lineageSvgEl.querySelectorAll(".lineage-edge").forEach((edgeEl) => {
          const fromId = Number(edgeEl.dataset.fromId);
          const toId = Number(edgeEl.dataset.toId);
          const isRel = related.has(fromId) && related.has(toId);
          edgeEl.classList.toggle("highlighted", isRel);
          edgeEl.classList.toggle("dimmed", !isRel);
        });
      }

      function drawLineageEdges() {
        if (!lineageSvgEl || !lineageCanvasWrapEl || lineageCollapsed) return;
        const wrapRect = lineageCanvasWrapEl.getBoundingClientRect();
        const width = Math.max(lineageColumnsEl.scrollWidth, lineageCanvasWrapEl.clientWidth);
        const height = Math.max(lineageColumnsEl.scrollHeight, 180);
        lineageSvgEl.setAttribute("width", String(width));
        lineageSvgEl.setAttribute("height", String(height));
        lineageSvgEl.setAttribute("viewBox", `0 0 ${width} ${height}`);

        const ns = "http://www.w3.org/2000/svg";
        const defs = document.createElementNS(ns, "defs");
        const opColors = {
          elite: "#f5c451",
          crossover: "#38bdf8",
          mutation: "#34d399",
          seed: "#c084fc",
          migrant: "#f472b6",
          random: "#71717a",
        };
        for (const [op, color] of Object.entries(opColors)) {
          const marker = document.createElementNS(ns, "marker");
          marker.setAttribute("id", `lineage-arrow-${op}`);
          marker.setAttribute("viewBox", "0 0 10 10");
          marker.setAttribute("refX", "8.5");
          marker.setAttribute("refY", "5");
          marker.setAttribute("markerWidth", "5.5");
          marker.setAttribute("markerHeight", "5.5");
          marker.setAttribute("orient", "auto");
          const arrowPath = document.createElementNS(ns, "path");
          arrowPath.setAttribute("d", "M 0 1.5 L 9 5 L 0 8.5 z");
          arrowPath.setAttribute("fill", color);
          marker.appendChild(arrowPath);
          defs.appendChild(marker);
        }

        // Batch-read every node's rect ONCE before iterating edges (eliminates O(2E) layout thrashing!)
        const rectCache = new Map();
        for (const [nid, el] of lastLineageNodeEls.entries()) {
          rectCache.set(nid, el.getBoundingClientRect());
        }

        const frag = document.createDocumentFragment();
        frag.appendChild(defs);
        for (const edge of lastLineageEdges) {
          const fromRect = rectCache.get(edge.fromId);
          const toRect = rectCache.get(edge.toId);
          if (!fromRect || !toRect) continue;
          const x1 = fromRect.right - wrapRect.left;
          const y1 = fromRect.top + fromRect.height / 2 - wrapRect.top;
          const x2 = toRect.left - wrapRect.left - 3;
          const y2 = toRect.top + toRect.height / 2 - wrapRect.top;
          const dx = Math.max(24, Math.abs(x2 - x1) * 0.5);
          const path = document.createElementNS(ns, "path");
          path.setAttribute(
            "d",
            `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`
          );
          path.setAttribute("class", `lineage-edge op-${edge.op}`);
          path.setAttribute("marker-end", `url(#lineage-arrow-${edge.op})`);
          path.dataset.fromId = String(edge.fromId);
          path.dataset.toId = String(edge.toId);
          frag.appendChild(path);
        }
        lineageSvgEl.replaceChildren(frag);
      }

      function scheduleLazyLineageThumbs(goal, candidates) {
        clearLineageThumbObserver();
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const evalSeeds = goalEvalSeeds(taskId, goal) || spec.eval_seeds || [0, 1];
        const tKey = evalTaskCacheKey(taskId, envParams, evalSeeds);
        if (!isWasmSimTask(taskId) || !candidates.length) return;
        const thumbSeed = evalSeeds.length ? evalSeeds[0] : 0;
        const thumbSeeds = [thumbSeed];
        const goalName = goal.name;
        const gen = goal.generation;
        const isStale = () => {
          const cur = goalsByName.get(activeGoalName);
          return !cur || cur.name !== goalName || cur.generation !== gen || lineageCollapsed;
        };

        hydrateControlEvalsFromDb(tKey, candidates.map((c) => c.node), evalSeeds, lineageThumbCache, thumbSeeds).then(() => {
          if (!isStale()) refreshControlLineageNodes(goal);
        });

        const pendingEls = new Set();
        const doneEls = new Set();
        let flushing = false;
        let scheduled = false;

        const queueFlush = () => {
          if (scheduled) return;
          scheduled = true;
          setTimeout(flushLineageBatch, 24);
        };

        const flushLineageBatch = async () => {
          scheduled = false;
          if (flushing || isStale() || !pendingEls.size) return;
          flushing = true;
          try {
            while (pendingEls.size && !isStale()) {
              while (simInFlightBatches.size > 0 && !isStale()) {
                await new Promise((r) => setTimeout(r, 60));
              }
              if (isStale()) break;
              const items = Array.from(pendingEls).filter((el) => !doneEls.has(el));
              pendingEls.clear();
              const byFp = new Map();
              for (const el of items) {
                doneEls.add(el);
                if (lineageThumbObserver) lineageThumbObserver.unobserve(el);
                const node = el._detNode;
                if (!node || getControlLineageEntry(taskId, node, envParams)) continue;
                const fp = el.dataset.fp || genomeFingerprint(node);
                if (!byFp.has(fp)) byFp.set(fp, node);
              }
              const uniqNodes = Array.from(byFp.values());
              for (let offset = 0; offset < uniqNodes.length; offset += 4) {
                if (isStale()) break;
                while (simInFlightBatches.size > 0 && !isStale()) {
                  await new Promise((r) => setTimeout(r, 60));
                }
                if (isStale()) break;
                const chunk = uniqNodes.slice(offset, offset + 4);
                const entries = await evaluateControlGenomes(taskId, chunk, thumbSeeds, envParams).catch(() => []);
                if (isStale()) break;
                entries.forEach((ent) => {
                  if (!ent || !ent.summary) return;
                  if (lineageThumbCache.size > 1500) lineageThumbCache.clear();
                  lineageThumbCache.set(`${tKey}:${ent.fp}`, ent);
                  queueControlEvalPersist(tKey, thumbSeeds, ent);
                });
                refreshControlLineageNodes(goal);
              }
            }
          } finally {
            flushing = false;
            if (pendingEls.size && !isStale()) queueFlush();
          }
        };

        if (typeof IntersectionObserver === "function") {
          lineageThumbObserver = new IntersectionObserver((entries) => {
            if (isStale()) return;
            let added = false;
            for (const e of entries) {
              if (!e.isIntersecting || doneEls.has(e.target)) continue;
              pendingEls.add(e.target);
              added = true;
            }
            if (added) queueFlush();
          }, { root: null, rootMargin: "140px" });
          candidates.forEach(({ el }) => lineageThumbObserver.observe(el));
        }
      }

      function synthesizeGen0LineageFromGenomes(goal) {
        if (!goal || Number(goal.generation || 0) !== 0 || !Array.isArray(goal.genomes) || !goal.genomes.length) {
          return false;
        }
        goal.lineage = goal.genomes.map((g, idx) => ({
          ...g,
          id: g.id ?? idx + 1,
          gen: 0,
          parents: Array.isArray(g.parents) ? g.parents : [],
          op: g.op || "random",
        }));
        goal.lineage_loaded = true;
        goal.lineage_total = Math.max(Number(goal.lineage_total || 0), goal.lineage.length);
        goal._lineageFull = true;
        DetClientAssets.syncGoalSnapshot(goal);
        return true;
      }

      function renderLineageTree(goal) {
        if (!lineagePanelEl) return;
        clearLineageThumbObserver();
        const existingNodes = (goal && Array.isArray(goal.lineage)) ? goal.lineage : [];
        const estTotal = Math.max(
          existingNodes.length,
          Number((goal && goal.lineage_total) || 0),
          (goal && Array.isArray(goal.genomes)) ? goal.genomes.length : 0
        );
        if (!goal || estTotal === 0) {
          lineagePanelEl.hidden = true;
          return;
        }
        lineagePanelEl.hidden = false;
        lineageViewportEl.hidden = lineageCollapsed;
        lineageToggleBtn.textContent = lineageCollapsed ? "Show" : "Hide";

        if (existingNodes.length === 0) {
          const genCnt = Number(goal.generation || 0) + 1;
          lineageStatsEl.textContent = `${genCnt} gen${genCnt === 1 ? "" : "s"} · ${estTotal} nodes`;
          if (lineageCollapsed) return;
          ensureDeferredUiStyles();
          if (synthesizeGen0LineageFromGenomes(goal)) {
            if (!isControlGoal(goal)) {
              preloadImages(goal.lineage.slice(0, MAX_LINEAGE_COL_NODES), LINEAGE_CANVAS_SIZE).then(() => {
                if (goal.name === activeGoalName && !lineageCollapsed) renderLineageTree(goal);
              });
            }
          } else {
            if (lineageFilter === "all") requestFullLineage(goal);
            else requestActiveLineage(goal);
            renderLineageSkeleton(goal);
            return;
          }
        }

        const allNodes = goal.lineage;
        const gensSet = new Set(allNodes.map((n) => n.gen));
        const totalNodes = goal._lineageFull
          ? allNodes.length
          : Math.max(allNodes.length, Number(goal.lineage_total) || 0);
        const nodeLabel = totalNodes > allNodes.length
          ? `${allNodes.length}/${totalNodes}`
          : `${allNodes.length}`;
        lineageStatsEl.textContent = `${gensSet.size} gen${gensSet.size === 1 ? "" : "s"} · ${nodeLabel} nodes`;

        if (lineageCollapsed) return;
        ensureDeferredUiStyles();

        if (lineageFilter === "all" && !goal._lineageFull) {
          requestFullLineage(goal);
        }

        const useActiveOnly = lineageFilter === "active" && goal.generation > 0;
        const activeIds = useActiveOnly ? computeActiveLineageIds(allNodes, goal.generation, goal.genomes) : null;
        const visibleNodes = activeIds ? allNodes.filter((n) => activeIds.has(n.id)) : allNodes;

        const byGen = new Map();
        const nodesById = new Map();
        const childrenById = new Map();
        for (const n of visibleNodes) {
          nodesById.set(n.id, n);
          if (!byGen.has(n.gen)) byGen.set(n.gen, []);
          byGen.get(n.gen).push(n);
          for (const pid of (n.parents || [])) {
            if (!childrenById.has(pid)) childrenById.set(pid, []);
            childrenById.get(pid).push(n.id);
          }
        }

        const liveIdToIdx = new Map();
        (goal.genomes || []).forEach((g, idx) => {
          liveIdToIdx.set(g.id, idx);
        });

        const sortedGens = Array.from(byGen.keys()).sort((a, b) => a - b);
        const colFrag = document.createDocumentFragment();
        const nodeEls = new Map();
        const edges = [];
        const lazyThumbEls = [];
        const taskId = goalTaskId(goal);
        const lineageRenderer = getTaskRenderer(goal);

        for (const gen of sortedGens) {
          const col = document.createElement("div");
          col.className = "lineage-col" + (gen === goal.generation ? " current-gen" : "");

          const hdr = document.createElement("div");
          hdr.className = "lineage-col-header";
          hdr.textContent = gen === goal.generation ? `Gen ${gen} · live` : `Gen ${gen}`;
          col.appendChild(hdr);

          const colNodes = byGen.get(gen) || [];
          let renderNodes = colNodes;
          let truncatedCount = 0;
          if (colNodes.length > MAX_LINEAGE_COL_NODES) {
            const prioritized = colNodes.slice().sort((a, b) => {
              const pa = (childrenById.has(a.id) ? 4 : 0) + (a.op === "elite" || a.op === "seed" ? 2 : 0);
              const pb = (childrenById.has(b.id) ? 4 : 0) + (b.op === "elite" || b.op === "seed" ? 2 : 0);
              if (pb !== pa) return pb - pa;
              return (a.id ?? 0) - (b.id ?? 0);
            });
            renderNodes = prioritized.slice(0, MAX_LINEAGE_COL_NODES).sort((a, b) => (a.id ?? 0) - (b.id ?? 0));
            truncatedCount = colNodes.length - renderNodes.length;
          }
          for (const node of renderNodes) {
            const op = LINEAGE_OP_META[node.op] ? node.op : "random";
            const opMeta = LINEAGE_OP_META[op];
            const hasPayload = hasGenomePayload(node);
            const isPopNode = node.kind === "populora";
            const nodeUuid = getIndividualUuid(node);
            let nodeTooltipExtra = "";
            if (hasPayload && taskId === "cartpole") {
              const cpSum = evaluateCartpoleSummary(node);
              nodeTooltipExtra = ` · ${cpSum.mean_steps}/${CARTPOLE_MAX_STEPS} steps`;
            } else if ((hasPayload || isPopNode) && isWasmSimTask(taskId)) {
              const cachedEnt = getControlLineageEntry(taskId, node, goal.env_params || null);
              if (cachedEnt && cachedEnt.summary && cachedEnt.summary.primary_display) {
                nodeTooltipExtra = ` · ${cachedEnt.summary.primary_display}`;
              }
            }
            const isLiveNode = liveIdToIdx.size > 0 ? liveIdToIdx.has(node.id) : (gen === goal.generation);
            const el = document.createElement("div");
            el.className = "lineage-node" + (isLiveNode ? " is-live" : "");
            if (nodeUuid) el.dataset.uuid = nodeUuid;
            el.dataset.opTitle = opMeta.title;
            el.title = `#${node.id}${nodeUuid ? ` · #${nodeUuid}` : ""} · Gen ${node.gen} · ${opMeta.title}${
              typeof node.origin_island === "number"
                ? ` (from Island #${node.origin_island}${typeof node.origin_gen === "number" ? ` gen ${node.origin_gen}` : ""})`
                : ""
            }${nodeTooltipExtra}` + (
              Array.isArray(node.parents) && node.parents.length > 0
                ? ` · parents: ${node.parents.map((p) => `#${p}`).join(", ")}`
                : ""
            );

            const cvs = document.createElement("canvas");
            cvs.width = LINEAGE_CANVAS_SIZE;
            cvs.height = LINEAGE_CANVAS_SIZE;
            if (hasPayload) {
              lineageRenderer.renderLineageNode(node, cvs);
              if (isWasmSimTask(taskId)) {
                el.dataset.fp = genomeFingerprint(node);
                el._detNode = node;
                el._detCanvas = cvs;
                const existingEnt = getControlLineageEntry(taskId, node, goal.env_params || null);
                if (existingEnt) el.dataset.thumbDone = "1";
                else lazyThumbEls.push({ el, node, cvs });
              }
            } else if (isPopNode) {
              renderPopuloraThumb(node, cvs);
            } else {
              const lctx = cvs.getContext("2d");
              lctx.fillStyle = "#141418";
              lctx.fillRect(0, 0, cvs.width, cvs.height);
              if (nodeUuid && !node._hydrateAttempted) {
                node._hydrateAttempted = true;
                ensureGenomeObjectHydrated(node, goal).then((hyd) => {
                  if (hyd && hasGenomePayload(hyd) && cvs.isConnected) {
                    lineageRenderer.renderLineageNode(hyd, cvs);
                  }
                }).catch(() => {});
              }
            }
            el.appendChild(cvs);

            const meta = document.createElement("div");
            meta.className = "lineage-node-meta";
            const idSpan = document.createElement("span");
            idSpan.textContent = `#${node.id}`;
            const opSpan = document.createElement("span");
            opSpan.className = `op-chip op-${op}`;
            opSpan.textContent = opMeta.label;
            meta.appendChild(idSpan);
            meta.appendChild(opSpan);
            el.appendChild(meta);

            el.addEventListener("mouseenter", () => highlightLineageChain(node.id, nodesById, childrenById));
            el.addEventListener("mouseleave", () => highlightLineageChain(null, nodesById, childrenById));
            el.addEventListener("click", () => {
              const liveIdx = liveIdToIdx.get(node.id);
              if (liveIdx !== undefined && node.gen === goal.generation) {
                openFullscreen(liveIdx);
              } else {
                openFullscreenNode(goal, node);
              }
            });

            col.appendChild(el);
            nodeEls.set(node.id, el);

            for (const pid of (node.parents || [])) {
              if (nodesById.has(pid)) {
                edges.push({ fromId: pid, toId: node.id, op });
              }
            }
          }
          if (truncatedCount > 0) {
            const morePill = document.createElement("div");
            morePill.className = "lineage-more-pill";
            morePill.textContent = `+${truncatedCount} more`;
            morePill.title = `Showing ${renderNodes.length} of ${colNodes.length} individuals in Gen ${gen}`;
            col.appendChild(morePill);
          }
          colFrag.appendChild(col);
        }

        lineageColumnsEl.replaceChildren(colFrag);
        lastLineageEdges = edges;
        lastLineageNodeEls = nodeEls;
        requestAnimationFrame(() => {
          drawLineageEdges();
          if (lineageViewportEl.scrollWidth > lineageViewportEl.clientWidth) {
            lineageViewportEl.scrollLeft = lineageViewportEl.scrollWidth;
          }
          if (lazyThumbEls.length) {
            scheduleLazyLineageThumbs(goal, lazyThumbEls);
          }
        });
      }

      const CHAT_LINK_RE =
        /\[([^\]\n]{1,160})\]\(((?:https?:\/\/|www\.|\/)[^\s<>)]+)\)|(https?:\/\/[^\s<>]+)|(www\.[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+[^\s<>]*)|(\/(?:[a-zA-Z0-9_-]+\/)?(?:p\/[a-z0-9][a-z0-9-]{0,63}\/(?:i\/[0-9a-f]{8}\/?)?|i\/[0-9a-f]{8}\/?)(?:\?[^\s<>]*)?)|(#([0-9a-f]{8})\b)/gi;

      const CLOSING_PUNCT_PAIRS = { ")": "(", "]": "[", "}": "{" };

      function countChar(str, ch) {
        let n = 0;
        for (let i = 0; i < str.length; i++) {
          if (str[i] === ch) n += 1;
        }
        return n;
      }

      function splitTrailingUrlPunct(raw) {
        let url = raw;
        let suffix = "";
        while (url.length > 0) {
          const last = url[url.length - 1];
          const opener = CLOSING_PUNCT_PAIRS[last];
          const isUnbalancedClose = opener && countChar(url, last) > countChar(url, opener);
          if (!",.;:!?'\"`".includes(last) && !isUnbalancedClose) break;
          suffix = last + suffix;
          url = url.slice(0, -1);
        }
        return { url, suffix };
      }

      function normalizeChatHref(rawUrl) {
        if (!rawUrl) return null;
        const candidate = /^www\./i.test(rawUrl) ? `https://${rawUrl}` : rawUrl;
        try {
          const parsed = new URL(candidate, window.location.origin);
          if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
          return parsed.href;
        } catch (_) {
          return null;
        }
      }

      function extractLocalIndUuidFromHref(href) {
        try {
          const parsed = new URL(href, window.location.origin);
          if (parsed.origin !== window.location.origin) return "";
          const m = /\/i\/([0-9a-f]{8})\/?$/i.exec(parsed.pathname);
          if (m) return m[1].toLowerCase();
          const qInd = (parsed.searchParams.get("ind") || "").trim().toLowerCase();
          if (SHORT_UUID_RE.test(qInd)) return qInd;
        } catch (_) {}
        return "";
      }

      function createChatLink(href, label, indUuid = "") {
        const a = document.createElement("a");
        a.className = "chat-link" + (indUuid ? " ind-ref-link" : "");
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = label;
        const targetUuid = indUuid || extractLocalIndUuidFromHref(href);
        if (targetUuid) {
          a.dataset.uuid = targetUuid;
          a.addEventListener("click", (ev) => {
            if (ev.metaKey || ev.ctrlKey || ev.shiftKey) return;
            ev.preventDefault();
            focusOrOpenIndividualByUuid(targetUuid, true);
          });
        }
        return a;
      }

      function appendLinkifiedText(container, rawText) {
        const text = String(rawText ?? "");
        if (!text) return;
        let cursor = 0;
        CHAT_LINK_RE.lastIndex = 0;
        for (const match of text.matchAll(CHAT_LINK_RE)) {
          const idx = match.index ?? 0;
          const full = match[0];
          const mdLabel = match[1];
          const mdUrl = match[2];
          const bareDomainOrRoom = match[4] || match[5];
          const hashUuidToken = match[6];
          const hashUuidHex = match[7];

          if ((bareDomainOrRoom || hashUuidToken) && idx > 0 && !/[\s([{"'<]/.test(text[idx - 1])) {
            continue;
          }

          if (idx > cursor) {
            container.appendChild(document.createTextNode(text.slice(cursor, idx)));
          }

          if (hashUuidToken && hashUuidHex) {
            const cleanHex = hashUuidHex.toLowerCase();
            const href = individualPermalinkPath(cleanHex) || `?ind=${cleanHex}`;
            container.appendChild(createChatLink(href, `#${cleanHex}`, cleanHex));
            cursor = idx + full.length;
            continue;
          }

          if (mdLabel !== undefined && mdUrl !== undefined) {
            const safeHref = normalizeChatHref(mdUrl);
            container.appendChild(safeHref ? createChatLink(safeHref, mdLabel) : document.createTextNode(full));
            cursor = idx + full.length;
            continue;
          }

          const { url, suffix } = splitTrailingUrlPunct(full);
          const safeHref = normalizeChatHref(url);
          if (safeHref && url.length > 0) {
            container.appendChild(createChatLink(safeHref, url));
            if (suffix) container.appendChild(document.createTextNode(suffix));
          } else {
            container.appendChild(document.createTextNode(full));
          }
          cursor = idx + full.length;
        }

        if (cursor < text.length) {
          container.appendChild(document.createTextNode(text.slice(cursor)));
        }
      }

      function appendSystem(text, timestamp) {
        const div = document.createElement("div");
        div.className = "msg system";
        if (timestamp) {
          const t = document.createElement("span");
          t.className = "time";
          t.textContent = timestamp;
          div.appendChild(t);
        }
        const body = document.createElement("span");
        appendLinkifiedText(body, text);
        div.appendChild(body);
        messagesEl.appendChild(div);
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }

      function appendChat(username, text, timestamp) {
        const div = document.createElement("div");
        div.className = "msg";

        const t = document.createElement("span");
        t.className = "time";
        t.textContent = timestamp || "";
        div.appendChild(t);

        const u = document.createElement("span");
        u.className = "user";
        u.style.color = colorForUser(username || "");
        u.textContent = username;
        div.appendChild(u);

        const body = document.createElement("span");
        appendLinkifiedText(body, text);
        div.appendChild(body);

        messagesEl.appendChild(div);
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }

      function renderUsers(users) {
        usersList.replaceChildren();
        onlineCount.textContent = String(users.length);
        if (mobileNavOnlineCntEl) mobileNavOnlineCntEl.textContent = String(users.length);
        for (const user of users) {
          const li = document.createElement("li");
          const dot = document.createElement("span");
          dot.className = "user-dot";
          dot.style.background = colorForUser(user || "");
          const label = document.createElement("span");
          label.textContent = user;
          li.appendChild(dot);
          li.appendChild(label);
          usersList.appendChild(li);
        }
      }

      const reconnectOverlayEl = document.getElementById("reconnect-overlay");
      const reconnectSubEl = document.getElementById("reconnect-sub");
      const reconnectNowBtn = document.getElementById("reconnect-now-btn");
      let reconnectAttempt = 0;
      let reconnectTimer = null;
      let reconnectTicker = null;
      let reconnectAtMs = 0;

      function clearReconnectTimers() {
        if (reconnectTimer) {
          clearTimeout(reconnectTimer);
          reconnectTimer = null;
        }
        if (reconnectTicker) {
          clearInterval(reconnectTicker);
          reconnectTicker = null;
        }
      }

      function showReconnectOverlay(delayMs) {
        ensureDeferredUiStyles();
        reconnectOverlayEl.hidden = false;
        reconnectAtMs = performance.now() + delayMs;
        const updateText = () => {
          const remSec = Math.max(0, (reconnectAtMs - performance.now()) / 1000);
          reconnectSubEl.textContent = `Retrying in ${remSec.toFixed(1)}s (attempt ${reconnectAttempt})`;
        };
        updateText();
        if (reconnectTicker) clearInterval(reconnectTicker);
        reconnectTicker = setInterval(updateText, 200);
      }

      function hideReconnectOverlay() {
        clearReconnectTimers();
        reconnectAttempt = 0;
        reconnectOverlayEl.hidden = true;
      }

      function stopClientHeartbeat() {
        if (clientHeartbeatTimer) {
          clearInterval(clientHeartbeatTimer);
          clientHeartbeatTimer = null;
        }
      }

      function startClientHeartbeat(ws) {
        stopClientHeartbeat();
        lastServerMsgAt = performance.now();
        clientHeartbeatTimer = setInterval(() => {
          if (!ws || ws !== socket || ws.readyState !== WebSocket.OPEN || isPageUnloading) {
            stopClientHeartbeat();
            return;
          }
          const idleMs = performance.now() - lastServerMsgAt;
          if (document.visibilityState === "visible" && idleMs > 45000) {
            try { ws.close(4000, "heartbeat_timeout"); } catch {}
            return;
          }
          if (idleMs >= 20000) {
            try { ws.send(JSON.stringify({ type: "ping" })); } catch {}
          }
        }, 20000);
      }

      function disconnectForPageUnload() {
        if (isPageUnloading) return;
        isPageUnloading = true;
        clearReconnectTimers();
        stopClientHeartbeat();
        releaseCidLock();
        try {
          if (isValidCid(clientCid)) {
            sessionStorage.setItem(TAB_CID_KEY, clientCid);
            sessionStorage.setItem(UNLOAD_MARK_KEY, JSON.stringify({ room: roomName, ts: Date.now() }));
            recordTrackedRoomCid(clientCid);
          }
        } catch {}
        const ws = socket;
        socket = null;
        if (ws) {
          if (ws.readyState === WebSocket.OPEN) {
            try { ws.send(JSON.stringify({ type: "leave" })); } catch {}
          }
          try { ws.close(1000, "page_unload"); } catch {}
        }
      }

      function scheduleReconnect() {
        if (isPageUnloading) return;
        clearReconnectTimers();
        reconnectAttempt += 1;
        const maxBackoff = Math.min(20000, Math.round(900 * Math.pow(1.6, reconnectAttempt - 1)));
        const delayMs = reconnectAttempt === 1
          ? Math.round(450 + Math.random() * 550)
          : Math.round(400 + Math.random() * maxBackoff);
        showReconnectOverlay(delayMs);
        reconnectTimer = setTimeout(() => {
          if (isPageUnloading) return;
          reconnectSubEl.textContent = `Connecting (attempt ${reconnectAttempt})...`;
          connect(true);
        }, delayMs);
      }

      reconnectNowBtn.addEventListener("click", () => {
        isPageUnloading = false;
        clearReconnectTimers();
        reconnectSubEl.textContent = "Reconnecting now...";
        connect(true);
      });

      window.addEventListener("online", () => {
        if (!isConnected && !isPageUnloading) {
          clearReconnectTimers();
          reconnectSubEl.textContent = "Network back · reconnecting...";
          connect(true);
        }
      });

      window.addEventListener("offline", () => {
        if (socket) socket.close();
      });

      window.addEventListener("pagehide", disconnectForPageUnload);
      window.addEventListener("beforeunload", disconnectForPageUnload);
      window.addEventListener("pageshow", (e) => {
        if (e.persisted) {
          isPageUnloading = false;
          clientCidReady = resolveClientCid();
          connect(true);
        }
      });
      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible" && !isPageUnloading) {
          if (!isConnected) {
            clearReconnectTimers();
            connect(true);
          } else if (socket && socket.readyState === WebSocket.OPEN) {
            // Probe mobile Safari socket immediately on foreground resume (detects silent half-open TCP in 3s)
            const probeAt = Date.now();
            try { socket.send(JSON.stringify({ type: "ping" })); } catch {}
            setTimeout(() => {
              if (!isPageUnloading && isConnected && lastServerMsgAt < probeAt && document.visibilityState === "visible") {
                try { socket?.close(); } catch {}
              }
            }, 3500);
          }
          const curG = activeGoalName ? goalsByName.get(activeGoalName) : null;
          if (curG && curG.sim_phase_enabled && curG.phase === "simulating" && !isGoalSharded(curG)) {
            fetchCrowdRoomEvals(curG).then(() => {
              if (
                goalsByName.get(activeGoalName) === curG &&
                curG.phase === "simulating" &&
                !crowdHydrateInFlight &&
                !simPhasePollTimer
              ) {
                activeGoalRenderToken += 1;
                renderActiveGoal(true);
              }
            }).catch(() => {});
          }
        }
      });

      function mergeLiveLineage(goal) {
        if (!goal || !Array.isArray(goal.lineage) || !Array.isArray(goal.genomes)) return;
        const live = new Map();
        for (const genome of goal.genomes) live.set(genome.id, genome);
        for (const node of goal.lineage) {
          const src = live.get(node.id);
          if (src && src.uuid && !node.uuid) node.uuid = src.uuid;
          if (hasGenomePayload(node) || !src) continue;
          if (Array.isArray(src.weights)) {
            node.weights = src.weights;
            node.biases = src.biases;
            node.activations = src.activations;
          } else if (src.kind === "populora" && src.adapters && typeof src.adapters === "object") {
            node.kind = "populora";
            node.task = src.task;
            node.adapters = src.adapters;
            node.hash = src.hash;
            node.base_hash = src.base_hash;
            node.base_seed = src.base_seed;
            node.low_rank = src.low_rank || src.rank;
          }
        }
      }

      async function preloadGoalImages(goal) {
        if (!goal) return;
        mergeLiveLineage(goal);
        if (isControlGoal(goal)) return;
        if (isBroodPhaseGoal(goal)) {
          const broodCands = [];
          for (const grp of goal.brood.groups) {
            if (Array.isArray(grp.candidates)) broodCands.push(...grp.candidates);
          }
          await preloadImages(broodCands, CANVAS_SIZE);
          return;
        }
        const windowed = isWindowedGrid(goal);
        const cardGenomes = windowed ? getGoalPageSlice(goal).slice.map((i) => goal.genomes[i]) : (goal.genomes || []);
        const linNodes = windowed
          ? (lineageCollapsed ? [] : (goal.lineage || []).slice(0, MAX_LINEAGE_COL_NODES * 4))
          : (goal.lineage || []);
        await Promise.all([
          preloadImages(cardGenomes, CANVAS_SIZE),
          preloadImages(linNodes, LINEAGE_CANVAS_SIZE),
        ]);
      }

      function requestFullLineage(goal) {
        if (!goal || goal._lineageFull || goal._lineageRequested) return;
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        goal._lineageRequested = true;
        socket.send(JSON.stringify({ type: "lineage_all", goal: goal.name, island_id: getGoalIslandId(goal) }));
      }

      function requestActiveLineage(goal) {
        if (!goal || goal.lineage_loaded || goal._lineageActiveRequested) return;
        if (!socket || socket.readyState !== WebSocket.OPEN) return;
        goal._lineageActiveRequested = true;
        socket.send(JSON.stringify({ type: "lineage_active", goal: goal.name, island_id: getGoalIslandId(goal) }));
      }

      let chatHistoryOffset = 0;
      let chatHistoryTotal = 0;
      let chatHistoryHasMore = false;
      let chatHistoryLoading = false;
      let chatHistoryBtnEl = null;

      function createChatMessageElement(username, text, timestamp) {
        const div = document.createElement("div");
        div.className = "msg";
        const t = document.createElement("span");
        t.className = "time";
        t.textContent = timestamp || "";
        div.appendChild(t);
        const u = document.createElement("span");
        u.className = "user";
        u.style.color = colorForUser(username || "");
        u.textContent = username;
        div.appendChild(u);
        const body = document.createElement("span");
        appendLinkifiedText(body, text);
        div.appendChild(body);
        return div;
      }

      function syncChatHistoryMoreButton() {
        if (!messagesEl) return;
        if (!chatHistoryHasMore || chatHistoryOffset <= 0) {
          if (chatHistoryBtnEl) {
            chatHistoryBtnEl.remove();
            chatHistoryBtnEl = null;
          }
          return;
        }
        if (!chatHistoryBtnEl) {
          chatHistoryBtnEl = document.createElement("button");
          chatHistoryBtnEl.type = "button";
          chatHistoryBtnEl.className = "ghost history-more-btn";
          chatHistoryBtnEl.addEventListener("click", () => {
            if (chatHistoryLoading || !socket || socket.readyState !== WebSocket.OPEN) return;
            chatHistoryLoading = true;
            chatHistoryBtnEl.disabled = true;
            chatHistoryBtnEl.textContent = "Loading earlier...";
            socket.send(JSON.stringify({
              type: "history_more",
              before: chatHistoryOffset,
              limit: 50,
            }));
          });
        }
        chatHistoryBtnEl.disabled = chatHistoryLoading;
        chatHistoryBtnEl.textContent = chatHistoryLoading
          ? "Loading earlier..."
          : `Load earlier messages (${chatHistoryOffset})`;
        if (messagesEl.firstChild !== chatHistoryBtnEl) {
          messagesEl.insertBefore(chatHistoryBtnEl, messagesEl.firstChild);
        }
      }

      async function decodeSocketPayload(raw) {
        if (typeof raw === "string") return raw;
        if (!supportsGzip) return "";
        const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
        return await new Response(stream).text();
      }

      async function handleServerPayload(data) {
        if (!data || data.type === "pong") return;
        if (data.type === "identity") {
          const prevSaved = savedUsername;
          savedUsername = data.username;
          if (
            pendingExplicitRename ||
            document.activeElement !== nameInput ||
            nameInput.value.trim() === prevSaved ||
            !nameInput.value.trim()
          ) {
            nameInput.value = data.username;
          }
          if (!preferredUsername || (pendingExplicitRename && data.username.toLowerCase() === preferredUsername.toLowerCase())) {
            preferredUsername = pendingExplicitRename ? data.username : normalizeAnonHandleBase(data.username);
            try { localStorage.setItem(PREFERRED_USERNAME_KEY, preferredUsername); } catch {}
          }
          pendingExplicitRename = false;
          canEvolveNow = Boolean(data.can_evolve_now && evolveToken);
          syncNameDirty();
          for (const g of goalsByName.values()) syncMyVotesFromGoal(g);
          updateVoteCards();
        } else if (data.type === "history") {
          messagesEl.replaceChildren();
          chatHistoryBtnEl = null;
          const msgs = data.messages || [];
          chatHistoryOffset = typeof data.offset === "number" ? data.offset : 0;
          chatHistoryTotal = typeof data.total === "number" ? data.total : msgs.length;
          chatHistoryHasMore = Boolean(data.has_more && chatHistoryOffset > 0);
          chatHistoryLoading = false;
          DetClientAssets.setHistoryState({
            status: "loaded",
            loadedCount: msgs.length,
            total_count: chatHistoryTotal,
            offset: chatHistoryOffset,
            has_more: chatHistoryHasMore,
          });
          syncChatHistoryMoreButton();
          for (const msg of msgs) {
            appendChat(msg.username, msg.message, msg.timestamp);
          }
        } else if (data.type === "history_more") {
          const msgs = data.messages || [];
          const prevScrollHeight = messagesEl.scrollHeight;
          const prevScrollTop = messagesEl.scrollTop;
          chatHistoryOffset = typeof data.offset === "number" ? data.offset : 0;
          chatHistoryTotal = typeof data.total === "number" ? data.total : chatHistoryTotal;
          chatHistoryHasMore = Boolean(data.has_more && chatHistoryOffset > 0);
          chatHistoryLoading = false;
          const frag = document.createDocumentFragment();
          for (const msg of msgs) {
            frag.appendChild(createChatMessageElement(msg.username, msg.message, msg.timestamp));
          }
          const anchor = (chatHistoryBtnEl && chatHistoryBtnEl.parentNode === messagesEl)
            ? chatHistoryBtnEl.nextSibling
            : messagesEl.firstChild;
          messagesEl.insertBefore(frag, anchor);
          syncChatHistoryMoreButton();
          messagesEl.scrollTop = prevScrollTop + (messagesEl.scrollHeight - prevScrollHeight);
          const curHist = DetClientAssets.getHistoryState();
          DetClientAssets.setHistoryState({
            status: "loaded",
            loadedCount: curHist.loadedCount + msgs.length,
            total_count: chatHistoryTotal,
            offset: chatHistoryOffset,
            has_more: chatHistoryHasMore,
          });
        } else if (data.type === "evolution_state") {
          const goals = data.goals || [];
          goalsByName = new Map();
          goalOrder = [];
          for (const g of goals) {
            g.genomes_loaded = g.genomes_loaded !== false;
            g.lineage_loaded = g.lineage_loaded !== false && Array.isArray(g.lineage) && g.lineage.length > 0;
            g._lineageFull = false;
            g._lineageRequested = false;
            g._lineageActiveRequested = false;
            if (g.genomes_loaded && g.lineage_loaded) mergeLiveLineage(g);
            if (typeof g.island_id === "number") selectedIslandByGoal.set(g.name, g.island_id);
            syncGoalDeadline(g);
            syncMyVotesFromGoal(g);
            goalsByName.set(g.name, g);
            goalOrder.push(g.name);
            DetClientAssets.syncGoalSnapshot(g);
          }
          if (!activeGoalName || !goalsByName.has(activeGoalName)) {
            activeGoalName = (initialGoal && goalsByName.has(initialGoal))
              ? initialGoal
              : (goalOrder[0] || null);
          }
          const activeGoal = activeGoalName ? goalsByName.get(activeGoalName) : null;
          if (activeGoal && activeGoal.genomes_loaded) {
            try {
              await preloadGoalImages(activeGoal);
            } catch (err) {
              console.error("Active goal image preload failed", err);
            }
          }
          activeGoalRenderToken += 1;
          renderGoalTabs();
          try {
            renderActiveGoal(true);
            if (activeGoal && !activeGoal.genomes_loaded && !activeGoal.island_loading) {
              requestGoalSelection(activeGoal.name, true);
            }
          } finally {
            setPopulationLoading(false);
          }
          if (pendingInitialInd && (!activeGoal || activeGoal.genomes_loaded)) {
            const targetInd = pendingInitialInd;
            pendingInitialInd = "";
            focusOrOpenIndividualByUuid(targetInd, true);
          }
        } else if (data.type === "goal_updated") {
          const g = data.goal;
          if (g) {
            const prevG = goalsByName.get(g.name);
            g.genomes_loaded = g.genomes_loaded !== false;
            g.lineage_loaded = g.lineage_loaded !== false && Array.isArray(g.lineage) && g.lineage.length > 0;
            g._lineageFull = false;
            g._lineageRequested = false;
            g._lineageActiveRequested = false;
            if (typeof g.island_id === "number") {
              selectedIslandByGoal.set(g.name, g.island_id);
              if (!g.island_loading && pendingIslandSwitch && pendingIslandSwitch.goal === g.name && pendingIslandSwitch.islandId === g.island_id) {
                pendingIslandSwitch = null;
              }
              if (prevG && prevG.island_id === g.island_id) {
                if (typeof g.island_researchers !== "number" && typeof prevG.island_researchers === "number") g.island_researchers = prevG.island_researchers;
                if (typeof g.total_researchers !== "number" && typeof prevG.total_researchers === "number") g.total_researchers = prevG.total_researchers;
                if (!g.island_reason && prevG.island_reason) g.island_reason = prevG.island_reason;
              }
            }
            if (g.genomes_loaded) {
              if (g.lineage_loaded) mergeLiveLineage(g);
              if (g.name === activeGoalName) {
                await preloadGoalImages(g);
              }
            }
            syncGoalDeadline(g);
            syncMyVotesFromGoal(g);
            goalsByName.set(g.name, g);
            if (!goalOrder.includes(g.name)) goalOrder.push(g.name);
            DetClientAssets.syncGoalSnapshot(g);
            renderGoalTabs();
            if (g.name === activeGoalName) {
              const genAdvanced = prevG && Number(g.generation || 0) > Number(prevG.generation || 0);
              const unlockedVoting = prevG && prevG.phase !== "voting" && g.phase === "voting";
              if (g.island_loading) {
                activeGoalRenderToken += 1;
                renderActiveGoal(true);
              } else if (!g.genomes_loaded) {
                activeGoalRenderToken += 1;
                renderActiveGoal(true);
                requestGoalSelection(g.name, true);
              } else {
                activeGoalRenderToken += 1;
                renderActiveGoal(true);
                setPopulationLoading(false);
                if (focusMode && genAdvanced) {
                  if (g.sim_phase_enabled && g.phase === "simulating") {
                    showFocusGenToast(`Generation ${g.generation} simulating...`);
                  } else {
                    showFocusGenToast(`Generation ${g.generation} ready \u2014 keep swiping!`);
                  }
                } else if (focusMode && unlockedVoting) {
                  showFocusGenToast(`Gen ${g.generation} verified \u2014 voting open!`);
                }
                if (pendingInitialInd) {
                  const targetInd = pendingInitialInd;
                  pendingInitialInd = "";
                  focusOrOpenIndividualByUuid(targetInd, true);
                }
              }
            }
          }
        } else if (data.type === "island_assigned") {
          const g = goalsByName.get(data.goal);
          const nextIid = Math.max(0, Number(data.island_id || 0));
          const numIsl = Math.max(1, Number(data.num_islands || 1));
          const prevIid = g ? getGoalIslandId(g) : (selectedIslandByGoal.has(data.goal) ? selectedIslandByGoal.get(data.goal) : null);
          selectedIslandByGoal.set(data.goal, nextIid);
          if (g) {
            g.island_id = nextIid;
            g.num_islands = numIsl;
            if (data.island_config && typeof data.island_config === "object") g.island_config = data.island_config;
            if (data.island_neighbors && typeof data.island_neighbors === "object") g.island_neighbors = data.island_neighbors;
            if (typeof data.island_researchers === "number") g.island_researchers = data.island_researchers;
            if (typeof data.total_researchers === "number") g.total_researchers = data.total_researchers;
            if (typeof data.pending_immigrants === "number") g.pending_immigrants = data.pending_immigrants;
            if (typeof data.migrants_sent === "number") g.migrants_sent = data.migrants_sent;
            if (typeof data.migrants_received === "number") g.migrants_received = data.migrants_received;
            if (typeof data.reason === "string") g.island_reason = data.reason;
            if (data.loading) {
              pendingIslandSwitch = { goal: data.goal, islandId: nextIid };
            } else if (pendingIslandSwitch && pendingIslandSwitch.goal === data.goal && pendingIslandSwitch.islandId === nextIid) {
              pendingIslandSwitch = null;
            }
            if (data.goal === activeGoalName) {
              if (prevIid !== null && prevIid !== nextIid) {
                clearAllCursors();
                if (data.reason === "rebalanced") {
                  showIslandToast(`Moved to Island #${nextIid} of ${numIsl}`);
                }
              }
              renderArchipelagoUI(g);
              renderGoalTabs();
            }
          }
          if (data.goal === activeGoalName && numIsl > 1) {
            syncIslandUrl(nextIid, numIsl);
          }
          if (islandsModalEl && !islandsModalEl.hidden && data.goal === activeGoalName) {
            requestIslandsOverview(islandsModalOffset, islandsModalFilter);
          }
        } else if (data.type === "islands_overview") {
          renderIslandsOverviewModal(data);
        } else if (data.type === "island_migration") {
          const g = goalsByName.get(data.goal);
          const evIid = Math.max(0, Number(data.island_id || 0));
          if (g && getGoalIslandId(g) === evIid) {
            if (typeof data.pending_immigrants === "number") g.pending_immigrants = data.pending_immigrants;
            if (data.goal === activeGoalName) renderArchipelagoUI(g);
            if (data.direction === "inbound_queued") {
              const cnt = Number(data.count || 1);
              showIslandToast(`${cnt} migrant${cnt === 1 ? "" : "s"} arrived from Island #${data.src_island}`);
            } else {
              const parts = [];
              if (Array.isArray(data.received) && data.received.length) {
                const rc = data.received.reduce((acc, x) => acc + (x.count || 0), 0);
                const srcs = data.received.map((x) => `#${x.src}`).join(", ");
                parts.push(`${rc} migrant${rc === 1 ? "" : "s"} joined from ${srcs}`);
              }
              if (Array.isArray(data.sent) && data.sent.length) {
                const sc = data.sent.reduce((acc, x) => acc + (x.count || 0), 0);
                const dsts = data.sent.map((x) => `#${x.dst}`).join(", ");
                parts.push(`sent ${sc} \u2192 ${dsts}`);
              }
              if (parts.length) showIslandToast(`Island #${evIid}: ${parts.join(" · ")}`);
            }
          }
        } else if (data.type === "genomes_hydrated") {
          const g = goalsByName.get(data.goal);
          const hidIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (g && getGoalIslandId(g) === hidIid && data.generation === g.generation && Array.isArray(data.items) && Array.isArray(g.genomes)) {
            for (const item of data.items) {
              if (item && typeof item.index === "number" && item.genome && g.genomes[item.index]) {
                Object.assign(g.genomes[item.index], item.genome);
              }
            }
            if (g.lineage_loaded) mergeLiveLineage(g);
            DetClientAssets.syncGoalSnapshot(g);
          }
          for (const [, waiter] of Array.from(pendingWsGenomeHydrations.entries())) {
            if (waiter.goal === data.goal && waiter.generation === data.generation) {
              const ready = !Array.isArray(waiter.indices) || !g || waiter.indices.every((i) => g.genomes[i] && hasGenomePayload(g.genomes[i]));
              if (ready) waiter.resolve(true);
            }
          }
        } else if (data.type === "lineage_active") {
          const g = goalsByName.get(data.goal);
          const linIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (g && getGoalIslandId(g) === linIid && data.generation === g.generation) {
            g.lineage = data.lineage || [];
            g.lineage_total = data.lineage_total || g.lineage.length;
            g.lineage_loaded = true;
            g._lineageActiveRequested = false;
            mergeLiveLineage(g);
            DetClientAssets.syncGoalSnapshot(g);
            if (!isControlGoal(g)) {
              await preloadImages(g.lineage, LINEAGE_CANVAS_SIZE);
            }
            if (data.goal === activeGoalName && !lineageCollapsed) {
              renderLineageTree(g);
            }
          }
        } else if (data.type === "lineage_all") {
          const g = goalsByName.get(data.goal);
          const linIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (g && getGoalIslandId(g) === linIid && data.generation === g.generation) {
            g.lineage = data.lineage || [];
            g.lineage_total = data.lineage_total || g.lineage.length;
            g.lineage_loaded = true;
            g._lineageFull = true;
            g._lineageRequested = false;
            g._lineageActiveRequested = false;
            mergeLiveLineage(g);
            DetClientAssets.syncGoalSnapshot(g);
            if (!isControlGoal(g)) {
              await preloadImages(g.lineage, LINEAGE_CANVAS_SIZE);
            }
            if (data.goal === activeGoalName && !lineageCollapsed) {
              renderLineageTree(g);
            }
          }
        } else if (data.type === "worker_eval_updated") {
          if (data.goal && Array.isArray(data.items)) {
            const g = goalsByName.get(data.goal);
            const evIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
            const gSpec = g ? getTaskSpec(goalTaskId(g)) : null;
            if (gSpec && gSpec.crowd_contribute) {
              ingestCrowdEvalItems(data.goal, data.generation, data.items, null, evIid);
              if (g && getGoalIslandId(g) === evIid && g.generation === data.generation && Array.isArray(data.rankings)) {
                g._crowdRankings = data.rankings;
              }
              if (g && getGoalIslandId(g) === evIid && g.generation === data.generation && data.goal === activeGoalName) {
                syncCrowdBadgesInDom(g);
              }
            } else {
              ingestExternalEvalItems(data.goal, data.generation, data.items, evIid);
              if (g && getGoalIslandId(g) === evIid && g.generation === data.generation && data.goal === activeGoalName) {
                renderActiveGoal(true);
              }
            }
          }
        } else if (data.type === "votes_updated") {
          const g = goalsByName.get(data.goal);
          const vIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (
            g &&
            getGoalIslandId(g) === vIid &&
            (typeof data.generation !== "number" || data.generation === g.generation)
          ) {
            const prevVotes = Array.isArray(g.votes) ? g.votes : null;
            const prevPhase = g.phase;
            const prevEvolving = Boolean(g.evolving);
            g.votes = data.votes || [];
            g.total_votes = data.total_votes || 0;
            g.voted_candidates = typeof data.voted_candidates === "number" ? data.voted_candidates : g.total_votes;
            g.liked_candidates = typeof data.liked_candidates === "number" ? data.liked_candidates : 1;
            g.min_votes = data.min_votes || 15;
            g.countdown_ms = data.countdown_ms || 0;
            g.countdown_duration_ms = data.countdown_duration_ms || 8000;
            g.evolving = Boolean(data.evolving);
            if (typeof data.phase === "string") g.phase = data.phase;
            if (Array.isArray(data.phases)) g.phases = data.phases;
            if (typeof data.sim_phase_enabled === "boolean") g.sim_phase_enabled = data.sim_phase_enabled;
            if (typeof data.sim_completed === "number") g.sim_completed = data.sim_completed;
            if (typeof data.sim_total === "number") g.sim_total = data.sim_total;
            if (typeof data.auto_evolve === "boolean") g.auto_evolve = data.auto_evolve;
            if (typeof data.brood_size === "number") g.brood_size = data.brood_size;
            if (typeof data.brood_decided === "number") g.brood_decided = data.brood_decided;
            if (typeof data.brood_total === "number") g.brood_total = data.brood_total;
            if (typeof data.brood_required === "number") g.brood_required = data.brood_required;
            g.mutation_sigma = data.mutation_sigma;
            if (typeof data.population_size === "number") {
              g.population_size = data.population_size;
            }
            if (typeof data.max_votes_per_user === "number") {
              g.max_votes_per_user = data.max_votes_per_user;
            }
            if (typeof data.elite_frac === "number") {
              g.elite_frac = data.elite_frac;
            }
            if (typeof data.crossover_rate === "number") {
              g.crossover_rate = data.crossover_rate;
            }
            syncGoalDeadline(g);
            syncMyVotesFromGoal(g);
            if (data.goal === activeGoalName) {
              handleActiveGoalPhaseSync(g, prevPhase, prevEvolving);
              const me = (savedUsername || nameInput.value || "").trim();
              const peerEvents = collectPeerVoteEvents(data, prevVotes, me);
              for (const ev of peerEvents) {
                spawnMobileRpgVotePop(ev, g);
              }
            }
          }
        } else if (data.type === "brood_votes_updated") {
          const g = goalsByName.get(data.goal);
          const bIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (g && getGoalIslandId(g) === bIid && isBroodPhaseGoal(g) && Array.isArray(data.brood_votes)) {
            for (let bi = 0; bi < g.brood.groups.length && bi < data.brood_votes.length; bi++) {
              g.brood.groups[bi].votes = data.brood_votes[bi];
            }
            if (typeof data.phase === "string") g.phase = data.phase;
            if (Array.isArray(data.phases)) g.phases = data.phases;
            if (typeof data.brood_decided === "number") g.brood_decided = data.brood_decided;
            if (typeof data.brood_total === "number") g.brood_total = data.brood_total;
            if (typeof data.brood_required === "number") g.brood_required = data.brood_required;
            g.countdown_ms = data.countdown_ms || 0;
            g.countdown_duration_ms = data.countdown_duration_ms || 8000;
            g.evolving = Boolean(data.evolving);
            syncGoalDeadline(g);
            syncMyBroodVotesFromGoal(g);
            if (data.goal === activeGoalName) {
              updateBroodCards();
            }
          }
        } else if (data.type === "vote_throttled") {
          const g = goalsByName.get(data.goal);
          const thIid = typeof data.island_id === "number" ? data.island_id : getGoalIslandId(g);
          if (g && getGoalIslandId(g) === thIid && typeof data.index === "number") {
            const k = voteKey(g.name, g.generation, data.index);
            const v = g.votes && g.votes[data.index];
            const me = (savedUsername || nameInput.value || "").trim();
            if (v && me && Array.isArray(v.up_users) && v.up_users.includes(me)) {
              myVotes.set(k, 1);
            } else if (v && me && Array.isArray(v.down_users) && v.down_users.includes(me)) {
              myVotes.set(k, -1);
            } else {
              myVotes.set(k, 0);
            }
            if (data.goal === activeGoalName) updateVoteCards();
          }
          if (data.message) showThrottleNotice(data.message);
        } else if (data.type === "chat") {
          appendChat(data.username, data.message, data.timestamp);
          if (mobileNavChatDotEl && window.innerWidth < 768 && activeMobileTab !== "chat") {
            mobileNavChatDotEl.hidden = false;
          }
        } else if (data.type === "system") {
          appendSystem(data.message, data.timestamp);
        } else if (data.type === "cursor") {
          renderCursor(
            data.username,
            Number(data.x || 0),
            Number(data.y || 0),
            Boolean(data.visible),
            data.goal || ""
          );
        } else if (data.type === "cursor_leave") {
          removeCursor(data.username);
        } else if (data.type === "presence") {
          const users = data.users || [];
          renderUsers(users);
          const activeSet = new Set(users);
          for (const username of Array.from(remoteCursors.keys())) {
            if (!activeSet.has(username)) {
              removeCursor(username);
            }
          }
          maybeReclaimPreferredUsername(users);
        }
      }

      function maybeReclaimPreferredUsername(users) {
        if (!isConnected || socket?.readyState !== WebSocket.OPEN || pendingExplicitRename) return;
        if (!isDisambiguatedVariantOf(savedUsername, preferredUsername)) return;
        if (nameInput.value.trim() !== savedUsername || Date.now() - lastAutoReclaimAt <= 2000) return;
        const target = preferredUsername.toLowerCase();
        if (users.some((u) => String(u || "").toLowerCase() === target)) return;
        lastAutoReclaimAt = Date.now();
        socket.send(JSON.stringify({ type: "rename", username: preferredUsername }));
      }

      function canOpenSocket() {
        return !isPageUnloading && (!socket || (socket.readyState !== WebSocket.OPEN && socket.readyState !== WebSocket.CONNECTING));
      }

      async function connect(isReconnect = false) {
        if (connectInFlight || !canOpenSocket()) return;
        connectInFlight = true;
        try {
          await clientCidReady;
        } finally {
          connectInFlight = false;
        }
        if (!canOpenSocket()) return;
        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        const configuredHost = JSON.parse(document.getElementById("det-ws-host")?.textContent || "\"127.0.0.1\"") || "127.0.0.1";
        const wsHost = configuredHost === "0.0.0.0" ? window.location.hostname : configuredHost;
        const wsPort = String(JSON.parse(document.getElementById("det-ws-port")?.textContent || "8001") || 8001);
        const desiredName = (preferredUsername || savedUsername || nameInput.value || "").trim();
        const params = new URLSearchParams();
        if (desiredName) params.set("username", desiredName);
        if (clientCid) params.set("cid", clientCid);
        if (isReconnect || reusedReloadCid) params.set("reconnect", "1");
        params.set("lazy", "1");
        params.set("defer_adapters", "1");
        params.set("defer_lineage", "1");
        params.set("chat_limit", "25");
        const focusTarget = activeGoalName || initialGoal || "";
        if (focusTarget) params.set("focus", focusTarget);
        const preferredIsland = (focusTarget && selectedIslandByGoal.has(focusTarget))
          ? String(selectedIslandByGoal.get(focusTarget))
          : initialIslandRaw;
        if (preferredIsland !== "" && /^\d+$/.test(preferredIsland)) {
          params.set("island", preferredIsland);
        }
        if (isPrivateRoom && initialGoal) params.set("goal", initialGoal);
        if (isPrivateRoom && initialTask && initialTask !== "image") params.set("task", initialTask);
        if (isPrivateRoom && Object.keys(initialEnvParams).length > 0) {
          params.set("env_params", JSON.stringify(initialEnvParams));
        }
        if (isPrivateRoom && initialPop) params.set("pop", String(initialPop));
        if (isPrivateRoom && initialMinVotesExplicit) params.set("min_votes", String(initialMinVotes));
        if (isPrivateRoom && initialMaxVotes) params.set("max_votes", String(initialMaxVotes));
        if (isPrivateRoom && initialMutSigma) params.set("sigma", initialMutSigma.toFixed(2));
        if (isPrivateRoom) params.set("elite_frac", initialEliteFrac.toFixed(2));
        if (isPrivateRoom) params.set("crossover", initialCrossoverRate.toFixed(2));
        if (isPrivateRoom && initialBroodSize > 1) params.set("brood_size", String(initialBroodSize));
        if (evolveToken) params.set("evolve_token", evolveToken);
        if (supportsGzip) params.set("gzip", "1");
        const qs = params.toString() ? `?${params.toString()}` : "";
        const wsUrl = wsViaProxy
          ? `${proto}//${window.location.host}${basePath}/ws/chat/${roomName}/${qs}`
          : `${proto}//${wsHost}:${wsPort}/ws/chat/${roomName}/${qs}`;
        const ws = new WebSocket(wsUrl);
        socket = ws;
        ws.binaryType = "arraybuffer";
        let inboundQueue = Promise.resolve();

        ws.addEventListener("open", () => {
          if (socket !== ws || isPageUnloading) return;
          reusedReloadCid = false;
          hideReconnectOverlay();
          setConnected(true);
          startClientHeartbeat(ws);
          updateVoteCards();
        });

        ws.addEventListener("close", () => {
          if (socket === ws) {
            socket = null;
          }
          stopClientHeartbeat();
          for (const [, waiter] of Array.from(pendingWsGenomeHydrations.entries())) {
            waiter.resolve(false);
          }
          if (isPageUnloading) return;
          setConnected(false);
          for (const g of goalsByName.values()) {
            g.countdown_ms = 0;
            g.countdownDeadlineMs = 0;
            g._deadlinePerfMs = 0;
            g.evolving = false;
          }
          renderRoundStatus();
          updateVoteCards();
          clearAllCursors();
          scheduleReconnect();
        });

        ws.addEventListener("message", (event) => {
          if (socket !== ws || isPageUnloading) return;
          lastServerMsgAt = performance.now();
          const raw = event.data;
          if (typeof raw === "string" && raw.includes('"replaced"')) {
            try {
              const quick = JSON.parse(raw);
              if (quick && quick.type === "replaced") {
                rotateClientCidForDuplicateTab();
                return;
              }
            } catch {}
          }
          inboundQueue = inboundQueue
            .then(async () => {
              if (socket !== ws || isPageUnloading) return;
              const text = await decodeSocketPayload(raw);
              if (!text) return;
              await handleServerPayload(JSON.parse(text));
            })
            .catch((err) => console.error("WebSocket message failed", err));
        });
      }

      evoPanelEl.addEventListener("pointermove", (e) => {
        // Guard touch & throttle BEFORE getBoundingClientRect() -> eliminates 60-240Hz layout thrash!
        if (!isConnected || e.pointerType === "touch") return;
        const now = performance.now();
        if (now - lastCursorSentAt < 33) return;
        const rect = evoPanelEl.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        lastLocalCursor = { x, y };
        lastCursorSentAt = now;
        sendCursor(x, y, true);
      });

      evoPanelEl.addEventListener("pointerleave", () => {
        lastLocalCursor = null;
        if (!isConnected) return;
        sendCursor(0, 0, false);
      });

      const shareLinkBtn = document.getElementById("share-link-btn");
      if (shareLinkBtn) {
        shareLinkBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(window.location.href);
            shareLinkBtn.textContent = "Copied link!";
            setTimeout(() => { shareLinkBtn.textContent = "Share link"; }, 1600);
          } catch (_) {
            window.prompt("Copy private link:", window.location.href);
          }
        });
      }

      let stagedStrains = [];
      let stagedStrainSeq = 0;
      let isValidatingStrains = false;
      let isSubmittingRoom = false;

      function b64ToBytes(b64) {
        const bin = atob(b64);
        const out = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) {
          out[i] = bin.charCodeAt(i);
        }
        return out;
      }

      function defaultSubmitLabel() {
        return stagedStrains.length > 0
          ? `Seed & create room (${stagedStrains.length})`
          : "Create room";
      }

      function getNewRoomTaskSpec() {
        return getTaskSpec(newRoomTaskSelect ? newRoomTaskSelect.value : "image");
      }

      function syncSeedCapacityState() {
        const spec = getNewRoomTaskSpec();
        const minPop = spec.min_pop_size || 3;
        const maxPop = spec.max_pop_size || 1024;
        const rawPop = parseInt(newRoomPopInput.value, 10);
        const popInvalid = Number.isNaN(rawPop) || rawPop < minPop || rawPop > maxPop;
        const count = stagedStrains.length;

        if (popInvalid) {
          seedCapacityHintEl.textContent = `Population size for ${spec.label} must be between ${minPop} and ${maxPop}.`;
          seedCapacityHintEl.className = "seed-capacity-hint is-invalid";
          seedDropzoneEl.classList.add("is-invalid");
          newRoomSubmitBtn.disabled = true;
          if (!isSubmittingRoom) newRoomSubmitBtn.textContent = defaultSubmitLabel();
          return false;
        }

        if (count > rawPop) {
          const excess = count - rawPop;
          seedCapacityHintEl.textContent =
            `${count} uploaded — cannot exceed population size (${rawPop}). Increase population or remove ${excess}.`;
          seedCapacityHintEl.className = "seed-capacity-hint is-invalid";
          seedDropzoneEl.classList.add("is-invalid");
          newRoomSubmitBtn.disabled = true;
          if (!isSubmittingRoom) newRoomSubmitBtn.textContent = defaultSubmitLabel();
          return false;
        }

        seedDropzoneEl.classList.remove("is-invalid");
        const shardThreshold = spec.crowd_shard_threshold || 16;
        const shardSize = spec.crowd_shard_size || 4;
        if (count > 0) {
          const randomCount = rawPop - count;
          seedCapacityHintEl.textContent = randomCount > 0
            ? `${count} archived strain${count === 1 ? "" : "s"} + ${randomCount} random founder${randomCount === 1 ? "" : "s"} = ${rawPop} pop`
            : `${count} archived strain${count === 1 ? "" : "s"} (full ${rawPop} pop seeded)`;
          seedCapacityHintEl.className = "seed-capacity-hint is-seeded";
        } else if (spec.sim_phase_enabled && rawPop > shardThreshold) {
          seedCapacityHintEl.textContent =
            `Pop ${rawPop} > ${shardThreshold} · crowdsourced ${shardSize}-candidate shards enabled · optional strains (\u2264 ${rawPop})`;
          seedCapacityHintEl.className = "seed-capacity-hint is-seeded";
        } else {
          seedCapacityHintEl.textContent =
            `Optional · up to ${rawPop} archived strains (\u2264 ${rawPop} pop)`;
          seedCapacityHintEl.className = "seed-capacity-hint";
        }
        newRoomSubmitBtn.disabled = isValidatingStrains || isSubmittingRoom;
        if (!isSubmittingRoom) newRoomSubmitBtn.textContent = defaultSubmitLabel();
        return true;
      }

      const seedRecentWrapEl = document.getElementById("seed-recent-wrap");
      const seedRecentListEl = document.getElementById("seed-recent-list");
      const MAX_CLIENT_PT_BYTES = 128 * 1024;
      const MAX_CLIENT_POPULORA_PT_BYTES = 16 * 1024 * 1024;
      const MAX_CLIENT_ZIP_BYTES = 2 * 1024 * 1024;
      const MAX_CLIENT_TOTAL_BYTES = 4 * 1024 * 1024;

      function renderRecentDownloads() {
        if (!seedRecentWrapEl || !seedRecentListEl) return;
        seedRecentListEl.replaceChildren();
        if (!Array.isArray(recentDownloads) || recentDownloads.length === 0) {
          seedRecentWrapEl.hidden = true;
          return;
        }
        seedRecentWrapEl.hidden = false;
        const stagedFps = new Set(stagedStrains.map((s) => genomeFingerprint(s.genome)));
        recentDownloads.forEach((item) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "seed-recent-pill";
          const alreadyAdded = stagedFps.has(item.fp);
          const lowerLabel = String(item.label || "").toLowerCase();
          const matchedPrefix = Object.keys(taskSpecs)
            .sort((a, b) => b.length - a.length)
            .find((tid) => lowerLabel.startsWith(`${tid.toLowerCase()}_`));
          const itemTask =
            item.task ||
            (item.genome && item.genome.task) ||
            matchedPrefix ||
            (item.genome && item.genome.kind === "populora" ? "microduck" : "image");
          btn.disabled = alreadyAdded || isValidatingStrains || isSubmittingRoom;
          btn.title = alreadyAdded ? `${item.label} already staged` : `Stage ${item.label}.pt (${itemTask})`;

          const cvs = document.createElement("canvas");
          cvs.width = 20;
          cvs.height = 20;
          if (item.genome && item.genome.kind === "populora") renderPopuloraThumb(item.genome, cvs);
          else renderCppnToCanvas(item.genome, cvs, 20);
          btn.appendChild(cvs);

          const nameSpan = document.createElement("span");
          nameSpan.className = "seed-recent-pill-name";
          nameSpan.textContent = item.label;
          btn.appendChild(nameSpan);

          const tagSpan = document.createElement("span");
          tagSpan.className = "seed-recent-pill-tag";
          tagSpan.textContent = alreadyAdded ? "\u2713" : "+";
          btn.appendChild(tagSpan);

          btn.addEventListener("click", async () => {
            if (isValidatingStrains || isSubmittingRoom) return;
            try {
              if (stagedStrains.length === 0 && newRoomTaskSelect && itemTask !== newRoomTaskSelect.value) {
                newRoomTaskSelect.value = itemTask;
                applyTaskDefaults(itemTask, newRoomFormCtrls);
                syncSeedCapacityState();
              }
              const res = await fetch(`${basePath}/export/weights/`, {
                method: "POST",
                headers: {
                  "Content-Type": "application/json",
                  "X-CSRFToken": csrfToken,
                },
                body: JSON.stringify({
                  goal: item.goal || item.label,
                  task: itemTask,
                  generation: item.generation || 0,
                  index: item.index || 0,
                  genome: item.genome,
                }),
              });
              if (!res.ok) throw new Error("Could not export saved strain weights.");
              const blob = await res.blob();
              const ptFile = new File([blob], `${item.label}.pt`, {
                type: "application/octet-stream",
              });
              await stageUploadedFiles([ptFile]);
            } catch (err) {
              newRoomErrorEl.textContent = err.message || "Could not stage saved strain.";
              newRoomErrorEl.hidden = false;
            }
          });

          seedRecentListEl.appendChild(btn);
        });
      }

      function renderSeedTray() {
        seedTrayEl.replaceChildren();
        renderRecentDownloads();
        if (stagedStrains.length === 0) {
          seedTrayWrapEl.hidden = true;
          return;
        }
        seedTrayWrapEl.hidden = false;
        seedTrayTitleEl.textContent = `Archived founder strains (${stagedStrains.length})`;
        stagedStrains.forEach((item, idx) => {
          const chip = document.createElement("div");
          chip.className = "seed-chip";

          const cvs = document.createElement("canvas");
          cvs.width = 34;
          cvs.height = 34;
          if (item.genome && item.genome.kind === "populora") renderPopuloraThumb(item.genome, cvs);
          else renderCppnToCanvas(item.genome, cvs, 34);
          chip.appendChild(cvs);

          const meta = document.createElement("div");
          meta.className = "seed-chip-meta";
          const nameSpan = document.createElement("span");
          nameSpan.className = "seed-chip-name";
          nameSpan.title = item.label;
          nameSpan.textContent = item.label;
          const subSpan = document.createElement("span");
          subSpan.className = "seed-chip-sub";
          subSpan.textContent = `seed #${idx + 1}`;
          meta.appendChild(nameSpan);
          meta.appendChild(subSpan);
          chip.appendChild(meta);

          const rmBtn = document.createElement("button");
          rmBtn.type = "button";
          rmBtn.className = "seed-chip-remove";
          rmBtn.setAttribute("aria-label", `Remove ${item.label}`);
          rmBtn.title = "Remove strain";
          rmBtn.textContent = "\u00d7";
          rmBtn.addEventListener("click", () => {
            stagedStrains = stagedStrains.filter((s) => s.uid !== item.uid);
            newRoomErrorEl.hidden = true;
            renderSeedTray();
            syncSeedCapacityState();
          });
          chip.appendChild(rmBtn);

          seedTrayEl.appendChild(chip);
        });
      }

      async function stageUploadedFiles(fileList) {
        const files = Array.from(fileList || []).filter(Boolean);
        if (files.length === 0 || isValidatingStrains) return;

        const activeNewTask = newRoomTaskSelect ? newRoomTaskSelect.value : "image";
        const isPopUpload = isPopuloraTask(activeNewTask);
        let batchBytes = 0;
        for (const f of files) {
          const lower = (f.name || "").toLowerCase();
          const isZip = lower.endsWith(".zip");
          const cap = isPopUpload
            ? MAX_CLIENT_POPULORA_PT_BYTES
            : (isZip ? MAX_CLIENT_ZIP_BYTES : MAX_CLIENT_PT_BYTES);
          const capLabel = isPopUpload ? "16 MB" : (isZip ? "2 MB" : "128 KB");
          if (typeof f.size === "number" && f.size > cap) {
            newRoomErrorEl.textContent = `${f.name}: File exceeds the ${capLabel} size limit.`;
            newRoomErrorEl.hidden = false;
            return;
          }
          batchBytes += Number(f.size) || 0;
        }
        if (batchBytes > MAX_CLIENT_TOTAL_BYTES) {
          newRoomErrorEl.textContent = "Combined uploaded files exceed the 4 MB limit.";
          newRoomErrorEl.hidden = false;
          return;
        }

        isValidatingStrains = true;
        newRoomErrorEl.hidden = true;
        seedDropzoneMainEl.textContent = "Validating checkpoint compatibility...";
        syncSeedCapacityState();
        renderRecentDownloads();

        const formData = new FormData();
        formData.append("task", activeNewTask);
        formData.append("existing_count", String(stagedStrains.length));
        for (const f of files) {
          formData.append("weights", f, f.name);
        }

        try {
          const res = await fetch(`${basePath}/api/weights/validate/`, {
            method: "POST",
            headers: { "X-CSRFToken": csrfToken },
            body: formData,
          });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.ok || !Array.isArray(data.strains)) {
            throw new Error(data.error || "Incompatible or unreadable checkpoint file.");
          }
          for (const strain of data.strains) {
            const ptBytes = b64ToBytes(strain.pt_b64);
            const safeLabel = strain.label || "strain";
            const fileObj = new File([ptBytes], `${safeLabel}.pt`, {
              type: "application/octet-stream",
            });
            stagedStrains.push({
              uid: ++stagedStrainSeq,
              label: safeLabel,
              genome: strain.genome,
              file: fileObj,
            });
          }
          renderSeedTray();
        } catch (err) {
          newRoomErrorEl.textContent = err.message || "Could not validate weight file.";
          newRoomErrorEl.hidden = false;
        } finally {
          isValidatingStrains = false;
          seedDropzoneMainEl.innerHTML =
            "Drop downloaded <code>.pt</code> or <code>.zip</code> weights, or click to upload";
          syncSeedCapacityState();
          renderRecentDownloads();
        }
      }

      seedDropzoneEl.addEventListener("click", () => {
        if (!isValidatingStrains && !isSubmittingRoom) seedFileInput.click();
      });
      seedDropzoneEl.addEventListener("keydown", (e) => {
        if ((e.key === "Enter" || e.key === " ") && !isValidatingStrains && !isSubmittingRoom) {
          e.preventDefault();
          seedFileInput.click();
        }
      });
      seedFileInput.addEventListener("change", () => {
        if (seedFileInput.files && seedFileInput.files.length > 0) {
          stageUploadedFiles(seedFileInput.files);
        }
        seedFileInput.value = "";
      });
      ["dragenter", "dragover"].forEach((evtName) => {
        seedDropzoneEl.addEventListener(evtName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          seedDropzoneEl.classList.add("drag-over");
        });
      });
      ["dragleave", "drop"].forEach((evtName) => {
        seedDropzoneEl.addEventListener(evtName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          seedDropzoneEl.classList.remove("drag-over");
        });
      });
      seedDropzoneEl.addEventListener("drop", (e) => {
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          stageUploadedFiles(e.dataTransfer.files);
        }
      });
      seedClearBtn.addEventListener("click", () => {
        stagedStrains = [];
        newRoomErrorEl.hidden = true;
        renderSeedTray();
        syncSeedCapacityState();
      });
      function resolveTaskDefaultMaxVotes(spec) {
        return (typeof spec.default_max_votes === "number" && spec.default_max_votes > 0)
          ? spec.default_max_votes
          : initialMaxVotes;
      }

      function bindGoalFormListeners(taskSelect, ctrls, onPopInput = null) {
        if (ctrls.popInput) {
          ctrls.popInput.addEventListener("input", () => {
            ctrls.popTouched = true;
            if (taskSelect) {
              const spec = getTaskSpec(taskSelect.value);
              if (spec.sim_phase_enabled) {
                const pVal = parseInt(ctrls.popInput.value, 10);
                if (!Number.isNaN(pVal) && pVal >= 2) {
                  const fullRatio = Boolean(spec.default_pop_size && spec.default_min_votes >= spec.default_pop_size);
                  if (ctrls.minVotesInput && !ctrls.minVotesTouched) {
                    ctrls.minVotesInput.value = String(fullRatio ? pVal : Math.max(1, Math.round(pVal / 2)));
                  }
                  if (fullRatio && ctrls.maxVotesInput && !ctrls.maxVotesTouched) {
                    ctrls.maxVotesInput.value = String(Math.max(1, Math.min(256, pVal)));
                  }
                }
              }
            }
            if (onPopInput) onPopInput();
          });
        }
        if (ctrls.minVotesInput) ctrls.minVotesInput.addEventListener("input", () => { ctrls.minVotesTouched = true; });
        if (ctrls.maxVotesInput) ctrls.maxVotesInput.addEventListener("input", () => { ctrls.maxVotesTouched = true; });
        if (ctrls.eliteInput) ctrls.eliteInput.addEventListener("input", () => { ctrls.eliteTouched = true; });
      }

      bindGoalFormListeners(newRoomTaskSelect, newRoomFormCtrls, syncSeedCapacityState);
      if (newRoomTaskSelect) {
        newRoomTaskSelect.addEventListener("change", () => {
          applyTaskDefaults(newRoomTaskSelect.value, newRoomFormCtrls);
          const enableWorkerEl = document.getElementById("new-room-enable-worker");
          if (enableWorkerEl && newRoomTaskSelect.value === "external") {
            enableWorkerEl.checked = true;
          }
          syncSeedCapacityState();
        });
      }

      function openNewRoomModal() {
        ensureDeferredUiStyles();
        ensureFullTaskSpecs()
          .then(() => {
            if (!newRoomModalEl.hidden && newRoomTaskSelect && newRoomFormCtrls.envHyperparamsEl) {
              renderEnvHyperparamFields(newRoomTaskSelect.value, newRoomFormCtrls.envHyperparamsEl);
            }
          })
          .catch(() => {});
        newRoomErrorEl.hidden = true;
        newRoomModalEl.hidden = false;
        syncBodyModalLock();
        recentDownloads = loadRecentDownloads();
        renderRecentDownloads();
        applyTaskDefaults(newRoomTaskSelect ? newRoomTaskSelect.value : "image", newRoomFormCtrls);
        syncSeedCapacityState();
        if (!(window.matchMedia && window.matchMedia("(pointer: coarse)").matches)) {
          newRoomNameInput.focus();
        }
      }

      function closeNewRoomModal() {
        newRoomModalEl.hidden = true;
        newRoomErrorEl.hidden = true;
        isSubmittingRoom = false;
        syncSeedCapacityState();
        syncBodyModalLock();
      }

      newRoomBtn.addEventListener("click", openNewRoomModal);
      newRoomCloseBtn.addEventListener("click", closeNewRoomModal);
      newRoomCancelBtn.addEventListener("click", closeNewRoomModal);
      newRoomModalEl.addEventListener("click", (e) => {
        if (e.target === newRoomModalEl) closeNewRoomModal();
      });
      window.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && !newRoomModalEl.hidden) closeNewRoomModal();
      });

      newRoomForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const name = newRoomNameInput.value.trim();
        if (!name) {
          newRoomErrorEl.textContent = "Room name is required.";
          newRoomErrorEl.hidden = false;
          newRoomNameInput.focus();
          return;
        }
        const taskSpec = getNewRoomTaskSpec();
        const taskId = taskSpec.task || "image";
        const minPop = taskSpec.min_pop_size || 3;
        const maxPop = taskSpec.max_pop_size || 1024;
        if (!syncSeedCapacityState()) {
          const rawPop = parseInt(newRoomPopInput.value, 10);
          newRoomErrorEl.textContent = (Number.isNaN(rawPop) || rawPop < minPop || rawPop > maxPop)
            ? `Population size for ${taskSpec.label} must be between ${minPop} and ${maxPop}.`
            : `Uploaded strains (${stagedStrains.length}) cannot exceed total population size (${rawPop}).`;
          newRoomErrorEl.hidden = false;
          newRoomPopInput.focus();
          return;
        }

        const fallbackPop = taskSpec.kind === "control" ? (taskSpec.default_pop_size || 30) : initialPop;
        const pop = parsePopValue(newRoomPopInput, fallbackPop, maxPop, minPop);
        const taskDefaultMinVotes = taskSpec.default_min_votes > 0 ? taskSpec.default_min_votes : defaultMinVotes;
        const minVotes = parseMinVotesValue(newRoomMinVotesInput, taskDefaultMinVotes);
        const mv = parseMaxVotesValue(newRoomMaxVotesInput, resolveTaskDefaultMaxVotes(taskSpec));
        const sigma = parseSigmaValue(newRoomSigmaInput);
        const eliteFrac = parseEliteValue(newRoomEliteInput);
        const crossoverRate = parseCrossoverValue(newRoomCrossoverInput);
        const broodSize = parseBroodSizeValue(newRoomBroodInput);
        const islandCfgPayload = readIslandFormConfig("new-room");
        const description = newRoomDescriptionInput.value.trim();
        const envParams = collectEnvHyperparams(newRoomEnvHyperparamsEl);
        const enableWorkerInput = document.getElementById("new-room-enable-worker");
        const enableWorker = Boolean((enableWorkerInput && enableWorkerInput.checked) || taskId === "external");
        const createdPanel = document.getElementById("worker-created-panel");
        if (createdPanel) createdPanel.hidden = true;

        newRoomErrorEl.hidden = true;
        isSubmittingRoom = true;
        newRoomSubmitBtn.disabled = true;
        newRoomSubmitBtn.textContent = "Creating...";
        try {
          let res;
          if (stagedStrains.length > 0) {
            const formData = new FormData();
            formData.append("name", name);
            formData.append("task", taskId);
            if (Object.keys(envParams).length > 0) {
              formData.append("env_params", JSON.stringify(envParams));
            }
            formData.append("description", description);
            formData.append("population_size", String(pop));
            formData.append("min_votes", String(minVotes));
            formData.append("max_votes_per_user", String(mv));
            formData.append("mutation_sigma", sigma.toFixed(2));
            formData.append("elite_frac", eliteFrac.toFixed(2));
            formData.append("crossover_rate", crossoverRate.toFixed(2));
            formData.append("brood_size", String(broodSize));
            if (islandCfgPayload.num_islands > 1) {
              formData.append("island_config", JSON.stringify(islandCfgPayload));
            }
            if (enableWorker) formData.append("enable_worker", "true");
            for (const item of stagedStrains) {
              formData.append("weights", item.file, item.file.name);
            }
            res = await fetch(`${basePath}/api/rooms/`, {
              method: "POST",
              headers: { "X-CSRFToken": csrfToken },
              body: formData,
            });
          } else {
            res = await fetch(`${basePath}/api/rooms/`, {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": csrfToken,
              },
              body: JSON.stringify({
                name,
                task: taskId,
                env_params: Object.keys(envParams).length > 0 ? envParams : undefined,
                description,
                population_size: pop,
                min_votes: minVotes,
                max_votes_per_user: mv,
                mutation_sigma: sigma,
                elite_frac: eliteFrac,
                crossover_rate: crossoverRate,
                brood_size: broodSize,
                ...(islandCfgPayload.num_islands > 1 ? { island_config: islandCfgPayload, ...islandCfgPayload } : {}),
                enable_worker: enableWorker,
              }),
            });
          }
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.url) {
            throw new Error(data.error || "Could not create room.");
          }
          let targetUrl = data.url;
          if (stagedStrains.length === 0 && taskId === "image" && islandCfgPayload.num_islands <= 1) {
            const taskDefaultElite = typeof taskSpec.default_elite_frac === "number"
              ? taskSpec.default_elite_frac
              : initialEliteFrac;
            const qp = new URLSearchParams();
            if (pop !== initialPop) qp.set("pop", String(pop));
            qp.set("min_votes", String(minVotes));
            if (mv !== initialMaxVotes) qp.set("max_votes", String(mv));
            if (Math.abs(sigma - initialMutSigma) > 1e-6) qp.set("sigma", sigma.toFixed(2));
            if (Math.abs(eliteFrac - taskDefaultElite) > 1e-6) qp.set("elite_frac", eliteFrac.toFixed(2));
            if (Math.abs(crossoverRate - initialCrossoverRate) > 1e-6) qp.set("crossover", crossoverRate.toFixed(2));
            if (broodSize > 1) qp.set("brood_size", String(broodSize));
            const qs = qp.toString();
            if (qs) targetUrl += `?${qs}`;
          }
          if (data.worker_token && data.slug) {
            try {
              sessionStorage.setItem(`det_worker_token_${data.slug}`, data.worker_token);
            } catch {}
            if (createdPanel) {
              const cmdEl = document.getElementById("worker-created-cmd");
              const dlBtn = document.getElementById("worker-created-dl-btn");
              const enterBtn = document.getElementById("worker-created-enter-btn");
              const originUrl = window.location.origin + (basePath || "");
              if (cmdEl) {
                cmdEl.textContent = `Token: ${data.worker_token}  ·  uv run --with httpx python worker_${data.slug}.py --url ${originUrl} --token ${data.worker_token}`;
              }
              if (dlBtn) {
                dlBtn.onclick = () => {
                  window.open(`${basePath}/export/worker-script/?room=${encodeURIComponent(data.slug)}`, "_blank");
                };
              }
              if (enterBtn) {
                enterBtn.onclick = () => window.location.assign(targetUrl);
              }
              createdPanel.hidden = false;
              newRoomSubmitBtn.disabled = false;
              newRoomSubmitBtn.textContent = "Created";
              isSubmittingRoom = false;
              return;
            }
          }
          window.location.assign(targetUrl);
        } catch (err) {
          isSubmittingRoom = false;
          newRoomErrorEl.textContent = err.message || "Could not create room.";
          newRoomErrorEl.hidden = false;
          syncSeedCapacityState();
        }
      });

      bindGoalFormListeners(emptyTaskSelect, emptyFormCtrls);
      if (emptyTaskSelect) {
        applyTaskDefaults(emptyTaskSelect.value || initialTask, emptyFormCtrls);
        emptyTaskSelect.addEventListener("change", () => {
          applyTaskDefaults(emptyTaskSelect.value, emptyFormCtrls);
        });
      }
      if (addGoalBtn) {
        addGoalBtn.addEventListener("click", () => {
          addingExtraGoal = true;
          applyTaskDefaults(emptyTaskSelect ? emptyTaskSelect.value : initialTask, emptyFormCtrls);
          renderActiveGoal(false);
        });
      }
      if (emptyCancelBtn) {
        emptyCancelBtn.addEventListener("click", () => {
          addingExtraGoal = false;
          emptyCancelBtn.hidden = true;
          renderActiveGoal(false);
        });
      }

      if (emptyGoalForm) {
        emptyGoalForm.addEventListener("submit", (e) => {
          e.preventDefault();
          const goal = emptyGoalInput.value.trim();
          const taskId = emptyTaskSelect ? (emptyTaskSelect.value || "image") : "image";
          const spec = getTaskSpec(taskId);
          const fallbackPop = spec.kind === "control" ? (spec.default_pop_size || 30) : initialPop;
          const pop = parsePopValue(emptyPopInput, fallbackPop, spec.max_pop_size || 1024, spec.min_pop_size || 3);
          const taskDefaultMinVotes = spec.default_min_votes > 0 ? spec.default_min_votes : initialMinVotes;
          const minVotes = parseMinVotesValue(emptyMinVotesInput, taskDefaultMinVotes);
          const mv = parseMaxVotesValue(emptyMaxVotesInput, resolveTaskDefaultMaxVotes(spec));
          const sigma = parseSigmaValue(emptySigmaInput);
          const eliteFrac = parseEliteValue(emptyEliteInput);
          const crossoverRate = parseCrossoverValue(emptyCrossoverInput);
          const broodSize = parseBroodSizeValue(emptyBroodInput);
          const emptyIslandCfg = readIslandFormConfig("empty");
          if (emptyPopInput) emptyPopInput.value = String(pop);
          if (emptyMinVotesInput) emptyMinVotesInput.value = String(minVotes);
          if (emptyMaxVotesInput) emptyMaxVotesInput.value = String(mv);
          if (emptySigmaInput) emptySigmaInput.value = sigma.toFixed(2);
          if (emptyEliteInput) emptyEliteInput.value = eliteFrac.toFixed(2);
          if (emptyCrossoverInput) emptyCrossoverInput.value = crossoverRate.toFixed(2);
          if (emptyBroodInput) emptyBroodInput.value = String(broodSize);
          if (!goal || !socket || socket.readyState !== WebSocket.OPEN) return;
          const envParams = collectEnvHyperparams(emptyEnvHyperparamsEl);
          addingExtraGoal = false;
          if (emptyCancelBtn) emptyCancelBtn.hidden = true;
          socket.send(JSON.stringify({
            type: "create_goal",
            goal,
            task: taskId,
            env_params: Object.keys(envParams).length > 0 ? envParams : undefined,
            population_size: pop,
            min_votes: minVotes,
            max_votes_per_user: mv,
            mutation_sigma: sigma,
            elite_frac: eliteFrac,
            crossover_rate: crossoverRate,
            brood_size: broodSize,
            ...(emptyIslandCfg.num_islands > 1 ? { island_config: emptyIslandCfg, ...emptyIslandCfg } : {}),
          }));
          activeGoalName = goal;
          emptyGoalInput.value = "";
        });
      }

      if (sortStepsBtn && sortSlotBtn) {
        sortStepsBtn.addEventListener("click", () => {
          if (controlSortMode === "steps") return;
          controlSortMode = "steps";
          renderActiveGoal(true);
        });
        sortSlotBtn.addEventListener("click", () => {
          if (controlSortMode === "slot") return;
          controlSortMode = "slot";
          renderActiveGoal(true);
        });
      }

      if (lineageModeActiveBtn && lineageModeAllBtn && lineageToggleBtn) {
        lineageModeActiveBtn.addEventListener("click", () => {
          lineageFilter = "active";
          lineageCollapsed = false;
          try { localStorage.setItem("det_lineage_open", "1"); } catch {}
          lineageModeActiveBtn.classList.add("active");
          lineageModeAllBtn.classList.remove("active");
          renderLineageTree(goalsByName.get(activeGoalName));
        });
        lineageModeAllBtn.addEventListener("click", () => {
          lineageFilter = "all";
          lineageCollapsed = false;
          try { localStorage.setItem("det_lineage_open", "1"); } catch {}
          lineageModeAllBtn.classList.add("active");
          lineageModeActiveBtn.classList.remove("active");
          renderLineageTree(goalsByName.get(activeGoalName));
        });
        lineageToggleBtn.addEventListener("click", () => {
          lineageCollapsed = !lineageCollapsed;
          try { localStorage.setItem("det_lineage_open", lineageCollapsed ? "0" : "1"); } catch {}
          renderLineageTree(goalsByName.get(activeGoalName));
        });
        let lineageResizeRaf = 0;
        window.addEventListener("resize", () => {
          if (lineageResizeRaf) return;
          lineageResizeRaf = requestAnimationFrame(() => {
            lineageResizeRaf = 0;
            drawLineageEdges();
          });
        });
      }

      function setGridFilter(nextFilter) {
        gridFilter = nextFilter;
        tabAllBtn.classList.toggle("active", gridFilter === "all");
        tabUnvotedBtn.classList.toggle("active", gridFilter === "unvoted");
        lastJumpIdx = -1;
        const goal = goalsByName.get(activeGoalName);
        if (isSwipeViewActive(goal)) {
          renderSwipeDeck(goal, true);
          updateVoteCards();
          return;
        }
        if (isWindowedGrid(goal)) {
          setGoalGridPage(goal, 0);
          renderActiveGoal(true);
        } else {
          applyCardFilter(true);
          updateVoteCards();
        }
      }

      tabAllBtn.addEventListener("click", () => setGridFilter("all"));
      tabUnvotedBtn.addEventListener("click", () => setGridFilter("unvoted"));
      nextUnvotedBtn.addEventListener("click", () => scrollToNextUnvoted());

      if (evolveNowBtn) {
        evolveNowBtn.addEventListener("click", () => {
          const goal = goalsByName.get(activeGoalName);
          if (!canEvolveNow || !goal || goal.evolving || !socket || socket.readyState !== WebSocket.OPEN) {
            return;
          }
          evolveNowBtn.disabled = true;
          socket.send(JSON.stringify({
            type: "evolve_now",
            goal: activeGoalName,
            island_id: getGoalIslandId(goal),
          }));
        });
      }

      // ---- Archipelago Island Switcher, Overview Modal & Config Controls ----
      const archBarEl = document.getElementById("archipelago-bar");
      const archPillsEl = document.getElementById("arch-pills");
      const archStepperEl = document.getElementById("arch-stepper");
      const archPrevBtn = document.getElementById("arch-prev-btn");
      const archCurrentBtn = document.getElementById("arch-current-btn");
      const archCurrentLabelEl = document.getElementById("arch-current-label");
      const archNextBtn = document.getElementById("arch-next-btn");
      const archLoadingPillEl = document.getElementById("arch-loading-pill");
      const archInboxPillEl = document.getElementById("arch-inbox-pill");
      const archMetaEl = document.getElementById("arch-meta");
      const archOverviewBtn = document.getElementById("arch-overview-btn");
      const archOverviewLabelEl = document.getElementById("arch-overview-label");

      const islandsModalEl = document.getElementById("islands-modal");
      const islandsModalDialogEl = document.getElementById("islands-modal-dialog");
      const islandsModalTitleEl = document.getElementById("islands-modal-title");
      const islandsModalCloseBtn = document.getElementById("islands-modal-close");
      const islandsModalSummaryEl = document.getElementById("islands-modal-summary");
      const islandsModalPolicyEl = document.getElementById("islands-modal-policy");
      const islandsModalFlowEl = document.getElementById("islands-modal-flow");
      const islandsModalCopyBtn = document.getElementById("islands-modal-copy-btn");
      const islandsModalRebalanceBtn = document.getElementById("islands-modal-rebalance-btn");
      const islandsModalToolsEl = document.getElementById("islands-modal-tools");
      const islandsMapGridEl = document.getElementById("islands-map-grid");
      const islandsModalJumpForm = document.getElementById("islands-modal-jump");
      const islandsModalJumpInput = document.getElementById("islands-modal-jump-input");
      const islandsModalFootEl = document.getElementById("islands-modal-foot");
      const islandsPageInfoEl = document.getElementById("islands-page-info");
      const islandsPagePrevBtn = document.getElementById("islands-page-prev");
      const islandsPageNextBtn = document.getElementById("islands-page-next");
      const islandToastEl = document.getElementById("island-toast");

      const ISLAND_INLINE_MAX = 8;
      const ISLANDS_MODAL_LIMIT = 64;
      const SYMMETRIC_TOPOLOGIES = new Set(["ring_bidirectional", "torus_2d", "hypercube", "star_hub", "all_to_all"]);
      const ISLAND_TOPO_LABELS = {
        ring_cw: "Ring",
        ring_ccw: "Ring (CCW)",
        ring_bidirectional: "Bidirectional ring",
        torus_2d: "2D grid",
        hypercube: "Hypercube",
        star_hub: "Star hub",
        star_out: "Star outward",
        star_in: "Star inward",
        chain: "Chain",
        chain_reverse: "Reverse chain",
        random: "Random pairs",
        all_to_all: "All-to-all",
        custom: "Custom graph",
      };
      const ISLAND_SEL_LABELS = {
        elites: "elites",
        fuss: "FUSS",
        tournament: "tournament",
        diverse: "diverse",
        random: "random",
      };
      const ISLAND_REP_LABELS = {
        replace_worst: "weakest",
        replace_random: "random",
        swap_non_elite: "FUSS swap",
        crossover_inject: "hybrid",
      };

      let islandsModalGoal = "";
      let islandsModalOffset = 0;
      let islandsModalFilter = "all";
      let islandsModalMatchedTotal = 0;

      function formatIslandPolicy(ic, includeDirection = true) {
        const cfg = ic || {};
        const iv = Number(cfg.migration_interval ?? 5);
        const mc = Number(cfg.migration_count ?? 2);
        if (iv <= 0 || mc <= 0) return "Isolated (no migration)";
        const topoKey = cfg.migration_topology || "ring_cw";
        const baseTopo = ISLAND_TOPO_LABELS[topoKey] || topoKey;
        const dir = cfg.migration_direction || "forward";
        const dirSuffix = includeDirection && dir !== "forward" && !SYMMETRIC_TOPOLOGIES.has(topoKey)
          ? ` (${dir})`
          : "";
        const sel = ISLAND_SEL_LABELS[cfg.migrant_selection || "elites"] || cfg.migrant_selection || "elites";
        const rep = ISLAND_REP_LABELS[cfg.migrant_replacement || "replace_worst"] || cfg.migrant_replacement || "weakest";
        return `${baseTopo}${dirSuffix} \u00b7 ${mc} ${sel} \u2192 ${rep} every ${iv}g`;
      }

      function formatNeighborSummary(goal) {
        const nb = (goal && goal.island_neighbors) || {};
        const incoming = Array.isArray(nb.in) ? nb.in : [];
        const outgoing = Array.isArray(nb.out) ? nb.out : [];
        if (!incoming.length && !outgoing.length) return "";
        const iid = getGoalIslandId(goal);
        const inSet = new Set(incoming);
        const isSym = incoming.length > 0 && incoming.length === outgoing.length && outgoing.every((x) => inSet.has(x));
        if (isSym) {
          return `Peers: ${outgoing.map((p) => `#${p}`).join(", ")}`;
        }
        const parts = [];
        if (incoming.length) parts.push(`${incoming.map((s) => `#${s}`).join(", ")} \u2192`);
        parts.push(`#${iid}`);
        if (outgoing.length) parts.push(`\u2192 ${outgoing.map((d) => `#${d}`).join(", ")}`);
        return parts.join(" ");
      }

      function showIslandToast(text) {
        if (!islandToastEl || !text) return;
        islandToastEl.textContent = text;
        islandToastEl.hidden = false;
        if (islandToastTimer) clearTimeout(islandToastTimer);
        islandToastTimer = setTimeout(() => {
          islandToastEl.hidden = true;
        }, 3200);
      }

      function syncIslandUrl(islandId, numIslands) {
        try {
          const u = new URL(window.location.href);
          if (numIslands > 1) {
            u.searchParams.set("island", String(islandId));
          } else {
            u.searchParams.delete("island");
          }
          window.history.replaceState(null, "", u.toString());
        } catch {}
      }

      function mkEl(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
      }

      function switchToIsland(goalName, targetIslandId) {
        const g = goalsByName.get(goalName || activeGoalName);
        if (!g) return;
        const k = getGoalNumIslands(g);
        if (k <= 1 || !socket || socket.readyState !== WebSocket.OPEN) return;
        const clamped = ((Math.trunc(Number(targetIslandId)) % k) + k) % k;
        if (clamped === getGoalIslandId(g) && g.genomes_loaded && !g.island_loading) return;
        pendingIslandSwitch = { goal: g.name, islandId: clamped };
        selectedIslandByGoal.set(g.name, clamped);
        syncIslandUrl(clamped, k);
        clearAllCursors();
        if (archLoadingPillEl) {
          archLoadingPillEl.textContent = `Loading #${clamped}\u2026`;
          archLoadingPillEl.hidden = false;
        }
        socket.send(JSON.stringify({ type: "select_island", goal: g.name, island_id: clamped }));
      }

      function stepActiveIsland(delta) {
        const g = goalsByName.get(activeGoalName);
        if (g && getGoalNumIslands(g) > 1) switchToIsland(g.name, getGoalIslandId(g) + delta);
      }

      function requestRebalanceIsland(goalName) {
        const g = goalsByName.get(goalName || activeGoalName);
        if (!g || getGoalNumIslands(g) <= 1 || !socket || socket.readyState !== WebSocket.OPEN) return;
        if (archLoadingPillEl) {
          archLoadingPillEl.textContent = "Finding island\u2026";
          archLoadingPillEl.hidden = false;
        }
        socket.send(JSON.stringify({ type: "rebalance_island", goal: g.name }));
      }

      function renderArchipelagoUI(goal) {
        const numIsl = getGoalNumIslands(goal);
        if (!goal || numIsl <= 1) {
          if (archBarEl) archBarEl.hidden = true;
          document.title = baseDocumentTitle;
          if (goal) syncIslandUrl(0, 1);
          return;
        }
        const iid = getGoalIslandId(goal);
        const hue = String(islandHue(iid));
        const ic = goal.island_config || {};
        document.title = `Island #${iid} \u00b7 ${goal.name} \u00b7 ${baseDocumentTitle}`;
        syncIslandUrl(iid, numIsl);

        if (archBarEl) {
          archBarEl.style.setProperty("--island-hue", hue);
          archBarEl.hidden = false;
        }

        const useInlinePills = numIsl <= ISLAND_INLINE_MAX;
        if (archPillsEl) {
          archPillsEl.hidden = !useInlinePills;
          if (useInlinePills) {
            const stripById = new Map();
            if (Array.isArray(goal.island_strip)) {
              for (const s of goal.island_strip) {
                if (s && typeof s.id === "number") stripById.set(s.id, s);
              }
            }
            archPillsEl.replaceChildren();
            for (let i = 0; i < numIsl; i++) {
              const isCur = i === iid;
              const info = stripById.get(i);
              const genNum = isCur ? Number(goal.generation || 0) : Number((info && info.gen) || 0);
              const usersCnt = isCur
                ? Math.max(1, Number(goal.island_researchers || 1))
                : Number((info && info.users) || 0);

              const btn = mkEl("button", "arch-pill-btn" + (isCur ? " active" : ""));
              btn.type = "button";
              btn.role = "tab";
              btn.setAttribute("aria-selected", isCur ? "true" : "false");
              btn.style.setProperty("--island-hue", String(islandHue(i)));

              if (isCur) {
                btn.appendChild(mkEl("span", "island-dot"));
              } else if (usersCnt > 0) {
                const liveDot = mkEl("span", "arch-pill-live");
                liveDot.setAttribute("aria-hidden", "true");
                btn.appendChild(liveDot);
              }
              btn.appendChild(document.createTextNode(`#${i}`));
              if (genNum > 0) {
                btn.appendChild(mkEl("span", "arch-pill-gen", `g${genNum}`));
              }
              const userNote = usersCnt > 0 ? ` \u00b7 ${usersCnt} online` : "";
              btn.title = isCur
                ? `Current island: #${i} (Gen ${genNum}${userNote})`
                : `Switch to Island #${i} (Gen ${genNum}${userNote})`;
              btn.addEventListener("click", () => switchToIsland(goal.name, i));
              archPillsEl.appendChild(btn);
            }
          }
        }
        if (archStepperEl) {
          archStepperEl.hidden = useInlinePills;
          if (!useInlinePills && archCurrentLabelEl) {
            archCurrentLabelEl.textContent = `#${iid} / ${numIsl}`;
          }
        }
        if (archOverviewLabelEl) {
          archOverviewLabelEl.textContent = useInlinePills ? "Overview" : "All islands";
        }

        if (archMetaEl) {
          const here = Math.max(1, Number(goal.island_researchers || 1));
          const statsTotal = goal.archipelago_stats && typeof goal.archipelago_stats.total_researchers === "number"
            ? goal.archipelago_stats.total_researchers
            : null;
          const allR = Math.max(here, Number(goal.total_researchers ?? statsTotal ?? here));
          const occTxt = allR > here ? `${here} here \u00b7 ${allR} online` : `${here} online`;

          const iv = Number(ic.migration_interval ?? 5);
          const mc = Number(ic.migration_count ?? 2);
          const nextIn = iv > 0 ? (iv - (Number(goal.generation || 0) % iv)) : 0;
          const migTxt = iv > 0 && mc > 0 ? `migrates in ${nextIn}g` : "isolated";

          archMetaEl.textContent = `${occTxt} \u00b7 ${migTxt}`;
          const nbStr = formatNeighborSummary(goal);
          const sentN = Number(goal.migrants_sent || 0);
          const recvN = Number(goal.migrants_received || 0);
          const countStr = (sentN > 0 || recvN > 0) ? ` \u00b7 ${sentN} sent, ${recvN} received` : "";
          archMetaEl.title = `${formatIslandPolicy(ic)}${nbStr ? ` \u00b7 ${nbStr}` : ""}${countStr}`;
        }

        if (archInboxPillEl) {
          const inbox = Math.max(0, Number(goal.pending_immigrants || 0));
          archInboxPillEl.textContent = `+${inbox} arriving`;
          archInboxPillEl.hidden = inbox <= 0;
        }
        if (archLoadingPillEl) {
          const isLoading = Boolean(
            (pendingIslandSwitch && pendingIslandSwitch.goal === goal.name) || goal.island_loading === true
          );
          if (isLoading && pendingIslandSwitch) {
            archLoadingPillEl.textContent = `Loading #${pendingIslandSwitch.islandId}\u2026`;
          }
          archLoadingPillEl.hidden = !isLoading;
        }
      }

      async function requestIslandsOverview(offset = 0, filter = "all") {
        const g = goalsByName.get(activeGoalName);
        if (!g || getGoalNumIslands(g) <= 1) return;
        islandsModalGoal = g.name;
        islandsModalOffset = Math.max(0, Number(offset || 0));
        islandsModalFilter = String(filter || "all");
        if (socket && socket.readyState === WebSocket.OPEN) {
          socket.send(JSON.stringify({
            type: "islands_overview",
            goal: g.name,
            offset: islandsModalOffset,
            limit: ISLANDS_MODAL_LIMIT,
            filter: islandsModalFilter,
          }));
          return;
        }
        try {
          const qs = new URLSearchParams({
            goal: g.name,
            offset: String(islandsModalOffset),
            limit: String(ISLANDS_MODAL_LIMIT),
            filter: islandsModalFilter,
          });
          const res = await fetch(`${basePath}/api/rooms/${encodeURIComponent(roomName)}/islands/?${qs}`);
          const data = await res.json().catch(() => ({}));
          if (res.ok && data.ok) renderIslandsOverviewModal(data);
        } catch {}
      }

      function renderModalFlow(goalKey, curIid, nb) {
        if (!islandsModalFlowEl) return;
        islandsModalFlowEl.replaceChildren();
        const incoming = Array.isArray(nb && nb.in) ? nb.in : [];
        const outgoing = Array.isArray(nb && nb.out) ? nb.out : [];
        if (!incoming.length && !outgoing.length) return;

        const makeNbBtn = (target, label, title) => {
          const btn = mkEl("button", "island-flow-chip", label);
          btn.type = "button";
          btn.title = title;
          btn.addEventListener("click", () => {
            closeIslandsModal();
            switchToIsland(goalKey, target);
          });
          return btn;
        };
        const cur = mkEl("span", "island-flow-chip is-current", `#${curIid}`);
        cur.style.setProperty("--island-hue", String(islandHue(curIid)));

        const inSet = new Set(incoming);
        const isSym = incoming.length > 0 && incoming.length === outgoing.length && outgoing.every((x) => inSet.has(x));
        if (isSym) {
          islandsModalFlowEl.appendChild(cur);
          for (const peer of outgoing) {
            islandsModalFlowEl.appendChild(makeNbBtn(peer, `\u2194 #${peer}`, `Switch to neighbor Island #${peer}`));
          }
        } else {
          for (const src of incoming) {
            islandsModalFlowEl.appendChild(makeNbBtn(src, `\u2190 #${src}`, `Receives migrants from Island #${src} \u2014 click to visit`));
          }
          islandsModalFlowEl.appendChild(cur);
          for (const dst of outgoing) {
            islandsModalFlowEl.appendChild(makeNbBtn(dst, `#${dst} \u2192`, `Sends migrants to Island #${dst} \u2014 click to visit`));
          }
        }
      }

      function renderIslandsOverviewModal(data) {
        if (!islandsModalEl || !islandsMapGridEl) return;
        const goalKey = data.goal || activeGoalName;
        const g = goalsByName.get(goalKey);
        const curIid = g ? getGoalIslandId(g) : 0;
        const numIsl = Math.max(1, Number(data.num_islands || 1));
        const matched = Number(data.matched_total ?? numIsl);
        islandsModalMatchedTotal = matched;
        const offset = Number(data.offset || 0);
        const items = Array.isArray(data.items) ? data.items : [];
        const isLarge = numIsl > ISLAND_INLINE_MAX;

        if (islandsModalDialogEl) islandsModalDialogEl.classList.toggle("is-large", isLarge);
        if (islandsModalTitleEl) {
          islandsModalTitleEl.textContent = `${goalKey} \u00b7 Islands`;
        }
        if (islandsModalSummaryEl) {
          const perPop = Number(data.island_pop_size || (g && g.population_size) || 0);
          const totPop = Number(data.total_population_size || (numIsl * perPop));
          const resCnt = Number(data.total_researchers || 0);
          islandsModalSummaryEl.textContent = `${numIsl} islands \u00b7 ${perPop} per island (${totPop.toLocaleString()} total) \u00b7 ${resCnt} online`;
        }
        if (islandsModalPolicyEl) {
          islandsModalPolicyEl.textContent = formatIslandPolicy(data.island_config || (g && g.island_config));
        }
        renderModalFlow(goalKey, curIid, data.active_neighbors || (g && g.island_neighbors));

        if (islandsModalToolsEl) islandsModalToolsEl.hidden = !isLarge;
        if (islandsModalJumpInput) {
          islandsModalJumpInput.max = String(numIsl - 1);
          islandsModalJumpInput.placeholder = `0\u2013${numIsl - 1}`;
        }

        islandsMapGridEl.classList.toggle("is-cols-2", items.length === 2 || items.length === 4);
        islandsMapGridEl.classList.toggle("is-cols-3", items.length === 3);
        islandsMapGridEl.replaceChildren();
        if (!items.length) {
          islandsMapGridEl.appendChild(mkEl("div", "island-modal-empty", "No islands match this filter."));
        } else {
          for (const it of items) {
            const isYou = it.id === curIid;
            const tile = mkEl("button", "island-tile" + (isYou ? " is-you" : ""));
            tile.type = "button";
            tile.style.setProperty("--island-hue", String(islandHue(it.id)));

            const head = mkEl("div", "island-tile-head");
            const titleWrap = mkEl("span", "island-tile-title");
            titleWrap.append(mkEl("span", "island-dot"), document.createTextNode(`Island #${it.id}`));
            head.appendChild(titleWrap);
            if (isYou) {
              head.appendChild(mkEl("span", "island-current-tag", "Current"));
            }

            const rCnt = Number(it.researchers || 0);
            const row1 = mkEl("div", "island-tile-row");
            row1.appendChild(mkEl("span", "", `Gen ${it.generation || 0}`));
            const usersSpan = mkEl("span", "island-tile-users " + (rCnt > 0 ? "is-online" : "is-empty"));
            if (rCnt > 0) {
              const liveDot = mkEl("span", "arch-pill-live");
              liveDot.setAttribute("aria-hidden", "true");
              usersSpan.append(liveDot, document.createTextNode(`${rCnt} online`));
            } else {
              usersSpan.textContent = "Empty";
            }
            row1.appendChild(usersSpan);
            tile.append(head, row1);

            const phase = it.evolving ? "Evolving" : (it.phase === "simulating" ? "Simulating" : (it.phase === "brood" ? "Brood voting" : ""));
            const inb = Number(it.pending_immigrants || 0);
            const sentN = Number(it.migrants_sent || 0);
            const recvN = Number(it.migrants_received || 0);
            if (phase || inb > 0 || sentN > 0 || recvN > 0) {
              const row2 = mkEl("div", "island-tile-row is-subtle");
              row2.appendChild(mkEl("span", "", phase || "Voting"));
              if (inb > 0) {
                row2.appendChild(mkEl("span", "island-tile-arriving", `+${inb} arriving`));
              } else if (sentN > 0 || recvN > 0) {
                row2.appendChild(mkEl("span", "", `\u2191${sentN} \u2193${recvN}`));
              }
              tile.appendChild(row2);
            }

            tile.addEventListener("click", () => {
              closeIslandsModal();
              if (!isYou) switchToIsland(goalKey, it.id);
            });
            islandsMapGridEl.appendChild(tile);
          }
        }

        const needsPaging = matched > ISLANDS_MODAL_LIMIT || offset > 0;
        if (islandsModalFootEl) islandsModalFootEl.hidden = !needsPaging;
        if (islandsPageInfoEl) {
          islandsPageInfoEl.textContent = matched > 0
            ? `Showing ${offset + 1}\u2013${offset + items.length} of ${matched}`
            : "0 islands";
        }
        if (islandsPagePrevBtn) islandsPagePrevBtn.disabled = offset <= 0;
        if (islandsPageNextBtn) islandsPageNextBtn.disabled = offset + items.length >= matched;
      }

      async function openIslandsModal() {
        const g = goalsByName.get(activeGoalName);
        if (!islandsModalEl || !g || getGoalNumIslands(g) <= 1) return;
        await ensureDeferredUiStyles();
        if (islandsModalGoal !== g.name) {
          islandsModalOffset = 0;
          islandsModalFilter = "all";
          islandsModalEl.querySelectorAll("[data-island-filter]").forEach((b) => {
            b.classList.toggle("active", b.dataset.islandFilter === "all");
          });
        }
        islandsModalEl.hidden = false;
        syncBodyModalLock();
        requestIslandsOverview(islandsModalOffset, islandsModalFilter);
      }

      function closeIslandsModal() {
        if (islandsModalEl) islandsModalEl.hidden = true;
        syncBodyModalLock();
      }

      if (archOverviewBtn) archOverviewBtn.addEventListener("click", openIslandsModal);
      if (archCurrentBtn) archCurrentBtn.addEventListener("click", openIslandsModal);
      if (archPrevBtn) archPrevBtn.addEventListener("click", () => stepActiveIsland(-1));
      if (archNextBtn) archNextBtn.addEventListener("click", () => stepActiveIsland(1));
      if (islandsModalCloseBtn) islandsModalCloseBtn.addEventListener("click", closeIslandsModal);
      if (islandsModalEl) {
        islandsModalEl.addEventListener("click", (e) => {
          if (e.target === islandsModalEl) closeIslandsModal();
        });
        islandsModalEl.querySelectorAll("[data-island-filter]").forEach((btn) => {
          btn.addEventListener("click", () => {
            islandsModalFilter = btn.dataset.islandFilter || "all";
            islandsModalOffset = 0;
            islandsModalEl.querySelectorAll("[data-island-filter]").forEach((b) => b.classList.toggle("active", b === btn));
            requestIslandsOverview(0, islandsModalFilter);
          });
        });
      }
      if (islandsModalJumpForm && islandsModalJumpInput) {
        islandsModalJumpForm.addEventListener("submit", (e) => {
          e.preventDefault();
          const val = parseInt(islandsModalJumpInput.value, 10);
          if (Number.isNaN(val)) return;
          closeIslandsModal();
          switchToIsland(activeGoalName, val);
          islandsModalJumpInput.value = "";
        });
      }
      if (islandsModalRebalanceBtn) {
        islandsModalRebalanceBtn.addEventListener("click", () => {
          closeIslandsModal();
          requestRebalanceIsland(activeGoalName);
        });
      }
      if (islandsModalCopyBtn) {
        islandsModalCopyBtn.addEventListener("click", async () => {
          const g = goalsByName.get(activeGoalName);
          if (!g) return;
          const u = new URL(window.location.href);
          u.searchParams.set("goal", g.name);
          u.searchParams.set("island", String(getGoalIslandId(g)));
          try {
            await navigator.clipboard.writeText(u.toString());
            islandsModalCopyBtn.textContent = "Copied!";
            setTimeout(() => { islandsModalCopyBtn.textContent = "Copy link"; }, 1400);
          } catch {}
        });
      }
      if (islandsPagePrevBtn) {
        islandsPagePrevBtn.addEventListener("click", () => {
          requestIslandsOverview(Math.max(0, islandsModalOffset - ISLANDS_MODAL_LIMIT), islandsModalFilter);
        });
      }
      if (islandsPageNextBtn) {
        islandsPageNextBtn.addEventListener("click", () => {
          if (islandsModalOffset + ISLANDS_MODAL_LIMIT < islandsModalMatchedTotal) {
            requestIslandsOverview(islandsModalOffset + ISLANDS_MODAL_LIMIT, islandsModalFilter);
          }
        });
      }

      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && islandsModalEl && !islandsModalEl.hidden) {
          closeIslandsModal();
          return;
        }
        const tag = ((document.activeElement && document.activeElement.tagName) || "").toUpperCase();
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
        if (islandsModalEl && !islandsModalEl.hidden) return;
        if (e.key === "[" || e.key === "]") {
          const g = goalsByName.get(activeGoalName);
          if (!g || getGoalNumIslands(g) <= 1) return;
          e.preventDefault();
          stepActiveIsland(e.key === "]" ? 1 : -1);
        }
      });

      function readIslandFormConfig(prefix) {
        const numEl = document.getElementById(`${prefix}-num-islands`);
        const ivEl = document.getElementById(`${prefix}-mig-interval`);
        const cntEl = document.getElementById(`${prefix}-mig-count`);
        const selEl = document.getElementById(`${prefix}-mig-select`);
        const repEl = document.getElementById(`${prefix}-mig-replace`);
        const topoEl = document.getElementById(`${prefix}-mig-topo`);
        const dirEl = document.getElementById(`${prefix}-mig-dir`);
        const shardEl = document.getElementById(`${prefix}-shard-strategy`);
        const capEl = document.getElementById(`${prefix}-team-cap`);
        const edgesEl = document.getElementById(`${prefix}-mig-edges`);
        const parseIntSafe = (el, fallback, lo, hi) => {
          const v = parseInt(el && el.value, 10);
          return Math.max(lo, Math.min(hi, Number.isNaN(v) ? fallback : v));
        };
        const numIslands = parseIntSafe(numEl, 1, 1, 1024);
        const topo = (topoEl && topoEl.value) || "ring_cw";
        return {
          num_islands: numIslands,
          migration_interval: parseIntSafe(ivEl, 5, 0, 1000),
          migration_count: parseIntSafe(cntEl, 2, 0, 256),
          migrant_selection: (selEl && selEl.value) || "elites",
          migrant_replacement: (repEl && repEl.value) || "replace_worst",
          migration_topology: topo,
          migration_direction: SYMMETRIC_TOPOLOGIES.has(topo) ? "forward" : ((dirEl && dirEl.value) || "forward"),
          migration_edges: (edgesEl && edgesEl.value.trim()) || "",
          shard_strategy: (shardEl && shardEl.value) || "least_loaded",
          target_researchers_per_island: parseIntSafe(capEl, 1, 1, 64),
        };
      }

      function wireIslandFormControls(prefix, popInputEl) {
        const detailsEl = document.getElementById(`${prefix}-island-details`);
        const numEl = document.getElementById(`${prefix}-num-islands`);
        const activeWrap = document.getElementById(`${prefix}-island-active-wrap`);
        const ivEl = document.getElementById(`${prefix}-mig-interval`);
        const cntWrap = document.getElementById(`${prefix}-mig-count-wrap`);
        const cntEl = document.getElementById(`${prefix}-mig-count`);
        const topoEl = document.getElementById(`${prefix}-mig-topo`);
        const dirWrap = document.getElementById(`${prefix}-mig-dir-wrap`);
        const dirEl = document.getElementById(`${prefix}-mig-dir`);
        const edgesWrap = document.getElementById(`${prefix}-mig-edges-wrap`);
        const edgesEl = document.getElementById(`${prefix}-mig-edges`);
        const capLabel = document.getElementById(`${prefix}-island-capacity`);
        const selEl = document.getElementById(`${prefix}-mig-select`);
        const repEl = document.getElementById(`${prefix}-mig-replace`);
        const shardEl = document.getElementById(`${prefix}-shard-strategy`);
        const teamCapWrap = document.getElementById(`${prefix}-team-cap-wrap`);
        const presetBtns = detailsEl ? Array.from(detailsEl.querySelectorAll("[data-island-preset]")) : [];

        if (selEl && initialIslandConfig.migrant_selection) selEl.value = initialIslandConfig.migrant_selection;
        if (repEl && initialIslandConfig.migrant_replacement) repEl.value = initialIslandConfig.migrant_replacement;
        if (topoEl && initialIslandConfig.migration_topology) topoEl.value = initialIslandConfig.migration_topology;
        if (dirEl && initialIslandConfig.migration_direction) dirEl.value = initialIslandConfig.migration_direction;
        if (shardEl && initialIslandConfig.shard_strategy) shardEl.value = initialIslandConfig.shard_strategy;
        if (edgesEl && Array.isArray(initialIslandConfig.migration_edges) && initialIslandConfig.migration_edges.length) {
          edgesEl.value = initialIslandConfig.migration_edges.map((pair) => `${pair[0]}->${pair[1]}`).join(", ");
        }

        const sync = () => {
          const k = Math.max(1, Math.min(1024, parseInt(numEl && numEl.value, 10) || 1));
          const p = Math.max(3, parseInt(popInputEl && popInputEl.value, 10) || initialPop || 30);
          const iv = Math.max(0, parseInt(ivEl && ivEl.value, 10) || 0);
          const topo = (topoEl && topoEl.value) || "ring_cw";
          const shard = (shardEl && shardEl.value) || "least_loaded";

          if (capLabel) {
            capLabel.textContent = k > 1
              ? `${k} islands \u00b7 ${(k * p).toLocaleString()} total`
              : "Off (1 population)";
            capLabel.classList.toggle("is-active", k > 1);
          }
          if (activeWrap) activeWrap.hidden = k <= 1;
          for (const btn of presetBtns) {
            btn.classList.toggle("active", Number(btn.dataset.islandPreset) === k);
          }
          if (cntWrap && cntEl) {
            const isolated = iv <= 0;
            cntWrap.classList.toggle("is-disabled", isolated);
            cntEl.disabled = isolated;
          }
          if (edgesWrap) edgesWrap.hidden = topo !== "custom";
          if (dirWrap) dirWrap.hidden = SYMMETRIC_TOPOLOGIES.has(topo);
          if (teamCapWrap) teamCapWrap.hidden = !(shard === "pack_to_cap" || shard === "lagging_first");
        };

        for (const btn of presetBtns) {
          btn.addEventListener("click", () => {
            if (numEl) numEl.value = btn.dataset.islandPreset || "1";
            sync();
          });
        }
        if (numEl) numEl.addEventListener("input", sync);
        if (ivEl) ivEl.addEventListener("input", sync);
        if (popInputEl) popInputEl.addEventListener("input", sync);
        if (topoEl) topoEl.addEventListener("change", sync);
        if (shardEl) shardEl.addEventListener("change", sync);
        sync();
      }
      wireIslandFormControls("new-room", newRoomPopInput);
      wireIslandFormControls("empty", emptyPopInput);

      chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const text = chatInput.value.trim();
        if (!text || !socket || socket.readyState !== WebSocket.OPEN) return;
        socket.send(JSON.stringify({ type: "chat", message: text }));
        chatInput.value = "";
      });

      nameInput.addEventListener("input", () => syncNameDirty());

      nameForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const newName = nameInput.value.trim().slice(0, 24);
        if (!newName || newName === savedUsername) return;
        preferredUsername = newName;
        try { localStorage.setItem(PREFERRED_USERNAME_KEY, newName); } catch {}
        if (socket && socket.readyState === WebSocket.OPEN) {
          pendingExplicitRename = true;
          socket.send(JSON.stringify({ type: "rename", username: newName }));
        } else {
          savedUsername = newName;
        }
        syncNameDirty();
      });

      const fullscreenModalEl = document.getElementById("fullscreen-modal");
      const fsTitleEl = document.getElementById("fs-title");
      const fsSubEl = document.getElementById("fs-sub");
      const fsScoreEl = document.getElementById("fs-score");
      const fsUuidBadgeEl = document.getElementById("fs-uuid-badge");
      const fsCopyLinkBtn = document.getElementById("fs-copy-link-btn");
      const fsUpBtn = document.getElementById("fs-up-btn");
      const fsDownBtn = document.getElementById("fs-down-btn");
      const fsDlPtBtn = document.getElementById("fs-dl-pt-btn");

      let fsCurrentUuid = "";
      function syncFullscreenUuidUI(indUuid) {
        fsCurrentUuid = SHORT_UUID_RE.test(String(indUuid || "")) ? String(indUuid).toLowerCase() : "";
        if (fsUuidBadgeEl) {
          fsUuidBadgeEl.hidden = !fsCurrentUuid;
          if (fsCurrentUuid) {
            fsUuidBadgeEl.textContent = `#${fsCurrentUuid}`;
            fsUuidBadgeEl.title = `Copy direct researcher link (${individualPermalinkPath(fsCurrentUuid)})`;
          }
        }
        if (fsCopyLinkBtn) {
          fsCopyLinkBtn.hidden = !fsCurrentUuid;
        }
        try {
          const url = new URL(window.location.href);
          if (fsCurrentUuid) {
            url.searchParams.set("ind", fsCurrentUuid);
          } else {
            url.searchParams.delete("ind");
            if (/\/i\/[0-9a-f]{8}\/?$/i.test(url.pathname)) {
              url.pathname = (isPrivateRoom && roomName && roomName !== "lobby")
                ? `${basePath}/p/${encodeURIComponent(roomName)}/`
                : `${basePath}/`;
            }
          }
          window.history.replaceState(null, "", url.pathname + url.search + url.hash);
        } catch (_) {}
      }
      if (fsUuidBadgeEl) {
        fsUuidBadgeEl.addEventListener("click", () => {
          if (fsCurrentUuid) copyIndividualLink(fsCurrentUuid, fsUuidBadgeEl);
        });
      }
      if (fsCopyLinkBtn) {
        fsCopyLinkBtn.addEventListener("click", () => {
          if (fsCurrentUuid) copyIndividualLink(fsCurrentUuid, fsCopyLinkBtn);
        });
      }
      const fsDialogEl = document.getElementById("fs-dialog");
      const fsStageEl = document.getElementById("fs-stage");
      const fsCanvasPaneEl = document.getElementById("fs-canvas-pane");
      const fsNetworkPanelEl = document.getElementById("fs-network-panel");
      const fsViewSimBtn = document.getElementById("fs-view-sim-btn");
      const fsViewNetBtn = document.getElementById("fs-view-net-btn");
      const fsViewSplitBtn = document.getElementById("fs-view-split-btn");
      const fsDlBtn = document.getElementById("fs-dl-btn");
      const fsCloseBtn = document.getElementById("fs-close-btn");
      const fsPrevBtn = document.getElementById("fs-prev-btn");
      const fsNextBtn = document.getElementById("fs-next-btn");
      const fsCanvasEl = document.getElementById("fs-canvas");
      const fsGlCanvasEl = document.getElementById("fs-gl-canvas");
      const fsGlHintEl = document.getElementById("fs-gl-hint");
      let fsMujocoViewer = null;
      const hasWebGL2 = Boolean(fsGlCanvasEl && (() => {
        try {
          const c = document.createElement("canvas");
          const gl = c.getContext("webgl2");
          if (gl) gl.getExtension("WEBGL_lose_context")?.loseContext();
          return Boolean(gl);
        } catch { return false; }
      })());
      function isFsGlReady() {
        return Boolean(hasWebGL2 && fsGlCanvasEl && window.DetMujocoGL);
      }
      function setFsCanvasMode(use3d) {
        const active3d = Boolean(use3d && isFsGlReady());
        if (fsCanvasEl) fsCanvasEl.hidden = active3d;
        if (fsGlCanvasEl) {
          fsGlCanvasEl.hidden = !active3d;
          if (active3d && (fsGlCanvasEl.width !== FULLSCREEN_SIM_WIDTH || fsGlCanvasEl.height !== FULLSCREEN_SIM_HEIGHT)) {
            fsGlCanvasEl.width = FULLSCREEN_SIM_WIDTH;
            fsGlCanvasEl.height = FULLSCREEN_SIM_HEIGHT;
            fsGlCanvasEl.style.aspectRatio = `${FULLSCREEN_SIM_WIDTH} / ${FULLSCREEN_SIM_HEIGHT}`;
          }
        }
        if (fsGlHintEl) {
          fsGlHintEl.hidden = !active3d;
          if (active3d && window.matchMedia && window.matchMedia("(pointer: coarse)").matches) {
            fsGlHintEl.textContent = "3D MuJoCo \u00b7 drag to orbit \u00b7 pinch to zoom";
          }
        }
        return active3d;
      }
      function ensureFsMujocoViewer() {
        if (!isFsGlReady()) return null;
        if (!fsMujocoViewer) {
          fsMujocoViewer = new window.DetMujocoGL.DetMujocoViewer(fsGlCanvasEl);
        }
        return fsMujocoViewer.ready ? fsMujocoViewer : null;
      }
      const fsSimBarEl = document.getElementById("fs-sim-bar");
      const fsSimPlayBtn = document.getElementById("fs-sim-play-btn");
      const fsSimRestartBtn = document.getElementById("fs-sim-restart-btn");
      const fsSimSeedSelect = document.getElementById("fs-sim-seed-select");
      const fsSimNudgesEl = document.getElementById("fs-sim-nudges");
      const fsSimHeldoutBtn = document.getElementById("fs-sim-heldout-btn");
      const fsSimVideoBtn = document.getElementById("fs-sim-video-btn");
      const fsSimTelemetryEl = document.getElementById("fs-sim-telemetry");
      const fsHeldoutStatusEl = document.getElementById("fs-heldout-status");
      const fsVideoWrapEl = document.getElementById("fs-video-wrap");
      const fsVideoEl = document.getElementById("fs-video-el");
      const fsVideoCaptionEl = document.getElementById("fs-video-caption");
      const fsVideoDlEl = document.getElementById("fs-video-dl");
      const HELD_OUT_EVAL_SEEDS = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109];
      let fullscreenIdx = null;
      let fullscreenNode = null;
      let fsSimState = null;
      let fsViewMode = "sim"; // "sim" | "net" | "split"
      let fsNetInspector = null;
      let fsCurrentTarget = null; // { genome, taskId, topology }
      let fsNetLoadToken = 0;
      let fsNetRenderedSig = "";

      function ensureFsNetworkInspector() {
        if (!fsNetworkPanelEl || !window.DetNetworkViz) return null;
        if (!fsNetInspector) {
          fsNetInspector = new window.DetNetworkViz.NetworkInspector(fsNetworkPanelEl);
        } else if (fsNetInspector.root && !fsNetworkPanelEl.contains(fsNetInspector.root)) {
          fsNetworkPanelEl.replaceChildren(fsNetInspector.root);
        }
        return fsNetInspector;
      }

      function computeFsNetTargetSig(target, spec) {
        if (!target) return "";
        const dataObj = target.topology || target.genome;
        const isTopo = Boolean(target.topology);
        const hasPayload = isTopo || hasGenomePayload(target.genome);
        const fp = dataObj ? (getIndividualUuid(dataObj) || genomeFingerprint(dataObj)) : "";
        return `${target.taskId}|${isTopo ? "topo" : "genome"}|${hasPayload ? "1" : "0"}|${spec && spec.is_lean ? "lean" : "full"}|${fp}`;
      }

      function showFsNetworkPlaceholder(message, showRetry = false) {
        if (!fsNetworkPanelEl) return;
        const box = document.createElement("div");
        box.className = "det-nv-empty";
        const text = document.createElement("span");
        text.textContent = message;
        box.appendChild(text);
        if (showRetry) {
          const retryBtn = document.createElement("button");
          retryBtn.type = "button";
          retryBtn.className = "ghost";
          retryBtn.textContent = "Retry";
          retryBtn.addEventListener("click", () => {
            fsNetRenderedSig = "";
            syncFsViewLayout();
          });
          box.appendChild(retryBtn);
        }
        fsNetworkPanelEl.replaceChildren(box);
      }

      function upgradeFsSimRolloutForSplit(stateObj, forceUpgrade = false) {
        if (!stateObj || stateObj.loading || stateObj._actsUpgradeInFlight) return;
        const taskId = stateObj.taskId;
        if (isSceneTask(taskId)) {
          // Only re-simulate stride=1 + activations when Split view or explicit forceUpgrade requests it!
          // (Normal 3D Sim view now smoothly interpolates stride=2 poses via lerp/nlerp at 60 FPS.)
          const shouldUpgrade = (stateObj.pose_stride > 1 || !stateObj.stepActivations) &&
            getEffectiveSimMode(taskId) === "client" &&
            (forceUpgrade || fsViewMode === "split");
          if (!shouldUpgrade) return;
          stateObj._actsUpgradeInFlight = true;
          Promise.all([
            fetchTaskRollout(taskId, stateObj.genome, stateObj.seed, stateObj.max_steps, stateObj.nudgeTag || null, true, true, stateObj.env_params),
            ensureSceneVisualResources(taskId, stateObj.env_params),
          ])
            .then(([ro]) => {
              if (fsSimState === stateObj && ro && Array.isArray(ro.body_poses)) {
                const prevFrac = stateObj.body_poses.length > 1 ? stateObj.step / (stateObj.body_poses.length - 1) : 0;
                stateObj.body_poses = ro.body_poses;
                stateObj.pose_stride = ro.pose_stride || 1;
                stateObj.stepTrace = ro.stepTrace || null;
                stateObj.stepActivations = ro.stepActivations || null;
                stateObj.rolloutReturn = ro.return || stateObj.rolloutReturn;
                stateObj.terminated = Boolean(ro.terminated);
                stateObj.step = Math.min(ro.body_poses.length - 1, Math.round(prevFrac * Math.max(0, ro.body_poses.length - 1)));
                // Cache upgraded rollout back into simResultCache so reopening fullscreen doesn't re-simulate!
                const cachedEntry = getCachedControlEntry(taskId, stateObj.genome, stateObj.env_params);
                if (cachedEntry && cachedEntry.primary_rollout && !stateObj.nudgeTag && stateObj.seed === (cachedEntry.primary_rollout.seed ?? 0)) {
                  cachedEntry.primary_rollout = ro;
                }
                paintFsSceneFrame(stateObj);
                paintFsLiveNetworkStep(stateObj);
                renderFullscreenTelemetry(true);
              }
            })
            .catch(() => {})
            .finally(() => {
              stateObj._actsUpgradeInFlight = false;
            });
          return;
        }
        if (taskId === "lunarlander" || taskId === "snake") {
          const needsActs = !stateObj.stepActivations && (forceUpgrade || fsViewMode === "split") && getEffectiveSimMode(taskId) === "client";
          if (!needsActs) return;
          stateObj._actsUpgradeInFlight = true;
          fetchTaskRollout(taskId, stateObj.genome, stateObj.seed, stateObj.max_steps, stateObj.nudgeTag || null, true, false, stateObj.env_params || null)
            .then((ro) => {
              if (fsSimState === stateObj && ro && ro.stepActivations) {
                stateObj.stepActivations = ro.stepActivations;
                paintFsLiveNetworkStep(stateObj);
              }
            })
            .catch(() => {})
            .finally(() => {
              stateObj._actsUpgradeInFlight = false;
            });
          return;
        }
        if (taskId === "halfcheetah") {
          const needsGeoms = hasWebGL2 && !stateObj.geom_poses;
          const needsActs = !stateObj.stepActivations && (forceUpgrade || fsViewMode === "split") && getEffectiveSimMode("halfcheetah") === "client";
          if (!needsGeoms && !needsActs) return;
          stateObj._actsUpgradeInFlight = true;
          const glReady = hasWebGL2 ? ensureAssetScript(ASSET_URLS.mujocoGl).catch(() => {}) : Promise.resolve();
          Promise.all([
            fetchTaskRollout("halfcheetah", stateObj.genome, stateObj.seed, stateObj.max_steps, stateObj.nudgeTag || null, true, hasWebGL2),
            glReady,
          ])
            .then(([ro]) => {
              if (fsSimState === stateObj && ro) {
                if (ro.stepActivations) stateObj.stepActivations = ro.stepActivations;
                if (ro.geom_specs && ro.geom_poses) {
                  stateObj.geom_specs = ro.geom_specs;
                  stateObj.geom_poses = ro.geom_poses;
                  const cached = getCachedControlEntry("halfcheetah", stateObj.genome);
                  if (cached && cached.primary_rollout) {
                    cached.primary_rollout.geom_specs = ro.geom_specs;
                    cached.primary_rollout.geom_poses = ro.geom_poses;
                  }
                  paintFsCheetahFrame(stateObj);
                }
                paintFsLiveNetworkStep(stateObj);
              }
            })
            .catch(() => {})
            .finally(() => {
              stateObj._actsUpgradeInFlight = false;
            });
        }
      }

      function applyFsNetworkTarget(insp, target) {
        if (!insp || !target) return;
        const spec = getTaskSpec(target.taskId);
        const sig = computeFsNetTargetSig(target, spec);
        const wasMounted = Boolean(insp.root && fsNetworkPanelEl && fsNetworkPanelEl.contains(insp.root));
        if (!wasMounted && insp.root && fsNetworkPanelEl) {
          fsNetworkPanelEl.replaceChildren(insp.root);
        }
        if (sig !== fsNetRenderedSig || !insp.model) {
          insp.setData(target.topology || target.genome, spec);
          fsNetRenderedSig = sig;
        }
        if (fsViewMode === "split") {
          paintFsLiveNetworkStep(fsSimState);
          if (fsSimState) upgradeFsSimRolloutForSplit(fsSimState, true);
        } else {
          insp.updateActivations(null);
        }
      }

      function syncFsViewLayout() {
        if (!fsCurrentTarget) return;
        const { genome, taskId, topology } = fsCurrentTarget;
        const spec = getTaskSpec(taskId);
        const canSplit = spec.kind === "control" && taskId !== "external";
        if (!canSplit && fsViewMode === "split") fsViewMode = "sim";

        if (fsViewSimBtn) {
          fsViewSimBtn.textContent = canSplit ? "Simulation" : (taskId === "external" ? "Preview" : "Image");
          fsViewSimBtn.classList.toggle("active", fsViewMode === "sim");
        }
        if (fsViewNetBtn) fsViewNetBtn.classList.toggle("active", fsViewMode === "net");
        if (fsViewSplitBtn) {
          fsViewSplitBtn.hidden = !canSplit;
          fsViewSplitBtn.classList.toggle("active", fsViewMode === "split");
        }
        if (fsDialogEl) fsDialogEl.classList.toggle("is-wide", fsViewMode !== "sim");
        if (fsStageEl) fsStageEl.classList.toggle("has-split", fsViewMode === "split");
        if (fsCanvasPaneEl) fsCanvasPaneEl.hidden = fsViewMode === "net";
        if (fsNetworkPanelEl) fsNetworkPanelEl.hidden = fsViewMode === "sim";

        if (fsViewMode !== "sim") {
          const needsFullSpecs = !DetClientAssets.isLoaded("data", "fullTaskSpecs");
          const needsPayload = !topology && genome && !hasGenomePayload(genome) && Boolean(getIndividualUuid(genome)) && !genome._hydrateAttempted;
          const insp = !needsFullSpecs && !needsPayload ? ensureFsNetworkInspector() : null;
          if (insp) {
            fsNetLoadToken += 1;
            applyFsNetworkTarget(insp, fsCurrentTarget);
          } else if (fsNetworkPanelEl) {
            const loadToken = ++fsNetLoadToken;
            showFsNetworkPlaceholder("Loading network inspector...", false);
            const activeGoal = goalsByName.get(activeGoalName) || null;
            const hydratePromise = needsPayload
              ? (
                  fullscreenIdx !== null &&
                  activeGoal &&
                  Array.isArray(activeGoal.genomes) &&
                  activeGoal.genomes[fullscreenIdx] === genome
                    ? ensureFullGenomeHydrated(activeGoal, fullscreenIdx)
                    : ensureGenomeObjectHydrated(genome, activeGoal)
                ).then((hyd) => {
                  if (genome && !hasGenomePayload(genome)) {
                    genome._hydrateAttempted = true;
                  }
                  return hyd;
                })
              : Promise.resolve();
            Promise.all([
              ensureFullTaskSpecs().catch(() => {}),
              ensureNetworkViz(),
              hydratePromise,
            ]).then(() => {
              if (loadToken !== fsNetLoadToken || fullscreenModalEl.hidden || !fsCurrentTarget || fsViewMode === "sim") return;
              const readyInsp = ensureFsNetworkInspector();
              if (readyInsp) {
                fsNetRenderedSig = "";
                applyFsNetworkTarget(readyInsp, fsCurrentTarget);
              } else {
                showFsNetworkPlaceholder("Network inspector failed to initialize.", true);
              }
            }).catch((err) => {
              if (loadToken !== fsNetLoadToken || fullscreenModalEl.hidden || fsViewMode === "sim") return;
              showFsNetworkPlaceholder(
                `Unable to load network inspector${err && err.message ? `: ${err.message}` : "."}`,
                true
              );
            });
          }
        }
      }

      function setFsViewMode(mode) {
        fsViewMode = mode === "net" || mode === "split" ? mode : "sim";
        syncFsViewLayout();
      }

      if (fsViewSimBtn) fsViewSimBtn.addEventListener("click", () => setFsViewMode("sim"));
      if (fsViewNetBtn) fsViewNetBtn.addEventListener("click", () => setFsViewMode("net"));
      if (fsViewSplitBtn) fsViewSplitBtn.addEventListener("click", () => setFsViewMode("split"));

      function stopFullscreenSim() {
        if (fsSimState && fsSimState.raf) {
          cancelAnimationFrame(fsSimState.raf);
        }
        fsSimState = null;
      }

      function clearFullscreenMediaUI() {
        if (fsHeldoutStatusEl) {
          fsHeldoutStatusEl.hidden = true;
          fsHeldoutStatusEl.textContent = "";
        }
        if (fsVideoWrapEl) fsVideoWrapEl.hidden = true;
        if (fsVideoEl) {
          fsVideoEl.pause();
          fsVideoEl.removeAttribute("src");
          fsVideoEl.removeAttribute("poster");
          fsVideoEl.load();
        }
        if (fsSimVideoBtn) {
          fsSimVideoBtn.disabled = false;
          fsSimVideoBtn.textContent = "Render .mp4";
        }
      }

      function selectedFullscreenSeed() {
        if (!fsSimSeedSelect) return 0;
        const raw = fsSimSeedSelect.value;
        if (raw === "random") return Math.floor(Math.random() * 100000);
        const parsed = parseInt(raw, 10);
        return Number.isNaN(parsed) ? 0 : parsed;
      }

      let fsTelemetryParts = null;
      let fsTelemetryTaskId = null;
      let fsTelemetryLastPaint = 0;

      function ensureFullscreenTelemetryParts(taskId) {
        if (!fsSimTelemetryEl) return null;
        if (fsTelemetryParts && fsTelemetryTaskId === taskId) return fsTelemetryParts;
        fsTelemetryTaskId = taskId;
        fsSimTelemetryEl.replaceChildren();
        const spec = getTaskSpec(taskId);
        const fields = Array.isArray(spec.telemetry_fields) && spec.telemetry_fields.length
          ? spec.telemetry_fields
          : [
              { key: "step", label: "step" },
              { key: "x", label: "x" },
              { key: "theta", label: "\u03b8" },
              { key: "force", label: "F" },
              { key: "status", label: "" },
            ];
        const parts = {};
        for (const f of fields) {
          const span = document.createElement("span");
          if (f.label) span.appendChild(document.createTextNode(`${f.label} `));
          const strong = document.createElement("strong");
          span.appendChild(strong);
          fsSimTelemetryEl.appendChild(span);
          parts[f.key] = strong;
        }
        fsTelemetryParts = parts;
        return parts;
      }

      function renderFullscreenNudgeButtons(taskId) {
        if (!fsSimNudgesEl) return;
        const spec = getTaskSpec(taskId);
        const nudges = Array.isArray(spec.nudges) ? spec.nudges : [];
        fsSimNudgesEl.replaceChildren();
        nudges.forEach((n) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "ghost";
          if (n.id === "left") btn.id = "fs-sim-nudge-l";
          else if (n.id === "right") btn.id = "fs-sim-nudge-r";
          else btn.id = `fs-sim-nudge-${n.id}`;
          btn.title = n.title || n.label;
          btn.textContent = n.label;
          btn.addEventListener("click", () => applyFullscreenNudge(n.id));
          fsSimNudgesEl.appendChild(btn);
        });
      }

      function renderFullscreenTelemetry(force = false) {
        if (!fsSimTelemetryEl || !fsSimState) return;
        const now = performance.now();
        if (!force && now - fsTelemetryLastPaint < 90) return;
        fsTelemetryLastPaint = now;
        const parts = ensureFullscreenTelemetryParts(fsSimState.taskId);
        if (!parts) return;

        if (isSceneTask(fsSimState.taskId)) {
          const poseLen = Array.isArray(fsSimState.body_poses) ? fsSimState.body_poses.length : 0;
          const idx = Math.min(fsSimState.step || 0, Math.max(0, poseLen - 1));
          const stride = Math.max(1, Number(fsSimState.pose_stride || 1));
          const envStep = Math.min(fsSimState.max_steps, idx * stride);
          const trace = Array.isArray(fsSimState.stepTrace) && fsSimState.stepTrace.length
            ? (fsSimState.stepTrace[Math.min(idx, fsSimState.stepTrace.length - 1)] || null)
            : null;
          let dxVal = trace ? Number(trace[0] || 0) : 0;
          if (!trace && poseLen > 0 && fsSimState.body_poses[idx] && fsSimState.body_poses[0]) {
            dxVal = Number(fsSimState.body_poses[idx][0] || 0) - Number(fsSimState.body_poses[0][0] || 0);
          }
          const retVal = trace ? Number(trace[1] || 0) : Number(fsSimState.rolloutReturn || 0);
          const clearMmVal = trace ? Number(trace[2] || 0) : 0;
          const vxVal = trace ? Number(trace[3] || 0) : 0;
          const gaitVal = trace ? Number(trace[4] || 0) : 0;
          const status = fsSimState.loading
            ? "simulating..."
            : fsSimState.nudgeTag
              ? `nudge: ${fsSimState.nudgeTag}`
              : (fsSimState.terminated && envStep < fsSimState.max_steps)
                ? "fell"
                : (poseLen > 0 && idx >= poseLen - 1)
                  ? "done"
                  : fsSimState.playing
                    ? "live"
                    : "paused";
          if (parts.step) parts.step.textContent = `${envStep}/${fsSimState.max_steps}`;
          if (parts.ret) parts.ret.textContent = `${retVal >= 0 ? "+" : ""}${retVal.toFixed(1)}`;
          if (parts.dx) parts.dx.textContent = `${dxVal >= 0 ? "+" : ""}${dxVal.toFixed(2)}m`;
          if (parts.dist) parts.dist.textContent = `${dxVal.toFixed(1)}cm`;
          if (parts.vx) parts.vx.textContent = `${vxVal >= 0 ? "+" : ""}${vxVal.toFixed(2)}m/s`;
          if (parts.clear) parts.clear.textContent = `${clearMmVal.toFixed(1)}mm`;
          if (parts.lift) parts.lift.textContent = `${clearMmVal.toFixed(1)}mm`;
          if (parts.ssup) parts.ssup.textContent = `${Math.round(gaitVal)}%`;
          if (parts.feet) parts.feet.textContent = `${Math.round(gaitVal)}/4`;
          if (parts.grip) parts.grip.textContent = gaitVal >= 1.5 ? "pinched" : (gaitVal >= 0.5 ? "touch" : "open");
          if (parts.status) parts.status.textContent = status;
          return;
        }

        if (fsSimState.taskId === "lunarlander") {
          const frames = fsSimState.frames || [];
          const idx = Math.min(fsSimState.step || 0, Math.max(0, frames.length - 1));
          const f = frames[idx] || frames[0] || [];
          const restY = Number(fsSimState.helipad_y || (400 / 30 / 4)) + (18 / 30);
          const yVal = Number(f[1] || restY);
          const alt = Math.max(0, yVal - restY);
          const vy = Number(f[3] || 0);
          const deg = (Number(f[4] || 0) * 180.0) / Math.PI;
          const legL = Number(f[6] || 0) > 0.5;
          const legR = Number(f[7] || 0) > 0.5;
          const cumRet = Number(f[10] || 0);
          const isFinal = frames.length > 0 && idx >= frames.length - 1;
          const out = String(fsSimState.outcome || "flying");
          const status = fsSimState.loading
            ? "simulating..."
            : fsSimState.nudgeTag
              ? `nudge: ${fsSimState.nudgeTag}`
              : isFinal
                ? (out === "landed" ? "landed!" : out)
                : (fsSimState.playing ? "live" : "paused");
          if (parts.step) parts.step.textContent = `${idx}/${fsSimState.max_steps}`;
          if (parts.ret) parts.ret.textContent = `${cumRet >= 0 ? "+" : ""}${cumRet.toFixed(0)}`;
          if (parts.alt) parts.alt.textContent = `${alt.toFixed(1)}m`;
          if (parts.vy) parts.vy.textContent = `${vy >= 0 ? "+" : ""}${vy.toFixed(1)}`;
          if (parts.theta) parts.theta.textContent = `${deg >= 0 ? "+" : ""}${deg.toFixed(0)}\u00b0`;
          if (parts.legs) parts.legs.textContent = (legL && legR) ? "L+R" : (legL ? "L" : (legR ? "R" : "none"));
          if (parts.status) parts.status.textContent = status;
          return;
        }

        if (fsSimState.taskId === "snake") {
          const frames = fsSimState.frames || [];
          const idx = Math.min(fsSimState.step || 0, Math.max(0, frames.length - 1));
          const f = frames[idx] || frames[0] || [1, 0, 1, 0, 0, 0, 1, 0, 0];
          const dirNames = ["up", "right", "down", "left"];
          const dirIdx = ((Number(f[2] || 0) | 0) % 4 + 4) % 4;
          const cumRet = Number(f[3] || 0);
          const apples = Number(f[4] || 0);
          const slen = Number(f[6] || 1);
          const gridSz = Number(fsSimState.grid_size || 4);
          const isFinal = frames.length > 0 && idx >= frames.length - 1;
          const out = String(fsSimState.outcome || "playing");
          const status = fsSimState.loading
            ? "simulating..."
            : fsSimState.nudgeTag
              ? `nudge: ${fsSimState.nudgeTag}`
              : isFinal
                ? (out === "won" ? "board cleared!" : out)
                : (fsSimState.playing ? "live" : "paused");
          if (parts.step) parts.step.textContent = `${idx}/${fsSimState.max_steps}`;
          if (parts.ret) parts.ret.textContent = `${cumRet >= 0 ? "+" : ""}${cumRet.toFixed(2)}`;
          if (parts.apples) parts.apples.textContent = String(apples);
          if (parts.length) parts.length.textContent = `${slen}/${gridSz * gridSz}`;
          if (parts.dir) parts.dir.textContent = dirNames[dirIdx];
          if (parts.status) parts.status.textContent = status;
          return;
        }

        if (fsSimState.taskId === "halfcheetah") {
          const idx = fsSimState.step || 0;
          const frames = fsSimState.frames || [];
          const f = frames[idx] || frames[0] || [];
          const dx = frames.length ? Number(f[0] || 0) - Number(frames[0][0] || 0) : 0;
          const vx = fsSimState.vxTrace && idx > 0
            ? Number(fsSimState.vxTrace[Math.min(idx - 1, fsSimState.vxTrace.length - 1)] || 0)
            : 0;
          const up = Math.cos(Number(f[2] || 0));
          const status = fsSimState.loading
            ? "simulating..."
            : fsSimState.nudgeTag
              ? `nudge: ${fsSimState.nudgeTag}`
              : idx >= fsSimState.max_steps
                ? "done"
                : fsSimState.playing
                  ? "live"
                  : "paused";
          if (parts.step) parts.step.textContent = `${idx}/${fsSimState.max_steps}`;
          if (parts.dx) parts.dx.textContent = `${dx >= 0 ? "+" : ""}${dx.toFixed(2)}m`;
          if (parts.vx) parts.vx.textContent = `${vx >= 0 ? "+" : ""}${vx.toFixed(2)}m/s`;
          if (parts.upright) parts.upright.textContent = `${up.toFixed(2)}`;
          if (parts.status) parts.status.textContent = status;
          return;
        }

        const [x, , theta] = fsSimState.state || [0, 0, 0, 0];
        const deg = (theta * 180.0) / Math.PI;
        const status = fsSimState.terminated
          ? "fell"
          : (fsSimState.step >= fsSimState.max_steps ? "balanced!" : (fsSimState.playing ? "live" : "paused"));
        if (parts.step) parts.step.textContent = `${fsSimState.step}/${fsSimState.max_steps}`;
        if (parts.x) parts.x.textContent = `${x >= 0 ? "+" : ""}${x.toFixed(2)}m`;
        if (parts.theta) parts.theta.textContent = `${deg >= 0 ? "+" : ""}${deg.toFixed(1)}\u00b0`;
        if (parts.force) parts.force.textContent = `${fsSimState.lastForce >= 0 ? "+" : ""}${fsSimState.lastForce.toFixed(1)}N`;
        if (parts.status) parts.status.textContent = status;
      }

      function paintFsLiveNetworkStep(stateObj) {
        if (!fsNetInspector || fsViewMode !== "split" || !stateObj) return;
        if (stateObj.taskId === "cartpole" && stateObj.decoded && stateObj.state) {
          const obs = [
            stateObj.state[0] / CARTPOLE_X_THRESHOLD,
            stateObj.state[1] / 3.0,
            stateObj.state[2] / CARTPOLE_THETA_THRESHOLD,
            stateObj.state[3] / 3.0,
          ];
          const tr = forwardPolicyWithTrace(stateObj.decoded, obs);
          fsNetInspector.updateActivations(tr.activations);
          return;
        }
        if (isSceneTask(stateObj.taskId) && Array.isArray(stateObj.stepActivations) && stateObj.stepActivations.length) {
          const idx = Math.min(stateObj.step || 0, stateObj.stepActivations.length - 1);
          if (stateObj.stepActivations[idx]) {
            fsNetInspector.updateActivations(stateObj.stepActivations[idx]);
          }
          return;
        }
        if (stateObj.taskId === "lunarlander" && stateObj.frames && stateObj.frames.length) {
          const idx = Math.min(stateObj.step || 0, Math.max(0, stateObj.frames.length - 1));
          if (stateObj.stepActivations && stateObj.stepActivations[idx]) {
            fsNetInspector.updateActivations(stateObj.stepActivations[idx]);
          } else if (stateObj.decoded && window.DetLunarRenderer) {
            const f = stateObj.frames[idx];
            const obs = window.DetLunarRenderer.lunarlanderObs(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
            const tr = forwardPolicyWithTrace(stateObj.decoded, obs);
            fsNetInspector.updateActivations(tr.activations);
          }
          return;
        }
        if (stateObj.taskId === "snake" && stateObj.frames && stateObj.frames.length) {
          const idx = Math.min(stateObj.step || 0, Math.max(0, stateObj.frames.length - 1));
          if (stateObj.stepActivations && stateObj.stepActivations[idx]) {
            fsNetInspector.updateActivations(stateObj.stepActivations[idx]);
          } else if (stateObj.decoded && window.DetSnakeRenderer) {
            const obs = window.DetSnakeRenderer.snakeObsFromFrame(stateObj.frames[idx], stateObj.grid_size || 4);
            const tr = forwardPolicyWithTrace(stateObj.decoded, obs);
            fsNetInspector.updateActivations(tr.activations);
          }
          return;
        }
        if (stateObj.taskId === "halfcheetah" && stateObj.frames && stateObj.frames.length) {
          const idx = Math.min(stateObj.step || 0, Math.max(0, stateObj.frames.length - 1));
          if (stateObj.stepActivations && stateObj.stepActivations[idx]) {
            fsNetInspector.updateActivations(stateObj.stepActivations[idx]);
          } else if (stateObj.decoded) {
            const obs = cheetahObsFromFrames(stateObj.frames, idx, stateObj.dt, stateObj.phase_freq || 2.0);
            const tr = forwardPolicyWithTrace(stateObj.decoded, obs);
            fsNetInspector.updateActivations(tr.activations);
          }
        }
      }

      function paintFsLunarFrame(stateObj) {
        if (!stateObj || !stateObj.frames || !stateObj.frames.length) return;
        const idx = Math.min(stateObj.step || 0, stateObj.frames.length - 1);
        setFsCanvasMode(false);
        const roObj = {
          frames: stateObj.frames,
          terrain_x: stateObj.terrain_x || null,
          terrain_y: stateObj.terrain_y || null,
          heights: stateObj.terrain_y || stateObj.terrain || null,
          helipad_x1: stateObj.helipad_x1,
          helipad_x2: stateObj.helipad_x2,
          helipad_y: stateObj.helipad_y,
          steps: stateObj.frames.length - 1,
          pose_stride: stateObj.pose_stride || 1,
          outcome: stateObj.outcome,
        };
        if (window.DetLunarRenderer) {
          window.DetLunarRenderer.renderLunarLiveFrame(fsCanvasEl, roObj, idx, stateObj.max_steps);
        } else {
          ensureLunarRenderer().then(() => {
            if (fsSimState === stateObj && window.DetLunarRenderer) {
              window.DetLunarRenderer.renderLunarLiveFrame(fsCanvasEl, roObj, stateObj.step || 0, stateObj.max_steps);
            }
          }).catch(() => {});
        }
      }

      function paintFsSnakeFrame(stateObj) {
        if (!stateObj || !stateObj.frames || !stateObj.frames.length) return;
        const idx = Math.min(stateObj.step || 0, stateObj.frames.length - 1);
        setFsCanvasMode(false);
        const roObj = {
          grid_size: stateObj.grid_size || 4,
          frames: stateObj.frames,
          steps: stateObj.frames.length - 1,
          max_steps: stateObj.max_steps,
          outcome: stateObj.outcome,
        };
        if (window.DetSnakeRenderer) {
          window.DetSnakeRenderer.renderSnakeLiveFrame(fsCanvasEl, roObj, idx, stateObj.max_steps);
        } else {
          ensureSnakeRenderer().then(() => {
            if (fsSimState === stateObj && window.DetSnakeRenderer) {
              window.DetSnakeRenderer.renderSnakeLiveFrame(fsCanvasEl, roObj, stateObj.step || 0, stateObj.max_steps);
            }
          }).catch(() => {});
        }
      }

      function paintFsCheetahFrame(stateObj) {
        if (!stateObj || !stateObj.frames || !stateObj.frames.length) return;
        const idx = Math.min(stateObj.step || 0, stateObj.frames.length - 1);
        if (
          isFsGlReady() &&
          Array.isArray(stateObj.geom_specs) &&
          Array.isArray(stateObj.geom_poses) &&
          stateObj.geom_poses[idx]
        ) {
          const viewer = ensureFsMujocoViewer();
          if (viewer && setFsCanvasMode(true)) {
            const focusX = Number(stateObj.frames[idx][0] || 0);
            viewer.renderFrame(stateObj.geom_specs, stateObj.geom_poses[idx], focusX);
            return;
          }
        }
        setFsCanvasMode(false);
        if (window.DetCheetahRenderer) {
          window.DetCheetahRenderer.renderCheetahLiveFrame(fsCanvasEl, stateObj.frames, idx, stateObj.max_steps);
        } else {
          ensureCheetahRenderer().then(() => {
            if (fsSimState === stateObj && window.DetCheetahRenderer) {
              window.DetCheetahRenderer.renderCheetahLiveFrame(fsCanvasEl, stateObj.frames, stateObj.step || 0, stateObj.max_steps);
            }
          }).catch(() => {});
        }
      }

      function paintFsSceneFrame(stateObj) {
        if (!stateObj || !Array.isArray(stateObj.body_poses) || !stateObj.body_poses.length) return;
        const idx = Math.min(stateObj.step || 0, stateObj.body_poses.length - 1);
        const sceneKey = stateObj.sceneKey || resolveSceneKey(stateObj.taskId, stateObj.env_params);
        const pack = sceneVisualPackCache.get(sceneKey) || null;
        if (pack && isFsGlReady()) {
          const viewer = ensureFsMujocoViewer();
          if (viewer && setFsCanvasMode(true)) {
            viewer.renderSceneBodies(pack, stateObj.body_poses[idx]);
            return;
          }
        }
        setFsCanvasMode(false);
        if (window.DetMujocoGL && typeof window.DetMujocoGL.renderSceneCardLiveFrame === "function") {
          window.DetMujocoGL.renderSceneCardLiveFrame(
            fsCanvasEl,
            pack,
            { body_poses: stateObj.body_poses, pose_stride: stateObj.pose_stride || 1 },
            idx,
            stateObj.max_steps,
            stateObj.summary || null
          );
        }
      }

      const FULLSCREEN_ROLLOUT_ADAPTERS = {
        scene: {
          frameList: (s) => s.body_poses || [],
          frameMs: (s) => s.dt * Math.max(1, Number(s.pose_stride || 1)) * 1000,
          maxDelta: 3,
          includeGeoms: true,
          errMsg: "Browser WASM rollout failed.",
          prep: (s) => ensureSceneVisualResources(s.taskId, s.env_params || null),
          reset(s) {
            s.body_poses = [];
            s.pose_stride = 1;
            s.stepTrace = null;
            s.terminated = false;
          },
          apply(s, ro) {
            s.body_poses = ro.body_poses || [];
            s.pose_stride = ro.pose_stride || 1;
            s.stepTrace = ro.stepTrace || null;
            s.vxTrace = ro.vx_trace || [];
            s.rolloutReturn = ro.return || 0;
            s.terminated = Boolean(ro.terminated);
          },
          paint: paintFsSceneFrame,
        },
        lunarlander: {
          frameList: (s) => s.frames || [],
          frameMs: (s) => s.dt * 1000,
          maxDelta: 4,
          includeGeoms: false,
          errMsg: "Lunar Lander rollout failed.",
          prep: () => ensureLunarRenderer().catch(() => {}),
          reset(s) {
            s.frames = [];
            s.terrain = null;
            s.terrain_x = null;
            s.terrain_y = null;
            s.outcome = "flying";
            setFsCanvasMode(false);
          },
          apply(s, ro) {
            s.frames = ro.frames || [];
            s.terrain = ro.terrain || ro.terrain_y || null;
            s.terrain_x = ro.terrain_x || null;
            s.terrain_y = ro.terrain_y || ro.heights || null;
            s.helipad_x1 = ro.helipad_x1;
            s.helipad_x2 = ro.helipad_x2;
            s.helipad_y = ro.helipad_y;
            s.pose_stride = ro.pose_stride || 1;
            s.outcome = ro.outcome || "flying";
          },
          paint: paintFsLunarFrame,
        },
        snake: {
          frameList: (s) => s.frames || [],
          frameMs: (s) => s.dt * 1000,
          maxDelta: 2,
          includeGeoms: false,
          repaintOnWrap: true,
          errMsg: "Snake rollout failed.",
          prep: () => ensureSnakeRenderer().catch(() => {}),
          reset(s) {
            s.frames = [];
            s.outcome = "playing";
            setFsCanvasMode(false);
          },
          apply(s, ro) {
            s.grid_size = ro.grid_size || 4;
            s.max_steps = ro.max_steps || s.max_steps;
            s.frames = ro.frames || [];
            s.outcome = ro.outcome || "playing";
          },
          paint: paintFsSnakeFrame,
        },
        halfcheetah: {
          frameList: (s) => s.frames || [],
          frameMs: (s) => s.dt * 1000,
          maxDelta: 3,
          includeGeoms: hasWebGL2,
          errMsg: "HalfCheetah rollout failed.",
          prep: () => (hasWebGL2 ? ensureAssetScript(ASSET_URLS.mujocoGl).catch(() => {}) : Promise.resolve()),
          reset(s) {
            s.frames = [];
            s.vxTrace = [];
            s.geom_specs = null;
            s.geom_poses = null;
            setFsCanvasMode(false);
            if (window.DetCheetahRenderer) {
              window.DetCheetahRenderer.renderCheetahStaticCanvas(null, null, fsCanvasEl);
            }
          },
          apply(s, ro) {
            s.frames = ro.frames || [];
            s.vxTrace = ro.vx_trace || [];
            s.geom_specs = ro.geom_specs || null;
            s.geom_poses = ro.geom_poses || null;
          },
          paint: paintFsCheetahFrame,
        },
      };

      function getFullscreenRolloutAdapter(taskId) {
        return isSceneTask(taskId) ? FULLSCREEN_ROLLOUT_ADAPTERS.scene : (FULLSCREEN_ROLLOUT_ADAPTERS[taskId] || null);
      }

      function loadFullscreenRollout(stateObj, seed, nudgeId = null) {
        const adapter = getFullscreenRolloutAdapter(stateObj.taskId);
        if (!adapter) return;
        stateObj.loading = true;
        stateObj.nudgeTag = nudgeId || "";
        stateObj.stepActivations = null;
        stateObj.step = 0;
        stateObj.doneAtPerf = 0;
        adapter.reset(stateObj);
        renderFullscreenTelemetry(true);

        Promise.all([
          fetchTaskRollout(
            stateObj.taskId,
            stateObj.genome,
            seed,
            stateObj.max_steps,
            nudgeId,
            true,
            adapter.includeGeoms,
            stateObj.env_params || null
          ),
          adapter.prep(stateObj),
        ])
          .then(([ro]) => {
            if (fsSimState !== stateObj || !ro) return;
            stateObj.loading = false;
            stateObj.seed = seed;
            stateObj.stepActivations = ro.stepActivations || null;
            adapter.apply(stateObj, ro);
            stateObj.step = 0;
            stateObj.lastStepPerf = performance.now();
            adapter.paint(stateObj);
            paintFsLiveNetworkStep(stateObj);
            renderFullscreenTelemetry(true);
          })
          .catch((err) => {
            if (fsSimState !== stateObj) return;
            stateObj.loading = false;
            if (fsHeldoutStatusEl) {
              fsHeldoutStatusEl.style.color = "var(--err)";
              fsHeldoutStatusEl.textContent = err.message || adapter.errMsg;
              fsHeldoutStatusEl.hidden = false;
            }
            renderFullscreenTelemetry(true);
          });
      }

      function resetFullscreenEpisode(newSeed) {
        if (!fsSimState) return;
        const s = typeof newSeed === "number" ? newSeed : fsSimState.seed;
        fsSimState.seed = s;
        if (getFullscreenRolloutAdapter(fsSimState.taskId)) {
          loadFullscreenRollout(fsSimState, s, null);
          return;
        }
        fsSimState.step = 0;
        fsSimState.state = cartpoleReset(s);
        fsSimState.lastForce = 0;
        fsSimState.terminated = false;
        fsSimState.doneAtPerf = 0;
        fsSimState.lastStepPerf = performance.now();
        renderCartpoleLiveFrame(fsCanvasEl, fsSimState.state, 0, 0, fsSimState.max_steps);
        paintFsLiveNetworkStep(fsSimState);
        renderFullscreenTelemetry(true);
      }

      function syncFullscreenSeedSelect(taskId, genome, envParams = null) {
        if (!fsSimSeedSelect) return;
        const spec = getTaskSpec(taskId);
        const activeGoal = goalsByName.get(activeGoalName) || null;
        const baseSeeds = goalEvalSeeds(taskId, activeGoal) || spec.eval_seeds || [0, 1, 2];
        const effSeeds = effectiveSeedsForGenome(taskId, baseSeeds, genome, envParams, true);
        const prevVal = fsSimSeedSelect.value;
        fsSimSeedSelect.replaceChildren();
        effSeeds.forEach((s, idx) => {
          const opt = document.createElement("option");
          opt.value = String(s);
          opt.textContent = `Ep ${idx + 1} (s=${s})`;
          fsSimSeedSelect.appendChild(opt);
        });
        const randOpt = document.createElement("option");
        randOpt.value = "random";
        randOpt.textContent = "Random seed";
        fsSimSeedSelect.appendChild(randOpt);
        if (prevVal === "random" || effSeeds.some((s) => String(s) === prevVal)) {
          fsSimSeedSelect.value = prevVal;
        } else if (effSeeds.length) {
          fsSimSeedSelect.value = String(effSeeds[0]);
        }
      }

      function startFullscreenSim(genome, taskId, envParams = null) {
        stopFullscreenSim();
        clearFullscreenMediaUI();
        const spec = getTaskSpec(taskId);
        const maxSteps = spec.max_steps || CARTPOLE_MAX_STEPS;
        const dt = spec.dt || CARTPOLE_TAU;
        const sceneKey = resolveSceneKey(taskId, envParams);
        fsCanvasEl.width = FULLSCREEN_SIM_WIDTH;
        fsCanvasEl.height = FULLSCREEN_SIM_HEIGHT;
        fsCanvasEl.style.aspectRatio = `${FULLSCREEN_SIM_WIDTH} / ${FULLSCREEN_SIM_HEIGHT}`;
        if (fsSimBarEl) fsSimBarEl.hidden = false;
        if (fsSimPlayBtn) fsSimPlayBtn.textContent = "Pause";
        if (fsSimVideoBtn) fsSimVideoBtn.hidden = !(spec.supports_video && spec.allow_server_video !== false);
        renderFullscreenNudgeButtons(taskId);
        syncFullscreenSeedSelect(taskId, genome, envParams);

        const seed = selectedFullscreenSeed();
        const decoded = decodePolicyForTask(genome, taskId);
        const stateObj = {
          genome,
          decoded,
          taskId,
          env_params: envParams,
          sceneKey,
          seed,
          max_steps: maxSteps,
          dt,
          phase_freq: spec.phase_freq || 0,
          step: 0,
          state: taskId === "cartpole" ? cartpoleReset(seed) : null,
          lastForce: 0,
          terminated: false,
          frames: [],
          vxTrace: [],
          stepActivations: null,
          loading: false,
          nudgeTag: "",
          playing: true,
          doneAtPerf: 0,
          lastStepPerf: performance.now(),
          raf: 0,
        };
        fsSimState = stateObj;

        const fsAdapter = getFullscreenRolloutAdapter(taskId);
        if (fsAdapter) {
          const activeGoal = goalsByName.get(activeGoalName);
          const crowdFallback = isSceneTask(taskId) && activeGoal && goalTaskId(activeGoal) === taskId
            ? getCrowdTrustEntry(activeGoal.name, activeGoal.generation, genome)
            : null;
          const cached = getCachedControlEntry(taskId, genome, envParams) || crowdFallback;
          const ro0 = cached && cached.primary_rollout ? cached.primary_rollout : null;
          if (isSceneTask(taskId)) stateObj.summary = cached ? cached.summary : null;
          const hasFrames = Boolean(
            ro0 && (isSceneTask(taskId) ? Array.isArray(ro0.body_poses) : ro0.frames)
          );
          const seedMatches = (taskId === "lunarlander" || taskId === "snake")
            ? Boolean(ro0 && Number(ro0.seed) === Number(seed))
            : seed === (spec.eval_seeds?.[0] ?? 0);
          if (hasFrames && seedMatches) {
            stateObj.stepActivations = ro0.stepActivations || null;
            fsAdapter.apply(stateObj, ro0);
            if (isSceneTask(taskId)) {
              stateObj.rolloutReturn = ro0.return || (stateObj.summary ? stateObj.summary.primary_value : 0) || 0;
              ensureSceneVisualResources(taskId, envParams).then(() => {
                if (fsSimState === stateObj) fsAdapter.paint(stateObj);
              });
            }
            fsAdapter.paint(stateObj);
            paintFsLiveNetworkStep(stateObj);
            renderFullscreenTelemetry(true);
            if (isSceneTask(taskId)) {
              upgradeFsSimRolloutForSplit(stateObj, false);
            } else if (taskId === "halfcheetah") {
              if ((hasWebGL2 && !stateObj.geom_poses) || (!stateObj.stepActivations && fsViewMode === "split" && getEffectiveSimMode("halfcheetah") === "client")) {
                upgradeFsSimRolloutForSplit(stateObj, false);
              } else if (hasWebGL2 && stateObj.geom_poses && !isFsGlReady()) {
                ensureAssetScript(ASSET_URLS.mujocoGl).then(() => {
                  if (fsSimState === stateObj) paintFsCheetahFrame(stateObj);
                }).catch(() => {});
              }
            } else if (!stateObj.stepActivations && fsViewMode === "split" && getEffectiveSimMode(taskId) === "client") {
              upgradeFsSimRolloutForSplit(stateObj, false);
            }
          } else {
            loadFullscreenRollout(stateObj, seed, null);
          }
        } else {
          setFsCanvasMode(false);
          renderCartpoleLiveFrame(fsCanvasEl, stateObj.state, 0, 0, maxSteps);
          paintFsLiveNetworkStep(stateObj);
          renderFullscreenTelemetry(true);
        }

        function loop(now) {
          if (fsSimState !== stateObj || fullscreenModalEl.hidden) return;
          if (document.hidden) {
            stateObj.lastStepPerf = now;
            stateObj.raf = requestAnimationFrame(loop);
            return;
          }
          if (fsAdapter) {
            const frames = fsAdapter.frameList(stateObj);
            if (stateObj.playing && !stateObj.loading && frames.length > 0) {
              const lastIdx = frames.length - 1;
              if (stateObj.step >= lastIdx) {
                if (!stateObj.doneAtPerf) stateObj.doneAtPerf = now;
                else if (now - stateObj.doneAtPerf >= 1100) {
                  stateObj.doneAtPerf = 0;
                  stateObj.step = 0;
                  stateObj.lastStepPerf = now;
                  if (fsSimSeedSelect && fsSimSeedSelect.value === "random") {
                    loadFullscreenRollout(stateObj, selectedFullscreenSeed(), null);
                  } else if (fsAdapter.repaintOnWrap) {
                    fsAdapter.paint(stateObj);
                    paintFsLiveNetworkStep(stateObj);
                    renderFullscreenTelemetry(true);
                  }
                }
              } else {
                const frameMs = fsAdapter.frameMs(stateObj);
                const delta = Math.min(fsAdapter.maxDelta, Math.floor((now - stateObj.lastStepPerf) / frameMs));
                if (delta > 0) {
                  stateObj.lastStepPerf += delta * frameMs;
                  stateObj.step = Math.min(lastIdx, stateObj.step + delta);
                  fsAdapter.paint(stateObj);
                  paintFsLiveNetworkStep(stateObj);
                  renderFullscreenTelemetry();
                }
              }
            } else {
              stateObj.lastStepPerf = now;
            }
            stateObj.raf = requestAnimationFrame(loop);
            return;
          }

          if (stateObj.playing) {
            if (stateObj.terminated || stateObj.step >= stateObj.max_steps) {
              if (!stateObj.doneAtPerf) {
                stateObj.doneAtPerf = now;
              } else if (now - stateObj.doneAtPerf >= 900) {
                resetFullscreenEpisode(
                  fsSimSeedSelect && fsSimSeedSelect.value === "random"
                    ? selectedFullscreenSeed()
                    : stateObj.seed
                );
              }
            } else {
              const stepMs = CARTPOLE_TAU * 1000;
              const deltaSteps = Math.min(4, Math.floor((now - stateObj.lastStepPerf) / stepMs));
              if (deltaSteps > 0) {
                stateObj.lastStepPerf += deltaSteps * stepMs;
                for (let k = 0; k < deltaSteps; k++) {
                  if (stateObj.terminated || stateObj.step >= stateObj.max_steps) break;
                  const u = cartpolePolicyAction(stateObj.decoded, stateObj.state);
                  const res = cartpoleStep(stateObj.state, u);
                  stateObj.state = res.nextState;
                  stateObj.lastForce = res.force;
                  stateObj.step += 1;
                  stateObj.terminated = res.terminated;
                }
                renderCartpoleLiveFrame(
                  fsCanvasEl,
                  stateObj.state,
                  stateObj.lastForce,
                  stateObj.step,
                  stateObj.max_steps
                );
                paintFsLiveNetworkStep(stateObj);
                renderFullscreenTelemetry();
              }
            }
          } else {
            stateObj.lastStepPerf = now;
          }
          stateObj.raf = requestAnimationFrame(loop);
        }
        stateObj.raf = requestAnimationFrame(loop);
      }

      function renderFullscreenVotes() {
        if (fsCanvasEl) {
          fsCanvasEl.classList.toggle("is-swipeable", fullscreenIdx !== null && fullscreenNode === null);
        }
        if (fullscreenNode !== null) {
          fsScoreEl.textContent = "archive";
          fsScoreEl.className = "score-badge";
          fsUpBtn.disabled = true;
          fsDownBtn.disabled = true;
          fsPrevBtn.style.visibility = "hidden";
          fsNextBtn.style.visibility = "hidden";
          return;
        }
        if (fullscreenIdx === null) return;
        fsPrevBtn.style.visibility = "";
        fsNextBtn.style.visibility = "";
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !goal.genomes || fullscreenIdx >= goal.genomes.length) return;
        const v = goal.votes[fullscreenIdx] || { up: 0, down: 0, score: 0 };
        const mine = myVotes.get(voteKey(goal.name, goal.generation, fullscreenIdx)) || 0;
        const maxVotesPerUser = goal.max_votes_per_user || initialMaxVotes || 5;
        const simPhaseLocked = Boolean(goal.sim_phase_enabled && goal.phase === "simulating");
        const capBlocked = mine === 0 && countMyActiveVotes(goal) >= maxVotesPerUser;
        fsScoreEl.textContent = v.score > 0 ? `+${v.score}` : String(v.score);
        fsScoreEl.className = "score-badge" + (v.score > 0 ? " pos" : v.score < 0 ? " neg" : "");
        fsUpBtn.querySelector(".cnt").textContent = String(v.up);
        fsDownBtn.querySelector(".cnt").textContent = String(v.down);
        fsUpBtn.classList.toggle("active-up", mine === 1);
        fsDownBtn.classList.toggle("active-down", mine === -1);
        fsUpBtn.disabled = !isConnected || goal.evolving || simPhaseLocked || capBlocked;
        fsDownBtn.disabled = !isConnected || goal.evolving || simPhaseLocked || capBlocked;
      }

      function renderFullscreen() {
        if (fullscreenNode !== null) {
          const { goalName, node, taskOverride, envParamsOverride } = fullscreenNode;
          const nodeGoal = goalsByName.get(goalName);
          const taskId = nodeGoal ? goalTaskId(nodeGoal) : (taskOverride || "image");
          const envParams = (nodeGoal && nodeGoal.env_params) || envParamsOverride || null;
          const spec = getTaskSpec(taskId);
          const nodeUuid = getIndividualUuid(node);
          syncFullscreenUuidUI(nodeUuid);
          fsTitleEl.textContent = `${goalName} #${node.id}`;
          fsSubEl.textContent = `lineage gen ${node.gen ?? 0} (${node.op || "random"})`;
          fsCurrentTarget = { genome: node, taskId, topology: null };
          syncFsViewLayout();
          if (spec.kind === "control" && taskId !== "external") {
            if (!hasGenomePayload(node)) {
              stopFullscreenSim();
              clearFullscreenMediaUI();
              setFsCanvasMode(false);
              if (fsSimBarEl) fsSimBarEl.hidden = true;
              fsCanvasEl.width = FULLSCREEN_SIM_WIDTH;
              fsCanvasEl.height = FULLSCREEN_SIM_HEIGHT;
              fsCanvasEl.style.aspectRatio = `${FULLSCREEN_SIM_WIDTH} / ${FULLSCREEN_SIM_HEIGHT}`;
              if (node.kind === "populora") {
                renderPopuloraThumb(node, fsCanvasEl);
              } else {
                const ctx = fsCanvasEl.getContext("2d");
                ctx.fillStyle = "#09090b";
                ctx.fillRect(0, 0, fsCanvasEl.width, fsCanvasEl.height);
              }
              if (nodeUuid && !node._hydrateAttempted) {
                node._hydrateAttempted = true;
                ensureGenomeObjectHydrated(node, nodeGoal).then((hyd) => {
                  if (hyd && hasGenomePayload(hyd) && fullscreenNode && fullscreenNode.node === node) {
                    renderFullscreen();
                  }
                });
              }
            } else if (!fsSimState || fsSimState.genome !== node || fsSimState.taskId !== taskId) {
              startFullscreenSim(node, taskId, envParams);
            }
          } else {
            stopFullscreenSim();
            clearFullscreenMediaUI();
            setFsCanvasMode(false);
            if (fsSimBarEl) fsSimBarEl.hidden = true;
            fsCanvasEl.width = FULLSCREEN_CANVAS_SIZE;
            fsCanvasEl.height = FULLSCREEN_CANVAS_SIZE;
            fsCanvasEl.style.aspectRatio = "1 / 1";
            if (taskId === "external") {
              TaskRenderers.external.renderCard(node, fsCanvasEl, null);
            } else if (hasGenomePayload(node)) {
              renderCppnToCanvas(node, fsCanvasEl, FULLSCREEN_CANVAS_SIZE);
            } else {
              const fctx = fsCanvasEl.getContext("2d");
              fctx.fillStyle = "#09090b";
              fctx.fillRect(0, 0, fsCanvasEl.width, fsCanvasEl.height);
              if (nodeUuid && !node._hydrateAttempted) {
                node._hydrateAttempted = true;
                ensureGenomeObjectHydrated(node, nodeGoal).then((hyd) => {
                  if (hyd && hasGenomePayload(hyd) && fullscreenNode && fullscreenNode.node === node) {
                    renderFullscreen();
                  }
                }).catch(() => {});
              }
            }
          }
          renderFullscreenVotes();
          return;
        }
        if (fullscreenIdx === null) return;
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !goal.genomes || goal.genomes.length === 0) {
          closeFullscreen();
          return;
        }
        if (fullscreenIdx >= goal.genomes.length) {
          fullscreenIdx = goal.genomes.length - 1;
        }
        const idxSnap = fullscreenIdx;
        const genome = goal.genomes[fullscreenIdx];
        const indUuid = getIndividualUuid(genome);
        syncFullscreenUuidUI(indUuid);
        renderIndividualsPanel(goal);
        const taskId = goalTaskId(goal);
        const envParams = goal.env_params || null;
        const spec = getTaskSpec(taskId);
        const isCtrl = isControlGoal(goal);
        const cachedForFs = isCtrl && taskId !== "external"
          ? (getCachedControlEntry(taskId, genome, envParams) || getCrowdTrustEntry(goal.name, goal.generation, genome))
          : null;
        const needsImmediateHydrate = !hasGenomePayload(genome) && Boolean(indUuid) && (
          fsViewMode !== "sim" || !isCtrl || !(cachedForFs && cachedForFs.primary_rollout)
        );
        if (needsImmediateHydrate) {
          ensureFullGenomeHydrated(goal, idxSnap).then((hyd) => {
            if (hyd && hasGenomePayload(hyd) && fullscreenIdx === idxSnap && goalsByName.get(activeGoalName) === goal) {
              if (fsSimState && fsSimState.genome === genome && !fsSimState.body_poses) {
                stopFullscreenSim();
              }
              renderFullscreen();
            }
          });
        }
        const extEntry = taskId === "external"
          ? getExternalEvalEntry(goal.name, goal.generation, genome)
          : null;
        if (taskId === "external" && !extEntry && !genomeShaCache.has(genome)) {
          ensureGenomeSha256(genome).then(() => {
            if (fullscreenIdx !== null && goalsByName.get(activeGoalName) === goal) renderFullscreen();
          });
        }
        fsCurrentTarget = { genome, taskId, topology: extEntry && extEntry.topology ? extEntry.topology : null };
        syncFsViewLayout();

        fsTitleEl.textContent = `${goal.name} #${fullscreenIdx + 1}`;
        if (isCtrl && taskId !== "external") {
          const cached = getCachedControlEntry(taskId, genome, envParams) || getCrowdTrustEntry(goal.name, goal.generation, genome);
          const metricLabel = cached && cached.summary
            ? cached.summary.primary_display
            : (!hasGenomePayload(genome) ? "loading weights..." : "evaluating...");
          fsSubEl.textContent = `gen ${goal.generation} (${fullscreenIdx + 1}/${goal.genomes.length}) \u00b7 ${metricLabel}`;
          if (!hasGenomePayload(genome) && !(cached && cached.primary_rollout)) {
            stopFullscreenSim();
            clearFullscreenMediaUI();
            setFsCanvasMode(false);
            if (fsSimBarEl) fsSimBarEl.hidden = true;
            fsCanvasEl.width = FULLSCREEN_SIM_WIDTH;
            fsCanvasEl.height = FULLSCREEN_SIM_HEIGHT;
            fsCanvasEl.style.aspectRatio = `${FULLSCREEN_SIM_WIDTH} / ${FULLSCREEN_SIM_HEIGHT}`;
            renderPopuloraThumb(genome, fsCanvasEl);
          } else if (!fsSimState || fsSimState.genome !== genome || fsSimState.taskId !== taskId) {
            startFullscreenSim(genome, taskId, envParams);
          }
        } else if (taskId === "external") {
          stopFullscreenSim();
          clearFullscreenMediaUI();
          setFsCanvasMode(false);
          if (fsSimBarEl) fsSimBarEl.hidden = true;
          fsCanvasEl.width = FULLSCREEN_CANVAS_SIZE;
          fsCanvasEl.height = FULLSCREEN_CANVAS_SIZE;
          fsCanvasEl.style.aspectRatio = "1 / 1";
          const extLabel = extEntry && extEntry.summary ? extEntry.summary.primary_display : "awaiting worker";
          fsSubEl.textContent = `gen ${goal.generation} (${fullscreenIdx + 1}/${goal.genomes.length}) \u00b7 ${extLabel}`;
          TaskRenderers.external.renderCard(genome, fsCanvasEl, extEntry);
        } else {
          stopFullscreenSim();
          clearFullscreenMediaUI();
          setFsCanvasMode(false);
          if (fsSimBarEl) fsSimBarEl.hidden = true;
          fsCanvasEl.width = FULLSCREEN_CANVAS_SIZE;
          fsCanvasEl.height = FULLSCREEN_CANVAS_SIZE;
          fsCanvasEl.style.aspectRatio = "1 / 1";
          fsSubEl.textContent = `gen ${goal.generation} (${fullscreenIdx + 1}/${goal.genomes.length})`;
          renderCppnToCanvas(genome, fsCanvasEl, FULLSCREEN_CANVAS_SIZE);
        }
        renderFullscreenVotes();
      }

      function hydrateFullscreenSpecs() {
        ensureDeferredUiStyles();
        ensureFullTaskSpecs().then(() => {
          fsTelemetryParts = null;
          if (!fullscreenModalEl.hidden && fsSimState) {
            if (fsSimState.taskId === "halfcheetah" && hasGenomePayload(fsSimState.genome)) {
              fsSimState.decoded = decodePolicyForTask(fsSimState.genome, fsSimState.taskId);
            }
            renderFullscreenNudgeButtons(fsSimState.taskId);
            renderFullscreenTelemetry(true);
            paintFsLiveNetworkStep(fsSimState);
          }
        }).catch(() => {});
      }

      function openFullscreen(idx, initialView = "sim") {
        hydrateFullscreenSpecs();
        fullscreenNode = null;
        fullscreenIdx = idx;
        fsViewMode = initialView === "net" || initialView === "split" ? initialView : "sim";
        fullscreenModalEl.hidden = false;
        syncBodyModalLock();
        renderFullscreen();
      }

      function openFullscreenNode(goal, node, initialView = "sim") {
        hydrateFullscreenSpecs();
        fullscreenIdx = null;
        fullscreenNode = {
          goalName: goal.name || "Archive",
          taskOverride: goal.task || "",
          envParamsOverride: goal.env_params || null,
          node,
        };
        fsViewMode = initialView === "net" || initialView === "split" ? initialView : "sim";
        fullscreenModalEl.hidden = false;
        syncBodyModalLock();
        renderFullscreen();
      }

      function closeFullscreen() {
        fsNetLoadToken += 1;
        fsNetRenderedSig = "";
        stopFullscreenSim();
        clearFullscreenMediaUI();
        setFsCanvasMode(false);
        if (fsSimBarEl) fsSimBarEl.hidden = true;
        if (fsNetworkPanelEl) fsNetworkPanelEl.hidden = true;
        if (fsCanvasPaneEl) fsCanvasPaneEl.hidden = false;
        if (fsDialogEl) fsDialogEl.classList.remove("is-wide");
        if (fsStageEl) fsStageEl.classList.remove("has-split");
        fsCurrentTarget = null;
        fullscreenIdx = null;
        fullscreenNode = null;
        fullscreenModalEl.hidden = true;
        syncBodyModalLock();
        syncFullscreenUuidUI("");
        renderIndividualsPanel(goalsByName.get(activeGoalName));
      }

      if (fsSimPlayBtn) {
        fsSimPlayBtn.addEventListener("click", () => {
          if (!fsSimState) return;
          fsSimState.playing = !fsSimState.playing;
          fsSimState.lastStepPerf = performance.now();
          fsSimPlayBtn.textContent = fsSimState.playing ? "Pause" : "Play";
          renderFullscreenTelemetry(true);
        });
      }
      if (fsSimRestartBtn) {
        fsSimRestartBtn.addEventListener("click", () => {
          if (!fsSimState) return;
          fsSimState.playing = true;
          if (fsSimPlayBtn) fsSimPlayBtn.textContent = "Pause";
          resetFullscreenEpisode(selectedFullscreenSeed());
        });
      }
      if (fsSimSeedSelect) {
        fsSimSeedSelect.addEventListener("change", () => {
          if (!fsSimState) return;
          fsSimState.playing = true;
          if (fsSimPlayBtn) fsSimPlayBtn.textContent = "Pause";
          resetFullscreenEpisode(selectedFullscreenSeed());
        });
      }
      function applyFullscreenNudge(nudgeId) {
        if (!fsSimState) return;
        if (getFullscreenRolloutAdapter(fsSimState.taskId)) {
          loadFullscreenRollout(fsSimState, fsSimState.seed, nudgeId);
          return;
        }
        if (fsSimState.terminated) return;
        const direction = nudgeId === "left" ? -1 : 1;
        const [x, xDot, theta, thetaDot] = fsSimState.state;
        fsSimState.state = [x, xDot + direction * 0.35, theta, thetaDot + direction * 0.55];
        fsSimState.lastForce = direction * CARTPOLE_FORCE_MAG;
        renderCartpoleLiveFrame(
          fsCanvasEl,
          fsSimState.state,
          fsSimState.lastForce,
          fsSimState.step,
          fsSimState.max_steps
        );
        paintFsLiveNetworkStep(fsSimState);
        renderFullscreenTelemetry(true);
      }

      if (fsSimHeldoutBtn) {
        fsSimHeldoutBtn.addEventListener("click", async () => {
          if (!fsSimState || !fsHeldoutStatusEl) return;
          const targetGenome = fsSimState.genome;
          const targetTask = fsSimState.taskId;
          const targetEnv = fsSimState.env_params || null;
          const maxSteps = fsSimState.max_steps;
          fsSimHeldoutBtn.disabled = true;
          fsSimHeldoutBtn.textContent = "Testing...";
          try {
            const items = await evaluateControlGenomes(targetTask, [targetGenome], HELD_OUT_EVAL_SEEDS, targetEnv);
            if (!fsSimState || fsSimState.genome !== targetGenome) return;
            const res = items && items[0] ? items[0].summary : null;
            if (!res) throw new Error("Held-out evaluation returned no summary.");
            const spec = getTaskSpec(targetTask);
            fsHeldoutStatusEl.style.color = res.solved
              ? "var(--ok)"
              : (res.tier === "mid" ? "var(--gold)" : "var(--err)");
            if (isSceneTask(targetTask)) {
              const dists = res.distances_per_seed || [];
              const status = res.solved ? "SOLVED" : (res.tier === "mid" ? "Walking gait" : "Unconverged");
              fsHeldoutStatusEl.textContent =
                `10 held-out seeds: mean ${res.primary_display} · dist ${Number(res.mean_distance || 0).toFixed(2)}m · steps ${Number(res.mean_steps || 0).toFixed(0)}/${maxSteps} · ${status}${dists.length ? ` · [${dists.join(", ")}]` : ""}`;
            } else if (targetTask === "snake") {
              const applesList = res.apples_per_seed || [];
              const wonCnt = Number(res.won_count || 0);
              const nSeeds = applesList.length || HELD_OUT_EVAL_SEEDS.length;
              const status = res.solved
                ? `SOLVED (${wonCnt}/${nSeeds} board clears)`
                : (Number(res.mean_apples || 0) >= 2.0 ? `Foraging (${Number(res.mean_apples || 0).toFixed(1)} apples avg)` : "Unconverged");
              fsHeldoutStatusEl.textContent =
                `10 held-out seeds: mean ${res.primary_display} · max ${Number(res.max_apples || 0)} apples · ${status} · apples=[${applesList.join(", ")}]`;
            } else if (targetTask === "lunarlander") {
              const rets = res.returns_per_seed || [];
              const landed = Number(res.landed_count || 0);
              const nSeeds = rets.length || HELD_OUT_EVAL_SEEDS.length;
              const status = res.solved
                ? `SOLVED (${landed}/${nSeeds} soft landings on pad)`
                : (landed > 0 ? `Partial (${landed}/${nSeeds} landings)` : "Unconverged");
              fsHeldoutStatusEl.textContent =
                `10 held-out seeds: mean ${res.primary_display} · min ${Number(res.min_return || 0) >= 0 ? "+" : ""}${Math.round(Number(res.min_return || 0))} · ${status} · [${rets.join(", ")}]`;
            } else if (targetTask === "halfcheetah") {
              const dists = res.distances_per_seed || [];
              const status = res.solved ? "SOLVED (mean >= 8.0m upright)" : (res.tier === "mid" ? "Partial gait" : "Unconverged");
              fsHeldoutStatusEl.textContent =
                `10 held-out seeds: mean ${res.primary_display} · min ${Number(res.min_distance || 0).toFixed(2)}m · up=${Number(res.mean_upright || 0).toFixed(2)} · ${status} · [${dists.join(", ")}]`;
            } else {
              const status = res.solved
                ? "SOLVED (all 10 unseen initial states >= 490/500)"
                : (res.mean_steps >= 200 ? "Partial balance — keep selecting top balancers" : "Unconverged");
              fsHeldoutStatusEl.textContent =
                `10 held-out seeds: mean ${res.mean_steps}/${maxSteps} · min ${res.min_steps}/${maxSteps} · ${status} · [${(res.perSeed || []).join(", ")}]`;
            }
            fsHeldoutStatusEl.hidden = false;
          } catch (err) {
            fsHeldoutStatusEl.style.color = "var(--err)";
            fsHeldoutStatusEl.textContent = err.message || "Held-out check failed.";
            fsHeldoutStatusEl.hidden = false;
          } finally {
            fsSimHeldoutBtn.disabled = false;
            fsSimHeldoutBtn.textContent = "Test 10 Held-Out";
          }
        });
      }

      if (fsSimVideoBtn) {
        fsSimVideoBtn.addEventListener("click", async () => {
          if (!fsSimState) return;
          const targetGenome = fsSimState.genome;
          const targetTask = fsSimState.taskId;
          const targetSeed = fsSimState.seed;
          fsSimVideoBtn.disabled = true;
          fsSimVideoBtn.textContent = "Rendering...";
          try {
            const res = await fetch(`${basePath}/api/render/video/`, {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-CSRFToken": csrfToken,
              },
              body: JSON.stringify({
                task: targetTask,
                genome: targetGenome,
                seed: targetSeed,
              }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok || !data.ok || !data.video_url) {
              throw new Error(data.error || "Could not render MP4 video.");
            }
            if (!fsSimState || fsSimState.genome !== targetGenome) return;
            fsVideoEl.poster = data.poster_url || "";
            fsVideoEl.src = data.video_url;
            fsVideoDlEl.href = data.video_url;
            const distText = typeof data.distance === "number" ? ` · dist=${data.distance.toFixed(2)}m` : "";
            fsVideoCaptionEl.textContent =
              `Server MP4 · seed=${data.seed} · ${data.steps}/${fsSimState.max_steps} steps${distText} · return=${data.return}`;
            fsVideoWrapEl.hidden = false;
            fsVideoEl.play().catch(() => {});
          } catch (err) {
            if (fsHeldoutStatusEl) {
              fsHeldoutStatusEl.style.color = "var(--err)";
              fsHeldoutStatusEl.textContent = err.message || "MP4 render failed.";
              fsHeldoutStatusEl.hidden = false;
            }
          } finally {
            if (fsSimVideoBtn) {
              fsSimVideoBtn.disabled = false;
              fsSimVideoBtn.textContent = "Render .mp4";
            }
          }
        });
      }

      fsCloseBtn.addEventListener("click", closeFullscreen);
      fullscreenModalEl.addEventListener("click", (e) => {
        if (e.target === fullscreenModalEl) closeFullscreen();
      });
      fsUpBtn.addEventListener("click", () => {
        const goal = goalsByName.get(activeGoalName);
        if (goal && fullscreenIdx !== null) sendVote(goal, fullscreenIdx, 1);
      });
      fsDownBtn.addEventListener("click", () => {
        const goal = goalsByName.get(activeGoalName);
        if (goal && fullscreenIdx !== null) sendVote(goal, fullscreenIdx, -1);
      });
      function triggerFullscreenDownload(format) {
        if (fullscreenNode !== null) {
          const parentGoal = goalsByName.get(fullscreenNode.goalName);
          downloadExportedPolicy({
            name: fullscreenNode.goalName,
            task: parentGoal ? goalTaskId(parentGoal) : (fullscreenNode.taskOverride || "image"),
            env_params: (parentGoal && parentGoal.env_params) || fullscreenNode.envParamsOverride || null,
            generation: fullscreenNode.node.gen || 0,
            genomes: [fullscreenNode.node],
          }, 0, format);
          return;
        }
        const goal = goalsByName.get(activeGoalName);
        if (goal && fullscreenIdx !== null) downloadExportedPolicy(goal, fullscreenIdx, format);
      }
      if (fsDlPtBtn) fsDlPtBtn.addEventListener("click", () => triggerFullscreenDownload("pt"));
      fsDlBtn.addEventListener("click", () => triggerFullscreenDownload("zip"));
      function stepFullscreen(delta) {
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !goal.genomes.length || fullscreenIdx === null || fullscreenNode !== null) return;
        let orderedIdxs;
        if (isWindowedGrid(goal)) {
          orderedIdxs = getGoalOrderedIndices(goal);
          if (!orderedIdxs.length) orderedIdxs = goal.genomes.map((_, i) => i);
        } else {
          const visibleCards = Array.from(genomeGridEl.querySelectorAll(".genome-card[data-idx]")).filter((c) => !c.hidden);
          orderedIdxs = visibleCards.length > 0
            ? visibleCards.map((c) => Number(c.dataset.idx)).filter((n) => !Number.isNaN(n))
            : goal.genomes.map((_, i) => i);
        }
        if (!orderedIdxs.length) return;
        const pos = orderedIdxs.indexOf(fullscreenIdx);
        const nextPos = pos >= 0
          ? (pos + delta + orderedIdxs.length) % orderedIdxs.length
          : (delta > 0 ? 0 : orderedIdxs.length - 1);
        fullscreenIdx = orderedIdxs[nextPos];
        renderFullscreen();
      }
      fsPrevBtn.addEventListener("click", () => stepFullscreen(-1));
      fsNextBtn.addEventListener("click", () => stepFullscreen(1));

      if (fsCanvasEl) {
        let fsTracking = false;
        let fsSwiping = false;
        let fsPointerId = null;
        let fsStartX = 0;
        let fsStartY = 0;
        let fsLastX = 0;
        let fsLastDx = 0;
        let fsLastDy = 0;
        let fsSamples = [];

        function resetFsSwipeVisuals() {
          fsCanvasEl.classList.remove("is-swiping", "is-swipe-spring", "is-swipe-exit");
          fsCanvasEl.style.transform = "";
          fsCanvasEl.style.opacity = "";
          if (fsSwipeLikeEl) {
            fsSwipeLikeEl.style.opacity = "0";
            fsSwipeLikeEl.style.transform = "rotate(-12deg) scale(0.88)";
          }
          if (fsSwipeNopeEl) {
            fsSwipeNopeEl.style.opacity = "0";
            fsSwipeNopeEl.style.transform = "rotate(12deg) scale(0.88)";
          }
        }

        function springFsSwipeBack() {
          fsCanvasEl.classList.remove("is-swiping");
          fsCanvasEl.classList.add("is-swipe-spring");
          fsCanvasEl.style.transform = "";
          if (fsSwipeLikeEl) fsSwipeLikeEl.style.opacity = "0";
          if (fsSwipeNopeEl) fsSwipeNopeEl.style.opacity = "0";
          setTimeout(resetFsSwipeVisuals, 340);
        }

        fsCanvasEl.addEventListener("pointerdown", (e) => {
          if (e.pointerType === "mouse" && e.button !== 0) return;
          if (fullscreenIdx === null || fullscreenNode !== null || fsCanvasEl.hidden) return;
          fsTracking = true;
          fsSwiping = false;
          fsPointerId = e.pointerId;
          fsStartX = e.clientX;
          fsStartY = e.clientY;
          fsLastX = e.clientX;
          fsLastDx = 0;
          fsLastDy = 0;
          fsCanvasEl._detBaseWidth = Math.max(240, fsCanvasEl.offsetWidth || fsCanvasEl.getBoundingClientRect().width || 420);
          fsSamples = [{ x: e.clientX, t: performance.now() }];
        });

        fsCanvasEl.addEventListener("pointermove", (e) => {
          if (!fsTracking || e.pointerId !== fsPointerId) return;
          const dx = e.clientX - fsStartX;
          const dy = e.clientY - fsStartY;
          fsLastDx = dx;
          fsLastDy = dy;
          fsLastX = e.clientX;
          const now = performance.now();
          fsSamples.push({ x: e.clientX, t: now });
          while (fsSamples.length > 2 && now - fsSamples[0].t > 90) fsSamples.shift();

          if (!fsSwiping) {
            if (Math.abs(dy) >= 14 && Math.abs(dy) > Math.abs(dx) * 1.2) {
              fsTracking = false;
              fsPointerId = null;
              return;
            }
            if (Math.abs(dx) < 10) return;
            fsSwiping = true;
            fsCanvasEl.classList.remove("is-swipe-spring", "is-swipe-exit");
            fsCanvasEl.classList.add("is-swiping");
            try { fsCanvasEl.setPointerCapture(fsPointerId); } catch {}
          }
          e.preventDefault();
          const w = Math.max(240, fsCanvasEl._detBaseWidth || 420);
          const threshold = Math.min(120, Math.max(76, w * 0.25));
          const progress = Math.min(1, Math.max(0, (Math.abs(dx) - 10) / threshold));
          const rot = Math.max(-16, Math.min(16, dx * 0.042));
          fsCanvasEl.style.transform = `translate3d(${dx.toFixed(1)}px, ${(dy * 0.2).toFixed(1)}px, 0) rotate(${rot.toFixed(2)}deg)`;
          if (dx > 0) {
            if (fsSwipeLikeEl) {
              fsSwipeLikeEl.style.opacity = String(progress.toFixed(3));
              fsSwipeLikeEl.style.transform = `rotate(-12deg) scale(${(0.88 + progress * 0.16).toFixed(3)})`;
            }
            if (fsSwipeNopeEl) fsSwipeNopeEl.style.opacity = "0";
          } else {
            if (fsSwipeNopeEl) {
              fsSwipeNopeEl.style.opacity = String(progress.toFixed(3));
              fsSwipeNopeEl.style.transform = `rotate(12deg) scale(${(0.88 + progress * 0.16).toFixed(3)})`;
            }
            if (fsSwipeLikeEl) fsSwipeLikeEl.style.opacity = "0";
          }
        });

        function finishFsSwipe(e, cancelled) {
          if (!fsTracking || e.pointerId !== fsPointerId) return;
          fsTracking = false;
          const pid = fsPointerId;
          fsPointerId = null;
          if (!fsSwiping) return;
          fsSwiping = false;
          try { if (fsCanvasEl.hasPointerCapture(pid)) fsCanvasEl.releasePointerCapture(pid); } catch {}

          if (cancelled || fullscreenIdx === null || fullscreenNode !== null) {
            springFsSwipeBack();
            return;
          }
          const now = performance.now();
          const first = fsSamples[0] || { x: fsStartX, t: now - 16 };
          const dt = Math.max(12, now - first.t);
          const vx = (fsLastX - first.x) / dt;
          const w = Math.max(240, fsCanvasEl._detBaseWidth || 420);
          const threshold = Math.min(120, Math.max(76, w * 0.25));
          const committed = Math.abs(fsLastDx) >= threshold || (Math.abs(vx) >= 0.48 && Math.abs(fsLastDx) >= 34);
          if (!committed) {
            springFsSwipeBack();
            return;
          }
          const dir = fsLastDx > 0 ? 1 : -1;
          const goal = goalsByName.get(activeGoalName);
          const res = goal ? setExplicitVote(goal, fullscreenIdx, dir) : { ok: false };
          if (!res.ok) {
            springFsSwipeBack();
            return;
          }
          fsCanvasEl.classList.remove("is-swiping");
          fsCanvasEl.classList.add("is-swipe-exit");
          fsCanvasEl.style.transform = `translate3d(${(dir * (w + 140)).toFixed(0)}px, ${(fsLastDy * 0.2 + 18).toFixed(0)}px, 0) rotate(${dir * 18}deg)`;
          fsCanvasEl.style.opacity = "0";
          setTimeout(() => {
            resetFsSwipeVisuals();
            if (fullscreenIdx !== null && fullscreenNode === null) {
              stepFullscreen(1);
            }
          }, 220);
        }

        fsCanvasEl.addEventListener("pointerup", (e) => finishFsSwipe(e, false));
        fsCanvasEl.addEventListener("pointercancel", (e) => finishFsSwipe(e, true));
      }

      window.addEventListener("keydown", (e) => {
        if (fullscreenIdx !== null || fullscreenNode !== null) {
          if (e.key === "Escape") closeFullscreen();
          else if (e.key === "ArrowLeft" && fullscreenNode === null) fsPrevBtn.click();
          else if (e.key === "ArrowRight" && fullscreenNode === null) fsNextBtn.click();
          return;
        }
        if (newRoomModalEl && !newRoomModalEl.hidden) return;
        if (islandsModalEl && !islandsModalEl.hidden) return;
        if (e.key === "Escape" && window.innerWidth < 1060 && !individualsPanelCollapsed) {
          setIndividualsPanelCollapsed(true);
          return;
        }
        const activeEl = document.activeElement;
        if (activeEl && (
          activeEl.tagName === "INPUT" ||
          activeEl.tagName === "TEXTAREA" ||
          activeEl.tagName === "SELECT" ||
          activeEl.isContentEditable
        )) {
          return;
        }
        if (e.key === "Escape" && focusMode && !mturkLocked) {
          e.preventDefault();
          setFocusMode(false);
          return;
        }
        if ((e.key === "f" || e.key === "F") && !e.metaKey && !e.ctrlKey && !e.altKey && !mturkLocked) {
          e.preventDefault();
          setFocusMode(!focusMode);
          return;
        }
        const goal = goalsByName.get(activeGoalName);
        if (!goal || !isSwipeViewActive(goal)) return;
        if (e.key === "ArrowRight") {
          e.preventDefault();
          commitSwipeDeckDecision(1);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          commitSwipeDeckDecision(-1);
        } else if (e.key === " " || e.code === "Space") {
          e.preventDefault();
          skipSwipeDeckCard();
        } else if ((e.key === "z" || e.key === "Z") && !e.metaKey && !e.ctrlKey && !e.altKey) {
          e.preventDefault();
          undoSwipeDeckDecision();
        } else if (e.key === "Enter" && swipeState.queue.length > 0) {
          e.preventDefault();
          openFullscreen(swipeState.queue[0]);
        }
      });

      function renderLoadingSkeletons() {
        const lobbyDefaultKey = Object.keys(taskSpecs)
          .filter((k) => taskSpecs[k] && taskSpecs[k].enabled !== false)
          .sort((a, b) => (taskSpecs[a].lobby_order ?? 99) - (taskSpecs[b].lobby_order ?? 99))[0] || "image";
        const useLobbyDefault = !isPrivateRoom && !initialGoal;
        const spec = getTaskSpec(useLobbyDefault ? lobbyDefaultKey : initialTask);
        const isCtrl = spec.kind === "control";
        const count = useLobbyDefault
          ? Math.max(3, Math.min(12, spec.default_pop_size || 8))
          : Math.max(3, Math.min(12, initialPop || 8));
        if (viewMode === "swipe" && swipeStageEl && swipeDeckWrapEl) {
          if (viewGridBtn) {
            viewGridBtn.classList.remove("active");
            viewGridBtn.setAttribute("aria-selected", "false");
          }
          if (viewSwipeBtn) {
            viewSwipeBtn.classList.add("active");
            viewSwipeBtn.setAttribute("aria-selected", "true");
          }
          genomeGridEl.hidden = true;
          swipeStageEl.hidden = false;
          swipeDeckWrapEl.innerHTML =
            '<div class="swipe-skeleton-card" aria-hidden="true">' +
              '<div class="skel-thumb"></div>' +
              '<div class="swipe-skeleton-body">' +
                '<span class="skel-bar" style="--skel-w: 58%; --skel-h: 12px;"></span>' +
                '<span class="skel-bar" style="--skel-w: 36%; --skel-h: 9px;"></span>' +
              '</div>' +
            '</div>';
          return;
        }
        genomeGridEl.replaceChildren(buildSkeletonGridFragment(count, isCtrl));
      }

      renderLoadingSkeletons();
      setPopulationLoading(true);
      connect();
      // Idle-preload deferred_ui.css so modals & offline reconnect overlay never FOUC or fail offline
      const preloadDeferredCss = () => { try { ensureDeferredUiStyles(); } catch {} };
      if (typeof requestIdleCallback === "function") {
        requestIdleCallback(preloadDeferredCss, { timeout: 1500 });
      } else {
        setTimeout(preloadDeferredCss, 1000);
      }
