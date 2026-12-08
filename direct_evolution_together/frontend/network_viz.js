// Publication-grade interactive Network Structure Visualizer for HyperNEAT & NEAT.
// Supports decoded HyperNEAT substrates, 4->12->12->12->3 CPPN graphs, arbitrary NEAT DAGs,
// diverging weight matrix heatmaps, interactive pruning/path-isolation, and live sim streaming.
(function (global) {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const core =
    global.DetCppnCore ||
    (typeof require === "function" ? require("./cppn_core.js") : null);
  if (!core) {
    throw new Error("DetCppnCore must be loaded before DetNetworkViz");
  }
  const {
    ACTIVATION_META,
    getActMeta,
    applyActivation,
    evalCppnPoint,
    decodeHyperNeatWeights,
  } = core;

  function isControlTaskSpec(taskSpec) {
    if (!taskSpec) return false;
    return taskSpec.kind ? taskSpec.kind === "control" : Boolean(taskSpec.is_control);
  }

  function readSpecDims(taskSpec) {
    const explicit = taskSpec?.substrateDims ?? taskSpec?.substrate_dims;
    if (Array.isArray(explicit) && explicit.length >= 2) return explicit;
    const obsDim = Number(taskSpec?.obs_dim || 0);
    const actDim = Number(taskSpec?.action_dim || 0);
    const hidden = taskSpec?.hidden_dims;
    if (obsDim > 0 && actDim > 0) {
      return [obsDim, ...(Array.isArray(hidden) ? hidden : []), actDim];
    }
    return null;
  }

  function assignCoordinates(layersNodes, dimsInfo) {
    const numLayers = layersNodes.length;
    const maxNodes = Math.max(1, ...layersNodes.map((arr) => arr.length));
    const firstLayer = layersNodes[0] || [];
    const lastLayer = layersNodes[numLayers - 1] || [];
    const maxInChars = firstLayer.reduce((acc, n) => Math.max(acc, String(n.label || "").length), 0);
    const maxOutChars = lastLayer.reduce((acc, n) => Math.max(acc, String(n.label || "").length), 0);
    const inLabelPx = Math.max(54, Math.ceil(maxInChars * 6.5));
    const outLabelPx = Math.max(54, Math.ceil(maxOutChars * 6.9));
    const padXLeft = Math.max(164, inLabelPx + 66);
    const padXRight = Math.max(152, outLabelPx + 88);
    const innerSpan = Math.max(360, (numLayers - 1) * 180);
    const width = Math.max(780, padXLeft + padXRight + innerSpan);
    const innerW = Math.max(240, width - padXLeft - padXRight);
    const minRowPitch = maxNodes > 18 ? 25 : maxNodes > 12 ? 32 : 42;
    const padTop = 58;
    const padBottom = 46;
    const innerH = Math.max(290, (maxNodes - 1) * minRowPitch);
    const height = padTop + innerH + padBottom;

    for (let l = 0; l < numLayers; l++) {
      const arr = layersNodes[l];
      const x = numLayers === 1 ? width * 0.5 : padXLeft + (innerW * l) / (numLayers - 1);
      const count = arr.length;
      const span = Math.min(innerH, Math.max(0, (count - 1) * Math.max(minRowPitch, Math.min(54, innerH / Math.max(1, count - 1)))));
      const startY = padTop + (innerH - span) * 0.5;
      for (let idx = 0; idx < count; idx++) {
        const node = arr[idx];
        node.x = x;
        node.y = count === 1 ? padTop + innerH * 0.5 : startY + (span * idx) / (count - 1);
      }
    }
    return { width, height, inLabelPx, outLabelPx, layerNames: dimsInfo };
  }

  function buildSubstrateGraph(genome, taskSpec) {
    const dims = readSpecDims(taskSpec) || [4, 8, 1];
    const layerCoords = taskSpec?.layer_coords || null;
    const obsLabels = taskSpec?.obs_labels || [];
    const actionLabels = taskSpec?.action_labels || [];

    const decoded = decodeHyperNeatWeights(genome, dims, layerCoords);
    const numLayers = decoded.dims.length;
    const nodes = [];
    const layersNodes = [];
    const nodeMap = new Map();

    for (let l = 0; l < numLayers; l++) {
      const count = decoded.dims[l];
      const kind = l === 0 ? "input" : l === numLayers - 1 ? "output" : "hidden";
      const arr = [];
      for (let i = 0; i < count; i++) {
        let label = `${kind === "hidden" ? "h" + l + "_" : ""}${i}`;
        if (kind === "input") label = obsLabels[i] || `obs_${i}`;
        else if (kind === "output") label = actionLabels[i] || `act_${i}`;
        else label = numLayers === 3 ? `h${i}` : `h${l}.${i}`;

        const bias = l > 0 ? decoded.layers[l - 1].b[i] : 0.0;
        const coord = decoded.layer_coords[l] ? decoded.layer_coords[l][i] : 0.0;
        const node = {
          id: `L${l}_${i}`,
          layer: l,
          index: i,
          kind,
          label,
          activation: kind === "input" ? -1 : 0,
          activationName: kind === "input" ? "sensor" : "tanh",
          bias,
          coord,
        };
        nodes.push(node);
        arr.push(node);
        nodeMap.set(node.id, node);
      }
      layersNodes.push(arr);
    }

    const edges = [];
    const matrices = [];
    let maxAbsWeight = 0.0;

    for (let l = 0; l < decoded.layers.length; l++) {
      const layer = decoded.layers[l];
      const rowLabels = layersNodes[l].map((n) => n.label);
      const colLabels = layersNodes[l + 1].map((n) => n.label);
      matrices.push({
        title: `W${l + 1} (${rowLabels.length}x${colLabels.length}) + b${l + 1}`,
        dIn: layer.dIn,
        dOut: layer.dOut,
        w: layer.w,
        b: layer.b,
        rowLabels,
        colLabels,
      });
      for (let i = 0; i < layer.dIn; i++) {
        for (let j = 0; j < layer.dOut; j++) {
          const weight = layer.w[i * layer.dOut + j];
          const absW = Math.abs(weight);
          if (absW > maxAbsWeight) maxAbsWeight = absW;
          edges.push({
            id: `e_${l}_${i}_${j}`,
            from: `L${l}_${i}`,
            to: `L${l + 1}_${j}`,
            fromLayer: l,
            toLayer: l + 1,
            weight,
            enabled: true,
            recurrent: false,
          });
        }
      }
    }

    const layerTitles = layersNodes.map((arr, idx) =>
      idx === 0
        ? `Sensors (${arr.length})`
        : idx === layersNodes.length - 1
          ? `Actuators (${arr.length})`
          : `Hidden ${layersNodes.length > 3 ? idx : ""} (${arr.length})`.trim()
    );
    const geom = assignCoordinates(layersNodes, layerTitles);

    return {
      kind: "substrate",
      title: `${taskSpec?.label || "Control"} Substrate`,
      dims: decoded.dims,
      layersNodes,
      layerTitles,
      nodes,
      nodeMap,
      edges,
      matrices,
      maxAbsWeight: maxAbsWeight || 1.0,
      paramCount: edges.length + nodes.filter((n) => n.layer > 0).length,
      width: geom.width,
      height: geom.height,
      inLabelPx: geom.inLabelPx,
      outLabelPx: geom.outLabelPx,
    };
  }

  function buildCppnGraph(genome, taskSpec) {
    const w = genome?.weights || [];
    const b = genome?.biases || [];
    const acts = genome?.activations || [];
    const isControl = isControlTaskSpec(taskSpec);
    const dims = [4, 12, 12, 12, 3];
    const inLabels = isControl ? ["x_src", "y_dst", "z_layer", "const"] : ["x", "y", "r (radial)", "1 (bias)"];
    const outLabels = isControl ? ["W / b (ch 0)", "G (unused)", "B (unused)"] : ["R", "G", "B"];

    const nodes = [];
    const layersNodes = [];
    const nodeMap = new Map();
    const actCounts = [0, 0, 0, 0, 0];

    let biasIdx = 0;
    let actIdx = 0;
    for (let l = 0; l < dims.length; l++) {
      const count = dims[l];
      const kind = l === 0 ? "input" : l === dims.length - 1 ? "output" : "hidden";
      const arr = [];
      for (let i = 0; i < count; i++) {
        let label = "";
        let actCode = 0;
        let bias = 0.0;
        if (kind === "input") {
          label = inLabels[i];
          actCode = -1;
        } else if (kind === "output") {
          label = outLabels[i];
          actCode = 0;
          bias = b[biasIdx++] || 0.0;
        } else {
          label = `c${l}.${i}`;
          actCode = typeof acts[actIdx] === "number" ? acts[actIdx] : 0;
          if (actCode >= 0 && actCode < actCounts.length) actCounts[actCode]++;
          actIdx++;
          bias = b[biasIdx++] || 0.0;
        }
        const meta = kind === "input" ? { name: "input", short: "in", color: "#38bdf8" } : getActMeta(actCode);
        const node = {
          id: `C${l}_${i}`,
          layer: l,
          index: i,
          kind,
          label,
          activation: actCode,
          activationName: kind === "output" ? "0.5+0.5tanh" : meta.short,
          activationColor: meta.color,
          bias,
        };
        nodes.push(node);
        arr.push(node);
        nodeMap.set(node.id, node);
      }
      layersNodes.push(arr);
    }

    const edges = [];
    const matrices = [];
    let wOffset = 0;
    let bOffset = 0;
    let maxAbsWeight = 0.0;
    for (let l = 0; l < dims.length - 1; l++) {
      const dIn = dims[l];
      const dOut = dims[l + 1];
      const wMat = new Float64Array(dIn * dOut);
      const bVec = new Float64Array(dOut);
      for (let j = 0; j < dOut; j++) {
        bVec[j] = b[bOffset + j] || 0.0;
        for (let i = 0; i < dIn; i++) {
          const weight = w[wOffset + j * dIn + i] || 0.0;
          wMat[i * dOut + j] = weight;
          const absW = Math.abs(weight);
          if (absW > maxAbsWeight) maxAbsWeight = absW;
          edges.push({
            id: `ce_${l}_${i}_${j}`,
            from: `C${l}_${i}`,
            to: `C${l + 1}_${j}`,
            fromLayer: l,
            toLayer: l + 1,
            weight,
            enabled: true,
            recurrent: false,
          });
        }
      }
      matrices.push({
        title: `CPPN W${l + 1} (${dIn}x${dOut}) + b${l + 1}`,
        dIn,
        dOut,
        w: wMat,
        b: bVec,
        rowLabels: layersNodes[l].map((n) => n.label),
        colLabels: layersNodes[l + 1].map((n) => n.label),
      });
      wOffset += dIn * dOut;
      bOffset += dOut;
    }

    const layerTitles = ["Coords (4)", "CPPN H1 (12)", "CPPN H2 (12)", "CPPN H3 (12)", "Out (3)"];
    const geom = assignCoordinates(layersNodes, layerTitles);

    return {
      kind: "cppn",
      title: isControl ? "HyperNEAT CPPN (4->12->12->12->3)" : "Picbreeder CPPN (4->12->12->12->3)",
      dims,
      layersNodes,
      layerTitles,
      nodes,
      nodeMap,
      edges,
      matrices,
      actCounts,
      is_control: isControl,
      genome,
      maxAbsWeight: maxAbsWeight || 1.0,
      paramCount: edges.length + 39,
      width: geom.width,
      height: geom.height,
      inLabelPx: geom.inLabelPx,
      outLabelPx: geom.outLabelPx,
    };
  }

  function buildNeatDagGraph(neatGenome, taskSpec) {
    const rawNodes = Array.isArray(neatGenome?.nodes) ? neatGenome.nodes : [];
    const rawEdges = Array.isArray(neatGenome?.edges)
      ? neatGenome.edges
      : Array.isArray(neatGenome?.connections)
        ? neatGenome.connections
        : [];
    const obsLabels = taskSpec?.obs_labels || [];
    const actionLabels = taskSpec?.action_labels || [];

    const nodes = [];
    const nodeMap = new Map();
    let inIdx = 0;
    let outIdx = 0;

    for (let i = 0; i < rawNodes.length; i++) {
      const rn = rawNodes[i];
      const id = String(rn.id !== undefined ? rn.id : i);
      const rawKind = String(rn.kind || rn.type || "hidden").toLowerCase();
      const kind =
        rawKind === "sensor" || rawKind === "input" || rawKind === "bias"
          ? "input"
          : rawKind === "motor" || rawKind === "output"
            ? "output"
            : "hidden";
      let label = rn.label;
      if (!label) {
        if (kind === "input") label = rawKind === "bias" ? "bias" : obsLabels[inIdx++] || `in_${id}`;
        else if (kind === "output") label = actionLabels[outIdx++] || `out_${id}`;
        else label = `n${id}`;
      }
      const meta = kind === "input" ? { name: rawKind, short: rawKind === "bias" ? "1" : "in", color: "#38bdf8" } : getActMeta(rn.activation || "tanh");
      const node = {
        id,
        layer: 0,
        index: i,
        kind,
        rawKind,
        label,
        activation: rn.activation || "tanh",
        activationName: meta.short,
        activationColor: meta.color,
        bias: Number(rn.bias || 0.0),
      };
      nodes.push(node);
      nodeMap.set(id, node);
    }

    const adj = new Map();
    const indeg = new Map();
    for (const n of nodes) {
      adj.set(n.id, []);
      indeg.set(n.id, 0);
    }

    const parsedEdges = [];
    for (let i = 0; i < rawEdges.length; i++) {
      const re = rawEdges[i];
      const from = String(re.from !== undefined ? re.from : re.in);
      const to = String(re.to !== undefined ? re.to : re.out);
      if (!nodeMap.has(from) || !nodeMap.has(to)) continue;
      const enabled = re.enabled !== false;
      const weight = Number(re.weight || 0.0);
      parsedEdges.push({
        id: `ne_${i}_${from}_${to}`,
        from,
        to,
        weight,
        enabled,
        innovation: re.innovation,
        recurrent: false,
      });
      if (enabled && from !== to) {
        adj.get(from).push(to);
        indeg.set(to, (indeg.get(to) || 0) + 1);
      }
    }

    // Kahn topological sort with cycle breaking for recurrent NEAT nets
    const queue = [];
    for (const n of nodes) {
      if ((indeg.get(n.id) || 0) === 0) queue.push(n.id);
    }
    const topoOrder = [];
    const seen = new Set();
    while (queue.length > 0 || seen.size < nodes.length) {
      if (queue.length === 0) {
        for (const n of nodes) {
          if (!seen.has(n.id)) {
            queue.push(n.id);
            break;
          }
        }
      }
      const u = queue.shift();
      if (seen.has(u)) continue;
      seen.add(u);
      topoOrder.push(u);
      for (const v of adj.get(u) || []) {
        indeg.set(v, (indeg.get(v) || 0) - 1);
        if ((indeg.get(v) || 0) <= 0 && !seen.has(v)) queue.push(v);
      }
    }

    const posInTopo = new Map();
    topoOrder.forEach((id, idx) => posInTopo.set(id, idx));

    const layerMap = new Map();
    for (const n of nodes) layerMap.set(n.id, 0);

    // Longest-path DAG relaxation over forward edges
    for (const u of topoOrder) {
      const uNode = nodeMap.get(u);
      const lu = uNode.kind === "input" ? 0 : layerMap.get(u);
      layerMap.set(u, lu);
      for (const e of parsedEdges) {
        if (!e.enabled || e.from !== u) continue;
        if (posInTopo.get(e.from) >= posInTopo.get(e.to)) {
          e.recurrent = true;
          continue;
        }
        const candidate = lu + 1;
        if (candidate > (layerMap.get(e.to) || 0)) {
          layerMap.set(e.to, candidate);
        }
      }
    }

    let maxHiddenLayer = 0;
    for (const n of nodes) {
      if (n.kind === "input") layerMap.set(n.id, 0);
      else if (n.kind !== "output") {
        const lv = Math.max(1, layerMap.get(n.id) || 1);
        layerMap.set(n.id, lv);
        if (lv > maxHiddenLayer) maxHiddenLayer = lv;
      }
    }
    let outputLayer = Math.max(1, maxHiddenLayer + 1);
    for (const n of nodes) {
      if (n.kind === "output") {
        outputLayer = Math.max(outputLayer, layerMap.get(n.id) || 1);
      }
    }
    for (const n of nodes) {
      n.layer = n.kind === "output" ? outputLayer : layerMap.get(n.id) || 0;
    }

    const layersNodes = Array.from({ length: outputLayer + 1 }, () => []);
    for (const n of nodes) {
      layersNodes[n.layer].push(n);
    }

    // Precompute incoming/outgoing adjacency maps once -> O(V log V + E) instead of O(V*E log V)
    const inAdj = new Map();
    const outAdj = new Map();
    for (const e of parsedEdges) {
      if (!e.enabled || e.recurrent) continue;
      if (!inAdj.has(e.to)) inAdj.set(e.to, []);
      inAdj.get(e.to).push(e.from);
      if (!outAdj.has(e.from)) outAdj.set(e.from, []);
      outAdj.get(e.from).push(e.to);
    }

    // 2-pass barycenter sweep on hidden layers to reduce crossings
    const posInLayer = new Map();
    const refreshLayerPos = (l) => {
      const arr = layersNodes[l];
      for (let i = 0; i < arr.length; i++) posInLayer.set(arr[i].id, i);
    };
    for (let l = 0; l <= outputLayer; l++) refreshLayerPos(l);

    for (let pass = 0; pass < 2; pass++) {
      for (let l = 1; l < outputLayer; l++) {
        const scores = new Map();
        for (const node of layersNodes[l]) {
          const rels = inAdj.get(node.id);
          if (!rels || !rels.length) {
            scores.set(node.id, node.index);
          } else {
            let s = 0;
            for (let k = 0; k < rels.length; k++) s += posInLayer.get(rels[k]) || 0;
            scores.set(node.id, s / rels.length);
          }
        }
        layersNodes[l].sort((a, b) => scores.get(a.id) - scores.get(b.id));
        refreshLayerPos(l);
      }
      for (let l = outputLayer - 1; l >= 1; l--) {
        const scores = new Map();
        for (const node of layersNodes[l]) {
          const rels = outAdj.get(node.id);
          if (!rels || !rels.length) {
            scores.set(node.id, node.index);
          } else {
            let s = 0;
            for (let k = 0; k < rels.length; k++) s += posInLayer.get(rels[k]) || 0;
            scores.set(node.id, s / rels.length);
          }
        }
        layersNodes[l].sort((a, b) => scores.get(a.id) - scores.get(b.id));
        refreshLayerPos(l);
      }
    }

    // Drop empty internal layers if any (keep 0 and outputLayer compacted)
    const compactLayers = [];
    for (let l = 0; l < layersNodes.length; l++) {
      if (layersNodes[l].length > 0) {
        compactLayers.push(layersNodes[l]);
      }
    }
    for (let l = 0; l < compactLayers.length; l++) {
      compactLayers[l].forEach((n, idx) => {
        n.layer = l;
        n.index = idx;
      });
    }

    let maxAbsWeight = 0.0;
    for (const e of parsedEdges) {
      const src = nodeMap.get(e.from);
      const dst = nodeMap.get(e.to);
      e.fromLayer = src ? src.layer : 0;
      e.toLayer = dst ? dst.layer : 0;
      if (e.fromLayer >= e.toLayer && e.enabled) e.recurrent = true;
      if (e.enabled && Math.abs(e.weight) > maxAbsWeight) maxAbsWeight = Math.abs(e.weight);
    }

    // Build N x N adjacency matrix sorted by topological layer
    const orderedNodes = compactLayers.flat();
    const nTotal = orderedNodes.length;
    const adjW = new Float64Array(nTotal * nTotal);
    const bVec = new Float64Array(nTotal);
    const ordIdx = new Map();
    orderedNodes.forEach((n, idx) => {
      ordIdx.set(n.id, idx);
      bVec[idx] = n.bias || 0.0;
    });
    for (const e of parsedEdges) {
      if (!e.enabled) continue;
      const r = ordIdx.get(e.from);
      const c = ordIdx.get(e.to);
      if (r !== undefined && c !== undefined) adjW[r * nTotal + c] = e.weight;
    }

    const labels = orderedNodes.map((n) => n.label);
    const matrices = nTotal > 0 ? [{
      title: `NEAT Adjacency (${nTotal}x${nTotal}) + bias`,
      dIn: nTotal,
      dOut: nTotal,
      w: adjW,
      b: bVec,
      rowLabels: labels,
      colLabels: labels,
    }] : [];

    const layerTitles = compactLayers.map((arr, idx) =>
      idx === 0
        ? `Sensors (${arr.length})`
        : idx === compactLayers.length - 1
          ? `Outputs (${arr.length})`
          : `Hidden L${idx} (${arr.length})`
    );
    const geom = assignCoordinates(compactLayers, layerTitles);

    return {
      kind: "neat",
      title: `${taskSpec?.label || "NEAT"} Topology`,
      dims: compactLayers.map((a) => a.length),
      layersNodes: compactLayers,
      layerTitles,
      nodes,
      nodeMap,
      edges: parsedEdges,
      matrices,
      maxAbsWeight: maxAbsWeight || 1.0,
      paramCount: parsedEdges.filter((e) => e.enabled).length + nodes.filter((n) => n.kind !== "input").length,
      width: geom.width,
      height: geom.height,
      inLabelPx: geom.inLabelPx,
      outLabelPx: geom.outLabelPx,
    };
  }

  function decodeF16Sample(b64) {
    if (!b64) return new Float32Array(0);
    let bin = "";
    if (typeof atob === "function") {
      bin = atob(b64);
    } else if (typeof Buffer !== "undefined") {
      bin = Buffer.from(b64, "base64").toString("binary");
    } else {
      return new Float32Array(0);
    }
    const n = bin.length >> 1;
    const out = new Float32Array(n);
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    for (let i = 0; i < n; i++) {
      const h = bin.charCodeAt(i * 2) | (bin.charCodeAt(i * 2 + 1) << 8);
      const s = (h & 0x8000) << 16;
      const e = (h >> 10) & 0x1f;
      const m = h & 0x03ff;
      if (e === 0) {
        if (m === 0) {
          u32[0] = s;
        } else {
          let mm = m;
          let ee = -14;
          while ((mm & 0x0400) === 0) {
            mm <<= 1;
            ee--;
          }
          mm &= 0x03ff;
          u32[0] = s | ((ee + 127) << 23) | (mm << 13);
        }
      } else if (e === 31) {
        u32[0] = s | 0x7f800000 | (m << 13);
      } else {
        u32[0] = s | ((e - 15 + 127) << 23) | (m << 13);
      }
      out[i] = f32[0];
    }
    return out;
  }

  function buildPopuloraGraph(genome, taskSpec) {
    const policySpec = taskSpec?.policy_spec || {};
    const r = Math.max(1, Number(genome.low_rank || policySpec.low_rank || 8));
    const adapters = (genome.adapters && typeof genome.adapters === "object") ? genome.adapters : {};
    const hasAdapters = Object.keys(adapters).length > 0;
    const actLabels = Array.isArray(taskSpec?.action_labels) ? taskSpec.action_labels : [];
    const obsLabels = Array.isArray(taskSpec?.obs_labels) ? taskSpec.obs_labels : [];
    const obsDim = Number(taskSpec?.obs_dim || policySpec.obs_dim || 0);
    const actDim = Number(
      taskSpec?.action_dim ||
      policySpec.action_dim ||
      adapters.net_decoder_2?.out_dim ||
      adapters.head?.out_dim ||
      actLabels.length ||
      14
    );

    const archLower = String(policySpec.arch || "").toLowerCase();
    const isWeightOnlyMlp = archLower === "weight_only_mlp" || (!adapters.net_encoder_0 && Boolean(adapters.l0));
    const isMlpArch = isWeightOnlyMlp || archLower === "mlp" ||
      (!adapters.net_encoder_0 && Boolean(adapters.encoder_0 || adapters.head));
    const hiddenAct = isWeightOnlyMlp ? "relu" : "tanh";
    const outAct = String(policySpec.action_dist || "").toLowerCase() === "categorical" ? "linear" : "tanh";
    // Sampled slice matching createPopuLoraRunner stepActivations
    const nSample = obsDim > 0 ? Math.min(16, obsDim) : 16;
    const nAct = Math.max(1, actDim);
    const stageSpecs = isMlpArch
      ? [
          { title: `Obs [0..${nSample - 1}]`, count: nSample, kind: "input", act: "linear", prefix: "obs", labels: obsLabels },
          { title: `Enc 1 (r=${r})`, count: 16, kind: "hidden", act: hiddenAct, prefix: "e1_" },
          { title: `Enc 2 (r=${r})`, count: 16, kind: "hidden", act: hiddenAct, prefix: "e2_" },
          { title: `Actions (${nAct})`, count: nAct, kind: "output", act: outAct, prefix: "act", labels: actLabels },
        ]
      : [
          { title: `Obs [0..${nSample - 1}]`, count: nSample, kind: "input", act: "linear", prefix: "obs", labels: obsLabels },
          { title: `Enc LoRA (r=${r})`, count: 16, kind: "hidden", act: "tanh", prefix: "e" },
          { title: `GRU Cell (r=${r})`, count: 16, kind: "hidden", act: "tanh", prefix: "g" },
          { title: `Dec LoRA (r=${r})`, count: 16, kind: "hidden", act: "tanh", prefix: "d" },
          { title: `Actions (${nAct})`, count: nAct, kind: "output", act: "tanh", prefix: "act", labels: actLabels },
        ];

    const layersNodes = [];
    const nodes = [];
    const nodeMap = new Map();
    stageSpecs.forEach((st, lIdx) => {
      const col = [];
      const meta = st.kind === "input" ? { code: -1, name: "sensor", short: "sensor", color: "#38bdf8" } : getActMeta(st.act);
      for (let i = 0; i < st.count; i++) {
        const id = `pl_${lIdx}_${i}`;
        const node = {
          id,
          layer: lIdx,
          index: i,
          kind: st.kind,
          label: (st.labels && st.labels[i]) ? String(st.labels[i]) : `${st.prefix}${i}`,
          bias: 0.0,
          activation: meta.code,
          activationName: meta.short,
          activationColor: meta.color,
          actMeta: meta,
        };
        col.push(node);
        nodes.push(node);
        nodeMap.set(id, node);
      }
      layersNodes.push(col);
    });

    const edges = [];
    const matrices = [];
    let maxAbsWeight = 0.0;
    let totalParams = 0;

    for (const [, ad] of Object.entries(adapters)) {
      if (!ad || typeof ad !== "object") continue;
      totalParams += (Number(ad.in_dim || 0) + Number(ad.out_dim || 0)) * r;
    }

    const stageKeys = isWeightOnlyMlp
      ? ["l0", "l1", "head"]
      : isMlpArch
        ? ["encoder_0", "encoder_2", "head"]
        : ["net_encoder_0", "net_cell_linear_ih", "net_decoder_0", "net_decoder_2"];
    for (let s = 0; s < stageKeys.length; s++) {
      const srcCol = layersNodes[s];
      const dstCol = layersNodes[s + 1];
      const key = stageKeys[s];
      const ad = adapters[key];
      if (!ad || !ad.down || !ad.up) continue;
      const down = decodeF16Sample(ad.down); // [inDim, r]
      const up = decodeF16Sample(ad.up);     // [outDim, r]
      const rows = srcCol.length;
      const cols = dstCol.length;
      const subW = new Float64Array(rows * cols);

      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          let w = 0.0;
          for (let rk = 0; rk < r; rk++) {
            const uIdx = j * r + rk;
            const dIdx = i * r + rk;
            if (uIdx < up.length && dIdx < down.length) {
              w += up[uIdx] * down[dIdx];
            }
          }
          if (!Number.isFinite(w)) w = 0.0;
          subW[i * cols + j] = w;
          const aw = Math.abs(w);
          if (aw > maxAbsWeight) maxAbsWeight = aw;
          edges.push({
            id: `pe_${s}_${i}_${j}`,
            from: srcCol[i].id,
            to: dstCol[j].id,
            fromLayer: s,
            toLayer: s + 1,
            layer: s,
            weight: w,
            enabled: true,
            recurrent: false,
          });
        }
      }
      matrices.push({
        title: `LoRA \u0394W ${key} (slice ${rows}\u00d7${cols}, \u2016\u0394W\u2016=${Number(ad.norm ?? 0).toFixed(2)})`,
        dIn: rows,
        dOut: cols,
        w: subW,
        b: new Float64Array(cols),
        hasBias: false,
        rowLabels: srcCol.map((n) => n.label),
        colLabels: dstCol.map((n) => n.label),
      });
    }

    const layerTitles = stageSpecs.map((s) => s.title);
    const geom = assignCoordinates(layersNodes, layerTitles);
    return {
      kind: "populora",
      title: `PopuLoRA Adapter (rank ${r})`,
      dims: stageSpecs.map((s) => s.count),
      layersNodes,
      layerTitles,
      nodes,
      nodeMap,
      edges,
      matrices,
      hasAdapters,
      maxAbsWeight: maxAbsWeight > 1e-6 ? maxAbsWeight : 0.01,
      paramCount: totalParams,
      width: geom.width,
      height: geom.height,
      inLabelPx: geom.inLabelPx,
      outLabelPx: geom.outLabelPx,
    };
  }

  function buildGraphModel(genome, taskSpec, viewMode) {
    if (genome && genome.kind === "populora") {
      return buildPopuloraGraph(genome, taskSpec);
    }
    if (genome && Array.isArray(genome.nodes)) {
      return buildNeatDagGraph(genome, taskSpec);
    }
    const hasSubstrate = Boolean(readSpecDims(taskSpec));
    if (viewMode === "cppn" || !hasSubstrate) {
      return buildCppnGraph(genome, taskSpec);
    }
    return buildSubstrateGraph(genome, taskSpec);
  }

  function formatWeight(val) {
    if (!Number.isFinite(val)) return "0.000";
    const abs = Math.abs(val);
    const digits = abs > 0 && abs < 0.01 ? 4 : 3;
    return (val >= 0 ? "+" : "") + val.toFixed(digits);
  }

  function formatThreshold(val, maxAbs) {
    if (!Number.isFinite(val)) return "0.00";
    return maxAbs < 0.25 ? val.toFixed(3) : val.toFixed(2);
  }

  function weightToColor(val, maxAbs) {
    const t = Math.max(-1, Math.min(1, val / Math.max(1e-6, maxAbs)));
    if (t >= 0) {
      // Dark muted -> emerald #34d399 (52, 211, 153)
      const a = 0.14 + 0.86 * Math.pow(t, 0.72);
      return `rgba(52, 211, 153, ${a.toFixed(3)})`;
    }
    // Coral #fb7185 (251, 113, 133)
    const a = 0.14 + 0.86 * Math.pow(-t, 0.72);
    return `rgba(251, 113, 133, ${a.toFixed(3)})`;
  }

  function elSvg(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k of Object.keys(attrs)) {
        node.setAttribute(k, String(attrs[k]));
      }
    }
    return node;
  }

  function elHtml(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  class NetworkInspector {
    constructor(container, opts) {
      this.container = container;
      this.opts = opts || {};
      this.genome = null;
      this.taskSpec = null;
      this.viewMode = "substrate"; // 'substrate' | 'cppn' | 'matrices'
      this.threshold = 0.05;
      this.hideIsolated = false;
      this.model = null;
      this.hoveredNodeId = null;
      this.hoveredEdgeId = null;
      this.liveActivations = null;
      this._rafPending = false;
      this._nodeDom = new Map();
      this._edgeDom = new Map();
      this._outputBarDom = new Map();
      this._buildShell();
    }

    _buildShell() {
      this.container.innerHTML = "";
      this.root = elHtml("div", "det-nv-root");

      // Top toolbar
      this.toolbar = elHtml("div", "det-nv-toolbar");
      this.tabsEl = elHtml("div", "det-nv-tabs");
      this.tabBtns = {};
      [
        ["substrate", "Substrate"],
        ["cppn", "CPPN Genome"],
        ["matrices", "Matrices"],
      ].forEach(([mode, label]) => {
        const btn = elHtml("button", "det-nv-tab", label);
        btn.type = "button";
        btn.dataset.mode = mode;
        btn.addEventListener("click", () => this.setMode(mode));
        this.tabsEl.appendChild(btn);
        this.tabBtns[mode] = btn;
      });
      this.toolbar.appendChild(this.tabsEl);

      // Controls group: pruning threshold + hide isolated + export SVG
      this.controlsEl = elHtml("div", "det-nv-controls");

      this.threshWrap = elHtml("label", "det-nv-slider-wrap");
      this.threshTitle = elHtml("span", "det-nv-ctrl-label", "|w| >= ");
      this.threshSlider = document.createElement("input");
      this.threshSlider.type = "range";
      this.threshSlider.min = "0";
      this.threshSlider.max = "100";
      this.threshSlider.value = "8";
      this.threshSlider.className = "det-nv-slider";
      this.threshValueEl = elHtml("span", "det-nv-ctrl-val", "0.05");
      this.threshSlider.addEventListener("input", () => {
        const maxW = this.model ? this.model.maxAbsWeight : 1.0;
        const frac = Number(this.threshSlider.value) / 100.0;
        const raw = frac * maxW * 0.9;
        this.threshold = maxW < 0.25
          ? Math.round(raw * 10000) / 10000
          : Math.round(raw * 1000) / 1000;
        this.threshValueEl.textContent = formatThreshold(this.threshold, maxW);
        this._applyFilterState();
      });
      this.threshWrap.appendChild(this.threshTitle);
      this.threshWrap.appendChild(this.threshSlider);
      this.threshWrap.appendChild(this.threshValueEl);
      this.controlsEl.appendChild(this.threshWrap);

      this.dimBtn = elHtml("button", "det-nv-chip-btn", "Dim Isolated");
      this.dimBtn.type = "button";
      this.dimBtn.addEventListener("click", () => {
        this.hideIsolated = !this.hideIsolated;
        this.dimBtn.classList.toggle("active", this.hideIsolated);
        this._applyFilterState();
      });
      this.controlsEl.appendChild(this.dimBtn);

      this.exportBtn = elHtml("button", "det-nv-chip-btn", "Export SVG");
      this.exportBtn.type = "button";
      this.exportBtn.addEventListener("click", () => this.exportSvg());
      this.controlsEl.appendChild(this.exportBtn);

      this.toolbar.appendChild(this.controlsEl);
      this.root.appendChild(this.toolbar);

      // Meta stats strip
      this.metaBar = elHtml("div", "det-nv-meta");
      this.root.appendChild(this.metaBar);

      // Stage container
      this.stage = elHtml("div", "det-nv-stage");
      this.root.appendChild(this.stage);

      // Fixed-height inspector detail bar (no layout jitter on hover)
      this.detailBar = elHtml("div", "det-nv-detail", "Hover any neuron or synapse to inspect weights, activations, and receptive paths.");
      this.root.appendChild(this.detailBar);

      this.container.appendChild(this.root);
    }

    setData(genome, taskSpec, preferredMode) {
      this.genome = genome;
      this.taskSpec = taskSpec || {};
      const isNeat = Boolean(genome && Array.isArray(genome.nodes));
      const isPopulora = Boolean(genome && genome.kind === "populora");
      const hasSubstrate = Boolean(readSpecDims(this.taskSpec)) || isPopulora;
      const canSubstrate = hasSubstrate || isNeat;
      const canCppn = !isNeat && !isPopulora;

      if (preferredMode) {
        this.viewMode = preferredMode;
      }
      if (this.viewMode === "substrate" && !canSubstrate) {
        this.viewMode = "cppn";
      } else if (this.viewMode === "cppn" && !canCppn) {
        this.viewMode = "substrate";
      } else if (this.viewMode !== "substrate" && this.viewMode !== "cppn" && this.viewMode !== "matrices") {
        this.viewMode = canSubstrate ? "substrate" : "cppn";
      }

      // Toggle visible mode tabs appropriately
      this.tabBtns.substrate.hidden = !canSubstrate;
      this.tabBtns.cppn.hidden = !canCppn;
      this.tabBtns.substrate.textContent = isPopulora ? "LoRA Graph" : (isNeat ? "NEAT Topology" : "Substrate");

      this.hoveredNodeId = null;
      this.hoveredEdgeId = null;
      this.liveActivations = null;
      this.render();
    }

    setMode(mode) {
      if (this.viewMode === mode) return;
      this.viewMode = mode;
      this.hoveredNodeId = null;
      this.hoveredEdgeId = null;
      this.render();
    }

    updateActivations(layerActs) {
      this.liveActivations = layerActs && (Array.isArray(layerActs) || typeof layerActs === "object")
        ? layerActs
        : null;
      if (this.viewMode !== "substrate" || !this.model) return;
      if (this._rafPending) return;
      if (typeof requestAnimationFrame === "function") {
        this._rafPending = true;
        requestAnimationFrame(() => {
          this._rafPending = false;
          this._paintLiveActivations();
        });
      } else {
        this._paintLiveActivations();
      }
    }

    render() {
      if (!this.genome) {
        this.stage.innerHTML = '<div class="det-nv-empty">No genome selected.</div>';
        return;
      }
      for (const [m, btn] of Object.entries(this.tabBtns)) {
        btn.classList.toggle("active", m === this.viewMode);
      }

      const graphMode = this.viewMode === "matrices"
        ? (Boolean(readSpecDims(this.taskSpec)) || Array.isArray(this.genome.nodes) ? "substrate" : "cppn")
        : this.viewMode;
      this.model = buildGraphModel(this.genome, this.taskSpec, graphMode);

      const sliderFrac = Number(this.threshSlider.value) / 100.0;
      const maxW = this.model.maxAbsWeight;
      const rawThresh = sliderFrac * maxW * 0.9;
      this.threshold = maxW < 0.25
        ? Math.round(rawThresh * 10000) / 10000
        : Math.round(rawThresh * 1000) / 1000;
      this.threshValueEl.textContent = formatThreshold(this.threshold, maxW);
      this.threshWrap.hidden = this.viewMode === "matrices";
      this.dimBtn.hidden = this.viewMode === "matrices";
      this.exportBtn.hidden = this.viewMode === "matrices";

      if (this.viewMode === "matrices") {
        this._renderMatrices();
      } else {
        this._renderSvgGraph();
      }
      this._updateMetaBar();
    }

    _updateMetaBar() {
      if (!this.model) return;
      const m = this.model;
      const totalEdges = m.edges.filter((e) => e.enabled !== false).length;
      const activeEdges = m.edges.filter((e) => e.enabled !== false && Math.abs(e.weight) >= this.threshold).length;
      const sparsityPct = totalEdges > 0 ? Math.round((1 - activeEdges / totalEdges) * 100) : 0;

      this.metaBar.innerHTML = "";
      const maxWLabel = m.maxAbsWeight < 0.1 ? m.maxAbsWeight.toFixed(3) : m.maxAbsWeight.toFixed(2);
      const pills = [
        `${m.dims.join(" -> ")}`,
        `${activeEdges}/${totalEdges} links (${sparsityPct}% pruned)`,
        `${m.paramCount} params`,
        `max |w| ${maxWLabel}`,
      ];
      for (const text of pills) {
        this.metaBar.appendChild(elHtml("span", "det-nv-pill", text));
      }
      if (m.kind === "cppn" && Array.isArray(m.actCounts)) {
        m.actCounts.forEach((cnt, idx) => {
          if (!cnt) return;
          const meta = ACTIVATION_META[idx];
          const chip = elHtml("span", "det-nv-act-chip", `${cnt}x ${meta.short}`);
          chip.style.borderColor = meta.color;
          chip.style.color = meta.color;
          this.metaBar.appendChild(chip);
        });
      }
    }

    _renderSvgGraph() {
      // High-performance 2D Canvas interactive graph (replaces 1,300+ SVG DOM nodes & 4,000 attr writes/hover)
      // SVG is generated lazily on demand in exportSvg().
      const m = this.model;
      this.stage.innerHTML = "";
      this._nodeDom.clear();
      this._edgeDom.clear();
      this._outputBarDom.clear();
      this.svgEl = null;

      const wrap = elHtml("div", "det-nv-svg-wrap");
      const canvas = document.createElement("canvas");
      const dpr = Math.min(2, (typeof window !== "undefined" && window.devicePixelRatio) || 1);
      canvas.width = Math.round(m.width * dpr);
      canvas.height = Math.round(m.height * dpr);
      canvas.className = "det-nv-svg det-nv-canvas";
      canvas.style.width = "100%";
      canvas.style.height = "auto";
      canvas.style.aspectRatio = `${m.width} / ${m.height}`;
      canvas.style.display = "block";
      canvas.style.touchAction = "manipulation";
      this._graphCanvas = canvas;
      this._graphDpr = dpr;

      const dense = m.layersNodes.some((arr) => arr.length >= 16);
      this._nodeRadiusBase = dense ? 8 : 11;

      // Track lightweight output torque-bar descriptors (zero extra DOM nodes, API-compatible with updateActivations)
      for (let i = 0; i < m.nodes.length; i++) {
        const n = m.nodes[i];
        if (n.kind === "output" && m.kind !== "cppn") {
          const barX = n.x + this._nodeRadiusBase + 6;
          const barW = 40;
          const attrs = { x: String(barX + barW / 2), width: "0", fill: "#34d399" };
          this._outputBarDom.set(n.id, {
            barX,
            cx: barX + barW / 2,
            halfW: barW / 2,
            barFill: {
              getAttribute: (k) => attrs[k],
              setAttribute: (k, v) => { attrs[k] = String(v); },
            },
          });
        }
      }

      // Hit-test helper for both desktop hover and mobile touch tap!
      const hitTestPoint = (clientX, clientY) => {
        const rect = canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return { node: null, edge: null };
        const mx = ((clientX - rect.left) / rect.width) * m.width;
        const my = ((clientY - rect.top) / rect.height) * m.height;
        const hitR = Math.max(16, this._nodeRadiusBase + 8);
        let bestNode = null;
        let bestDist = hitR * hitR;
        for (let i = 0; i < m.nodes.length; i++) {
          const n = m.nodes[i];
          const dx = mx - n.x;
          const dy = my - n.y;
          const d2 = dx * dx + dy * dy;
          if (d2 <= bestDist) {
            bestDist = d2;
            bestNode = n;
          }
        }
        if (bestNode) return { node: bestNode, edge: null };
        // Fallback: closest visible edge midpoint / curve sample
        let bestEdge = null;
        let bestED2 = 100; // 10px radius
        const tau = this.threshold;
        for (let i = 0; i < m.edges.length; i++) {
          const e = m.edges[i];
          if (e.enabled === false || Math.abs(e.weight) < tau) continue;
          const src = m.nodeMap.get(e.from);
          const dst = m.nodeMap.get(e.to);
          if (!src || !dst) continue;
          // Distance from point to segment (fast approximation for bezier hover)
          const vx = dst.x - src.x;
          const vy = dst.y - src.y;
          const l2 = vx * vx + vy * vy || 1;
          const t = Math.max(0, Math.min(1, ((mx - src.x) * vx + (my - src.y) * vy) / l2));
          const px = src.x + t * vx;
          const py = src.y + t * vy;
          const d2 = (mx - px) * (mx - px) + (my - py) * (my - py);
          if (d2 < bestED2) {
            bestED2 = d2;
            bestEdge = e;
          }
        }
        return { node: null, edge: bestEdge };
      };

      canvas.addEventListener("pointermove", (ev) => {
        if (ev.pointerType === "touch") return;
        const hit = hitTestPoint(ev.clientX, ev.clientY);
        if (hit.node) {
          if (this.hoveredNodeId !== hit.node.id) this._onHoverNode(hit.node);
        } else if (hit.edge) {
          if (this.hoveredEdgeId !== hit.edge.id) this._onHoverEdge(hit.edge);
        } else if (this.hoveredNodeId || this.hoveredEdgeId) {
          this._clearHover();
        }
      });
      canvas.addEventListener("pointerleave", () => {
        if (this.hoveredNodeId || this.hoveredEdgeId) this._clearHover();
      });
      // Mobile tap-to-inspect support!
      canvas.addEventListener("pointerdown", (ev) => {
        const hit = hitTestPoint(ev.clientX, ev.clientY);
        if (hit.node) {
          if (this.hoveredNodeId === hit.node.id) this._clearHover();
          else this._onHoverNode(hit.node);
        } else if (hit.edge) {
          if (this.hoveredEdgeId === hit.edge.id) this._clearHover();
          else this._onHoverEdge(hit.edge);
        } else if (this.hoveredNodeId || this.hoveredEdgeId) {
          this._clearHover();
        }
      });

      wrap.appendChild(canvas);
      if (m.kind === "cppn" && m.genome) {
        const previewCard = elHtml("div", "det-nv-cppn-preview");
        const pCanvas = document.createElement("canvas");
        pCanvas.width = 68;
        pCanvas.height = 68;
        this._drawCppnSlice(m.genome, m.is_control, pCanvas);
        const pCap = elHtml("span", "det-nv-cppn-cap", m.is_control ? "CPPN ch0 Field" : "CPPN RGB (68px)");
        previewCard.appendChild(pCanvas);
        previewCard.appendChild(pCap);
        wrap.appendChild(previewCard);
      }
      this.stage.appendChild(wrap);
      this._scheduleCanvasRedraw();
      this._updateMetaBar();
      this.detailBar.textContent = m.kind === "populora" && !m.hasAdapters
        ? "Archived PopuLoRA lineage ancestor — full LoRA adapter weights are only retained on live generation individuals."
        : "Hover or tap any neuron or synapse to inspect weights, activations, and receptive paths.";
    }

    _scheduleCanvasRedraw() {
      if (!this._graphCanvas || this._canvasRaf) return;
      const run = () => {
        this._canvasRaf = 0;
        this._drawCanvasGraph();
      };
      if (typeof requestAnimationFrame === "function") {
        this._canvasRaf = requestAnimationFrame(run);
      } else {
        run();
      }
    }

    _drawCanvasGraph() {
      const canvas = this._graphCanvas;
      const m = this.model;
      if (!canvas || !m || this.viewMode === "matrices") return;
      const ctx = canvas.getContext("2d");
      if (!ctx || typeof ctx.beginPath !== "function") return;
      const dpr = this._graphDpr || 1;
      ctx.save();
      if (typeof ctx.setTransform === "function") {
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }

      // Dark card backdrop
      ctx.fillStyle = "#0b0b0f";
      ctx.fillRect(0, 0, m.width, m.height);

      // Layer guide lines + headers
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      for (let idx = 0; idx < m.layersNodes.length; idx++) {
        const arr = m.layersNodes[idx];
        if (!arr.length) continue;
        const x = arr[0].x;
        ctx.save();
        ctx.strokeStyle = "rgba(255,255,255,0.045)";
        ctx.setLineDash([3, 4]);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, 36);
        ctx.lineTo(x, m.height - 20);
        ctx.stroke();
        ctx.restore();
        ctx.fillStyle = "#90909b";
        ctx.fillText(m.layerTitles[idx] || `L${idx}`, x, 22);
      }

      const tau = this.threshold;
      const focusNode = this.hoveredNodeId;
      const focusEdge = this.hoveredEdgeId;
      const hasFocus = Boolean(focusNode || focusEdge);
      const activeByNode = new Map();
      const connectedNodes = new Set();
      if (focusNode) connectedNodes.add(focusNode);

      for (let i = 0; i < m.edges.length; i++) {
        const e = m.edges[i];
        if (e.enabled === false || Math.abs(e.weight) < tau) continue;
        activeByNode.set(e.from, (activeByNode.get(e.from) || 0) + 1);
        activeByNode.set(e.to, (activeByNode.get(e.to) || 0) + 1);
        if (focusNode && (e.from === focusNode || e.to === focusNode)) {
          connectedNodes.add(e.from);
          connectedNodes.add(e.to);
        }
        if (focusEdge && e.id === focusEdge) {
          connectedNodes.add(e.from);
          connectedNodes.add(e.to);
        }
      }

      // Draw all visible edges in a single fast pass
      ctx.lineCap = "round";
      const invMaxW = 1.0 / Math.max(1e-6, m.maxAbsWeight);
      for (let i = 0; i < m.edges.length; i++) {
        const e = m.edges[i];
        const absW = Math.abs(e.weight);
        if (e.enabled === false || absW < tau) continue;
        const src = m.nodeMap.get(e.from);
        const dst = m.nodeMap.get(e.to);
        if (!src || !dst) continue;
        const norm = Math.min(1.0, absW * invMaxW);
        let opacity = 0.14 + 0.72 * Math.pow(norm, 0.78);
        let width = 0.65 + 2.5 * Math.pow(norm, 0.85);
        if (hasFocus) {
          const hit = focusEdge ? e.id === focusEdge : (e.from === focusNode || e.to === focusNode);
          opacity = hit ? 0.96 : 0.05;
          if (hit) width = Math.max(1.8, width * 1.35);
        }
        ctx.strokeStyle = e.recurrent ? "#f5c451" : (e.weight >= 0 ? "#34d399" : "#fb7185");
        ctx.globalAlpha = opacity;
        ctx.lineWidth = width;
        if (e.recurrent) ctx.setLineDash([4, 3]);
        else ctx.setLineDash([]);
        ctx.beginPath();
        if (e.recurrent && src.id === dst.id) {
          ctx.moveTo(src.x, src.y - 10);
          ctx.bezierCurveTo(src.x - 24, src.y - 42, src.x + 24, src.y - 42, src.x + 1, src.y - 10);
        } else if (e.recurrent) {
          const mx = 0.5 * (src.x + dst.x);
          const lift = Math.min(src.y, dst.y) - 46;
          ctx.moveTo(src.x, src.y);
          ctx.quadraticCurveTo(mx, lift, dst.x, dst.y);
        } else {
          const dx = Math.max(24, (dst.x - src.x) * 0.42);
          ctx.moveTo(src.x, src.y);
          ctx.bezierCurveTo(src.x + dx, src.y, dst.x - dx, dst.y, dst.x, dst.y);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1.0;

      // Draw nodes + live activations + output bars
      const radiusBase = this._nodeRadiusBase || 10;
      const inLabelPx = Number(m.inLabelPx || 62);
      const outLabelPx = Number(m.outLabelPx || 54);
      const compactOut = m.layersNodes[m.layersNodes.length - 1]?.length >= 10;
      const liveOn = Boolean(this.liveActivations && this.viewMode === "substrate");

      for (let i = 0; i < m.nodes.length; i++) {
        const n = m.nodes[i];
        const actMeta = getActMeta(n.activationName || n.activationCode || "tanh");
        const isIn = n.kind === "input";
        const isOut = n.kind === "output";
        const r = isIn || isOut ? radiusBase + 1 : radiusBase;
        const strokeCol = isIn ? "#93c5fd" : isOut ? "#e4e4e7" : actMeta.color;
        let fillCol = "#14141a";
        const deg = activeByNode.get(n.id) || 0;
        let op = 1.0;
        if (hasFocus) op = connectedNodes.has(n.id) ? 1.0 : 0.22;
        else if (this.hideIsolated && deg === 0) op = 0.18;

        const liveVal = liveOn ? this._getLiveActivationForNode(n) : null;
        if (liveVal !== null) {
          const scaleDiv = n.layer === 0 ? 2.5 : 1.0;
          const mag = Math.min(1.0, Math.abs(liveVal) / scaleDiv);
          fillCol = liveVal >= 0
            ? `rgba(52, 211, 153, ${(0.14 + 0.72 * mag).toFixed(2)})`
            : `rgba(251, 113, 133, ${(0.14 + 0.72 * mag).toFixed(2)})`;
        }

        ctx.globalAlpha = op;
        ctx.fillStyle = fillCol;
        ctx.strokeStyle = connectedNodes.has(n.id) && hasFocus ? "#ffffff" : strokeCol;
        ctx.lineWidth = isIn || isOut ? 1.8 : 1.5;
        ctx.beginPath();
        ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Activation short badge inside hidden node
        if (!isIn && !isOut && r >= 9) {
          ctx.fillStyle = actMeta.color;
          ctx.font = "600 7.5px ui-monospace, SFMono-Regular, Menlo, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(actMeta.short.slice(0, 4), n.x, n.y + 0.5);
        }

        // Input / Output labels
        if (isIn) {
          ctx.fillStyle = "#d4d4d8";
          ctx.font = `600 ${radiusBase <= 8 ? 8.5 : 10}px ui-monospace, SFMono-Regular, Menlo, monospace`;
          ctx.textAlign = "end";
          ctx.textBaseline = "middle";
          ctx.fillText(n.label, n.x - r - 6, n.y);
          if (liveVal !== null) {
            ctx.fillStyle = "#a1a1aa";
            ctx.font = "500 8px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.fillText(liveVal.toFixed(2), n.x - r - 6, n.y + 10);
          }
        } else if (isOut) {
          ctx.fillStyle = "#f4f4f5";
          ctx.font = `600 ${radiusBase <= 8 ? 8.5 : 10}px ui-monospace, SFMono-Regular, Menlo, monospace`;
          ctx.textAlign = "start";
          ctx.textBaseline = "middle";
          ctx.fillText(n.label, n.x + r + 7, n.y);
          // Live output bar
          if (liveVal !== null) {
            const barW = Math.max(24, Math.min(48, outLabelPx - 14));
            const halfW = barW * 0.5;
            const bx = n.x + r + 8;
            const by = n.y + (compactOut ? 6 : 8);
            const cx = bx + halfW;
            ctx.fillStyle = "rgba(255,255,255,0.08)";
            ctx.fillRect(bx, by, barW, 4);
            const clamped = Math.max(-1.0, Math.min(1.0, liveVal));
            const wPx = Math.abs(clamped) * halfW;
            ctx.fillStyle = clamped >= 0 ? "#34d399" : "#fb7185";
            ctx.fillRect(clamped >= 0 ? cx : cx - wPx, by, wPx, 4);
          }
        }
      }
      ctx.restore();
    }

    _buildSvgForExport() {
      const m = this.model;
      const svg = elSvg("svg", {
        viewBox: `0 0 ${m.width} ${m.height}`,
        class: "det-nv-svg",
        preserveAspectRatio: "xMidYMid meet",
      });
      svg.appendChild(elSvg("rect", { x: 0, y: 0, width: m.width, height: m.height, rx: 12, fill: "#0b0b0f" }));
      const tau = this.threshold;
      for (const e of m.edges) {
        const absW = Math.abs(e.weight);
        if (e.enabled === false || absW < tau) continue;
        const src = m.nodeMap.get(e.from);
        const dst = m.nodeMap.get(e.to);
        if (!src || !dst) continue;
        const norm = Math.min(1.0, absW / Math.max(1e-6, m.maxAbsWeight));
        svg.appendChild(elSvg("path", {
          d: this._edgePath(src, dst, e),
          fill: "none",
          stroke: e.recurrent ? "#f5c451" : (e.weight >= 0 ? "#34d399" : "#fb7185"),
          "stroke-opacity": (0.14 + 0.72 * Math.pow(norm, 0.78)).toFixed(3),
          "stroke-width": (0.65 + 2.5 * Math.pow(norm, 0.85)).toFixed(2),
          "stroke-linecap": "round",
        }));
      }
      const r = this._nodeRadiusBase || 10;
      for (const n of m.nodes) {
        const actMeta = getActMeta(n.activationName || n.activationCode || "tanh");
        const strokeCol = n.kind === "input" ? "#93c5fd" : n.kind === "output" ? "#e4e4e7" : actMeta.color;
        svg.appendChild(elSvg("circle", { cx: n.x, cy: n.y, r, fill: "#14141a", stroke: strokeCol, "stroke-width": "1.6" }));
      }
      return svg;
    }

    _edgePath(src, dst, edge) {
      if (src.id === dst.id) {
        const r = 18;
        return `M ${src.x} ${src.y - 8} C ${src.x - r} ${src.y - 28}, ${src.x + r} ${src.y - 28}, ${src.x} ${src.y - 8}`;
      }
      if (edge.recurrent || src.layer >= dst.layer) {
        const lift = 28 + Math.abs(src.x - dst.x) * 0.14;
        const my = Math.min(src.y, dst.y) - lift;
        return `M ${src.x} ${src.y} Q ${(src.x + dst.x) * 0.5} ${my} ${dst.x} ${dst.y}`;
      }
      const skipLayers = dst.layer - src.layer;
      if (skipLayers > 1) {
        const bend = ((src.index + dst.index) % 2 === 0 ? -1 : 1) * (18 + 10 * skipLayers);
        const cx = (src.x + dst.x) * 0.5;
        const cy = (src.y + dst.y) * 0.5 + bend;
        return `M ${src.x} ${src.y} Q ${cx} ${cy} ${dst.x} ${dst.y}`;
      }
      const dx = (dst.x - src.x) * 0.48;
      return `M ${src.x} ${src.y} C ${src.x + dx} ${src.y}, ${dst.x - dx} ${dst.y}, ${dst.x} ${dst.y}`;
    }

    _applyFilterState() {
      if (!this.model || this.viewMode === "matrices") return;
      if (this._graphCanvas) {
        this._scheduleCanvasRedraw();
        if (!this.hoveredNodeId && !this.hoveredEdgeId) this._updateMetaBar();
        return;
      }
      const m = this.model;
      const tau = this.threshold;
      const activeByNode = new Map();
      for (const n of m.nodes) activeByNode.set(n.id, 0);

      const focusNode = this.hoveredNodeId;
      const focusEdge = this.hoveredEdgeId;
      const connectedNodes = new Set();
      if (focusNode) connectedNodes.add(focusNode);

      // First pass: check active edges & collect hover neighbors
      for (const { edge } of this._edgeDom.values()) {
        const isEnabled = edge.enabled !== false;
        const passes = isEnabled && Math.abs(edge.weight) >= tau;
        if (passes) {
          activeByNode.set(edge.from, (activeByNode.get(edge.from) || 0) + 1);
          activeByNode.set(edge.to, (activeByNode.get(edge.to) || 0) + 1);
        }
        if (focusNode && passes && (edge.from === focusNode || edge.to === focusNode)) {
          connectedNodes.add(edge.from);
          connectedNodes.add(edge.to);
        }
        if (focusEdge && edge.id === focusEdge) {
          connectedNodes.add(edge.from);
          connectedNodes.add(edge.to);
        }
      }

      const hasFocus = Boolean(focusNode || focusEdge);

      for (const { path, edge } of this._edgeDom.values()) {
        const isEnabled = edge.enabled !== false;
        const absW = Math.abs(edge.weight);
        const passes = isEnabled && absW >= tau;
        if (!passes) {
          path.style.display = "none";
          continue;
        }
        path.style.display = "";
        const norm = Math.min(1.0, absW / Math.max(1e-6, m.maxAbsWeight));
        const isPos = edge.weight >= 0;
        const stroke = edge.recurrent ? "#f5c451" : isPos ? "#34d399" : "#fb7185";
        let opacity = 0.14 + 0.72 * Math.pow(norm, 0.78);
        let width = 0.65 + 2.5 * Math.pow(norm, 0.85);

        if (hasFocus) {
          const hit = focusEdge
            ? edge.id === focusEdge
            : edge.from === focusNode || edge.to === focusNode;
          opacity = hit ? 0.96 : 0.05;
          if (hit) width = Math.max(1.8, width * 1.35);
        }
        path.setAttribute("stroke", stroke);
        path.setAttribute("stroke-opacity", opacity.toFixed(3));
        path.setAttribute("stroke-width", width.toFixed(2));
        if (edge.recurrent) {
          path.setAttribute("stroke-dasharray", "4 3");
        } else {
          path.removeAttribute("stroke-dasharray");
        }
      }

      for (const { group, circle, node, strokeCol } of this._nodeDom.values()) {
        const deg = activeByNode.get(node.id) || 0;
        let op = 1.0;
        if (hasFocus) {
          op = connectedNodes.has(node.id) ? 1.0 : 0.22;
        } else if (this.hideIsolated && deg === 0) {
          op = 0.18;
        }
        group.setAttribute("opacity", op.toFixed(2));
        circle.setAttribute("stroke", connectedNodes.has(node.id) && hasFocus ? "#ffffff" : strokeCol);
      }

      this._updateMetaBar();
    }

    _onHoverNode(node) {
      this.hoveredNodeId = node.id;
      this.hoveredEdgeId = null;
      this._applyFilterState();

      const incoming = [];
      const outgoing = [];
      for (const e of this.model.edges) {
        if (e.enabled === false || Math.abs(e.weight) < this.threshold) continue;
        if (e.to === node.id) incoming.push(e);
        if (e.from === node.id) outgoing.push(e);
      }
      incoming.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
      outgoing.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));

      const liveVal = this._getLiveActivationForNode(node);
      const parts = [
        `${node.kind.toUpperCase()} "${node.label}"`,
        node.kind === "input" ? "" : `act=${node.activationName || "tanh"}`,
        node.kind === "input" || this.model.kind === "populora" ? "" : `bias=${formatWeight(node.bias || 0)}`,
        liveVal !== null ? `val=${formatWeight(liveVal)}` : "",
        `in=${incoming.length}`,
        `out=${outgoing.length}`,
      ].filter(Boolean);

      if (incoming.length) {
        const topIn = incoming.slice(0, 3).map((e) => {
          const src = this.model.nodeMap.get(e.from);
          return `${src ? src.label : e.from}:${formatWeight(e.weight)}`;
        });
        parts.push(`top-in=[${topIn.join(", ")}]`);
      }
      if (outgoing.length) {
        const topOut = outgoing.slice(0, 3).map((e) => {
          const dst = this.model.nodeMap.get(e.to);
          return `${dst ? dst.label : e.to}:${formatWeight(e.weight)}`;
        });
        parts.push(`top-out=[${topOut.join(", ")}]`);
      }
      this.detailBar.textContent = parts.join("  ·  ");
    }

    _onHoverEdge(edge) {
      this.hoveredEdgeId = edge.id;
      this.hoveredNodeId = null;
      this._applyFilterState();
      const src = this.model.nodeMap.get(edge.from);
      const dst = this.model.nodeMap.get(edge.to);
      const tag = edge.recurrent ? " [recurrent]" : "";
      this.detailBar.textContent = `${src ? src.label : edge.from}  --->  ${dst ? dst.label : edge.to}${tag}   |   w = ${formatWeight(edge.weight)}`;
    }

    _getLiveActivationForNode(node) {
      const acts = this.liveActivations;
      if (!acts || !node || this.viewMode !== "substrate") return null;
      if (!Array.isArray(acts)) {
        const raw = acts[node.id];
        return raw !== undefined && Number.isFinite(Number(raw)) ? Number(raw) : null;
      }
      const layerVals = acts[node.layer];
      if (!Array.isArray(layerVals) || node.index < 0 || node.index >= layerVals.length) return null;
      const v = Number(layerVals[node.index]);
      return Number.isFinite(v) ? v : null;
    }

    _clearHover() {
      this.hoveredNodeId = null;
      this.hoveredEdgeId = null;
      this._applyFilterState();
      this.detailBar.textContent = this.model && this.model.kind === "populora" && !this.model.hasAdapters
        ? "Archived PopuLoRA lineage ancestor — full LoRA adapter weights are only retained on live generation individuals."
        : "Hover any neuron or synapse to inspect weights, activations, and receptive paths.";
    }

    _paintLiveActivations() {
      const m = this.model;
      const acts = this.liveActivations;
      if (!m || this.viewMode !== "substrate") return;
      if (this._graphCanvas) {
        for (let i = 0; i < m.nodes.length; i++) {
          const n = m.nodes[i];
          const bar = this._outputBarDom.get(n.id);
          if (!bar) continue;
          const v = this._getLiveActivationForNode(n);
          if (v === null || !Number.isFinite(v)) {
            bar.barFill.setAttribute("width", "0");
          } else {
            const clamped = Math.max(-1.0, Math.min(1.0, v));
            const wPx = Math.abs(clamped) * bar.halfW;
            bar.barFill.setAttribute("width", wPx.toFixed(1));
            bar.barFill.setAttribute("x", (clamped >= 0 ? bar.cx : bar.cx - wPx).toFixed(1));
            bar.barFill.setAttribute("fill", clamped >= 0 ? "#34d399" : "#fb7185");
          }
        }
        this._scheduleCanvasRedraw();
        return;
      }

      const applyNodeVal = (node, v, scaleDiv) => {
        const dom = this._nodeDom.get(node.id);
        if (!dom) return;
        if (v === null || v === undefined || !Number.isFinite(v)) {
          dom.circle.setAttribute("fill", dom.fillCol);
          dom.liveValText.setAttribute("opacity", "0");
          const bar = this._outputBarDom.get(node.id);
          if (bar) bar.barFill.setAttribute("width", "0");
          return;
        }
        const mag = Math.min(1.0, Math.abs(v) / scaleDiv);
        dom.circle.setAttribute(
          "fill",
          v >= 0
            ? `rgba(52, 211, 153, ${(0.14 + 0.72 * mag).toFixed(2)})`
            : `rgba(251, 113, 133, ${(0.14 + 0.72 * mag).toFixed(2)})`
        );
        if (node.kind === "output" || node.kind === "input") {
          dom.liveValText.textContent = v.toFixed(2);
          dom.liveValText.setAttribute("opacity", "0.85");
        }
        const bar = this._outputBarDom.get(node.id);
        if (bar) {
          const clamped = Math.max(-1.0, Math.min(1.0, v));
          const wPx = Math.abs(clamped) * bar.halfW;
          bar.barFill.setAttribute("width", wPx.toFixed(1));
          bar.barFill.setAttribute("x", (clamped >= 0 ? bar.cx : bar.cx - wPx).toFixed(1));
          bar.barFill.setAttribute("fill", clamped >= 0 ? "#34d399" : "#fb7185");
        }
      };

      if (!acts) {
        for (const n of m.nodes) applyNodeVal(n, null, 1.0);
        return;
      }

      if (!Array.isArray(acts)) {
        for (const n of m.nodes) {
          const raw = acts[n.id];
          applyNodeVal(n, raw !== undefined ? Number(raw) : null, n.layer === 0 ? 2.5 : 1.0);
        }
        return;
      }

      for (let l = 0; l < m.layersNodes.length; l++) {
        const layerVals = acts[l];
        const nodes = m.layersNodes[l];
        if (!Array.isArray(layerVals) || !nodes) continue;
        for (let i = 0; i < nodes.length && i < layerVals.length; i++) {
          applyNodeVal(nodes[i], Number(layerVals[i] || 0), l === 0 ? 2.5 : 1.0);
        }
      }
    }

    _drawCppnSlice(genome, isControl, canvas) {
      const ctx = canvas.getContext("2d");
      const sz = canvas.width;
      const img = ctx.createImageData(sz, sz);
      const data = img.data;
      const h1 = new Float32Array(12);
      const h2 = new Float32Array(12);
      const h3 = new Float32Array(12);
      const outRgb = new Float32Array(3);
      for (let py = 0; py < sz; py++) {
        const y = 1.0 - (2.0 * py) / (sz - 1);
        for (let px = 0; px < sz; px++) {
          const x = (2.0 * px) / (sz - 1) - 1.0;
          const x2 = isControl ? 0.0 : Math.min(Math.SQRT2, Math.hypot(x, y));
          evalCppnPoint(genome, x, y, x2, 1.0, h1, h2, h3, outRgb);
          const off = (py * sz + px) * 4;
          if (isControl) {
            const wVal = outRgb[0] * 2.0 - 1.0;
            if (wVal >= 0) {
              data[off] = 16;
              data[off + 1] = Math.round(40 + 185 * wVal);
              data[off + 2] = Math.round(32 + 125 * wVal);
            } else {
              const neg = -wVal;
              data[off] = Math.round(40 + 210 * neg);
              data[off + 1] = Math.round(20 + 60 * neg);
              data[off + 2] = Math.round(30 + 95 * neg);
            }
          } else {
            data[off] = Math.round(outRgb[0] * 255);
            data[off + 1] = Math.round(outRgb[1] * 255);
            data[off + 2] = Math.round(outRgb[2] * 255);
          }
          data[off + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    }

    _renderMatrices() {
      const m = this.model;
      this.stage.innerHTML = "";
      if (!m.matrices || m.matrices.length === 0) {
        const msg = m.kind === "populora" && !m.hasAdapters
          ? "Archived PopuLoRA lineage ancestor — full LoRA adapter matrices are only retained on live generation individuals."
          : "No weight matrices available for this individual.";
        this.stage.appendChild(elHtml("div", "det-nv-empty", msg));
        this.detailBar.textContent = msg;
        return;
      }
      const wrap = elHtml("div", "det-nv-matrices");
      let anyBias = false;

      for (const mat of m.matrices) {
        const card = elHtml("div", "det-nv-matrix-card");
        card.appendChild(elHtml("div", "det-nv-matrix-title", mat.title));

        const rows = mat.dIn;
        const cols = mat.dOut;
        const showBias = mat.hasBias !== false && mat.b && mat.b.length >= cols;
        if (showBias) anyBias = true;
        const cellW = cols > 18 ? 14 : cols > 10 ? 18 : 22;
        const cellH = rows > 18 ? 13 : rows > 10 ? 17 : 21;
        const padLeft = 74;
        const padTop = 58;
        const biasGap = 8;
        const width = padLeft + cols * cellW + 18;
        const height = padTop + rows * cellH + (showBias ? biasGap + cellH : 0) + 14;

        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        canvas.className = "det-nv-matrix-canvas";
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#0b0b0f";
        ctx.fillRect(0, 0, width, height);

        let maxW = 1e-6;
        for (let k = 0; k < mat.w.length; k++) {
          const a = Math.abs(mat.w[k]);
          if (a > maxW) maxW = a;
        }

        // Column labels (rotated -45 deg for compact readability)
        ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
        ctx.fillStyle = "#fde68a";
        for (let j = 0; j < cols; j++) {
          ctx.save();
          ctx.translate(padLeft + j * cellW + cellW * 0.55, padTop - 6);
          ctx.rotate(-Math.PI / 4);
          ctx.textAlign = "left";
          ctx.fillText(String(mat.colLabels[j] || j).slice(0, 9), 0, 0);
          ctx.restore();
        }

        // Row labels & weight cells
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i < rows; i++) {
          const y = padTop + i * cellH;
          ctx.fillStyle = "#bae6fd";
          ctx.fillText(String(mat.rowLabels[i] || i).slice(0, 10), padLeft - 6, y + cellH * 0.5);
          for (let j = 0; j < cols; j++) {
            const x = padLeft + j * cellW;
            const val = mat.w[i * cols + j];
            ctx.fillStyle = "#141418";
            ctx.fillRect(x + 0.5, y + 0.5, cellW - 1, cellH - 1);
            ctx.fillStyle = weightToColor(val, maxW);
            ctx.fillRect(x + 0.5, y + 0.5, cellW - 1, cellH - 1);
          }
        }

        // Destination bias row aligned beneath each output column j = 0..cols-1
        const by = padTop + rows * cellH + biasGap;
        if (showBias) {
          let maxB = 1e-6;
          for (let j = 0; j < mat.b.length; j++) {
            const a = Math.abs(mat.b[j]);
            if (a > maxB) maxB = a;
          }
          ctx.fillStyle = "#a1a1aa";
          ctx.fillText("bias b", padLeft - 6, by + cellH * 0.5);
          for (let j = 0; j < cols; j++) {
            const x = padLeft + j * cellW;
            ctx.fillStyle = "#141418";
            ctx.fillRect(x + 0.5, by + 0.5, cellW - 1, cellH - 1);
            ctx.fillStyle = weightToColor(mat.b[j] || 0, maxB);
            ctx.fillRect(x + 0.5, by + 0.5, cellW - 1, cellH - 1);
          }
        }

        const defaultHint = anyBias
          ? "Hover any matrix cell to inspect connection weight and destination bias."
          : "Hover any matrix cell to inspect LoRA \u0394W weight entry.";

        canvas.addEventListener("mousemove", (ev) => {
          const rect = canvas.getBoundingClientRect();
          const sx = ((ev.clientX - rect.left) * canvas.width) / Math.max(1, rect.width);
          const sy = ((ev.clientY - rect.top) * canvas.height) / Math.max(1, rect.height);
          const col = Math.floor((sx - padLeft) / cellW);
          if (col < 0 || col >= cols) return;
          if (showBias && sy >= by && sy <= by + cellH) {
            this.detailBar.textContent = `bias[${mat.colLabels[col]}]  =  ${formatWeight(mat.b[col] || 0)}`;
            return;
          }
          const row = Math.floor((sy - padTop) / cellH);
          if (row >= 0 && row < rows) {
            const val = mat.w[row * cols + col];
            if (showBias) {
              const bVal = mat.b[col] || 0;
              this.detailBar.textContent = `${mat.rowLabels[row]}  ->  ${mat.colLabels[col]}   |   w = ${formatWeight(val)}   \u00b7   dst bias = ${formatWeight(bVal)}`;
            } else {
              this.detailBar.textContent = `${mat.rowLabels[row]}  ->  ${mat.colLabels[col]}   |   \u0394w = ${formatWeight(val)}`;
            }
          }
        });
        canvas.addEventListener("mouseleave", () => {
          this.detailBar.textContent = defaultHint;
        });

        card.appendChild(canvas);
        wrap.appendChild(card);
      }

      this.stage.appendChild(wrap);
      this.detailBar.textContent = anyBias
        ? "Hover any matrix cell to inspect connection weight and destination bias."
        : "Hover any matrix cell to inspect LoRA \u0394W weight entry.";
    }

    exportSvg() {
      if (!this.model || typeof XMLSerializer === "undefined" || typeof Blob === "undefined") return;
      const svgNode = this.svgEl || this._buildSvgForExport();
      const serializer = new XMLSerializer();
      const raw = serializer.serializeToString(svgNode);
      const blob = new Blob([raw], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const slug = String(this.taskSpec?.task || this.taskSpec?.id || "network").replace(/[^a-z0-9_-]/gi, "_");
      a.download = `network_${slug}_${this.viewMode}.svg`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    destroy() {
      if (this._canvasRaf && typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(this._canvasRaf);
        this._canvasRaf = 0;
      }
      this._graphCanvas = null;
      this.container.innerHTML = "";
      this._nodeDom.clear();
      this._edgeDom.clear();
      this._outputBarDom.clear();
    }
  }

  const api = {
    ACTIVATION_META,
    getActMeta,
    applyActivation,
    decodeHyperNeatWeights,
    buildSubstrateGraph,
    buildCppnGraph,
    buildNeatDagGraph,
    buildGraphModel,
    NetworkInspector,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  global.DetNetworkViz = api;
})(typeof window !== "undefined" ? window : globalThis);
