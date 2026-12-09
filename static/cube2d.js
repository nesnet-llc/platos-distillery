// Flat accuracy grid. Same cells, colors, and labels as the old cubes,
// drawn as rounded tiles instead of a 3D mesh.

const GAP = 1.18;
const SIZE = 0.92;
const GAP_RATIO = (GAP - SIZE) / SIZE;

const KEY_COLOR = scale3(hexLinear(0xfff4e0), 1.15);
const FILL_COLOR = scale3(hexLinear(0x6ea8ff), 0.35);
const RIM_COLOR = scale3(hexLinear(0xd4b15f), 1.2);
const SKY = scale3(hexLinear(0xc9d4ff), 0.7);
const GROUND = scale3(hexLinear(0x1a140c), 0.7);
const AMBIENT = [0.18, 0.18, 0.18];
const EMPTY_ALBEDO = hexLinear(0x1a1f29);
const GOLD = hexLinear(0xd4b15f);
const CLEAR_F0 = [0.04, 0.04, 0.04];
const ACES_IN = [
  [0.59719, 0.35458, 0.04823],
  [0.07600, 0.90834, 0.01566],
  [0.02840, 0.13383, 0.83777],
];
const ACES_OUT = [
  [1.60475, -0.53108, -0.07367],
  [-0.10208, 1.10813, -0.00605],
  [-0.00327, -0.07276, 1.07602],
];
const KEY_DIR = normalize([6, 10, 8]);
const FILL_DIR = normalize([-8, 4, -6]);
const FACE_CAM = makeCamera([-0.42, 0.0836, 7.92], [-0.42, -0.55, 0], 38, 468, 270);
const FACE_LIGHTS = lightFrame(FACE_CAM);

export function createCubeView(container, api, lib) {
  const { cellKey, questionScores } = lib;
  const canvas = document.createElement("canvas");
  canvas.setAttribute("aria-hidden", "true");
  const ctx = canvas.getContext("2d");
  container.appendChild(canvas);

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip3d";
  container.appendChild(tooltip);

  const labelLayer = document.createElement("div");
  labelLayer.className = "cube-labels";
  container.appendChild(labelLayer);

  const cubes = new Map();
  let ordered = [];
  let placedSig = "";
  let pickItems = [];
  let disposed = false;
  let raf = 0;

  function addLabel(text, cls) {
    const node = document.createElement("span");
    node.className = "cube-label " + cls;
    node.textContent = text;
    labelLayer.appendChild(node);
    return node;
  }

  function placeLabel(node, x, y, edge) {
    const shift = edge === "right" ? "-100%, -50%" : "-50%, -50%";
    node.style.display = "";
    node.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(${shift})`;
  }

  function buildCube(pass, layers) {
    const cells = new Map();
    for (let di = 0; di < layers.dL.length; di++) {
      for (let ei = 0; ei < layers.eL.length; ei++) {
        for (let ri = 0; ri < layers.rL.length; ri++) {
          const k = cellKey(layers.dL[di], layers.eL[ei], layers.rL[ri]);
          cells.set(k, {
            key: k,
            pass,
            donor: layers.dL[di],
            echo: layers.eL[ei],
            recipient: layers.rL[ri],
            di,
            ei,
            ri,
            scale: 1,
            popping: false,
            animToken: 0,
            empty: true,
            acc: null,
            hits: null,
            n: null,
            deltaVariant: null,
            echoHits: null,
            baked: 0,
            selected: false,
          });
        }
      }
    }
    const labels = [];
    const echoLabels = layers.eL.map((layer, ei) => {
      const node = addLabel("E" + layer, "echo");
      labels.push(node);
      return { ei, node };
    });
    const colLabels = [];
    layers.dL.forEach((donor, di) => {
      layers.rL.forEach((layer, ri) => {
        const node = addLabel("R" + layer, "recipient");
        labels.push(node);
        colLabels.push({ di, ri, node });
      });
    });
    const donorLabels = [];
    layers.dL.forEach((layer, di) => {
      if (layer == null) return;
      const node = addLabel("D" + layer, "donor");
      labels.push(node);
      donorLabels.push({ di, node });
    });
    return {
      pass,
      cells,
      seen: new Set(),
      layersKey: layers.key,
      layers,
      labels,
      echoLabels,
      colLabels,
      donorLabels,
      frame: null,
    };
  }

  function dropCube(pass) {
    const cube = cubes.get(pass);
    if (!cube) return;
    cube.labels.forEach((node) => node.remove());
    cubes.delete(pass);
  }

  function syncFeedClearance() {
    const footer = 42;
    const rootStyle = document.documentElement.style;
    const card = container.closest("#cubeCard");
    const feed = document.querySelector(".feed-float");
    const hidden = !card || !feed
      || document.body.classList.contains("shot-cube")
      || getComputedStyle(card).display === "none";
    if (hidden) {
      rootStyle.setProperty("--feed-bottom", footer + "px");
      return;
    }
    const feedRight = feed.offsetWidth;
    const cubeBox = card.getBoundingClientRect();
    const feedTop = feed.getBoundingClientRect().top;
    if (cubeBox.width < 8 || cubeBox.left >= feedRight - 4 || cubeBox.bottom <= feedTop + 8) {
      rootStyle.setProperty("--feed-bottom", footer + "px");
      return;
    }
    const bottom = Math.max(footer, Math.round(window.innerHeight - cubeBox.top + 16));
    rootStyle.setProperty("--feed-bottom", bottom + "px");
  }

  function layout(list) {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    const shot = document.body.classList.contains("shot-cube");
    const anyDonor = list.some((cube) => cube.layers.dL.some((layer) => layer != null));
    const padL = shot ? 84 : 42;
    const padR = padL;
    const padT = anyDonor ? (shot ? 40 : 22) : (shot ? 18 : 10);
    const padB = shot ? 52 : 30;
    const availW = Math.max(8, w - padL - padR);
    const availH = Math.max(8, h - padT - padB);

    function widthAt(cell) {
      const g = cell * GAP_RATIO;
      const donorGap = cell * 0.9;
      const passGap = cell * 1.45;
      let total = 0;
      list.forEach((cube, i) => {
        const nr = cube.layers.rL.length;
        const nd = cube.layers.dL.length;
        const slab = nr * cell + Math.max(0, nr - 1) * g;
        if (i) total += passGap;
        total += nd * slab + Math.max(0, nd - 1) * donorGap;
      });
      return total;
    }

    let rows = 1;
    list.forEach((cube) => {
      rows = Math.max(rows, cube.layers.eL.length);
    });
    const cellH = availH / (rows + Math.max(0, rows - 1) * GAP_RATIO);
    const cellW = availW / Math.max(1, widthAt(1));
    const cell = Math.max(4, Math.min(cellH, cellW));
    const g = cell * GAP_RATIO;
    const donorGap = cell * 0.9;
    const passGap = cell * 1.45;
    const gridH = rows * cell + Math.max(0, rows - 1) * g;
    const contentW = widthAt(cell);
    let x = padL + Math.max(0, (availW - contentW) / 2);
    const y = padT + Math.max(0, (availH - gridH) / 2);
    const labelGap = Math.max(shot ? 18 : 15, cell * 0.22);

    list.forEach((cube) => {
      const nr = cube.layers.rL.length;
      const nd = cube.layers.dL.length;
      const slab = nr * cell + Math.max(0, nr - 1) * g;
      const passW = nd * slab + Math.max(0, nd - 1) * donorGap;
      const ne = cube.layers.eL.length;
      const slabH = ne * cell + Math.max(0, ne - 1) * g;
      const frame = { x, y: y + (gridH - slabH), cell, g, slab, donorGap, passW, slabH };
      cube.frame = frame;
      cube.echoLabels.forEach((label) => {
        placeLabel(label.node, frame.x - 8, slotY(frame, ne, label.ei) + cell / 2, "right");
      });
      cube.colLabels.forEach((label) => {
        placeLabel(label.node, slotX(frame, label.di, label.ri) + cell / 2, frame.y + frame.slabH + labelGap, "center");
      });
      cube.donorLabels.forEach((label) => {
        const slabX = frame.x + label.di * (frame.slab + frame.donorGap);
        placeLabel(label.node, slabX + frame.slab / 2, frame.y - labelGap, "center");
      });
      x += passW + passGap;
    });
    syncFeedClearance();
  }

  function paintCell(cell, ev, animatePop) {
    const acc = ev ? ev.echo_delta_accuracy : null;
    const empty = acc == null || Number.isNaN(acc);
    cell.empty = empty;
    cell.acc = empty ? null : acc;
    cell.hits = ev ? ev.echo_delta_hits : null;
    cell.n = ev ? ev.n_pairs : null;
    cell.deltaVariant = ev ? ev.echo_delta_variant : null;
    cell.echoHits = ev ? ev.echo_hits : null;
    if (animatePop && !empty) startPop(cell);
  }

  function startPop(cell) {
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduced) {
      cell.popping = false;
      cell.scale = cell.selected ? 1.12 : 1;
      return;
    }
    cell.popping = true;
    cell.scale = 0.15;
    const start = performance.now();
    const token = ++cell.animToken;
    const step = (now) => {
      if (disposed || cell.animToken !== token) return;
      const u = Math.min(1, (now - start) / 420);
      const e = 1 - (1 - u) ** 3;
      const s = 0.15 + 0.85 * e + 0.08 * Math.sin(u * Math.PI);
      cell.scale = u < 1 ? s : (cell.selected ? 1.12 : 1);
      draw();
      if (u < 1) raf = requestAnimationFrame(step);
      else cell.popping = false;
    };
    raf = requestAnimationFrame(step);
  }

  function applyCell(cube, k, ev, animate) {
    const cell = cube.cells.get(k);
    if (!cell || !ev) return;
    const fresh = animate && !cube.seen.has(k);
    cube.seen.add(k);
    paintCell(cell, ev, fresh);
  }

  function highlight(pass, key) {
    cubes.forEach((cube) => {
      const active = cube.pass === pass;
      cube.cells.forEach((cell, k) => {
        const on = active && key != null && k === key;
        cell.selected = on;
        if (!cell.popping) cell.scale = on ? 1.12 : 1;
      });
    });
  }

  function cubieText(cell) {
    const dBit = cell.donor != null ? `D${cell.donor} · ` : "";
    const head = `Pass ${cell.pass} · ${dBit}E${cell.echo} → R${cell.recipient}`;
    if (cell.empty) return head + "\nwaiting…";
    const pct = ((cell.acc || 0) * 100).toFixed(1) + "%";
    const line = cell.echoHits == null ? "" : `\necho ${cell.echoHits}/${cell.n}`;
    return head + `\necho+Δ ${cell.hits}/${cell.n}  (${pct})` + line + `\nbaked ${cell.baked || 0}`;
  }

  function hitAt(x, y) {
    for (let i = pickItems.length - 1; i >= 0; i--) {
      const item = pickItems[i];
      if (x >= item.x && y >= item.y && x < item.x + item.w && y < item.y + item.h) return item.cell;
    }
    return null;
  }

  function localPoint(event) {
    const rect = container.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }

  function onMove(event) {
    const [x, y] = localPoint(event);
    const hit = hitAt(x, y);
    if (hit) {
      tooltip.style.display = "block";
      tooltip.style.left = x + 14 + "px";
      tooltip.style.top = y + 14 + "px";
      tooltip.textContent = cubieText(hit);
      container.style.cursor = "pointer";
    } else {
      tooltip.style.display = "none";
      container.style.cursor = "";
    }
  }

  function onLeave() {
    tooltip.style.display = "none";
    container.style.cursor = "";
  }

  function onClick(event) {
    const [x, y] = localPoint(event);
    const hit = hitAt(x, y);
    if (!hit) return;
    if (api.onSelectPair) api.onSelectPair(hit.key, hit.pass);
    highlight(hit.pass, hit.key);
    draw();
  }

  container.addEventListener("mousemove", onMove);
  container.addEventListener("mouseleave", onLeave);
  container.addEventListener("click", onClick);

  function draw() {
    if (disposed) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const items = [];
    ordered.forEach((cube) => {
      if (!cube.frame) return;
      cube.cells.forEach((cell) => items.push({ cell, cube }));
    });
    items.sort((a, b) => (a.cell.selected ? 1 : 0) - (b.cell.selected ? 1 : 0));
    pickItems = [];
    items.forEach(({ cell, cube }) => {
      const frame = cube.frame;
      const size = frame.cell * cell.scale;
      const x = slotX(frame, cell.di, cell.ri) + (frame.cell - size) / 2;
      const y = slotY(frame, cube.layers.eL.length, cell.ei) + (frame.cell - size) / 2;
      const rgb = faceColor(cell);
      const radius = Math.min(size / 2, Math.max(3, size * 0.16));
      ctx.globalAlpha = cell.empty ? (cell.selected ? 0.72 : 0.2) : 1;
      ctx.fillStyle = "rgb(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + ")";
      ctx.beginPath();
      roundRect(ctx, x, y, size, size, radius);
      ctx.fill();
      if (!cell.empty) {
        const digits = String(cell.baked || 0);
        const fontSize = Math.max(8, Math.min(14, size * (digits.length > 1 ? 0.19 : 0.23)));
        const pad = Math.max(3, size * 0.12);
        ctx.globalAlpha = 1;
        ctx.font = `350 ${fontSize.toFixed(1)}px "Segoe UI", Calibri, sans-serif`;
        ctx.textAlign = "right";
        ctx.textBaseline = "top";
        ctx.shadowBlur = 0;
        ctx.fillStyle = "#000";
        ctx.fillText(digits, x + size - pad, y + pad);
      }
      pickItems.push({ x, y, w: size, h: size, cell });
    });
    ctx.globalAlpha = 1;
  }

  function resize() {
    if (ordered.length) layout(ordered);
    draw();
  }

  const ro = new ResizeObserver(resize);
  ro.observe(container);
  const cardClear = container.closest("#cubeCard");
  if (cardClear) ro.observe(cardClear);
  const feedRo = new ResizeObserver(() => syncFeedClearance());
  const feedClear = document.querySelector(".feed-float");
  if (feedClear) feedRo.observe(feedClear);
  window.addEventListener("resize", syncFeedClearance);
  resize();

  return {
    update(state, opts = {}) {
      tooltip.style.display = "none";
      const sources = Array.isArray(state.passes) && state.passes.length
        ? state.passes
        : [{ pass: state.pass || state.viewPass || 1, setup: state.setup, pairs: state.pairs || {} }];
      const wanted = [];
      sources.forEach((src) => {
        const layers = layersOf(src.setup);
        if (!layers.dL.length || !layers.eL.length || !layers.rL.length) return;
        wanted.push({
          pass: src.pass,
          layers,
          pairs: src.pairs || {},
          scores: questionScores(src.swaps),
          baked: src.keptByCell || {},
        });
      });
      const wantedIds = new Set(wanted.map((row) => row.pass));
      Array.from(cubes.keys()).forEach((pass) => {
        if (!wantedIds.has(pass)) dropCube(pass);
      });
      wanted.forEach((row) => {
        let cube = cubes.get(row.pass);
        if (!cube || cube.layersKey !== row.layers.key) {
          if (cube) dropCube(row.pass);
          cube = buildCube(row.pass, row.layers);
          cubes.set(row.pass, cube);
          placedSig = "";
        }
        const animate = !!opts.live && row.pass === state.livePass;
        cube.cells.forEach((cell, k) => {
          if (!row.pairs[k]) {
            paintCell(cell, null, false);
            cube.seen.delete(k);
          }
        });
        Object.entries(row.pairs).forEach(([k, ev]) => {
          const score = row.scores.get(k);
          const shown = score ? {
            ...ev,
            echo_delta_accuracy: score.acc,
            echo_delta_hits: score.hits,
            n_pairs: score.n,
            echo_delta_variant: null,
          } : ev;
          applyCell(cube, k, shown, animate && !cube.seen.has(k));
        });
        const baked = row.baked || {};
        cube.cells.forEach((cell, k) => {
          const list = baked[k];
          cell.baked = Array.isArray(list) ? list.length : 0;
        });
      });
      ordered = wanted.map((row) => cubes.get(row.pass)).filter(Boolean);
      const aspect = container.clientWidth / Math.max(1, container.clientHeight);
      const sig = ordered.map((cube) => cube.pass + ":" + cube.layersKey).join(",") + "@" + aspect.toFixed(3);
      if (sig !== placedSig) {
        placedSig = sig;
        layout(ordered);
      }
      highlight(state.viewPass || state.pass || 1, state.selectedPair || null);
      draw();
    },
    pose() { return ""; },
    poseDone() { return true; },
    dispose() {
      disposed = true;
      if (raf) cancelAnimationFrame(raf);
      ro.disconnect();
      feedRo.disconnect();
      window.removeEventListener("resize", syncFeedClearance);
      container.removeEventListener("mousemove", onMove);
      container.removeEventListener("mouseleave", onLeave);
      container.removeEventListener("click", onClick);
      cubes.forEach((cube) => cube.labels.forEach((node) => node.remove()));
      canvas.remove();
      tooltip.remove();
      labelLayer.remove();
    },
  };
}

function slotX(frame, di, ri) {
  return frame.x + di * (frame.slab + frame.donorGap) + ri * (frame.cell + frame.g);
}

function slotY(frame, rowCount, ei) {
  const fromTop = rowCount - 1 - ei;
  return frame.y + fromTop * (frame.cell + frame.g);
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function layersOf(setup) {
  const given = (setup && setup.donor_layers) || [];
  const dL = given.length || !setup || !setup.no_donor ? given : [null];
  const eL = (setup && (setup.echo_layers || setup.echo_source_layers)) || dL;
  const rL = (setup && setup.recipient_layers) || [];
  return {
    dL,
    eL,
    rL,
    key: dL.join(",") + "|" + eL.join(",") + "|" + rL.join(","),
  };
}

function faceColor(cell) {
  return shade(FACE_CAM, FACE_LIGHTS, materialOf(cell), [0, 0, 1], [0, 0, SIZE / 2]);
}

function materialOf(cell) {
  if (cell.empty) {
    const on = cell.selected;
    return {
      albedo: EMPTY_ALBEDO,
      emissive: on ? GOLD : [0, 0, 0],
      eInt: on ? 0.55 : 0,
      rough: 0.85,
      metal: 0,
      cc: 0,
      ccRough: 0.35,
      key: on ? "e-on" : "e",
    };
  }
  const acc = cell.acc || 0;
  const alb = accLinear(acc);
  const on = cell.selected;
  return {
    albedo: alb,
    emissive: alb,
    eInt: on ? 0.75 : 0.22 + 0.45 * acc,
    rough: 0.38,
    metal: 0.22,
    cc: 0.55,
    ccRough: 0.35,
    key: acc.toFixed(5) + (on ? "s" : ""),
  };
}

function lightFrame(cam) {
  return {
    keyL: viewDir(cam, KEY_DIR),
    fillL: viewDir(cam, FILL_DIR),
    hemiUp: viewDir(cam, [0, 1, 0]),
    rimV: viewPoint(cam, [0, 6, -4]),
  };
}

function shade(cam, lights, mat, Nworld, worldPos) {
  const N = viewDir(cam, Nworld);
  const P = viewPoint(cam, worldPos);
  const plen = Math.hypot(P[0], P[1], P[2]) || 1;
  const V = [-P[0] / plen, -P[1] / plen, -P[2] / plen];
  const diff = scale3(mat.albedo, 1 - mat.metal);
  const f0 = [
    0.04 * (1 - mat.metal) + mat.albedo[0] * mat.metal,
    0.04 * (1 - mat.metal) + mat.albedo[1] * mat.metal,
    0.04 * (1 - mat.metal) + mat.albedo[2] * mat.metal,
  ];
  const directD = [0, 0, 0];
  const directS = [0, 0, 0];
  const ccS = [0, 0, 0];
  const rimVec = [lights.rimV[0] - P[0], lights.rimV[1] - P[1], lights.rimV[2] - P[2]];
  const rimDist = Math.hypot(rimVec[0], rimVec[1], rimVec[2]) || 1;
  const atten = (1 / Math.max(rimDist * rimDist, 0.01)) * clamp01(1 - (rimDist / 30) ** 4) ** 2;
  const lightsIn = [
    [lights.keyL, KEY_COLOR],
    [lights.fillL, FILL_COLOR],
    [[rimVec[0] / rimDist, rimVec[1] / rimDist, rimVec[2] / rimDist], scale3(RIM_COLOR, atten)],
  ];
  for (let li = 0; li < lightsIn.length; li++) {
    const L = lightsIn[li][0];
    const nd = clamp01(dot(N, L));
    const irr = scale3(lightsIn[li][1], nd);
    const spec = brdfGGX(L, V, N, f0, mat.rough);
    directS[0] += irr[0] * spec[0];
    directS[1] += irr[1] * spec[1];
    directS[2] += irr[2] * spec[2];
    directD[0] += irr[0] * diff[0] / Math.PI;
    directD[1] += irr[1] * diff[1] / Math.PI;
    directD[2] += irr[2] * diff[2] / Math.PI;
    if (mat.cc > 0) {
      const cs = brdfGGX(L, V, N, CLEAR_F0, mat.ccRough);
      ccS[0] += irr[0] * cs[0];
      ccS[1] += irr[1] * cs[1];
      ccS[2] += irr[2] * cs[2];
    }
  }
  const hw = 0.5 * dot(N, lights.hemiUp) + 0.5;
  let out0 = directD[0] + directS[0] + (AMBIENT[0] + GROUND[0] * (1 - hw) + SKY[0] * hw) * diff[0] / Math.PI + mat.emissive[0] * mat.eInt;
  let out1 = directD[1] + directS[1] + (AMBIENT[1] + GROUND[1] * (1 - hw) + SKY[1] * hw) * diff[1] / Math.PI + mat.emissive[1] * mat.eInt;
  let out2 = directD[2] + directS[2] + (AMBIENT[2] + GROUND[2] * (1 - hw) + SKY[2] * hw) * diff[2] / Math.PI + mat.emissive[2] * mat.eInt;
  if (mat.cc > 0) {
    const fcc = schlick(CLEAR_F0, 1, clamp01(dot(N, V)));
    out0 = out0 * (1 - mat.cc * fcc[0]) + ccS[0] * mat.cc;
    out1 = out1 * (1 - mat.cc * fcc[1]) + ccS[1] * mat.cc;
    out2 = out2 * (1 - mat.cc * fcc[2]) + ccS[2] * mat.cc;
  }
  const exposure = 1.05 / 0.6;
  let color = mulMat(ACES_IN, [out0 * exposure, out1 * exposure, out2 * exposure]);
  color = color.map(rrt);
  color = mulMat(ACES_OUT, color);
  return color.map((c) => Math.round(linearToSrgb(clamp01(c)) * 255));
}

function brdfGGX(L, V, N, f0, rough) {
  const alpha = rough * rough;
  const hx = L[0] + V[0];
  const hy = L[1] + V[1];
  const hz = L[2] + V[2];
  const hlen = Math.hypot(hx, hy, hz) || 1;
  const H = [hx / hlen, hy / hlen, hz / hlen];
  const dotNL = clamp01(dot(N, L));
  const dotNV = clamp01(dot(N, V));
  const dotNH = clamp01(dot(N, H));
  const dotVH = clamp01(dot(V, H));
  const F = schlick(f0, 1, dotVH);
  const w = vGGX(alpha, dotNL, dotNV) * dGGX(alpha, dotNH);
  return [F[0] * w, F[1] * w, F[2] * w];
}

function schlick(f0, f90, dotVH) {
  const fres = 2 ** ((-5.55473 * dotVH - 6.98316) * dotVH);
  return [f0[0] * (1 - fres) + f90 * fres, f0[1] * (1 - fres) + f90 * fres, f0[2] * (1 - fres) + f90 * fres];
}

function dGGX(alpha, dotNH) {
  const a2 = alpha * alpha;
  const denom = dotNH * dotNH * (a2 - 1) + 1;
  return (1 / Math.PI) * a2 / (denom * denom);
}

function vGGX(alpha, dotNL, dotNV) {
  const a2 = alpha * alpha;
  const gv = dotNL * Math.sqrt(a2 + (1 - a2) * dotNV * dotNV);
  const gl = dotNV * Math.sqrt(a2 + (1 - a2) * dotNL * dotNL);
  return 0.5 / Math.max(gv + gl, 1e-6);
}

function rrt(v) {
  const a = v * (v + 0.0245786) - 0.000090537;
  const b = v * (0.983729 * v + 0.4329510) + 0.238081;
  return a / b;
}

function accLinear(acc) {
  const x = Math.max(0, Math.min(1, acc || 0));
  return [(80 + (16 - 80) * x) / 255, (40 + (200 - 40) * x) / 255, (55 + (110 - 55) * x) / 255];
}

function makeCamera(position, target, fovDeg, width, height) {
  const vFov = fovDeg * Math.PI / 180;
  const aspect = width / Math.max(1, height);
  const zaxis = normalize(sub(position, target));
  const xaxis = normalize(cross([0, 1, 0], zaxis));
  const yaxis = cross(zaxis, xaxis);
  return { position, target, aspect, width, height, xaxis, yaxis, zaxis, f: 1 / Math.tan(vFov / 2) };
}

function viewPoint(cam, p) {
  const rel = sub(p, cam.position);
  return [dot(rel, cam.xaxis), dot(rel, cam.yaxis), dot(rel, cam.zaxis)];
}

function viewDir(cam, w) {
  return [dot(w, cam.xaxis), dot(w, cam.yaxis), dot(w, cam.zaxis)];
}

function hexLinear(hex) {
  return [srgbByte((hex >> 16) & 255), srgbByte((hex >> 8) & 255), srgbByte(hex & 255)];
}

function srgbByte(b) {
  const c = b / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linearToSrgb(c) {
  return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
}

function mulMat(m, v) {
  return [
    m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
    m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
    m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
  ];
}

function scale3(c, s) {
  return [c[0] * s, c[1] * s, c[2] * s];
}

function clamp01(x) {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

function normalize(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
