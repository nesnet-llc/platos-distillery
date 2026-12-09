// Plato's Distillery — accuracy cubes (2D) + 3D key space.
// Loaded as an ES module; talks to the page via window.Plato3D.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { createCubeView } from "./cube2d.js";

const COLOR = {
  bg: 0x0b0d12,
  donor: 0x6ea8ff,
  recipient: 0xe8a838,
  echo: 0xb794f6,
  mapped: 0xcfd8e3,
  hit: 0x3ecf8e,
  miss: 0xef6e78,
  gold: 0xd4b15f,
};

// The three stacks read left to right in the order the transfer happens.
const AXIS_INK = { donor: "#9ec1ff", echo: "#c9a8ff", recipient: "#f3d08a" };

const STACK_STYLE = {
  donor: { letter: "D", step: "1", title: "Donor", fill: "#9ec1ff", css: "#6ea8ff", role: "key read" },
  echo: { letter: "E", step: "2", title: "Echo", fill: "#e4d9ff", css: "#b794f6", role: "echo read" },
  recipient: { letter: "R", step: "3", title: "Recipient", fill: "#f3d08a", css: "#e8a838", role: "write" },
  trial: { letter: "R", step: "3", title: "After trial", fill: "#8ef0e0", css: "#3dd6c3", role: "after trial" },
  bake: { letter: "R", step: "4", title: "After bake", fill: "#f5b7d0", css: "#f0a0c8", role: "after bake" },
};

// Recipient stack: original keys, the trial write, and the bake. They are
// drawn at their true positions with no offset, so below the written layer,
// where the hidden states are the same, the three traces lie on top of each
// other and only split where the write changes them.
const PHASE_DRAW = {
  original: { title: "Original", fill: "#f3d08a", color: 0xe8a838 },
  trial: { title: "Trial", fill: "#8ef0e0", color: 0x3dd6c3 },
  bake: { title: "Bake", fill: "#f5b7d0", color: 0xf0a0c8 },
};
const PHASE_NAME = { original: "Original", trial: "Trial", bake: "Bake" };

// One violet shade per repeat-after-me prompt, in template order. They stay
// in the echo's own hue so they never read as donor, trial, or bake colors.
const ECHO_VARIANTS = [0xb794f6, 0x8f6ae0, 0xd9c4ff, 0x7a5cc4, 0xc9a8ff];
// The stack draws at most this many prompt traces for each answer.
const MAX_ECHO_PROMPTS = 5;
// A stack never draws more than this many fact lines. The spheres on those
// lines are what makes a 1,500-fact run stall the view.
const MAX_STACK_LINES = 10;

function stackLines(facts) {
  const drawn = [];
  for (const fact of facts || []) {
    if (!fact || !fact.layers || fact.layers.length < 2) continue;
    drawn.push(fact);
    if (drawn.length >= MAX_STACK_LINES) break;
  }
  return drawn;
}

function capEchoPrompts(facts) {
  const groups = new Map();
  for (const fact of facts || []) {
    const key = normName(fact && fact.subject);
    let group = groups.get(key);
    if (!group) {
      group = [];
      groups.set(key, group);
    }
    group.push(fact);
  }
  const kept = [];
  for (const group of groups.values()) {
    if (group.length <= MAX_ECHO_PROMPTS) {
      kept.push(...group);
      continue;
    }
    const ranked = group
      .slice()
      .sort((a, b) => (Number(a.variant) || 0) - (Number(b.variant) || 0));
    kept.push(...ranked.slice(0, MAX_ECHO_PROMPTS));
  }
  return kept;
}

// One echo line per prompt template. A prompt is run once for every fact, and
// those traces share a template, so the line is their mean path.
function echoPromptLines(facts) {
  const groups = new Map();
  for (const fact of facts || []) {
    if (!fact || !fact.layers || fact.layers.length < 2) continue;
    const key = fact.variant != null ? "v" + fact.variant : (fact.template || fact.prompt || "prompt");
    let group = groups.get(key);
    if (!group) {
      group = [];
      groups.set(key, group);
    }
    group.push(fact);
  }
  const lines = [];
  for (const group of groups.values()) {
    const n = group.reduce((max, fact) => Math.max(max, fact.layers.length), 0);
    const layers = [];
    for (let i = 0; i < n; i++) {
      let x = 0;
      let y = 0;
      let count = 0;
      for (const fact of group) {
        const xy = fact.layers[i];
        if (!xy) continue;
        x += Number(xy[0]) || 0;
        y += Number(xy[1]) || 0;
        count += 1;
      }
      layers.push(count ? [x / count, y / count] : [0, 0]);
    }
    const sample = group[0];
    const variant = sample.variant != null ? Number(sample.variant) : lines.length;
    lines.push({
      promptLine: true,
      variant,
      subject: "Prompt " + (variant + 1),
      relation: "",
      template: sample.template || sample.prompt || "",
      prompt: "",
      layers,
      known: true,
    });
  }
  lines.sort((a, b) => a.variant - b.variant);
  return lines;
}

// With a fact selected, draw that answer's own echo prompts instead of the
// mean line of every fact. One line per prompt template.
function echoLinesFor(facts, focus) {
  if (!focus) return echoPromptLines(facts);
  const subject = normName(focus.querySubject || focus.subject);
  const answer = normName(focus.answer);
  const rows = (facts || []).filter((fact) => {
    if (!fact || !fact.layers || fact.layers.length < 2) return false;
    const sameAnswer = answer && normName(fact.subject) === answer;
    const sameSubject = subject && normName(fact.fact_subject) === subject;
    if (sameAnswer && sameSubject) return true;
    if (!fact.fact_subject && sameAnswer) return true;
    if (!answer && sameSubject) return true;
    return false;
  });
  rows.sort((a, b) => (Number(a.variant) || 0) - (Number(b.variant) || 0));
  return rows.map((fact) => ({
    ...fact,
    answerSubject: fact.subject,
    subject: "Prompt " + ((Number(fact.variant) || 0) + 1),
    relation: "",
  }));
}

// Bake lines for facts this cell kept. A fact written somewhere else, or
// reverted here, is not drawn on the after-bake stack.
function keptBakeFacts(state, bakeFacts) {
  const cell = parseCell(state && state.selectedPair);
  if (!cell) return [];
  const key = (cell.donor == null ? "null" : cell.donor) + "->" + cell.echo + "->" + cell.recipient;
  const prompts = new Set((state.keptByCell && state.keptByCell[key]) || []);
  if (!prompts.size) return [];
  const lines = [];
  const seen = new Set();
  for (const fact of bakeFacts || []) {
    if (!fact || !fact.prompt || !prompts.has(fact.prompt) || seen.has(fact.prompt)) continue;
    seen.add(fact.prompt);
    lines.push(fact);
  }
  return lines;
}

function factInk(side, fact, fallback) {
  if (side === "echo" && fact && fact.variant != null) {
    return ECHO_VARIANTS[Number(fact.variant) % ECHO_VARIANTS.length];
  }
  return fallback;
}

function cellKey(d, e, r) {
  return d + "->" + e + "->" + r;
}

function normName(s) {
  return String(s ?? "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim()
    .replace(/[’`]/g, "'")
    .replace(/\s+/g, " ");
}

function echoDeltaCondition(pair) {
  if (pair && pair.echo_delta_variant != null) return "echo_delta_" + pair.echo_delta_variant;
  return "echo_delta";
}

function questionScores(swaps) {
  const cells = new Map();
  for (const ev of swaps || []) {
    if (!/^echo_delta_\d+$/.test(String(ev.condition || ""))) continue;
    const echo = ev.echo_layer != null ? ev.echo_layer : ev.donor_layer;
    const key = ev.donor_layer + "->" + echo + "->" + ev.recipient_layer;
    let byPrompt = cells.get(key);
    if (!byPrompt) {
      byPrompt = new Map();
      cells.set(key, byPrompt);
    }
    const current = byPrompt.get(ev.prompt);
    if (!current || (ev.hit && !current.hit)) byPrompt.set(ev.prompt, ev);
  }
  const scores = new Map();
  for (const [key, byPrompt] of cells) {
    let hits = 0;
    for (const ev of byPrompt.values()) if (ev.hit) hits += 1;
    const n = byPrompt.size;
    scores.set(key, { hits, n, acc: n ? hits / n : null });
  }
  return scores;
}

function mapKey(d, r) {
  return d + "->" + r;
}

function parseCell(key) {
  const raw = String(key || "").split("->");
  // A no-donor run keys its cells "null->E->R".
  if (raw.length >= 3 && raw[0] === "null") {
    const echo = Number(raw[1]);
    const recipient = Number(raw[2]);
    if (Number.isFinite(echo) && Number.isFinite(recipient)) return { donor: null, echo, recipient };
  }
  const parts = raw.map(Number);
  if (parts.length >= 3 && parts.slice(0, 3).every((n) => Number.isFinite(n))) {
    return { donor: parts[0], echo: parts[1], recipient: parts[2] };
  }
  if (parts.length === 2 && parts.every((n) => Number.isFinite(n))) {
    return { donor: parts[0], echo: parts[0], recipient: parts[1] };
  }
  return null;
}

function formatPose(camera, controls) {
  const p = camera.position;
  const t = controls.target;
  return [p.x, p.y, p.z, t.x, t.y, t.z].map((n) => {
    const rounded = Math.round(n * 100) / 100;
    return String(rounded);
  }).join(",");
}

function parsePose(text) {
  const parts = String(text || "").split(",").map(Number);
  if (parts.length !== 6 || parts.some((n) => !Number.isFinite(n))) return null;
  return parts;
}

function posesDiffer(camera, controls, x, y, z, tx, ty, tz) {
  const p = camera.position;
  const t = controls.target;
  return Math.abs(p.x - x) > 0.05 || Math.abs(p.y - y) > 0.05 || Math.abs(p.z - z) > 0.05
    || Math.abs(t.x - tx) > 0.05 || Math.abs(t.y - ty) > 0.05 || Math.abs(t.z - tz) > 0.05;
}

function applyPose(camera, controls, parts) {
  camera.position.set(parts[0], parts[1], parts[2]);
  controls.target.set(parts[3], parts[4], parts[5]);
  controls.update();
}

let cameraNotify = 0;
function notifyCamera() {
  clearTimeout(cameraNotify);
  cameraNotify = setTimeout(() => {
    if (typeof window.syncPlatoUrl === "function") window.syncPlatoUrl();
  }, 180);
}

function axisCoord(i, n, gap) {
  return (i - (n - 1) / 2) * gap;
}

function makeLabelTexture(text, opts = {}) {
  const w = opts.w || 256;
  const h = opts.h || 64;
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = opts.bg || "rgba(0,0,0,0)";
  ctx.fillRect(0, 0, w, h);
  ctx.font = `600 ${opts.size || 28}px Segoe UI, Calibri, sans-serif`;
  ctx.fillStyle = opts.fill || "#e8e6df";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function labelPlane(text, width, height, opts = {}) {
  const w = opts.w || 256;
  const h = opts.h || Math.round(w * (height / width));
  const tex = makeLabelTexture(text, { ...opts, w, h });
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), mat);
  mesh.userData.isLabel = true;
  return mesh;
}

// Stack heading: a large numbered title over a smaller line that names the
// model and the layer this step uses.
function headerPlane(title, sub, width, height, opts = {}) {
  const w = 2048;
  const h = Math.round(w * (height / width));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `700 ${Math.round(h * 0.4)}px Segoe UI, Calibri, sans-serif`;
  ctx.fillStyle = opts.fill || "#e8e6df";
  ctx.fillText(title, w / 2, h * 0.3);
  if (sub) {
    ctx.font = `500 ${Math.round(h * 0.22)}px Segoe UI, Calibri, sans-serif`;
    ctx.fillStyle = opts.subFill || "rgba(232,230,223,0.78)";
    ctx.fillText(sub, w / 2, h * 0.76);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(width, height), mat);
  mesh.userData.isLabel = true;
  return mesh;
}

// A camera-facing pill with text, sized in world units by its height.
function tagSprite(text, opts = {}) {
  const px = 64;
  const font = `${opts.weight || 600} ${px}px Segoe UI, Calibri, sans-serif`;
  const probe = document.createElement("canvas").getContext("2d");
  probe.font = font;
  const padX = 34;
  const w = Math.ceil(probe.measureText(text).width + padX * 2);
  const h = Math.round(px * 1.6);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d");
  const r = h / 2;
  ctx.beginPath();
  ctx.moveTo(r, 0);
  ctx.lineTo(w - r, 0);
  ctx.arc(w - r, r, r, -Math.PI / 2, Math.PI / 2);
  ctx.lineTo(r, h);
  ctx.arc(r, r, r, Math.PI / 2, Math.PI * 1.5);
  ctx.closePath();
  ctx.fillStyle = opts.bg || "rgba(7,8,12,0.82)";
  ctx.fill();
  if (opts.border) {
    ctx.lineWidth = 5;
    ctx.strokeStyle = opts.border;
    ctx.stroke();
  }
  ctx.font = font;
  ctx.fillStyle = opts.fill || "#e8e6df";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, w / 2, h / 2 + 2);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: false });
  const sprite = new THREE.Sprite(mat);
  const worldH = opts.height || 1.6;
  sprite.scale.set(worldH * (w / h), worldH, 1);
  sprite.renderOrder = 10;
  sprite.userData.isLabel = true;
  return sprite;
}

function cssHex(hex) {
  return "#" + Number(hex).toString(16).padStart(6, "0");
}

function setupScene(container, opts = {}) {
  const scene = new THREE.Scene();
  const transparent = !!opts.transparent;
  scene.background = transparent ? null : new THREE.Color(COLOR.bg);
  if (!transparent) scene.fog = new THREE.FogExp2(COLOR.bg, 0.035);

  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 80);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: transparent, powerPreference: "high-performance" });
  if (transparent) renderer.setClearColor(0x000000, 0);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  container.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.autoRotate = false;
  controls.zoomSpeed = 2.00;
  controls.minDistance = 4;
  controls.maxDistance = 28;

  const hemi = new THREE.HemisphereLight(0xc9d4ff, 0x1a140c, 0.7);
  scene.add(hemi);
  const key = new THREE.DirectionalLight(0xfff4e0, 1.15);
  key.position.set(6, 10, 8);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0x6ea8ff, 0.35);
  fill.position.set(-8, 4, -6);
  scene.add(fill);
  const rim = new THREE.PointLight(0xd4b15f, 1.2, 30);
  rim.position.set(0, 6, -4);
  scene.add(rim);
  scene.add(new THREE.AmbientLight(0xffffff, 0.18));

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip3d";
  container.appendChild(tooltip);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();

  function resize() {
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  resize();

  return { scene, camera, renderer, controls, tooltip, raycaster, pointer, container, resize };
}

function setPointer(event, container, pointer) {
  const rect = container.getBoundingClientRect();
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
}

/* ------------------------------------------------------------------ */
/* 3D layered key-space                                               */
/* ------------------------------------------------------------------ */
function createKeyspaceView(container, api) {
  const ctx = setupScene(container);
  const { scene, camera, renderer, controls, tooltip, raycaster, pointer } = ctx;
  scene.fog = new THREE.FogExp2(COLOR.bg, 0.003);
  camera.position.set(0, 4.0, 25.5);
  camera.far = 800;
  camera.updateProjectionMatrix();
  controls.target.set(0, -2, 0);
  controls.maxDistance = 280;
  controls.update();
  controls.addEventListener("change", notifyCamera);
  let poseDone = !window.__platoCam;
  // Until the person orbits, keep all three stacks framed side by side.
  let userMoved = !!window.__platoCam;
  let framedPose = "";
  let framedAspect = 0;
  controls.addEventListener("start", () => { userMoved = true; });

  const world = new THREE.Group();
  scene.add(world);

  const donorGroup = new THREE.Group();
  const echoGroup = new THREE.Group();
  const recGroup = new THREE.Group();
  const trialGroup = new THREE.Group();
  const bakeGroup = new THREE.Group();
  const PLANE_W = 34.4;
  const PLANE_EDGE = PLANE_W / 2;
  // An open gap between stacks gives each hop of the transfer its own space.
  const STACK_STEP = PLANE_W * 1.3;
  let stackSpan = 2 * STACK_STEP;
  donorGroup.position.x = -STACK_STEP;
  echoGroup.position.x = 0;
  recGroup.position.x = STACK_STEP;
  world.add(donorGroup);
  world.add(echoGroup);
  world.add(recGroup);
  world.add(trialGroup);
  world.add(bakeGroup);

  const HEIGHT = 28.2;
  const built = { keyspaceId: null };
  const layerHighlights = { donor: [], recipient: [] };
  let beamGroup = new THREE.Group();
  world.add(beamGroup);
  let lastPair = null;
  let hoverables = [];
  let currentMaps = null;
  let currentSwaps = [];
  const PULSES = 4;
  const PULSE_SPEED = 0.16;

  // Fit the stacks in the key view. They are centered on the origin.
  function frameAll() {
    const aspect = Math.max(0.4, camera.aspect || 1);
    const width = stackSpan + PLANE_W;
    const height = HEIGHT + 16;
    const vFov = THREE.MathUtils.degToRad(camera.fov);
    const hFov = 2 * Math.atan(Math.tan(vFov / 2) * aspect);
    const dist = Math.max((width / 2) / Math.tan(hFov / 2), (height / 2) / Math.tan(vFov / 2)) * 1.16;
    const ty = -HEIGHT * 0.1;
    controls.target.set(0, ty, 0);
    camera.position.set(0, ty + dist * 0.2, dist);
    controls.update();
    framedPose = formatPose(camera, controls);
    framedAspect = camera.aspect || 1;
  }
  function maybeReframe() {
    if (userMoved || !hasStackContent()) return;
    if (Math.abs((camera.aspect || 1) - framedAspect) > 0.002) frameAll();
  }

  function layerPoint(side, xy, scale, y) {
    return new THREE.Vector3(xy[0] * scale, y, xy[1] * scale);
  }

  function layerY(i, n) {
    if (n <= 1) return 0;
    return (i / (n - 1) - 0.5) * HEIGHT;
  }

  function pcaScale(facts) {
    let m = 1e-6;
    for (const f of facts) {
      for (const xy of f.layers || []) {
        m = Math.max(m, Math.hypot(xy[0], xy[1]));
      }
    }
    return 15.6 / m;
  }

  function disposeNode(root) {
    const geos = new Set();
    const mats = new Set();
    root.traverse((node) => {
      if (node.geometry) geos.add(node.geometry);
      const material = node.material;
      const list = Array.isArray(material) ? material : material ? [material] : [];
      list.forEach((mat) => mats.add(mat));
    });
    geos.forEach((geo) => geo.dispose());
    mats.forEach((mat) => {
      if (mat.map) mat.map.dispose();
      mat.dispose();
    });
  }

  function clearGroup(group) {
    disposeNode(group);
    while (group.children.length) group.remove(group.children[0]);
  }

  function clearBeams() {
    disposeNode(beamGroup);
    world.remove(beamGroup);
    beamGroup = new THREE.Group();
    world.add(beamGroup);
    currentMaps = null;
    currentSwaps = [];
    hoverables = hoverables.filter((hit) => hit.userData.kind !== "beam" && hit.userData.kind !== "mapped");
  }

  function hasStackContent() {
    return donorGroup.children.length || echoGroup.children.length || recGroup.children.length
      || trialGroup.children.length || bakeGroup.children.length || beamGroup.children.length;
  }

  function showEmpty() {
    clearGroup(donorGroup);
    clearGroup(echoGroup);
    clearGroup(recGroup);
    clearGroup(trialGroup);
    clearGroup(bakeGroup);
    clearBeams();
    hoverables = [];
    built.keyspaceId = null;
    built.beamId = "";
    built.focusKey = "";
    built.traceId = "";
    built.scales = null;
    lastPair = null;
    tooltip.style.display = "none";
    if (!raf) renderer.render(scene, camera);
  }

  function factsFor(side, facts, focus) {
    const rows = facts || [];
    if (!focus) return rows;
    return rows.filter((fact) => factMatches(side, fact, focus));
  }

  function buildStack(group, model, color, side, fixedScale) {
    clearGroup(group);
    const n = model.n_layers;
    const facts = model.facts || [];
    const scale = fixedScale != null ? fixedScale : pcaScale(facts);
    const drawn = stackLines(facts);
    const planeGeo = new THREE.PlaneGeometry(PLANE_W, PLANE_W);
    const tried = new Set(model.tried || []);
    const drawSide = side === "trial" || side === "bake" ? "recipient" : side;
    const phase = side === "trial" || side === "bake" ? side : (side === "recipient" ? "original" : null);

    for (let i = 0; i < n; i++) {
      const y = layerY(i, n);
      const isTried = tried.has(i);
      const mat = new THREE.MeshPhysicalMaterial({
        color,
        transparent: true,
        opacity: isTried ? 0.14 : 0.045,
        roughness: 0.6,
        metalness: 0.05,
        side: THREE.DoubleSide,
        depthWrite: false,
        emissive: color,
        emissiveIntensity: isTried ? 0.12 : 0.02,
      });
      const plane = new THREE.Mesh(planeGeo, mat);
      plane.rotation.x = -Math.PI / 2;
      plane.position.y = y;
      plane.userData = { kind: "plane", side, layer: i };
      group.add(plane);
    }

    for (const fact of drawn) {
      const ink = factInk(drawSide, fact, color);
      const pts = fact.layers.map((xy, i) => layerPoint(drawSide, xy, scale, layerY(i, n)));
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const opacity = side === "recipient"
        ? (fact.variant != null ? 0.72 : (fact.known ? 0.28 : 0.1))
        : 0.9;
      const mat = new THREE.LineBasicMaterial({
        color: ink,
        transparent: true,
        opacity,
      });
      const line = new THREE.Line(geo, mat);
      line.userData = {
        kind: "trace",
        side,
        phase,
        fact,
        home: pts.map((p) => p.clone()),
        homeOpacity: opacity,
      };
      group.add(line);
    }

    const sphere = new THREE.SphereGeometry(0.045, 10, 10);
    for (const fact of drawn) {
      const ink = factInk(drawSide, fact, color);
      fact.layers.forEach((xy, i) => {
        const isTried = tried.has(i);
        const mat = new THREE.MeshStandardMaterial({
          color: ink,
          emissive: ink,
          emissiveIntensity: isTried ? 0.4 : 0.12,
          roughness: 0.35,
          metalness: 0.1,
        });
        const mesh = new THREE.Mesh(sphere, mat);
        mesh.position.copy(layerPoint(drawSide, xy, scale, layerY(i, n)));
        const homeScale = isTried ? 1.55 : 0.85;
        mesh.scale.setScalar(homeScale);
        mesh.userData = {
          kind: "key",
          side,
          phase,
          layer: i,
          fact,
          subject: fact.subject,
          relation: fact.relation,
          known: fact.known,
          home: mesh.position.clone(),
          homeScale,
          homeEmissive: mat.emissiveIntensity,
        };
        group.add(mesh);
        hoverables.push(mesh);
      });
    }

    return scale;
  }

  // A bake that did not keep the selected fact. The planes stay; the X says
  // this cell left nothing for it.
  function addBakeMiss(group, n) {
    const canvas = document.createElement("canvas");
    canvas.width = 512;
    canvas.height = 512;
    const ctx = canvas.getContext("2d");
    ctx.strokeStyle = "#ff5d6c";
    ctx.lineWidth = 54;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(78, 78);
    ctx.lineTo(434, 434);
    ctx.moveTo(434, 78);
    ctx.lineTo(78, 434);
    ctx.stroke();
    const tex = new THREE.CanvasTexture(canvas);
    tex.colorSpace = THREE.SRGBColorSpace;
    const mat = new THREE.SpriteMaterial({
      map: tex,
      transparent: true,
      depthWrite: false,
      depthTest: false,
    });
    const sprite = new THREE.Sprite(mat);
    const size = Math.min(PLANE_W, HEIGHT) * 0.78;
    sprite.scale.set(size, size, 1);
    sprite.position.set(0, n > 1 ? (layerY(0, n) + layerY(n - 1, n)) / 2 : 0, 0);
    sprite.renderOrder = 12;
    sprite.userData = { kind: "miss", phase: "miss" };
    group.add(sprite);
  }

  function hitRate(subject, swaps) {
    const rows = (swaps || []).filter((s) => s.donor_subject === subject);
    if (!rows.length) return null;
    const hits = rows.filter((s) => s.hit).length;
    return hits / rows.length;
  }

  function focusSignature(focus) {
    if (!focus) return "";
    return [focus.subject, focus.querySubject, focus.answer, focus.prompt, focus.donorLayer, focus.echoLayer, focus.recipientLayer].join("|");
  }

  function factMatches(side, fact, focus) {
    if (!focus || !fact) return false;
    const subject = normName(fact.subject);
    if (!subject) return false;
    if (side === "echo") {
      const answer = normName(fact.answerSubject || fact.subject);
      return !!answer && answer === normName(focus.answer);
    }
    if (side === "donor") {
      const want = normName(focus.subject) || normName(focus.querySubject);
      return !!want && subject === want;
    }
    const want = normName(focus.querySubject) || normName(focus.subject);
    if (!want || subject !== want) return false;
    // Older keyspace logs have no prompt. Those facts stay on the subject.
    // When the open card and the fact both name a prompt, draw that prompt.
    if (focus.prompt && fact.prompt) return fact.prompt === focus.prompt;
    return true;
  }

  function activeLayer(side, focus, cell) {
    if (focus) {
      if (side === "donor") return focus.donorLayer;
      if (side === "echo") return focus.echoLayer;
      if (focus.recipientLayer != null) return focus.recipientLayer;
    }
    if (!cell) return null;
    if (side === "echo") return cell.echo;
    if (side === "recipient" || side === "trial" || side === "bake") return cell.recipient;
    return null;
  }

  function applyFocus(focus) {
    const groups = [
      [donorGroup, "donor"],
      [echoGroup, "echo"],
      [recGroup, "recipient"],
      [trialGroup, "trial"],
      [bakeGroup, "bake"],
    ];
    groups.forEach(([group, side]) => {
      const layer = activeLayer(side, focus, built.cell ? parseCell(built.cell) : null);
      const visit = (ch) => {
        const ud = ch.userData || {};
        if (ud.isLabel || ud.phase === "header" || ud.phase === "active") return;
        if (ud.phase && ud.kind !== "trace" && ud.kind !== "key" && ud.kind !== "plane") {
          ch.children.forEach(visit);
          return;
        }
        if (ud.fact && ud.fact.promptLine) {
          ch.visible = true;
          return;
        }
        if (!focus) {
          ch.visible = true;
          if (ud.kind === "trace" && ud.home) {
            ch.geometry.setFromPoints(ud.home);
            ch.material.opacity = ud.homeOpacity;
          } else if (ud.kind === "key" && ud.home) {
            ch.position.copy(ud.home);
            ch.scale.setScalar(ud.homeScale);
            if (ch.material) ch.material.emissiveIntensity = ud.homeEmissive;
          }
          return;
        }
        if (ud.kind === "plane") {
          ch.visible = true;
          return;
        }
        if (ud.kind !== "trace" && ud.kind !== "key") return;
        const on = factMatches(side === "trial" || side === "bake" ? "recipient" : side, ud.fact, focus);
        ch.visible = on;
        if (!on) return;
        if (ud.kind === "trace" && ud.home) {
          ch.geometry.setFromPoints(ud.home);
          ch.material.opacity = 0.92;
        } else if (ud.kind === "key" && ud.home) {
          ch.position.copy(ud.home);
          const marked = layer != null && ud.layer === layer;
          ch.scale.setScalar(ud.homeScale * (marked ? 1.85 : 1.35));
          if (ch.material) ch.material.emissiveIntensity = marked ? 0.85 : Math.max(ud.homeEmissive, 0.4);
        }
      };
      group.children.forEach(visit);
    });
  }

  function removePhase(group, phase) {
    const gone = group.children.filter((node) => node.userData && node.userData.phase === phase);
    for (const node of gone) {
      group.remove(node);
      disposeNode(node);
    }
  }

  function traceStamp(facts) {
    let sum = 0;
    for (const fact of facts || []) {
      const xy = fact.layers && fact.layers[0];
      if (xy) sum += Number(xy[0]) + Number(xy[1]);
    }
    return (facts || []).length + ":" + sum.toFixed(3);
  }

  function trialPackFor(state) {
    const cell = parseCell(state.selectedPair);
    const traces = state.traces;
    if (!cell || !traces || !traces.trial) return null;
    const pack = traces.trial[cellKey(cell.donor, cell.echo, cell.recipient)];
    if (!pack) return null;
    const pair = (state.pairs || {})[state.selectedPair];
    if (
      pair &&
      pair.echo_delta_variant != null &&
      pack.variant != null &&
      Number(pack.variant) !== Number(pair.echo_delta_variant)
    ) {
      return null;
    }
    return pack;
  }

  function traceSignature(state) {
    const pack = trialPackFor(state);
    const bake = (state.traces && state.traces.bake) || [];
    return [
      state.selectedPair || "",
      pack ? pack.variant : "",
      traceStamp(pack && pack.facts),
      traceStamp(bake),
      focusSignature(state.focus),
    ].join("|");
  }

  function addPhaseTraces(group, facts, scale, n, style, phase) {
    const drawn = stackLines(facts);
    if (!drawn.length) return;
    const holder = new THREE.Group();
    holder.userData.phase = phase;
    const sphere = new THREE.SphereGeometry(0.05, 10, 10);
    for (const src of drawn) {
      const fact = { ...src, phase };
      const pts = fact.layers.map((xy, i) => layerPoint("recipient", xy, scale, layerY(i, n)));
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const mat = new THREE.LineBasicMaterial({
        color: style.color,
        transparent: true,
        opacity: 0.92,
      });
      const line = new THREE.Line(geo, mat);
      line.userData = {
        kind: "trace",
        side: "recipient",
        phase,
        fact,
        home: pts.map((p) => p.clone()),
        homeOpacity: 0.92,
      };
      holder.add(line);
      fact.layers.forEach((xy, i) => {
        const ink = style.color;
        const meshMat = new THREE.MeshStandardMaterial({
          color: ink,
          emissive: ink,
          emissiveIntensity: 0.45,
          roughness: 0.35,
          metalness: 0.1,
        });
        const mesh = new THREE.Mesh(sphere, meshMat);
        mesh.position.copy(pts[i]);
        mesh.scale.setScalar(1);
        mesh.userData = {
          kind: "key",
          side: "recipient",
          phase,
          layer: i,
          fact,
          subject: fact.subject,
          relation: fact.relation,
          known: true,
          home: mesh.position.clone(),
          homeScale: 1,
          homeEmissive: 0.45,
        };
        holder.add(mesh);
        hoverables.push(mesh);
      });
    }
    if (!holder.children.length) {
      sphere.dispose();
      return;
    }
    group.add(holder);
  }

  // Numbered heading over each stack: step, model, and the layer it uses.
  function syncHeaders(state) {
    const focus = state.focus || null;
    const cell = parseCell(state.selectedPair);
    if (built.cellView && cell) {
      const echoLayer = focus && focus.echoLayer != null ? focus.echoLayer : cell.echo;
      const recLayer = focus && focus.recipientLayer != null ? focus.recipientLayer : cell.recipient;
      const focused = !!(focus && (focus.prompt || focus.subject || focus.answer));
      const bakeMiss = bakeGroup.children.some((node) => node.userData && node.userData.kind === "miss");
      const echoSub = focused
        ? (echoLayer != null ? "E" + echoLayer + "  ·  this fact's prompts" : "this fact's prompts")
        : (echoLayer != null ? "E" + echoLayer + "  ·  one line per prompt" : "one line per prompt");
      const trialSub = focused
        ? ("this fact" + (built.trialCaption ? "  ·  " + built.trialCaption : ""))
        : (recLayer != null ? "R" + recLayer : "each fact");
      const bakeSub = focused ? (bakeMiss ? "not kept" : "this fact") : "left from this cell";
      const rows = [
        [echoGroup, "1  Echo", echoSub, "#e4d9ff"],
        [recGroup, "2  Recipient", focused ? "this fact" : "before the trial", "#f3d08a"],
        [trialGroup, "3  After trial", trialSub, "#8ef0e0"],
        [bakeGroup, "4  After bake", bakeSub, "#f5b7d0"],
      ];
      rows.forEach(([group, title, sub, fill]) => {
        removePhase(group, "header");
        if (!group.children.length) return;
        const head = headerPlane(title, sub, 30, 5.4, { fill });
        head.position.set(0, HEIGHT / 2 + 4.4, 0);
        head.userData.phase = "header";
        group.add(head);
      });
      return;
    }
    const models = state.models || {};
    const rows = [
      [donorGroup, "donor", models.donor || "donor model", focus && focus.donorLayer],
      [echoGroup, "echo", (models.recipient || "recipient") + " repeats the answer", focus && focus.echoLayer],
      [recGroup, "recipient", models.recipient || "recipient model", focus && focus.recipientLayer],
    ];
    rows.forEach(([group, side, model, layer]) => {
      removePhase(group, "header");
      if (!group.children.length) return;
      const style = STACK_STYLE[side];
      const sub = model + (layer != null ? "  ·  " + style.role + " at " + style.letter + layer : "");
      // Without a donor stack, echo and recipient are steps 1 and 2.
      const step = donorGroup.children.length ? style.step : String(Number(style.step) - 1);
      const head = headerPlane(step + "  " + style.title, sub, 30, 5.4, { fill: style.fill });
      head.position.set(0, HEIGHT / 2 + 4.4, 0);
      head.userData.phase = "header";
      group.add(head);
    });
  }

  // The one layer each stack uses for this cell: a solid plate, an outline,
  // and a tag beside it.
  function syncActiveLayers(state) {
    const focus = state.focus || null;
    const cell = parseCell(state.selectedPair);
    const ks = state.keyspace || {};
    const rows = built.cellView && cell
      ? [
        [echoGroup, "echo", COLOR.echo, focus && focus.echoLayer != null ? focus.echoLayer : cell.echo, ks.echo],
        [recGroup, "recipient", COLOR.recipient, focus && focus.recipientLayer != null ? focus.recipientLayer : cell.recipient, ks.recipient],
        [trialGroup, "trial", PHASE_DRAW.trial.color, focus && focus.recipientLayer != null ? focus.recipientLayer : cell.recipient, ks.recipient],
        [bakeGroup, "bake", PHASE_DRAW.bake.color, focus && focus.recipientLayer != null ? focus.recipientLayer : cell.recipient, ks.recipient],
      ]
      : [
        [donorGroup, "donor", COLOR.donor, focus && focus.donorLayer, ks.donor],
        [echoGroup, "echo", COLOR.echo, focus && focus.echoLayer, ks.echo],
        [recGroup, "recipient", COLOR.recipient, focus && focus.recipientLayer, ks.recipient],
      ];
    rows.forEach(([group, side, color, layer, model]) => {
      removePhase(group, "active");
      if (layer == null || !model || !model.n_layers || !group.children.length) return;
      const y = layerY(layer, model.n_layers);
      const holder = new THREE.Group();
      holder.userData.phase = "active";
      const plate = new THREE.Mesh(
        new THREE.PlaneGeometry(PLANE_W, PLANE_W),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false })
      );
      plate.rotation.x = -Math.PI / 2;
      plate.position.y = y;
      plate.userData.isLabel = true;
      holder.add(plate);
      const edge = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.PlaneGeometry(PLANE_W, PLANE_W)),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 })
      );
      edge.rotation.x = -Math.PI / 2;
      edge.position.y = y;
      edge.userData.isLabel = true;
      holder.add(edge);
      const style = STACK_STYLE[side] || STACK_STYLE.recipient;
      const role = built.cellView && side === "recipient" ? "before the trial" : style.role;
      const tag = tagSprite(style.letter + layer + " · " + role, { fill: style.fill, border: style.css, height: 1.9 });
      tag.position.set(0, y - 2.2, PLANE_EDGE + 1.5);
      holder.add(tag);
      group.add(holder);
    });
  }

  function syncRunTraces(state) {
    removePhase(recGroup, "trial");
    removePhase(recGroup, "bake");
    hoverables = hoverables.filter((hit) => {
      const phase = hit.userData && hit.userData.phase;
      return phase !== "trial" && phase !== "bake";
    });
    const recip = state.keyspace && state.keyspace.recipient;
    const scale = built.scales && built.scales.recipient;
    if (!recip || scale == null || !state.focus) return;
    const n = recip.n_layers;
    const pack = trialPackFor(state);
    const trialFacts = factsFor("recipient", pack && pack.facts, state.focus);
    const bakeFacts = factsFor("recipient", (state.traces && state.traces.bake) || [], state.focus);
    addPhaseTraces(recGroup, trialFacts, scale, n, PHASE_DRAW.trial, "trial");
    addPhaseTraces(recGroup, bakeFacts, scale, n, PHASE_DRAW.bake, "bake");
  }

  function rebuildBeams(state) {
    clearBeams();
    const focus = state.focus || null;
    if (!focus) return;
    const cell = parseCell(state.selectedPair);
    if (!cell || !state.maps || !state.keyspace) return;
    const mp = state.maps[mapKey(cell.donor, cell.recipient)];
    if (!mp) return;
    currentMaps = mp;
    const donor = state.keyspace.donor;
    const recip = state.keyspace.recipient;
    if (!donor || !recip) return;
    const scales = built.scales || {};
    const dScale = scales.donor != null ? scales.donor : pcaScale(donor.facts);
    const rScale = scales.recipient != null ? scales.recipient : pcaScale(recip.facts);
    const echo = state.keyspace.echo
      ? { ...state.keyspace.echo, facts: capEchoPrompts(state.keyspace.echo.facts) }
      : null;
    const eScale = scales.echo != null ? scales.echo : (echo && echo.facts ? pcaScale(echo.facts) : 1);
    const lA = cell.donor;
    const lB = cell.recipient;
    const echoRead = cell.echo;
    const echoLayerY = layerY(echoRead, (echo && echo.n_layers) || recip.n_layers);
    const echoFactsFor = (answer) => {
      const want = normName(answer);
      if (!echo || !want) return [];
      return (echo.facts || []).filter((f) => normName(f.subject) === want);
    };
    const swaps = (state.swaps || []).filter((s) => {
      const echoLayer = s.echo_layer != null ? s.echo_layer : s.donor_layer;
      if (s.donor_layer !== lA || echoLayer !== echoRead || s.recipient_layer !== lB) return false;
      const pair = (state.pairs || {})[cellKey(lA, echoRead, lB)];
      return s.condition === echoDeltaCondition(pair);
    });
    currentSwaps = swaps;
    const cellPair = (state.pairs || {})[cellKey(lA, echoRead, lB)] || null;
    const focusSubject = normName(focus.subject);
    const focusQuery = normName(focus.querySubject || focus.subject);

    hoverables = hoverables.filter((hit) => hit.userData.kind !== "beam" && hit.userData.kind !== "mapped");
    mp.points.forEach((pt) => {
      if (focus) {
        const label = normName(pt.label);
        const want = focusSubject || focusQuery;
        if (!want || label !== want) return;
      }
      // Same rule as the fact list's Trial column: a hit from any echo
      // prompt at this cell counts. The path then runs through a prompt
      // that hit.
      const trialRows = (state.swaps || []).filter((row) => {
        if (!/^echo_delta_\d+$/.test(String(row.condition || ""))) return false;
        const e = row.echo_layer != null ? row.echo_layer : row.donor_layer;
        if (row.donor_layer !== lA || e !== echoRead || row.recipient_layer !== lB) return false;
        if (focus.prompt && row.prompt) return row.prompt === focus.prompt;
        return normName(row.donor_subject) === normName(pt.label);
      });
      const bestVariant = cellPair && cellPair.echo_delta_variant != null ? Number(cellPair.echo_delta_variant) : null;
      const variantOf = (row) => Number(String(row.condition).slice("echo_delta_".length));
      const hitRows = trialRows.filter((row) => row.hit);
      const hitRow = hitRows.find((row) => variantOf(row) === bestVariant) || hitRows[0] || null;
      const rate = trialRows.length ? (hitRow ? 1 : 0) : hitRate(pt.label, swaps);
      const pathVariant = hitRow ? variantOf(hitRow) : bestVariant;
      const col = rate == null ? COLOR.mapped : rate >= 0.5 ? COLOR.hit : COLOR.miss;
      const startLocal = new THREE.Vector3(pt.donor_xy[0] * dScale, layerY(lA, donor.n_layers), pt.donor_xy[1] * dScale);
      const toBeam = (v) => beamGroup.worldToLocal(v);
      const start = toBeam(donorGroup.localToWorld(startLocal.clone()));
      const donorExit = toBeam(donorGroup.localToWorld(new THREE.Vector3(PLANE_EDGE, startLocal.y, startLocal.z)));

      const endY = layerY(lB, recip.n_layers);
      const endBeforeLocal = new THREE.Vector3(pt.before_xy[0] * rScale, endY, pt.before_xy[1] * rScale);
      const endAfterLocal = new THREE.Vector3(pt.after_xy[0] * rScale, endY, pt.after_xy[1] * rScale);
      const endBefore = toBeam(recGroup.localToWorld(endBeforeLocal.clone()));
      const endAfter = toBeam(recGroup.localToWorld(endAfterLocal.clone()));
      // Scale-only and Procrustes positions stay put on this recipient layer.
      const addEndpointMarker = (endpoint, at) => {
        const before = endpoint === "before";
        const ball = new THREE.Mesh(
          new THREE.SphereGeometry(before ? 0.09 : 0.07, 12, 12),
          new THREE.MeshStandardMaterial({
            color: col,
            emissive: col,
            emissiveIntensity: before ? 0.25 : 0.7,
            roughness: 0.35,
            metalness: 0.1,
            wireframe: before,
          })
        );
        ball.position.copy(at);
        ball.userData = {
          kind: "mapped",
          endpoint,
          subject: pt.label,
          relation: pt.relation,
          endBefore,
          endAfter,
          rate,
        };
        beamGroup.add(ball);
      };
      addEndpointMarker("before", endBefore);
      addEndpointMarker("after", endAfter);

      // Bake outcome at the write point: a flat ring, green for a bake hit,
      // red for a miss, with the layer the bake actually wrote.
      const baked = (state.bakeByPrompt || {})[focus.prompt || ""];
      if (baked) {
        const ringCol = baked.hit ? COLOR.hit : COLOR.miss;
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(1.7, 0.16, 12, 48),
          new THREE.MeshBasicMaterial({ color: ringCol, transparent: true, opacity: 0.95, depthWrite: false })
        );
        ring.rotation.x = -Math.PI / 2;
        ring.position.copy(endAfter);
        ring.renderOrder = 9;
        ring.userData.kind = "bake-ring";
        beamGroup.add(ring);
        const where = baked.layer != null ? " at R" + baked.layer : "";
        const tag = tagSprite("bake " + (baked.hit ? "HIT" : "miss") + where, {
          fill: cssHex(ringCol),
          border: cssHex(ringCol),
          height: 1.6,
        });
        tag.position.copy(endAfter).add(new THREE.Vector3(0, 2.4, 0));
        tag.userData.kind = "bake-tag";
        beamGroup.add(tag);
      }

      // The thin segment on the recipient layer is the rotation's correction:
      // from the scale-only guess to the Procrustes-mapped key.
      const fix = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([endBefore, endAfter]),
        new THREE.LineDashedMaterial({ color: col, transparent: true, opacity: 0.8, dashSize: 0.35, gapSize: 0.22 })
      );
      fix.computeLineDistances();
      fix.userData = { kind: "fix" };
      beamGroup.add(fix);

      const matchedList = echoFactsFor(pt.answer);
      const echoes = matchedList.length ? matchedList : [null];
      // The prompt this cell scored with gets the bold path. Other prompts
      // for the same answer stay as faint guides through the echo stack.
      const usedVariant = pathVariant;
      let main = echoes.find((m) => m && usedVariant != null && Number(m.variant) === usedVariant) || echoes[0];
      const throughEcho = !!(echo && echo.n_layers);
      const recipEntry = toBeam(recGroup.localToWorld(new THREE.Vector3(-PLANE_EDGE, endY, endAfterLocal.z)));
      echoes.forEach((matched) => {
        const echoXY = matched && matched.layers && matched.layers[echoRead];
        const echoLocal = echoXY
          ? layerPoint("echo", echoXY, eScale, echoLayerY)
          : new THREE.Vector3(0, echoLayerY, 0);
        const echoApproach = toBeam(echoGroup.localToWorld(new THREE.Vector3(-PLANE_EDGE, echoLayerY, echoLocal.z)));
        const echoKey = toBeam(echoGroup.localToWorld(echoLocal.clone()));
        const echoExit = toBeam(echoGroup.localToWorld(new THREE.Vector3(PLANE_EDGE, echoLayerY, echoLocal.z)));
        const info = {
          kind: "beam",
          subject: pt.label,
          relation: pt.relation,
          template: matched && matched.template,
          prompt: matched && matched.prompt,
          rate,
        };
        if (matched !== main) {
          if (!throughEcho) return;
          const ghost = new THREE.Line(
            new THREE.BufferGeometry().setFromPoints([echoApproach, echoKey, echoExit]),
            new THREE.LineBasicMaterial({ color: factInk("echo", matched, COLOR.echo), transparent: true, opacity: 0.35 })
          );
          ghost.userData = { ...info, kind: "ghost" };
          beamGroup.add(ghost);
          return;
        }
        const hop1 = throughEcho ? donorExit.clone().lerp(echoApproach, 0.5) : null;
        const hop2 = throughEcho ? echoExit.clone().lerp(recipEntry, 0.5) : donorExit.clone().lerp(recipEntry, 0.5);
        const lift = 1.2;
        if (hop1) hop1.y += lift;
        hop2.y += lift;
        const route = throughEcho
          ? [start, donorExit, hop1, echoApproach, echoKey, echoExit, hop2, recipEntry, endAfter]
          : [start, donorExit, hop2, recipEntry, endAfter];
        const curve = new THREE.CatmullRomCurve3(route, false, "centripetal");
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 320, 0.17, 10, false),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.88, depthWrite: false })
        );
        tube.renderOrder = 6;
        tube.userData = info;
        beamGroup.add(tube);
        hoverables.push(tube);

        // Arrowheads in each gap show which way the key moves.
        const arrowAt = (from, to, at) => {
          const dir = to.clone().sub(from).normalize();
          const cone = new THREE.Mesh(
            new THREE.ConeGeometry(0.62, 1.7, 18),
            new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.95 })
          );
          cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
          cone.position.copy(at);
          cone.renderOrder = 7;
          cone.userData.kind = "arrow";
          beamGroup.add(cone);
        };
        const hopLabel = (text, at) => {
          const tag = tagSprite(text, { fill: "#e8e6df", border: cssHex(col), height: 1.75 });
          tag.position.copy(at).add(new THREE.Vector3(0, 3.1, 0));
          tag.userData.kind = "hop";
          beamGroup.add(tag);
        };
        if (hop1) {
          arrowAt(donorExit, echoApproach, hop1);
          hopLabel("rotate R into recipient space", hop1);
          arrowAt(echoExit, recipEntry, hop2);
          hopLabel("write echo + Δ", hop2);
        } else {
          arrowAt(donorExit, recipEntry, hop2);
          hopLabel("rotate R, then write", hop2);
        }

        // Pulses run along the path on a loop, so the direction of the
        // transfer reads even before anyone hovers.
        const pulseGeo = new THREE.SphereGeometry(0.55, 16, 16);
        const glow = new THREE.Color(col).lerp(new THREE.Color(0xffffff), 0.45);
        for (let k = 0; k < PULSES; k++) {
          const pulse = new THREE.Mesh(
            pulseGeo,
            new THREE.MeshBasicMaterial({ color: glow, transparent: true, opacity: 0.95, depthWrite: false })
          );
          pulse.renderOrder = 8;
          pulse.userData = { kind: "pulse", curve, offset: k / PULSES };
          beamGroup.add(pulse);
        }
      });
    });
    beamGroup.children.forEach((ch) => {
      if (ch.userData.kind === "mapped") hoverables.push(ch);
    });
  }

  function animatePulses(now) {
    const t = (now / 1000) * PULSE_SPEED;
    beamGroup.children.forEach((ch) => {
      const ud = ch.userData;
      if (ud.kind !== "pulse" || !ud.curve) return;
      const u = (t + ud.offset) % 1;
      ud.curve.getPointAt(u, ch.position);
      // Swell in the middle of the trip, shrink at the two ends.
      ch.scale.setScalar(0.55 + 0.6 * Math.sin(Math.PI * u));
    });
  }

  function pick(event) {
    setPointer(event, container, pointer);
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects(hoverables, false);
    return hits.find((hit) => hit.object.visible) || null;
  }

  container.addEventListener("mousemove", (event) => {
    const hit = pick(event);
    if (hit) {
      const ud = hit.object.userData;
      const fact = ud.fact || {};
      const subject = ud.subject || fact.subject;
      const relation = ud.relation || fact.relation || "";
      let extra = "";
      const template = fact.template || ud.template || "";
      const filled = fact.prompt || ud.prompt || "";
      const rawTemplate = String(template);
      const shown = (rawTemplate.includes("{question}") || rawTemplate.includes("{subject}")) && filled
        ? filled
        : template;
      if (shown) extra = `\n${shown}`;
      if (ud.layer != null) extra += ` · ${(STACK_STYLE[ud.side] || STACK_STYLE.recipient).letter}${ud.layer}`;
      if (PHASE_NAME[ud.phase]) extra += " · " + PHASE_NAME[ud.phase];
      if (ud.kind === "mapped" || ud.kind === "beam") {
        if (ud.endpoint === "before") extra += " · mean-shift and scale";
        else if (ud.endpoint === "after") extra += " · after Procrustes";
        extra += ud.rate == null ? " · mapped key" : (ud.rate >= 0.5 ? " · transfer hit" : " · transfer miss");
      }
      tooltip.style.display = "block";
      tooltip.style.left = event.offsetX + 14 + "px";
      tooltip.style.top = event.offsetY + 14 + "px";
      tooltip.textContent = `${subject}${relation ? "  (" + relation + ")" : ""}${extra}`;
      container.style.cursor = "pointer";
    } else {
      tooltip.style.display = "none";
      container.style.cursor = "grab";
    }
  });

  let running = true;
  let raf = 0;
  function loop() {
    raf = 0;
    if (!running) return;
    animatePulses(performance.now());
    maybeReframe();
    controls.update();
    renderer.render(scene, camera);
    if (hasStackContent()) raf = requestAnimationFrame(loop);
  }
  function wake() {
    if (!running || raf) return;
    raf = requestAnimationFrame(loop);
  }
  renderer.render(scene, camera);

  return {
    update(state) {
      if (!poseDone && window.__platoCam) {
        const parts = parsePose(window.__platoCam);
        if (parts) {
          applyPose(camera, controls, parts);
          userMoved = true;
        }
        poseDone = true;
      }
      tooltip.style.display = "none";
      const focus = state.focus || null;
      if (!state.keyspace || !state.keyspace.recipient) {
        if (built.keyspaceId || hasStackContent()) showEmpty();
        return;
      }
      const echoSource = (state.keyspace && state.keyspace.echo) || null;
      const echoFacts = capEchoPrompts(echoSource && echoSource.facts);
      const echoTried = (state.setup && state.setup.echo_source_layers)
        || (state.setup && state.setup.echo_source_layer != null ? [state.setup.echo_source_layer] : null)
        || ((state.setup && state.setup.donor_layers) || []);
      const known = state.keyspace.recipient
        ? (state.keyspace.recipient.facts || []).filter((fact) => fact.known).length
        : 0;
      const rawEchoCount = (echoSource && echoSource.facts && echoSource.facts.length) || 0;
      const focusKey = focusSignature(focus);
      const donorKs = state.keyspace.donor || null;
      const cell = parseCell(state.selectedPair);
      const cellView = !!cell;
      const keptHere = cellView ? keptBakeFacts(state, (state.traces && state.traces.bake) || []).map((fact) => fact.prompt).join("\n") : "";
      const ksId = (cellView ? "cell:" + (state.selectedPair || "") + ":" + traceSignature(state) + ":" + keptHere + ":" : "all:")
        + state.pass + ":" + focusKey + ":" + (donorKs ? donorKs.n_layers + ":" + (donorKs.facts || []).length : "none")
        + ":" + state.keyspace.recipient.n_layers + ":" + known + ":" + echoFacts.length + "/" + rawEchoCount
        + ":" + echoTried.join(",") + ":m" + Object.keys(state.maps || {}).length;
      if (ksId !== built.keyspaceId) {
        hoverables = [];
        built.cellView = cellView;
        built.cell = state.selectedPair || "";
        const recipFacts = factsFor("recipient", state.keyspace.recipient.facts, focus);
        const recip = {
          ...state.keyspace.recipient,
          facts: recipFacts,
          tried: cellView && cell.recipient != null
            ? [cell.recipient]
            : ((state.setup && state.setup.recipient_layers) || []),
        };
        if (cellView) {
          stackSpan = 3 * STACK_STEP;
          clearGroup(donorGroup);
          const slots = [-1.5, -0.5, 0.5, 1.5];
          echoGroup.position.x = slots[0] * STACK_STEP;
          recGroup.position.x = slots[1] * STACK_STEP;
          trialGroup.position.x = slots[2] * STACK_STEP;
          bakeGroup.position.x = slots[3] * STACK_STEP;
          const promptFacts = echoLinesFor(echoSource && echoSource.facts, focus);
          const echo = echoSource && echoSource.n_layers
            ? { ...echoSource, facts: promptFacts, tried: cell.echo != null ? [cell.echo] : echoTried }
            : null;
          const echoScale = echo ? buildStack(echoGroup, echo, COLOR.echo, "echo") : 1;
          if (!echo) clearGroup(echoGroup);
          const recipientScale = pcaScale((state.keyspace.recipient && state.keyspace.recipient.facts) || []);
          buildStack(recGroup, recip, COLOR.recipient, "recipient", recipientScale);
          const pack = trialPackFor(state);
          const pair = (state.pairs || {})[state.selectedPair] || {};
          let trialFacts = factsFor("recipient", (pack && pack.facts) || [], focus);
          built.trialCaption = "";
          if (focus && pack && pack.variant != null) {
            built.trialCaption = "prompt " + (Number(pack.variant) + 1);
            trialFacts = trialFacts.map((fact) => ({
              ...fact,
              variant: pack.variant,
              template: pair.echo_delta_template || fact.template || "",
            }));
          }
          const bakeFacts = factsFor("recipient", keptBakeFacts(state, (state.traces && state.traces.bake) || []), focus);
          const n = state.keyspace.recipient.n_layers;
          const layerTried = cell.recipient != null ? [cell.recipient] : [];
          buildStack(trialGroup, { n_layers: n, facts: trialFacts, tried: layerTried }, PHASE_DRAW.trial.color, "trial", recipientScale);
          buildStack(bakeGroup, { n_layers: n, facts: bakeFacts, tried: layerTried }, PHASE_DRAW.bake.color, "bake", recipientScale);
          if (focus && !bakeFacts.length) addBakeMiss(bakeGroup, n);
          built.scales = { donor: null, echo: echoScale, recipient: recipientScale };
        } else {
          stackSpan = 2 * STACK_STEP;
          clearGroup(trialGroup);
          clearGroup(bakeGroup);
          const donor = donorKs
            ? {
              ...donorKs,
              facts: factsFor("donor", donorKs.facts, focus),
              tried: (state.setup && state.setup.donor_layers) || [],
            }
            : null;
          donorGroup.position.x = -STACK_STEP;
          echoGroup.position.x = donor ? 0 : -STACK_STEP / 2;
          recGroup.position.x = donor ? STACK_STEP : STACK_STEP / 2;
          const echo = echoSource
            ? { ...echoSource, facts: factsFor("echo", echoFacts, focus), tried: echoTried }
            : null;
          const donorScale = donor ? buildStack(donorGroup, donor, COLOR.donor, "donor") : null;
          if (!donor) clearGroup(donorGroup);
          const echoScale = echo && echo.n_layers ? buildStack(echoGroup, echo, COLOR.echo, "echo") : 1;
          if (!(echo && echo.n_layers)) clearGroup(echoGroup);
          const recipientScale = buildStack(recGroup, recip, COLOR.recipient, "recipient");
          built.scales = { donor: donorScale, echo: echoScale, recipient: recipientScale };
        }
        if (!userMoved) frameAll();
        built.keyspaceId = ksId;
        built.beamId = "";
        built.focusKey = "\0";
        built.headId = "";
        built.traceId = cellView ? traceSignature(state) : "";
        lastPair = null;
        currentMaps = null;
      }
      const headId = (cellView ? "cell:" + (state.selectedPair || "") + ":" : "") + focusKey + "|" + JSON.stringify(state.models || {});
      if (focusKey !== built.focusKey || headId !== built.headId) {
        built.focusKey = focusKey;
        built.headId = headId;
        syncHeaders(state);
        syncActiveLayers(state);
        applyFocus(focus);
      }
      const traceId = traceSignature(state);
      if (!cellView && built.scales && traceId !== (built.traceId || "")) {
        built.traceId = traceId;
        syncRunTraces(state);
        applyFocus(focus);
      }
      if (cellView) {
        if (built.beamId !== "cell") {
          built.beamId = "cell";
          clearBeams();
          lastPair = state.selectedPair;
        }
      } else {
      const mk = cell ? mapKey(cell.donor, cell.recipient) : "";
      const mapReady = !!(cell && state.maps && state.maps[mk]);
      const rotSwaps = (state.swaps || []).filter((s) => {
        if (!cell) return false;
        const echoLayer = s.echo_layer != null ? s.echo_layer : s.donor_layer;
        if (s.donor_layer !== cell.donor || echoLayer !== cell.echo || s.recipient_layer !== cell.recipient) return false;
        const pair = (state.pairs || {})[cellKey(cell.donor, cell.echo, cell.recipient)];
        return s.condition === echoDeltaCondition(pair);
      });
      const bakedNow = state.focus && (state.bakeByPrompt || {})[state.focus.prompt || ""];
      const beamId = (state.selectedPair || "") + ":" + (mapReady ? state.maps[mk].points.length : 0) + ":" + rotSwaps.length + ":" + (state.swaps || []).length + ":" + focusSignature(state.focus)
        + ":" + (bakedNow ? (bakedNow.hit ? "h" : "m") + bakedNow.layer : "");
      if (beamId !== (built.beamId || "") ) {
        built.beamId = beamId;
        lastPair = state.selectedPair;
        rebuildBeams(state);
      }
      }
      if (hasStackContent()) wake();
    },
    pose() {
      if (!userMoved) return "";
      const now = formatPose(camera, controls);
      return now === framedPose ? "" : now;
    },
    poseDone() { return poseDone; },
    dispose() {
      running = false;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      clearGroup(donorGroup);
      clearGroup(echoGroup);
      clearGroup(recGroup);
      clearGroup(trialGroup);
      clearGroup(bakeGroup);
      disposeNode(beamGroup);
      renderer.dispose();
    },
  };
}

/* ------------------------------------------------------------------ */
/* Public API                                                         */
/* ------------------------------------------------------------------ */
const api = {
  cube: null,
  keys: null,
  onSelectPair: null,
  lastPairCount: 0,
  init() {
    const cubeEl = document.getElementById("cubeView");
    const keyEl = document.getElementById("keyView");
    if (cubeEl && !this.cube) this.cube = createCubeView(cubeEl, this, { cellKey, axisCoord, questionScores });
    if (keyEl && !this.keys) this.keys = createKeyspaceView(keyEl, this);
  },
  cameraState() {
    return {
      cam: this.keys && this.keys.pose ? this.keys.pose() : "",
      cube: this.cube && this.cube.pose ? this.cube.pose() : "",
    };
  },
  linkCameraReady() {
    const camReady = !window.__platoCam || !this.keys || this.keys.poseDone();
    const cubeReady = !window.__platoCubePose || !this.cube || this.cube.poseDone();
    return camReady && cubeReady;
  },
  update(state) {
    if (!this.cube && !this.keys) this.init();
    const livePairs = state.livePairs || state.pairs || {};
    const n = Object.keys(livePairs).length;
    const live = n > this.lastPairCount && this.lastPairCount > 0;
    // If we jumped from 0 to many (loading a finished log), skip twists.
    const animateLive = live && n - this.lastPairCount <= 2;
    if (this.cube) this.cube.update(state, { live: animateLive });
    if (this.keys) this.keys.update(state);
    if (window.__platoCamPending && this.linkCameraReady()) window.__platoCamPending = false;
    this.lastPairCount = n;
  },
};

window.Plato3D = api;
api.onSelectPair = (k, pass) => {
  if (window.PlatoSelectPair) window.PlatoSelectPair(k, pass);
};
function boot() {
  api.init();
  if (window.__platoState) api.update(window.__platoState);
}
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
