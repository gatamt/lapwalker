// The training app: replays what the robots did in the newest iterations of a run, next to the training's
// numbers. Everything it shows comes from the run folder (server.py): the robot's shapes from viewer/, the
// panels from the task description in run_config.json, the poses and numbers from live/.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { CODE_COLOURS, bodyTree, boxBuffers, flagsAt, floorMesh, instancedGeometry, loadModel, meshBuffers, robotMaterial, rootAt }
  from './robot.js';
import { Chart, formatNumber } from './charts.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const WINDOW = Math.min(60, Math.max(1, parseInt(params.get('window') || '10', 10) || 10));  // iterations per replay pass
const TRIANGLE_BUDGET = 6e6;    // above this, robots far from the camera are drawn as boxes
const NOW_ITERATIONS = 5;       // the status table's "now" is the mean of this many iterations
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const getJSON = async (url) => {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return res.json();
};

// ------------------------------------------------------------------------------------------------- state
const S = {
  runs: [],
  chosen: params.get('run'),   // a run the user picked; null follows the newest
  run: null,                   // the run shown
  generation: 0,               // counts run switches, so answers for an older run are dropped
  info: null,                  // {meta, config}
  status: null,                // {alive, phase, iteration, first, last}
  model: null,
  frames: new Map(),           // iteration -> one iteration's poses (loadFrames)
  missing: new Set(),          // iterations the server no longer has
  pass: null,                  // {first, last}: the iterations one replay pass plays
  play: { iteration: 0, time: 0 },
  speed: 1,
  paused: false,
  follow: -1,
  metrics: { next: 0, lines: [] },
};

// ------------------------------------------------------------------------------------------------- 3D
const view = $('view');
const renderer = new THREE.WebGLRenderer({ canvas: $('gl'), antialias: true, powerPreference: 'high-performance' });
renderer.setClearColor(0x0e1116);
const scene = new THREE.Scene();
scene.add(floorMesh());
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 5000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.screenSpacePanning = false;
controls.maxPolarAngle = Math.PI * 0.495;    // never under the floor

// The view shares the GPU with the training. While a run trains it draws less: at most 30 frames per second, at
// one pixel per point (a quarter of a Retina screen's pixels). When none trains it draws up to 60, sharp.
const LIGHT = { fps: 30, pixels: 1 };
const FULL = { fps: 60, pixels: Math.min(window.devicePixelRatio, 2) };
let quality = null;
let needsDraw = true;  // a change the moving replay does not draw by itself: a new run, a resize, following
const redraw = () => { needsDraw = true; };
function setQuality(q) {
  if (q === quality) return;
  quality = q;
  renderer.setPixelRatio(q.pixels);
  controls.dampingFactor = 1 - Math.pow(0.88, 60 / q.fps);  // the camera comes to rest as fast at any frame rate
  redraw();
}
setQuality(LIGHT);

const uniforms = {
  uPoseA: { value: null }, uPoseB: { value: null },
  uStepA: { value: 0 }, uStepB: { value: 0 }, uFrac: { value: 0 },
  uPerRow: { value: 1 }, uRows: { value: 1 }, uTexels: { value: 3 },
  uFollow: { value: -1 },
  uLight: { value: new THREE.Vector3(0.45, -0.35, 0.82).normalize() },
};
const robots = { material: null, levels: [], meshTriangles: 0, lastSort: 0, sorted: null };
const arrowTarget = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0x3fb950, 0.08, 0.05);
const arrowActual = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 1, 0x8cc8ff, 0.08, 0.05);
arrowTarget.visible = arrowActual.visible = false;
scene.add(arrowTarget, arrowActual);

function buildRobots(model, bin, meta, shown) {
  for (const level of robots.levels) { scene.remove(level.mesh); level.mesh.geometry.dispose(); }
  robots.material?.dispose();
  const tree = bodyTree(model, meta.joint_names);
  robots.material = robotMaterial(tree, meta.joint_names.length, uniforms);
  const buffers = [meshBuffers(model, bin), boxBuffers(model)];
  robots.meshTriangles = buffers[0].index.length / 3;
  robots.levels = buffers.map((buf) => {
    const mesh = new THREE.Mesh(instancedGeometry(buf, shown), robots.material);
    mesh.frustumCulled = false;       // the shader places the robots, three.js cannot know where they are
    scene.add(mesh);
    return { mesh, robot: mesh.geometry.getAttribute('aRobot') };
  });
  robots.lastSort = 0;
  robots.sorted = null;
  redraw();
}

// Which robots get the model's own shapes and which get boxes: the nearest ones get the shapes, as many as
// the triangle budget allows (all of them for most robots).
const sortScratch = { pos: [0, 0, 0], order: null, distance: null };
function sortLevels(frames, step, now) {
  const n = frames.robots;
  const full = Math.max(1, Math.floor(TRIANGLE_BUDGET / Math.max(robots.meshTriangles, 1)));
  const [mesh, box] = robots.levels;
  if (n <= full) {
    if (mesh.mesh.geometry.instanceCount !== n) {
      for (let r = 0; r < n; r++) mesh.robot.array[r] = r;
      mesh.robot.needsUpdate = true;
      mesh.mesh.geometry.instanceCount = n;
      box.mesh.geometry.instanceCount = 0;
      redraw();
    }
    return;
  }
  const prev = robots.sorted;
  if (now - robots.lastSort < 250) return;
  if (prev && prev.frames === frames && prev.step === step && prev.camera.equals(camera.position)) return;
  robots.lastSort = now;
  robots.sorted = { frames, step, camera: camera.position.clone() };
  if (!sortScratch.order || sortScratch.order.length !== n) {
    sortScratch.order = new Uint32Array(n);
    sortScratch.distance = new Float32Array(n);
  }
  const { order, distance, pos } = sortScratch;
  for (let r = 0; r < n; r++) {
    rootAt(frames, r, step, pos);
    distance[r] = camera.position.distanceToSquared(new THREE.Vector3(pos[0], pos[1], pos[2]));
    order[r] = r;
  }
  order.sort((a, b) => distance[a] - distance[b]);
  for (let i = 0; i < full; i++) mesh.robot.array[i] = order[i];
  for (let i = full; i < n; i++) box.robot.array[i - full] = order[i];
  mesh.robot.needsUpdate = box.robot.needsUpdate = true;
  mesh.mesh.geometry.instanceCount = full;
  box.mesh.geometry.instanceCount = n - full;
  redraw();
}

// ------------------------------------------------------------------------------------------------- runs
async function pollRuns() {
  for (;;) {
    try {
      S.runs = await getJSON('/api/runs');
      setQuality(S.runs.some((r) => r.alive) ? LIGHT : FULL);
      renderRunList();
      const pick = S.chosen && S.runs.some((r) => r.name === S.chosen) ? S.chosen
        : (S.runs.find((r) => r.alive) || S.runs[0])?.name;
      if (pick && pick !== S.run) await openRun(pick);
      if (!S.runs.length) showMessage('No runs yet. Start a training with scripts/train.sh and it shows up here.');
    } catch (e) {
      showMessage(`The app's server does not answer (${e.message}).`);
    }
    await sleep(3000);
  }
}

function renderRunList() {
  const select = $('run');
  const key = S.runs.map((r) => r.name + r.alive).join(',') + S.run;
  if (select.dataset.key === key) return;
  select.dataset.key = key;
  select.replaceChildren(...S.runs.map((r) => {
    const option = document.createElement('option');
    option.value = r.name;
    option.textContent = `${r.name}${r.alive ? '  (training)' : ''}`;
    option.selected = r.name === S.run;
    return option;
  }));
}

$('run').addEventListener('change', (e) => {
  S.chosen = e.target.value;
  const url = new URL(location.href);
  url.searchParams.set('run', S.chosen);
  history.replaceState(null, '', url);
  openRun(S.chosen);
});

async function openRun(name) {
  const generation = ++S.generation;
  S.run = name;
  for (const frames of S.frames.values()) frames.tex.dispose();
  S.frames.clear();
  S.missing.clear();
  S.pass = null;
  S.status = null;
  S.metrics = { next: 0, lines: [] };
  stopFollow();
  showMessage(`Loading ${name} ...`);
  try {
    const info = await getJSON(`/api/run/${name}/info`);
    const { model, bin } = await loadModel(name);
    if (generation !== S.generation) return;
    S.info = info;
    S.model = model;
    buildRobots(model, bin, info.meta, info.meta.robots_shown);
    renderTaskPanel(info.config.task || {}, info.config.layout || {}, info.meta);
    renderSettingsPanel(info.config.trainer || {});
    renderLegend(info.config.task?.display || {});
    buildCharts(info.config.task || {});
    renderRunList();
    hideMessage();
  } catch (e) {
    if (generation === S.generation) showMessage(`Could not open ${name}: ${e.message}`);
  }
}

async function pollStatus() {
  for (;;) {
    const generation = S.generation;
    if (S.run && S.info) {
      try {
        const status = await getJSON(`/api/run/${S.run}/status`);
        if (generation === S.generation) { S.status = status; renderHeader(); }
      } catch (e) { /* the server is restarting: the next poll tries again */ }
    }
    await sleep(2000);
  }
}

// ------------------------------------------------------------------------------------------------- poses
async function loadFrames(run, iteration) {
  const res = await fetch(`/api/run/${run}/frames?iteration=${iteration}`, { cache: 'no-store' });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`frames ${iteration}: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  const [magic, it, steps, robotCount, joints, texels, perRow, rows] = new Int32Array(buf, 0, 8);
  if (magic !== 0x3146534D || it !== iteration) throw new Error(`frames ${iteration}: not what the server should send`);
  const texCount = steps * rows * perRow * texels * 4;
  const arrowsAt = 32 + 4 * texCount, rewardsAt = arrowsAt + 4 * steps * robotCount * 6;
  const texture = new Float32Array(buf, 32, texCount);
  const tex = new THREE.DataTexture(texture, perRow * texels, steps * rows, THREE.RGBAFormat, THREE.FloatType);
  tex.minFilter = tex.magFilter = THREE.NearestFilter;    // float textures are only complete unfiltered
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return { iteration, steps, robots: robotCount, joints, texels, perRow, rows, texture, tex,
    arrows: new Float32Array(buf, arrowsAt, steps * robotCount * 6), rewards: new Float32Array(buf, rewardsAt, steps * robotCount) };
}

// the next iteration of the pass that is not loaded yet, from the one playing
function wanted() {
  if (!S.pass) return null;
  for (let it = S.play.iteration; it <= Math.min(S.play.iteration + 2, S.pass.last); it++) {
    if (!S.frames.has(it) && !S.missing.has(it)) return it;
  }
  return null;
}

async function loaderLoop() {
  for (;;) {
    const it = wanted();
    if (it === null || !S.run) { await sleep(60); continue; }
    const generation = S.generation;
    try {
      const frames = await loadFrames(S.run, it);
      if (generation !== S.generation) continue;
      if (frames) {
        S.frames.set(it, frames);
        for (const [old, f] of S.frames) {        // keep the one playing and those ahead of it
          if (old < S.play.iteration - 1 || (S.pass && old > S.pass.last)) { f.tex.dispose(); S.frames.delete(old); }
        }
      } else {
        S.missing.add(it);
      }
    } catch (e) {
      await sleep(1000);
    }
  }
}

// A pass plays the newest WINDOW iterations in a row at the speed they happened, then starts over with the
// newest ones. Within a pass the robots move without a break, since every iteration goes on where the one
// before stopped.
function startPass() {
  const st = S.status;
  if (!st || st.last === null || st.last === undefined) { S.pass = null; return; }
  S.pass = { first: Math.max(st.first, st.last - WINDOW + 1), last: st.last };
  S.play = { iteration: S.pass.first, time: 0 };
  S.missing.clear();
}

// where the playhead is: two steps (A and B, possibly in two iterations) and how far between them
function playhead(dt) {
  if (!S.pass) startPass();
  if (!S.pass) return null;
  let frames = S.frames.get(S.play.iteration);
  if (!frames) {
    if (S.missing.has(S.play.iteration)) startPass();
    return null;
  }
  const stepTime = S.info.meta.policy_dt_s;
  if (!S.paused) S.play.time += dt * S.speed;
  const duration = frames.steps * stepTime;
  if (S.play.time >= duration) {
    const next = S.play.iteration + 1;
    if (next > S.pass.last || S.missing.has(next)) {
      startPass();
      return playhead(0);
    }
    if (S.frames.has(next)) {
      S.play.iteration = next;
      S.play.time -= duration;
      frames = S.frames.get(next);
    } else {
      S.play.time = duration - 1e-6;         // hold the last step until the next iteration has loaded
    }
  }
  const at = S.play.time / stepTime;
  const stepA = Math.min(Math.floor(at), frames.steps - 1);
  let B = frames, stepB = stepA + 1, frac = at - stepA;
  if (stepB >= frames.steps) {
    const next = S.frames.get(S.play.iteration + 1);
    if (next && S.play.iteration + 1 <= S.pass.last) { B = next; stepB = 0; } else { stepB = stepA; frac = 0; }
  }
  return { A: frames, stepA, B, stepB, frac };
}

// ------------------------------------------------------------------------------------------------- camera
let fitted = false;
function fitCamera(frames) {
  // the robots in the middle of the field: about 12 x 12 of them, or all when there are fewer
  const spacing = S.info.meta.spacing_m || 2;
  const reach = Math.max(S.model.reach || 0.5, 0.2);
  const side = Math.ceil(Math.sqrt(frames.robots));
  const shown = Math.min(side, 12);
  const extent = Math.max(shown * spacing, 4 * reach);
  const p = [0, 0, 0];
  let cx = 0, cy = 0;
  for (let r = 0; r < frames.robots; r++) { rootAt(frames, r, 0, p); cx += p[0]; cy += p[1]; }
  cx /= frames.robots; cy /= frames.robots;
  const distance = 0.75 * extent / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  controls.target.set(cx, cy, 0.5 * reach);
  const az = THREE.MathUtils.degToRad(-60), el = THREE.MathUtils.degToRad(32);
  camera.position.set(cx + distance * Math.cos(el) * Math.cos(az), cy + distance * Math.cos(el) * Math.sin(az), distance * Math.sin(el));
  controls.update();
  fitted = true;
}

// ------------------------------------------------------------------------------------------------- following one robot
const followAt = new THREE.Vector3();
let followSnap = true;
function startFollow(r) {
  S.follow = r;
  uniforms.uFollow.value = r;
  followSnap = true;
  $('follow').hidden = false;
  redraw();
}
function stopFollow() {
  S.follow = -1;
  uniforms.uFollow.value = -1;
  arrowTarget.visible = arrowActual.visible = false;
  $('follow').hidden = true;
  redraw();
}

function rootNow(head, r, out) {
  const a = rootAt(head.A, r, head.stepA, [0, 0, 0]);
  const b = rootAt(head.B, r, head.stepB, [0, 0, 0]);
  const t = flagsAt(head.B, r, head.stepB) & 4 ? 0 : head.frac;
  return out.set(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]));
}

function updateFollow(head, dt) {
  if (S.follow < 0 || S.follow >= head.A.robots) return;
  const r = S.follow;
  const p = rootNow(head, r, new THREE.Vector3());
  if (followSnap) { followAt.copy(p); followSnap = false; } else followAt.lerp(p, 1 - Math.exp(-dt * 8));
  const shift = followAt.clone().sub(controls.target);
  controls.target.add(shift);
  camera.position.add(shift);

  const k = head.stepA * head.A.robots + r;
  const target = new THREE.Vector3().fromArray(head.A.arrows, 6 * k);
  const actual = new THREE.Vector3().fromArray(head.A.arrows, 6 * k + 3);
  const lift = new THREE.Vector3(0, 0, Math.max(S.model.reach || 0.5, 0.2) * 0.8);
  placeArrow(arrowTarget, p.clone().add(lift), target);
  placeArrow(arrowActual, p.clone().add(lift), actual);

  const display = S.info.config.task?.display || {};
  const code = flagsAt(head.A, r, head.stepA) >> 8;
  const state = ['', display.good || 'good', 'failed', 'new episode after a time-out'][code] || '';
  const parts = [`Robot ${r + 1}`, `reward this step ${formatNumber(head.A.rewards[k])}`];
  if (display.target) parts.push(`${display.target} ${formatNumber(target.length())}`);
  if (display.actual) parts.push(`${display.actual} ${formatNumber(actual.length())}`);
  if (state) parts.push(state);
  const text = parts.join('  |  ');
  if ($('follow-text').textContent !== text) $('follow-text').textContent = text;
}

function placeArrow(arrow, origin, v) {
  const length = v.length();
  arrow.visible = length > 1e-6;
  if (!arrow.visible) return;
  arrow.position.copy(origin);
  arrow.setDirection(v.clone().divideScalar(length));
  arrow.setLength(length, Math.min(0.08, 0.4 * length), Math.min(0.05, 0.25 * length));
}

// a click on a robot follows it: the robot whose root is nearest to the ray under the mouse
let down = null;
renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
renderer.domElement.addEventListener('pointerup', (e) => {
  if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || e.button !== 0) return;
  const head = lastHead;
  if (!head) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1), camera);
  const p = new THREE.Vector3();
  let best = -1, bestDistance = Math.max(S.model.reach || 0.5, 0.25);
  for (let r = 0; r < head.A.robots; r++) {
    rootNow(head, r, p);
    if (ray.ray.direction.dot(p.clone().sub(ray.ray.origin)) <= 0) continue;
    const d = ray.ray.distanceToPoint(p);
    if (d < bestDistance) { bestDistance = d; best = r; }
  }
  if (best >= 0) startFollow(best);
});
$('follow-stop').addEventListener('click', stopFollow);
window.addEventListener('keydown', (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (e.key === 'Escape') stopFollow();
  if (e.key === ' ') { S.paused = !S.paused; renderReplay(); e.preventDefault(); }
});

// ------------------------------------------------------------------------------------------------- replay bar
$('pause').addEventListener('click', () => { S.paused = !S.paused; renderReplay(); });
$('speed').addEventListener('change', (e) => { S.speed = parseFloat(e.target.value); });
let replayKey = '';
function renderReplay(head) {
  const pause = $('pause');
  pause.textContent = S.paused ? 'Play' : 'Pause';
  if (!head) return;
  const key = `${S.play.iteration}/${head.stepA}/${S.pass.first}/${S.pass.last}`;
  if (key === replayKey) return;
  replayKey = key;
  $('replay-text').textContent = `Iteration ${S.play.iteration + 1}, step ${head.stepA + 1} of ${head.A.steps}`;
  $('replay-range').textContent = `of ${S.pass.first + 1} to ${S.pass.last + 1}, ${head.A.robots.toLocaleString('en-US')} robots`;
}

// ------------------------------------------------------------------------------------------------- header
function renderHeader() {
  const meta = S.info?.meta || {}, trainer = S.info?.config?.trainer || {}, st = S.status || {};
  const last = S.metrics.lines[S.metrics.lines.length - 1];
  $('task').textContent = meta.task || '-';
  const done = last ? last.iteration + 1 : (st.iteration ?? -1) + 1;
  const end = (trainer.first_iteration || 0) + (trainer.iterations || 0);
  $('iteration').textContent = done > 0 ? (end ? `${done} of ${end}` : String(done)) : '-';
  $('robots').textContent = meta.robots ? meta.robots.toLocaleString('en-US') : '-';
  $('sps').textContent = last?.values?.['Steps per second'] ? formatNumber(last.values['Steps per second']) : '-';
  const live = $('live');
  live.className = `live ${st.alive ? 'on' : 'off'}`;
  live.querySelector('b').textContent = st.alive ? (st.phase === 'update' ? 'training (learning)' : 'training (collecting)') : 'not training';
}

// ------------------------------------------------------------------------------------------------- metrics
async function pollMetrics() {
  for (;;) {
    const generation = S.generation;
    if (S.run && S.info) {
      try {
        const got = await getJSON(`/api/run/${S.run}/metrics?since=${S.metrics.next}`);
        if (generation === S.generation && got.lines.length) {
          S.metrics.lines.push(...got.lines);
          S.metrics.next = got.next;
          renderCharts();
          renderStatus();
          renderHeader();
        }
      } catch (e) { /* try again at the next poll */ }
    }
    await sleep(3000);
  }
}

// [key in metrics.jsonl, title, unit, what it is]
const PROGRESS = [
  ['Mean reward', 'Episode return', '', 'the summed reward of the episodes that ended in the iteration, averaged'],
  ['Mean episode length', 'Episode length', 'steps', 'the length of the episodes that ended in the iteration, averaged'],
  ['Steps per second', 'Samples per second', '', 'robot steps simulated and learned from per second, the whole iteration'],
  ['Mean action std', 'Action noise', 'std', 'the exploration noise of the actions, averaged over the actions'],
];
const LEARNING = [
  ['Mean value loss', 'Value loss', '', ''],
  ['Mean surrogate loss', 'Surrogate loss', '', ''],
  ['Engine/kl', 'KL divergence', '', 'between the policy before and after an update; the learning rate follows it'],
  ['Learning rate', 'Learning rate', '', ''],
  ['Engine/clip_fraction', 'Clipped share', '', 'share of samples whose probability ratio was clipped'],
  ['Mean entropy', 'Entropy', '', ''],
];
const ENGINE = [
  ['Engine/solver_iterations_per_tick', 'Solver iterations per tick', '', 'Newton iterations of the contact solver'],
  ['Engine/most_contacts', 'Most contacts in one world', '', 'the most contacts any world had in one tick'],
  ['Engine/contact_overflow_share', 'Steps with too many contacts', 'share', 'raise max_contacts in the task file when this is not 0'],
  ['Engine/broken_robot_steps', 'Broken robot steps', '', 'steps whose numbers were lost and whose robot was reset'],
  ['Collection time', 'Collection time', 's', 'the rollout: physics, task and policy'],
  ['Learning time', 'Learning time', 's', 'the PPO update'],
];
let charts = [];

function buildCharts(task) {
  const root = $('charts');
  root.replaceChildren();
  charts = [];
  const group = (title, rows) => {
    const section = document.createElement('section');
    section.className = 'group';
    const h = document.createElement('h3');
    h.textContent = title;
    section.appendChild(h);
    const grid = document.createElement('div');
    grid.className = 'grid';
    section.appendChild(grid);
    root.appendChild(section);
    for (const [key, name, unit, about, goal] of rows) charts.push({ key, chart: new Chart(grid, { title: name, unit, about, goal }) });
  };
  const goals = Object.fromEntries((task.status || []).map((s) => [s.metric, s]));
  group('Progress', PROGRESS);
  if (task.metrics?.length) {
    group('Task metrics', task.metrics.map((m) => [`Task/${m.name}`, m.name.replace(/_/g, ' '), m.unit || '', m.about || '', goals[m.name] || null]));
  }
  if (task.rewards?.length) {
    group('Reward terms (weighted, per step)', task.rewards.map((r) => [`Reward/${r.name}`, `${r.name.replace(/_/g, ' ')}  x ${r.weight}`, '', r.about || '']));
  }
  group('Learning', LEARNING);
  group('Engine', ENGINE);
}

function renderCharts() {
  const lines = S.metrics.lines;
  for (const { key, chart } of charts) {
    const points = [];
    for (const line of lines) {
      const v = line.values[key];
      if (Number.isFinite(v)) points.push([line.iteration + 1, v]);
    }
    chart.set(points);
  }
}

function renderStatus() {
  const rows = S.info?.config?.task?.status || [];
  const table = $('status');
  table.hidden = !rows.length;
  if (!rows.length) return;
  const lines = S.metrics.lines.slice(-NOW_ITERATIONS);
  const body = $('status-rows');
  body.replaceChildren(...rows.map((s) => {
    const values = lines.map((l) => l.values[`Task/${s.metric}`]).filter(Number.isFinite);
    const now = values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    const met = now === null ? null : s.goal === 'above' ? now > s.value : now < s.value;
    const tr = document.createElement('tr');
    const cells = [s.title || s.metric, `${s.goal} ${s.value}`, formatNumber(now)];
    for (const text of cells) { const td = document.createElement('td'); td.textContent = text; tr.appendChild(td); }
    const mark = element('td');
    mark.appendChild(element('i', 'dot'));
    mark.className = met === null ? 'unknown' : met ? 'met' : 'unmet';
    tr.appendChild(mark);
    return tr;
  }));
}

// ------------------------------------------------------------------------------------------------- panels
function element(tag, className, text) {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
}

function renderTaskPanel(task, layout, meta) {
  const root = $('task-body');
  root.replaceChildren();
  if (task.about) root.appendChild(element('p', 'about', task.about));
  const facts = element('dl', 'facts');
  const fact = (k, v) => { facts.appendChild(element('dt', '', k)); facts.appendChild(element('dd', '', v)); };
  if (meta.policy_dt_s) fact('Policy step', `${(meta.policy_dt_s * 1000).toFixed(1)} ms (${task.policy_ticks} physics ticks)`);
  if (task.episode_steps && meta.policy_dt_s) fact('Episode', `${task.episode_steps} steps, ${(task.episode_steps * meta.policy_dt_s).toFixed(1)} s`);
  if (layout.nobs) fact('Policy input', `${layout.nobs} numbers (the critic sees ${layout.ncritic})`);
  if (layout.nact) fact('Policy output', `${layout.nact} numbers`);
  if (task.randomize?.worlds) fact('Randomized worlds', String(task.randomize.worlds));
  root.appendChild(facts);

  const list = (title, items, describe) => {
    if (!items?.length) return;
    root.appendChild(element('h3', '', title));
    const ul = element('ul', 'items');
    for (const item of items) {
      const li = element('li');
      li.appendChild(element('b', '', describe(item)));
      if (item.about) li.appendChild(element('span', '', item.about));
      ul.appendChild(li);
    }
    root.appendChild(ul);
  };
  // where each piece sits in its vector, from the layout the build worked out (sizes as numbers)
  const placed = (o) => (o.size === 1 ? `${o.name}  [${o.offset}]` : `${o.name}  [${o.offset} to ${o.offset + o.size - 1}]`);
  const named = (o) => `${o.name}  (${o.size})`;
  const observations = layout.observations || [];
  if (observations.length) {
    list('Observations of the policy', observations.filter((o) => o.offset < layout.nobs), placed);
    list('Extra observations of the critic', observations.filter((o) => o.offset >= layout.nobs), placed);
  } else {
    list('Observations of the policy', task.observations?.actor, named);
    list('Extra observations of the critic', task.observations?.critic, named);
  }
  list('Actions', layout.actions || task.actions, layout.actions ? placed : named);
  const weighted = (r) => `${r.name}  x ${r.weight}`;
  list('Rewards', (task.rewards || []).filter((r) => r.weight >= 0), weighted);
  list('Penalties', (task.rewards || []).filter((r) => r.weight < 0), weighted);
  list('Metrics', task.metrics, (m) => `${m.name}${m.unit ? ` (${m.unit})` : ''}`);
  const setting = ([k, v]) => ({ name: `${k}  ${JSON.stringify(v)}` });
  list('Randomized per world', Object.entries(task.randomize || {}).filter(([k]) => k !== 'worlds').map(setting), (o) => o.name);
  list('Parameters', Object.entries(task.params || {}).map(setting), (o) => o.name);
}

function renderSettingsPanel(trainer) {
  const root = $('settings-body');
  root.replaceChildren();
  const facts = element('dl', 'facts');
  for (const [k, v] of Object.entries(trainer)) {
    if (v === '' || v === null) continue;
    facts.appendChild(element('dt', '', k.replace(/_/g, ' ')));
    facts.appendChild(element('dd', '', Array.isArray(v) ? v.join(', ') : String(v)));
  }
  root.appendChild(facts);
}

function renderLegend(display) {
  const css = (c) => `rgb(${c.map((x) => Math.round(255 * x)).join(',')})`;
  const items = [
    [CODE_COLOURS.good, display.good ? `good: ${display.good}` : 'the task marks the step as good'],
    [CODE_COLOURS.failed, 'failed (for one second)'],
    [CODE_COLOURS.timeout, 'new episode after a time-out (one second)'],
    [CODE_COLOURS.followed, 'the robot you follow'],
  ];
  const root = $('legend-items');
  root.replaceChildren(...items.map(([c, text]) => {
    const span = element('span', '', text);
    const swatch = element('i', 'swatch');
    swatch.style.background = css(c);
    span.prepend(swatch);
    return span;
  }));
  const arrows = [];
  if (display.target) arrows.push(`green arrow: ${display.target}`);
  if (display.actual) arrows.push(`blue arrow: ${display.actual}`);
  $('legend-arrows').textContent = arrows.length ? `Following a robot shows its ${arrows.join(', ')}.` : '';
}

for (const name of ['task', 'settings']) {
  $(`btn-${name}`).addEventListener('click', () => {
    const open = $(`${name}-panel`).hidden;
    for (const other of ['task', 'settings']) {
      $(`${other}-panel`).hidden = other !== name || !open;
      $(`btn-${other}`).setAttribute('aria-pressed', String(other === name && open));
    }
  });
}
$('btn-charts').addEventListener('click', () => {
  const side = $('side');
  side.hidden = !side.hidden;
  $('btn-charts').setAttribute('aria-pressed', String(!side.hidden));
  renderCharts();
});

function showMessage(text) { const m = $('message'); m.textContent = text; m.hidden = false; }
function hideMessage() { $('message').hidden = true; }

// ------------------------------------------------------------------------------------------------- frame loop
let last = performance.now();
let lastHead = null;
function frame(now) {
  requestAnimationFrame(frame);
  if (now - last < 1000 / quality.fps - 2) return;  // at most quality.fps frames per second
  const dt = Math.min((now - last) / 1000, 0.1);
  last = now;
  const width = view.clientWidth, height = view.clientHeight;
  if (renderer.domElement.width !== Math.round(width * renderer.getPixelRatio())
      || renderer.domElement.height !== Math.round(height * renderer.getPixelRatio())) {
    renderer.setSize(width, height, false);
    camera.aspect = width / Math.max(height, 1);
    camera.updateProjectionMatrix();
    redraw();
  }
  const head = S.info && robots.material ? playhead(dt) : null;
  const changed = moved(head, lastHead);
  lastHead = head;
  if (head) {
    if (!fitted) fitCamera(head.A);
    uniforms.uPoseA.value = head.A.tex;
    uniforms.uPoseB.value = head.B.tex;
    uniforms.uStepA.value = head.stepA;
    uniforms.uStepB.value = head.stepB;
    uniforms.uFrac.value = head.frac;
    uniforms.uPerRow.value = head.A.perRow;
    uniforms.uRows.value = head.A.rows;
    uniforms.uTexels.value = head.A.texels;
    sortLevels(head.A, head.stepA, now);
    updateFollow(head, dt);
    renderReplay(head);
  }
  for (const level of robots.levels) level.mesh.visible = !!head;
  const turned = controls.update();
  if (turned || changed || needsDraw) {  // a paused replay and a still camera draw nothing
    renderer.render(scene, camera);
    needsDraw = false;
  }
}

// whether two playheads show different poses
function moved(a, b) {
  if (!a || !b) return a !== b;
  return a.A !== b.A || a.B !== b.B || a.stepA !== b.stepA || a.stepB !== b.stepB || a.frac !== b.frac;
}

renderReplay();
requestAnimationFrame(frame);
pollRuns();
pollStatus();
pollMetrics();
loaderLoop();
