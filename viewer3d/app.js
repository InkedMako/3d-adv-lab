import * as THREE from "three";
import { OrbitControls } from "./OrbitControls.js";

const STAGE_LABEL = { clean: "原始", adversarial: "攻击后", defended: "防御后" };
const STAGE_FILE = { clean: "original_detected.png", adversarial: "adversarial_detected.png", defended: "defended_detected.png" };
const CLASS_COLOR = {
  Pedestrian: 0xffd60a,
  Cyclist: 0x00e676,
  Car: 0xff5252,
};

const state = {
  index: [],
  sample: null,
  meta: null,
  stage: "clean",
  points: null,
  boxes: [],
  mode: "orbit",
  showPoints: true,
  showBoxes: true,
  highOnly: false,
  showImage: false,
};

const ui = {
  sample: document.getElementById("sample"),
  stages: document.getElementById("stages"),
  showPoints: document.getElementById("showPoints"),
  showBoxes: document.getElementById("showBoxes"),
  highOnly: document.getElementById("highOnly"),
  showImage: document.getElementById("showImage"),
  reset: document.getElementById("reset"),
  mode: document.getElementById("mode"),
  modeName: document.getElementById("modeName"),
  stats: document.getElementById("stats"),
  detList: document.getElementById("detList"),
  title: document.getElementById("title"),
  photo: document.getElementById("photo"),
  photoImg: document.getElementById("photoImg"),
};

// ---------------------------------------------------------------- scene ----
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f14);
scene.fog = new THREE.Fog(0x0b0f14, 90, 190);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
document.getElementById("app").appendChild(renderer.domElement);

const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 0.1, 800);
camera.position.set(-18, 16, 14);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(24, -0.5, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 1.5;
controls.maxDistance = 220;

scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.1));
scene.add(new THREE.AmbientLight(0xffffff, 0.35));

const grid = new THREE.GridHelper(160, 160, 0x2b3a4a, 0x1a2530);
grid.position.set(20, -1.9, 0);
scene.add(grid);

// LiDAR frame: x forward, y left, z up.  Three.js: x forward, y up, z = -left.
const cloudGroup = new THREE.Group();
const boxGroup = new THREE.Group();
scene.add(cloudGroup, boxGroup);

const pointMaterial = new THREE.PointsMaterial({
  size: 2.2,
  vertexColors: true,
  transparent: true,
  opacity: 0.92,
  sizeAttenuation: false,
  depthWrite: false,
});

function toThree(p) {
  return new THREE.Vector3(p[0], p[2], -p[1]);
}

function heightColor(z) {
  const t = THREE.MathUtils.clamp((z + 3.0) / 4.0, 0, 1);
  const c = new THREE.Color();
  c.setHSL(0.62 - 0.62 * t, 0.85, 0.28 + 0.42 * t);
  return c;
}

function disposeGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    child.geometry?.dispose?.();
    if (child.material) {
      if (child.material.map) child.material.map.dispose();
      child.material.dispose?.();
    }
  }
}

// ------------------------------------------------------------------ load ----
async function fetchJSON(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status} ${url}`);
  return res.json();
}

async function loadIndex() {
  const data = await fetchJSON("/viewer_data/index.json");
  state.index = data.samples;
  ui.sample.innerHTML = state.index
    .map((s) => {
      const p = s.predictions || {};
      return `<option value="${s.sample_id}">${s.sample_id} · ${p.clean || "?"}→${p.adversarial || "?"}→${p.defended || "?"}</option>`;
    })
    .join("");
  const params = new URLSearchParams(location.search);
  const wanted = params.get("sample");
  state.sample = wanted && state.index.some((s) => s.sample_id === wanted) ? wanted : state.index[0].sample_id;
  ui.sample.value = state.sample;
  const stage = params.get("stage");
  if (stage && STAGE_LABEL[stage]) setStage(stage, false);
}

async function loadSample(sampleId) {
  state.sample = sampleId;
  state.meta = await fetchJSON(`/viewer_data/${sampleId}/meta.json`);
  ui.title.textContent = `KITTI ${sampleId} · GT: ${(state.meta.gt_classes || []).join(", ") || "—"}`;
  await loadStage(state.stage);
}

async function loadStage(stage) {
  state.stage = stage;
  const res = await fetch(`/viewer_data/${state.sample}/${stage}.bin`, { cache: "no-store" });
  const buf = await res.arrayBuffer();
  const xyz = new Float32Array(buf);
  buildPoints(xyz);
  buildBoxes(state.meta.detections[stage]);
  updateStats();
  updatePhoto();
}

function buildPoints(xyz) {
  disposeGroup(cloudGroup);
  const count = xyz.length / 3;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = xyz[i * 3];
    positions[i * 3 + 1] = xyz[i * 3 + 2];
    positions[i * 3 + 2] = -xyz[i * 3 + 1];
    const c = heightColor(xyz[i * 3 + 2]);
    colors[i * 3] = c.r;
    colors[i * 3 + 1] = c.g;
    colors[i * 3 + 2] = c.b;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  state.points = new THREE.Points(geo, pointMaterial);
  state.points.visible = state.showPoints;
  cloudGroup.add(state.points);
}

function makeLabel(text, color) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const pad = 8;
  ctx.font = "600 26px Segoe UI, Microsoft YaHei, sans-serif";
  const w = Math.ceil(ctx.measureText(text).width) + pad * 2;
  canvas.width = w;
  canvas.height = 40;
  const ctx2 = canvas.getContext("2d");
  ctx2.font = "600 26px Segoe UI, Microsoft YaHei, sans-serif";
  ctx2.fillStyle = "rgba(8, 12, 18, 0.78)";
  ctx2.fillRect(0, 0, w, 40);
  ctx2.fillStyle = `#${color.toString(16).padStart(6, "0")}`;
  ctx2.textBaseline = "middle";
  ctx2.fillText(text, pad, 21);
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, transparent: true }));
  sprite.scale.set(w / 40 * 0.8, 0.8, 1);
  return sprite;
}

function buildBoxes(detections) {
  disposeGroup(boxGroup);
  state.boxes = [];
  const boxes = (detections?.boxes || []).filter((box) => !state.highOnly || box.score >= 0.3);
  for (const box of boxes) {
    const color = CLASS_COLOR[box.class] ?? 0x9fb3c8;
    const strong = box.score >= 0.3;
    const [l, w, h] = box.size;
    const geo = new THREE.BoxGeometry(l, h, w);
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: strong ? 0.95 : 0.28 })
    );
    edges.position.copy(toThree(box.center));
    edges.position.y += h / 2; // centre is bottom centre in KITTI
    edges.rotation.y = box.yaw;
    edges.userData.box = box;
    geo.dispose();
    boxGroup.add(edges);

    if (strong) {
      const label = makeLabel(`${box.class} ${box.score.toFixed(2)}`, color);
      label.position.copy(toThree(box.center));
      label.position.y += h + 0.55;
      boxGroup.add(label);
    }
    state.boxes.push(edges);
  }
  boxGroup.visible = state.showBoxes;
  renderDetectionList();
}

function renderDetectionList() {
  const boxes = [...(state.meta.detections[state.stage]?.boxes || [])].sort((a, b) => b.score - a.score);
  ui.detList.innerHTML = boxes.length
    ? boxes
        .map(
          (b, i) => `<div class="det" data-i="${i}">
            <span class="dot" style="background:#${(CLASS_COLOR[b.class] ?? 0x9fb3c8).toString(16).padStart(6, "0")}"></span>
            <span class="cls">${b.class}</span>
            <span class="score">${b.score.toFixed(3)}</span>
          </div>`
        )
        .join("")
    : `<div class="det" style="color:#8fa3b8">该状态下没有高于阈值的检测框</div>`;
  for (const el of ui.detList.querySelectorAll(".det[data-i]")) {
    el.addEventListener("click", () => {
      const box = boxes[Number(el.dataset.i)];
      focusBox(box);
    });
  }
}

function focusBox(box) {
  const target = toThree(box.center);
  target.y += box.size[2] / 2;
  controls.target.copy(target);
  const dir = new THREE.Vector3(1, 0.55, 0.35).normalize();
  camera.position.copy(target).addScaledVector(dir, 16);
  controls.update();
}

function updateStats() {
  const counts = state.meta.point_counts[state.stage];
  const det = state.meta.detections[state.stage];
  const top = det.boxes?.[0];
  const drawn = state.highOnly ? det.boxes.filter((b) => b.score >= 0.3).length : det.boxes.length;
  ui.stats.innerHTML =
    `点云：<b>${counts.shown.toLocaleString()}</b> / ${counts.total.toLocaleString()} 点\n` +
    `检测框：<b>${drawn}</b> / ${det.count}（${state.highOnly ? "score≥0.3" : "全部"}）· ${STAGE_LABEL[state.stage]}\n` +
    `最高分：<b>${top ? `${top.class} ${top.score.toFixed(4)}` : "无"}</b>\n` +
    `预测：${state.meta.predictions.clean} → ${state.meta.predictions.adversarial} → ${state.meta.predictions.defended}`;
}

function updatePhoto() {
  if (!state.showImage) {
    ui.photo.style.display = "none";
    return;
  }
  ui.photo.style.display = "block";
  ui.photoImg.src = `/outputs/art_attack_defense_kitti_000000-000009/${state.sample}/${STAGE_FILE[state.stage]}`;
}

function setStage(stage, reload = true) {
  state.stage = stage;
  for (const b of ui.stages.querySelectorAll("button")) b.classList.toggle("on", b.dataset.stage === stage);
  if (reload && state.meta) loadStage(stage);
}

// ------------------------------------------------------------- interaction --
ui.sample.addEventListener("change", () => loadSample(ui.sample.value));
ui.stages.addEventListener("click", (e) => {
  const btn = e.target.closest("button");
  if (btn) setStage(btn.dataset.stage);
});
ui.showPoints.addEventListener("change", () => {
  state.showPoints = ui.showPoints.checked;
  if (state.points) state.points.visible = state.showPoints;
});
ui.showBoxes.addEventListener("change", () => {
  state.showBoxes = ui.showBoxes.checked;
  boxGroup.visible = state.showBoxes;
});
ui.highOnly.addEventListener("change", () => {
  state.highOnly = ui.highOnly.checked;
  if (state.meta) buildBoxes(state.meta.detections[state.stage]);
  updateStats();
});
ui.showImage.addEventListener("change", () => {
  state.showImage = ui.showImage.checked;
  updatePhoto();
});
ui.reset.addEventListener("click", () => resetView());

ui.mode.addEventListener("click", () => {
  state.mode = state.mode === "orbit" ? "fly" : "orbit";
  controls.enabled = state.mode === "orbit";
  ui.mode.textContent = state.mode === "orbit" ? "轨道模式" : "飞行模式";
  ui.modeName.textContent =
    state.mode === "orbit"
      ? "轨道：左键旋转 · 滚轮缩放 · 右键平移"
      : "飞行：拖动转向 · WASD 移动 · Q/E 升降 · Shift 加速";
});

function resetView() {
  const target = new THREE.Vector3(25, -0.5, 0);
  controls.target.copy(target);
  camera.position.set(-16, 17, 13);
  camera.lookAt(target);
  controls.update();
}

// fly mode: mouse look + WASD
const keys = new Set();
const euler = new THREE.Euler(0, 0, 0, "YXZ");
let dragging = false;
let lastX = 0;
let lastY = 0;

renderer.domElement.addEventListener("pointerdown", (e) => {
  if (state.mode !== "fly" || e.button !== 0) return;
  dragging = true;
  lastX = e.clientX;
  lastY = e.clientY;
  renderer.domElement.setPointerCapture(e.pointerId);
});
renderer.domElement.addEventListener("pointerup", () => (dragging = false));
renderer.domElement.addEventListener("pointermove", (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX;
  const dy = e.clientY - lastY;
  lastX = e.clientX;
  lastY = e.clientY;
  euler.setFromQuaternion(camera.quaternion);
  euler.y -= dx * 0.0026;
  euler.x -= dy * 0.0026;
  euler.x = THREE.MathUtils.clamp(euler.x, -Math.PI / 2 + 0.02, Math.PI / 2 - 0.02);
  camera.quaternion.setFromEuler(euler);
});

window.addEventListener("keydown", (e) => {
  const key = e.key.toLowerCase();
  if (key === "shift") keys.add("shift");
  if (["w", "a", "s", "d", "q", "e"].includes(key)) {
    keys.add(key);
    e.preventDefault();
  }
});
window.addEventListener("keyup", (e) => keys.delete(e.key.toLowerCase()));

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.1);
  if (state.mode === "fly" && keys.size) {
    const speed = (keys.has("shift") ? 42 : 14) * dt;
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
    if (keys.has("w")) camera.position.addScaledVector(forward, speed);
    if (keys.has("s")) camera.position.addScaledVector(forward, -speed);
    if (keys.has("d")) camera.position.addScaledVector(right, speed);
    if (keys.has("a")) camera.position.addScaledVector(right, -speed);
    if (keys.has("e")) camera.position.y += speed;
    if (keys.has("q")) camera.position.y -= speed;
  }
  if (state.mode === "orbit") controls.update();
  renderer.render(scene, camera);
}

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

(async function main() {
  try {
    await loadIndex();
    await loadSample(state.sample);
    setStage(state.stage, false);
    animate();
  } catch (err) {
    ui.stats.textContent = `加载失败：${err.message}`;
    console.error(err);
  }
})();
