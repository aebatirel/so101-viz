#!/usr/bin/env python3
"""Build the SO-101 mesh viewer HTML with pick-and-place physics.

Reads:
    so101_viz/arm_mesh_indexed.json  (from prepare_indexed_mesh.py)
    so101_viz/pick_place_data.json   (from gen_pick_place.py)
    output/so101/trajectory_{easy,medium,hard}.npz

Writes:
    output/so101/so101_mesh_viewer.html  (~9 MB)

Usage:
    python3 build_viewer.py
"""
import json
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(SCRIPT_DIR)

# Load indexed mesh+transform data
with open(os.path.join(SCRIPT_DIR, 'arm_mesh_indexed.json')) as f:
    arm_data = json.load(f)

# Load pick-and-place data
with open(os.path.join(SCRIPT_DIR, 'pick_place_data.json')) as f:
    pp = json.load(f)

# Inject pick_place transforms and tcp into arm_data
arm_data['transforms']['pick_place'] = pp['transforms']
arm_data['tcp']['pick_place'] = pp['tcp']

arm_json = json.dumps(arm_data, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e')

# Load trajectory data for easy/medium/hard
traj_data = {}
for sc in ['easy', 'medium', 'hard']:
    d = np.load(os.path.join(PROJ, f'output/so101/trajectory_{sc}.npz'))
    Q = d['Q_d']
    T = d['T_real']
    idx = np.linspace(0, len(Q)-1, 101, dtype=int)
    traj_data[sc] = {
        'Q': np.round(Q[idx], 4).tolist(),
        'T': np.round(T[idx], 3).tolist(),
        'obs_centers': np.round(d['obs_centers'], 4).tolist(),
        'obs_radii': np.round(d['obs_radii'], 4).tolist(),
        'start': np.round(d['start'], 4).tolist(),
        'goal': np.round(d['goal'], 4).tolist(),
    }

# Add pick_place to traj_data with its physics
traj_data['pick_place'] = {
    'Q': pp['Q'],
    'T': pp['T'],
    'obs_centers': pp['obs_centers'],
    'obs_radii': pp['obs_radii'],
    'start': pp['start'],
    'goal': pp['goal'],
    'jaw': pp['jaw'],
    'obj_pos': pp['obj_pos'],
    'grasped': pp['grasped'],
    'grip_force': pp['grip_force'],
    'joint_torques': pp['joint_torques'],
    'payload_torques': pp['payload_torques'],
    'torque_margins': pp['torque_margins'],
    'obj_start': pp['obj_start'],
    'obj_place': pp['obj_place'],
    'obj_mass': pp['obj_mass'],
    'obj_size': pp['obj_size'],
}

traj_json = json.dumps(traj_data, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e')

HTML = f'''<!doctype html>
<html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SO-101 Pick &amp; Place</title>
<style>
:root {{
  --bg: #0a0e17; --fg: #d6dce8; --accent: #3b82f6;
  --surface: #141b2a; --surface-alt: #1c2538; --border: #263046;
  --muted: #6b7a94; --green: #22c55e; --red: #ef4444; --yellow: #eab308;
}}
@media (prefers-color-scheme: light) {{ :root:not([data-theme="dark"]) {{
  --bg: #f0f2f5; --fg: #1a2233; --accent: #2563eb;
  --surface: #fff; --surface-alt: #f5f7fa; --border: #d4dae4; --muted: #6b7a94;
  --green: #16a34a; --red: #dc2626; --yellow: #ca8a04;
}} }}
:root[data-theme="light"] {{
  --bg: #f0f2f5; --fg: #1a2233; --accent: #2563eb;
  --surface: #fff; --surface-alt: #f5f7fa; --border: #d4dae4; --muted: #6b7a94;
  --green: #16a34a; --red: #dc2626; --yellow: #ca8a04;
}}
:root[data-theme="dark"] {{
  --bg: #0a0e17; --fg: #d6dce8; --accent: #3b82f6;
  --surface: #141b2a; --surface-alt: #1c2538; --border: #263046; --muted: #6b7a94;
  --green: #22c55e; --red: #ef4444; --yellow: #eab308;
}}
*,*::before,*::after {{ box-sizing: border-box; }}
html, body {{ height: 100%; overflow: hidden; }}
body {{ background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; margin: 0; }}
#wrap {{ position: absolute; inset: 0; }}
canvas {{ display: block; width: 100%; height: 100%; }}

.controls {{
  position: absolute; bottom: 0; left: 0; right: 0;
  background: color-mix(in srgb, var(--surface) 92%, transparent);
  backdrop-filter: blur(12px);
  border-top: 1px solid var(--border);
  padding: 12px 16px calc(12px + env(safe-area-inset-bottom, 0px));
  display: flex; flex-direction: column; gap: 8px;
}}
.tabs {{ display: flex; gap: 4px; flex-wrap: wrap; }}
.tab {{
  padding: 6px 14px; border-radius: 6px; border: 1px solid var(--border);
  background: var(--surface-alt); color: var(--muted); cursor: pointer;
  font: 600 13px/1 system-ui; transition: all 0.15s;
}}
.tab:hover {{ border-color: var(--accent); color: var(--fg); }}
.tab.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
.tab.pick {{ border-color: var(--green); }}
.tab.pick.active {{ background: var(--green); border-color: var(--green); }}

.playback {{ display: flex; align-items: center; gap: 10px; }}
.play-btn {{
  width: 36px; height: 36px; border-radius: 50%; border: none;
  background: var(--accent); color: #fff; cursor: pointer; font-size: 16px;
  display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}}
input[type=range] {{
  flex: 1; height: 6px; -webkit-appearance: none; appearance: none;
  background: var(--border); border-radius: 3px; outline: none;
}}
input[type=range]::-webkit-slider-thumb {{
  -webkit-appearance: none; width: 16px; height: 16px; border-radius: 50%;
  background: var(--accent); cursor: pointer;
}}
.time-label {{ font-variant-numeric: tabular-nums; font-size: 13px; color: var(--muted); min-width: 72px; text-align: right; }}
.speed-btn {{
  padding: 4px 8px; border-radius: 4px; border: 1px solid var(--border);
  background: var(--surface-alt); color: var(--muted); cursor: pointer;
  font: 600 11px/1 system-ui; min-width: 32px; text-align: center;
}}
.speed-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}

.info-bar {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }}
.info-bar .val {{ color: var(--fg); font-weight: 600; }}

.legend {{
  position: absolute; top: 12px; right: 16px;
  background: color-mix(in srgb, var(--surface) 88%, transparent);
  backdrop-filter: blur(8px);
  border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 14px; font-size: 12px; display: flex; flex-direction: column; gap: 4px;
}}
.legend-row {{ display: flex; align-items: center; gap: 8px; }}
.legend-swatch {{ width: 14px; height: 4px; border-radius: 2px; }}

#physics-panel {{
  position: absolute; top: 12px; left: 16px;
  background: color-mix(in srgb, var(--surface) 92%, transparent);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border); border-radius: 10px;
  padding: 14px 16px; width: 260px;
  font-size: 12px; display: none; flex-direction: column; gap: 10px;
}}
#physics-panel.visible {{ display: flex; }}
.phys-title {{ font-weight: 700; font-size: 13px; margin-bottom: 2px; }}
.phys-row {{ display: flex; align-items: center; gap: 8px; }}
.phys-label {{ width: 60px; color: var(--muted); flex-shrink: 0; }}
.phys-bar-bg {{
  flex: 1; height: 10px; background: var(--surface-alt);
  border-radius: 5px; overflow: hidden; border: 1px solid var(--border);
}}
.phys-bar {{ height: 100%; border-radius: 5px; transition: width 0.1s, background 0.1s; }}
.phys-val {{ width: 48px; text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }}
.grip-status {{
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 10px; border-radius: 12px; font-weight: 600; font-size: 11px;
}}
.grip-status.open {{ background: color-mix(in srgb, var(--muted) 20%, transparent); color: var(--muted); }}
.grip-status.grasped {{ background: color-mix(in srgb, var(--green) 20%, transparent); color: var(--green); }}
.phys-section {{ border-top: 1px solid var(--border); padding-top: 8px; }}
</style>
</head><body>
<div id="wrap"></div>

<div class="legend" id="legend">
  <div style="font-weight:600;margin-bottom:2px;">SO-101 Mesh</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#506880"></div>Base</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#5a8aaa"></div>Shoulder</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#5a9d6a"></div>Upper arm</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#c9883c"></div>Forearm</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#9070b0"></div>Wrist</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#808080"></div>Gripper</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#c06030"></div>Jaw</div>
  <div class="legend-row" style="margin-top:4px;"><div class="legend-swatch" style="background:#ef4444;border-radius:50%;width:8px;height:8px"></div>Obstacle</div>
  <div class="legend-row"><div class="legend-swatch" style="background:#3b82f6;height:2px;"></div>TCP trail</div>
</div>

<div id="physics-panel">
  <div class="phys-title">Physics Feedback</div>
  <div id="grip-row" class="phys-row">
    <span class="phys-label">Gripper</span>
    <span class="grip-status open" id="grip-status">OPEN</span>
    <span class="phys-val" id="grip-force-val">0 N</span>
  </div>
  <div class="phys-row">
    <span class="phys-label">Grip F</span>
    <div class="phys-bar-bg"><div class="phys-bar" id="grip-bar" style="width:0;background:var(--green)"></div></div>
    <span class="phys-val" id="grip-pct">0%</span>
  </div>
  <div class="phys-section">
    <div style="font-weight:600;margin-bottom:6px;">Joint Torques (Nm)</div>
    <div class="phys-row"><span class="phys-label">Pan</span>
      <div class="phys-bar-bg"><div class="phys-bar" id="tau0" style="width:0;background:var(--accent)"></div></div>
      <span class="phys-val" id="tau0v">0</span></div>
    <div class="phys-row"><span class="phys-label">Lift</span>
      <div class="phys-bar-bg"><div class="phys-bar" id="tau1" style="width:0;background:var(--accent)"></div></div>
      <span class="phys-val" id="tau1v">0</span></div>
    <div class="phys-row"><span class="phys-label">Elbow</span>
      <div class="phys-bar-bg"><div class="phys-bar" id="tau2" style="width:0;background:var(--accent)"></div></div>
      <span class="phys-val" id="tau2v">0</span></div>
    <div class="phys-row"><span class="phys-label">Wrist</span>
      <div class="phys-bar-bg"><div class="phys-bar" id="tau3" style="width:0;background:var(--accent)"></div></div>
      <span class="phys-val" id="tau3v">0</span></div>
  </div>
  <div class="phys-section">
    <div style="font-weight:600;margin-bottom:6px;">Payload</div>
    <div class="phys-row"><span class="phys-label">Mass</span>
      <span class="phys-val" id="obj-mass" style="width:auto;">50 g</span></div>
    <div class="phys-row"><span class="phys-label">Status</span>
      <span class="phys-val" id="obj-status" style="width:auto;color:var(--muted)">On table</span></div>
  </div>
</div>

<div class="controls">
  <div class="tabs" id="tabs"></div>
  <div class="playback">
    <button class="play-btn" id="play-btn">&#9654;</button>
    <input type="range" id="slider" min="0" max="100" value="0">
    <div class="time-label" id="time-label">0.00 / 0.00s</div>
    <button class="speed-btn" data-speed="0.25">0.25x</button>
    <button class="speed-btn active" data-speed="1">1x</button>
    <button class="speed-btn" data-speed="2">2x</button>
  </div>
  <div class="info-bar" id="info-bar"></div>
</div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const ARM_DATA = {arm_json};
const TRAJ = {traj_json};
const SCENARIOS = ['easy','medium','hard','pick_place'];
const LINK_NAMES = ['base_link','shoulder_link','upper_arm_link','lower_arm_link','wrist_link','gripper_link','jaw_link'];
const LINK_COLORS = {{
  base_link: 0x506880,
  shoulder_link: 0x5a8aaa,
  upper_arm_link: 0x5a9d6a,
  lower_arm_link: 0xc9883c,
  wrist_link: 0x9070b0,
  gripper_link: 0x808080,
  jaw_link: 0xc06030,
}};
const TAU_MAX = 1.3;
const S = 1000;

let current = 'pick_place', frame = 0, playing = false, speed = 1, lastTime = 0;

const wrap = document.getElementById('wrap');
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, wrap.clientWidth / wrap.clientHeight, 0.1, 5000);

const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setClearColor(0x000000, 0);
wrap.appendChild(renderer.domElement);

scene.add(new THREE.AmbientLight(0xffffff, 0.6));
[{{ pos: [300,400,200], color: 0xffffff, int: 0.9 }},
 {{ pos: [-200,100,-100], color: 0x8899cc, int: 0.4 }},
 {{ pos: [0,-100,300], color: 0xccaa88, int: 0.3 }}].forEach(l => {{
  const dl = new THREE.DirectionalLight(l.color, l.int);
  dl.position.set(...l.pos); scene.add(dl);
}});

const grid = new THREE.GridHelper(600, 30, 0x334466, 0x1a2744);
scene.add(grid);
const gnd = new THREE.Mesh(
  new THREE.PlaneGeometry(600, 600),
  new THREE.MeshStandardMaterial({{ color: 0x0d1420, transparent: true, opacity: 0.6 }})
);
gnd.rotation.x = -Math.PI / 2; gnd.position.y = -0.5;
scene.add(gnd);

const linkGroups = {{}};
LINK_NAMES.forEach(name => {{
  const group = new THREE.Group();
  group.matrixAutoUpdate = false;
  const meshData = ARM_DATA.meshes[name];
  if (meshData) {{
    const mat = new THREE.MeshStandardMaterial({{
      color: LINK_COLORS[name], metalness: 0.15, roughness: 0.6,
      side: THREE.DoubleSide, flatShading: true,
    }});
    const positions = new Float32Array(meshData.positions);
    const indices = new Uint32Array(meshData.indices);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.computeVertexNormals();
    group.add(new THREE.Mesh(geo, mat));
  }}
  scene.add(group);
  linkGroups[name] = group;
}});

const obsGroup = new THREE.Group();
scene.add(obsGroup);
const obsMat = new THREE.MeshStandardMaterial({{ color: 0xef4444, transparent: true, opacity: 0.4 }});

const objSize = (TRAJ.pick_place.obj_size || 0.025) * S;
const objGeo = new THREE.BoxGeometry(objSize, objSize, objSize);
const objMatNorm = new THREE.MeshStandardMaterial({{ color: 0xf59e0b, metalness: 0.2, roughness: 0.5 }});
const objMatGrasp = new THREE.MeshStandardMaterial({{ color: 0x22c55e, metalness: 0.2, roughness: 0.5 }});
const objMesh = new THREE.Mesh(objGeo, objMatNorm);
scene.add(objMesh);

const placeRing = new THREE.Mesh(
  new THREE.RingGeometry(objSize*0.6, objSize*0.8, 24),
  new THREE.MeshBasicMaterial({{ color: 0x3b82f6, side: THREE.DoubleSide, transparent: true, opacity: 0.5 }})
);
placeRing.rotation.x = -Math.PI / 2;
scene.add(placeRing);

let trailLine = null;

const mkrMat = c => new THREE.MeshStandardMaterial({{ color: c, emissive: c, emissiveIntensity: 0.3 }});
const startMkr = new THREE.Mesh(new THREE.SphereGeometry(5, 16, 12), mkrMat(0x22c55e));
const goalMkr = new THREE.Mesh(new THREE.SphereGeometry(5, 16, 12), mkrMat(0xef4444));
scene.add(startMkr); scene.add(goalMkr);

const tcpMkr = new THREE.Mesh(
  new THREE.SphereGeometry(4, 12, 8),
  new THREE.MeshStandardMaterial({{ color: 0x22c55e, emissive: 0x22c55e, emissiveIntensity: 0.5 }})
);
scene.add(tcpMkr);

function setLinkTransforms(frameIdx) {{
  const tf = ARM_DATA.transforms[current][frameIdx];
  LINK_NAMES.forEach(name => {{
    if (!tf[name]) return;
    const m = new THREE.Matrix4();
    m.fromArray(tf[name]);
    linkGroups[name].matrix.copy(m);
    linkGroups[name].matrixWorldNeedsUpdate = true;
  }});
}}

function getTCP(frameIdx) {{
  return ARM_DATA.tcp[current][frameIdx];
}}

const isPP = () => current === 'pick_place';

function updatePhysics(frameIdx) {{
  const panel = document.getElementById('physics-panel');
  if (!isPP()) {{ panel.classList.remove('visible'); return; }}
  panel.classList.add('visible');

  const sc = TRAJ.pick_place;
  const grasped = sc.grasped[frameIdx];
  const gripF = sc.grip_force[frameIdx];
  const tau = sc.joint_torques[frameIdx];
  const payTau = sc.payload_torques[frameIdx];

  const gs = document.getElementById('grip-status');
  gs.textContent = grasped ? 'GRASPED' : 'OPEN';
  gs.className = 'grip-status ' + (grasped ? 'grasped' : 'open');
  document.getElementById('grip-force-val').textContent = gripF.toFixed(1) + ' N';
  document.getElementById('grip-bar').style.width = Math.min(100, gripF / 65 * 100) + '%';
  document.getElementById('grip-bar').style.background = grasped ? 'var(--green)' : 'var(--muted)';
  document.getElementById('grip-pct').textContent = Math.round(gripF / 65 * 100) + '%';

  for (let j = 0; j < 4; j++) {{
    const total = Math.abs(tau[j]) + Math.abs(payTau[j]);
    const pct = Math.min(100, total / TAU_MAX * 100);
    const bar = document.getElementById('tau' + j);
    bar.style.width = pct + '%';
    bar.style.background = pct > 80 ? 'var(--red)' : pct > 50 ? 'var(--yellow)' : 'var(--accent)';
    document.getElementById('tau' + j + 'v').textContent = total.toFixed(2);
    if (grasped && Math.abs(payTau[j]) > 0.001) {{
      const payPct = Math.abs(payTau[j]) / TAU_MAX * 100;
      bar.style.background = 'linear-gradient(90deg, var(--accent) ' + (pct - payPct) + '%, var(--green) ' + (pct - payPct) + '%)';
      if (pct > 80) bar.style.background = 'linear-gradient(90deg, var(--red) ' + (pct - payPct) + '%, var(--yellow) ' + (pct - payPct) + '%)';
    }}
  }}

  const obj = sc.obj_pos[frameIdx];
  const onTable = obj[2] <= sc.obj_size / 2 + 0.001;
  let status = 'On table';
  if (grasped) status = 'Held';
  else if (!onTable) status = 'Falling';
  document.getElementById('obj-status').textContent = status;
  document.getElementById('obj-status').style.color = grasped ? 'var(--green)' : 'var(--muted)';
  document.getElementById('obj-mass').textContent = (sc.obj_mass * 1000).toFixed(0) + ' g';
}}

function updateObject(frameIdx) {{
  if (!isPP()) {{ objMesh.visible = false; placeRing.visible = false; return; }}
  objMesh.visible = true; placeRing.visible = true;

  const sc = TRAJ.pick_place;
  const obj = sc.obj_pos[frameIdx];
  objMesh.position.set(obj[0]*S, obj[2]*S, obj[1]*S);
  objMesh.material = sc.grasped[frameIdx] ? objMatGrasp : objMatNorm;

  const pp = sc.obj_place;
  placeRing.position.set(pp[0]*S, 0.5, pp[1]*S);
}}

function loadScenario(name) {{
  current = name; frame = 0;
  const sc = TRAJ[name];

  while (obsGroup.children.length) obsGroup.remove(obsGroup.children[0]);
  sc.obs_centers.forEach((c, i) => {{
    const r = sc.obs_radii[i] * S;
    const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), obsMat);
    m.position.set(c[0]*S, c[2]*S, c[1]*S);
    obsGroup.add(m);
  }});

  if (sc.start && sc.start.length === 3) {{
    startMkr.position.set(sc.start[0]*S, sc.start[2]*S, sc.start[1]*S);
    goalMkr.position.set(sc.goal[0]*S, sc.goal[2]*S, sc.goal[1]*S);
    startMkr.visible = true; goalMkr.visible = true;
  }} else {{
    startMkr.visible = false; goalMkr.visible = false;
  }}

  if (trailLine) scene.remove(trailLine);
  const pts = [];
  for (let i = 0; i < sc.Q.length; i++) {{
    const tcp = getTCP(i);
    pts.push(new THREE.Vector3(tcp[0], tcp[1], tcp[2]));
  }}
  trailLine = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineBasicMaterial({{ color: 0x3b82f6, transparent: true, opacity: 0.5 }})
  );
  scene.add(trailLine);

  linkGroups['jaw_link'].visible = true;

  updateFrame();
  updateTabs();
}}

function updateFrame() {{
  setLinkTransforms(frame);
  const tcp = getTCP(frame);
  tcpMkr.position.set(tcp[0], tcp[1], tcp[2]);
  updateObject(frame);
  updatePhysics(frame);

  const sc = TRAJ[current];
  document.getElementById('slider').max = sc.Q.length - 1;
  document.getElementById('slider').value = frame;
  const t = sc.T[frame], tEnd = sc.T[sc.T.length-1];
  document.getElementById('time-label').textContent = t.toFixed(2) + ' / ' + tEnd.toFixed(1) + 's';
  const q = sc.Q[frame];
  const qD = q.map(v => (v*180/Math.PI).toFixed(1));
  const names = ['Pan','Lift','Elbow','Wrist'];
  let info = names.map((n,i) => '<span>'+n+': <span class="val">'+qD[i]+'&deg;</span></span>').join('') +
    '<span>Frame: <span class="val">'+frame+'/'+(sc.Q.length-1)+'</span></span>' +
    '<span>TCP: <span class="val">('+tcp[0].toFixed(0)+', '+tcp[1].toFixed(0)+', '+(tcp[2]||0).toFixed(0)+') mm</span></span>';
  if (isPP()) {{
    const jaw = sc.jaw[frame];
    info += '<span>Jaw: <span class="val">'+(jaw*180/Math.PI).toFixed(1)+'&deg;</span></span>';
    info += '<span>Grip: <span class="val">'+(sc.grasped[frame] ? 'Held' : 'Open')+'</span></span>';
  }}
  document.getElementById('info-bar').innerHTML = info;
}}

function updateTabs() {{
  const labels = {{ easy: 'Easy', medium: 'Medium', hard: 'Hard', pick_place: 'Pick & Place' }};
  document.getElementById('tabs').innerHTML = SCENARIOS.map(s => {{
    const cls = s === current ? 'tab active' : 'tab';
    const extra = s === 'pick_place' ? ' pick' : '';
    const obs = TRAJ[s].obs_radii.length;
    const label = labels[s] + (obs > 0 ? ' (' + obs + ' obs)' : '');
    return '<button class="' + cls + extra + '" onclick="loadScenario(\\'' + s + '\\')">' + label + '</button>';
  }}).join('');
}}

function animate(ts) {{
  if (!playing) return;
  if (!lastTime) lastTime = ts;
  const sc = TRAJ[current];
  const dt = (ts - lastTime) / 1000;
  lastTime = ts;
  const tPerFrame = (sc.T.length > 1 ? sc.T[1] - sc.T[0] : 0.17) || 0.065;
  frame = Math.min(sc.Q.length - 1, Math.round(frame + dt * speed / tPerFrame));
  if (frame >= sc.Q.length - 1) {{ frame = sc.Q.length - 1; playing = false; updatePlayBtn(); }}
  updateFrame();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}}

function updatePlayBtn() {{
  document.getElementById('play-btn').innerHTML = playing ? '&#9646;&#9646;' : '&#9654;';
}}

document.getElementById('play-btn').addEventListener('click', () => {{
  if (frame >= TRAJ[current].Q.length - 1) frame = 0;
  playing = !playing; lastTime = 0; updatePlayBtn();
  if (playing) requestAnimationFrame(animate);
}});
document.getElementById('slider').addEventListener('input', e => {{
  frame = parseInt(e.target.value); playing = false; updatePlayBtn(); updateFrame();
}});
document.querySelectorAll('.speed-btn').forEach(btn => {{
  btn.addEventListener('click', () => {{
    speed = parseFloat(btn.dataset.speed);
    document.querySelectorAll('.speed-btn').forEach(b => b.classList.toggle('active', b === btn));
  }});
}});

let isDrag = false, px = 0, py = 0;
let camTheta = -0.7, camPhi = 0.55, camDist = 550;
const camTarget = new THREE.Vector3(160, 100, 0);

function updateCam() {{
  camera.position.set(
    camTarget.x + camDist * Math.sin(camTheta) * Math.cos(camPhi),
    camTarget.y + camDist * Math.sin(camPhi),
    camTarget.z + camDist * Math.cos(camTheta) * Math.cos(camPhi)
  );
  camera.lookAt(camTarget);
}}

renderer.domElement.addEventListener('pointerdown', e => {{
  isDrag = true; px = e.clientX; py = e.clientY;
  renderer.domElement.setPointerCapture(e.pointerId);
}});
renderer.domElement.addEventListener('pointermove', e => {{
  if (!isDrag) return;
  camTheta -= (e.clientX - px) * 0.005;
  camPhi = Math.max(0.05, Math.min(Math.PI/2 - 0.05, camPhi + (e.clientY - py) * 0.005));
  px = e.clientX; py = e.clientY; updateCam();
}});
renderer.domElement.addEventListener('pointerup', () => isDrag = false);
renderer.domElement.addEventListener('wheel', e => {{
  camDist = Math.max(150, Math.min(1200, camDist + e.deltaY * 0.5));
  updateCam(); e.preventDefault();
}}, {{ passive: false }});

function renderLoop() {{
  if (!playing) renderer.render(scene, camera);
  requestAnimationFrame(renderLoop);
}}

window.addEventListener('resize', () => {{
  camera.aspect = wrap.clientWidth / wrap.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
}});

loadScenario('pick_place');
updateCam();
renderLoop();
</script>
</body></html>
'''

out_path = os.path.join(PROJ, 'output/so101/so101_mesh_viewer.html')
with open(out_path, 'w') as f:
    f.write(HTML)
print(f'Written {out_path} ({os.path.getsize(out_path)/1024:.0f} KB)')
