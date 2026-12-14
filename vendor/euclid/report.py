"""What Euclid did, as one page: index.html in the session folder, written again after every step, so you can open
it while Euclid works (refresh to see more) and keep it afterwards. It needs nothing next to it: the code, the
pictures and the models are inside it.

The page: on the left, every step in order (what it wrote and why, each render and its measurements, each check,
what it said); on the right, the model you picked, in 3D (drag to turn it, scroll to zoom), with its pictures.
The 3D view uses three.js from jsDelivr; without the internet, the steps, code and pictures still show.
"""
import base64
import html
import json
import os

from . import stl

KEEP_MODELS = 8          # the most 3D models put in the page (the newest ones)


def _b64(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode()


def build(root):
    """index.html for the session in `root`. Returns its path."""
    with open(os.path.join(root, 'record.json'), encoding='utf-8') as f:
        rec = json.load(f)
    steps = rec.get('steps', [])
    models = [s for s in steps if s['kind'] == 'render' and s.get('out')][-KEEP_MODELS:]
    data = {'task': rec.get('task', ''), 'result': rec.get('result'), 'steps': [], 'models': {}, 'images': {}, 'code': {}}
    for s in steps:
        d = {k: v for k, v in s.items() if k not in ('measure',)}
        if s.get('measure'):
            d['measure'] = s['measure']
            d['said'] = stl.describe(s['measure'])
        data['steps'].append(d)
        if s['kind'] == 'write' and s.get('kept') and os.path.exists(os.path.join(root, s['kept'])):
            with open(os.path.join(root, s['kept']), encoding='utf-8') as f:
                data['code'][str(s['n'])] = f.read()
        for img in s.get('images') or []:
            p = os.path.join(root, img)
            if os.path.exists(p) and os.path.getsize(p) < 3_000_000:
                data['images'][img] = 'data:image/png;base64,' + _b64(p)
    for s in models:
        p = os.path.join(root, s['out'])
        if os.path.exists(p) and os.path.getsize(p) < 40_000_000:
            with open(p, 'rb') as f:
                tris = stl.parse(f.read())
            if len(tris) <= 400_000:
                data['models'][str(s['n'])] = base64.b64encode(stl.to_binary(tris)).decode()
    page = PAGE.replace('{{title}}', html.escape((rec.get('task') or 'Euclid')[:80])).replace(
        '{{data}}', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
    out = os.path.join(root, 'index.html')
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(page)
    os.replace(tmp, out)
    return out


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Euclid · {{title}}</title>
<style>
  :root { --paper: #f4f2ec; --ink: #16181a; --ink-2: #4c5157; --ink-3: #8a8f95; --line: #dcd8ce; --teal: #169c8f; --teal-ink: #0d6e65;
    --ok: #2f8f4e; --bad: #c2412d; --code: #1c1f22; --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --sans: "Atkinson Hyperlegible", system-ui, -apple-system, "Segoe UI", sans-serif; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--paper); color: var(--ink); font: 15px/1.55 var(--sans); }
  header { display: flex; align-items: baseline; gap: 16px; padding: 18px 28px 14px; border-bottom: 1px solid var(--line); }
  header b { font: 700 20px/1 var(--mono); letter-spacing: -.02em; color: var(--teal-ink); }
  header h1 { font: 600 17px/1.3 var(--sans); margin: 0; color: var(--ink); }
  header .res { margin-left: auto; font-size: 13px; color: var(--ink-2); white-space: nowrap; }
  header .res i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; background: var(--ink-3); }
  header .res.pass i { background: var(--ok); } header .res.fail i { background: var(--bad); }
  main { display: grid; grid-template-columns: minmax(340px, 44%) 1fr; height: calc(100vh - 58px); }
  #steps { overflow: auto; padding: 18px 22px 60px 28px; border-right: 1px solid var(--line); }
  ol { list-style: none; margin: 0; padding: 0; position: relative; }
  ol::before { content: ""; position: absolute; left: 11px; top: 6px; bottom: 6px; width: 1px; background: var(--line); }
  li { position: relative; padding: 0 0 16px 34px; }
  li .dot { position: absolute; left: 4px; top: 5px; width: 15px; height: 15px; border-radius: 50%; background: var(--paper); box-shadow: inset 0 0 0 1.5px var(--ink-3); }
  li.write .dot { box-shadow: inset 0 0 0 1.5px var(--teal); }
  li.render .dot, li.picture .dot { background: var(--teal); box-shadow: none; }
  li.check.pass .dot { background: var(--ok); box-shadow: none; } li.check.fail .dot, li.problem .dot { background: var(--bad); box-shadow: none; }
  li.finish .dot { background: var(--ink); box-shadow: none; }
  li .what { font-weight: 700; } li .when { color: var(--ink-3); font-size: 12px; margin-left: 6px; font-family: var(--mono); }
  li p { margin: 2px 0 0; color: var(--ink-2); }
  li.say p, li.ask p { color: var(--ink); white-space: pre-wrap; }
  li.think p { color: var(--ink-3); font-size: 13.5px; white-space: pre-wrap; max-height: 9em; overflow: auto; }
  li button.pick { all: unset; cursor: pointer; color: var(--teal-ink); font-weight: 700; font-size: 13px; margin-top: 4px; display: inline-block; }
  li button.pick:hover { text-decoration: underline; } li.on .what { color: var(--teal-ink); }
  li button:focus-visible, details summary:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
  details { margin-top: 6px; } details summary { cursor: pointer; color: var(--ink-2); font-size: 13px; }
  pre { margin: 6px 0 0; background: var(--code); color: #e7e9ea; padding: 12px 14px; border-radius: 10px; font: 12.5px/1.5 var(--mono); overflow: auto; max-height: 360px; }
  .checks { margin: 4px 0 0; padding: 0; list-style: none; } .checks li { padding: 0; font-size: 13.5px; color: var(--ink-2); }
  .checks li::before { content: none; } .checks .y { color: var(--ok); font-weight: 700; } .checks .n { color: var(--bad); font-weight: 700; }
  #view { position: relative; display: grid; grid-template-rows: 1fr auto; min-width: 0; }
  #three { position: relative; min-height: 0; background: radial-gradient(120% 90% at 50% 20%, #ffffff, #e9e6dd); }
  #three canvas { display: block; width: 100%; height: 100%; }
  #three .hint { position: absolute; left: 16px; bottom: 12px; font-size: 12.5px; color: var(--ink-3); }
  #three .none { position: absolute; inset: 0; display: grid; place-items: center; color: var(--ink-3); padding: 30px; text-align: center; }
  #pics { display: flex; gap: 8px; padding: 10px 14px; overflow-x: auto; border-top: 1px solid var(--line); background: var(--paper); min-height: 0; }
  #pics img { height: 120px; border-radius: 8px; box-shadow: 0 0 0 1px var(--line); background: #fff; }
  #pics:empty { display: none; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; height: auto; } #steps { border-right: 0; } #view { height: 70vh; } }
</style>
<script type="importmap">{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}</script>
</head><body>
<header><b>euclid</b><h1 id="task"></h1><span class="res" id="res"><i></i><span></span></span></header>
<main><section id="steps" aria-label="What Euclid did, step by step"><ol id="list"></ol></section>
<section id="view" aria-label="The model"><div id="three"><div class="none" id="none">Nothing rendered yet.</div><span class="hint" id="hint" hidden>Drag to turn it · scroll to zoom</span></div><div id="pics"></div></section></main>
<script type="application/json" id="data">{{data}}</script>
<script>
  const D = JSON.parse(document.getElementById('data').textContent);
  const $ = (id) => document.getElementById(id);
  function el(tag, attrs, ...kids) { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs || {})) { if (k === 'text') e.textContent = v; else e.setAttribute(k, v); } for (const k of kids) if (k != null) e.append(k); return e; }
  $('task').textContent = D.task || 'Euclid';
  const r = D.result;
  $('res').className = 'res ' + (r ? (r.passed ? 'pass' : r.passed === false ? 'fail' : '') : '');
  $('res').lastChild.textContent = !r ? 'working…' : r.done ? (r.passed ? 'done: passed its check' : r.passed === false ? 'done: didn\'t pass its check' : 'done') : 'stopped before it finished';
  const WHAT = { ask: 'Asked', think: 'Thought', say: 'Said', write: 'Wrote', render: 'Rendered', picture: 'Drew', check: 'Checked', finish: 'Finished', problem: 'Problem' };
  window.EUCLID_SHOW = null;
  const list = $('list');
  let lastModel = null;
  for (const s of D.steps) {
    const li = el('li', { class: s.kind + (s.kind === 'check' ? (s.passed ? ' pass' : ' fail') : '') }, el('span', { class: 'dot' }),
      el('span', { class: 'what', text: WHAT[s.kind] || s.kind }), el('span', { class: 'when', text: s.at + ' s' }));
    if (s.kind === 'ask' || s.kind === 'say' || s.kind === 'think') li.append(el('p', { text: s.text }));
    if (s.kind === 'write') {
      li.append(el('p', { text: s.file + ', version ' + s.version + ' (' + s.lines + ' lines)' + (s.why ? ': ' + s.why : '') }));
      if (D.code[s.n] != null) li.append(el('details', {}, el('summary', { text: 'The code' }), el('pre', { text: D.code[s.n] })));
    }
    if (s.kind === 'render') {
      li.append(el('p', { text: s.ok ? s.file + ' v' + s.version + ': ' + s.said : 'It didn\'t render: ' + (s.errors || []).join(' ') }));
      if (D.models[s.n]) { const b = el('button', { class: 'pick', type: 'button', text: 'Show this one in 3D' }); b.onclick = () => window.EUCLID_SHOW && window.EUCLID_SHOW(s.n, li); li.append(b); lastModel = [s.n, li]; }
    }
    if (s.kind === 'picture') li.append(el('p', { text: (s.images || []).length ? 'Pictures from ' + s.views.join(', ') : 'No picture: ' + (s.errors || []).join(' ') }));
    if (s.kind === 'check') li.append(el('ul', { class: 'checks' }, ...s.results.map(([w, ok, why]) => el('li', {}, el('span', { class: ok ? 'y' : 'n', text: ok ? '✓ ' : '✗ ' }), w + ': ' + why))));
    if (s.kind === 'finish') li.append(el('p', { text: s.file + ' (version ' + s.version + '). ' + s.summary }));
    if (s.kind === 'problem') li.append(el('p', { text: s.said }));
    list.append(li);
  }
  for (const [src, url] of Object.entries(D.images)) $('pics').append(el('img', { src: url, alt: 'A picture of ' + src.split('/').pop() }));
  window.EUCLID_LAST = lastModel;
  if (Object.keys(D.models).length) $('none').textContent = 'Loading the 3D view (it needs the internet, for three.js). The steps and pictures are all here.';
</script>
<script type="module">
  import * as THREE from 'three';
  import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
  const D = JSON.parse(document.getElementById('data').textContent);
  const box = document.getElementById('three');
  if (Object.keys(D.models).length) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    box.prepend(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 10000);
    scene.add(new THREE.HemisphereLight(0xffffff, 0xcfc8b8, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(1, 1.6, 1.2); scene.add(sun);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    const grid = new THREE.GridHelper(200, 20, 0xb9b2a3, 0xd8d2c4); scene.add(grid);
    let mesh = null;
    function geometry(b64) {
      const bin = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)), dv = new DataView(bin.buffer), n = dv.getUint32(80, true);
      const pos = new Float32Array(n * 9);
      for (let i = 0; i < n; i++) for (let k = 0; k < 9; k++) pos[i * 9 + k] = dv.getFloat32(84 + i * 50 + 12 + k * 4, true);
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.rotateX(-Math.PI / 2);                 // (OpenSCAD's z is up; three.js's y is)
      g.computeVertexNormals();
      return g;
    }
    function show(n, li) {
      if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
      const g = geometry(D.models[n]);
      g.computeBoundingBox();
      const bb = g.boundingBox, size = bb.getSize(new THREE.Vector3()), mid = bb.getCenter(new THREE.Vector3());
      mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: 0x1fa596, roughness: 0.55, metalness: 0.05 }));
      scene.add(mesh);
      const r = Math.max(size.x, size.y, size.z) || 10;
      grid.scale.setScalar(Math.max(0.2, r / 100)); grid.position.y = bb.min.y;
      controls.target.copy(mid);
      camera.position.set(mid.x + r * 1.6, mid.y + r * 1.2, mid.z + r * 1.9);
      camera.near = r / 100; camera.far = r * 100; camera.updateProjectionMatrix();
      document.querySelectorAll('#list > li.on').forEach((x) => x.classList.remove('on'));
      if (li) li.classList.add('on');
    }
    function size() { const w = box.clientWidth, h = box.clientHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(1, h); camera.updateProjectionMatrix(); }
    new ResizeObserver(size).observe(box); size();
    renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
    window.EUCLID_SHOW = show;
    document.getElementById('none').hidden = true;
    document.getElementById('hint').hidden = false;
    if (window.EUCLID_LAST) show(...window.EUCLID_LAST);
  }
</script>
</body></html>
'''
