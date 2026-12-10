#!/usr/bin/env python3
"""Hyperion's training dashboard: watch every model learn from your phone or laptop, while the pod trains.

    python3 dashboard.py --line aegis --price 3.99          # on the pod, next to the studio (it doesn't stop anything)

It prints a private address with a secret in it: open that once and your browser remembers it (anyone without the
secret gets nothing). On RunPod, expose the port first: your pod > Edit Pod > "Expose HTTP Ports" > add 7860, then
open https://POD_ID-7860.proxy.runpod.net/?k=SECRET (the dashboard prints it for you if it can see the pod's id).

It shows each model's stage, its progress and how long is left, its numbers as they learn (loss, scores), the last
lines of its log, the GPU (how busy, memory, heat, power), and what the pod has cost so far. It only reads: it never
starts, stops or changes anything.
"""
import argparse
import glob
import hashlib
import hmac
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import lines  # noqa: E402
from common.cores import cores  # noqa: E402

JOBS = ['kepler', 'hermes', 'orion', 'phaethon', 'code']
COOKIE = 'hyperion_dash'


def gpus():
    if not shutil.which('nvidia-smi'):
        return []
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    got = []
    for ln in out.strip().splitlines():
        p = [x.strip() for x in ln.split(',')]
        if len(p) == 7:
            num = lambda x: float(x) if x.replace('.', '', 1).isdigit() else None   # noqa: E731
            got.append({'index': p[0], 'name': p[1], 'busy': num(p[2]), 'mem': num(p[3]), 'mem_total': num(p[4]), 'temp': num(p[5]), 'power': num(p[6])})
    return got


def tail(path, n=14):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 24000))
            text = f.read().decode('utf-8', 'replace')
    except OSError:
        return []
    return [ln[-220:] for ln in text.replace('\r', '\n').splitlines() if ln.strip()][-n:]


def snapshot(line, price):
    root = os.path.join(HERE, lines.out(line=line), 'status')
    logs = 'logs/' if line == 'primal' else 'logs/%s-' % line
    now = time.time()
    jobs = []
    for job in JOBS:
        try:
            with open(os.path.join(root, job + '.json'), encoding='utf-8') as f:
                s = json.load(f)
        except (OSError, ValueError):
            s = None
        if s is None:
            jobs.append({'job': job, 'name': lines.name(job, line), 'state': 'not started'})
            continue
        step, total, step0 = s.get('step') or 0, s.get('total'), s.get('step0') or 0
        left = None
        if total and s.get('stage_started') and step > step0 and s.get('state') == 'running':
            rate = (step - step0) / max(1.0, now - s['stage_started'])
            left = (total - step) / rate if rate > 0 else None
        alive = s.get('pid') and s.get('state') == 'running' and os.path.exists('/proc/%d' % s['pid']) if os.path.isdir('/proc') else True
        state = s.get('state') or '?'
        if state == 'running' and not alive and now - (s.get('updated') or 0) > 120:
            state = 'stopped'
        jobs.append({'job': job, 'name': lines.name(job, line), 'state': state, 'about': s.get('about'), 'stage': s.get('stage'),
                     'stages': s.get('stages') or [], 'done': s.get('done_stages') or [], 'step': step, 'total': total, 'unit': s.get('unit'),
                     'left': left, 'loss': s.get('loss'), 'note': s.get('note'), 'metric': s.get('metric'), 'summary': s.get('summary'),
                     'error': s.get('error'), 'history': {k: v[-80:] for k, v in (s.get('history') or {}).items()},
                     'started': s.get('started'), 'updated': s.get('updated'), 'log': tail(os.path.join(HERE, logs + job + '.log'))})
    starts = [j['started'] for j in jobs if j.get('started')]
    since = min(starts) if starts else None
    disk = shutil.disk_usage(HERE)
    try:                                                         # the spending guard's own count, if it's running
        with open(os.path.join(root, 'guard.json'), encoding='utf-8') as f:
            guard = json.load(f)
    except (OSError, ValueError):
        guard = None
    spent = guard['spent'] if guard and guard.get('spent') is not None else (round(price * (now - since) / 3600, 2) if since and price else None)
    return {'line': lines.LINES[line]['name'], 'now': now, 'since': since, 'price': price, 'spent': spent,
            'most': guard.get('most') if guard else None, 'guard': guard.get('note') if guard else None,
            'gpus': gpus(), 'load': os.getloadavg()[0] if hasattr(os, 'getloadavg') else None, 'cores': cores(),
            'disk_free_gb': round(disk.free / 1e9, 1), 'jobs': jobs}


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>Hyperion · training</title><style>
:root{--ink:#eef0ff;--soft:#9aa1c7;--line:rgba(255,255,255,.1);--mono:ui-monospace,"SF Mono",Menlo,monospace;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;min-height:100vh;color:var(--ink);font:15px/1.5 -apple-system,"Segoe UI",Inter,system-ui,sans-serif;
background:radial-gradient(900px 500px at 10% -10%,rgba(140,140,255,.22),transparent 60%),radial-gradient(800px 500px at 100% 0,rgba(242,112,154,.16),transparent 60%),
radial-gradient(900px 600px at 50% 120%,rgba(95,211,198,.16),transparent 60%),#0b0d18}
main{max-width:1200px;margin:0 auto;padding:22px 18px 60px}header{display:flex;flex-wrap:wrap;align-items:end;gap:10px 22px;justify-content:space-between}
h1{margin:0;font-size:1.7rem;letter-spacing:-.01em}h1 small{color:var(--soft);font-weight:600;font-size:1rem}
.chips{display:flex;flex-wrap:wrap;gap:8px}.chip{padding:7px 11px;border-radius:12px;background:rgba(255,255,255,.06);box-shadow:inset 0 0 0 1px var(--line);font-size:.88rem}
.chip b{font-family:var(--mono)}.gpus{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:16px 0}
.gpu{padding:12px 14px;border-radius:16px;background:rgba(255,255,255,.05);box-shadow:inset 0 0 0 1px var(--line)}
.gpu .n{font-size:.82rem;color:var(--soft)}.bar{height:8px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden;margin:6px 0 2px}
.bar i{display:block;height:100%;border-radius:inherit;transition:width .8s}.jobs{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.job{padding:16px 18px;border-radius:20px;background:linear-gradient(160deg,rgba(255,255,255,.07),rgba(255,255,255,.03));box-shadow:inset 0 0 0 1px var(--line);
-webkit-backdrop-filter:blur(14px);backdrop-filter:blur(14px)}.job h2{margin:0;font-size:1.25rem;display:flex;align-items:center;gap:10px}
.dot{width:10px;height:10px;border-radius:50%}.st{margin-left:auto;font-size:.78rem;font-weight:700;padding:4px 9px;border-radius:99px;background:rgba(255,255,255,.08)}
.about{color:var(--soft);font-size:.86rem;margin:4px 0 8px}.stages{display:flex;gap:4px;margin:8px 0}.stages span{flex:1;height:5px;border-radius:3px;background:rgba(255,255,255,.1)}
.row{display:flex;justify-content:space-between;gap:10px;font-size:.9rem}.row b{font-family:var(--mono)}.metric{margin-top:8px;font-size:1.4rem;font-weight:800}
.metric small{display:block;font-size:.78rem;color:var(--soft);font-weight:600}svg.spark{width:100%;height:56px;margin-top:6px}
pre{margin:10px 0 0;padding:10px;border-radius:12px;background:rgba(0,0,0,.35);font:500 .72rem/1.45 var(--mono);color:#c6cbe6;white-space:pre-wrap;max-height:180px;overflow:auto}
.err{color:#ff8a8a;font-weight:700}.ok{color:#8fe0a0}footer{margin-top:18px;color:var(--soft);font-size:.82rem}
</style></head><body><main><header><h1>Hyperion <small id="line"></small></h1><div class="chips" id="chips"></div></header>
<div class="gpus" id="gpus"></div><div class="jobs" id="jobs"></div><footer id="foot">Loading…</footer></main><script>
(function(){'use strict';
var COL={kepler:'#8c8cff',hermes:'#ffb36b',orion:'#5fd3c6',phaethon:'#f2709a',code:'#c3e88d'};
function $(i){return document.getElementById(i)}
function h(t,a){var e=document.createElement(t);for(var k in(a||{})){if(k==='text')e.textContent=a[k];else e.setAttribute(k,a[k])}
for(var i=2;i<arguments.length;i++)if(arguments[i]!=null)e.appendChild(typeof arguments[i]==='string'?document.createTextNode(arguments[i]):arguments[i]);return e}
function dur(s){if(s==null)return '–';s=Math.max(0,Math.round(s));var d=Math.floor(s/86400),hh=Math.floor(s%86400/3600),m=Math.floor(s%3600/60);
return d?d+'d '+hh+'h':hh?hh+'h '+m+'m':m+'m '+(s%60)+'s'}
function num(x){return x==null?'–':Math.abs(x)>=100?x.toFixed(0):Math.abs(x)>=1?x.toFixed(2):x.toPrecision(3)}
function spark(vals,color){var NS='http://www.w3.org/2000/svg',s=document.createElementNS(NS,'svg');s.setAttribute('class','spark');s.setAttribute('viewBox','0 0 300 56');
s.setAttribute('preserveAspectRatio','none');if(!vals||vals.length<2)return s;var lo=Math.min.apply(null,vals),hi=Math.max.apply(null,vals),r=hi-lo||1;
var pts=vals.map(function(v,i){return(i*300/(vals.length-1)).toFixed(1)+','+(52-(v-lo)/r*48).toFixed(1)}).join(' ');
var p=document.createElementNS(NS,'polyline');p.setAttribute('points',pts);p.setAttribute('fill','none');p.setAttribute('stroke',color);p.setAttribute('stroke-width','2.2');
p.setAttribute('vector-effect','non-scaling-stroke');s.appendChild(p);return s}
function draw(d){$('line').textContent='· '+d.line+' line';var c=$('chips');c.textContent='';
if(d.since)c.appendChild(h('span',{class:'chip'},'running ',h('b',{text:dur(d.now-d.since)})));
if(d.spent!=null)c.appendChild(h('span',{class:'chip'},'spent about ',h('b',{text:'$'+d.spent.toFixed(2)}),d.most?' · stops at $'+Math.round(d.most):''));if(d.guard)c.appendChild(h('span',{class:'chip'},d.guard));
if(d.load!=null)c.appendChild(h('span',{class:'chip'},'CPU ',h('b',{text:Math.round(100*d.load/(d.cores||1))+'%'}),' of '+d.cores+' cores'));
c.appendChild(h('span',{class:'chip'},'disk free ',h('b',{text:d.disk_free_gb+' GB'})));
var g=$('gpus');g.textContent='';if(!d.gpus.length)g.appendChild(h('div',{class:'gpu'},h('div',{class:'n',text:'No GPU seen (nvidia-smi)'})));
d.gpus.forEach(function(x){var mem=x.mem_total?100*x.mem/x.mem_total:0;
g.appendChild(h('div',{class:'gpu'},h('div',{class:'n',text:'GPU '+x.index+' · '+x.name}),
h('div',{class:'row'},h('span',{text:'busy'}),h('b',{text:num(x.busy)+'%'})),h('div',{class:'bar'},h('i',{style:'width:'+(x.busy||0)+'%;background:linear-gradient(90deg,#5fd3c6,#8c8cff)'})),
h('div',{class:'row'},h('span',{text:'memory'}),h('b',{text:(x.mem/1024).toFixed(1)+' / '+(x.mem_total/1024).toFixed(0)+' GB'})),h('div',{class:'bar'},h('i',{style:'width:'+mem+'%;background:linear-gradient(90deg,#ffb36b,#f2709a)'})),
h('div',{class:'row'},h('span',{text:'heat · power'}),h('b',{text:num(x.temp)+'°C · '+num(x.power)+' W'}))))});
var J=$('jobs');J.textContent='';d.jobs.forEach(function(j){var col=COL[j.job]||'#fff',card=h('div',{class:'job'});
var stc=j.state==='done'?'ok':j.state==='failed'||j.state==='stopped'?'err':'';
card.appendChild(h('h2',null,h('span',{class:'dot',style:'background:'+col}),j.name,h('span',{class:'st '+stc,text:j.state})));
if(j.about)card.appendChild(h('div',{class:'about',text:j.about}));
if(j.stages&&j.stages.length){var st=h('div',{class:'stages'});j.stages.forEach(function(s){var b=h('span',{title:s});
b.style.background=j.done.indexOf(s)>=0?col:s===j.stage?'linear-gradient(90deg,'+col+' '+(j.total?100*j.step/j.total:0)+'%,rgba(255,255,255,.1) 0)':'';st.appendChild(b)});card.appendChild(st)}
if(j.stage)card.appendChild(h('div',{class:'row'},h('span',{text:j.stage}),h('b',{text:j.total?(j.step+' / '+j.total+' '+(j.unit||'')):''})));
if(j.left!=null)card.appendChild(h('div',{class:'row'},h('span',{text:'left in this stage'}),h('b',{text:'about '+dur(j.left)})));
if(j.loss!=null)card.appendChild(h('div',{class:'row'},h('span',{text:'loss'}),h('b',{text:num(j.loss)})));
if(j.metric)card.appendChild(h('div',{class:'metric'},j.metric.show,h('small',{text:j.metric.name})));
var keys=Object.keys(j.history||{});if(keys.length){var k=j.metric&&j.history[j.metric.name]?j.metric.name:keys[keys.length-1];
card.appendChild(spark(j.history[k],col));card.appendChild(h('div',{class:'about',text:k+' (the last '+j.history[k].length+')'}))}
if(j.summary)card.appendChild(h('div',{class:'about',text:j.summary}));if(j.error)card.appendChild(h('div',{class:'err',text:j.error}));
if(j.log&&j.log.length)card.appendChild(h('pre',{text:j.log.join('\n')}));J.appendChild(card)});
$('foot').textContent='Updated '+new Date(d.now*1000).toLocaleTimeString()+'. It only watches: the studio starts and stops things.'}
function tick(){fetch('api/status',{credentials:'same-origin'}).then(function(r){if(!r.ok)throw r.status;return r.json()}).then(draw)
.catch(function(e){$('foot').textContent=e===401?'Open the address with the secret (?k=...) the dashboard printed.':'Can\'t reach the dashboard right now; trying again…'})}
tick();setInterval(tick,4000)})();
</script></body></html>'''


def handler(secret, line, price):
    mac = hmac.new(secret.encode(), b'dashboard', hashlib.sha256).hexdigest()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype='application/json', extra=()):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            for k, v in [('Content-Type', ctype), ('Content-Length', str(len(data))), ('Cache-Control', 'no-store'),
                         ('X-Content-Type-Options', 'nosniff'), ('X-Frame-Options', 'DENY'), ('Referrer-Policy', 'no-referrer')] + list(extra):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _ok(self):
            for part in (self.headers.get('Cookie') or '').split(';'):
                k, _, v = part.strip().partition('=')
                if k == COOKIE and hmac.compare_digest(v.encode(), mac.encode()):
                    return True
            return False

        def do_GET(self):
            u = urlparse(self.path)
            k = (parse_qs(u.query).get('k') or [''])[0]
            if k:
                if hmac.compare_digest(k.encode(), secret.encode()):
                    secure = '; Secure' if self.headers.get('X-Forwarded-Proto', '').lower() == 'https' else ''     # (RunPod's proxy is https)
                    return self._send(302, b'', 'text/plain', [('Location', './'), ('Set-Cookie', '%s=%s; HttpOnly%s; SameSite=Strict; Path=/; Max-Age=2592000'
                                                               % (COOKIE, mac, secure))])
                time.sleep(1)
                return self._send(401, '{"error": "not that secret"}')
            if not self._ok():
                return self._send(401, '<!doctype html><title>Hyperion</title><p style="font-family:sans-serif">Open the address with the secret '
                                       'the dashboard printed (it ends ?k=...).</p>', 'text/html; charset=utf-8')
            if u.path.endswith('/api/status'):
                return self._send(200, json.dumps(snapshot(line, price)))
            if u.path in ('/', ''):
                return self._send(200, PAGE, 'text/html; charset=utf-8')
            return self._send(404, '{"error": "not here"}')
    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--line', default=os.environ.get('HYPERION_LINE', 'aegis'), choices=sorted(lines.LINES))
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--price', type=float, default=None, help='what the pod costs an hour (default: the line\'s)')
    a = ap.parse_args(argv)
    price = a.price if a.price is not None else float(lines.LINES[a.line].get('price') or 0)
    keep = os.path.join(HERE, lines.out(line=a.line), 'status', '.dashboard-secret')
    os.makedirs(os.path.dirname(keep), exist_ok=True)
    try:
        secret = open(keep).read().strip()
    except OSError:
        secret = ''
    if len(secret) < 20:
        secret = secrets.token_urlsafe(24)
        fd = os.open(keep, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            f.write(secret)
    pod = os.environ.get('RUNPOD_POD_ID')
    where = 'https://%s-%d.proxy.runpod.net/?k=%s' % (pod, a.port, secret) if pod else 'http://THIS-MACHINE:%d/?k=%s' % (a.port, secret)
    print('Hyperion\'s training dashboard (%s line). Open, on your phone or laptop:\n\n   %s\n' % (lines.LINES[a.line]['name'], where))
    if pod:
        print('(If it doesn\'t open: your pod > Edit Pod > Expose HTTP Ports > add %d, and save.)' % a.port)
    print('Keep that address private: the secret in it is the only way in. Ctrl+C stops the dashboard (not the training).', flush=True)
    ThreadingHTTPServer(('0.0.0.0', a.port), handler(secret, a.line, price)).serve_forever()


if __name__ == '__main__':
    sys.exit(main())
