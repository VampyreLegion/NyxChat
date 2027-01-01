#!/usr/bin/env python3
"""[NYXCHAT] nyxchat-ctl — launch-panel start/stop switch for NyxChat.

Tiny always-on control service (:8014). Offers Start / Stop / Restart / Open Avatar,
live Kokoro & Basalt health probes, and a bounded log tail viewer.

Origin-locked: loopback + Astraea (tunnel) only, unless NYXCHAT_CTL_LAN_OPEN=true.
POSTs additionally require same-site Origin/Referer when a browser sends one.
"""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PORT = int(os.environ.get("NYXCHAT_CTL_PORT", "8014"))  # 8012 taken by Resonance Studio
REPO = "/home/legion/legionprojects/NyxChat"
UNIT = "nyxchat.service"
ALLOWED = {"127.0.0.1", "::1", "192.168.1.109"}
LAN_OPEN = os.environ.get("NYXCHAT_CTL_LAN_OPEN", "").lower() == "true"
T0 = time.time()

KOKORO_HEALTH_URL = os.environ.get("NYXCHAT_KOKORO_URL", "http://127.0.0.1:8880/v1/models")
BASALT_HEALTH_URL = os.environ.get("NYXCHAT_BASALT_URL", "http://127.0.0.1:8092/v1/models")
LOG_FILES = {   # [NYX-FEAT] allowlisted log keys only — no arbitrary paths
    "nyxchat": os.path.join(REPO, "logs", "nyxchat.log"),
    "app": os.path.join(REPO, "logs", "app.log"),
}

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NyxChat Control</title><style>
body{font-family:system-ui,sans-serif;background:#101418;color:#e8edf2;display:flex;
min-height:100vh;margin:0;align-items:center;justify-content:center;padding:16px;box-sizing:border-box}
.card{background:#1a2129;border:1px solid #2c3944;border-radius:14px;padding:30px 34px;
text-align:center;width:100%;max-width:560px;box-sizing:border-box}
h1{font-size:1.5rem;margin:0 0 4px}.sub{color:#8fa3b5;font-size:.85rem;margin-bottom:20px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px;vertical-align:middle}
.on{background:#35e0c2;box-shadow:0 0 8px #35e0c2}.off{background:#5a6672}.bad{background:#e05561}
button{font-size:.95rem;padding:10px 20px;margin:5px;border-radius:10px;border:none;
cursor:pointer;font-weight:600}
#start{background:#35e0c2;color:#06281f}#stop{background:#e05561;color:#fff}
#restart{background:#2c3944;color:#e8edf2}
.sm{font-size:.8rem;padding:5px 10px;background:#2c3944;color:#e8edf2;border-radius:6px}
.sm.active{background:#35e0c2;color:#06281f}
a.btn{display:inline-block;margin-top:12px;color:#35e0c2}
#state{margin:12px 0;font-size:1.05rem}#ver{color:#5a6672;font-size:.75rem;margin-top:14px}
.deps{display:flex;justify-content:center;gap:18px;margin:14px 0 6px;font-size:.85rem;color:#b8c7d4;flex-wrap:wrap}
.logs{margin-top:18px;text-align:left;border-top:1px solid #2c3944;padding-top:12px}
.log-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:8px;flex-wrap:wrap}
pre#logbox{background:#0b0f13;color:#c9d6e2;border:1px solid #2c3944;border-radius:8px;
padding:10px;font-size:.74rem;line-height:1.4;max-height:240px;overflow:auto;white-space:pre-wrap;word-break:break-word;margin:0}
</style></head><body><div class="card">
<h1>NyxChat</h1><div class="sub">Nyx Noctis — talking avatar control</div>
<div id="state"><span class="dot off"></span>checking…</div>
<div class="deps">
  <span id="dep-kokoro"><span class="dot off"></span>Kokoro: …</span>
  <span id="dep-basalt"><span class="dot off"></span>Basalt: …</span>
</div>
<div>
  <button id="start" onclick="act('start')">Start</button>
  <button id="stop" onclick="act('stop')">Stop</button>
  <button id="restart" onclick="act('restart')">Restart</button>
</div>
<a class="btn" id="open" href="#">Open avatar →</a>
<div class="logs">
  <div class="log-bar">
    <div>
      <button class="sm active" id="src-nyxchat" onclick="setLogSource('nyxchat')">nyxchat.log</button>
      <button class="sm" id="src-app" onclick="setLogSource('app')">app.log</button>
    </div>
    <button class="sm" onclick="fetchLogs()">Refresh logs</button>
  </div>
  <pre id="logbox">Click "Refresh logs" to view recent output.</pre>
</div>
<div id="ver"></div></div>
<script>
let logSource = 'nyxchat';
function setDep(id, label, info){
  const el = document.getElementById(id);
  el.textContent = '';
  const dot = document.createElement('span');
  dot.className = 'dot ' + (info && info.ok ? 'on' : 'bad');
  el.appendChild(dot);
  const tail = info && info.ok
    ? (info.latency_ms != null ? info.latency_ms + ' ms' : 'up')
    : (info && info.detail ? info.detail : 'down');
  el.appendChild(document.createTextNode(label + ': ' + tail));
}
async function act(a){
  try{ await fetch('/api/'+a,{method:'POST'}); }catch(e){}
  poll(); setTimeout(poll,3000);
}
async function poll(){ try{
  const s = await (await fetch('/api/status')).json();
  const st = document.getElementById('state');
  st.textContent = '';
  const dot = document.createElement('span');
  dot.className = 'dot ' + (s.running ? 'on' : 'off');
  st.appendChild(dot);
  st.appendChild(document.createTextNode(
    s.running ? 'Awake — avatar live on :8011' : 'Sleeping'
  ));
  if (s.deps){
    setDep('dep-kokoro', 'Kokoro', s.deps.kokoro);
    setDep('dep-basalt', 'Basalt', s.deps.basalt);
  }
  document.getElementById('ver').textContent = 'release '+(s.version||'?');
  document.getElementById('start').disabled = s.running;
  document.getElementById('stop').disabled = !s.running;
}catch(e){ document.getElementById('state').textContent='ctl unreachable'; }}
function setLogSource(src){
  logSource = src;
  document.getElementById('src-nyxchat').classList.toggle('active', src === 'nyxchat');
  document.getElementById('src-app').classList.toggle('active', src === 'app');
  fetchLogs();
}
async function fetchLogs(){
  const box = document.getElementById('logbox');
  try{
    const r = await (await fetch('/api/logs?source='+encodeURIComponent(logSource)+'&lines=50')).json();
    box.textContent = (r.lines && r.lines.length) ? r.lines.join('\n') : '(log is empty or missing)';
    box.scrollTop = box.scrollHeight;
  }catch(e){ box.textContent = 'Failed to load logs.'; }
}
// [NYX-FEAT v1.5.2] host-aware avatar link: LAN IP -> :8011 direct; public/tunnel host -> nyxchat app hostname
document.getElementById('open').href = (location.hostname === 'localhost' || /^[0-9.:\[\]]+$/.test(location.hostname))
  ? location.protocol + '//' + location.hostname + ':8011/index.html'
  : 'https://nyxchat.nyxstudios.net/';
poll(); setInterval(poll, 5000);
</script></body></html>"""


def systemctl(*args):
    return subprocess.run(["sudo", "-n", "systemctl", *args],
                          capture_output=True, text=True, timeout=30)


_VERSION_CACHE = None  # git describe once, not every 5 s poll


def repo_version():
    global _VERSION_CACHE
    if _VERSION_CACHE is None:
        try:
            _VERSION_CACHE = subprocess.run(
                ["git", "-C", REPO, "describe", "--tags"],
                capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
        except Exception:
            return "unknown"
    return _VERSION_CACHE


def probe_service(url, timeout=1.0):   # [NYX-FEAT] dependency health
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ms = int((time.perf_counter() - t0) * 1000)
            return {"ok": True, "latency_ms": ms, "detail": f"HTTP {resp.status}"}
    except urllib.error.HTTPError as e:
        ms = int((time.perf_counter() - t0) * 1000)
        # Server answered (e.g. 401/404 on /v1/models), so it is reachable.
        return {"ok": e.code < 500, "latency_ms": ms, "detail": f"HTTP {e.code}"}
    except Exception:
        return {"ok": False, "latency_ms": None, "detail": "down"}


def tail_logs(source="nyxchat", lines=50):   # [NYX-FEAT] bounded tail, allowlisted source
    path = LOG_FILES.get(source)
    if not path:
        return None
    n = max(10, min(200, int(lines)))
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [line.rstrip("\r\n") for line in deque(f, maxlen=n)]
    except OSError as e:
        return [f"Error reading log: {e}"]


def status():
    r = systemctl("is-active", UNIT)
    running = r.stdout.strip() == "active"
    return {
        "running": running,
        "unit_state": r.stdout.strip(),
        "version": repo_version(),
        "ctl_uptime_s": int(time.time() - T0),
        "deps": {
            "kokoro": probe_service(KOKORO_HEALTH_URL),
            "basalt": probe_service(BASALT_HEALTH_URL),
        },
    }


class H(BaseHTTPRequestHandler):
    def _allowed(self):
        return LAN_OPEN or self.client_address[0] in ALLOWED

    def _samesite(self):
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if not origin:
            return True
        try:
            host = urlparse(origin).netloc
            req_host = self.headers.get("Host")
            return bool(host) and bool(req_host) and host == req_host
        except Exception:
            return False

    def _send(self, code, body, ctype="application/json"):
        raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "origin not allowed"})
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path.startswith("/index"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if parsed.path == "/api/status" or parsed.path == "/health":
            return self._send(200, status())
        if parsed.path == "/api/logs":
            qs = parse_qs(parsed.query)
            source = (qs.get("source") or ["nyxchat"])[0]
            try:
                lines = int((qs.get("lines") or ["50"])[0])
            except ValueError:
                lines = 50
            result = tail_logs(source, lines)
            if result is None:
                return self._send(400, {"error": "unknown log source"})
            return self._send(200, {"source": source, "lines": result})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "origin not allowed"})  # [NYX-HARD r6] without return, systemctl ran anyway
        if not self._samesite():
            return self._send(403, {"error": "cross-site POST blocked"})
        if self.path in ("/api/start", "/api/stop", "/api/restart"):   # [NYX-FEAT] restart added
            action = self.path.rsplit("/", 1)[1]
            r = systemctl(action, UNIT)
            return self._send(200, {"ok": r.returncode == 0, "stderr": r.stderr[-200:]})
        return self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quiet
        pass


if __name__ == "__main__":
    print(f"nyxchat-ctl on :{PORT}, allowed origins {sorted(ALLOWED)}, lan_open={LAN_OPEN}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
