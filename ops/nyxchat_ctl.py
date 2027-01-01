#!/usr/bin/env python3
"""[NYXCHAT] nyxchat-ctl — launch-panel start/stop switch for NyxChat. r1 2026-12-31.

Tiny always-on control service (:8014). The launch page links here; the page
itself offers Start / Stop / Open Avatar. NyxChat itself stays DISABLED in
systemd — it only runs when Legion presses the button (standing order 2026-12-31).

Origin-locked: loopback + Astraea (tunnel) only, unless NYXCHAT_CTL_LAN_OPEN=true.
POSTs additionally require same-site Origin/Referer when a browser sends one
([NYX-SEC] cross-site form/fetch CSRF guard, r1 review 2026-12-31).
"""
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("NYXCHAT_CTL_PORT", "8014"))  # 8012 taken by Resonance Studio
REPO = "/home/legion/legionprojects/NyxChat"
UNIT = "nyxchat.service"
ALLOWED = {"127.0.0.1", "::1", "192.168.1.109"}
LAN_OPEN = os.environ.get("NYXCHAT_CTL_LAN_OPEN", "").lower() == "true"
T0 = time.time()

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NyxChat Control</title><style>
body{font-family:system-ui,sans-serif;background:#101418;color:#e8edf2;display:flex;
min-height:100vh;margin:0;align-items:center;justify-content:center}
.card{background:#1a2129;border:1px solid #2c3944;border-radius:14px;padding:36px 44px;
text-align:center;max-width:420px}
h1{font-size:1.5rem;margin:0 0 4px}.sub{color:#8fa3b5;font-size:.85rem;margin-bottom:22px}
.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}
.on{background:#35e0c2;box-shadow:0 0 10px #35e0c2}.off{background:#5a6672}
button{font-size:1rem;padding:12px 28px;margin:6px;border-radius:10px;border:none;
cursor:pointer;font-weight:600}
#start{background:#35e0c2;color:#06281f}#stop{background:#e05561;color:#fff}
a.btn{display:inline-block;margin-top:18px;color:#35e0c2}
#state{margin:14px 0;font-size:1.05rem}#ver{color:#5a6672;font-size:.75rem;margin-top:20px}
</style></head><body><div class="card">
<h1>NyxChat</h1><div class="sub">Nyx Noctis — talking avatar control</div>
<div id="state"><span class="dot off"></span>checking…</div>
<button id="start" onclick="act('start')">Start</button>
<button id="stop" onclick="act('stop')">Stop</button><br>
<a class="btn" id="open" href="http://192.168.1.236:8011/index.html">Open avatar →</a>
<div id="ver"></div></div>
<script>
async function act(a){ try{ await fetch('/api/'+a,{method:'POST'}); }catch(e){} poll(); setTimeout(poll,3000);}
async function poll(){ try{
  const s = await (await fetch('/api/status')).json();
  const st=document.getElementById('state');
  st.innerHTML = s.running
    ? '<span class="dot on"></span>Awake — avatar live on :8011'
    : '<span class="dot off"></span>Sleeping';
  document.getElementById('ver').textContent = 'release '+(s.version||'?');
  document.getElementById('start').disabled = s.running;
  document.getElementById('stop').disabled = !s.running;
}catch(e){ document.getElementById('state').textContent='ctl unreachable'; }}
document.getElementById('open').href = location.protocol + '//' + location.hostname + ':8011/index.html';
poll(); setInterval(poll, 5000);
</script></body></html>"""


def systemctl(*args):
    return subprocess.run(["sudo", "-n", "systemctl", *args],
                          capture_output=True, text=True, timeout=30)


_VERSION_CACHE = None  # [NYX-SEC r1] git describe once, not every 5 s poll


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


def status():
    r = systemctl("is-active", UNIT)
    running = r.stdout.strip() == "active"
    return {"running": running, "unit_state": r.stdout.strip(),
            "version": repo_version(), "ctl_uptime_s": int(time.time() - T0)}


class H(BaseHTTPRequestHandler):
    def _allowed(self):
        return LAN_OPEN or self.client_address[0] in ALLOWED

    def _samesite(self):
        """[NYX-SEC] POST guard: a browser must present an Origin/Referer whose
        host matches our Host header (curl/tools send none → allowed; a random
        webpage on another host is the CSRF case and is rejected)."""
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if not origin:
            return True
        try:
            from urllib.parse import urlparse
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
        if self.path == "/" or self.path.startswith("/index"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/api/status" or self.path == "/health":
            return self._send(200, status())
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "origin not allowed"})
        if not self._samesite():
            return self._send(403, {"error": "cross-site POST blocked"})
        if self.path == "/api/start":
            r = systemctl("start", UNIT)
            return self._send(200, {"ok": r.returncode == 0, "stderr": r.stderr[-200:]})
        if self.path == "/api/stop":
            r = systemctl("stop", UNIT)
            return self._send(200, {"ok": r.returncode == 0, "stderr": r.stderr[-200:]})
        return self._send(404, {"error": "not found"})

    def log_message(self, fmt, *args):  # quiet
        pass


if __name__ == "__main__":
    print(f"nyxchat-ctl r1 on :{PORT}, allowed origins {sorted(ALLOWED)}, lan_open={LAN_OPEN}")
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
