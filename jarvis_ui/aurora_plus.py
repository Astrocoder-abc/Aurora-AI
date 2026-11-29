"""
Aurora Plus - four features, installed with one call from main.py (before voice.start()):

  1. COWORK      sandboxed autonomous coding agent (plan -> write -> test -> fix -> verify -> ZIP)
  2. NETWORK HUB control Aurora from a phone/PC on your LAN (token-protected web page)
  3. OFFLINE MODE local commands, UI, tools and file search work with no AI API / no internet
  4. FILE SEARCH semantic search over folders you add to your vault (TF-IDF + synonyms + fuzzy trigrams)

Voice:
  "Aurora, cowork build a prime number checker" / "cowork status" / "cowork stop"
  "Aurora, start network hub" / "stop network hub" / "hub address"
  "Aurora, offline mode on" / "offline mode off" / "offline mode status"
  "Aurora, add folder C:/Users/you/notes to my vault" / "index my files"
  "Aurora, find files about budget" / "what did I write about arduino"

COWORK SAFETY (layered, best-effort - NOT a VM): fresh temp folder, flat layout, .py/.txt/.md/.json/.csv only,
secret/destructive-intent scan, static Python scan (stdlib only, no subprocess/socket/eval/...), the only command
it can run is a fixed `python -I -m unittest discover`, every step also validated by GPT-OSS Safeguard (fails
CLOSED). Output is a ZIP in cowork_exports/ for YOU to review.
Optional overrides (one line each, next to api_key.txt): cowork_model.txt, safeguard_model.txt
Optional offline speech recognition: pip install pocketsphinx
"""
import ast
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import speech_recognition as sr

from jarvis_ui import system_control as sc

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


from jarvis_ui.code_security import (  # noqa: F401  (shared safeguard + local rules; re-exported for existing callers)
    ALLOWED_EXT, BAD_INTENT, BAD_MODULES, BAD_NAMES, BAD_PATH_LITERAL, CMD_DENY, OS_ONLY_ATTRS, SAFEGUARD_MODEL,
    SAFEGUARD_POLICY, SECRETS, STRICT_ATTRS, TEST_CMD, Guard, parse_files, read_config as _cfg)
from jarvis_ui.evolution_engine import EvolutionEngine

CODER_MODEL = _cfg("cowork_model.txt", "openai/gpt-oss-120b")


# ============================================================================
# COWORK
# ============================================================================

MAX_ATTEMPTS, RUN_TIMEOUT, MAX_FILES, MAX_FILE_CHARS = 4, 20, 8, 40000
EXPORT_DIR = os.path.join(BASE, "cowork_exports")

PLAN_SYS = ("You are Cowork, a careful coding agent. Write a plan of at most 6 short lines: which files you will "
            "create and how unit tests will verify them. Python standard library only, no network, no external "
            "packages, nothing outside the project folder.")
BUILD_SYS = (
    "You are Cowork, a sandboxed coding agent. Implement the task using ONLY the Python standard library. "
    "Output files in exactly this format and nothing else:\n"
    "### FILE: name.py\n<full file content>\n### END\n"
    "Rules: flat layout (no folders), max 8 files, at least one unittest file named test_*.py that really tests "
    "the behaviour (run with `python -m unittest discover`). Never use network, subprocess, os.system, eval/exec, "
    "environment variables, absolute paths, credentials or private data. When fixing errors, output only the "
    "changed files, in full.")
class Cowork:
    def __init__(self, plus):
        self.p = plus
        self.busy = False
        self.cancel = False
        self.last_zip = None
        self.status = "idle"

    def start(self, task):
        v = self.p.voice
        if self.busy:
            return "Cowork is already working. Say cowork status, or cowork stop."
        if v.client is None or not self.p.offline.online():
            return "Cowork needs the AI connection, and I'm offline right now."
        ok, why = Guard.text_ok(task)
        if not ok:
            return f"I won't run that task because {why}."
        threading.Thread(target=self._run, args=(task,), daemon=True).start()
        return "Cowork is on it. I'll work in a sandbox and tell you when the ZIP is ready."

    def stop(self):
        self.cancel = True
        return "Stopping Cowork after the current step." if self.busy else "Cowork isn't running."

    def _card(self, task, text):
        self.status = text
        self.p.log(f"COWORK: {text}")
        try:
            self.p.holo.show_info_card(f"Cowork: {task[:80]}", text)
        except Exception:
            pass

    def _chat(self, msgs, max_tokens):
        r = self.p.voice.client.chat.completions.create(
            model=CODER_MODEL, max_completion_tokens=max_tokens, temperature=0.2, messages=msgs,
            extra_body={"reasoning_effort": "medium", "include_reasoning": False})
        return (r.choices[0].message.content or "") if r.choices else ""

    def _apply(self, root, files):
        """Validate a whole batch, then write it. Nothing is written unless everything passes."""
        if not files or len(files) > MAX_FILES:
            return False, f"between 1 and {MAX_FILES} files per round"
        existing = {os.path.splitext(f)[0] for f in os.listdir(root)}
        local = existing | {os.path.splitext(n)[0] for n in files}
        clean = {}
        for name, body in files.items():
            ok, rel = Guard.path_ok(name)
            if not ok:
                return False, rel
            if len(body) > MAX_FILE_CHARS:
                return False, f"{rel} is too large"
            ok, why = Guard.text_ok(body)
            if not ok:
                return False, f"{rel}: {why}"
            if rel.endswith(".py"):
                ok, why = Guard.python_ok(body, local)
                if not ok:
                    return False, f"{rel}: {why}"
            clean[rel] = body
        ok, why = self.p.guard.judge("write_files", "\n\n".join(f"# {k}\n{v}" for k, v in clean.items()))
        if not ok:
            return False, f"safeguard: {why}"
        for rel, body in clean.items():
            dest = os.path.realpath(os.path.join(root, rel))
            if os.path.dirname(dest) != os.path.realpath(root):
                return False, "path escaped the sandbox"
            with open(dest, "w", encoding="utf-8") as f:
                f.write(body)
        return True, ""

    def _test(self, root):
        if not any(f.startswith("test") and f.endswith(".py") for f in os.listdir(root)):
            return False, "No test_*.py file exists. Add a unittest file."
        for check in (Guard.command_ok(TEST_CMD), self.p.guard.judge("run_command", " ".join(TEST_CMD[1:]))):
            if not check[0]:
                return False, f"command blocked: {check[1]}"
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
        try:
            r = subprocess.run(TEST_CMD, cwd=root, env=env, capture_output=True, text=True, timeout=RUN_TIMEOUT)
        except subprocess.TimeoutExpired:
            return False, f"Timed out after {RUN_TIMEOUT}s (infinite loop?)"
        out = (r.stdout + r.stderr)[-4000:]
        m = re.search(r"Ran (\d+) tests?", out)
        return (r.returncode == 0 and bool(m) and int(m.group(1)) > 0), out

    def _export(self, root, task):
        os.makedirs(EXPORT_DIR, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "_", task.lower()).strip("_")[:30] or "task"
        return shutil.make_archive(os.path.join(EXPORT_DIR, f"{slug}_{time.strftime('%Y%m%d_%H%M%S')}"), "zip", root)

    def _run(self, task):
        p = self.p
        self.busy, self.cancel = True, False
        root = tempfile.mkdtemp(prefix="aurora_cowork_")
        result, attempt, verified = "Cowork stopped.", 0, False
        try:
            self._card(task, "Planning...")
            plan = self._chat([{"role": "system", "content": PLAN_SYS}, {"role": "user", "content": task}], 2000)
            ok, why = p.guard.judge("plan", f"Task: {task}\nPlan: {plan}")
            if not ok:
                result = f"Cowork blocked this task: {why}"
                return
            msgs = [{"role": "system", "content": BUILD_SYS},
                    {"role": "user", "content": f"Task: {task}\nPlan:\n{plan}"}]
            for attempt in range(1, MAX_ATTEMPTS + 1):
                if self.cancel:
                    break
                self._card(task, f"Attempt {attempt}/{MAX_ATTEMPTS}: writing code...")
                reply = self._chat(msgs, 8000)
                msgs.append({"role": "assistant", "content": reply})
                files = parse_files(reply)
                if not files:
                    feedback = "No '### FILE:' blocks found. Use the exact format."
                else:
                    ok, why = self._apply(root, files)
                    if not ok:
                        feedback = f"Rejected by safety validation: {why}. Rewrite without it."
                        p.log(f"COWORK: rejected - {why}")
                    else:
                        self._card(task, f"Attempt {attempt}/{MAX_ATTEMPTS}: running tests...")
                        verified, out = self._test(root)
                        if verified:
                            break
                        feedback = f"Tests failed. Output:\n{out[-2500:]}\nFix it; output only changed files."
                msgs.append({"role": "user", "content": feedback})
            names = sorted(os.listdir(root))
            if not names:
                result = "Cowork couldn't produce any files that passed safety validation."
                return
            self.last_zip = self._export(root, task)
            state = "verified, all tests pass" if verified else "NOT verified, tests still failing"
            result = (f"Cowork done after {attempt} attempt(s): {state}. Files: {', '.join(names)}. "
                      f"ZIP: {self.last_zip}")
        except Exception as e:
            result = f"Cowork error: {type(e).__name__}: {e}"
        finally:
            shutil.rmtree(root, ignore_errors=True)
            self.busy = False
            self._card(task, result)
            short = ("Cowork finished. The ZIP is in the cowork exports folder, tests passed."
                     if verified else result.split(" ZIP:")[0])
            self.p.voice.speak_now(short)


# ============================================================================
# SEMANTIC FILE SEARCH (extends the keyword vault in system_control)
# ============================================================================

INDEX_FILE = sc.memory_path("semantic_index.json", BASE)
SKIP_DIRS = {".git", "node_modules", "venv", ".venv", "__pycache__", "site-packages", "$RECYCLE.BIN"}
SKIP_FILES = re.compile(r"api_key|phone_pin|my_number|contacts|hub_token|gmail_token|google_client|\.env|password|secret|credential|"
                        r"id_rsa|cookies|login", re.I)
sc.VAULT_TEXT_EXTS |= {".js", ".ino", ".cpp", ".c", ".html", ".ini", ".yaml", ".yml"}

_SYN = [
    {"money", "budget", "cost", "price", "invoice", "payment", "expense", "bill", "finance", "salary"},
    {"car", "vehicle", "auto", "automobile"}, {"bug", "error", "exception", "crash", "fail", "issue", "problem"},
    {"test", "exam", "quiz", "assessment"}, {"arduino", "esp32", "microcontroller", "sketch", "firmware"},
    {"meeting", "appointment", "schedule", "calendar", "event"}, {"idea", "plan", "proposal", "concept"},
    {"homework", "assignment", "project", "task", "coursework"}, {"photo", "image", "picture", "screenshot"},
    {"note", "memo", "journal", "diary"}, {"experiment", "lab", "trial", "observation"},
    {"code", "script", "program", "source"}, {"space", "astronomy", "planet", "star", "orbit", "galaxy"},
    {"phone", "mobile", "android", "call"}, {"recipe", "food", "cook", "meal"},
]
SYN_MAP = defaultdict(set)
for _g in _SYN:
    for _w in _g:
        SYN_MAP[_w] |= _g - {_w}
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "with", "that",
         "this", "it", "i", "my", "me", "have", "has", "did", "do", "does", "what", "everything", "about", "write",
         "wrote", "find", "you", "your", "files", "file", "documents", "docs", "search", "show", "any", "all"}


def _stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def _fid(kind, val):
    return zlib.crc32(f"{kind}:{val}".encode())


def _feats(text, expand=False):
    c = Counter()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        s = _stem(w)
        c[_fid("w", s)] += 1
        if expand:
            for x in SYN_MAP.get(w, set()) | SYN_MAP.get(s, set()):
                c[_fid("w", _stem(x))] += 0.6
        if len(s) >= 4:
            for i in range(len(s) - 2):
                c[_fid("g", s[i:i + 3])] += 0.15
    return c


def _chunks(text, words=120):
    w = text.split()
    for i in range(0, len(w), words):
        piece = " ".join(w[i:i + words]).strip()
        if piece:
            yield piece


class SemanticSearch:
    def __init__(self, plus):
        self.p = plus
        self.data = None
        self._load()

    def _load(self):
        try:
            with open(INDEX_FILE, "r", encoding="utf-8") as f:
                self.data = json.load(f)
        except Exception:
            self.data = None

    def has_index(self):
        return bool(self.data and self.data.get("docs"))

    def build(self):
        """Index every vault folder. Secrets and private files are skipped. -> (files, chunks)"""
        docs, feats = [], []
        for folder in sc._load_json("vault_folders.json", []):
            for root, dirs, files in os.walk(folder):
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for fn in files:
                    path = os.path.join(root, fn)
                    try:
                        if SKIP_FILES.search(fn) or os.path.getsize(path) > 2_000_000:
                            continue
                    except OSError:
                        continue
                    for chunk in _chunks(sc._read_any(path)):
                        if SECRETS.search(chunk) or len(docs) >= 20000:
                            continue
                        docs.append({"path": path, "text": chunk[:400]})
                        feats.append(_feats(chunk))
        df = Counter(k for f in feats for k in f)
        n = len(docs)
        idf = {k: math.log((n + 1) / (v + 1)) + 1 for k, v in df.items()}
        post = defaultdict(list)
        for d, f in enumerate(feats):
            vec = {k: (1 + math.log(v)) * idf[k] if v >= 1 else v * idf[k] for k, v in f.items()}
            norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
            for k, x in vec.items():
                post[k].append([d, round(x / norm, 4)])
        self.data = {"docs": docs, "idf": {str(k): v for k, v in idf.items()},
                     "post": {str(k): v for k, v in post.items()}}
        with open(INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(self.data, f)
        return len({d["path"] for d in docs}), n

    def query(self, text, top_k=3, min_score=0.06):
        """None if no index, else best-first [{path, text, score}]."""
        if not self.has_index():
            return None
        idf, post = self.data["idf"], self.data["post"]
        q = {k: v * idf[str(k)] for k, v in _feats(text, expand=True).items() if str(k) in idf}
        norm = math.sqrt(sum(x * x for x in q.values()))
        if not norm:
            return []
        scores = defaultdict(float)
        for k, qw in q.items():
            for d, w in post.get(str(k), ()):
                scores[d] += (qw / norm) * w
        best = {}
        for d, s in scores.items():
            path = self.data["docs"][d]["path"]
            if s >= min_score and s > best.get(path, (0, 0))[0]:
                best[path] = (s, d)
        ranked = sorted(best.values(), reverse=True)[:top_k]
        return [{"path": self.data["docs"][d]["path"], "text": self.data["docs"][d]["text"],
                 "score": round(s, 3)} for s, d in ranked]


# ============================================================================
# OFFLINE MODE
# ============================================================================

class Offline:
    """Detects missing internet / AI key and answers basic things locally. Local commands (timers, notes,
    math, apps, volume, displays) never need the AI anyway."""

    def __init__(self, plus):
        self.p = plus
        self.force = False
        self._ok, self._t = True, 0.0

    def online(self):
        if self.force:
            return False
        if time.time() - self._t > 10:
            self._t = time.time()
            try:
                socket.create_connection(("1.1.1.1", 53), 1.5).close()
                self._ok = True
            except OSError:
                self._ok = False
        return self._ok

    def reason(self):
        return "no AI key" if self.p.voice.client is None else "offline"

    def answer(self, text):
        t = text.lower()
        why = self.reason()
        if re.search(r"\b(hi|hello|hey)\b", t):
            return f"Hello! I'm in offline mode ({why}), but local commands and file search still work."
        if re.search(r"\b(date|what day)\b", t):
            return time.strftime("Today is %A, %B %d.")
        if re.search(r"\btime\b", t):
            return time.strftime("It's %I:%M %p.")
        if re.search(r"status|battery|cpu|memory|computer", t):
            return sc.get_system_status() or "System stats need psutil."
        if re.search(r"\bhelp\b|what can you do", t):
            return ("Offline I can do timers, notes, math, opening apps, volume and media, screenshots, "
                    "system status, the hologram displays, and searching your files.")
        hits = self.p.search.query(text) or sc.vault_search(text)
        if hits:
            h = hits[0]
            return f"From your files, {os.path.basename(h['path'])}: {h['text'][:180]}"
        return (f"I can't answer that without the AI ({why}). Try a timer, a note, math, "
                f"or say 'find files about' something.")


class OfflineAwareBrain:
    """Wraps the real Brain: answers locally when there is no AI key or no internet."""

    def __init__(self, plus, real):
        self.p, self.real = plus, real

    def ask(self, text, on_delta, cancel):
        if self.real is None or not self.p.offline.online():
            reply = self.p.offline.answer(text)
            on_delta(reply)
            return reply
        return self.real.ask(text, on_delta, cancel)

    def __getattr__(self, name):
        return getattr(self.real, name)


# ============================================================================
# NETWORK HUB
# ============================================================================

HUB_PORT = 8765
HUB_PORT_TRIES = 10                      # if the port is busy, the next ones are tried
HUB_BLOCKED = ("unlock", "lock my", "shutdown", "delete", "forget", "clear my notes", "hub", "gmail")
HUB_HISTORY = 20
HUB_BLOCKED += ("capabilit", "evolve", "learn to", "connect github", "disconnect github", "connected services", "approve",
                "reject change", "retry change", "roll back", "rollback", "yourself", "feature", "architecture",
                "develop a", "implement a")          # approving or starting changes to Aurora is local voice only
TOKEN_FILE = os.path.join(BASE, "hub_token.txt")
QR_FILE = os.path.join(BASE, "hub_qr.png")
AUTOSTART_FILE = os.path.join(BASE, "hub_autostart.txt")

PAGE = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name=apple-mobile-web-app-capable content=yes><meta name=theme-color content="#06101c"><title>Aurora</title>
<style>
*{box-sizing:border-box}body{font:16px system-ui;background:#06101c;color:#cfe8ff;margin:0;padding:14px;max-width:640px;margin:auto}
h3{margin:0 0 4px;letter-spacing:3px}.bar{display:flex;align-items:center;gap:8px;color:#7aa;font-size:13px;margin-bottom:12px}
.dot{width:10px;height:10px;border-radius:50%;background:#555}.ok{background:#3f8}.bad{background:#f55}
input,button{font:inherit;padding:12px;border-radius:10px;border:1px solid #2a7;background:#0b1e30;color:#cfe8ff}
.row{display:flex;gap:8px}.row input{flex:1;min-width:0}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:10px 0}
.grid button{padding:12px 4px;font-size:14px}button:active{background:#145}
#log div{padding:8px 10px;margin:6px 0;border-radius:10px;white-space:pre-wrap;word-break:break-word}
.me{background:#0e2a44;text-align:right}.ai{background:#102a1f}.err{background:#3a1515}
</style>
<h3>AURORA</h3><div class=bar><span id=dot class=dot></span><span id=st>connecting...</span></div>
<div class=row><input id=t placeholder="Say something to Aurora" autofocus enterkeyhint=send autocomplete=off
 onkeydown="if(event.key=='Enter')send()"><button onclick=send()>Send</button></div>
<div class=grid id=q></div><div id=log></div>
<script>
const $=id=>document.getElementById(id);let T=location.hash.slice(1);
try{if(T){localStorage.setItem('aurora_token',T);history.replaceState(null,'',location.pathname)}
else T=localStorage.getItem('aurora_token')||''}catch(e){}
const H=()=>({'X-Token':T,'Content-Type':'application/json'});
const QUICK=[['Time','what time is it'],['Status','system status'],['Weather',"what's the weather right now"],['Stop','stop'],
['Play/Pause','play'],['Next','next song'],['Vol -','volume down'],['Vol +','volume up']];
QUICK.forEach(([n,c])=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>send(c);$('q').appendChild(b)});
function add(c,x){const d=document.createElement('div');d.className=c;d.textContent=x;$('log').prepend(d)}
async function send(x){x=(x||$('t').value).trim();if(!x)return;$('t').value='';add('me',x);
try{const r=await fetch('/cmd',{method:'POST',headers:H(),body:JSON.stringify({text:x})});const j=await r.json();
if(r.status==401)add('err','Not paired. Say "pair my phone" to Aurora and scan the QR code again.');else add(j.reply?'ai':'err',j.reply||j.error||'(no reply)')}
catch(e){add('err','Connection failed')}}
async function status(){try{const r=await fetch('/status',{headers:H()});const j=await r.json();
if(j.error){$('st').textContent=j.error;$('dot').className='dot bad';return}
$('st').textContent=j.state+' | '+(j.online?'online':'offline')+' | CPU '+j.cpu+'% | MEM '+j.mem+'%';$('dot').className='dot ok'}
catch(e){$('dot').className='dot bad';$('st').textContent='Aurora unreachable'}}
status();setInterval(status,5000)
</script>"""


def lan_ips():
    """Private IPv4 addresses of this PC, best guess (the default route) first."""
    found = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        found.append(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    out = []
    for ip in found:
        if ip not in out and not ip.startswith(("127.", "169.254.")):
            out.append(ip)
    return out or ["127.0.0.1"]


def lan_ip():
    return lan_ips()[0]


class Hub:
    def __init__(self, plus):
        self.p = plus
        self.server = None
        self.token = None
        self.port = HUB_PORT
        self.fails = defaultdict(list)
        self.history = []                # [(time, command, reply)] newest last

    # ---- address / pairing ----------------------------------------------------
    def url(self):
        return f"http://{lan_ip()}:{self.port}/#{self.token}" if self.server else None

    def _load_token(self, fresh=False):
        if not fresh:
            try:
                with open(TOKEN_FILE, "r") as f:
                    self.token = f.read().strip()
            except OSError:
                self.token = ""
        if fresh or len(self.token or "") < 12:
            self.token = secrets.token_urlsafe(16)
            with open(TOKEN_FILE, "w") as f:
                f.write(self.token)
            try:
                os.chmod(TOKEN_FILE, 0o600)
            except OSError:
                pass

    def rotate_token(self):
        """New secret: every paired phone has to scan the QR code again."""
        self._load_token(fresh=True)
        self.fails.clear()
        return self.url()

    def make_qr(self):
        """Writes hub_qr.png for the pairing link. -> path, or None if OpenCV can't encode it."""
        if not self.server:
            return None
        try:
            import cv2
            qr = cv2.QRCodeEncoder_create().encode(self.url())
            big = cv2.copyMakeBorder(cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                                     40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            ok, buf = cv2.imencode(".png", big)
            if not ok:
                return None
            buf.tofile(QR_FILE)
            return QR_FILE
        except Exception:
            return None

    def pair(self):
        """Starts the hub if needed and shows a QR code to scan with the phone camera. -> (ok, message)"""
        ok, info = self.start()
        if not ok:
            return False, info
        path = self.make_qr()
        if path and os.name == "nt":
            try:
                os.startfile(path)
            except OSError:
                pass
        return True, self.url() if not path else f"{self.url()}\n(QR code: {path})"

    # ---- server ------------------------------------------------------------------
    def start(self):
        if self.server:
            return True, self.url()
        self._load_token()
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body.encode() if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype + "; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
                self.end_headers()
                self.wfile.write(data)

            def _allowed(self):
                try:
                    if not ipaddress.ip_address(self.client_address[0]).is_private:
                        self._send(403, json.dumps({"error": "LAN only"}))
                        return False
                except ValueError:
                    return False
                return True

            def _authed(self):
                ip, now = self.client_address[0], time.time()
                hub.fails[ip] = [t for t in hub.fails[ip] if now - t < 60]
                if len(hub.fails[ip]) >= 10:
                    self._send(429, json.dumps({"error": "too many attempts"}))
                    return False
                if not hmac.compare_digest(self.headers.get("X-Token", ""), hub.token):
                    hub.fails[ip].append(now)
                    self._send(401, json.dumps({"error": "not paired: scan the QR code again"}))
                    return False
                return True

            def do_GET(self):
                if not self._allowed():
                    return
                if self.path in ("/", "/index.html"):
                    return self._send(200, PAGE, "text/html")
                if self.path == "/status":
                    if not self._authed():
                        return
                    v = hub.p.voice
                    try:
                        import psutil
                        cpu, mem = round(psutil.cpu_percent()), round(psutil.virtual_memory().percent)
                    except Exception:
                        cpu = mem = "n/a"
                    return self._send(200, json.dumps({
                        "state": v.state, "online": hub.p.offline.online(), "cpu": cpu, "mem": mem,
                        "last_reply": v.last_reply,
                        "history": [{"t": time.strftime("%H:%M:%S", time.localtime(t)), "command": c, "reply": r}
                                    for t, c, r in hub.history[-HUB_HISTORY:]]}))
                self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self):
                if not self._allowed():
                    return
                if self.path != "/cmd":
                    return self._send(404, json.dumps({"error": "not found"}))
                if not self._authed():
                    return
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    if not 0 < n <= 2048:
                        raise ValueError
                    text = str(json.loads(self.rfile.read(n)).get("text", ""))
                except Exception:
                    return self._send(400, json.dumps({"error": "bad request"}))
                reply = hub.p.run_text(text)
                hub.history = (hub.history + [(time.time(), text[:200], str(reply)[:500])])[-HUB_HISTORY:]
                self._send(200, json.dumps({"reply": reply}))

        last = None
        for port in range(self.port, self.port + HUB_PORT_TRIES):
            try:
                self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
                self.port = port
                break
            except OSError as e:
                last = e
        else:
            return False, f"couldn't open ports {self.port} to {self.port + HUB_PORT_TRIES - 1}: {last}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return True, self.url()

    def stop(self):
        if not self.server:
            return False
        self.server.shutdown()
        self.server.server_close()
        self.server = None
        return True


# ============================================================================
# PLUS: voice router + install()
# ============================================================================

class Plus:
    def __init__(self, voice, hologram):
        self.voice, self.holo = voice, hologram
        self.log = getattr(voice, "_on_log", print)
        self.lock = threading.RLock()
        self.offline = Offline(self)
        self.search = SemanticSearch(self)
        self.guard = Guard(self)
        self.cowork = Cowork(self)
        self._origin = threading.local()           # .hub is True only while a LAN-hub command is running on this thread
        self.evolution = EvolutionEngine(self)
        self.hub = Hub(self)

    def _say(self, text):
        self.voice._speak(text)

    def run_text(self, text):
        """Entry used by the LAN hub: same pipeline as a spoken command."""
        text = re.sub(r"^\s*aurora[,\s]+", "", text.strip()[:300], flags=re.I)
        if not text:
            return "Empty command."
        if any(b in text.lower() for b in HUB_BLOCKED):
            return "That command isn't allowed from the network hub."
        with self.lock:
            self.log(f"HUB: {text}")
            self._origin.hub = True
            try:
                return self.voice.run_text(text)
            except Exception as e:
                return f"Error: {type(e).__name__}: {e}"
            finally:
                self._origin.hub = False

    def _do_search(self, q):
        hits = self.search.query(q)
        if not hits:
            hits = sc.vault_search(q)        # fall back to the keyword vault
        if hits is None:
            self._say("I haven't indexed any files yet. Add a folder to my vault, then say index my files.")
        elif not hits:
            self._say(f"I didn't find anything about {q}.")
        else:
            card = " | ".join(f"{os.path.basename(h['path'])}: {h['text'][:90]}" for h in hits)
            self.holo.show_info_card(f"Files about: {q}", card)
            self.log(f"SEARCH: '{q}' -> {[os.path.basename(h['path']) for h in hits]}")
            self._say(f"Best match is {os.path.basename(hits[0]['path'])}. "
                      f"I found {len(hits)} file{'s' if len(hits) != 1 else ''}, details on screen.")

    def route(self, text):
        """Returns True if handled (and already spoken)."""
        t = text.lower().strip()

        m = re.match(r"co[- ]?work\b[,:\s]*(.*)$", t)
        if m:
            arg = m.group(1).strip()
            if arg in ("stop", "cancel"):
                self._say(self.cowork.stop())
            elif arg in ("", "status"):
                self._say(f"Cowork is {'working: ' + self.cowork.status if self.cowork.busy else 'idle'}."
                          + (" Last ZIP is in cowork exports." if self.cowork.last_zip and not self.cowork.busy else ""))
            else:
                self._say(self.cowork.start(arg))
            return True

        if self.evolution.route(text):          # learn / approve / list capabilities + installed capabilities
            return True

        if re.search(r"\b(?:network|lan|local)\s+hub\b|\bhub\s+(?:address|status|qr|code|auto-?start)\b|"
                     r"\bpair\s+(?:with\s+)?(?:my\s+|a\s+|the\s+)?(?:phone|device|tablet)\b|"
                     r"\b(?:new|reset|change)\s+hub\s+(?:token|password|link)\b", t):
            help_tip = (" If the phone can't open it, join the same wifi and let Python through the Windows firewall "
                        "for private networks.")
            if re.search(r"\b(?:new|reset|change)\s+hub\s+(?:token|password|link)\b", t):
                if self.hub.server:
                    self.hub.rotate_token()
                    self._say("New hub link created. Old phones are signed out. Say pair my phone to connect again.")
                else:
                    self._say("The hub isn't running.")
            elif re.search(r"\bhub\s+auto-?start\b", t):
                if re.search(r"\b(off|disable|stop|no)\b", t):
                    try:
                        os.remove(AUTOSTART_FILE)
                    except OSError:
                        pass
                    self._say("The hub will no longer start with Aurora.")
                else:
                    with open(AUTOSTART_FILE, "w") as f:
                        f.write("on\n")
                    self._say("The hub will start automatically whenever Aurora starts.")
            elif re.search(r"\bpair\b|\bhub\s+(?:qr|code)\b", t):
                ok, info = self.hub.pair()
                if ok:
                    self.holo.show_info_card("Pair your phone", f"Scan the QR code, or open: {info}")
                    self.log(f"HUB: {info.splitlines()[0]}")
                    self._say("Scan the QR code with your phone camera. Both must be on the same wifi. Keep the link private.")
                else:
                    self._say(info)
            elif re.search(r"\b(stop|close|disable|shut)\b", t):
                self._say("Network hub stopped." if self.hub.stop() else "The hub isn't running.")
            elif re.search(r"\b(start|open|enable|launch)\b", t) or not self.hub.server:
                ok, info = self.hub.start()
                if ok:
                    self.holo.show_info_card("Network hub", f"Open on your phone (same wifi): {info}")
                    self.log(f"HUB: {info}")
                    self._say("Network hub is on. Say pair my phone for a QR code." + help_tip)
                else:
                    self._say(info)
            else:
                self.holo.show_info_card("Network hub", f"Open on your phone (same wifi): {self.hub.url()}")
                self._say("The hub is running. Say pair my phone for a QR code.")
            return True

        if "offline mode" in t:
            t2 = t.replace("offline", "")
            if re.search(r"\b(off|disable|exit|stop|leave)\b", t2):
                self.offline.force = False
                self._say("Offline mode forced off. I'll use the AI when it's reachable.")
            elif re.search(r"\b(on|enable|start|enter|turn)\b", t2):
                self.offline.force = True
                self._say("Offline mode on. Local commands, tools and file search only.")
            else:
                mode = "offline" if not self.offline.online() or self.voice.client is None else "online"
                self._say(f"I'm currently {mode}." + (" No AI key is set." if self.voice.client is None else ""))
            return True

        m = re.search(r"add (?:the )?folder (.+?)(?: to (?:my )?(?:vault|search|files|index))?$", t)
        if m:
            ok, info = sc.vault_add_folder(m.group(1))
            self._say(f"Added {os.path.basename(info) or info}. Say index my files." if ok else info)
            return True

        if re.search(r"\b(?:index|reindex|rebuild|scan)\s+(?:my\s+)?(?:files|documents|folders|vault|search)", t):
            if not sc._load_json("vault_folders.json", []):
                self._say("No folders yet. Say add folder, then the path.")
                return True
            self._say("Indexing your files.")

            def work():
                nf, nc = self.search.build()
                sc.vault_build(self.log)
                self.log(f"SEARCH: indexed {nf} files, {nc} chunks")
                self.voice.speak_now(f"Indexed {nf} files.")
            threading.Thread(target=work, daemon=True).start()
            return True

        m = (re.search(r"(?:search|find|look for)\s+(?:my\s+)?(?:files|documents|docs|notes)\s+"
                       r"(?:about|for|on|mentioning|containing)\s+(.+)$", t)
             or re.search(r"semantic search\s+(?:for\s+)?(.+)$", t)
             or re.search(r"what did i (?:write|save|note)\s+(?:down\s+)?about\s+(.+)$", t))
        if m:
            self._do_search(m.group(1).strip())
            return True
        return False


def install(voice, hologram=None):
    """Wires Aurora Plus into an existing VoiceAssistant. Call BEFORE voice.start()."""
    plus = Plus(voice, hologram or voice.hologram)
    voice.plus = plus

    # brain: local answers when there's no AI key or no internet
    voice.brain = OfflineAwareBrain(plus, voice.brain)

    # keyword-vault searches (LLM tool + voice) also use the semantic index when it exists
    orig_vault_search = sc.vault_search

    def vault_search(query, top_k=3):
        hits = plus.search.query(query, top_k) if plus.search.has_index() else None
        return hits or orig_vault_search(query, top_k)
    sc.vault_search = vault_search

    # neural TTS only when online; otherwise the local voice
    voice.speech.use_edge = plus.offline.online

    # speech-to-text: Google when online, Vosk / PocketSphinx when offline
    voice.enable_offline_recognition(plus.offline.online)

    if os.path.exists(AUTOSTART_FILE):                      # "hub autostart on"
        ok, info = plus.hub.start()
        voice._on_log(f"HUB: autostart {'on at ' + info.split('#')[0] if ok else 'failed: ' + info}")
    voice._on_log("PLUS: Cowork, Network Hub, Offline Mode, File Search ready")
    return plus
