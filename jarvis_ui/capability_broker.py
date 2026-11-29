"""
Capability broker: everything a sandboxed capability may do ON AURORA'S BEHALF, one reviewed grant at a time.

The sandbox gives generated code no network, no devices and no files of yours. When a capability needs more, it
declares a grant in SERVICES; you see it in plain words before approving; Aurora (outside the sandbox) performs each
request after checking it. The code never holds a credential, a socket to the internet, an audio device or a path
outside the approved folder.

  github:read | github:write      GitHub API through your connected account (service_api)
  web:HOST | web:HOST:write       HTTPS to exactly that host (GET/HEAD; write allows POST/PUT/PATCH/DELETE). Only public
                                  addresses (no localhost/LAN), no redirects, size/time limits. An API key can be kept
                                  by Aurora in web_keys.json: {"HOST": {"header"|"query": "NAME", "value": "KEY"}}
  audio:play                      play validated 16-bit WAV sound (aurora_api.play_wav / play_tone)
  speech:say                      speak a short text with Aurora's voice (aurora_api.say)
  files:read:DIR | files:write:DIR   read/list (and write) files below ONE folder inside your home folder; never hidden
                                  folders, AppData, Aurora's own folder or protected file names; no delete

Add a new ability here (a parser, a description and a handler) and every new capability can request it; nothing a
capability writes can add to this file (it is a protected Aurora module). Stdlib only.
"""
import base64
import binascii
import http.client
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import wave

from jarvis_ui import code_security as cs, service_api

MAX_GRANTS, MAX_WEB_HOSTS, MAX_FOLDERS = 8, 3, 2
MAX_WAV, MAX_WAV_SECONDS, MAX_AUDIO_PER_RUN = 1_000_000, 20, 5
MAX_FILE, MAX_LIST, MAX_SPEECH, MAX_SPEECH_PER_RUN = 1_000_000, 500, 300, 20
HTTP_TIMEOUT, MAX_RESPONSE, MAX_BODY = 15, 1_000_000, 50_000
WEB_KEYS = "web_keys.json"
_HOST = re.compile(r"(?=.{4,100}$)(?:[a-z0-9-]{1,63}\.)+[a-z]{2,24}")
_TARGET = re.compile(r"/[A-Za-z0-9._~!$&'()*+,;=:@%/-]*(?:\?[A-Za-z0-9._~!$&'()*+,;=:@%/?-]*)?")
_BAD_FOLDER_NAMES = {"appdata", "application data", "library", "system32", "windows", "program files"}


# ============================================================================
# GRANTS (parsed when the capability is generated, shown at approval, re-read at every run)
# ============================================================================

def _folder_ok(raw):
    """Expand and validate a folder for files:* grants -> (real path, error)."""
    raw = (raw or "").strip()
    if not raw or len(raw) > 200 or not (raw.startswith("~") or os.path.isabs(raw)):
        return "", "a folder must be written like ~/Documents/Notes or as a full path"
    home = os.path.realpath(os.path.expanduser("~"))
    path = os.path.realpath(os.path.expanduser(raw))
    try:
        inside_home = os.path.commonpath([home, path]) == home and path != home
        inside_aurora = os.path.commonpath([os.path.realpath(cs.BASE), path]) == os.path.realpath(cs.BASE)
    except ValueError:
        return "", "that folder is not inside your home folder"
    if not inside_home:
        return "", "a folder must be inside your home folder (not the home folder itself)"
    if inside_aurora or os.path.commonpath([path, os.path.realpath(cs.BASE)]) == path:
        return "", "Aurora's own folder (or a folder containing it) can't be granted"
    parts = os.path.relpath(path, home).replace("\\", "/").split("/")
    if any(p.startswith(".") or p.lower() in _BAD_FOLDER_NAMES for p in parts):
        return "", "hidden, system and application-data folders can't be granted"
    return path, ""


def parse_grants(items):
    """SERVICES list -> (normalised list, '') or ([], error the model can act on)."""
    if not isinstance(items, list) or len(items) > MAX_GRANTS:
        return [], f"SERVICES must be a list of at most {MAX_GRANTS} grants"
    out, hosts, folders = [], 0, 0
    for x in items:
        if not isinstance(x, str) or len(x) > 300:
            return [], f"invalid grant {x!r}"
        kind, _, rest = x.partition(":")
        if kind in service_api.PROVIDERS:
            granted, err = service_api.parse_services([x])
            if err:
                return [], err
            norm = f"{kind}:{granted[kind]}"
        elif kind == "audio" and rest == "play":
            norm = x
        elif kind == "speech" and rest == "say":
            norm = x
        elif kind == "web":
            host, _, level = rest.lower().partition(":")
            if level not in ("", "write") or not _HOST.fullmatch(host) or host == "localhost" \
                    or host.endswith((".local", ".localhost", ".internal", ".lan", ".home")):
                return [], f"invalid web grant {x!r}; use web:api.example.com (or web:api.example.com:write)"
            hosts += 1
            norm = f"web:{host}" + (":write" if level else "")
        elif kind == "files":
            mode, _, raw = rest.partition(":")
            path, err = _folder_ok(raw) if mode in ("read", "write") else ("", "")
            if mode not in ("read", "write") or err:
                return [], f"invalid files grant {x!r}: " + (err or "use files:read:~/Folder or files:write:~/Folder")
            folders += 1
            norm = f"files:{mode}:{path}"
        else:
            return [], (f"unknown service grant {x!r}. Available: github:read|write, web:HOST[:write], audio:play, speech:say, "
                        "files:read|write:~/Folder")
        if norm not in out:
            out.append(norm)
    if hosts > MAX_WEB_HOSTS or folders > MAX_FOLDERS:
        return [], f"at most {MAX_WEB_HOSTS} web hosts and {MAX_FOLDERS} folders per capability"
    return out, ""


def describe(grants):
    """Plain-words list of what the capability is allowed to do (read aloud at approval)."""
    words = []
    for g in grants:
        kind, _, rest = g.partition(":")
        if kind in service_api.PROVIDERS:
            words.append(f"{'read and change' if rest == 'write' else 'read'} your {service_api.PROVIDERS[kind]['name']} account")
        elif kind == "web":
            host, _, lvl = rest.partition(":")
            words.append(f"{'send data to' if lvl else 'fetch data from'} {host}")
        elif kind == "audio":
            words.append("play sounds")
        elif kind == "speech":
            words.append("speak aloud")
        elif kind == "files":
            mode, _, path = rest.partition(":")
            words.append(f"{'read and write' if mode == 'write' else 'read'} files in {path}")
    return words


# ============================================================================
# HANDLERS
# ============================================================================

def _resolve(host):
    return [a[4][0] for a in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)]


def _public_ip(host):
    """First address of a host, only if EVERY address it resolves to is public (blocks localhost/LAN/metadata)."""
    addrs = _resolve(host)
    if not addrs or not all(ipaddress.ip_address(a).is_global for a in addrs):
        raise ValueError("that host resolves to a private or local address")
    return addrs[0]


class _Pinned(http.client.HTTPSConnection):
    """HTTPS to a verified IP while still validating the certificate for the real host name."""

    def __init__(self, host, ip, ctx):
        super().__init__(host, 443, timeout=HTTP_TIMEOUT, context=ctx)
        self._ip = ip

    def connect(self):
        sock = socket.create_connection((self._ip, 443), self.timeout)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _fetch(host, ip, method, target, headers, data):
    """-> (status, text). Replaceable in tests."""
    conn = _Pinned(host, ip, ssl.create_default_context())
    try:
        conn.request(method, target, body=data, headers=headers)
        r = conn.getresponse()
        return r.status, r.read(MAX_RESPONSE).decode("utf-8", "replace")
    finally:
        conn.close()


def _web_key(host):
    try:
        with open(os.path.join(cs.BASE, WEB_KEYS), "r", encoding="utf-8") as f:
            e = json.load(f).get(host)
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(e, dict) and isinstance(e.get("value"), str) and e["value"] and \
            re.fullmatch(r"[A-Za-z0-9_-]{1,40}", str(e.get("header") or e.get("query") or "")):
        return e
    return None


def _web(hosts, call):
    method = str(call.get("method", "GET")).upper()
    u = urllib.parse.urlsplit(str(call.get("path", "")))
    host = (u.hostname or "").lower()
    if u.scheme != "https" or u.username or u.password or u.port not in (None, 443):
        return {"ok": False, "error": "only plain https://host/path URLs are allowed"}
    if host not in hosts:
        return {"ok": False, "error": f"this capability was not granted access to {host or 'that host'}"}
    if method not in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
        return {"ok": False, "error": "unsupported method"}
    if method not in ("GET", "HEAD") and hosts[host] != "write":
        return {"ok": False, "error": f"{method} needs web:{host}:write, which was not granted"}
    target = (u.path or "/") + (f"?{u.query}" if u.query else "")
    if len(target) > 400 or not _TARGET.fullmatch(target) or ".." in u.path.split("/"):
        return {"ok": False, "error": "invalid URL path"}
    headers = {"Accept": "application/json, text/*;q=0.9", "User-Agent": "Aurora-Assistant", "Content-Type": "application/json"}
    key = _web_key(host)
    if key and key.get("header"):
        headers[key["header"]] = key["value"]
    elif key:
        target += ("&" if "?" in target else "?") + f"{key['query']}={urllib.parse.quote(key['value'])}"
    data = None
    if call.get("body") is not None:
        data = json.dumps(call["body"]).encode("utf-8")
        if len(data) > MAX_BODY:
            return {"ok": False, "error": "request body too large"}
    status, text = _fetch(host, _public_ip(host), method, target, headers, data)
    if key and len(key["value"]) >= 6:
        text = text.replace(key["value"], "[redacted]")
    return {"ok": True, "status": status, "body": text}


def play_sound(wav):
    """Plays validated WAV bytes on this computer's speakers (Aurora side). Replaceable in tests."""
    def work():
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(wav, winsound.SND_MEMORY)
            return
        player = shutil.which("afplay") or shutil.which("paplay") or shutil.which("aplay")
        if not player:
            return
        d = tempfile.mkdtemp(prefix="aurora_snd_")
        try:
            path = os.path.join(d, "sound.wav")
            with open(path, "wb") as f:
                f.write(wav)
            subprocess.run([player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=MAX_WAV_SECONDS + 5)
        except (OSError, subprocess.SubprocessError):
            pass
        finally:
            shutil.rmtree(d, ignore_errors=True)
    threading.Thread(target=work, daemon=True).start()


def _audio(call):
    b64 = (call.get("body") or {}).get("wav_b64")
    try:
        if not isinstance(b64, str) or len(b64) > MAX_WAV * 4 // 3 + 8:
            return {"ok": False, "error": "sound too large"}
        raw = base64.b64decode(b64, validate=True)
        with wave.open(io.BytesIO(raw)) as w:
            if w.getcomptype() != "NONE" or w.getsampwidth() != 2 or w.getnchannels() > 2 \
                    or not 8000 <= w.getframerate() <= 48000:
                return {"ok": False, "error": "audio must be 16-bit PCM WAV, 8-48 kHz, mono or stereo"}
            if w.getnframes() / w.getframerate() > MAX_WAV_SECONDS:
                return {"ok": False, "error": f"sound longer than {MAX_WAV_SECONDS} seconds"}
    except (binascii.Error, wave.Error, EOFError, ValueError):
        return {"ok": False, "error": "that is not a valid WAV sound"}
    play_sound(raw)
    return {"ok": True, "status": 200, "body": "playing"}


def _files(folders, call):
    b, op = call.get("body") or {}, str(call.get("method", "")).upper()
    want, rel = b.get("folder"), b.get("path", "")
    pick = [f for f in folders if want in (None, "") or want == f[1] or want == os.path.basename(f[1])
            or os.path.realpath(os.path.expanduser(str(want))) == f[1]]
    if len(pick) != 1:
        return {"ok": False, "error": "name which granted folder to use" if pick else "that folder was not granted"}
    mode, root = pick[0]
    if not isinstance(rel, str) or len(rel) > 200 or "\0" in rel or os.path.isabs(rel) or re.match(r"[A-Za-z]:", rel):
        return {"ok": False, "error": "use a relative path inside the granted folder"}
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts or any(p.startswith(".") for p in parts):
        return {"ok": False, "error": "paths may not leave the folder or touch hidden files"}
    target = os.path.realpath(os.path.join(root, *parts))
    if os.path.commonpath([root, target]) != root:
        return {"ok": False, "error": "that path leaves the granted folder"}
    if op != "LIST" and cs.is_protected(os.path.basename(target)):
        return {"ok": False, "error": "that file name is protected"}
    if op == "READ":
        if not os.path.isfile(target) or os.path.getsize(target) > MAX_FILE:
            return {"ok": False, "error": "no such file, or it is larger than 1 MB"}
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            return {"ok": True, "status": 200, "body": f.read()}
    if op == "LIST":
        if not os.path.isdir(target):
            return {"ok": False, "error": "no such folder"}
        names = sorted(n + ("/" if os.path.isdir(os.path.join(target, n)) else "") for n in os.listdir(target)
                       if not n.startswith("."))[:MAX_LIST]
        return {"ok": True, "status": 200, "body": json.dumps(names)}
    if op == "WRITE":
        text = b.get("text")
        if mode != "write":
            return {"ok": False, "error": "this folder was granted read-only"}
        if not parts or not isinstance(text, str) or len(text.encode("utf-8")) > MAX_FILE:
            return {"ok": False, "error": "give a file path and text up to 1 MB"}
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(text)
        return {"ok": True, "status": 200, "body": "written"}
    return {"ok": False, "error": "unsupported file operation"}


def make_broker(grants, speak=None):
    """broker(call) for one capability run. `grants` are the normalised, approved strings from the registry."""
    grants, err = parse_grants(list(grants))
    hosts = {g.split(":")[1]: ("write" if g.endswith(":write") else "read") for g in grants if g.startswith("web:")}
    folders = [(g.split(":", 2)[1], g.split(":", 2)[2]) for g in grants if g.startswith("files:")]
    counts = {"audio": 0, "speech": 0}

    def broker(call):
        svc = str(call.get("service", ""))
        try:
            if err:
                return {"ok": False, "error": "this capability's grants are no longer valid"}
            if svc in service_api.PROVIDERS:
                granted, _ = service_api.parse_services([g for g in grants if g.startswith(svc + ":")])
                return service_api.handle_call(granted, call)
            if svc == "web" and hosts:
                return _web(hosts, call)
            if svc == "files" and folders:
                return _files(folders, call)
            if svc == "audio" and "audio:play" in grants:
                if counts["audio"] >= MAX_AUDIO_PER_RUN:
                    return {"ok": False, "error": "too many sounds in one run"}
                r = _audio(call)
                counts["audio"] += bool(r["ok"])
                return r
            if svc == "speech" and "speech:say" in grants:
                text = str((call.get("body") or {}).get("text", "")).replace("\0", " ").strip()
                if not text or len(text) > MAX_SPEECH or speak is None or counts["speech"] >= MAX_SPEECH_PER_RUN:
                    return {"ok": False, "error": "nothing to say, too long, or too many messages"}
                counts["speech"] += 1
                speak(text)
                return {"ok": True, "status": 200, "body": "spoken"}
            return {"ok": False, "error": f"this capability was not granted {svc!r}"}
        except Exception as e:
            return {"ok": False, "error": f"{svc} request failed ({type(e).__name__}: {str(e)[:100]})"}
    return broker
