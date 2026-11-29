"""
Service API access for capabilities (GitHub etc.) WITHOUT giving generated code any credentials.

Aurora owns the sign-in (OAuth device flow, or a token file next to api_key.txt: github_token.txt). A sandboxed
capability asks `aurora_api.call("github", "GET", "/user/repos")`; this module, running in Aurora (outside the
sandbox), checks the capability's approved grant, pins the host, attaches the token and returns only the response.
  * grants are "service:read" (GET/HEAD) or "service:write" (all methods), shown to you before you approve
  * host is fixed per provider; paths are validated; redirects to other hosts are refused; size/time limited
  * tokens never enter the sandbox, the Safeguard prompt, logs or responses
Stdlib only.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from jarvis_ui import code_security as cs

TOKENS = os.path.join(cs.BASE, "memory", "service_tokens.json")
MAX_BODY, MAX_RESPONSE, HTTP_TIMEOUT = 50_000, 1_000_000, 15
PROVIDERS = {
    "github": {"name": "GitHub", "host": "api.github.com", "token_file": "github_token.txt",
               "client_id_file": "github_client_id.txt", "scope": "read:user repo",
               "device_url": "https://github.com/login/device/code",
               "token_url": "https://github.com/login/oauth/access_token"}}
_PATH = re.compile(r"/[A-Za-z0-9._~!$&'()*+,;=:@%/-]*(?:\?[A-Za-z0-9._~!$&'()*+,;=:@%/?-]*)?")


# ---- token store -----------------------------------------------------------------------------------------------

def _load():
    try:
        with open(TOKENS, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(data):
    os.makedirs(os.path.dirname(TOKENS), exist_ok=True)
    tmp = TOKENS + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, TOKENS)


def token(service):
    """Stored OAuth token, else the contents of <service>_token.txt, else None. Only the broker calls this."""
    prov = PROVIDERS.get(service)
    if not prov:
        return None
    tok = (_load().get(service) or {}).get("token")
    if tok:
        return tok
    return cs.read_config(prov["token_file"], "") or None


def connected(service):
    return token(service) is not None


def status():
    return {s: connected(s) for s in PROVIDERS}


def disconnect(service):
    data = _load()
    had = data.pop(service, None) is not None
    _save(data)
    return had


# ---- grants ----------------------------------------------------------------------------------------------------

def parse_services(items):
    """['github:read', 'github:write'] -> ({'github': 'write'}, '') or ({}, error). Highest grant per service wins."""
    out = {}
    if not isinstance(items, list) or len(items) > 4:
        return {}, "SERVICES must be a short list like ['github:read']"
    for x in items:
        m = re.fullmatch(r"([a-z]+):(read|write)", x) if isinstance(x, str) else None
        if not m or m.group(1) not in PROVIDERS:
            return {}, f"unknown service grant {x!r}; known services: {', '.join(PROVIDERS)} (use name:read or name:write)"
        if out.get(m.group(1)) != "write":
            out[m.group(1)] = m.group(2)
    return out, ""


# ---- brokered request ------------------------------------------------------------------------------------------

class _SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc:
            return None                                         # never follow a redirect to another host
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _send(method, url, headers, data):
    """-> (status, text). Replaceable in tests."""
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(_SameHost).open(req, timeout=HTTP_TIMEOUT) as r:
            return r.status, r.read(MAX_RESPONSE).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(MAX_RESPONSE).decode("utf-8", "replace")


def handle_call(granted, call):
    """One brokered request from a sandboxed capability -> {"ok", "status", "body"} or {"ok": False, "error"}."""
    try:
        service, method = str(call.get("service", "")), str(call.get("method", "GET")).upper()
        path, body = call.get("path", ""), call.get("body")
        if service not in granted:
            return {"ok": False, "error": f"this capability was not granted access to {service!r}"}
        if method not in ("GET", "HEAD") and granted[service] != "write":
            return {"ok": False, "error": f"{method} needs {service}:write, which was not granted"}
        if method not in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
            return {"ok": False, "error": "unsupported method"}
        if not isinstance(path, str) or len(path) > 300 or not _PATH.fullmatch(path) or ".." in path.split("?")[0].split("/") \
                or "//" in path.split("?")[0]:
            return {"ok": False, "error": "invalid path"}
        tok = token(service)
        if not tok:
            return {"ok": False, "error": f"{PROVIDERS[service]['name']} is not connected; say connect {service}"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            if len(data) > MAX_BODY:
                return {"ok": False, "error": "request body too large"}
        headers = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json" if service == "github"
                   else "application/json", "User-Agent": "Aurora-Assistant", "Content-Type": "application/json"}
        status_code, text = _send(method, f"https://{PROVIDERS[service]['host']}{path}", headers, data)
        return {"ok": True, "status": status_code, "body": text.replace(tok, "[redacted]")}
    except Exception as e:
        return {"ok": False, "error": f"service request failed ({type(e).__name__})"}


def make_broker(granted):
    return lambda call: handle_call(granted, call)


# ---- sign-in (OAuth device flow: needs only a public client id, no client secret) ------------------------------

def _post_form(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), method="POST",
                                 headers={"Accept": "application/json", "User-Agent": "Aurora-Assistant"})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
        return json.loads(r.read(100_000).decode("utf-8", "replace"))


def connect(service, show, post=_post_form, sleep=time.sleep):
    """Device-flow sign-in. show(text) tells the user the code; returns a spoken result. Run in a background thread."""
    prov = PROVIDERS.get(service)
    if not prov:
        return f"I don't know a service called {service}."
    if connected(service):
        return f"{prov['name']} is already connected. Say disconnect {service} to remove it."
    client_id = cs.read_config(prov["client_id_file"], "")
    if not client_id:
        return (f"To connect {prov['name']}, put your OAuth app's client ID in {prov['client_id_file']}, "
                f"or a personal access token in {prov['token_file']}, next to api_key.txt.")
    try:
        d = post(prov["device_url"], {"client_id": client_id, "scope": prov["scope"]})
        show(f"Open {d['verification_uri']} and enter the code {d['user_code']}")
        interval, deadline = int(d.get("interval", 5)), time.monotonic() + int(d.get("expires_in", 600))
        while time.monotonic() < deadline:
            sleep(interval)
            r = post(prov["token_url"], {"client_id": client_id, "device_code": d["device_code"],
                                         "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
            if r.get("access_token"):
                data = _load()
                data[service] = {"token": r["access_token"], "connected": time.strftime("%Y-%m-%d %H:%M:%S")}
                _save(data)
                return f"{prov['name']} is connected."
            err = r.get("error")
            if err == "slow_down":
                interval += 5
            elif err != "authorization_pending":
                return f"{prov['name']} sign-in stopped: {err or 'unknown error'}."
        return f"{prov['name']} sign-in timed out."
    except Exception as e:
        return f"{prov['name']} sign-in failed ({type(e).__name__})."
