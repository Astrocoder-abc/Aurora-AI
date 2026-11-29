"""
Self-Evolution Engine: Aurora writes, security-checks and installs new capabilities when you ask for them.

Voice:
  "Aurora, learn to flip a coin"  /  "evolve a capability that lists my newest GitHub issues"
  "approve capability" / "reject capability" / "retry capability review" / "capability status"
  "list capabilities" / "remove capability coin_flip"
  "connect github" / "disconnect github" / "connected services"

Flow: request -> detect (do I already have it?) -> generate -> local scan -> Safeguard review -> isolated test
(OS sandbox) -> security decision -> YOUR spoken approval -> install -> capability registry.
Every security step lives in code_security.vet_generated_code / integrate and capability_sandbox; this module never
approves anything by itself.

A capability is a small package (capability.py + helper modules + tests, up to 8 files) in memory/capabilities/NAME/.
  * Declared PERMISSIONS (filesystem/subprocess) are enforced by the OS sandbox, not just scanned.
  * Third-party DEPENDENCIES are installed as wheels only (no setup.py ever runs) and hash-pinned at approval.
  * SERVICES ("github:read") give brokered API access through aurora_api; the code never sees a token.
Before every run all file hashes must match the registry and the local scan must still pass. Approval is only
accepted from the local voice/typed route: the LAN hub blocks these commands. With no verified sandbox on this
computer (see capability_sandbox) nothing is generated or run.
"""
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from jarvis_ui import architecture_changes
from jarvis_ui import capability_broker as broker
from jarvis_ui import capability_sandbox as sandbox
from jarvis_ui import code_security as cs
from jarvis_ui import feature_registry
from jarvis_ui import improvement_scanner
from jarvis_ui import service_api

BASE = cs.BASE
STORE_DIR = os.path.join(BASE, "memory", "capabilities")          # one folder per capability
DATA_DIR = os.path.join(BASE, "memory", "capability_data")        # private persistent folder ('filesystem' only)
REGISTRY = os.path.join(BASE, "memory", "capabilities.json")
MAX_CAPABILITIES, MAX_ATTEMPTS, TEST_TIMEOUT, RUN_TIMEOUT, OUT_CHARS = 25, 3, 40, 15, 600
MAX_FILES, MAX_FILE_CHARS = 8, 20000
_META = ("NAME", "DESCRIPTION", "TRIGGERS", "PERMISSIONS", "DEPENDENCIES", "SERVICES")
_OPTIONAL = ("SERVICES",)
# a trigger matching any of these would hijack ordinary or Aurora-management commands
BROAD_PROBES = ("hello", "what time is it", "open chrome", "play some music", "what's the weather", "yes", "stop",
                "set a timer for five minutes", "approve capability", "cowork status", "who are you", "thank you")
MAX_REPEAT, MAX_UNBOUNDED, MAX_MATCH_TEXT = 30, 3, 300
_SIMPLE = {"LITERAL", "NOT_LITERAL", "IN", "ANY", "CATEGORY"}
_REPEATS = {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}
_OK_OPS = _SIMPLE | _REPEATS | {"AT", "BRANCH", "SUBPATTERN"}


def regex_problem(pattern):
    """Triggers run in Aurora's own process, so only a small regex subset that cannot backtrack catastrophically is allowed:
    literals, classes, \\b anchors, alternation, optional groups and repeats of ONE character or class (bounded, at most
    MAX_UNBOUNDED unbounded). No groups repeated, backreferences, lookarounds or conditionals. -> '' or the reason."""
    try:
        import re._parser as sp
    except ImportError:                                      # Python < 3.11
        import sre_parse as sp
    try:
        tree = sp.parse(pattern)
    except (re.error, RecursionError, OverflowError) as e:
        return f"invalid regex ({e})"
    unbounded = [0]

    def has_repeat(pat):
        return any(str(op) in _REPEATS or (str(op) == "BRANCH" and any(has_repeat(b) for b in av[1]))
                   or (str(op) == "SUBPATTERN" and has_repeat(av[3])) for op, av in pat)

    def walk(pat):
        for op, av in pat:
            name = str(op)
            if name not in _OK_OPS:
                return f"{name.lower().replace('_', ' ')} is not allowed in triggers"
            if name == "BRANCH":
                for b in av[1]:
                    bad = walk(b)
                    if bad:
                        return bad
            elif name == "SUBPATTERN":
                bad = walk(av[3])
                if bad:
                    return bad
            elif name in _REPEATS:
                lo, hi, body = av
                hi = None if hi >= sp.MAXREPEAT else hi
                if hi is None:
                    unbounded[0] += 1
                elif hi > MAX_REPEAT or lo > MAX_REPEAT:
                    return f"repeat counts above {MAX_REPEAT} are not allowed"
                simple = len(body) == 1 and str(body[0][0]) in _SIMPLE
                if not simple and (hi is None or hi > 1 or has_repeat(body)):
                    return "only a single character or class may be repeated (an optional group is fine)"
                bad = walk(body)
                if bad:
                    return bad
        return ""
    bad = walk(tree)
    if not bad and unbounded[0] > MAX_UNBOUNDED:
        bad = f"more than {MAX_UNBOUNDED} unbounded repeats (* or +)"
    return bad


def trigger_matches(pattern, text):
    """Safe-regex match used by the router. A pattern that doesn't pass regex_problem never matches."""
    if regex_problem(pattern):
        return False
    try:
        return re.search(pattern, text[:MAX_MATCH_TEXT], re.I) is not None
    except re.error:
        return False
_PIP_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")

BUILD_SYS = (
    "You write ONE capability for the Aurora voice assistant as a small Python package. Output 2-8 files, each as\n"
    "### FILE: name.py\n<code>\n### END\nand nothing else. Required: capability.py (entry point) and at least one "
    "test_*.py; helper modules are allowed (lowercase names, no folders, no 'test' prefix).\n"
    "capability.py must start with module-level literals: NAME (snake_case, 3-30 chars), DESCRIPTION (one short "
    "sentence), TRIGGERS (1-5 specific regexes tested with re.search on the lowercase user sentence; never generic), "
    "PERMISSIONS (subset of 'filesystem','subprocess'; the OS enforces them; [] if none), DEPENDENCIES "
    "(pip package names of third-party modules, wheels only; [] preferred), SERVICES (grants, see below; [] if none), "
    "then `def run(text):` returning a short spoken answer string.\n"
    "Use the standard library. Your code runs in an OS sandbox with NO network, devices or files of the user. To do "
    "anything outside it use the injected module `import aurora_api` and declare the matching grant in SERVICES; the "
    "user sees and approves every grant. There is NO raw network: no sockets, no urllib/requests/http; all internet "
    "access goes through aurora_api.fetch with a web grant. NEVER implement sign-in, OAuth, tokens or API keys yourself:\n"
    "- 'github:read'/'github:write': aurora_api.json('github', 'GET', '/user/repos?per_page=5') (also .call -> "
    "{'status','body'}).\n"
    "- 'web:api.example.com' (add ':write' only to POST/PUT/PATCH/DELETE): aurora_api.fetch_json('https://api.example.com/x?y=1') "
    "or aurora_api.fetch(url, method, body) -> {'status','body'}; https only, that exact host, no redirects. If the API "
    "needs a key the user stores it in Aurora's web_keys.json: say so in DESCRIPTION, never ask for the key in code.\n"
    "- 'audio:play': aurora_api.play_tone(freq_hz, ms, volume) or aurora_api.play_wav(wav_bytes) (16-bit PCM WAV, <=20 s; "
    "build sounds with the stdlib wave/math modules, e.g. notes, chords, beeps, noise).\n"
    "- 'speech:say': aurora_api.say(text) speaks aloud (<=300 chars).\n"
    "- 'files:read:~/Folder' / 'files:write:~/Folder' (one folder inside the user's home, never hidden/system folders): "
    "aurora_api.read_file(rel), .write_file(rel, text), .list_dir(rel); no delete.\n"
    "aurora_api.data_dir() is a private persistent folder (needs 'filesystem'). Never touch environment variables, credentials, eval/exec, absolute "
    "paths, other processes or any Aurora file. Tests use unittest, import your modules directly (`from capability import "
    "run`) and MUST mock every aurora_api function they reach (tests run with no network, no devices, no files). "
    "When fixing errors output all files again in full.")


# ============================================================================
# FILE SET + METADATA (read with ast only - nothing is imported or executed before review)
# ============================================================================

def check_files(files):
    """Structure of a generated package -> '' or the reason it is unusable."""
    if "capability.py" not in files:
        return "capability.py is required"
    if not any(n.startswith("test_") for n in files):
        return "at least one test_*.py file is required"
    if len(files) > MAX_FILES:
        return f"at most {MAX_FILES} files"
    stdlib = getattr(sys, "stdlib_module_names", ())
    for name, body in files.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}\.py", name):
            return f"illegal file name {name!r} (lowercase module names only, no folders)"
        if len(body) > MAX_FILE_CHARS:
            return f"{name} is longer than {MAX_FILE_CHARS} characters"
        stem = name[:-3]
        if not name.startswith("test_") and name != "capability.py" and \
                (stem in stdlib or cs.is_protected(name) or stem == "aurora_api"):
            return f"module name {stem!r} clashes with a protected or standard module"
    return ""


def read_meta(src):
    """-> (meta dict of literals, has run()). Raises SyntaxError/ValueError on unusable source."""
    tree = ast.parse(src)
    meta = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and n.targets[0].id in _META:
            meta[n.targets[0].id] = ast.literal_eval(n.value)
    return meta, any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body)


def validate_meta(meta, has_run, existing=()):
    """-> (ok, reason, cleaned meta)"""
    if not has_run:
        return False, "capability.py needs a top-level def run(text)", None
    miss = [k for k in _META if k not in meta and k not in _OPTIONAL]
    if miss:
        return False, f"missing module-level {', '.join(miss)}", None
    name, desc = meta["NAME"], meta["DESCRIPTION"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{2,29}", name):
        return False, "NAME must be snake_case, 3-30 characters", None
    if cs.is_protected(name + ".py") or name in existing or name in getattr(sys, "stdlib_module_names", ()) \
            or name == "aurora_api":
        return False, f"NAME '{name}' is protected or already used", None
    if not isinstance(desc, str) or not 3 <= len(desc) <= 200:
        return False, "DESCRIPTION must be a short sentence", None
    trig = meta["TRIGGERS"]
    if not isinstance(trig, list) or not 1 <= len(trig) <= 5 or not all(isinstance(x, str) and 3 <= len(x) <= 80 for x in trig):
        return False, "TRIGGERS must be 1-5 regex strings of 3-80 characters", None
    for x in trig:
        bad = regex_problem(x)
        if bad:
            return False, f"trigger {x!r} rejected: {bad}", None
        if any(trigger_matches(x, p) for p in BROAD_PROBES):
            return False, f"trigger {x!r} is too broad; it matches ordinary commands", None
    perms, deps, services = meta["PERMISSIONS"], meta["DEPENDENCIES"], meta.get("SERVICES", [])
    if not isinstance(perms, list) or not all(isinstance(x, str) for x in perms):
        return False, "PERMISSIONS must be a list of strings", None
    if "network" in perms:
        return False, "there is no raw 'network' permission; declare SERVICES ['web:HOST'] and use aurora_api.fetch", None
    if not isinstance(deps, list) or len(deps) > 6 or not all(isinstance(x, str) and _PIP_NAME.fullmatch(x) for x in deps):
        return False, "DEPENDENCIES must be a short list of plain pip package names", None
    granted, err = broker.parse_grants(services)
    if err:
        return False, err, None
    return True, "", {"NAME": name, "DESCRIPTION": desc, "TRIGGERS": trig, "PERMISSIONS": perms, "DEPENDENCIES": deps,
                      "SERVICES": sorted(granted)}


# ============================================================================
# REGISTRY + FILE INTEGRITY (memory/capabilities.json: name -> entry with the approved hashes)
# ============================================================================

def load_registry():
    try:
        with open(REGISTRY, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict) and re.fullmatch(r"[a-z][a-z0-9_]{2,29}", str(k))} \
        if isinstance(data, dict) else {}


def save_registry(reg):
    os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
    tmp = REGISTRY + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1)
    os.replace(tmp, REGISTRY)


def _file_hash(path):
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _tree_hash(root):
    """One hash over every file (relative path + bytes) below root; '' if it doesn't exist."""
    if not os.path.isdir(root):
        return ""
    h = hashlib.sha256()
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            h.update(os.path.relpath(p, root).replace("\\", "/").encode() + b"\0" + (_file_hash(p) or "?").encode() + b"\0")
    return h.hexdigest()


MAX_LOCKED = 25
_canon = lambda n: re.sub(r"[-_.]+", "-", str(n)).lower()


def _pip(args, timeout=300):
    r = subprocess.run([sys.executable, "-m", "pip", *args, "--no-input", "--disable-pip-version-check"],
                       capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["pip failed"])[-1][:200]


def lock_from_report(report):
    """pip's resolver report -> sorted lock [{name, version, sha256}] covering EVERY package (transitive ones too).
    Refuses anything without a wheel file hash, so nothing unverifiable can be installed."""
    lock = []
    for item in report.get("install", []) if isinstance(report, dict) else []:
        md, info = item.get("metadata", {}), item.get("download_info", {})
        sha = ((info.get("archive_info") or {}).get("hashes") or {}).get("sha256")
        if not sha and str((info.get("archive_info") or {}).get("hash", "")).startswith("sha256="):
            sha = info["archive_info"]["hash"][7:]
        if not (md.get("name") and md.get("version") and sha and str(info.get("url", "")).split("?")[0].endswith(".whl")):
            return None, f"cannot lock {md.get('name', 'a package')}: no wheel with a published hash"
        lock.append({"name": _canon(md["name"]), "version": str(md["version"]), "sha256": sha})
    if not lock or len(lock) > MAX_LOCKED:
        return None, f"dependency set must have 1-{MAX_LOCKED} packages, not {len(lock)}"
    return sorted(lock, key=lambda x: x["name"]), ""


def resolve_lock(deps):
    """Resolve DEPENDENCIES (and everything they pull in) to exact versions + sha256 without installing. -> (lock, error)"""
    out = os.path.join(tempfile.mkdtemp(prefix="aurora_lock_"), "report.json")
    try:
        err = _pip(["install", "--dry-run", "--ignore-installed", "--only-binary=:all:", "--report", out, *deps])
        if err:
            return None, f"could not resolve dependencies: {err}"
        with open(out, "r", encoding="utf-8") as f:
            return lock_from_report(json.load(f))
    except (OSError, ValueError) as e:
        return None, f"could not resolve dependencies: {e}"
    finally:
        shutil.rmtree(os.path.dirname(out), ignore_errors=True)


def install_locked(target, lock):
    """Install EXACTLY the locked wheels: hashes required, no resolver, no extra packages. -> '' or the error."""
    req = os.path.join(os.path.dirname(target.rstrip("\\/")), "requirements.lock")
    with open(req, "w", encoding="utf-8") as f:
        f.write("".join(f"{x['name']}=={x['version']} --hash=sha256:{x['sha256']}\n" for x in lock))
    return _pip(["install", "--require-hashes", "--only-binary=:all:", "--no-deps", "--target", target, "-r", req])


def installed_set(target):
    """{name: version} of the packages physically present in a dependency folder (from their .dist-info)."""
    found = {}
    for d in os.listdir(target) if os.path.isdir(target) else []:
        if d.endswith(".dist-info") and "-" in d:
            n, v = d[:-len(".dist-info")].rsplit("-", 1)
            found[_canon(n)] = v
    return found


def lock_matches(target, lock):
    return installed_set(target) == {x["name"]: x["version"] for x in lock}


_ASK = re.compile(r"^(?:please\s+)?(?:evolve(?:\s+a\s+(?:new\s+)?capability)?(?:\s+(?:that|to|for))?|"
                  r"learn\s+(?:how\s+)?to|(?:add|create|build)\s+(?:yourself\s+)?a\s+(?:new\s+)?capability\s+(?:that|to|for))\s+(.{4,300})$")
_WORDS = lambda s: {w for w in re.findall(r"[a-z]{4,}", s.lower())}


class EvolutionEngine:
    def __init__(self, plus):
        self.p = plus
        self.busy = False
        self.pending = None            # {"desc", "files", "meta", "review"} waiting for approval or a review retry
        self.status = "idle"
        self._staging = None           # folder holding the exact files + dependencies that were tested
        self._lock = []                # exact, hashed dependency set that was reviewed and tested
        self._tested_deps_hash = ""
        self._reconcile()
        self.features = feature_registry.FeatureRegistry(plus)       # native features added through approved changes
        self.changes = architecture_changes.ArchitectureChanges(plus, self.features)
        self.improvements = improvement_scanner.ImprovementScanner(plus, self.changes)   # "find improvements" while away
        timer = threading.Timer(10, self.features.ensure_started)
        timer.daemon = True
        timer.start()

    # ---- helpers ---------------------------------------------------------------------------------------------
    def _say(self, text):
        self.p.voice.speak_now(text)

    def _card(self, text):
        self.status = text
        self.p.log(f"EVOLUTION: {text}")
        try:
            self.p.holo.show_info_card("Self-evolution", text)
        except Exception:
            pass

    def _path(self, name):
        path = os.path.realpath(os.path.join(STORE_DIR, name))
        return path if os.path.dirname(path) == os.path.realpath(STORE_DIR) else None

    def _drop_staging(self):
        if self._staging:
            shutil.rmtree(self._staging, ignore_errors=True)
            self._staging = None

    def find(self, text):
        """Registered capability whose trigger matches the sentence -> (name, entry) or None."""
        t = text.lower()
        for name, e in load_registry().items():
            for trig in e.get("triggers", []):
                if isinstance(trig, str) and trigger_matches(trig, t):
                    return name, e
        return None

    def _similar(self, desc):
        w = _WORDS(desc)
        for name, e in load_registry().items():
            v = _WORDS(e.get("description", "") + " " + name.replace("_", " "))
            if w and v and len(w & v) / min(len(w), len(v)) >= 0.6:
                return name
        return None

    # ---- request -> generate -> vet --------------------------------------------------------------------------
    def request(self, desc):
        v = self.p.voice
        if self.busy:
            return "I'm already working on a capability. Say capability status."
        if self.pending:
            return "A capability is waiting for you. Say approve capability, reject capability, or retry capability review."
        if v.client is None or not self.p.offline.online():
            return "I need the AI connection to build new capabilities, and I'm offline right now."
        ok, why = cs.Guard.text_ok(desc)
        if not ok:
            return f"I won't build that because {why}."
        reg = load_registry()
        if len(reg) >= MAX_CAPABILITIES:
            return f"I already have {MAX_CAPABILITIES} added capabilities. Remove one first."
        have = self._similar(desc)
        if have:
            return f"I already have a capability for that: {have}. Say remove capability {have} if you want a new one."
        if sandbox.verified_backend() is None:
            return sandbox.why_unavailable()
        self.busy = True
        threading.Thread(target=self._generate, args=(desc,), daemon=True).start()
        return "On it. I'll write it, security-check it and test it in the sandbox, then ask for your approval."

    def _vet(self, desc, files, meta):
        self._lock = []
        if meta["DEPENDENCIES"]:
            lock, err = resolve_lock(meta["DEPENDENCIES"])
            if err:
                return cs.Review(findings=[])._end(cs.REJECTED, err, "dependencies")
            self._lock = lock
        return cs.vet_generated_code(
            self.p.voice.client, f"{desc} (capability {meta['NAME']}: {meta['DESCRIPTION']})", files,
            permissions=meta["PERMISSIONS"], dependencies=[x["name"] for x in self._lock] or meta["DEPENDENCIES"],
            services=meta["SERVICES"], third_party="review", run_tests=self._isolated_test)

    def _generate(self, desc):
        connected = [s for s, ok in service_api.status().items() if ok]
        msgs = [{"role": "system", "content": BUILD_SYS},
                {"role": "user", "content": f"Capability to add: {desc}\nConnected services: {', '.join(connected) or 'none'}"}]
        result = "I couldn't produce a capability that passed the checks."
        try:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                self._card(f"Attempt {attempt}/{MAX_ATTEMPTS}: writing code...")
                reply = self.p.cowork._chat(msgs, 10000)
                msgs.append({"role": "assistant", "content": reply})
                files, meta = cs.parse_files(reply), None
                feedback = check_files(files) or None
                if feedback is None:
                    try:
                        raw, has_run = read_meta(files["capability.py"])
                        ok, why, meta = validate_meta(raw, has_run, load_registry())
                        feedback = None if ok else why
                    except (SyntaxError, ValueError) as e:
                        feedback = f"capability.py is not valid Python literals/syntax: {e}"
                if feedback is None:
                    self._card(f"Attempt {attempt}/{MAX_ATTEMPTS}: security review and sandbox test...")
                    rv = self._vet(desc, files, meta)
                    if rv.approved or rv.retryable:
                        self.pending = {"desc": desc, "files": files, "meta": meta, "review": rv}
                        result = self._announce(rv, meta)
                        return
                    if rv.stage == "integrity" or (rv.decision == cs.REVIEW_REQUIRED and rv.stage == "safeguard"):
                        result = f"I stopped: {rv.reason}."
                        return
                    feedback = f"{rv.decision}: {rv.reason}. Rewrite without it." if rv.stage != "test" else \
                        f"Your tests failed: {rv.reason}. Fix it and output all files in full."
                result = f"I couldn't produce a capability that passed the checks ({feedback[:120]})."
                msgs.append({"role": "user", "content": feedback})
        except Exception as e:
            result = f"Evolution error: {type(e).__name__}: {e}"
        finally:
            self.busy = False
            if self.pending is None:
                self._drop_staging()
            self._card(result)
            self._say(result)

    def _announce(self, rv, meta):
        if not rv.approved:
            return f"The security review couldn't finish ({rv.reason}). Nothing was installed. Say retry capability review."
        parts = [f"Permissions: {', '.join(meta['PERMISSIONS']) or 'none'}"]
        if meta["SERVICES"]:
            parts.append("it may ask Aurora to " + "; ".join(broker.describe(meta["SERVICES"])))
        if meta["DEPENDENCIES"]:
            extra = len(self._lock) - len(meta["DEPENDENCIES"])
            parts.append("packages: " + ", ".join(meta["DEPENDENCIES"]) + (f" plus {extra} they depend on" if extra > 0 else "")
                         + f", {len(self._lock)} locked to exact versions with hashes")
        missing = [k for k in dict.fromkeys(s.split(":")[0] for s in meta["SERVICES"])
                   if k in service_api.PROVIDERS and not service_api.connected(k)]
        tail = f" {', '.join(missing)} isn't connected yet; say connect {missing[0]} first." if missing else ""
        return (f"I wrote {meta['NAME']}: {meta['DESCRIPTION']} Security review approved and tests pass in the sandbox. "
                f"{'. '.join(parts)}.{tail} Say approve capability to install it, or reject capability.")

    def _isolated_test(self, files):
        """Tests of the generated package inside the OS sandbox with NO permissions (processes denied; there is never a network)."""
        self._drop_staging()
        root = self._staging = tempfile.mkdtemp(prefix="aurora_evolve_")
        for name, body in files.items():
            with open(os.path.join(root, name), "wb") as f:
                f.write(body.encode("utf-8"))
        if self._lock:
            deps = os.path.join(root, "_deps")
            err = install_locked(deps, self._lock) or ("" if lock_matches(deps, self._lock) else
                                                       "installed packages differ from the lock")
            if err:
                return False, f"dependency install failed: {err}"
            self._tested_deps_hash = _tree_hash(deps)           # exactly what the tests are about to run against
        r = sandbox.run("tests", root, timeout=TEST_TIMEOUT)
        if not r["ok"]:
            return False, r["error"]
        t = r["tests"] or {}
        return bool(t.get("ok")) and int(t.get("ran", 0)) > 0, str(t.get("output", ""))

    # ---- user decisions --------------------------------------------------------------------------------------
    def retry(self):
        pend = self.pending
        if not pend or pend["review"].approved or not pend["review"].retryable:
            return "There's no security review waiting to be retried."
        if self.busy:
            return "I'm busy right now."
        self.busy = True

        def work():
            try:
                rv = self._vet(pend["desc"], pend["files"], pend["meta"])
                pend["review"] = rv
                if rv.approved or rv.retryable:
                    text = self._announce(rv, pend["meta"])
                else:
                    self.pending, text = None, f"The review says {rv.decision}: {rv.reason}. Nothing was installed."
                    self._drop_staging()
            except Exception as e:
                text = f"Review error: {type(e).__name__}: {e}"
            finally:
                self.busy = False
            self._card(text)
            self._say(text)
        threading.Thread(target=work, daemon=True).start()
        return "Retrying the security review."

    def approve(self):
        pend = self.pending
        if not pend:
            return "There's no capability waiting for approval."
        if self.busy:
            return "I'm still checking it. Please wait."
        try:
            ok, msg = cs.integrate(pend["review"], pend["files"], True,
                                   lambda files: self._install(files, pend["meta"], pend["desc"]))
        except Exception as e:
            return f"I couldn't install it: {type(e).__name__}: {e}."
        if ok:
            self.pending = None
            self._drop_staging()
            self.p.log(f"EVOLUTION: installed {pend['meta']['NAME']}")
            return msg
        return f"I can't install it: {msg.replace('not integrated: ', '')}."

    def reject(self):
        had, self.pending = self.pending, None
        self._drop_staging()
        return "Discarded. Nothing was installed." if had else "There's nothing waiting."

    def _install(self, files, meta, desc):
        """Copies the tested files (never the tests) and the tested dependencies; records every hash in the registry."""
        name = meta["NAME"]
        pkg = self._path(name)
        if pkg is None or os.path.exists(pkg):
            raise ValueError("illegal or duplicate capability name")
        tmp = pkg + ".installing"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        try:
            for fname, body in files.items():
                if not fname.startswith("test_"):
                    with open(os.path.join(tmp, fname), "wb") as f:
                        f.write(body.encode("utf-8"))
            staged = os.path.join(self._staging or "", "_deps")
            if meta["DEPENDENCIES"]:
                if not os.path.isdir(staged) or not self._lock:
                    raise ValueError("the tested dependencies are gone; retry the review")
                if _tree_hash(staged) != self._tested_deps_hash or not lock_matches(staged, self._lock):
                    raise ValueError("the dependencies changed after they were tested; retry the review")
                shutil.copytree(staged, os.path.join(tmp, "_deps"))
                if _tree_hash(os.path.join(tmp, "_deps")) != self._tested_deps_hash:
                    raise ValueError("the dependency copy differs from the tested set")
            hashes = {n: _file_hash(os.path.join(tmp, n)) for n in os.listdir(tmp) if n != "_deps"}
            deps_hash = _tree_hash(os.path.join(tmp, "_deps"))
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        reg = load_registry()
        entry = {"description": meta["DESCRIPTION"], "request": desc[:200], "triggers": meta["TRIGGERS"],
                 "permissions": meta["PERMISSIONS"], "dependencies": meta["DEPENDENCIES"], "lock": self._lock,
                 "services": meta["SERVICES"], "files": hashes, "deps_hash": deps_hash, "decision": cs.APPROVED,
                 "installed": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:                                       # both succeed together or neither stays
            os.replace(tmp, pkg)
            save_registry(dict(reg, **{name: entry}))
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.rmtree(pkg, ignore_errors=True)
            try:
                save_registry(reg)                 # make sure the old registry is what's on disk
            except Exception:
                pass
            raise
        return f"Installed {name}. Try: {meta['DESCRIPTION']}"

    def _reconcile(self):
        """After a crash: delete half-installed folders and package folders the registry doesn't know."""
        try:
            known = set(load_registry())
            for n in os.listdir(STORE_DIR) if os.path.isdir(STORE_DIR) else []:
                p = os.path.join(STORE_DIR, n)
                if os.path.isdir(p) and (n.endswith(".installing") or (n not in known and os.path.isfile(os.path.join(p, "capability.py")))):
                    shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass

    def remove(self, name):
        if self.pending or self.busy:
            return "Finish or reject the pending capability first."
        reg = load_registry()
        if name not in reg:
            return f"I don't have a capability called {name}."
        reg.pop(name)
        save_registry(reg)                          # registry first: a leftover folder is never run and is cleaned up
        pkg = self._path(name)
        if pkg and os.path.isdir(pkg):
            shutil.rmtree(pkg, ignore_errors=True)
        legacy = self._path(name + ".py")
        if legacy and os.path.isfile(legacy):
            os.remove(legacy)
        return f"Removed {name}. Its private data folder was kept; delete memory/capability_data/{name} to erase it."

    # ---- running installed capabilities ----------------------------------------------------------------------
    def _verify(self, name, entry):
        """Every installed byte must match what was approved. -> (code_dir, entry_file, problem)"""
        if "files" in entry:
            pkg = self._path(name)
            if pkg is None or not os.path.isdir(pkg):
                return None, None, f"The capability {name} is missing."
            hashes, entry_file, code_dir = entry["files"], "capability.py", pkg
            if {n for n in os.listdir(pkg) if n not in ("_deps", "__pycache__")} != set(hashes):
                return None, None, f"I won't run {name}: its files differ from what you approved."
            deps = os.path.join(pkg, "_deps")
            if _tree_hash(deps) != entry.get("deps_hash", ""):
                return None, None, f"I won't run {name}: its packages changed since you approved it."
            if entry.get("lock") and not lock_matches(deps, entry["lock"]):
                return None, None, f"I won't run {name}: its packages differ from the locked versions."
        else:                                                   # single-file capability from the first version
            entry_file, code_dir = name + ".py", os.path.realpath(STORE_DIR)
            hashes = {entry_file: entry.get("sha256")}
        for n, h in hashes.items():
            if _file_hash(os.path.join(code_dir, n)) != h:
                return None, None, f"I won't run {name}: its file changed since you approved it."
        stems = {os.path.splitext(n)[0] for n in hashes}
        for n in hashes:
            with open(os.path.join(code_dir, n), "r", encoding="utf-8") as f:
                src = f.read()
            blocks = [x for x in cs.local_scan({n: src}, permissions=entry.get("permissions", []),
                                               dependencies=entry.get("dependencies", []), local_mods=stems)
                      if x["severity"] == "block"]
            if blocks:
                return None, None, f"I won't run {name}: {blocks[0]['detail']}."
        return code_dir, entry_file, ""

    def run_capability(self, name, entry, text):
        """Verify, then run inside the OS sandbox with exactly the approved permissions. -> spoken result"""
        code_dir, entry_file, problem = self._verify(name, entry)
        if problem:
            return problem
        perms = [p for p in entry.get("permissions", []) if p in cs.PERMISSIONS]
        grants = [g for g in entry.get("services", []) if isinstance(g, str)]
        r = sandbox.run("capability", code_dir, entry=entry_file, text=text[:500], perms=perms,
                        services=sorted({g.split(":")[0] for g in grants}),
                        broker=broker.make_broker(grants, speak=self._say) if grants else None,
                        data_dir=os.path.join(DATA_DIR, name) if "filesystem" in perms else None, timeout=RUN_TIMEOUT)
        if not r["ok"]:
            return f"{name} failed: {r['error'][:150]}"
        return (r["result"].strip() or "Done.")[:OUT_CHARS]

    # ---- services --------------------------------------------------------------------------------------------
    def connect(self, service):
        def show(msg):
            self._card(msg)
            self._say(msg)
        threading.Thread(target=lambda: self._say(service_api.connect(service, show)), daemon=True).start()
        return "Starting the sign-in."

    # ---- voice / typed routing -------------------------------------------------------------------------------
    def route(self, text):
        """True if handled (and spoken)."""
        t = re.sub(r"\s+", " ", text.lower().strip().rstrip(".!?"))
        say = self.p._say
        self.features.ensure_started()
        if self.changes.route(t) or self.improvements.route(t):                    # architecture changes: develop / approve change / features / roll back
            return True
        if re.fullmatch(r"(?:approve|install|accept)(?: the| this| my)?(?: new)? capability", t):
            say(self.approve())
        elif re.fullmatch(r"(?:reject|discard|cancel|decline)(?: the| this)?(?: new)? capability", t):
            say(self.reject())
        elif re.fullmatch(r"retry(?: the)?(?: capability)?(?: security)? review", t):
            say(self.retry())
        elif re.fullmatch(r"(?:capability|evolution) status", t):
            say(self.status if self.busy else "Evolution is idle." if not self.pending else
                "A capability is waiting for your approval.")
        elif re.fullmatch(r"(?:list|show)(?: my| the)?(?: added| new)? capabilities|what capabilities (?:do you|have you).*", t):
            reg = load_registry()
            say(("I've added: " + ", ".join(reg) + ".") if reg else "I haven't added any capabilities yet.")
        elif (m := re.fullmatch(r"(?:remove|delete|uninstall) capability ([a-z0-9_ ]{3,30})", t)):
            say(self.remove(m.group(1).strip().replace(" ", "_")))
        elif (m := re.fullmatch(r"connect(?: to)? ([a-z]+)", t)) and m.group(1) in service_api.PROVIDERS:
            say(self.connect(m.group(1)))
        elif (m := re.fullmatch(r"disconnect(?: from)? ([a-z]+)", t)) and m.group(1) in service_api.PROVIDERS:
            say("Disconnected." if service_api.disconnect(m.group(1)) else "It wasn't connected through sign-in.")
        elif re.fullmatch(r"(?:connected services|service status)", t):
            say(", ".join(f"{s} {'connected' if ok else 'not connected'}" for s, ok in service_api.status().items()) + ".")
        elif (m := _ASK.match(t)):
            say(self.request(m.group(1).strip()))
        else:
            hit = self.find(t)
            if not hit:
                return self.features.route(t)            # normalised lower-case sentence
            name, entry = hit
            self.p.log(f"EVOLUTION: running {name}")
            threading.Thread(target=lambda: self._say(self.run_capability(name, entry, text)), daemon=True).start()
        return True
