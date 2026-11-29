"""Native features: modules added to Aurora through an approved architecture change, loaded in-process.

A feature is a file in jarvis_ui/features/ that defines
    FEATURE = {"name": "...", "description": "...", "route": fn(text, plus) -> bool, "start": fn(plus) -> None}
(route and start are both optional). It is loaded only if its sha256 equals the hash recorded when the user approved it,
and it is switched off automatically after repeated crashes. This file is protected Aurora core: proposals cannot edit it.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import sysconfig
import tempfile
import threading
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_DIR = os.path.join(BASE, "jarvis_ui", "features")
REGISTRY = os.path.join(BASE, "memory", "features.json")
FEATURE_PREFIX = "jarvis_ui/features/"
MAX_CRASHES = 3
DATA_ROOT = os.path.join(BASE, "memory", "features_data")      # each feature may write only inside DATA_ROOT/<its name>/
_NAME = re.compile(r"^[a-z][a-z0-9_]{2,30}$")


# ---- runtime tripwire ----------------------------------------------------------------------------------------------
# Native features run inside Aurora's process, so this is NOT a sandbox: it is an audit hook that refuses the dangerous
# operations a feature file performs itself (or through a library it calls): starting programs, network sockets, ctypes,
# exec/compile, tracing, writing outside its own data folder, reading credential-like files. Code in Aurora's own modules
# that a feature calls (speaking, the display) is judged as Aurora code. Anything that must be contained for real belongs
# in a sandboxed capability instead. A refused operation raises PermissionError, which counts as a crash of that feature.
_ACTIVE = {}                    # normalised feature file path -> feature name
_HOOKED = False
_FRAME_CACHE = {}
_TRANSPARENT = tuple(os.path.normcase(os.path.abspath(p)) for p in {
    sysconfig.get_paths().get("stdlib", ""), sysconfig.get_paths().get("platstdlib", ""),
    sysconfig.get_paths().get("purelib", ""), sysconfig.get_paths().get("platlib", "")} if p)
_DENY_ALWAYS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                "socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname",
                "urllib.Request", "ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function", "sys.settrace", "sys.setprofile",
                "sys.monitoring.register_callback", "os.startfile"}
_DENY_DIRECT = {"exec", "compile"}                              # only when the feature file itself calls them
_PATH_WRITES = {"os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.symlink", "os.link", "os.truncate", "os.chmod",
                "os.chown", "shutil.copyfile", "shutil.move", "shutil.rmtree", "os.utime"}
_SECRET_FILE = re.compile(r"(api_?key|token|\.env|contacts|id_rsa|id_ed25519|credential|password|cookie|web_keys|"
                          r"(?<![a-z])pin(?![a-z])|\.pem|\.key|secret|safeguard_model|cowork_model|face)", re.I)
_WRITE_FLAGS = getattr(os, "O_WRONLY", 1) | getattr(os, "O_RDWR", 2) | getattr(os, "O_CREAT", 64) | \
    getattr(os, "O_APPEND", 1024) | getattr(os, "O_TRUNC", 512)


def _fname(code):
    n = _FRAME_CACHE.get(code)
    if n is None:
        n = _FRAME_CACHE[code] = os.path.normcase(os.path.abspath(code.co_filename)) if not code.co_filename.startswith("<") else ""
    return n


def _feature_in_control(direct=False):
    """Name of the feature whose own code is making this call, else None."""
    f = sys._getframe(2)
    for _ in range(300):
        if f is None:
            return None
        n = _fname(f.f_code)
        if n in _ACTIVE:
            return _ACTIVE[n]
        if direct or (n and not n.startswith(_TRANSPARENT)):     # a core module (or direct call): it decides, not the feature
            return None
        f = f.f_back
    return None


def _inside(path, folder):
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    return path == folder or path.startswith(folder.rstrip("\\/") + os.sep)


def _writable(name, path):
    real = os.path.realpath(path)
    return _inside(real, os.path.join(DATA_ROOT, name)) or _inside(real, os.path.realpath(tempfile.gettempdir()))


def _audit(event, args):
    if not _ACTIVE:
        return
    if event in _DENY_ALWAYS:
        name = _feature_in_control()
        if name:
            raise PermissionError(f"feature {name} may not use {event}")
    elif event in _DENY_DIRECT:
        name = _feature_in_control(direct=True)
        if name:
            raise PermissionError(f"feature {name} may not use {event}")
    elif event == "open" or event in _PATH_WRITES:
        path = args[0] if args else None
        if isinstance(path, int) or path is None:
            return
        name = _feature_in_control()
        if not name:
            return
        try:
            p = os.fsdecode(path)
        except Exception:
            return
        if event == "open":
            mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0) or 0
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(flags & _WRITE_FLAGS)
            if writing and not _writable(name, p):
                raise PermissionError(f"feature {name} may only write inside memory/features_data/{name}/")
            if not writing and _SECRET_FILE.search(os.path.basename(p)):
                raise PermissionError(f"feature {name} may not read {os.path.basename(p)}")
        else:
            targets = [a for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))]
            for a in targets:
                if not _writable(name, os.fsdecode(a)):
                    raise PermissionError(f"feature {name} may only change files inside memory/features_data/{name}/")


def _arm(name, path):
    global _HOOKED
    _ACTIVE[os.path.normcase(os.path.abspath(path))] = name
    os.makedirs(os.path.join(DATA_ROOT, name), exist_ok=True)
    if not _HOOKED:
        sys.addaudithook(_audit)
        _HOOKED = True


def load_registry():
    try:
        with open(REGISTRY, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_registry(reg):
    os.makedirs(os.path.dirname(REGISTRY), exist_ok=True)
    tmp = REGISTRY + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, sort_keys=True)
    os.replace(tmp, REGISTRY)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def feature_name(rel):
    """'jarvis_ui/features/context_engine.py' -> 'context_engine', or None if it is not a feature file."""
    rel = rel.replace("\\", "/")
    if not rel.startswith(FEATURE_PREFIX) or not rel.endswith(".py") or rel.count("/") != 2:
        return None
    stem = rel[len(FEATURE_PREFIX):-3]
    return stem if _NAME.match(stem) else None


def register(rels, description=""):
    """Record the hash of each feature file that was just integrated. -> [names]"""
    reg, names = load_registry(), []
    for rel in rels:
        name = feature_name(rel)
        if name:
            reg[name] = {"file": rel, "sha256": file_hash(os.path.join(BASE, *rel.split("/"))), "enabled": True,
                         "crashes": 0, "description": description[:200], "installed": time.strftime("%Y-%m-%d %H:%M:%S")}
            names.append(name)
    save_registry(reg)
    return names


def unregister(names):
    reg = load_registry()
    for n in names:
        reg.pop(n, None)
    save_registry(reg)


class FeatureRegistry:
    def __init__(self, plus):
        self.p = plus
        self._mods = {}
        self._lock = threading.Lock()
        self._started = False

    def _log(self, text):
        try:
            self.p.log(f"FEATURE: {text}")
        except Exception:
            pass

    def _module(self, name, entry):
        """The verified module, or None. Never imports a file whose hash differs from what the user approved."""
        if name in self._mods:
            return self._mods[name]
        path = os.path.join(BASE, *str(entry.get("file", "")).split("/"))
        if feature_name(str(entry.get("file", ""))) != name or not os.path.isfile(path):
            return None
        if file_hash(path) != entry.get("sha256"):
            self._log(f"{name} changed since it was approved; not loading it")
            return None
        spec = importlib.util.spec_from_file_location(f"aurora_feature_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        _arm(name, path)
        mod.DATA_DIR = os.path.join(DATA_ROOT, name)              # the only place the feature may write
        spec.loader.exec_module(mod)
        feat = getattr(mod, "FEATURE", None)
        if not isinstance(feat, dict):
            raise ValueError("no FEATURE dict")
        self._mods[name] = feat
        return feat

    def _crash(self, name, err):
        reg = load_registry()
        if name in reg:
            reg[name]["crashes"] = int(reg[name].get("crashes", 0)) + 1
            if reg[name]["crashes"] >= MAX_CRASHES:
                reg[name]["enabled"] = False
                self._log(f"{name} was switched off after {MAX_CRASHES} crashes")
            try:
                save_registry(reg)
            except OSError:
                pass
        self._mods.pop(name, None)
        self._log(f"{name} crashed: {type(err).__name__}: {err}")

    def _enabled(self):
        return [(n, e) for n, e in load_registry().items() if isinstance(e, dict) and e.get("enabled")]

    def ensure_started(self, only=None):
        """Load every enabled feature and call its start(plus) once, each in its own thread."""
        with self._lock:
            if self._started and only is None:
                return
            if only is None:
                self._started = True
        for name, entry in self._enabled():
            if only is not None and name not in only:
                continue
            try:
                feat = self._module(name, entry)
            except Exception as e:
                self._crash(name, e)
                continue
            start = (feat or {}).get("start")
            if callable(start):
                threading.Thread(target=self._guard, args=(name, start), daemon=True).start()

    def _guard(self, name, fn, *args):
        try:
            return fn(self.p, *args) if not args else fn(*args)
        except Exception as e:
            self._crash(name, e)
            return False

    def route(self, text):
        """True if a feature handled the sentence."""
        for name, entry in self._enabled():
            try:
                feat = self._module(name, entry)
            except Exception as e:
                self._crash(name, e)
                continue
            fn = (feat or {}).get("route")
            if callable(fn) and self._guard(name, fn, text, self.p):
                return True
        return False

    def describe(self):
        reg = load_registry()
        if not reg:
            return "I haven't added any native features yet."
        return "Features: " + ", ".join(f"{n} ({'on' if e.get('enabled') else 'off'})" for n, e in sorted(reg.items())) + "."

    def set_enabled(self, name, on):
        reg = load_registry()
        if name not in reg:
            return f"I don't have a feature called {name}."
        reg[name]["enabled"], reg[name]["crashes"] = bool(on), 0
        save_registry(reg)
        self._mods.pop(name, None)
        if on:
            self.ensure_started(only={name})
        return f"{name} is {'on' if on else 'off'}."
