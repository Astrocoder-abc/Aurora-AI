"""Architecture changes: Aurora reads its own code, designs a change that spans several files, tests it, fixes it, and
applies it only after the user approves.

    request -> inspect architecture -> pick modules + integration points -> design + edit several files in a scratch copy
    -> Guardian (local scan + Safeguard on the diff) -> run Aurora's whole test suite in the OS sandbox and compare with
    the same run on the unmodified code -> fix and retest (up to MAX_ROUNDS) -> proposal -> user approval -> backup,
    atomic apply, rollback on any failure.

The Guardian, sandbox, broker and every protected file are outside what a proposal may touch (code_security.is_protected).
Brand-new capabilities with no need to change Aurora itself still go through evolution_engine. This file is protected core.
"""
import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time

from jarvis_ui import capability_sandbox as sandbox
from jarvis_ui import code_security as cs
from jarvis_ui import feature_registry as features

BASE = cs.BASE
STORE = os.path.join(BASE, "memory", "change_proposals")
BACKUPS = os.path.join(BASE, "memory", "change_backups")
SKIP_DIRS = {".git", "__pycache__", "memory", "diagnostic_reports", ".venv", "venv", "node_modules", "build", "dist"}
ALLOWED_EXT = {".py", ".md"}
# Capacity limits are generous safety valves against runaway loops, not design limits. Security gates (protected files, Guardian,
# sandboxed tests, your approval) are unchanged.
MAX_FILES, MAX_ROUNDS, MAX_FILE_BYTES = 500, 10, 4_000_000
MAX_CONTEXT_CHARS, MAX_MAP_CHARS, MAX_COPY_BYTES = 400_000, 80_000, 200_000_000
MAX_READS, MAX_READ_CHARS = 40, 250_000       # extra files the model may ask to read while designing
# Integration points that ARE editable by a proposal, under stricter rules and the stronger "approve protected change" phrase.
INTEGRATION_FILES = ("main.py", "jarvis_ui/aurora_plus.py", "requirements.txt", "test_aurora.py")
_SECURITY_LINE = re.compile(r"HUB_BLOCKED|_origin|evolution|guard|safeguard|SECRETS|code_security|feature_registry|"
                            r"architecture_changes|\.features|\.changes|capability_sandbox|capability_broker", re.I)
CHECK_TIMEOUT = 3600
PERMISSIONS = ("filesystem", "subprocess")        # what edited core code may use; Safeguard still judges every change

PLAN_SYS = (
    "You are the architect of Aurora, a voice assistant. You get a request and a map of Aurora's modules "
    "(editable ones can be changed, PROTECTED ones never can). Decide which existing modules matter and where the new "
    "behaviour should plug in. Reply with JSON only: {\"summary\": one sentence, \"modules\": [the relative paths of "
    "existing files to read], \"integration_points\": [short strings], \"approach\": short paragraph, \"complex\": true when "
    "the work needs 3+ new files or any file over ~300 lines, \"build\": [for complex work only, NEW files in build "
    "order: {\"path\", \"purpose\", \"exports\": [\"name(args) -> result\"], \"depends_on\": [paths]}; include a "
    "test_<name>.py last]}. New features "
    "normally go in a new file jarvis_ui/features/<name>.py (see feature_registry.py in the map); prefer that to editing "
    "large existing modules.")

IMPL_SYS = (
    "You are Aurora's engineer. Implement the request as a change set over the files shown. Output ONLY these blocks:\n"
    "### DESIGN\n<what you built, which files, how it plugs in, in plain words>\n### END\n"
    "For a NEW file or a full rewrite:  ### FILE: path/to/file.py\n<complete file>\n### END\n"
    "For a change to an EXISTING file (preferred; old text must match EXACTLY ONCE):\n"
    "### EDIT: path/to/file.py\n<<<<<<< OLD\n<exact old text>\n=======\n<new text>\n>>>>>>> NEW\n### END\n"
    "(several OLD/NEW pairs per EDIT block are fine).\nRules:\n"
    "- Any number of files, only .py or .md (plus requirements.txt). NEVER edit a PROTECTED security file (Guardian, sandbox, "
    "broker, evolution/change engines, feature registry). main.py and jarvis_ui/aurora_plus.py (integration points) may be "
    "edited but never lines about the hub block list, guard, evolution, features or changes; test_aurora.py and requirements.txt "
    "may only get ADDED lines. If the request truly cannot work without changing a security file, output only "
    "### NEEDS_PROTECTED_CHANGE\n<which file and why>\n### END.\n"
    "- A native feature (jarvis_ui/features/<name>.py) runs under a tripwire: it may not start programs, open sockets, use "
    "ctypes/exec/compile, read credential-like files, or write anywhere except its DATA_DIR (a module variable). Use "
    "aurora's own modules for speech/display and put persistent data in DATA_DIR.\n"
    "- The architecture map is static analysis; it can miss dynamic wiring (getattr, monkeypatches, callbacks). To look at "
    "anything else, output only lines like '### READ: path' or '### READ: path:120-260' (as often as you need) and I will send them.\n"
    "- A new feature is a module jarvis_ui/features/<snake_name>.py defining FEATURE = {\"name\", \"description\", "
    "\"route\": fn(text, plus) -> bool (True when it handled the sentence; speak with plus._say(text)), \"start\": "
    "fn(plus) -> None (optional; may start background threads)}. It runs in Aurora's process after the user approves it.\n"
    "- Keep every existing behaviour, visual and Easter egg unless the request says otherwise. Standard library only unless "
    "a package is already imported elsewhere. No eval/exec/ctypes, no os.system, no secrets, no raw sockets.\n"
    "- Add unit tests as a new file test_<name>.py (unittest, stdlib, no hardware, no network) that run offline.\n"
    "- Name files by what they do. Prefer extending an existing module over adding another one.")

_DESIGN = re.compile(r"^### DESIGN\s*\n(.*?)^### END\s*$", re.M | re.S)
_FILE = re.compile(r"^### FILE:\s*(.+?)\s*\n(.*?)^### END\s*$", re.M | re.S)
_EDIT = re.compile(r"^### EDIT:\s*(.+?)\s*\n(.*?)^### END\s*$", re.M | re.S)
_PAIR = re.compile(r"^<<<<<<< OLD\n(.*?)\n?=======\n(.*?)\n?>>>>>>> NEW[ \t]*$", re.M | re.S)
_NEEDS = re.compile(r"^### NEEDS_PROTECTED_CHANGE\s*\n(.*?)^### END\s*$", re.M | re.S)

_CHANGE = re.compile(
    r"^(?:please\s+)?(?:(?:upgrade|modify|extend|rework|restructure|improve|change)\s+(?:yourself|your\s+(?:architecture|code|"
    r"design|system))\s*(?:to|so that|by)?\s+(.{6,4000})|(?:develop|design|implement|engineer)\s+((?:an?|the)\s+.{3,3000}\b"
    r"(?:system|engine|module|framework|feature|subsystem|layer)\b.{0,2000}))$")


# ============================================================================
# INSPECTION
# ============================================================================

def _posix(p):
    return p.replace("\\", "/")


def python_files(root=None):
    root = root or BASE
    out = []
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
        if os.path.relpath(d, root).count(os.sep) >= 3:
            dirs[:] = []
        out += [_posix(os.path.relpath(os.path.join(d, n), root)) for n in sorted(names) if n.endswith(".py")]
    return sorted(out)


def read_text(root, rel):
    """(LF-normalised text, original newline) or (None, None)."""
    try:
        with open(os.path.join(root, *rel.split("/")), "rb") as f:
            raw = f.read().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None, None
    return raw.replace("\r\n", "\n"), ("\r\n" if "\r\n" in raw else "\n")


def runtime_signals(tree):
    """Wiring that plain imports do not show: instantiations, monkeypatches, threads, dynamic dispatch, entry points."""
    made, patched, dyn, threads = set(), set(), set(), 0
    entry = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("install", "start", "main", "run", "setup", "register")]
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name[:1].isupper() and len(made) < 6:
                made.add(name)
            if name in ("getattr", "setattr", "import_module", "__import__", "spec_from_file_location", "exec_module"):
                dyn.add(name)
            if name in ("Thread", "Timer"):
                threads += 1
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id not in ("self", "cls") and len(patched) < 6:
                    patched.add(f"{t.value.id}.{t.attr}")
    bits = []
    if made: bits.append("creates " + ",".join(sorted(made)))
    if patched: bits.append("assigns " + ",".join(sorted(patched)))
    if threads: bits.append(f"{threads} thread(s)")
    if dyn: bits.append("dynamic: " + ",".join(sorted(dyn)))
    if entry: bits.append("entry: " + ",".join(entry))
    return "; ".join(bits)


def architecture_map(root=None):
    """-> (modules, text). One line per module: editable/protected, size, purpose, what it defines, who uses it."""
    root = root or BASE
    files = python_files(root)
    stems = {os.path.splitext(os.path.basename(f))[0] for f in files}
    info, used_by = {}, {s: set() for s in stems}
    for rel in files:
        src, _ = read_text(root, rel)
        stem = os.path.splitext(os.path.basename(rel))[0]
        try:
            tree = ast.parse(src or "")
        except SyntaxError:
            tree = ast.parse("")
        doc = (ast.get_docstring(tree) or "").strip().splitlines()
        names = [n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and not n.name.startswith("_")]
        uses = set()
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                ([n.module or ""] + [a.name for a in n.names]) if isinstance(n, ast.ImportFrom) else []
            for m in mods:
                for part in m.split("."):
                    if part in stems and part != stem:
                        uses.add(part)
        for u in uses:
            used_by[u].add(stem)
        info[rel] = {"path": rel, "stem": stem, "protected": cs.is_protected(rel), "lines": (src or "").count("\n"),
                     "doc": doc[0][:100] if doc else "", "defines": names[:10], "uses": sorted(uses),
                     "runtime": runtime_signals(tree)}
    lines = []
    for rel, m in info.items():
        lines.append(f"{rel} [{'PROTECTED' if m['protected'] else 'editable'}] {m['lines']}L {m['doc']}\n"
                     f"    defines: {', '.join(m['defines']) or '-'} | uses: {', '.join(m['uses']) or '-'} | "
                     f"used by: {', '.join(sorted(used_by[m['stem']])) or '-'}"
                     + (f"\n    runtime: {m['runtime']}" if m["runtime"] else ""))
    text = "\n".join(lines)
    if len(text) > MAX_MAP_CHARS:
        text = "\n".join(l.split("\n")[0] + "\n" + l.split("\n")[1] for l in lines)
        if len(text) > MAX_MAP_CHARS:
            text = "\n".join(l.split("\n")[0] for l in lines)[:MAX_MAP_CHARS]
    return info, text


# ============================================================================
# CHANGE SETS
# ============================================================================

def check_paths(paths, existing):
    """Reasons a change set may not touch these paths (empty list = fine). `existing` = paths that exist already."""
    problems = []
    if not paths:
        problems.append("no files were changed")
    if len(paths) > MAX_FILES:
        problems.append(f"too many files ({len(paths)} > {MAX_FILES})")
    for p in paths:
        q = _posix(p)
        base = os.path.basename(q)
        if q.startswith("/") or ":" in q or ".." in q.split("/") or (os.path.splitext(q)[1].lower() not in ALLOWED_EXT
                                                                     and q != "requirements.txt"):
            problems.append(f"{p}: only relative .py or .md files inside Aurora are allowed")
        elif q.split("/")[0] in SKIP_DIRS or q.startswith("."):
            problems.append(f"{p}: that folder is off limits")
        elif q in INTEGRATION_FILES:
            continue                                              # allowed, under integration_problems() rules
        elif cs.is_protected(q):
            problems.append(f"{p}: protected Aurora security core cannot be changed by a proposal")
        elif q.startswith(features.FEATURE_PREFIX) and not features.feature_name(q):
            problems.append(f"{p}: features are single snake_case modules in jarvis_ui/features/")
        elif base.startswith("test_") and q not in existing and not re.fullmatch(r"test_[a-z0-9_]+\.py", base):
            problems.append(f"{p}: bad test file name")
        elif base.startswith("test_") and q in existing:
            problems.append(f"{p}: existing tests cannot be edited; add a new test file instead")
    return problems


def integration_problems(path, old, new):
    """Extra rules for the integration points a proposal may edit. old/new = LF text. -> [reasons]"""
    if path not in INTEGRATION_FILES or old is None:
        return []
    removed = [l for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes()
               if tag in ("delete", "replace") for l in old.splitlines()[i1:i2]]
    if path in ("test_aurora.py", "requirements.txt"):
        return [f"{path}: existing lines cannot be edited or removed, only added ({removed[0].strip()[:60]!r})"] if removed else []
    bad = [l for l in removed if _SECURITY_LINE.search(l)]
    return [f"{path}: lines about the guardian, hub block list, evolution or features cannot be edited: {bad[0].strip()[:60]!r}"] if bad else []


_READ = re.compile(r"^### READ:\s*`?([^\s`:]+)(?::(\d+)-(\d+))?`?\s*$", re.M)


def serve_reads(reply, info, root=None, limit=MAX_READ_CHARS):
    """Answer '### READ: path[:a-b]' lines. -> text to send back ('' when there were none)."""
    out, used = [], 0
    for path, a, b in _READ.findall(reply or ""):
        path = _posix(path)
        if path not in info:
            out.append(f"### FILE NOT FOUND: {path}")
            continue
        text, _ = read_text(root or BASE, path)
        text = cs.SECRETS.sub("[redacted]", text or "")
        if a:
            text = "\n".join(text.splitlines()[max(int(a) - 1, 0):int(b)])
        text = text[:max(limit - used, 0)]
        used += len(text)
        out.append(f"### CURRENT FILE: {path}{' (PROTECTED, read only)' if info[path]['protected'] else ''}"
                   f"{f' lines {a}-{b}' if a else ''}\n{text}\n### END")
    return "\n\n".join(out)


def parse_reply(reply, read):
    """Model reply -> (new_files {path: LF text}, problems, design, needs_protected). read(path) -> current text or None."""
    reply = reply or ""
    design = (_DESIGN.search(reply) or [None, ""])[1].strip()
    needs = (_NEEDS.search(reply) or [None, ""])[1].strip()
    new, problems = {}, []
    for path, body in _FILE.findall(reply):
        body = re.sub(r"^```[\w+-]*\n", "", body.strip("\n"))
        new[_posix(path.strip().strip("`"))] = re.sub(r"\n```\s*$", "", body).rstrip() + "\n"
    for path, body in _EDIT.findall(reply):
        path = _posix(path.strip().strip("`"))
        text = new.get(path, read(path))
        if text is None:
            problems.append(f"{path}: cannot edit a file that does not exist (use ### FILE)")
            continue
        pairs = _PAIR.findall(body)
        if not pairs:
            problems.append(f"{path}: no <<<<<<< OLD / ======= / >>>>>>> NEW block found")
        for old, repl in pairs:
            if text.count(old) != 1:
                problems.append(f"{path}: the OLD text must match exactly once (matched {text.count(old)} times): "
                                f"{old.strip().splitlines()[0][:70] if old.strip() else '(empty)'}")
                continue
            text = text.replace(old, repl)
        new[path] = text
    if not new and not needs and not problems:
        problems.append("the reply contained no ### FILE or ### EDIT blocks")
    return new, problems, design, needs


def syntax_problems(files):
    out = []
    for p, text in files.items():
        if p.endswith(".py"):
            try:
                compile(text, p, "exec")
            except (SyntaxError, ValueError) as e:
                out.append(f"{p}: syntax error: {e}")
    return out


def unified_diff(old, new, path):
    return "".join(difflib.unified_diff((old or "").splitlines(True), new.splitlines(True),
                                        f"a/{path}" if old is not None else "/dev/null", f"b/{path}"))


def new_third_party(files, baseline):
    """Top-level non-stdlib, non-Aurora modules a change imports for the first time (needs a manual pip install)."""
    stdlib, local = getattr(sys, "stdlib_module_names", set()), {os.path.splitext(os.path.basename(f))[0] for f in python_files()}

    def mods(src):
        try:
            tree = ast.parse(src or "")
        except SyntaxError:
            return set()
        return {(a.name if isinstance(n, ast.Import) else n.module or "").split(".")[0]
                for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) and not getattr(n, "level", 0)
                for a in (n.names if isinstance(n, ast.Import) else [n])} - {""}
    found = set()
    for p, text in files.items():
        if p.endswith(".py"):
            found |= mods(text) - mods(baseline.get(p))
    return sorted(m for m in found if m not in stdlib and m not in local and m not in {"jarvis_ui", "main", "aurora_api"})


# ============================================================================
# TESTING IN THE OS SANDBOX
# ============================================================================

CHECK_ENTRY = '''import contextlib, importlib.util, io, json, os, re, runpy, sys, unittest


def run(text):
    cfg = json.loads(text or "{}")
    root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root)
    sys.path.insert(0, root)
    out, buf = {"fail": [], "passed": 0, "new_tests": [], "crash": ""}, io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            sys.argv = ["test_aurora.py"]
            runpy.run_path(os.path.join(root, "test_aurora.py"), run_name="aurora_checks")["report"]()   # tests run on import
        except SystemExit:
            pass
        except BaseException as e:
            out["crash"] = (type(e).__name__ + ": " + str(e))[:200]
    log = buf.getvalue()
    out["fail"] = sorted(set(re.findall(r"\\[FAIL\\]\\s*(.*?)(?:\\s+->|\\s*$)", log, re.M)))
    out["passed"] = len(re.findall(r"\\[ OK \\]", log))
    for rel in cfg.get("tests", []):
        try:
            spec = importlib.util.spec_from_file_location("new_test_" + str(len(out["new_tests"])), os.path.join(root, rel))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            stream = io.StringIO()
            res = unittest.TextTestRunner(stream=stream, verbosity=0).run(unittest.defaultTestLoader.loadTestsFromModule(mod))
            out["new_tests"].append({"file": rel, "ran": res.testsRun, "ok": res.wasSuccessful(), "output": stream.getvalue()[-600:]})
        except BaseException as e:
            out["new_tests"].append({"file": rel, "ran": 0, "ok": False, "output": (type(e).__name__ + ": " + str(e))[:300]})
    return json.dumps(out)
'''


def make_workspace(root=None, overlay=None, eols=None):
    """Scratch copy of Aurora (+ the proposed files). The real repository is never touched by testing."""
    root = root or BASE
    ws = tempfile.mkdtemp(prefix="aurora_change_")

    def ignore(d, names):
        skip = {n for n in names if n in SKIP_DIRS or n.endswith(".pyc") or n.startswith(".")}
        skip |= {n for n in names if os.path.isfile(os.path.join(d, n)) and os.path.getsize(os.path.join(d, n)) > MAX_COPY_BYTES}
        return skip
    shutil.copytree(root, os.path.join(ws, "aurora"), ignore=ignore)
    ws = os.path.join(ws, "aurora")
    for rel, text in (overlay or {}).items():
        path = os.path.join(ws, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(text.replace("\n", (eols or {}).get(rel, "\n")).encode("utf-8"))
    return ws


def drop_workspace(ws):
    shutil.rmtree(os.path.dirname(ws), ignore_errors=True)


def run_suite(ws, new_tests=()):
    """Aurora's whole test suite (plus the proposal's new tests) inside the OS sandbox. -> (dict, error)"""
    with open(os.path.join(ws, "_arch_check.py"), "w", encoding="utf-8") as f:
        f.write(CHECK_ENTRY)
    r = sandbox.run("capability", ws, entry="_arch_check.py", text=json.dumps({"tests": list(new_tests)}),
                    perms=PERMISSIONS[:1], data_dir=ws, timeout=CHECK_TIMEOUT)
    try:
        os.remove(os.path.join(ws, "_arch_check.py"))
    except OSError:
        pass
    if not r.get("ok"):
        return None, r.get("error") or "the sandbox run failed"
    try:
        return json.loads(r["result"]), ""
    except ValueError:
        return None, "the test run returned no result"


def compare_runs(base, after):
    """-> (ok, text): fails on anything that passed before and fails now, a new crash, or a failing new test."""
    if base is None or after is None:
        return False, "could not run the test suite"
    new_fail = sorted(set(after["fail"]) - set(base["fail"]))
    bad_new = [t for t in after.get("new_tests", []) if not t["ok"] or not t["ran"]]
    crash = after.get("crash") and not base.get("crash")
    notes = [f"{after['passed']} checks passed after, {base['passed']} before; {len(base['fail'])} failed before "
             f"and {len(after['fail'])} after"]
    if base["passed"] < 20:
        notes.append("WEAK VERIFICATION: most of Aurora's tests cannot run in the sandbox here")
    lost = base["passed"] - after["passed"]
    if lost > 0 and not new_fail:
        notes.append(f"{lost} checks that passed before no longer pass")
    if new_fail:
        notes.append("NEW FAILURES: " + "; ".join(new_fail[:6]))
    if crash:
        notes.append(f"the suite now crashes: {after['crash']}")
    for t in bad_new:
        notes.append(f"new test {t['file']} failed: {t['output'][-200:]}")
    return not (new_fail or crash or bad_new or lost > 0), ". ".join(notes)


# ============================================================================
# PROPOSALS, APPROVAL, APPLY, ROLLBACK
# ============================================================================

def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_proposal(pid, meta, files):
    d = os.path.join(STORE, pid)
    shutil.rmtree(d, ignore_errors=True)
    for rel, text in files.items():
        p = os.path.join(d, "files", *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    _write_json(os.path.join(d, "proposal.json"), meta)


def load_proposal(pid):
    d = os.path.join(STORE, pid)
    meta = _read_json(os.path.join(d, "proposal.json"), None)
    if not meta:
        return None, None
    files = {}
    for rel in meta.get("files", {}):
        try:
            with open(os.path.join(d, "files", *rel.split("/")), "r", encoding="utf-8", newline="") as f:
                files[rel] = f.read()
        except OSError:
            return None, None
    return meta, files


def latest_pending():
    best = None
    for pid in os.listdir(STORE) if os.path.isdir(STORE) else []:
        meta = _read_json(os.path.join(STORE, pid, "proposal.json"), None)
        if meta and meta.get("status") in ("pending", "unreviewed") and (best is None or meta["created"] > best["created"]):
            best = meta
    return best


def apply_proposal(meta, files, root=None):
    """Backup -> write every file atomically -> verify -> record. Any failure restores the originals. -> message
    Raises ValueError for refusals before anything is written."""
    root = root or BASE
    for rel, info in meta["files"].items():
        cur, _ = read_text(root, rel)
        if (cur is None and info["base_sha"] is not None) or (cur is not None and _sha(cur) != info["base_sha"]):
            raise ValueError(f"{rel} changed since the proposal was made; ask me again so I can rebuild it on the current code")
        if cs.is_protected(rel) and rel not in INTEGRATION_FILES:
            raise ValueError(f"{rel} is protected")
    bdir = os.path.join(BACKUPS, meta["id"])
    shutil.rmtree(bdir, ignore_errors=True)
    done, created = [], []
    try:
        for rel in meta["files"]:
            p = os.path.join(root, *rel.split("/"))
            if os.path.isfile(p):
                os.makedirs(os.path.dirname(os.path.join(bdir, *rel.split("/"))), exist_ok=True)
                shutil.copy2(p, os.path.join(bdir, *rel.split("/")))
        _write_json(os.path.join(bdir, "manifest.json"), {"id": meta["id"], "files": meta["files"]})
        for rel, info in meta["files"].items():
            p = os.path.join(root, *rel.split("/"))
            if not os.path.exists(p):
                created.append(rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + ".aurora_new"
            with open(tmp, "wb") as f:
                f.write(files[rel].replace("\n", info.get("eol", "\n")).encode("utf-8"))
            os.replace(tmp, p)
            done.append(rel)
        for rel in done:                                          # what is on disk must be exactly what was approved
            cur, _ = read_text(root, rel)
            if cur != files[rel] or (rel.endswith(".py") and syntax_problems({rel: cur})):
                raise OSError(f"{rel} did not verify after writing")
        names = features.register([r for r in done if features.feature_name(r)], meta.get("summary", ""))
        meta.update(status="applied", applied=time.strftime("%Y-%m-%d %H:%M:%S"), features=names)
        _write_json(os.path.join(STORE, meta["id"], "proposal.json"), meta)
        _write_json(os.path.join(STORE, "last_applied.json"), {"id": meta["id"]})
    except Exception as e:
        failed = _restore(root, bdir, done + [r for r in meta["files"] if r not in done], created)
        if failed:                                                   # never claim a clean undo that did not happen
            raise RuntimeError(f"{type(e).__name__}: {e}. RESTORE INCOMPLETE for {', '.join(failed)}; "
                               f"the originals are in {bdir}") from e
        raise
    return names


def _restore(root, bdir, rels, created):
    """Put the backed-up files back and VERIFY each one byte for byte. -> [what could not be restored]"""
    failed = []
    for rel in dict.fromkeys(rels):
        p = os.path.join(root, *rel.split("/"))
        b = os.path.join(bdir, *rel.split("/"))
        try:
            if os.path.isfile(b):
                shutil.copy2(b, p)
                with open(b, "rb") as f1, open(p, "rb") as f2:
                    if f1.read() != f2.read():
                        raise OSError("content differs after restoring")
            elif rel in created:
                if os.path.exists(p):
                    os.remove(p)
                if os.path.exists(p):
                    raise OSError("file still exists")
        except OSError as e:
            failed.append(f"{rel} ({e})")
    return failed


def rollback_last(root=None):
    """Undo the last applied proposal if none of its files were edited since. -> message"""
    root = root or BASE
    last = _read_json(os.path.join(STORE, "last_applied.json"), {}).get("id")
    meta, files = load_proposal(last) if last else (None, None)
    if not meta or meta.get("status") != "applied":
        return "There is no applied change to roll back."
    bdir = os.path.join(BACKUPS, last)
    for rel in meta["files"]:
        cur, _ = read_text(root, rel)
        if cur is not None and cur != files[rel]:
            return f"I can't roll back: {rel} was edited after the change."
    created = [r for r, i in meta["files"].items() if i["base_sha"] is None]
    failed = _restore(root, bdir, list(meta["files"]), created)
    if failed:
        return f"Rollback INCOMPLETE, not marked as undone: {', '.join(failed)}. The originals are in {bdir}."
    features.unregister(meta.get("features", []))
    meta["status"] = "rolled_back"
    _write_json(os.path.join(STORE, last, "proposal.json"), meta)
    return f"Rolled back {len(meta['files'])} files. Restart me to finish."


# ============================================================================
# THE WORKFLOW (voice)
# ============================================================================

class ArchitectureChanges:
    def __init__(self, plus, feature_registry):
        self.p = plus
        self.features = feature_registry
        self.busy = False
        self.status = "idle"

    def _say(self, text):
        self.p.voice.speak_now(text)

    def _card(self, text):
        self.status = text
        self.p.log(f"ARCHITECTURE: {text}")
        try:
            self.p.holo.show_info_card("Architecture change", text)
        except Exception:
            pass

    # ---- routing ---------------------------------------------------------------------------------------------
    def route(self, t):
        """t = lower-case sentence. True if handled (and spoken)."""
        say = self.p._say
        if getattr(getattr(self.p, "_origin", None), "hub", False) and (
                _CHANGE.match(t) or re.search(r"\b(?:approve|reject|retry|roll ?back|undo|enable|disable)\b.*\b(?:change|feature)", t)):
            say("Changes to my own code can only be started and approved by voice at the computer, not from the network hub.")
            return True
        if (m := _CHANGE.match(t)):
            say(self.request((m.group(1) or m.group(2)).strip()))
        elif (m := re.fullmatch(r"approve (core |protected )?change", t)):
            say(self.approve(core=m.group(1) == "core ", protected=m.group(1) == "protected "))
        elif re.fullmatch(r"(?:reject|discard|cancel|decline)(?: the| this)? change", t):
            say(self.reject())
        elif re.fullmatch(r"retry(?: the)? change(?: security)? review", t):
            say(self.retry())
        elif re.fullmatch(r"change status", t):
            say(self.status if self.busy else self.describe(brief=True))
        elif re.fullmatch(r"(?:show|describe|explain|read)(?: me)?(?: the)?(?: proposed| pending)? change", t):
            say(self.describe())
        elif re.fullmatch(r"(?:roll ?back|undo)(?: the)?(?: last)? change", t):
            say(rollback_last())
        elif re.fullmatch(r"(?:list|show)(?: my| the)?(?: native)? features", t):
            say(self.features.describe())
        elif (m := re.fullmatch(r"(disable|enable) feature ([a-z0-9_ ]{3,30})", t)):
            say(self.features.set_enabled(m.group(2).strip().replace(" ", "_"), m.group(1) == "enable"))
        else:
            return False
        return True

    def request(self, desc):
        if self.busy:
            return "I'm already working on a change. Say change status."
        if latest_pending():
            return "A change is waiting for you. Say show change, approve change, reject change, or retry change review."
        if self.p.voice.client is None or not self.p.offline.online():
            return "I need the AI connection to design changes to myself, and I'm offline right now."
        ok, why = cs.Guard.text_ok(desc)
        if not ok:
            return f"I won't build that because {why}."
        if sandbox.verified_backend() is None:
            return sandbox.why_unavailable()
        self.busy = True
        threading.Thread(target=self._work, args=(desc,), daemon=True).start()
        return "On it. I'll study my architecture, design the change, test it in the sandbox, then show you everything before anything is applied."

    # ---- design, implement, test, fix ----------------------------------------------------------------------------
    def _chat(self, msgs):
        return self.p.cowork._chat(msgs, 12000)

    def _work(self, desc):
        result = "I couldn't produce a change that passed the checks."
        try:
            self._card("Inspecting my architecture...")
            info, amap = architecture_map()
            plan = cs.extract_json(self._chat([{"role": "system", "content": PLAN_SYS},
                                               {"role": "user", "content": f"REQUEST: {desc}\n\nMODULES:\n{amap}"}]), "modules")
            plan = plan or {"modules": [], "summary": desc, "integration_points": [], "approach": ""}
            picked = [_posix(str(m)) for m in plan.get("modules", [])[:60] if _posix(str(m)) in info]
            context, used = [], 0
            for rel in picked:
                text, _ = read_text(BASE, rel)
                text = cs.SECRETS.sub("[redacted]", text or "")
                if used + len(text) <= MAX_CONTEXT_CHARS:
                    context.append(f"### CURRENT FILE: {rel}{' (PROTECTED, read only)' if info[rel]['protected'] else ''}\n{text}\n### END")
                    used += len(text)
            msgs = [{"role": "system", "content": IMPL_SYS},
                    {"role": "user", "content": f"REQUEST: {desc}\nPLAN: {json.dumps(plan)[:2500]}\n\nMODULES:\n{amap}\n\n" + "\n\n".join(context)}]
            from jarvis_ui import module_builder as mb      # imported here: it imports this module
            reader = lambda p: read_text(BASE, p)[0]
            items = mb.plan_items(plan, info)
            staged = len(items) >= 2                        # complex work: one file per request, then the wiring edits
            base_run, base_err, reads, cur, edit_reply, rounds = None, "", 0, {}, "", MAX_ROUNDS
            if staged:
                built, edit_reply = mb.build(self._chat, desc, plan, items, "\n\n".join(context), self._card)
                cur.update(built)
                rounds = MAX_ROUNDS + 2
                msgs.append({"role": "assistant", "content": "Files built so far:\n" + "\n\n".join(
                    f"### {p}\n{mb.outline(t)}" for p, t in built.items())})
            current = (lambda p: cur[p] if p in cur else reader(p)) if staged else reader
            again = ("output ONLY the ### FILE or ### EDIT blocks that must change (all other files are kept)" if staged
                     else "output the complete change set again")
            for rnd in range(1, rounds + 1):
                self._card(f"Round {rnd}/{rounds}: writing the change...")
                if staged and rnd == 1:
                    files, problems, design, needs = parse_reply(edit_reply, current) if edit_reply.strip() else ({}, [], "", "")
                    design = design or str(plan.get("approach", ""))[:1500]
                    msgs.append({"role": "assistant", "content": edit_reply or "(no edits to existing files)"})
                else:
                    reply = self._chat(msgs)
                    msgs.append({"role": "assistant", "content": reply})
                    while reads < MAX_READS and "### FILE" not in reply and "### EDIT" not in reply and (extra := serve_reads(reply, info)):
                        reads += 1
                        msgs.append({"role": "user", "content": extra + "\n\nNow output the change."})
                        reply = self._chat(msgs)
                        msgs.append({"role": "assistant", "content": reply})
                    files, problems, design, needs = parse_reply(reply, current)
                if staged:
                    cur.update(files)
                    files = dict(cur)
                if needs and not files:
                    result = f"This needs a change to protected core, which I can't make myself: {needs[:300]}"
                    return
                existing = {p for p in files if reader(p) is not None}
                problems = problems + (check_paths(list(files), existing) if files else []) + syntax_problems(files)
                problems += [x for p, t in files.items() for x in integration_problems(p, reader(p), t)]
                if problems:
                    msgs.append({"role": "user", "content": f"Problems, fix and {again}:\n- " + "\n- ".join(problems[:8])})
                    result = f"I couldn't produce a valid change ({problems[0][:120]})."
                    continue
                if base_run is None:
                    self._card("Measuring the current test baseline in the sandbox...")
                    ws = make_workspace()
                    try:
                        base_run, base_err = run_suite(ws)
                    finally:
                        drop_workspace(ws)
                    if base_run is None:
                        result = f"I stopped: {base_err}"
                        return
                self._card(f"Round {rnd}/{rounds}: security review and sandbox tests...")
                old = {p: reader(p) for p in files}
                ctx = {"desc": desc, "files": files, "old": old, "design": design, "plan": plan, "base": base_run}
                rv, tests = self._vet(ctx)
                if rv.stage == "integrity" or (rv.decision == cs.REVIEW_REQUIRED and rv.stage == "safeguard" and not rv.retryable):
                    result = f"I stopped: {rv.reason}."
                    return
                if rv.approved or rv.retryable:
                    result = self._propose(ctx, rv, tests)
                    return
                feedback = rv.reason if rv.stage != "test" else f"The checks failed: {tests or rv.reason}"
                msgs.append({"role": "user", "content": f"{rv.decision}: {feedback}\nFix it and {again}."})
                result = f"I couldn't produce a change that passed the checks ({str(feedback)[:120]})."
        except Exception as e:
            result = f"Change error: {type(e).__name__}: {e}"
        finally:
            self.busy = False
            self._card(result)
            self._say(result)

    def _vet(self, ctx):
        """Guardian on the diff + the whole suite in the OS sandbox. -> (Review, test summary)."""
        files, old = ctx["files"], ctx["old"]
        shown = {p: (unified_diff(old[p], t, p) if old[p] is not None else t) for p, t in files.items()}
        tests = {"text": ""}

        def check(_files):
            ws = make_workspace(overlay=files, eols={p: read_text(BASE, p)[1] or "\n" for p in files})
            try:
                new_tests = [p for p in files if os.path.basename(p).startswith("test_") and old[p] is None]
                after, err = run_suite(ws, new_tests)
            finally:
                drop_workspace(ws)
            ok, text = compare_runs(ctx["base"], after) if after else (False, err)
            tests["text"] = text
            return ok, text
        rv = cs.vet_generated_code(self.p.voice.client, f"change Aurora's own code: {ctx['desc']}", files,
                                   permissions=PERMISSIONS, targets=list(files), third_party="allow", run_tests=check,
                                   baseline=old, core_change=True, review_files=shown, allow_paths=INTEGRATION_FILES)
        return rv, tests["text"]

    def _propose(self, ctx, rv, tests):
        files, old = ctx["files"], ctx["old"]
        pid = time.strftime("%Y%m%d-%H%M%S")
        meta = {"id": pid, "created": time.time(), "request": ctx["desc"][:300], "summary": str(ctx["plan"].get("summary", ctx["desc"]))[:300],
                "design": ctx["design"][:1500], "status": "pending" if rv.approved else "unreviewed",
                "files": {p: {"action": "modify" if old[p] is not None else "create", "base_sha": None if old[p] is None else _sha(old[p]),
                              "sha": _sha(t), "eol": read_text(BASE, p)[1] or "\n"} for p, t in files.items()},
                "review": {"decision": rv.decision, "reason": rv.reason, "stage": rv.stage, "code_hash": rv.code_hash,
                           "integrity": rv.integrity, "findings": rv.findings[:12]},
                "tests": tests, "needs_packages": new_third_party(files, old)}
        save_proposal(pid, meta, files)
        diff = "".join(unified_diff(old[p], t, p) + "\n" for p, t in files.items())
        with open(os.path.join(STORE, pid, "changes.diff"), "w", encoding="utf-8") as f:
            f.write(diff)
        if not rv.approved:
            return f"The security review couldn't finish ({rv.reason}). The change is saved; say retry change review."
        return self.describe(meta=meta)

    # ---- approval ----------------------------------------------------------------------------------------------
    def describe(self, meta=None, brief=False):
        meta = meta or latest_pending()
        if not meta:
            return "There is no change waiting for you."
        mods = [p for p, i in meta["files"].items() if i["action"] == "modify"]
        news = [p for p, i in meta["files"].items() if i["action"] == "create"]
        if brief:
            return f"A change is waiting: {meta['summary']}"
        text = f"{meta['summary']}. I'd add {len(news)} new file{'s' * (len(news) != 1)}" + \
               (f" and change {len(mods)} existing one{'s' * (len(mods) != 1)}: {', '.join(os.path.basename(m) for m in mods)}" if mods else "") + \
               f". Security: {meta['review']['decision'].lower().replace('_', ' ')}. Tests: {meta['tests'][:160]}."
        if meta.get("needs_packages"):
            text += f" It imports {', '.join(meta['needs_packages'])}, which you'd need to install yourself."
        try:
            lines = [f"{'NEW   ' if i['action'] == 'create' else 'CHANGE'} {p}" for p, i in meta["files"].items()]
            self.p.holo.show_info_card("Proposed change", meta["summary"] + "\n" + "\n".join(lines)
                                       + f"\nFull diff: memory/change_proposals/{meta['id']}/changes.diff")
        except Exception:
            pass
        need = "approve protected change" if any(p in INTEGRATION_FILES for p in meta["files"]) else \
            "approve core change" if mods else "approve change"
        return text + f" Say {need} to apply it, or reject change."

    def approve(self, core=False, protected=False):
        meta = latest_pending()
        if not meta:
            return "There is no change waiting for approval."
        if self.busy:
            return "I'm still working; wait for me to finish."
        mods = [p for p, i in meta["files"].items() if i["action"] == "modify"]
        if any(p in INTEGRATION_FILES for p in meta["files"]) and not protected:
            return ("This edits integration files (" + ", ".join(p for p in meta["files"] if p in INTEGRATION_FILES)
                    + "), so say approve protected change to confirm.")
        if mods and not (core or protected):
            return "This changes existing parts of me, so say approve core change to confirm."
        if meta["status"] != "pending":
            return "The security review hasn't finished. Say retry change review first."
        _, files = load_proposal(meta["id"])
        if files is None:
            return "The saved change is damaged; ask me again."
        rv = cs.Review(decision=meta["review"]["decision"], code_hash=meta["review"]["code_hash"], stage=meta["review"]["stage"],
                       integrity=meta["review"]["integrity"], findings=[])
        try:
            ok, msg = cs.integrate(rv, files, True, lambda f: self._apply(meta, f))
        except ValueError as e:
            return f"Not applied: {e}."
        except Exception as e:
            return f"Not applied, everything was restored: {type(e).__name__}: {e}"
        return msg

    def _apply(self, meta, files):
        names = apply_proposal(meta, files)
        if names:
            self.features.ensure_started(only=set(names))
        self.p.log(f"ARCHITECTURE: applied {meta['id']}")
        return (f"Applied {len(meta['files'])} files" + (f"; features now running: {', '.join(names)}" if names else "")
                + ". Restart me to load the changed modules. Say roll back change to undo.")

    def reject(self):
        meta = latest_pending()
        if not meta:
            return "There is no change to reject."
        meta["status"] = "rejected"
        _write_json(os.path.join(STORE, meta["id"], "proposal.json"), meta)
        return "Discarded. Nothing was changed."

    def retry(self):
        meta = latest_pending()
        if not meta or meta["status"] != "unreviewed":
            return "There is no change waiting for a security review."
        if self.busy:
            return "I'm busy."
        _, files = load_proposal(meta["id"])
        if files is None:
            return "The saved change is damaged; ask me again."
        self.busy = True
        threading.Thread(target=self._retry, args=(meta, files), daemon=True).start()
        return "Reviewing it again."

    def _retry(self, meta, files):
        result = "Review failed."
        try:
            old = {p: read_text(BASE, p)[0] for p in files}
            ws = make_workspace()
            try:
                base, err = run_suite(ws)
            finally:
                drop_workspace(ws)
            ctx = {"desc": meta["request"], "files": files, "old": old, "design": meta["design"], "plan": {"summary": meta["summary"]}, "base": base}
            rv, tests = self._vet(ctx)
            meta["review"] = dict(meta["review"], decision=rv.decision, reason=rv.reason, stage=rv.stage, code_hash=rv.code_hash,
                                  integrity=rv.integrity, findings=rv.findings[:12])
            meta["tests"] = tests
            meta["status"] = "pending" if rv.approved else "unreviewed" if rv.retryable else "rejected"
            _write_json(os.path.join(STORE, meta["id"], "proposal.json"), meta)
            result = self.describe(meta=meta) if rv.approved else f"Still not approved: {rv.reason}."
        except Exception as e:
            result = f"Review error: {type(e).__name__}: {e}"
        finally:
            self.busy = False
            self._say(result)
