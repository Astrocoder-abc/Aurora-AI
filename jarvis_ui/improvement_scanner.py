"""Autonomous code review: Aurora inspects its own code while you are away and briefs you with alternatives.

Say "find improvements in my code" (or "audit yourself"). Aurora runs static checks over every module, asks the AI to review
the most suspicious ones, and saves a report in memory/improvement_reports/. "Brief me" / "I'm back" reads it out.
"Fix improvement 2 option B" hands that choice to the normal architecture-change workflow (design, Guardian, sandboxed
tests, your approval), so nothing here ever edits code. This file is protected Aurora core.
"""
import ast
import hashlib
import json
import os
import re
import threading
import time

from jarvis_ui import architecture_changes as arch
from jarvis_ui import code_security as cs

STORE = os.path.join(arch.BASE, "memory", "improvement_reports")
MAX_MODULES, MAX_SECONDS, MAX_PER_MODULE, MAX_CHARS = 1000, 6 * 3600, 8, 38_000
LONG_FUNCTION = 80
_SEV = {"high": 0, "medium": 1, "low": 2}

_START = re.compile(r"(?:.*\b)?(?:(?:find|look for|search for|scan for|suggest|come up with)\s+(?:some\s+|any\s+|a few\s+)?(?:improvements?|"
                    r"things (?:to|we could) (?:fix|improve)|bugs and improvements)|(?:audit|review|inspect|check)\s+(?:yourself|your\s+(?:own\s+)?"
                    r"(?:code|codebase)))\b.*")
_BRIEF = re.compile(r"(?:brief me|i'?m back|i am back|what did you find|improvement (?:report|status)|show (?:me )?(?:the )?improvements?)")
_FIX = re.compile(r"(?:fix|do|apply|implement) (?:improvement|finding|number) (\d{1,2})(?: (?:(?:with|using|via) )?(?:option|alternative) ([a-d]))?")
_PREPARE = re.compile(r"\b(?:and|then)\s+(?:prepare|draft|work on|do|make)\s+(?:the\s+|some\s+)?(?:fix(?:es)?|changes)\b|\band\s+fix\s+(?:them|it|things|what you find)\b")
_IGNORE = re.compile(r"(?:ignore|dismiss|skip) (?:improvement|finding|number) (\d{1,2})")
MAX_DRAFTS, DRAFT_WAIT = 25, 12 * 3600
_STOP = re.compile(r"(?:stop|cancel) (?:looking for|the) (?:improvements?|code review|audit)")

SYS = ("You review one module of Aurora, a Python voice assistant, for real improvements: bugs, fragile error handling, "
       "security or reliability risks, duplicated logic, performance problems, missing tests. Ignore style nitpicks. "
       "Reply ONLY with JSON: {\"findings\":[{\"title\":\"short\",\"line\":int,\"severity\":\"high|medium|low\",\"why\":\"one sentence\","
       "\"alternatives\":[{\"name\":\"short\",\"approach\":\"one or two sentences\",\"tradeoff\":\"one sentence\"}]}]} with at most "
       f"{MAX_PER_MODULE} findings, each with 2 or 3 genuinely different alternatives (the last may be 'leave as is' when that is sensible). "
       "Only report what you can see in the code. Static hints may be wrong; verify them. Empty list if the module is fine.")


# ---- static checks ---------------------------------------------------------------------------------------------------
def static_findings(rel, text):
    """Cheap AST checks for one module. -> [{'file','line','kind','detail'}]"""
    try:
        tree = ast.parse(text or "")
    except SyntaxError as e:
        return [{"file": rel, "line": e.lineno or 1, "kind": "syntax", "detail": "file does not parse"}]
    out = []

    def add(node, kind, detail):
        out.append({"file": rel, "line": getattr(node, "lineno", 1), "kind": kind, "detail": detail})
    for n in ast.walk(tree):
        if isinstance(n, ast.ExceptHandler):
            swallowed = len(n.body) == 1 and isinstance(n.body[0], (ast.Pass, ast.Continue))
            if n.type is None:
                add(n, "bare-except", "bare 'except:' hides every error, including KeyboardInterrupt")
            elif swallowed and isinstance(n.type, ast.Name) and n.type.id in ("Exception", "BaseException"):
                add(n, "swallowed-error", "'except Exception: pass' silently hides failures")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if (getattr(n, "end_lineno", n.lineno) - n.lineno) > LONG_FUNCTION:
                add(n, "long-function", f"{n.name}() is {n.end_lineno - n.lineno} lines long")
            if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in n.args.defaults + [d for d in n.args.kw_defaults if d]):
                add(n, "mutable-default", f"{n.name}() has a mutable default argument")
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            kws = {k.arg for k in n.keywords}
            if name in ("get", "post", "put", "delete", "urlopen") and "timeout" not in kws and isinstance(f, ast.Attribute) \
                    and isinstance(f.value, ast.Name) and f.value.id in ("requests", "urllib", "request", "session"):
                add(n, "no-timeout", f"{f.value.id}.{name}() has no timeout and can hang forever")
            if name in ("run", "Popen", "call", "check_output") and any(k.arg == "shell" and getattr(k.value, "value", False) is True
                                                                      for k in n.keywords):
                add(n, "shell-true", "subprocess with shell=True")
    for i, line in enumerate(text.splitlines(), 1):
        if re.search(r"#\s*(?:TODO|FIXME|HACK|XXX)\b", line):
            out.append({"file": rel, "line": i, "kind": "todo", "detail": line.strip()[:90]})
    return out


def duplicate_functions(sources):
    """Functions of 6+ lines whose bodies are identical in different places. -> [{'file','line','kind','detail'}]"""
    seen, out = {}, []
    for rel, text in sources.items():
        try:
            tree = ast.parse(text or "")
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and getattr(n, "end_lineno", n.lineno) - n.lineno >= 6:
                key = hashlib.sha1("".join(ast.dump(s) for s in n.body).encode()).hexdigest()
                if key in seen and seen[key][0] != (rel, n.name):
                    out.append({"file": rel, "line": n.lineno, "kind": "duplicate",
                                "detail": f"{n.name}() has the same body as {seen[key][0][1]}() in {seen[key][0][0]}"})
                else:
                    seen.setdefault(key, ((rel, n.name), n.lineno))
    return out


_GENERIC = {
    "bare-except": ("Catch specific exceptions", "Replace with the exceptions that can really occur and log the rest.", "A little more code."),
    "swallowed-error": ("Log it", "Keep going but write the error to the log so failures are visible.", "Slightly noisier logs."),
    "long-function": ("Split it", "Break it into smaller functions with one job each.", "More functions to navigate."),
    "mutable-default": ("Use None default", "Default to None and create the list/dict inside the function.", "Tiny change, no downside."),
    "no-timeout": ("Add a timeout", "Pass an explicit timeout and handle the timeout error.", "Slow calls now fail instead of waiting."),
    "shell-true": ("Pass an argument list", "Drop shell=True and give the command as a list.", "Shell features like pipes need rewriting."),
    "duplicate": ("Share one implementation", "Keep one copy and call it from the other place.", "Creates a shared dependency."),
    "syntax": ("Repair the file", "Fix the syntax error.", "None."),
    "todo": ("Resolve the note", "Do what the comment says or remove it.", "Needs a decision."),
}
_STATIC_SEV = {"syntax": "high", "shell-true": "high", "no-timeout": "medium", "bare-except": "medium", "swallowed-error": "medium",
               "duplicate": "medium", "mutable-default": "medium", "long-function": "low", "todo": "low"}


def static_as_finding(f):
    name, approach, tradeoff = _GENERIC.get(f["kind"], ("Fix it", f["detail"], ""))
    return {"title": f["detail"][:100], "file": f["file"], "line": f["line"], "severity": _STATIC_SEV.get(f["kind"], "low"),
            "why": f["detail"], "source": "static",
            "alternatives": [{"name": name, "approach": approach, "tradeoff": tradeoff},
                             {"name": "Leave as is", "approach": "No change.", "tradeoff": "The risk stays."}]}


def clean_findings(rel, data):
    """Validate the model's JSON. -> [finding]"""
    out = []
    for f in ((data or {}).get("findings") or [])[:MAX_PER_MODULE]:
        if not isinstance(f, dict) or not f.get("title"):
            continue
        alts = [{"name": str(a.get("name", ""))[:50], "approach": str(a.get("approach", ""))[:300], "tradeoff": str(a.get("tradeoff", ""))[:200]}
                for a in (f.get("alternatives") or [])[:3] if isinstance(a, dict) and a.get("approach")]
        if not alts:
            continue
        sev = str(f.get("severity", "low")).lower()
        out.append({"title": str(f["title"])[:100], "file": rel, "line": int(f["line"]) if str(f.get("line", "")).isdigit() else 0,
                    "severity": sev if sev in _SEV else "low", "why": str(f.get("why", ""))[:240], "source": "ai", "alternatives": alts})
    return out


def collect(root=None):
    root = root or arch.BASE
    sources = {}
    for rel in arch.python_files(root):
        text, _ = arch.read_text(root, rel)
        if text:
            sources[rel] = text
    static = {rel: static_findings(rel, t) for rel, t in sources.items()}
    for f in duplicate_functions(sources):
        static.setdefault(f["file"], []).append(f)
    return sources, static


def rank(findings):
    findings = sorted(findings, key=lambda f: (_SEV[f["severity"]], f["file"], f["line"]))
    for i, f in enumerate(findings, 1):
        f["n"] = i
        for letter, a in zip("ABC", f["alternatives"]):
            a["letter"] = letter
    return findings


_FILE_LOCK = threading.Lock()      # Windows can't replace a file while it is open, so reads and writes take turns


def _write_json(name, data, indent=None):
    os.makedirs(STORE, exist_ok=True)
    path = os.path.join(STORE, name)
    with _FILE_LOCK:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent)
        for attempt in range(10):           # antivirus or indexing can also hold the file for a moment
            try:
                os.replace(path + ".tmp", path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05 * (attempt + 1))


def _read_json(path):
    with _FILE_LOCK, open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_report(report):
    _write_json(f"{report['id']}.json", report, indent=1)


def finding_key(f):
    return hashlib.sha1(f"{f['file']}|{f['title']}".lower().encode()).hexdigest()[:16]


def load_state():
    try:
        s = _read_json(os.path.join(STORE, "state.json"))
        return {"files": dict(s.get("files", {})), "dismissed": list(s.get("dismissed", []))}
    except (OSError, ValueError, AttributeError):
        return {"files": {}, "dismissed": []}


def save_state(state):
    _write_json("state.json", state)


def latest_report():
    try:
        names = sorted(n for n in os.listdir(STORE) if n.endswith(".json") and n != "state.json")
        return _read_json(os.path.join(STORE, names[-1]))
    except (OSError, ValueError, IndexError):
        return None


def spoken_brief(report, top=3):
    fs = report["findings"]
    if not fs:
        return f"I reviewed {report['modules']} modules and found nothing worth changing."
    out = [f"While you were away I reviewed {report['modules']} modules and found {len(fs)} thing{'s' * (len(fs) != 1)} we could improve."]
    for f in fs[:top]:
        alts = "; ".join(f"{a['letter']}, {a['name']}" for a in f["alternatives"])
        out.append(f"Number {f['n']}, {f['severity']}: {f['title']} in {os.path.basename(f['file'])}. Options: {alts}.")
    out.append("Say fix improvement and a number, with an option letter if you like, and I'll design it for your approval." if len(fs) <= top else
               f"The other {len(fs) - top} are on screen. Say fix improvement and a number, with an option letter, and I'll design it for your approval.")
    return " ".join(out)


def card_text(report):
    lines = []
    for f in report["findings"]:
        lines.append(f"#{f['n']} [{f['severity']}] {f['title']} ({f['file']}:{f['line']})\n   {f['why']}")
        lines += [f"   {a['letter']}) {a['name']}: {a['approach']} ({a['tradeoff']})" for a in f["alternatives"]]
    return "\n".join(lines)[:6000]


class ImprovementScanner:
    def __init__(self, plus, changes):
        self.p, self.changes = plus, changes
        self.busy, self._stop = False, False

    def route(self, t):
        """t = lower-case sentence. True if handled (and spoken)."""
        m_fix, m_ign, say = _FIX.fullmatch(t), _IGNORE.fullmatch(t), self.p._say
        if not (_START.fullmatch(t) or _BRIEF.fullmatch(t) or m_fix or m_ign or _STOP.fullmatch(t)):
            return False
        if getattr(getattr(self.p, "_origin", None), "hub", False):
            say("Reviewing and changing my own code can only be started by voice at the computer, not from the network hub.")
        elif _STOP.fullmatch(t):
            self._stop = True
            say("Okay, I'll stop after the module I'm on.")
        elif m_ign:
            say(self.dismiss(int(m_ign.group(1))))
        elif m_fix:
            say(self.fix(int(m_fix.group(1)), m_fix.group(2) or "a"))
        elif _BRIEF.fullmatch(t):
            say(self.brief())
        else:
            say(self.start(prepare=bool(_PREPARE.search(t))))
        return True

    def start(self, prepare=False):
        if self.busy:
            return "I'm already reviewing my code. Say brief me any time for what I have so far."
        self.busy, self._stop = True, False
        threading.Thread(target=self._run, args=(prepare,), daemon=True).start()
        return ("On it. I'll go through my own code, then draft fixes for the best findings one at a time for your approval. "
                "Come back and say brief me." if prepare else
                "On it. I'll go through my own code and note what could be better. Come back and say brief me.")

    def _chat(self, text):
        return self.changes._chat([{"role": "system", "content": SYS}, {"role": "user", "content": text}])

    def _run(self, prepare=False):
        started, report = time.time(), None
        try:
            sources, static = collect()
            online = self.p.voice.client is not None and self.p.offline.online()
            order = sorted(sources, key=lambda r: (-len(static.get(r, [])), -len(sources[r])))
            reviewed, found, ai_files = 0, [], set()
            state = load_state()
            shas = {r: hashlib.sha256(t.encode()).hexdigest() for r, t in sources.items()}
            for rel in order:                                         # unchanged since the last AI review: reuse, don't ask again
                old = state["files"].get(rel)
                if old and old.get("sha") == shas[rel]:
                    found += old.get("findings", [])
                    ai_files.add(rel)
            if online:
                for rel in [r for r in order if r not in ai_files][:MAX_MODULES]:
                    if self._stop or time.time() - started > MAX_SECONDS:
                        break
                    hints = "\n".join(f"- line {f['line']}: {f['detail']}" for f in static.get(rel, [])[:12]) or "none"
                    body = cs.SECRETS.sub("[redacted]", sources[rel])[:MAX_CHARS]
                    try:
                        data = cs.extract_json(self._chat(f"MODULE: {rel}\nSTATIC HINTS:\n{hints}\n\n{body}"), "findings")
                    except Exception:
                        data = None
                    reviewed += 1
                    if data is not None:
                        ai_files.add(rel)
                        fresh = clean_findings(rel, data)
                        found += fresh
                        state["files"][rel] = {"sha": shas[rel], "findings": fresh}
            # modules the AI did not cover (or offline): keep the static findings, skipping noise
            for rel, fs in static.items():
                if rel not in ai_files:
                    found += [static_as_finding(f) for f in fs if f["kind"] != "todo"][:MAX_PER_MODULE]
            gone = set(state["dismissed"])
            found = [f for f in found if finding_key(f) not in gone]
            save_state(state)
            report = {"id": time.strftime("%Y%m%d-%H%M%S"), "created": time.time(), "modules": len(sources), "ai_reviewed": reviewed,
                      "online": online, "findings": rank(found)[:200]}
            save_report(report)
        except Exception as e:
            self.p.log(f"IMPROVEMENT SCAN: {type(e).__name__}: {e}")
        finally:
            self.busy = False
        if report:
            try:
                self.p.holo.show_info_card("Improvements found", card_text(report) or "Nothing worth changing.")
            except Exception:
                pass
            self.p._say(f"I've finished reviewing my code and found {len(report['findings'])} improvements. Say brief me.")
            if prepare and report["findings"]:
                threading.Thread(target=self._draft_fixes, args=(report,), daemon=True).start()
        else:
            self.p._say("The code review failed. The log has the details.")

    def _draft_fixes(self, report):
        """Draft fixes for the best findings one after another; each waits until you approve or reject the previous one."""
        todo = [f for f in report["findings"] if f["severity"] != "low"][:MAX_DRAFTS]
        for i, f in enumerate(todo):
            alt = next((a for a in f["alternatives"] if "leave as is" not in a["name"].lower()), None)
            if not alt or self._stop:
                continue
            deadline = time.time() + DRAFT_WAIT
            while arch.latest_pending() and time.time() < deadline and not self._stop:
                time.sleep(5)                                         # your decision on the previous draft comes first
            if self._stop or arch.latest_pending():
                return
            msg = self.changes.request(f"improve {f['file']}: {f['title']} (around line {f['line']}). {f['why']} Approach: {alt['approach']}")
            if "On it" not in msg:                                    # offline, busy, refused: stop quietly
                self.p.log(f"IMPROVEMENT DRAFT stopped: {msg}")
                return
            while self.changes.busy:
                time.sleep(2)
            report.setdefault("drafted", []).append(f["n"])
            save_report(report)

    def dismiss(self, n):
        report = latest_report()
        f = next((x for x in (report or {}).get("findings", []) if x["n"] == n), None)
        if not f:
            return f"I don't have an improvement number {n}."
        state = load_state()
        state["dismissed"].append(finding_key(f))
        save_state(state)
        return f"Okay, I won't bring up number {n} again."

    def brief(self):
        if self.busy:
            return "I'm still reviewing. Say brief me again in a few minutes."
        report = latest_report()
        if not report:
            return "I haven't reviewed my code yet. Say find improvements."
        try:
            self.p.holo.show_info_card("Improvements found", card_text(report) or "Nothing worth changing.")
        except Exception:
            pass
        text = spoken_brief(report)
        if report.get("drafted"):
            text += f" I've already drafted fixes for {', '.join('number ' + str(n) for n in report['drafted'])}; say show change."
        return text

    def fix(self, n, letter):
        report = latest_report()
        f = next((x for x in (report or {}).get("findings", []) if x["n"] == n), None)
        if not f:
            return f"I don't have an improvement number {n}."
        alt = next((a for a in f["alternatives"] if a["letter"].lower() == letter.lower()), None)
        if not alt:
            return f"Improvement {n} has no option {letter.upper()}."
        if "leave as is" in alt["name"].lower():
            return "Okay, I'll leave that one alone."
        return self.changes.request(f"improve {f['file']}: {f['title']} (around line {f['line']}). {f['why']} Approach: {alt['approach']}")
