"""Builds complex multi-file modules in stages, so a design larger than one AI reply still comes out whole.

The architect lists the files to build (path, purpose, exported interface, dependencies). Each file is then written in its own
request, in dependency order, seeing the exact interfaces of the files before it; a reply that is cut off is continued until the
file parses. Edits to existing integration points come last, written against the real signatures of the new files. The result
goes through the normal change workflow (Guardian, sandboxed tests, fix rounds, your approval). This file is protected Aurora core.
"""
import ast
import re

from jarvis_ui import architecture_changes as arch

MAX_ITEMS, MAX_CONTINUATIONS, MAX_DEP_CHARS, MAX_OUTLINE = 100, 40, 150_000, 6_000

FILE_SYS = (
    "You are Aurora's engineer writing ONE file of a larger change. Output ONLY:\n### FILE: <path>\n<the complete file>\n### END\n"
    "Implement every exported name completely: no stubs, no pass placeholders, no TODO. Call other new files ONLY through the "
    "interfaces listed; never invent names. Standard library only unless a package is already used elsewhere; no eval/exec/ctypes/"
    "os.system/raw sockets/secrets. Name things by what they do. If you run out of room stop at a line boundary; you will be "
    "asked to continue. Tests (test_*.py) are stdlib unittest, offline, no hardware, and must import and call the real modules.")
EDIT_SYS = (
    "You are Aurora's engineer wiring finished new files into Aurora. Output ONLY ### EDIT blocks:\n"
    "### EDIT: path\n<<<<<<< OLD\n<exact old text, must match exactly once>\n=======\n<new text>\n>>>>>>> NEW\n### END\n"
    "Use the exact signatures of the new files. Keep every existing behaviour, visual and Easter egg. Never touch lines about the hub "
    "block list, guard, evolution, features or changes, and never edit PROTECTED files. If no existing file needs to change (for "
    "example a native feature that registers itself), output nothing.")


def outline(src, limit=MAX_OUTLINE):
    """Signatures only: classes with their methods, functions, module constants. Enough to call a file without its body."""
    try:
        tree = ast.parse(src or "")
    except SyntaxError:
        return "(does not parse yet)"
    lines = []

    def sig(n):
        try:
            args = ast.unparse(n.args)
        except Exception:
            args = "..."
        doc = (ast.get_docstring(n) or "").strip().splitlines()
        ret = f" -> {ast.unparse(n.returns)}" if n.returns else ""
        return f"{'async ' if isinstance(n, ast.AsyncFunctionDef) else ''}def {n.name}({args}){ret}" + (f"  # {doc[0][:80]}" if doc else "")
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            lines.append(f"class {n.name}({', '.join(ast.unparse(b) for b in n.bases)}):")
            lines += [f"    {sig(m)}" for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("__")
                      or isinstance(m, ast.FunctionDef) and m.name == "__init__"]
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(sig(n))
        elif isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets):
            lines.append(f"{', '.join(t.id for t in n.targets)} = ...")
    return "\n".join(lines)[:limit] or "(no top-level definitions)"


def plan_items(plan, info):
    """The architect's build list, validated and put in dependency order. New .py/.md files only. -> [item]"""
    raw, items, seen = (plan or {}).get("build") or [], [], set()
    for it in raw[:MAX_ITEMS * 2]:
        if not isinstance(it, dict):
            continue
        path = arch._posix(str(it.get("path", "")).strip())
        if not path or path in seen or path in info or arch.check_paths([path], set()):
            continue
        seen.add(path)
        items.append({"path": path, "purpose": str(it.get("purpose", ""))[:300],
                      "exports": [str(e)[:160] for e in (it.get("exports") or [])[:20]],
                      "depends_on": [arch._posix(str(d)) for d in (it.get("depends_on") or []) if isinstance(d, str)]})
    items = items[:MAX_ITEMS]
    ordered, left, names = [], list(items), {i["path"] for i in items}
    while left:                                                   # dependencies first; cycles are broken in listed order
        ready = [i for i in left if all(d in {o["path"] for o in ordered} or d not in names for d in i["depends_on"])]
        nxt = (ready or left)[0]
        ordered.append(nxt)
        left.remove(nxt)
    return ordered


def _extract(reply, path):
    """-> (text, finished). Tolerates a reply that was cut off before its ### END."""
    m = re.search(r"^### FILE:[^\n]*\n", reply or "", re.M)
    body = (reply or "")[m.end():] if m else (reply or "")
    end = re.search(r"^### END\s*$", body, re.M)
    body = body[:end.start()] if end else body
    body = re.sub(r"^```[\w+-]*\n", "", body.lstrip("\n"))
    return re.sub(r"\n```\s*$", "", body).rstrip("\n"), bool(end)


def _join(text, more):
    """Append a continuation, dropping lines it repeats from the end of what we already have."""
    a, b = text.splitlines(), more.splitlines()
    for k in range(min(6, len(a), len(b)), 0, -1):
        if a[-k:] == b[:k]:
            b = b[k:]
            break
    return "\n".join(a + b)


def write_file(chat, msgs, path):
    """One file, continued across replies until it is complete. -> text"""
    reply = chat(msgs)
    text, finished = _extract(reply, path)
    for _ in range(MAX_CONTINUATIONS):
        if finished or not text:
            break                                                  # complete (a broken file is repaired by the fix rounds)
        msgs = msgs + [{"role": "assistant", "content": reply},
                       {"role": "user", "content": f"Continue {path} exactly where it stopped. Repeat the last 3 lines, then carry on. "
                                                   f"Output ### FILE: {path} ... ### END with only the continuation."}]
        reply = chat(msgs)
        more, finished = _extract(reply, path)
        text = _join(text, more)
    return text + "\n"


def _design_text(desc, plan, items):
    rows = "\n".join(f"- {i['path']}: {i['purpose']}\n    exports: {'; '.join(i['exports']) or '-'}\n    uses: "
                     f"{', '.join(i['depends_on']) or '-'}" for i in items)
    return (f"REQUEST: {desc}\nSUMMARY: {plan.get('summary', '')}\nAPPROACH: {plan.get('approach', '')}\n"
            f"INTEGRATION POINTS: {plan.get('integration_points', [])}\nFILES TO BUILD (in order):\n{rows}")


def build(chat, desc, plan, items, context, progress=lambda s: None):
    """Write every planned file in order, then the integration edits. -> ({path: text}, edit_reply)
    context = text of the existing files the architect asked to read."""
    design, built, outlines = _design_text(desc, plan, items), {}, {}
    for n, it in enumerate(items, 1):
        progress(f"Building file {n}/{len(items)}: {it['path']}...")
        seen = "\n\n".join(f"### BUILT: {p}\n{o}" for p, o in outlines.items()) or "(none yet)"
        deps = ""
        for d in it["depends_on"]:
            if d in built and len(deps) + len(built[d]) <= MAX_DEP_CHARS:
                deps += f"\n### FULL TEXT OF {d}\n{built[d]}\n### END"
        user = (f"{design}\n\nINTERFACES OF FILES ALREADY WRITTEN:\n{seen}\n{deps}\n\nEXISTING CODE YOU MAY NEED:\n{context[:30_000]}\n\n"
                f"NOW WRITE: {it['path']}\nPURPOSE: {it['purpose']}\nMUST EXPORT: {'; '.join(it['exports']) or 'as designed'}")
        text = write_file(chat, [{"role": "system", "content": FILE_SYS}, {"role": "user", "content": user}], it["path"])
        built[it["path"]] = text
        outlines[it["path"]] = outline(text)
    progress("Wiring the new files into Aurora...")
    seen = "\n\n".join(f"### BUILT: {p}\n{o}" for p, o in outlines.items())
    user = f"{design}\n\nINTERFACES OF THE NEW FILES:\n{seen}\n\nEXISTING CODE (the only text you may edit):\n{context[:70_000]}\n\nWrite the ### EDIT blocks."
    edit_reply = chat([{"role": "system", "content": EDIT_SYS}, {"role": "user", "content": user}])
    return built, edit_reply if "### EDIT" in edit_reply else ""
