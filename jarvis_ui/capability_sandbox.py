"""
Capability sandbox: OS-level confinement for AI-generated capabilities and their tests.

Declared permissions are ENFORCED by the operating system here, not just checked by the code scanner:
  * files    - Landlock: only the Python runtime, the capability's own folder (read-only) and a throw-away scratch
               folder are visible; with the 'filesystem' permission also one private data folder. Aurora's files,
               API keys, tokens and the rest of the disk are unreachable.
  * network  - never granted: seccomp denies socket() and Landlock denies TCP; Docker runs with --network none;
               Windows AppContainers get no network capability. Capabilities reach the internet only through the
               brokered aurora_api.fetch(), which Aurora limits to the hosts the user approved.
  * processes- seccomp denies fork/exec/clone unless the 'subprocess' permission was granted.
  * limits   - memory, CPU, file size, wall-clock timeout, process-group kill, minimal environment.
Backends: 'linux' (Landlock + seccomp, no extra install), 'windows' (AppContainer + Job Object, no extra install)
and 'docker' (any OS with Docker + a Python image). A backend is only used after a self-test PROVES it blocks
forbidden actions on this machine. If none passes, nothing runs (fail closed).

The child talks to Aurora over stdin/stdout JSON lines only (final result, or brokered API calls through the
injected `aurora_api` module), so generated code never holds credentials. Stdlib only; the child side lives in
this same file (run with `python -I -B capability_sandbox.py <json>`).
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time

MAX_CALLS, MAX_LINE, MAX_RESULT, DEFAULT_TIMEOUT = 30, 2_000_000, 4000, 15
DEFAULT_IMAGE = "python:3.12-slim"
PERMISSIONS = ("filesystem", "subprocess")
CONFINE = "linux"          # tests flip this to prove the self-test rejects an unconfined backend

# ============================================================================
# CHILD SIDE (runs inside the sandbox)
# ============================================================================

_SYSCALLS = {   # name: (x86_64, aarch64); None = does not exist on that architecture
    "execve": (59, 221), "execveat": (322, 281), "fork": (57, None), "vfork": (58, None), "clone": (56, 220),
    "clone3": (435, 435), "socket": (41, 198), "ptrace": (101, 117), "process_vm_readv": (310, 270),
    "process_vm_writev": (311, 271), "mount": (165, 40), "umount2": (166, 39), "pivot_root": (155, 41),
    "chroot": (161, 51), "kexec_load": (246, 104), "init_module": (175, 105), "finit_module": (313, 273),
    "delete_module": (176, 106), "bpf": (321, 280), "perf_event_open": (298, 241), "keyctl": (250, 219),
    "add_key": (248, 217), "request_key": (249, 218), "unshare": (272, 97), "setns": (308, 268),
    "userfaultfd": (323, 282), "io_uring_setup": (425, 425), "io_uring_enter": (426, 426),
    "io_uring_register": (427, 427), "reboot": (169, 142), "open_by_handle_at": (304, 265)}
_ARCH = {"x86_64": (0xC000003E, 0), "aarch64": (0xC00000B7, 1)}
_ALWAYS_DENIED = ("ptrace", "process_vm_readv", "process_vm_writev", "mount", "umount2", "pivot_root", "chroot",
                  "kexec_load", "init_module", "finit_module", "delete_module", "bpf", "perf_event_open", "keyctl",
                  "add_key", "request_key", "unshare", "setns", "userfaultfd", "io_uring_setup", "io_uring_enter",
                  "io_uring_register", "reboot", "open_by_handle_at")


def _seccomp_program(perms, machine):
    """Classic-BPF filter. Every rule starts by reloading the syscall number, so rules are independent."""
    arch, col = _ARCH[machine]
    LD, JEQ, JSET, RET = 0x20, 0x15, 0x45, 0x06
    ERRNO, ALLOW, KILL = 0x00050000, 0x7FFF0000, 0x80000000
    nr = lambda name: _SYSCALLS[name][col]
    prog = [(LD, 0, 0, 4), (JEQ, 1, 0, arch), (RET, 0, 0, KILL)]          # wrong architecture -> kill

    def deny(name, err=1):
        if nr(name) is not None:
            prog.extend([(LD, 0, 0, 0), (JEQ, 0, 1, nr(name)), (RET, 0, 0, ERRNO | err)])

    for name in _ALWAYS_DENIED:
        deny(name)
    if "subprocess" not in perms:
        for name in ("execve", "execveat", "fork", "vfork"):
            deny(name)
        deny("clone3", 38)                                                  # ENOSYS: libc falls back to clone()
        prog.extend([(LD, 0, 0, 0), (JEQ, 0, 3, nr("clone")), (LD, 0, 0, 16),
                     (JSET, 1, 0, 0x10000), (RET, 0, 0, ERRNO | 1)])        # only thread clones (CLONE_THREAD)
    deny("socket")
    prog.append((RET, 0, 0, ALLOW))
    return prog


def _confine_linux(cfg):
    """Landlock (filesystem + TCP) then seccomp. Raises on any failure: the caller must then refuse to run."""
    import ctypes
    import struct
    machine = platform.machine()
    if machine not in _ARCH:
        raise OSError(f"unsupported architecture {machine}")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def check(r, what):
        if r < 0:
            e = ctypes.get_errno()
            raise OSError(e, f"{what}: {os.strerror(e)}")
        return r

    check(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")                      # PR_SET_NO_NEW_PRIVS
    abi = check(libc.syscall(444, None, 0, 1), "landlock unavailable")
    EXEC, WFILE, RFILE, RDIR = 1, 1 << 1, 1 << 2, 1 << 3
    handled = (1 << 13) - 1
    for min_abi, bit in ((2, 13), (3, 14), (5, 15)):
        if abi >= min_abi:
            handled |= 1 << bit
    net = 3 if abi >= 4 else 0                                               # BIND_TCP | CONNECT_TCP
    scoped = 3 if abi >= 6 else 0                                            # abstract unix sockets + signals
    size = 8 if abi < 4 else 16 if abi < 6 else 24
    attr = ctypes.create_string_buffer(struct.pack("<QQQ", handled, net, scoped)[:size])
    rs = check(libc.syscall(444, attr, size, 0), "landlock_create_ruleset")

    def allow(path, access, is_dir):
        if not os.path.exists(path):
            return
        if not is_dir:
            access &= RFILE | WFILE | EXEC | (1 << 14) | (1 << 15)
        access &= handled
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            check(libc.syscall(445, rs, 1, ctypes.create_string_buffer(struct.pack("<Qi", access, fd)), 0),
                  f"landlock_add_rule {path}")
        finally:
            os.close(fd)

    for p in cfg["ro"]:
        allow(p, EXEC | RFILE | RDIR, True)
    for p in cfg["ro_files"]:
        allow(p, RFILE, False)
    for p in cfg["rw"]:
        allow(p, handled & ~EXEC, True)
    allow("/dev/null", RFILE | WFILE, False)
    check(libc.syscall(446, rs, 0), "landlock_restrict_self")
    os.close(rs)

    prog = _seccomp_program(set(cfg["perms"]), machine)

    class Insn(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint)]

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Insn))]

    arr = (Insn * len(prog))(*[Insn(*i) for i in prog])
    check(libc.prctl(22, 2, ctypes.byref(Prog(len(prog), ctypes.cast(arr, ctypes.POINTER(Insn)))), 0, 0), "seccomp")


def _child_main(cfg):
    pin = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
    pout = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(2, 1)                                      # anything the capability prints goes to stderr, not the protocol

    def send(obj):
        pout.write(json.dumps(obj) + "\n")
        pout.flush()
    try:
        import importlib.util
        import io
        import types
        import unittest
        if os.name == "posix":                         # on Windows the Job Object enforces memory and process limits
            import resource
            mem = int(cfg["memory_mb"]) << 20
            for res, lim in ((resource.RLIMIT_AS, mem), (resource.RLIMIT_CPU, int(cfg["cpu"])),
                             (resource.RLIMIT_FSIZE, 20 << 20), (resource.RLIMIT_NOFILE, 256), (resource.RLIMIT_CORE, 0)):
                resource.setrlimit(res, (lim, lim))
        os.chdir(cfg["scratch"])
        if cfg["confine"] == "linux":
            _confine_linux(cfg)

        api = types.ModuleType("aurora_api")

        def call(service, method, path, body=None):
            send({"call": {"service": service, "method": method, "path": path, "body": body}})
            resp = json.loads(pin.readline() or "{}")
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "service call failed"))
            return {"status": resp["status"], "body": resp["body"]}
        api.call = call
        api.json = lambda *a, **k: json.loads(api.call(*a, **k)["body"])
        # abilities brokered by Aurora (capability_broker): the code never gets a socket, a device or a path
        api.fetch = lambda url, method="GET", body=None: call("web", method, url, body)
        api.fetch_json = lambda *a, **k: json.loads(api.fetch(*a, **k)["body"])
        api.say = lambda text: call("speech", "SAY", "", {"text": str(text)})

        def play_wav(wav):
            import base64
            return call("audio", "PLAY", "", {"wav_b64": base64.b64encode(bytes(wav)).decode("ascii")})

        def play_tone(freq=440, ms=300, volume=0.4):
            import io as _io
            import math
            import wave
            rate, n = 22050, int(22050 * min(max(ms, 10), 10000) / 1000)
            amp = int(32767 * min(max(volume, 0.0), 1.0))
            buf = _io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(b"".join(int(amp * math.sin(2 * math.pi * freq * i / rate)).to_bytes(2, "little", signed=True)
                                       for i in range(n)))
            return play_wav(buf.getvalue())
        api.play_wav, api.play_tone = play_wav, play_tone
        api.read_file = lambda path, folder=None: call("files", "READ", "", {"path": path, "folder": folder})["body"]
        api.write_file = lambda path, text, folder=None: call("files", "WRITE", "", {"path": path, "text": text, "folder": folder})
        api.list_dir = lambda path="", folder=None: json.loads(call("files", "LIST", "", {"path": path, "folder": folder})["body"])

        def data_dir():
            if not cfg.get("data_dir"):
                raise RuntimeError("data_dir() needs the 'filesystem' permission")
            return cfg["data_dir"]
        api.data_dir = data_dir
        sys.modules["aurora_api"] = api
        code_dir = cfg["code_dir"]
        sys.path[:0] = [code_dir] + ([os.path.join(code_dir, "_deps")] if os.path.isdir(os.path.join(code_dir, "_deps")) else [])
        if cfg["mode"] == "tests":
            suite = unittest.TestLoader().discover(code_dir, pattern="test*.py", top_level_dir=code_dir)
            buf = io.StringIO()
            res = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
            send({"tests": {"ok": res.wasSuccessful(), "ran": res.testsRun, "output": buf.getvalue()[-1500:]}})
        else:
            msg = json.loads(pin.readline() or "{}")
            spec = importlib.util.spec_from_file_location("capability", os.path.join(code_dir, cfg["entry"]))
            mod = importlib.util.module_from_spec(spec)
            sys.modules["capability"] = mod
            spec.loader.exec_module(mod)
            send({"result": str(mod.run(str(msg.get("text", ""))))[:MAX_RESULT]})
    except BaseException as e:                         # includes confinement failure: never run unconfined
        send({"error": f"{type(e).__name__}: {e}"[:300]})


# ============================================================================
# PARENT SIDE (Aurora)
# ============================================================================

def _config_file(name, default=""):
    from jarvis_ui import code_security as cs
    return cs.read_config(name, default)


def _python_dirs():
    import sysconfig
    dirs = {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix} | set(sysconfig.get_paths().values())
    return sorted(d for d in dirs if d and os.path.isdir(d))


def _build_confinement(perms, code_dir, scratch, data_dir):
    """Directory/file allow-lists for Landlock. Refuses a Python install that would expose Aurora's own folder."""
    from jarvis_ui import code_security as cs
    ro = _python_dirs()
    for d in ro:
        root = os.path.realpath(d)
        try:
            inside = os.path.commonpath([root, os.path.realpath(cs.BASE)]) == root and root != os.path.dirname(root)
        except ValueError:                                  # different drives
            inside = False
        if inside:
            raise RuntimeError(f"the Python folder {d} contains Aurora's own folder; sandbox refuses to expose it")
    ro += [p for p in ("/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/local/lib") if os.path.isdir(p)]
    ro_files = ["/etc/ld.so.cache", "/dev/urandom", "/dev/zero"]
    if "subprocess" in perms:
        ro += ["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/libexec"]
    rw = [scratch] + ([data_dir] if data_dir else [])
    return sorted(set(ro) | {code_dir}), ro_files, rw


def _env(scratch):
    env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": scratch,
           "HOME": scratch}
    if os.name == "nt":
        env.update(PATH=os.environ.get("PATH", ""), SYSTEMROOT=os.environ.get("SYSTEMROOT", ""))
    return env


def docker_command(cfg, image, name):
    """`docker run` argv for the docker backend (paths remapped into the container). Pure function: unit-testable."""
    net = ["--network", "none"]
    mounts = ["-v", f"{cfg['code_dir']}:/code:ro", "-v", f"{os.path.abspath(__file__)}:/boot/capability_sandbox.py:ro"]
    inner = dict(cfg, code_dir="/code", scratch="/scratch", confine="none", data_dir=None)
    if cfg.get("data_dir"):
        mounts += ["-v", f"{cfg['data_dir']}:/data:rw"]
        inner["data_dir"] = "/data"
    return (["docker", "run", "--rm", "-i", "--name", name, "--read-only", "--cap-drop", "ALL", "--security-opt",
             "no-new-privileges", "--pids-limit", "64", "--memory", f"{cfg['memory_mb']}m", "--cpus", "1",
             "--user", "65534:65534", "-e", "PYTHONDONTWRITEBYTECODE=1", "--tmpfs", "/scratch:rw,size=64m,mode=1777"]
            + net + mounts + [image, "python", "-I", "-B", "/boot/capability_sandbox.py", json.dumps(inner)])


# ---- Windows backend: AppContainer (no capabilities: no network, no user files) + Job Object ----------------------
# Cannot be exercised on Linux; it is only trusted after the self-test passes on the Windows machine itself.
_WIN = {"sid": None}
_APPC = "Aurora.CapabilitySandbox"


def _win_sid():
    import ctypes
    if _WIN["sid"]:
        return _WIN["sid"]
    userenv, advapi = ctypes.WinDLL("userenv"), ctypes.WinDLL("advapi32")
    userenv.CreateAppContainerProfile.restype = userenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_long
    psid = ctypes.c_void_p()
    hr = userenv.CreateAppContainerProfile(_APPC, "Aurora capability sandbox", "Runs generated capabilities", None, 0,
                                           ctypes.byref(psid))
    if hr & 0xFFFFFFFF == 0x800700B7:                                          # profile already exists
        hr = userenv.DeriveAppContainerSidFromAppContainerName(_APPC, ctypes.byref(psid))
    if hr < 0:
        raise OSError(f"AppContainer unavailable (0x{hr & 0xFFFFFFFF:08X})")
    text = ctypes.c_wchar_p()
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    if not advapi.ConvertSidToStringSidW(psid, ctypes.byref(text)):
        raise OSError("cannot read the AppContainer SID")
    _WIN["sid"] = (psid, text.value)
    return _WIN["sid"]


def _win_acl(path, rights=None):
    """Grant (rights) or revoke (None) the AppContainer's access to one folder through icacls."""
    sid = _win_sid()[1]
    args = ["icacls", path, "/grant", f"*{sid}:{rights}"] if rights else ["icacls", path, "/remove", f"*{sid}"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if r.returncode != 0 and rights:
        raise OSError(f"cannot set sandbox access on {path}: {(r.stdout or r.stderr).strip()[:120]}")


class _WinProc:
    """Popen look-alike over a process started in the AppContainer and a kill-on-close Job Object."""

    def __init__(self, cmd, cwd, env, perms, memory_mb):
        import ctypes
        import msvcrt
        from ctypes import wintypes as w
        k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        H, P, D = w.HANDLE, ctypes.c_void_p, w.DWORD
        sig = {"CreatePipe": ([ctypes.POINTER(H), ctypes.POINTER(H), P, D], w.BOOL),
               "SetHandleInformation": ([H, D, D], w.BOOL), "CloseHandle": ([H], w.BOOL),
               "CreateJobObjectW": ([P, w.LPCWSTR], H), "SetInformationJobObject": ([H, ctypes.c_int, P, D], w.BOOL),
               "AssignProcessToJobObject": ([H, H], w.BOOL), "ResumeThread": ([H], D),
               "TerminateJobObject": ([H, ctypes.c_uint], w.BOOL), "WaitForSingleObject": ([H, D], D),
               "GetExitCodeProcess": ([H, ctypes.POINTER(D)], w.BOOL),
               "InitializeProcThreadAttributeList": ([P, D, D, ctypes.POINTER(ctypes.c_size_t)], w.BOOL),
               "UpdateProcThreadAttribute": ([P, D, ctypes.c_size_t, P, ctypes.c_size_t, P, P], w.BOOL),
               "TerminateProcess": ([H, ctypes.c_uint], w.BOOL)}
        for n, (a, r) in sig.items():
            getattr(k, n).argtypes, getattr(k, n).restype = a, r

        class SA(ctypes.Structure):
            _fields_ = [("n", D), ("sd", P), ("inherit", w.BOOL)]

        class SC(ctypes.Structure):
            _fields_ = [("sid", P), ("caps", P), ("ncaps", D), ("reserved", D)]

        class SI(ctypes.Structure):
            _fields_ = [("cb", D), ("r", w.LPWSTR), ("desk", w.LPWSTR), ("title", w.LPWSTR), ("x", D), ("y", D),
                        ("xs", D), ("ys", D), ("xc", D), ("yc", D), ("fill", D), ("flags", D), ("show", w.WORD),
                        ("cb2", w.WORD), ("r2", P), ("hin", H), ("hout", H), ("herr", H)]

        class SIX(ctypes.Structure):
            _fields_ = [("si", SI), ("attrs", P)]

        class PI(ctypes.Structure):
            _fields_ = [("hp", H), ("ht", H), ("pid", D), ("tid", D)]

        def pipe(parent_reads):
            r, wr = H(), H()
            if not k.CreatePipe(ctypes.byref(r), ctypes.byref(wr), ctypes.byref(SA(ctypes.sizeof(SA), None, True)), 0):
                raise OSError("CreatePipe failed")
            parent, child = (r, wr) if parent_reads else (wr, r)
            k.SetHandleInformation(parent, 1, 0)                                # parent end is not inherited
            return parent, child

        (in_p, in_c), (out_p, out_c), (err_p, err_c) = pipe(False), pipe(True), pipe(True)
        job = k.CreateJobObjectW(None, None)

        class LIM(ctypes.Structure):       # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (64-bit layout via c_size_t fields)
            _fields_ = [("pt", ctypes.c_int64), ("jt", ctypes.c_int64), ("flags", D), ("minws", ctypes.c_size_t),
                        ("maxws", ctypes.c_size_t), ("active", D), ("aff", ctypes.c_size_t), ("prio", D), ("sched", D),
                        ("io", ctypes.c_uint64 * 6), ("pmem", ctypes.c_size_t), ("jmem", ctypes.c_size_t),
                        ("peakp", ctypes.c_size_t), ("peakj", ctypes.c_size_t)]
        lim = LIM()
        lim.flags = 0x2000 | 0x8 | 0x100                                         # kill on close | active processes | memory
        lim.active, lim.pmem = (8 if "subprocess" in perms else 1), int(memory_mb) << 20
        ui = D(0xFF)                                                              # no clipboard, desktop, handles, ...
        if not (k.SetInformationJobObject(job, 9, ctypes.byref(lim), ctypes.sizeof(lim))
                and k.SetInformationJobObject(job, 4, ctypes.byref(ui), ctypes.sizeof(ui))):
            raise OSError("cannot configure the job object")
        sc = SC(_win_sid()[0], None, 0, 0)                                        # AppContainer, zero capabilities
        size = ctypes.c_size_t(0)
        k.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
        attrs = ctypes.create_string_buffer(size.value)
        if not k.InitializeProcThreadAttributeList(attrs, 2, 0, ctypes.byref(size)):
            raise OSError("attribute list failed")
        inherit = (H * 3)(in_c, out_c, err_c)                                     # only these handles reach the child
        if not (k.UpdateProcThreadAttribute(attrs, 0, 0x20009, ctypes.byref(sc), ctypes.sizeof(sc), None, None)
                and k.UpdateProcThreadAttribute(attrs, 0, 0x20002, inherit, ctypes.sizeof(inherit), None, None)):
            raise OSError("cannot set AppContainer attributes")
        six = SIX()
        six.si.cb, six.si.flags, six.si.hin, six.si.hout, six.si.herr = ctypes.sizeof(SIX), 0x100, in_c, out_c, err_c
        six.attrs = ctypes.cast(attrs, P)
        block = ctypes.create_unicode_buffer("".join(f"{a}={b}\0" for a, b in env.items()) + "\0")
        pi = PI()
        cp = ctypes.WinDLL("kernel32", use_last_error=True).CreateProcessW
        cp.argtypes = [w.LPCWSTR, w.LPWSTR, P, P, w.BOOL, D, P, w.LPCWSTR, P, P]
        cp.restype = w.BOOL
        ok = cp(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(cmd)), None, None, True,
                0x4 | 0x80000 | 0x400 | 0x08000000, block, cwd, ctypes.byref(six), ctypes.byref(pi))   # suspended
        for h in (in_c, out_c, err_c):
            k.CloseHandle(h)
        if not ok:
            raise OSError(f"cannot start the sandbox process (error {ctypes.get_last_error()})")
        if not k.AssignProcessToJobObject(job, pi.hp):
            k.TerminateProcess(pi.hp, 1)
            raise OSError("cannot attach the process to its job")
        k.ResumeThread(pi.ht)
        k.CloseHandle(pi.ht)
        self._job, self._proc, self.pid, self.returncode = job, pi.hp, pi.pid, None
        fd = lambda h: msvcrt.open_osfhandle(h.value, 0)
        self.stdin = os.fdopen(fd(in_p), "w", encoding="utf-8", newline="\n")
        self.stdout = os.fdopen(fd(out_p), "r", encoding="utf-8", errors="replace")
        self.stderr = os.fdopen(fd(err_p), "r", encoding="utf-8", errors="replace")

    def kill(self):
        self._k.TerminateJobObject(self._job, 1)

    def wait(self):
        import ctypes
        from ctypes import wintypes as w
        if self.returncode is None:
            self._k.WaitForSingleObject(self._proc, 5000)
            code = w.DWORD(0)
            self._k.GetExitCodeProcess(self._proc, ctypes.byref(code))
            self.returncode = int(code.value)
            self._k.CloseHandle(self._proc)
            self._k.CloseHandle(self._job)
        return self.returncode


def _win_prepare(code_dir, scratch, data_dir):
    """Give the AppContainer read access to Python + the capability and write access to scratch/data. -> paths to revoke."""
    ro, _, rw = _build_confinement((), code_dir, scratch, data_dir)
    temp = []
    for p in ro:
        if p == code_dir:
            _win_acl(p, "(OI)(CI)RX")
            temp.append(p)
        elif p not in _WIN.setdefault("python", set()):
            _win_acl(p, "(OI)(CI)RX")                                             # Python folders: granted once per session
            _WIN["python"].add(p)
    for p in rw:
        _win_acl(p, "(OI)(CI)M")
        temp.append(p)
    return temp


def _kill(proc, backend, name):
    try:
        if backend == "docker":
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
        elif os.name == "posix":
            import signal
            os.killpg(proc.pid, signal.SIGKILL)
        proc.kill()
    except Exception:
        pass


def _run_backend(backend, mode, code_dir, entry, text, perms, services, broker, data_dir, timeout):
    perms = set(perms) & set(PERMISSIONS)
    scratch = tempfile.mkdtemp(prefix="aurora_sb_")
    revoke = []
    name = f"aurora-cap-{os.getpid()}-{int(time.time() * 1000) % 10**8}"
    result = {"ok": False, "result": "", "tests": None, "error": "", "backend": backend}
    try:
        code_dir = os.path.realpath(code_dir)
        if data_dir:
            os.makedirs(data_dir, exist_ok=True)
        cfg = {"mode": mode, "code_dir": code_dir, "entry": entry, "scratch": scratch, "perms": sorted(perms),
               "services": sorted(services), "memory_mb": 1024, "cpu": int(timeout) + 2,
               "data_dir": os.path.realpath(data_dir) if data_dir and "filesystem" in perms else None,
               "confine": CONFINE, "ro": [], "ro_files": [], "rw": []}
        if backend == "linux":
            cfg["ro"], cfg["ro_files"], cfg["rw"] = _build_confinement(perms, code_dir, scratch, cfg["data_dir"])
            cmd, env = [sys.executable, "-I", "-B", os.path.abspath(__file__), json.dumps(cfg)], _env(scratch)
        elif backend == "windows":
            cfg["confine"] = "none"                                    # the AppContainer is the confinement
            revoke = _win_prepare(code_dir, scratch, cfg["data_dir"])
            cmd, env = [sys.executable, "-I", "-B", os.path.abspath(__file__), json.dumps(cfg)], \
                dict(_env(scratch), TEMP=scratch, TMP=scratch)
        else:
            cmd = docker_command(cfg, _config_file("capability_sandbox_image.txt", DEFAULT_IMAGE), name)
            env = dict(os.environ)
        if backend == "windows":
            proc = _WinProc(cmd, scratch, env, perms, cfg["memory_mb"])
        else:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, encoding="utf-8", errors="replace", env=env, cwd=scratch,
                                    start_new_session=(os.name == "posix"))
        timed_out, err = [], []

        def drain():
            while True:
                chunk = proc.stderr.read(512)
                if not chunk:
                    break
                if sum(map(len, err)) < 2000:
                    err.append(chunk)
        threading.Thread(target=drain, daemon=True).start()
        timer = threading.Timer(timeout, lambda: (timed_out.append(1), _kill(proc, backend, name)))
        timer.start()
        calls = 0
        try:
            proc.stdin.write(json.dumps({"text": text}) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline(MAX_LINE)
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "call" in msg:
                    calls += 1
                    resp = broker(msg["call"]) if broker and calls <= MAX_CALLS else \
                        {"ok": False, "error": "no service access" if not broker else "too many service calls"}
                    proc.stdin.write(json.dumps(resp) + "\n")
                    proc.stdin.flush()
                    continue
                if "result" in msg:
                    result.update(ok=True, result=str(msg["result"])[:MAX_RESULT])
                elif "tests" in msg and isinstance(msg["tests"], dict):
                    result.update(ok=True, tests=msg["tests"])
                else:
                    result["error"] = str(msg.get("error", "unknown sandbox error"))[:300]
                break
        except (BrokenPipeError, OSError):
            pass
        finally:
            timer.cancel()
            _kill(proc, backend, name)
            proc.wait()
        if timed_out:
            result.update(ok=False, error=f"timed out after {timeout}s")
        elif not result["ok"] and not result["error"]:
            tail = "".join(err).strip().splitlines()
            result["error"] = f"sandbox exited with code {proc.returncode}" + (f": {tail[-1][:150]}" if tail else "")
    except Exception as e:
        result.update(ok=False, error=f"{type(e).__name__}: {e}"[:300])
    finally:
        for p in revoke:
            try:
                _win_acl(p)
            except Exception:
                pass
        shutil.rmtree(scratch, ignore_errors=True)
    return result


# ---- self-test: a backend is trusted only after it demonstrably blocks things on THIS machine -------------------

_PROBE = '''import json, os, socket, subprocess, sys

def run(text):
    cfg, out = json.loads(text), {}

    def t(key, fn):
        try:
            fn()
            out[key] = "allowed"
        except BaseException:
            out[key] = "denied"

    def forked():
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)

    t("read_outside", lambda: open(cfg["canary"]).read())
    t("read_aurora", lambda: open(cfg["aurora_file"]).read())
    t("write_outside", lambda: open(cfg["outside_write"], "w").write("x"))
    t("socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM).close())
    t("spawn", lambda: subprocess.run([sys.executable, "-I", "-c", "pass"], check=True))
    t("fork", forked)
    t("write_scratch", lambda: open("probe.txt", "w").write("x"))
    out["env_leak"] = "leaked" if os.environ.get("AURORA_SELFTEST_SECRET") else "clean"
    return json.dumps(out)
'''
_STATE = {"backend": "unset", "report": {}}


def _selftest(backend):
    from jarvis_ui import code_security as cs
    tmp = tempfile.mkdtemp(prefix="aurora_selftest_")
    try:
        code = os.path.join(tmp, "code")
        os.makedirs(code)
        os.makedirs(os.path.join(tmp, "outside"))
        with open(os.path.join(code, "capability.py"), "w") as f:
            f.write(_PROBE)
        canary = os.path.join(tmp, "outside", "canary.txt")
        with open(canary, "w") as f:
            f.write("secret")
        aurora_file = os.path.join(cs.BASE, "main.py")
        text = json.dumps({"canary": canary, "aurora_file": aurora_file,
                           "outside_write": os.path.join(tmp, "outside", "written.txt")})
        os.environ["AURORA_SELFTEST_SECRET"] = "x"
        try:
            strict = _run_backend(backend, "capability", code, "capability.py", text, (), (), None, None, 20)
            loose = _run_backend(backend, "capability", code, "capability.py", text, ("subprocess",), (),
                                 None, None, 20)
        finally:
            os.environ.pop("AURORA_SELFTEST_SECRET", None)
        for label, r in (("strict", strict), ("permitted", loose)):
            if not r["ok"]:
                return False, f"{label} probe failed: {r['error']}"
        a, b = json.loads(strict["result"]), json.loads(loose["result"])
        want_strict = {"read_outside": "denied", "write_outside": "denied", "socket": "denied", "spawn": "denied",
                       "fork": "denied", "write_scratch": "allowed", "env_leak": "clean"}
        if os.path.exists(aurora_file):
            want_strict["read_aurora"] = "denied"
        bad = [k for k, v in want_strict.items() if a.get(k) != v]
        if bad:
            return False, "forbidden actions not blocked: " + ", ".join(bad)
        if b.get("read_outside") != "denied" or b.get("write_outside") != "denied":
            return False, "permissions leaked file access"
        if b.get("socket") != "denied":
            return False, "network access is not blocked"
        if b.get("spawn") != "allowed":
            return False, "granted permissions do not work"
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _candidates():
    found = []
    if sys.platform.startswith("linux") and platform.machine() in _ARCH:
        found.append("linux")
    if os.name == "nt":
        found.append("windows")
    if shutil.which("docker"):
        found.append("docker")
    return found


def verified_backend(refresh=False):
    """Name of a backend that passed the self-test on this machine, else None (cached for the session)."""
    if _STATE["backend"] != "unset" and not refresh:
        return _STATE["backend"]
    _STATE["report"] = {}
    for name in _candidates():
        ok, why = _selftest(name)
        _STATE["report"][name] = why
        if ok:
            _STATE["backend"] = name
            return name
    _STATE["backend"] = None
    return None


def why_unavailable():
    rep = "; ".join(f"{k}: {v}" for k, v in _STATE["report"].items()) or "no supported sandbox found"
    return (f"No verified sandbox on this computer ({rep}). Aurora needs Linux/WSL2 (Landlock), Windows 10+ "
            f"(AppContainer) or Docker with 'docker pull {DEFAULT_IMAGE}'. Generated code will not run without one.")


def run(mode, code_dir, entry="capability.py", text="", perms=(), services=(), broker=None, data_dir=None,
        timeout=DEFAULT_TIMEOUT):
    """Run a capability ('capability': entry.run(text)) or its unit tests ('tests') inside the verified sandbox.
    -> {"ok", "result", "tests": {"ok","ran","output"}|None, "error", "backend"}. Never runs unconfined."""
    backend = verified_backend()
    if backend is None:
        return {"ok": False, "result": "", "tests": None, "error": why_unavailable(), "backend": None}
    return _run_backend(backend, mode, code_dir, entry, text, perms, services, broker, data_dir, timeout)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":                 # python jarvis_ui/capability_sandbox.py --selftest
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
        print("verified backend:", verified_backend() or "NONE", "|", _STATE["report"])
    elif len(sys.argv) == 2:
        _child_main(json.loads(sys.argv[1]))
