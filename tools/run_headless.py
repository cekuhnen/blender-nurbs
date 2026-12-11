"""Run a headless Blender script (or any command) under a memory and time watchdog.

    python3 tools/run_headless.py tests/test_iges.py
    python3 tools/run_headless.py --max-mem 4G --timeout 300 scratch/diag.py -- file.igs
    python3 tools/run_headless.py --cmd python3 scratch/fit.py

A runaway test or diagnostic (a dense sample fed to an all-pairs numpy distance, an
endless parse loop) can fill a Mac's memory in a minute and freeze it; macOS then
books the memory under whichever app started the run. This wrapper starts the run,
measures the memory of its whole process tree twice a second (on macOS the physical
footprint, which counts compressed and swapped pages, unlike RSS) and kills the tree
when it passes --max-mem or runs past --timeout.

Output passes straight through. On a kill a line starting "WATCHDOG:" goes to stdout
and stderr, so a `2>&1 | grep` keeps it when its pattern includes WATCHDOG. Exit
status: the run's own (1 when a Blender script raises), 124 on timeout, 125 when over memory. At the end a one-line
summary gives the peak memory and the time.

Defaults come from NURBS_TEST_MAX_MEM (16G) and NURBS_TEST_TIMEOUT (900 s); Blender is
$BLENDER, else /Applications/Blender.app, else `blender` on the PATH.
Blender runs get `-b --factory-startup`; a guard inside Blender also exits it when this
wrapper dies (killed by a tool timeout, say), so no orphaned run keeps growing.
"""

import argparse
import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time

POLL = 0.5
GUARD = ("import os, threading, time\n"
         "def _nurbs_watch(p=os.getppid()):\n"
         "    while True:\n"
         "        time.sleep(1.0)\n"
         "        if os.getppid() != p:\n"
         "            os._exit(70)\n"
         "threading.Thread(target=_nurbs_watch, daemon=True).start()\n")


def parse_size(s):
    s = str(s).strip().upper().rstrip("B")
    mul = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}.get(s[-1:], 1)
    return int(float(s[:-1] if s[-1:] in "KMGT" else s) * mul)


def human(n):
    return f"{n / (1 << 30):.2f} GB" if n >= 1 << 30 else f"{n / (1 << 20):.0f} MB"


def find_blender():
    for c in (os.environ.get("BLENDER"), "/Applications/Blender.app/Contents/MacOS/Blender",
              shutil.which("blender")):
        if c and os.path.exists(c):
            return c
    sys.exit("run_headless: no Blender found; set $BLENDER or pass --blender")


# --- memory of one process ---------------------------------------------------------

_libproc = None
if sys.platform == "darwin":
    try:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    except OSError:
        _libproc = None


def proc_mem(pid):
    """Bytes the process holds: macOS phys_footprint, Linux RSS + swap, else 0."""
    if _libproc is not None:
        buf = (ctypes.c_uint64 * 64)()                    # rusage_info_v2 fits easily
        if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) == 0:
            return int(buf[2 + 7])                        # 16-byte uuid, then ri_phys_footprint is the 8th u64
        return 0
    try:
        tot = 0
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmSwap:")):
                    tot += int(line.split()[1]) * 1024
        return tot
    except OSError:
        return 0


def tree(root):
    """The root and all its descendants (by parent pid)."""
    try:
        out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return [root]
    kids = {}
    for r in out.splitlines():
        f = r.split()
        if len(f) == 2:
            kids.setdefault(int(f[1]), []).append(int(f[0]))
    seen, todo = [], [root]
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.append(p)
        todo.extend(kids.get(p, ()))
    return seen


def kill_tree(root):
    pids = tree(root)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for p in reversed(pids):
            try:
                os.kill(p, sig)
            except OSError:
                pass
        t = time.time()
        while time.time() - t < 2.0 and any(_alive(p) for p in pids):
            time.sleep(0.1)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                                  # a zombie child counts as gone
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        return True


def say(msg):
    """To stdout and stderr, once when both go to the same place (2>&1)."""
    try:
        same = os.path.samestat(os.fstat(1), os.fstat(2))
    except OSError:
        same = False
    for stream in (sys.stderr,) if same else (sys.stdout, sys.stderr):
        print(msg, file=stream, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-mem", default=os.environ.get("NURBS_TEST_MAX_MEM", "16G"),
                    help="kill above this much memory for the whole run (default 16G)")
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("NURBS_TEST_TIMEOUT", 900)),
                    help="kill after this many seconds (default 900; 0 = none)")
    ap.add_argument("--blender", help="Blender executable (default $BLENDER or /Applications/Blender.app)")
    ap.add_argument("--blend", help="a .blend file to open before the script")
    ap.add_argument("--cmd", action="store_true", help="run the arguments as a command, not a Blender script")
    ap.add_argument("--quiet", action="store_true", help="no summary line at the end")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="script [-- script args] or, with --cmd, a command")
    a = ap.parse_args(argv)
    if not a.args:
        ap.error("nothing to run")
    limit = parse_size(a.max_mem)

    if a.cmd:
        cmd = a.args
    else:
        script, rest = a.args[0], a.args[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        cmd = [a.blender or find_blender(), "-b", "--factory-startup"]
        if a.blend:
            cmd.append(a.blend)
        cmd += ["--python-exit-code", "1", "--python-expr", GUARD, "--python", script]
        if rest:
            cmd += ["--"] + rest

    t0 = time.time()
    proc = subprocess.Popen(cmd)
    peak, verdict = 0, None

    def on_signal(signum, _frame):
        kill_tree(proc.pid)
        sys.exit(128 + signum)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, on_signal)

    while proc.poll() is None:
        used = sum(proc_mem(p) for p in tree(proc.pid))
        peak = max(peak, used)
        el = time.time() - t0
        if used > limit:
            verdict = (125, f"WATCHDOG: killed at {human(used)} (limit {human(limit)}) after {el:.0f} s")
        elif a.timeout and el > a.timeout:
            verdict = (124, f"WATCHDOG: killed after {el:.0f} s (timeout {a.timeout:.0f} s), {human(used)} in use")
        if verdict:
            kill_tree(proc.pid)
            proc.wait()
            say(verdict[1])
            return verdict[0]
        time.sleep(POLL)

    if not a.quiet:
        print(f"watchdog: peak {human(peak)}, {time.time() - t0:.1f} s, exit {proc.returncode}",
              file=sys.stderr, flush=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
