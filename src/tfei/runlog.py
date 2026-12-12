"""Run logging: every script run leaves an auditable record next to its outputs.

    run_dir = start_run(out_dir, "gate1", args, inputs=[manifest, splits])
    ...
    mark_ok()   # last line of main()

writes <out_dir>/logs/<timestamp>_<name>/
    run.json  - start/end time, status, command line, all arguments, host, Python and
                package versions, SHA-256 of every input file, SHA-256 of every source file
                under src/ and scripts/ (code version; plus git commit if the project is a repo)
    run.log   - full console output (stdout + stderr), timestamped
and returns that directory. Outputs from earlier runs are never overwritten by the log.
"""
from __future__ import annotations

import atexit
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "mne", "pyedflib", "torch", "captum"]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh, self._bol = stream, fh, True

    def write(self, s):
        self.stream.write(s)
        for part in s.splitlines(keepends=True):
            if self._bol:
                self.fh.write(dt.datetime.now().strftime("%H:%M:%S "))
            self.fh.write(part)
            self._bol = part.endswith("\n")
        self.fh.flush()

    def flush(self):
        self.stream.flush()
        self.fh.flush()


def _versions() -> dict:
    v = {"python": sys.version.split()[0], "platform": platform.platform(), "host": platform.node()}
    for p in PACKAGES:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return v


def _git() -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return r.stdout.strip() + ("+dirty" if dirty else "")
    except OSError:
        return None


def start_run(out_dir: Path, name: str, args, inputs: list[Path] = ()) -> Path:
    start = dt.datetime.now()
    base = Path(out_dir) / "logs" / f"{start:%Y%m%d-%H%M%S}_{name}"
    run_dir, k = base, 1
    while run_dir.exists():  # two runs in the same second never share a log
        run_dir, k = base.with_name(f"{base.name}_{k}"), k + 1
    run_dir.mkdir(parents=True)
    code = {str(p.relative_to(ROOT)).replace("\\", "/"): _sha256(p)
            for d in ("src", "scripts") for p in sorted((ROOT / d).rglob("*.py"))}
    rec = dict(name=name, status="running", start=start.isoformat(timespec="seconds"),
               argv=sys.argv, args={k: str(v) for k, v in vars(args).items()},
               inputs={str(p): _sha256(Path(p)) for p in inputs if Path(p).exists()},
               git=_git(), code_sha256=code, env=_versions())
    jpath = run_dir / "run.json"
    jpath.write_text(json.dumps(rec, indent=1))

    fh = open(run_dir / "run.log", "a", encoding="utf-8")
    sys.stdout, sys.stderr = _Tee(sys.__stdout__, fh), _Tee(sys.__stderr__, fh)
    print(f"run log: {run_dir}")

    state = {"ok": False}
    prev_hook = sys.excepthook

    def _hook(*exc):
        state["exc"] = repr(exc[1])
        prev_hook(*exc)
    sys.excepthook = _hook

    def _finish():
        rec.update(end=dt.datetime.now().isoformat(timespec="seconds"),
                   status="ok" if state["ok"] else "failed", error=state.get("exc"))
        jpath.write_text(json.dumps(rec, indent=1))
        sys.stdout.flush()
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        fh.close()
    atexit.register(_finish)

    _STATE.clear()
    _STATE.update(state=state)
    return run_dir


_STATE: dict = {}


def mark_ok():
    """Call as the last line of main(); a run without it is recorded as failed."""
    _STATE["state"]["ok"] = True
