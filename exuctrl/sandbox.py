"""Run a submission out of process and expose it as a Controller (.start / .act).

The grader (simulator + scoring) runs in the trusted parent process; the submission runs in a child.
That split is the real security boundary: whatever the child does, it only ever controls its own
actions. Backends decide how much the child itself is locked down:

  subprocess  python -I -B, minimal env, rlimits, temp cwd. For dev, Kaggle, HPC.
  docker      + no network, read-only fs, non-root, capped CPU/memory/pids. For evals you publish.
  prefix      any command prefix, e.g. for Apptainer on an HPC cluster:
              EXUCTRL_PREFIX="apptainer exec --containall --cleanenv sandbox.sif"
"""
from __future__ import annotations

import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .scenario import ControllerError

RUNNER = Path(__file__).with_name("runner_child.py")
CHILD_ENV = {
    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
}


def _limits():  # POSIX child only
    import resource
    gb = 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (4 * gb, 4 * gb))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 300))
    os.setsid()


class ChildController:
    """Proxy to a child process. Raises ControllerError on any failure or timeout."""

    # CPU-time budgets (what the prompt promises) and wall-clock limits (only to detect hangs)
    START_CPU = 2.0
    ACT_CPU = 0.05

    def __init__(self, cmd: list[str], code: str, env: dict | None = None, cwd: str | None = None,
                 load_timeout: float = 60.0, start_timeout: float = 30.0, act_timeout: float = 5.0):
        self.act_timeout = act_timeout
        self.start_timeout = start_timeout
        posix = os.name == "posix"
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=env, cwd=cwd, text=True, bufsize=1, preexec_fn=_limits if posix and env is not None else None,
        )
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        self._call({"cmd": "load", "code": code}, load_timeout, "load_error")

    def _reader(self):
        try:
            for line in self.proc.stdout:
                self.q.put(line)
        finally:
            self.q.put(None)

    def _call(self, msg: dict, timeout: float, fail_kind: str) -> dict:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise ControllerError("crash", f"child exited ({e})")
        try:
            line = self.q.get(timeout=timeout)
        except queue.Empty:
            raise ControllerError("timeout", f"{msg['cmd']} took longer than {timeout}s")
        if line is None:
            raise ControllerError("crash", f"child exited during {msg['cmd']} (code {self.proc.poll()})")
        try:
            reply = json.loads(line)
        except ValueError:
            raise ControllerError("crash", "malformed reply")
        if "error" in reply:
            raise ControllerError(reply["error"], reply.get("detail", ""))
        return reply

    def start(self, params: dict) -> None:
        reply = self._call({"cmd": "start", "params": params}, self.start_timeout, "init_error")
        if float(reply.get("cpu", 0.0)) > self.START_CPU:
            raise ControllerError("timeout", f"make_controller used {reply['cpu']:.2f}s CPU (limit {self.START_CPU}s)")

    def act(self, obs, t: float) -> float:
        reply = self._call({"cmd": "act", "obs": [float(v) for v in obs], "t": float(t)}, self.act_timeout,
                           "runtime_error")
        if float(reply.get("cpu", 0.0)) > self.ACT_CPU:
            raise ControllerError("timeout", f"control() used {reply['cpu'] * 1000:.0f} ms CPU "
                                             f"(limit {self.ACT_CPU * 1000:.0f} ms)")
        u = reply.get("u")
        if not isinstance(u, (int, float)):
            raise ControllerError("invalid_action", repr(u))
        return float(u)

    def close(self):
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(json.dumps({"cmd": "exit"}) + "\n")
                self.proc.stdin.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.stdin.close()
        except Exception:  # noqa: BLE001  (broken pipe if the child already died)
            pass
        try:
            self.proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Sandbox:
    kind = "base"

    def __init__(self, act_timeout: float = 5.0):
        self.act_timeout = act_timeout

    def open(self, code: str) -> ChildController:
        raise NotImplementedError


class SubprocessSandbox(Sandbox):
    kind = "subprocess"

    def open(self, code: str) -> ChildController:
        env = dict(CHILD_ENV, PATH=os.environ.get("PATH", ""))
        if os.name != "posix":  # Windows needs a few system variables to start Python
            for k in ("SYSTEMROOT", "TEMP", "TMP"):
                if k in os.environ:
                    env[k] = os.environ[k]
        cwd = tempfile.mkdtemp(prefix="exuctrl_")
        try:
            return ChildController([sys.executable, "-I", "-B", str(RUNNER)], code, env=env, cwd=cwd,
                                   act_timeout=self.act_timeout)
        finally:
            shutil.rmtree(cwd, ignore_errors=True)


class DockerSandbox(Sandbox):
    """docker build -t exuctrl-sandbox docker/"""
    kind = "docker"

    def __init__(self, image: str = "exuctrl-sandbox", **kw):
        super().__init__(**kw)
        self.image = image
        if shutil.which("docker") is None:
            raise RuntimeError("docker not found")

    def open(self, code: str) -> ChildController:
        cmd = ["docker", "run", "-i", "--rm", "--network", "none", "--read-only",
               "--tmpfs", "/tmp:rw,size=16m", "--cpus", "1", "--memory", "1g", "--memory-swap", "1g",
               "--pids-limit", "32", "--user", "65534:65534", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges",
               *sum((["-e", f"{k}={v}"] for k, v in CHILD_ENV.items()), []),
               "-v", f"{RUNNER}:/opt/runner_child.py:ro", self.image, "python", "-I", "-B", "/opt/runner_child.py"]
        # container start-up is slow, so the first (load) call gets a long timeout
        return ChildController(cmd, code, env=None, load_timeout=60.0, act_timeout=self.act_timeout)


class PrefixSandbox(Sandbox):
    """Arbitrary wrapper command, e.g. Apptainer:  EXUCTRL_PREFIX='apptainer exec --containall --cleanenv x.sif'"""
    kind = "prefix"

    def __init__(self, prefix: str | None = None, python: str = "python3", **kw):
        super().__init__(**kw)
        self.prefix = shlex.split(prefix or os.environ.get("EXUCTRL_PREFIX", ""))
        if not self.prefix:
            raise RuntimeError("set EXUCTRL_PREFIX or pass prefix=")
        self.python = python

    def open(self, code: str) -> ChildController:
        cmd = [*self.prefix, self.python, "-I", "-B", str(RUNNER)]
        env = dict(os.environ, **CHILD_ENV)
        return ChildController(cmd, code, env=env, load_timeout=60.0, act_timeout=self.act_timeout)


def make_sandbox(kind: str = "subprocess", **kw) -> Sandbox:
    if kind == "subprocess":
        return SubprocessSandbox(**kw)
    if kind == "docker":
        return DockerSandbox(**kw)
    if kind == "prefix":
        return PrefixSandbox(**kw)
    if kind == "auto":
        if shutil.which("docker") and subprocess.run(["docker", "image", "inspect", "exuctrl-sandbox"],
                                                     capture_output=True).returncode == 0:
            return DockerSandbox(**kw)
        return SubprocessSandbox(**kw)
    raise ValueError(kind)
