"""Helpers for the tests that run a stand-in `llama-server` (stand_in_llama.py) on PATH."""
import os
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tiny_gguf(path):
    """A GGUF with no tensors and no metadata: complete as far as the manager's size check goes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(64))


class StandIn:
    """A folder with a `llama-server` program in bin/, the control files in ctl/, and the model files the manager
    looks for: the 9B's under home/.cache/klavis-models and the 27B's under models/ (every file a tiny valid GGUF)."""

    def __init__(self, root):
        self.root = Path(root)
        self.bin, self.ctl = self.root / "bin", self.root / "ctl"
        self.home, self.models = self.root / "home", self.root / "models"
        self.cache = self.home / ".cache" / "klavis-models"
        self.bin.mkdir(parents=True)
        self.ctl.mkdir()
        prog = self.bin / "llama-server"
        prog.write_text(f"#!{sys.executable}\nimport runpy\nrunpy.run_path({str(HERE / 'stand_in_llama.py')!r}, run_name='__main__')\n")
        prog.chmod(0o755)
        for name in ("Qwen3.5-9B-Q4_K_M.gguf", "mmproj-Qwen3.5-9B-F16.gguf"):
            tiny_gguf(self.cache / name)
        for name in ("Qwen3.8-27B-UD-IQ3_S.gguf", "mtp-Qwen3.8-27B-Q4_0.gguf", "mmproj-Qwen3.8-27B-F16.gguf"):
            tiny_gguf(self.models / name)
        self.processes = []

    @property
    def env(self):
        return {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "HOME": str(self.home),
                "STAND_IN_DIR": str(self.ctl)}

    def mode(self, model_file, mode):
        (self.ctl / f"{model_file}.mode").write_text(mode)

    def go(self, model_file):
        (self.ctl / f"{model_file}.go").write_text("")

    def release(self, model_file):
        """Let an answer held by STAND_IN_ANSWER_HOLD finish."""
        (self.ctl / f"{model_file}.release").write_text("")

    def pid(self, model_file):
        p = self.ctl / f"{model_file}.pid"
        return int(p.read_text()) if p.exists() and p.read_text().strip() else None

    def args(self, model_file):
        import json
        return json.loads((self.ctl / f"{model_file}.args").read_text())

    def other_server(self, port):
        """A llama-server-like program this test starts on its own, to prove the app never touches one it did not
        start. Its pid is returned; close() ends it."""
        self.mode("other.gguf", "")
        p = subprocess.Popen([str(self.bin / "llama-server"), "-m", "other.gguf", "--port", str(port)], env=self.env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.processes.append(p)
        wait_for(lambda: self.pid("other.gguf") == p.pid)
        return p.pid

    def _is_stand_in(self, model_file, pid):
        """Whether `pid` is still the stand-in that wrote ctl/<model_file>.pid: its command line must carry the
        arguments it recorded in the .args file, so a pid the system gave to something else is never touched."""
        try:
            argv = " ".join(self.args(model_file))
            cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True).stdout
        except (OSError, ValueError):
            return False
        return bool(argv) and str(self.bin / "llama-server") in cmd and cmd.strip().endswith(argv)

    def close(self):
        for p in self.processes:   # only what this helper started
            if p.poll() is None:
                p.send_signal(signal.SIGKILL)
                p.wait()
        # A stand-in whose tutor was killed rather than stopped has no parent to end it; its own pid file finds it.
        for f in self.ctl.glob("*.pid"):
            model_file = f.name[:-len(".pid")]
            pid = self.pid(model_file)
            if pid and alive(pid) and self._is_stand_in(model_file, pid):
                os.kill(pid, signal.SIGKILL)


def wait_for(cond, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True
