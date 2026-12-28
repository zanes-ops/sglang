"""Disposable SGLang services. No mutation of the user's checkout or existing engines."""

import hashlib
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import requests

ROOT = Path.cwd()
PKG = ROOT / "python/sglang"
CLOCK = time.monotonic
SECRET = secrets.token_hex(22)
TP = int(os.environ.get("TP", "2"))
MODEL = os.environ["MODEL"]
LANE = os.environ["LANE"]
LIVE = LANE in ("live", "both", "warm")
DEADLINE = 300


def need(condition, why):
    if not condition:
        raise RuntimeError(str(why)[:620])


def emit(event_type, **kw):
    msg = json.dumps(
        dict(event=event_type, ts=time.time(), lane=LANE, **kw),
        ensure_ascii=False,
        allow_nan=False,
    )
    line = "BENCH " + msg.replace(SECRET, "[secret]")
    print(line, flush=True)
    if root := os.environ.get("ARTIFACTS"):
        with (Path(root) / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line[6:] + "\n")


def stamp(t):
    return round(CLOCK() - t, 5)


def at(root, p):
    target = root / p
    need(target.resolve().is_relative_to(root.resolve()) and not target.is_symlink(), p)
    return target


def install(files):
    for k, v in files.items():
        path = at(PKG, k)
        if v is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(v, encoding="utf-8")


def digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def read(root, paths):
    return {
        k: (at(root, k).read_bytes().decode("utf-8") if at(root, k).exists() else None)
        for k in paths
    }


def flags():
    args = [
        "--model-path",
        MODEL,
        "--host",
        "127.0.0.1",
        "--random-seed",
        "42751",
        "--tp-size",
        str(TP),
        "--disable-flashinfer-autotune",
    ]
    args += [
        "--sampling-backend",
        "pytorch",
        "--max-running-requests",
        "24",
        "--mem-fraction-static",
        "0.38",
        "--cuda-graph-max-bs-decode",
        "16",
        "--cuda-graph-max-bs-prefill",
        "512",
        "--chunked-prefill-size",
        "512",
        "--bf16-gemm-backend",
        "torch",
        "--enable-fused-qk-norm-rope",
    ]
    if LIVE:
        args.append("--enable-live-update")
    if LANE in ("warm", "both"):
        args += ["--weight-cache-mode", "daemon", "--weight-cache-transport", "vmm_fd"]
    else:
        args += ["--weight-cache-mode", "off"]
    return args


class Service:
    def __init__(self):
        self.proc = None
        self.seq = 0
        self.s = requests.Session()
        self.s.trust_env = False
        self.s.headers.update({"Authorization": "Bearer " + SECRET})
        self.args = flags()
        self.env = {}
        self.token = None
        self.work = None

    def post(self, path, body=None, *, timeout=240):
        r = self.s.post(self.url + path, json=body, timeout=timeout)
        need(r.ok, (r.status_code, r.text[:320]))
        return r.json()

    def status(self):
        x = self.post("/live_update", dict(phase="status"), timeout=20)
        need(x.get("success") and x["status"]["ready"], "service not ready")
        return x["tree_digest"]

    def boot(self):
        need(self.proc is None, "active service")
        self.seq += 1
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.log = ROOT / f"server-{self.seq}.log"
        self.offset = 0
        self.work = None
        self.token = None
        launch = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            *self.args,
            "--port",
            str(port),
        ]
        env = dict(os.environ)
        env.update(self.env)
        emit("boot", seq=self.seq, args=self.args, env=self.env)
        with self.log.open("wb") as f:
            self.proc = subprocess.Popen(
                launch + ["--admin-api-key", SECRET],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        end = CLOCK() + 400
        next_progress = CLOCK() + 45
        while CLOCK() < end:
            if CLOCK() >= next_progress:
                lines = self.log.read_text(errors="replace").splitlines()
                suitable = [
                    x[-195:]
                    for x in lines
                    if x.strip()
                    and "server_args=" not in x
                    and "key=" not in x
                    and "token=" not in x
                ]
                emit("progress", seq=self.seq, lines=suitable[-3:])
                next_progress = CLOCK() + 45
            need(self.proc.poll() is None, ("early server exit", self.proc.returncode))
            if b"server is fired up" in self.log.read_bytes():
                try:
                    if self.s.get(self.url + "/health", timeout=8).ok:
                        if LIVE:
                            status = self.post(
                                "/live_update", dict(phase="status"), timeout=20
                            )
                            need(
                                status.get("success")
                                and status.get("status", {}).get("ready"),
                                str(status)[:680],
                            )
                            self.token = status["tree_digest"]
                            copies = [
                                p.parent
                                for p in Path(os.environ["TMPDIR"]).glob(
                                    "sglang-live-*/.owner"
                                )
                                if p.read_text() == str(self.proc.pid)
                            ]
                            need(len(copies) == 1, ("active working copy", copies))
                            self.work = copies[0]
                        break
                except requests.RequestException:
                    pass
            time.sleep(0.4)
        else:
            raise TimeoutError("engine startup")
        return self.token

    def stop(self):
        if self.proc is None:
            return
        proc = self.proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(50)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(15)
        emit("exit", pid=proc.pid, rc=proc.returncode)
        self.proc = None

    def flush(self):
        r = self.s.post(self.url + "/flush_cache?timeout=15", timeout=30)
        need(r.ok, ("flush", r.status_code, r.text[:100]))

    def transact(self, phase, files=None, **kw):
        payload = dict(phase=phase, base_digest=self.token, deadline_s=DEADLINE, **kw)
        if files is not None:
            payload["files"] = files
        t = CLOCK()
        r = self.s.post(self.url + "/live_update", json=payload, timeout=DEADLINE + 75)
        elapsed = stamp(t)
        data = r.json()
        result = {
            k: data.get(k)
            for k in [
                "success",
                "tx_id",
                "tree_digest",
                "level",
                "graph_action",
                "seconds",
                "error_code",
                "reload_weights",
            ]
        }
        result.update(
            http=r.status_code,
            phase=phase,
            base=self.token,
            wall=elapsed,
            codes=sorted({i["code"] for i in data.get("diagnostics", [])}),
            message=str(data.get("message") or "")[:200],
        )
        result["why"] = str(data.get("diagnostics", [])[:2])[:400]
        if data.get("success") and phase in ("commit", "rollback", "restart"):
            need(r.status_code == 200, "success without HTTP OK")
            self.token = data["tree_digest"]
        emit("tx", **result)
        return result

    def evidence(self, files):
        root = self.work / "sglang" if self.work else PKG
        captured = read(root, files)
        ranks = {}
        compiled = []
        if LIVE:
            need(self.status() == self.token, "digest mismatch")
            for path in (self.work / "records").glob("record*.json"):
                x = json.loads(path.read_bytes())
                if psutil.pid_exists(x["pid"]):
                    role = x["role"]
                    ranks.setdefault(role, []).append(x["pid"])
                    if role == "rank":
                        compiled.append(
                            [
                                k
                                for k in x.get("functions", {})
                                if any(
                                    t in k
                                    for t in (
                                        "table_qk_norm_rope_",
                                        "Sampler.forward",
                                        "argmax_jit.py::argmax",
                                    )
                                )
                            ]
                        )
        else:
            for p in psutil.Process(self.proc.pid).children(recursive=True):
                try:
                    ranks.setdefault(p.name().split("::")[0][:35], []).append(p.pid)
                except psutil.NoSuchProcess:
                    pass
        for v in ranks.values():
            v.sort()
        return dict(
            http_pid=self.proc.pid,
            procs=ranks,
            source=digest(captured),
            expected=digest(files),
            bad_files=[p for p in files if files[p] != captured[p]],
            digest=self.token,
            path_evidence=compiled,
        )

    def diagnose(self):
        if hasattr(self, "log") and self.log.exists():
            rows = [
                s[-310:]
                for s in self.log.read_text(errors="replace").splitlines()
                if "server_args=" not in s and s.strip()
            ]
            focus = [s for s in rows if "Error" in s or "Exception" in s or "OOM" in s]
            emit("server_tail", errors=focus[-10:], tail=rows[-32:])

    def __enter__(self):
        return self

    def __exit__(self, typ, val, tb):
        if typ:
            self.diagnose()
        self.stop()
        self.s.close()
