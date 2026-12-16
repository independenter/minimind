# -*- coding: utf-8 -*-
"""AI 客户端：管理 worker 子进程（taskset 单核）+ JSON 行协议。

- worker 启动参数：taskset -c <核> python -m chsm_ai.worker
- 进程内 torch.set_num_threads(1) 由 worker 自身保证
- 崩溃/超时自动降级：ask 返回 None，调用方走菜单兜底
"""
import json
import os
import subprocess
import sys
import threading


class AiClient(object):
    def __init__(self, installer_root=None, cpu=None, weights=None, env=None,
                 start_timeout=120):
        self.installer_root = installer_root or os.environ.get("CHSM_INSTALLER_ROOT")
        self.cpu = cpu  # None = 最后一个在线核
        self.weights = weights or os.environ.get("CHSM_AI_WEIGHTS")
        self.env = env
        self.start_timeout = start_timeout
        self.proc = None
        self._lock = threading.Lock()
        self._req_seq = 0

    # ---- 进程管理 ----

    def _cpu_arg(self):
        if self.cpu is not None:
            return ["taskset", "-c", str(self.cpu)]
        # 最后一个在线核（/sys/devices/system/cpu/online 形如 "0-47"）
        try:
            with open("/sys/devices/system/cpu/online", "r") as f:
                spec = f.read().strip()
            last = spec.split(",")[-1].split("-")[-1]
            return ["taskset", "-c", last]
        except OSError:
            return []

    def _worker_cmd(self):
        base = self._cpu_arg()
        return base + [sys.executable, "-m", "chsm_ai.worker"]

    def start(self):
        if self.proc is not None and self.proc.poll() is None:
            return True
        env = dict(self.env or os.environ)
        # PYTHONPATH 追加而不是 setdefault：现场环境常已占用该变量（如 conda），
        # setdefault 会导致 worker 找不到 chsm_ai 模块而秒退
        pp = env.get("PYTHONPATH", "")
        if self.installer_root and self.installer_root not in pp.split(os.pathsep):
            env["PYTHONPATH"] = self.installer_root + (os.pathsep + pp if pp else "")
        if self.weights:
            env["CHSM_AI_WEIGHTS"] = self.weights
        self.proc = subprocess.Popen(
            self._worker_cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env=env)
        return True

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = None

    # ---- 请求 ----

    def ask(self, text, state_summary="", timeout=30):
        """返回 NLU 结果 dict，失败返回 None（调用方走菜单）。"""
        with self._lock:
            if not self.start():
                return None
            self._req_seq += 1
            req = {"id": self._req_seq, "text": text, "state": state_summary}
            try:
                self.proc.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except (OSError, ValueError):
                self.stop()
                return None
            line = self._readline_with_timeout(timeout)
            if not line:
                self.stop()
                return None
            try:
                resp = json.loads(line)
            except ValueError:
                return None
            return resp.get("result")

    def _readline_with_timeout(self, timeout):
        if os.name == "nt":
            # Windows 管道不支持 select：开发环境阻塞读（worker 响应快）
            return self.proc.stdout.readline().decode("utf-8").strip()
        import selectors
        sel = selectors.DefaultSelector()
        sel.register(self.proc.stdout, selectors.EVENT_READ)
        try:
            ready = sel.select(timeout)
            if not ready:
                return None
            return self.proc.stdout.readline().decode("utf-8").strip()
        finally:
            sel.close()

    # 上下文管理器
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False
