# -*- coding: utf-8 -*-
"""AI worker：stdin JSON 行 → 模型 → 校验 → stdout JSON 行。

启动方式（设备端，单核）：
    taskset -c <核> python -m chsm_ai.worker --weights <pth>
协议：
    请求 {"id": int, "text": str, "state": str}
    响应 {"id": int, "result": {"type": "act"|"kb"|"invalid", ...}}
    text=quit 时响应后退出。
"""
import json
import os
import sys

from chsm_ai import protocol
from chsm_ai import nlu as nlu_mod


def _kb_ids():
    try:
        import yaml
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "kb", "topics.yaml")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {t["id"] for t in data.get("topics", [])}
    except Exception:  # noqa: BLE001
        return None


def handle_request(req, holder, kb_ids=None):
    """处理单条请求，返回响应 dict。holder 只需提供 generate(text, state)。"""
    req_id = req.get("id")
    text = req.get("text", "")
    state_summary = req.get("state", "")
    if str(text).strip().lower() in ("quit", "exit"):
        return {"id": req_id, "quit": True, "result": protocol.invalid_result("bye")}

    raw = holder.generate(text, state_summary)
    obj = protocol.extract_json(raw)
    if obj is None:
        result = protocol.invalid_result("模型输出无法解析为 JSON")
    else:
        ok, reason = nlu_mod.validate(obj, kb_ids=kb_ids)
        result = obj if ok else protocol.invalid_result(reason or "校验未通过")
    return protocol.make_response(req_id, result)


def main(stdin=None, stdout=None, holder=None):
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    kb_ids = _kb_ids()

    if holder is None:
        if os.environ.get("CHSM_AI_FAKE") == "1":
            class _Fake(object):
                def generate(self, text, state_summary=""):
                    # 内置桩：演示协议用的最小映射，生产由真实权重替代
                    lowered = text.lower()
                    if "状态" in text or "status" in lowered:
                        return '{"type":"act","name":"status","args":{}}'
                    if "升级" in text:
                        return '{"type":"act","name":"upgrade.plan","args":{"layer":"product"}}'
                    return "not-json"
            holder = _Fake()
        else:
            from chsm_ai.model_holder import ModelHolder
            holder = ModelHolder(
                weights_path=os.environ.get("CHSM_AI_WEIGHTS"),
                device=os.environ.get("CHSM_AI_DEVICE", "cpu"),
                threads=int(os.environ.get("CHSM_AI_THREADS", "1") or 0))
            if not holder.load():
                sys.stderr.write("[worker] model load failed: %s\n" % holder.error)
                sys.stdout.flush()
                return 2

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            resp = protocol.make_response(None, protocol.invalid_result("请求不是合法 JSON"))
        else:
            resp = handle_request(req, holder, kb_ids=kb_ids)
        stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        stdout.flush()
        if resp.get("quit"):
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
