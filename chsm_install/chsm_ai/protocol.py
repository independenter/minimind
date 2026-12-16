# -*- coding: utf-8 -*-
"""worker 请求/响应协议与模型输出解析。"""

REQUEST_KEYS = {"id", "text", "state"}
RESPONSE_KEYS = {"id", "result"}


def extract_json(text):
    """从模型自由输出中提取第一个 JSON 对象；失败返回 None。"""
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                import json
                try:
                    return json.loads(text[start:i + 1])
                except ValueError:
                    return None
    return None


def make_request(req_id, text, state_summary=""):
    return {"id": req_id, "text": text, "state": state_summary}


def make_response(req_id, result):
    return {"id": req_id, "result": result}


def invalid_result(reason):
    return {"type": "invalid", "reason": reason}
