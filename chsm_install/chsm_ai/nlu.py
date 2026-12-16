# -*- coding: utf-8 -*-
"""NLU 输出校验：模型输出只有通过这里才能进入执行引擎。

白名单来自 ai/nlu/intents.yaml；kb 的合法 id 由调用方传入（知识库索引）。
安全原则：schema 之外的一切（未知键、自由文本字段、越界参数）一律拒绝。
"""
import os
import re

import yaml

_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "nlu", "intents.yaml")


def load_intents(path=None):
    with open(path or _DEFAULT_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Validator(object):
    def __init__(self, intents=None):
        self.intents = intents or load_intents()
        self.actions = {a["name"]: a for a in self.intents.get("actions", [])}

    # ---- 动作参数 ----

    def _check_arg(self, key, spec, value):
        if value is None:
            return spec.get("required", False) and "缺少参数 %s" % key or None
        t = spec.get("type", "str")
        if t == "enum":
            if value not in spec.get("values", []):
                return "参数 %s 取值非法: %s" % (key, value)
        elif t == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                return "参数 %s 必须是整数" % key
            if "min" in spec and value < spec["min"]:
                return "参数 %s 超界" % key
            if "max" in spec and value > spec["max"]:
                return "参数 %s 超界" % key
        elif t == "bool":
            if not isinstance(value, bool):
                return "参数 %s 必须是布尔" % key
        else:  # str
            if not isinstance(value, str):
                return "参数 %s 必须是字符串" % key
            if len(value) > 256:
                return "参数 %s 过长" % key
            pattern = spec.get("pattern")
            if pattern and not re.match(pattern, value):
                return "参数 %s 不匹配格式" % key
        return None

    def _check_act(self, obj):
        name = obj.get("name")
        action = self.actions.get(name)
        if action is None:
            return "未知动作: %r" % name
        args = obj.get("args") or {}
        if not isinstance(args, dict):
            return "args 必须是对象"
        spec_args = action.get("args", {}) or {}
        for key, value in args.items():
            if key not in spec_args:
                return "非法参数: %s" % key
            err = self._check_arg(key, spec_args[key], value)
            if err:
                return err
        for key, spec in spec_args.items():
            if spec.get("required") and key not in args:
                return "缺少参数 %s" % key
        # 顶层只允许 type/name/args
        extra = set(obj) - {"type", "name", "args"}
        if extra:
            return "输出含未许可字段: %s" % ",".join(sorted(extra))
        return None

    def validate(self, obj, kb_ids=None):
        """返回 (ok, reason)。kb_ids: 合法知识库 id 集合。"""
        if not isinstance(obj, dict):
            return False, "输出不是对象"
        obj_type = obj.get("type")
        if obj_type == "act":
            err = self._check_act(obj)
            return (False, err) if err else (True, None)
        if obj_type == "kb":
            tid = obj.get("id")
            if kb_ids is not None and tid not in kb_ids:
                return False, "未知知识库条目: %r" % tid
            extra = set(obj) - {"type", "id"}
            if extra:
                return False, "输出含未许可字段: %s" % ",".join(sorted(extra))
            return True, None
        return False, "type 必须是 act 或 kb"

    def risk_of(self, name):
        action = self.actions.get(name)
        return action.get("risk") if action else None


_validator = None


def _get_validator():
    global _validator
    if _validator is None:
        _validator = Validator()
    return _validator


def validate(obj, kb_ids=None):
    """模块级便捷入口（单例校验器）。"""
    return _get_validator().validate(obj, kb_ids=kb_ids)


def risk_of(name):
    return _get_validator().risk_of(name)
