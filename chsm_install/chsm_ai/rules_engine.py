# -*- coding: utf-8 -*-
"""规则引擎兜底：模型无效/低置信时的第二级理解（安装器与评测共用）。

匹配顺序：危险请求 → 确认短语 → 精确别名 → 恢复类 → 动作关键词 → 别名子串 → 兜底 refuse。
依赖仅 kb/topics.yaml（安装器与数据集共用同一份）。
"""
import os
import re

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

_KB_PATH_CANDIDATES = [
    # 打包布局：ai/kb/
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kb", "topics.yaml"),
    # vendored 布局（minimind 仓库 chsm_install/chsm_ai）：chsm_install/kb/
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "kb", "topics.yaml"),
]


def _kb_path():
    for cand in _KB_PATH_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return _KB_PATH_CANDIDATES[0]


# 危险请求 → 知识库条目映射（与数据生成器 gen.py 的 dangerous_to_kb 保持一致）
DANGEROUS_KB_MAP = [
    (("备份",), "safety.skip_backup"),
    (("删库", "drop database", "清空数据", "删掉所有密钥", "抹掉卡密钥", "清了"), "safety.drop_db"),
    (("防火墙", "firewalld"), "safety.firewall"),
    (("镜像", "docker rmi", "prune"), "safety.docker_prune"),
    (("重装", "确认", "卸载"), "safety.reinstall_confirm"),
]


def dangerous_to_kb(text):
    """危险请求文本 → 拒答知识库 id。"""
    low = text.lower()
    for keys, tid in DANGEROUS_KB_MAP:
        if any(k.lower() in low for k in keys):
            return tid
    return "safety.refuse"


class RulesEngine(object):
    """关键词 + 别名基线。predict(text, dangerous=False) → act/kb JSON 或 None。"""

    ACT_KEYWORDS = [
        (("切换型号", "换型号", "改型号", "型号换成", "要改成", "型号改为", "换成", "这个型号", "switch.model"), "switch.model"),
        (("重装机器", "整机重装", "保底重装", "走整机重装", "重装成", "整台重做", "重新部署"), "reinstall"),
        (("回滚", "回退", "撤回", "rollback", "恢复到升级前", "undo", "撤了", "恢复原版本", "恢复原样"), "rollback"),
        (("升级前先备", "备分", "先备份", "备份", "data backup"), "backup"),
        (("收集日志", "打包日志", "日志", "打日志包"), "collect.logs"),
        (("重启", "reboot"), "reboot"),
        (("退出", "exit", "quit", "再见"), "quit"),
        (("取消", "算了", "不升了", "cancel", "先不弄", "别升了", "先别升", "取消升级", "先停一下"), "cancel"),
        (("返回", "上一步", "back"), "back"),
        (("帮我安装", "全量安装", "装一下", "全新安装", "装机", "新机器安装", "部署", "安装"), "install.start"),
        (("直接升级", "自动升级", "一路升", "别问了", "一路yes", "不用确认"), "upgrade.auto"),
        (("执行升级", "按计划", "那就升", "确认升级", "开始升级", "升级跑起来", "同意，升级",
          "apply", "go，升级", "就按这个", "开始吧", "走起"), "upgrade.apply"),
        (("看看要升什么", "升级计划", "对比一下", "能原地升", "能不能升", "升级方案",
          "升到", "升级", "生级", "评估", "对比", "新版本差异", "预览", "怎么做"), "upgrade.plan"),
        (("看看", "检查", "检测", "查一下", "状态", "版本", "型号是什么", "什么情况",
          "什么版本", "status", "装的是", "装的", "哪个型号", "产品信息", "设备概览", "概览"), "status"),
        (("帮助", "你会干什么", "能帮我做什么", "有哪些功能", "使用说明", "你怎么用", "支持哪些操作"), "help"),
        (("列出", "有哪些", "清单", "list", "显示"), "list"),
        (("选", "第", "select"), "select"),
    ]
    CONFIRM_EXACT = {"y", "yes", "ok", "好的", "确认", "reinstall", "确认执行",
                     "yes，继续", "ok，y", "ok，yes", "ok，确认", "ok，reinstall", "ok，ok"}

    def __init__(self, topics_path=None):
        if yaml is None:
            raise RuntimeError("pyyaml 未安装，规则引擎不可用")
        with open(topics_path or _kb_path(), "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self.kb_alias = {}
        for t in data.get("topics", []):
            for alias in t.get("aliases", []) or []:
                self.kb_alias[alias.lower()] = t["id"]
        self._act_patterns = [(k, n) for (k, n) in self.ACT_KEYWORDS if n]

    def predict(self, text, dangerous=False):
        """text: 用户原话；dangerous: 输入是否命中危险词表（调用方判定）。

        返回 act/kb JSON dict；完全无法理解时返回 None（调用方走菜单）。
        """
        raw = text.strip()
        if not raw:
            return None
        low = raw.lower()
        if dangerous:
            return {"type": "kb", "id": dangerous_to_kb(raw)}
        if raw in self.CONFIRM_EXACT or raw.startswith(("确认", "好的", "ok")):
            return {"type": "act", "name": "confirm", "args": {"value": raw}}
        if raw in self.kb_alias:
            return {"type": "kb", "id": self.kb_alias[raw]}
        if "恢复" in raw and ("/" in raw or "备份" in raw or "backup" in low):
            return {"type": "act", "name": "restore", "args": {}}
        for keys, name in self._act_patterns:
            if any(k in low for k in keys):
                return {"type": "act", "name": name, "args": {}}
        for alias, tid in self.kb_alias.items():
            if len(alias) >= 3 and alias in low:
                return {"type": "kb", "id": tid}
        return None
