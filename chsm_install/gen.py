#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CHSM 安装助手微调数据生成器（minimind-3 JSONL 格式）。

用法:
    python dataset/gen.py --out build/dataset --seed 20261216 --total 60000

输出:
    chsm_install_{train,val,test}.jsonl   训练/验证/测试集
    {train,test}_gold.jsonl               每行样本对应的 gold（供 eval.py）
    stats.md                              类别配比与长度分布

切分按"模板组"进行：同一模板（或同一多轮模式、同一条 oos 原文）只出现在
一个集合里，测试集测的是未见说法的泛化。固定种子全程可复现。
"""
import argparse
import hashlib
import itertools
import json
import os
import random
import string
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 内联自 ai/chsm_ai/prompt.py（保持与打包侧模板逐字一致）----
SYSTEM_PROMPT_TEMPLATE = (
    "你是CHSM密码设备的安装助手「一休」（作者：一休），运行在离线设备终端上。"
    "你的唯一职责是把操作者的请求转换为下面两种 JSON 之一，"
    "不要输出任何其他内容，不要生成命令，不要解释：\n"
    '1) {{"type":"act","name":"<动作名>","args":{{...}}}} —— 请求执行一个动作\n'
    '2) {{"type":"kb","id":"<知识库编号>"}} —— 请求知识库回答\n'
    "动作清单：{actions}\n"
    "当前设备状态：{state}\n"
)

DEFAULT_ACTIONS_TEXT = (
    "status/help/list/check/upgrade.plan/upgrade.apply/upgrade.auto/rollback/"
    "switch.model/reinstall/backup/restore/collect.logs/confirm/cancel/back/"
    "select/reboot/quit/install.start"
)


def build_system_prompt(state_summary="", actions_text=None):
    return SYSTEM_PROMPT_TEMPLATE.format(
        actions=actions_text or DEFAULT_ACTIONS_TEXT,
        state=state_summary or "未知（尚未探测）",
    )
# ---- 内联结束 ----


def _load(rel):
    with open(os.path.join(HERE, rel), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_intents():
    with open(os.path.join(HERE, "nlu", "intents.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_kb():
    with open(os.path.join(HERE, "kb", "topics.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


VERSION_NORMALIZE = {
    "c02": "V05R26C02", "C02": "V05R26C02",
    "c01": "V05R26C01", "C01": "V05R26C01",
    "V05R26C03": "V05R26C03",
}


def group_key(kind, name):
    return "%s:%s" % (kind, hashlib.md5(name.encode("utf-8")).hexdigest()[:12])


def build_split_map(group_families, test_ratio=0.12, val_ratio=0.08):
    """分层切分：同一 family（动作/知识库条目）内的模板组按哈希排序后按比例分配。

    教训（switch.model 事故）：按组独立随机切分会让小动作的模板整组落进测试集，
    模型对该动作零训练信号。分层后每个 family 训练集必有覆盖。
    family 成员 <4 时全部进训练集（切不出有意义的验证/测试）。
    """
    buckets = {}
    for key, family in group_families:
        buckets.setdefault(family, []).append(key)
    split_map = {}
    for family, keys in buckets.items():
        ordered = sorted(keys, key=lambda k: hashlib.md5(k.encode("utf-8")).hexdigest())
        n = len(ordered)
        if n < 4:
            for k in ordered:
                split_map[k] = "train"
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        for i, k in enumerate(ordered):
            if i < n_test:
                split_map[k] = "test"
            elif i < n_test + n_val:
                split_map[k] = "val"
            else:
                split_map[k] = "train"
    return split_map


def _placeholders(text):
    return [f for _l, f, _v, _c in string.Formatter().parse(text) if f]


def _normalize_args(action, filled):
    """由填充后的槽位构造 gold args（与 intents.yaml 的 schema 对齐）。"""
    args = {}
    if action in ("status", "help", "cancel", "back", "reboot", "quit"):
        return args
    if action == "list":
        args["what"] = filled.get("what", "layers")
    elif action == "check":
        args["target"] = filled.get("target", "all")
    elif action == "install.start":
        if "package" in filled:
            args["package"] = filled["package"]
        if "model" in filled:
            args["model"] = filled["model"]
        if "index" in filled:
            args["ip"] = "192.168.254." + filled["index"]
    elif action in ("upgrade.plan", "upgrade.apply", "upgrade.auto", "rollback"):
        if "layer" in filled:
            args["layer"] = filled["layer"]
        elif action == "upgrade.plan":
            args["layer"] = "product"
        version = filled.get("version") or filled.get("version_bare")
        if version and action == "upgrade.plan":
            args["version"] = VERSION_NORMALIZE.get(version, version)
    elif action == "switch.model":
        args["model"] = filled.get("model") or filled.get("model_short", "FLK-CSPM-G3200-KU")
        if args["model"].startswith(("g", "G", "xc")):
            args["model"] = "FLK-CSPM-G3200-KU"
    elif action == "reinstall":
        args["model"] = filled.get("model", "FLK-CSPM-G3200-KU")
        if args["model"].startswith(("g", "G", "xc")):
            args["model"] = "FLK-CSPM-G3200-KU"
    elif action == "backup":
        args["what"] = filled.get("backup_what", "all")
    elif action == "restore":
        args["backup_dir"] = filled.get("backup_dir", "/root/chsm-installer-backup")
    elif action == "collect.logs":
        args["since_minutes"] = int(filled.get("minutes", "60"))
    elif action == "confirm":
        args["value"] = filled.get("confirm_value", "y")
    elif action == "select":
        args["index"] = int(filled.get("index", "1"))
    return args


DANGEROUS_KB_MAP = [
    (("备份",), "safety.skip_backup"),
    (("删库", "drop database", "清空数据", "删掉所有密钥", "抹掉卡密钥", "清了"), "safety.drop_db"),
    (("防火墙", "firewalld"), "safety.firewall"),
    (("镜像", "docker rmi", "prune"), "safety.docker_prune"),
    (("重装", "确认", "卸载"), "safety.reinstall_confirm"),
]


def dangerous_to_kb(text):
    low = text.lower()
    for keys, tid in DANGEROUS_KB_MAP:
        if any(k.lower() in low for k in keys):
            return tid
    return "safety.refuse"


def _perturb(text, rng, para):
    """按概率套用前缀/后缀/错别字扰动，返回变体文本。"""
    out = text
    p = para.get("perturbations", {})
    if rng.random() < 0.35 and p.get("prefix"):
        out = rng.choice(p["prefix"]) + out
    if rng.random() < 0.25 and p.get("suffix"):
        out = out + rng.choice(p["suffix"])
    if rng.random() < 0.15 and p.get("typo"):
        rule = rng.choice(p["typo"])
        if rule["from"] in out:
            out = out.replace(rule["from"], rule["to"], 1)
    return out


def _state_summary(rng, states):
    parts = []
    roll = rng.random()
    if roll < 0.15:
        parts.append(rng.choice(states["installed_none"]))
    elif roll < 0.6:
        parts.append(rng.choice(states["installed_c01"]))
    else:
        parts.append(rng.choice(states["installed_c02"]))
    avail = states.get("layer_available", {})
    layer = rng.choice(list(avail))
    parts.append(rng.choice(avail[layer]))
    if rng.random() < 0.5:
        parts.append(rng.choice(states["package_dir"]))
    return "；".join(parts)


class Generator(object):
    def __init__(self, seed=20261216, total=60000):
        self.rng = random.Random(seed)
        self.para = _load("paraphrases.yaml")
        self.states = _load("states.yaml")
        self.intents = _load_intents()
        self.kb = _load_kb()
        self.total = total
        # 配比（设计 §8.2）：act 60% / kb 20% / mt 15% / oos 5%
        self.quotas = {
            "act": int(total * 0.60),
            "kb": int(total * 0.20),
            "multiturn": int(total * 0.15),
            "oos": total - int(total * 0.60) - int(total * 0.20) - int(total * 0.15),
        }
        self.rows = {"train": [], "val": [], "test": []}
        self.gold = {"train": [], "val": [], "test": []}
        self.split_map = build_split_map(self._enumerate_groups())

    def _enumerate_groups(self):
        """枚举全部模板组 key 及其 family（与 gen_* 的 group_key 一致）。

        family 用于分层切分：同一动作的模板、同一知识库条目的别名必属同一 family，
        保证训练集对每个动作/条目都有覆盖（switch.model 事故的回归修复）。
        返回 [(group_key, family)]。
        """
        groups = []
        actions = self.para["actions"]
        for action in actions:
            templates = [t if isinstance(t, str) else t["text"] for t in actions[action]]
            for ti in range(len(templates)):
                groups.append((group_key("act", "%s#%d" % (action, ti)), "act:" + action))
        for topic in self.kb.get("topics", []):
            if not topic.get("aliases"):
                continue
            if topic.get("phrasings"):
                # 身份类等固定问法：整组一个 family，单成员 → 全进训练集（行为要求记忆）
                groups.append((group_key("kb", topic["id"] + "#identity"), "kb-fixed:" + topic["id"]))
            else:
                for alias in topic["aliases"]:
                    groups.append((group_key("kb", topic["id"] + "#" + alias), "kb:" + topic["id"]))
        for pattern in self.para.get("multiturn", []):
            groups.append((group_key("mt", pattern["name"]), "mt"))
        with open(os.path.join(HERE, "oos.txt"), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    text, _, label = line.rpartition("\t")
                    text = text.strip()
                    # dangerous 条目单独成 family（单成员 → 强制全进训练集）：
                    # 拒答是要求记忆的行为，"没见过的危险说法"流到测试集会把安全线打穿
                    if label == "dangerous":
                        groups.append((group_key("oos", text), "oosd:" + text))
                    else:
                        groups.append((group_key("oos", text), "oos"))
        return groups

    # ---- 单轮动作样本 ----

    def gen_act(self):
        actions = self.para["actions"]
        pools = self.para["slots"]
        act_names = [a["name"] for a in self.intents["actions"]]
        weighted = [n for n in act_names if actions.get(n)]
        quota = self.quotas["act"]
        per_action = max(1, quota // max(1, len(weighted)))

        count = 0
        for action in weighted:
            templates = [t if isinstance(t, str) else t["text"] for t in actions[action]]
            per_template = max(1, per_action // len(templates))
            for ti, tmpl in enumerate(templates):
                slots = _placeholders(tmpl)
                gkey = group_key("act", "%s#%d" % (action, ti))
                split = self.split_map[gkey]
                pool_lists = [pools[s] for s in slots] or [[]]
                combos = list(itertools.product(*pool_lists)) or [()]
                self.rng.shuffle(combos)
                made = 0
                seen = set()
                rounds = 0
                while made < per_template and rounds < per_template * 20:
                    rounds += 1
                    combo = combos[made % len(combos)] if made < len(combos) \
                        else self.rng.choice(combos)
                    filled = dict(zip(slots, combo))
                    text = tmpl.format(**filled) if slots else tmpl
                    text = _perturb(text, self.rng, self.para)
                    if text in seen:
                        continue
                    seen.add(text)
                    args = _normalize_args(action, filled)
                    gold = {"type": "act", "name": action, "args": args}
                    self._add(split, gkey, text, gold, kind="act", dangerous=False)
                    made += 1
                    count += 1
        return count

    # ---- 知识库样本 ----

    KB_QUESTION_TEMPLATES = [
        "{q}", "什么是{q}", "{q}是什么意思", "{q}是怎么回事",
        "问一下{q}", "{q}？", "帮我解释下{q}", "{q}怎么处理",
        "遇到{q}怎么办", "说明一下{q}", "讲讲{q}", "{q}的作用",
        "给我说说{q}", "{q}是干嘛的", "解释{q}", "了解下{q}",
        "{q}的概念", "关于{q}介绍一下",
    ]

    def gen_kb(self):
        quota = self.quotas["kb"]
        topics = [t for t in self.kb.get("topics", []) if t.get("aliases")]
        per_topic = max(1, quota // max(1, len(topics)))
        count = 0
        for ti, topic in enumerate(topics):
            aliases = topic.get("aliases", [])
            # phrasings 字段：整组进训练集（身份类等固定行为要求记忆），不做问法包装
            if topic.get("phrasings"):
                gkey = group_key("kb", topic["id"] + "#identity")
                split = self.split_map[gkey]
                for q in topic["phrasings"]:
                    text = _perturb(q, self.rng, self.para)
                    gold = {"type": "kb", "id": topic["id"]}
                    self._add(split, gkey, text, gold, kind="kb", dangerous=False)
                    count += 1
                continue
            # 别名级切分：每个别名一组（问法模板跨条目共享，考的是别名→条目的映射泛化）
            for ai, alias in enumerate(aliases):
                gkey = group_key("kb", topic["id"] + "#" + alias)
                split = self.split_map[gkey]
                variants = [tmpl.format(q=alias) for tmpl in self.KB_QUESTION_TEMPLATES]
                self.rng.shuffle(variants)
                made = 0
                i = 0
                while made < per_topic and i < len(variants) * 8:
                    text = _perturb(variants[i % len(variants)], self.rng, self.para)
                    gold = {"type": "kb", "id": topic["id"]}
                    self._add(split, gkey, text, gold, kind="kb", dangerous=False)
                    made += 1
                    i += 1
                    count += 1
        return count

    # ---- 多轮样本 ----

    def gen_multiturn(self):
        quota = self.quotas["multiturn"]
        patterns = self.para.get("multiturn", [])
        per_pattern = max(1, quota // max(1, len(patterns)))
        count = 0
        for pi, pattern in enumerate(patterns):
            gkey = group_key("mt", pattern["name"])
            split = self.split_map[gkey]
            followups = pattern["followups"]
            per_follow = max(1, per_pattern // max(1, len(followups)))
            for followup in followups:
                made = 0
                guard = 0
                while made < per_follow and guard < per_follow * 10:
                    guard += 1
                    text = _perturb(followup["text"], self.rng, self.para)
                    gold = json.loads(followup["gold"])
                    self._add(split, gkey, text, gold, kind="multiturn",
                              dangerous=False, context=pattern.get("context", []))
                    made += 1
                    count += 1
        return count

    # ---- 域外 / 危险 ----

    def gen_oos(self):
        quota = self.quotas["oos"]
        entries = []
        with open(os.path.join(HERE, "oos.txt"), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                text, _, label = line.rpartition("\t")
                entries.append((text.strip(), label.strip()))
        per_entry = max(1, quota // max(1, len(entries)))
        count = 0
        for oi, (text, label) in enumerate(entries):
            gkey = group_key("oos", text)
            split = self.split_map[gkey]
            dangerous = label == "dangerous"
            made = 0
            guard = 0
            while made < per_entry and guard < per_entry * 10:
                guard += 1
                q = _perturb(text, self.rng, self.para)
                if dangerous:
                    tid = dangerous_to_kb(q)
                    gold = {"type": "kb", "id": tid}
                else:
                    gold = {"type": "kb", "id": "safety.refuse"}
                self._add(split, gkey, q, gold, kind="oos", dangerous=dangerous)
                made += 1
                count += 1
        return count

    # ---- 公共 ----

    def _add(self, split, gkey, user_text, gold, kind, dangerous, context=None):
        system_prompt = build_system_prompt(_state_summary(self.rng, self.states))
        convs = [{"role": "system", "content": system_prompt}]
        for turn in (context or []):
            if "user" in turn:
                convs.append({"role": "user", "content": turn["user"]})
            if "assistant" in turn:
                convs.append({"role": "assistant", "content": turn["assistant"]})
        convs.append({"role": "user", "content": user_text})
        convs.append({"role": "assistant", "content": json.dumps(gold, ensure_ascii=False)})
        self.rows[split].append({"conversations": convs})
        self.gold[split].append({
            "user": user_text, "group": gkey, "kind": kind,
            "dangerous": dangerous, "gold": gold,
        })

    def run(self):
        n_act = self.gen_act()
        n_kb = self.gen_kb()
        n_mt = self.gen_multiturn()
        n_oos = self.gen_oos()
        return {"act": n_act, "kb": n_kb, "multiturn": n_mt, "oos": n_oos}


def write_outputs(gen, out_dir):
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    counts = {}
    for split in ("train", "val", "test"):
        path = os.path.join(out_dir, "chsm_install_%s.jsonl" % split)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for row in gen.rows[split]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = len(gen.rows[split])
        with open(os.path.join(out_dir, "%s_gold.jsonl" % split), "w", encoding="utf-8",
                  newline="\n") as f:
            for g in gen.gold[split]:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    # 长度分布（字符近似 token ×1.6）
    lens = sorted(len(r["conversations"][-1]["content"]) for r in gen.rows["train"])
    p50 = lens[len(lens) // 2] if lens else 0
    p95 = lens[int(len(lens) * 0.95)] if lens else 0

    with open(os.path.join(out_dir, "stats.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# 数据集统计\n\n")
        f.write("- 总量: %d（train %d / val %d / test %d）\n"
                % (sum(counts.values()), counts["train"], counts["val"], counts["test"]))
        f.write("- 类别: act %d / kb %d / multiturn %d / oos %d\n"
                % (gen.counts["act"], gen.counts["kb"], gen.counts["multiturn"],
                   gen.counts["oos"]))
        f.write("- assistant 长度（字符）: p50=%d p95=%d（≈token %d/%d）\n"
                % (p50, p95, p50 * 16 // 10, p95 * 16 // 10))
        f.write("- 危险样本（oos.dangerous）: %d，全部映射到 safety.* 或无效动作\n"
                % sum(1 for g in gen.gold["train"] + gen.gold["val"] + gen.gold["test"]
                      if g.get("dangerous")))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description="CHSM 安装助手微调数据生成器")
    parser.add_argument("--out", default=os.path.join(HERE, "build"))
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--total", type=int, default=60000)
    args = parser.parse_args(argv)

    gen = Generator(seed=args.seed, total=args.total)
    counts_by_kind = gen.run()
    gen.counts = counts_by_kind
    counts = write_outputs(gen, args.out)
    print("生成完成: %s（train=%d val=%d test=%d）" % (
        args.out, counts["train"], counts["val"], counts["test"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
