# -*- coding: utf-8 -*-
"""提示词构造：与微调数据的 system 提示保持一致。

训练侧（dataset/gen.py）与推理侧共用 SYSTEM_PROMPT_TEMPLATE，
保证模板分布一致。
"""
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


def build_prompt(text, state_summary, tokenizer=None, actions_text=None):
    """构造生成输入。有 tokenizer 时走 chat template；无则返回裸对话文本。"""
    messages = [
        {"role": "system", "content": build_system_prompt(state_summary, actions_text)},
        {"role": "user", "content": text},
    ]
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, open_thinking=False)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        return {"input_ids": ids, "text": rendered}
    rendered = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % (
        build_system_prompt(state_summary, actions_text), text)
    return {"input_ids": None, "text": rendered}
