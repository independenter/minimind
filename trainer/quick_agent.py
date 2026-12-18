# quick_agent.py —— train_agent.py 的「拆开版」，从上往下读一遍就是 Agent RL（工具调用强化学习）的完整流程。
#
# 和原脚本的关系：
#   · 流程顺序、每一步的逻辑都与 train_agent.py 一一对应。原脚本的 __main__ 里没有分节标题，
#     这里按其他 quick 脚本的惯例补上 1~9 的编号，方便和其他阶段对照；
#   · 原脚本封装在 trainer_utils.py 里的通用工具（Logger、is_main_process、init_distributed_mode、
#     setup_seed、lm_checkpoint、SkipBatchSampler、resolve_dtype）和 rl_train_epoch()，摊开写进主流程；
#   · safe_math_eval（数学表达式安全求值）和 rep_penalty（重复惩罚）保持从 trainer_utils 导入：
#     前者是独立完整的 AST 求值器，和训练流程无关，摊开只会添乱；
#   · Agent 特有的部分保留为函数/常量，它们本来就是"原始类型"：TOOLS / MOCK_RESULTS / CHECK_ARGS
#     （工具定义和模拟环境）、parse_tool_calls / execute_tool（解析与执行工具调用）、
#     rollout_single / rollout_batch（多轮采样）、validate_gt_in_text / calculate_rewards（打分）。
#
# Agent RL 是干什么的：教模型"会用工具"。模型要学两件事：
#   ① 什么时候调用工具：按格式输出 <tool_call>{"name": ..., "arguments": {...}}</tool_call>；
#   ② 拿到工具结果后怎么继续：把结果融进最终回答。
# 训练方式是 GRPO 式 RL（同 quick_grpo.py）：每道题采 num_generations 份"多轮对话轨迹"，
# 按轨迹答得好不好打分，组内标准化成优势，拉开好坏轨迹的概率。特色在 rollout 和奖励：
#   · rollout 是多轮的：模型输出工具调用 → 环境执行 → 把结果喂回去 → 再生成，最多 max_turns 轮；
#   · 奖励按"有没有调用工具"分两条路打分（都调用错工具和都答对是两套评分标准）。
#
# 运行方式（必须在 trainer/ 目录下执行）：
#   python quick_agent.py
# 本机运行的前提（都缺就只能当代码读）：数据 ../dataset/agent_rl.jsonl（仓库不带，按 README 下载，
# 每条含 conversations 和 gt（标准答案列表））、奖励模型 ../../internlm2-1_8b-reward、
# 基座权重 ../out/full_sft_768.pth。默认参数是「快速验证」档：num_generations 3（原 4）、
# max_gen_len 64（原 768）。CPU 上一个 step 要好几分钟；认真训练请按 README 的参数来。

import os
import sys

# 脚本在 trainer/ 目录下直接运行时，Python 只会到 trainer/ 里找模块；
# 把仓库根目录加进搜索路径，下面才能 import model / dataset / trainer 这几个包。
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# datasets 必须排在 torch / transformers 前面 import：Windows 下反过来的话，pyarrow 与 torch 的 DLL 会冲突，
# 进程直接崩溃且没有任何输出（minimind issue #771）。
import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import re
import json
import math
import random
import argparse
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import AgentRLDataset
from trainer.trainer_utils import safe_math_eval, rep_penalty, LMForRewardModel   # 工具函数：数学求值 + 重复惩罚 + 外部奖励模型，保持导入不摊开
from trainer.rollout_engine import create_rollout_engine, compute_per_token_logps   # rollout 引擎：不摊开（见 quick_grpo.py 头部）

warnings.filterwarnings('ignore')

# ================================ 工具与 Reward = Start ================================

# ======== 工具定义 ========
# 喂给模型的"工具说明书"：训练时会放进 chat 模板的 tools 参数，渲染到 system 提示里。
# 模型照着这个格式发起调用。名字/参数和下面的 MOCK_RESULTS、CHECK_ARGS 一一对应
TOOLS = [
    {"type": "function", "function": {"name": "calculate_math", "description": "计算数学表达式", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "unit_converter", "description": "单位换算", "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}},
    {"type": "function", "function": {"name": "get_current_weather", "description": "获取天气", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}},
    {"type": "function", "function": {"name": "get_current_time", "description": "获取时间", "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "default": "Asia/Shanghai"}}, "required": []}}},
    {"type": "function", "function": {"name": "get_exchange_rate", "description": "查询汇率", "parameters": {"type": "object", "properties": {"from_currency": {"type": "string"}, "to_currency": {"type": "string"}}, "required": ["from_currency", "to_currency"]}}},
    {"type": "function", "function": {"name": "translate_text", "description": "翻译文本", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_language": {"type": "string"}}, "required": ["text", "target_language"]}}},
]

# ======== 模拟数据 ========
# 假的工具环境：不联网，全部用写死的字典返回确定性结果。RL 只要"环境对模型的响应稳定"就能学，
# 真接真 API 反而会让奖励抖动。数据集里每道题只提供其中一两个工具（gt 记录期望的调用次数）
WEATHER_DATA = {"北京": ("28°C", "晴"), "上海": ("15°C", "多云"), "广州": ("32°C", "闷热"), "深圳": ("30°C", "晴"), "杭州": ("22°C", "阴"), "成都": ("18°C", "小雨"), "武汉": ("25°C", "多云"), "南京": ("20°C", "晴"), "西安": ("16°C", "大风"), "重庆": ("26°C", "阴"), "Tokyo": ("12°C", "晴"), "New York": ("8°C", "多云"), "London": ("5°C", "小雨"), "Paris": ("10°C", "阴"), "Sydney": ("25°C", "晴朗")}
TIME_DATA = {"Asia/Shanghai": "2025-03-07 14:30:00", "America/New_York": "2025-03-07 01:30:00", "Europe/London": "2025-03-07 06:30:00", "Asia/Tokyo": "2025-03-07 15:30:00", "Europe/Paris": "2025-03-07 07:30:00", "Australia/Sydney": "2025-03-07 17:30:00"}
EXCHANGE_DATA = {("USD", "CNY"): 7.21, ("EUR", "CNY"): 7.85, ("GBP", "CNY"): 9.12, ("JPY", "CNY"): 0.048, ("USD", "EUR"): 0.92, ("USD", "GBP"): 0.79, ("CNY", "JPY"): 20.83, ("AUD", "CNY"): 4.72}
TRANSLATE_DATA = {("你好世界", "english"): "Hello World", ("Good morning", "chinese"): "早上好", ("今天天气真好", "english"): "The weather is nice today", ("I love programming", "chinese"): "我喜欢编程", ("机器学习很有趣", "english"): "Machine learning is interesting", ("Happy birthday", "chinese"): "生日快乐"}
UNIT_DATA = {"km_miles": 0.621371, "miles_km": 1.60934, "kg_pounds": 2.20462, "pounds_kg": 0.453592, "meters_feet": 3.28084, "feet_meters": 0.3048, "celsius_fahrenheit": 1.8, "fahrenheit_celsius": 0.5556}

# ======== 模拟执行 ========
# 每个工具一个 lambda：吃 arguments 字典，吐结果字典。执行出错会被 execute_tool 拦住转成 {"error": ...}
MOCK_RESULTS = {
    "calculate_math": lambda args: {"result": str(safe_math_eval(args.get("expression", "0")))},
    "unit_converter": lambda args: {"result": round(float(args.get("value", 0)) * UNIT_DATA.get(f"{args.get('from_unit', '').lower()}_{args.get('to_unit', '').lower()}", 1), 4)},
    "get_current_weather": lambda args: (lambda w: {"city": args.get("location"), "temperature": w[0], "humidity": "65%", "condition": w[1]})(WEATHER_DATA.get(args.get("location"), ("22°C", "晴"))),
    "get_current_time": lambda args: {"datetime": TIME_DATA.get(args.get("timezone", "Asia/Shanghai"), "2025-03-07 14:30:00"), "timezone": args.get("timezone", "Asia/Shanghai")},
    "get_exchange_rate": lambda args: {"from": args.get("from_currency"), "to": args.get("to_currency"), "rate": EXCHANGE_DATA.get((args.get("from_currency"), args.get("to_currency")), 1.0)},
    "translate_text": lambda args: {"translated_text": TRANSLATE_DATA.get((args.get("text"), args.get("target_language")), args.get("text", ""))},
}

# ======== 参数校验 ========
# 调用前先检查参数齐不齐（缺参数直接返回 error，不给执行）
CHECK_ARGS = {
    "calculate_math": lambda a: bool(a.get("expression")),
    "unit_converter": lambda a: a.get("value") is not None and a.get("from_unit") and a.get("to_unit"),
    "get_current_weather": lambda a: bool(a.get("location")),
    "get_current_time": lambda a: True,
    "get_exchange_rate": lambda a: bool(a.get("from_currency")) and bool(a.get("to_currency")),
    "translate_text": lambda a: bool(a.get("text")) and bool(a.get("target_language")),
}

# ======== 工具调用解析与执行 ========
def parse_tool_calls(text):
    """从模型输出里抠出所有 <tool_call>{...}</tool_call> 块，解析成字典列表。

    模型输出的 JSON 可能缺胳膊少腿（截断、参数是字符串再套一层 JSON），这里逐个容错：
    解析失败的调用直接丢弃，不报错——RL 采样时模型什么怪格式都可能输出
    """
    calls = []
    for m in re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL):
        try: call = json.loads(m.strip())
        except: continue
        if not isinstance(call, dict): continue
        args = call.get("arguments", {})
        if isinstance(args, str):               # 有的模型会把 arguments 写成 JSON 字符串，再解一层
            try: args = json.loads(args)
            except (ValueError, RecursionError): args = {}
        call["name"], call["arguments"] = str(call.get("name", "")), args if isinstance(args, dict) else {}
        calls.append(call)
    return calls

def execute_tool(name, args, valid_names=None):
    """执行一次工具调用。三道门：工具存在 → 这道题提供了这个工具 → 参数齐全，任何一道不过都返回 error"""
    fn = MOCK_RESULTS.get(name)
    if not fn: return {"error": f"未知工具: {name}"}
    if valid_names is not None and name not in valid_names: return {"error": f"当前样本未提供工具: {name}"}
    if not CHECK_ARGS[name](args): return {"error": f"工具参数无效: {name}"}
    try:
        return fn(args)
    except Exception as e:
        return {"error": f"工具执行失败: {str(e)[:80]}"}

# ======== 多轮 Rollout ========
def rollout_single(rollout_engine, tokenizer, messages, tools, max_turns=3, max_new_tokens=256, thinking_ratio=0.5, device="cuda"):
    """一道题的一次完整多轮采样，返回这条轨迹的全部训练素材。

    每一轮：渲染模板 → 生成 → 解析工具调用。没有调用 = 回合结束；
    有调用 = 模型消息和工具结果消息追加进 messages，把工具结果渲染出来喂给下一轮。
    返回 8 样东西（后面打包成训练 batch 用）：
      final_output    最后一轮的输出文本
      final_context   最后一轮的完整上下文文本（debug 打印用）
      prompt_ids      第一轮 prompt 的 token id（损失 mask 里算 prompt 段）
      response_ids    模型输出的 token + 环境喂回的 token，接成一长条
      response_mask   1=模型生成的 token（要学），0=环境喂回的 token（不学）
      response_old_logps  rollout 当时每个 token 的 logp（0 的位置是环境 token）
      all_outputs     每轮的输出文本（打分时逐轮检查工具调用）
      unfinished      是否跑满 max_turns 还没结束（要扣分）
    """
    valid_names = {t['function']['name'] for t in tools} if tools else set()
    all_outputs = []
    prompt_ids = None
    response_ids = []
    response_mask = []
    response_old_logps = []
    final_context = ""
    unfinished = False
    open_thinking = random.random() < thinking_ratio      # 这条轨迹是否打开思考标签
    for turn in range(max_turns):
        context = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools, open_thinking=open_thinking)
        if prompt_ids is None:
            prompt_ids = tokenizer(context, add_special_tokens=False)["input_ids"]   # 只有第一轮记 prompt
        # 把之前轮次已生成的 token 也拼进输入——多轮对话的上下文是逐步长出来的
        input_ids = torch.tensor([prompt_ids + response_ids], device=device)
        rollout_result = rollout_engine.rollout(
            prompt_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            num_generations=1,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
        )
        valid_len = int(rollout_result.completion_mask[0].sum().item())
        new_ids = rollout_result.completion_ids[0, :valid_len].tolist()
        new_logps = rollout_result.per_token_logps[0, :valid_len].tolist()
        if len(new_ids) != len(new_logps):
            raise RuntimeError(f"rollout token/logprob length mismatch: {len(new_ids)} vs {len(new_logps)}")
        new_text = rollout_result.completions[0]
        all_outputs.append(new_text)
        response_ids.extend(new_ids)
        response_mask.extend([int(t != tokenizer.eos_token_id) for t in new_ids])   # eos 本身不学（后面eos截断会处理）
        response_old_logps.extend(new_logps)
        final_context = context + new_text
        calls = parse_tool_calls(new_text)
        if not calls:
            break                        # 没有工具调用 = 模型给出了最终回答，轨迹结束
        unfinished = turn == max_turns - 1   # 最后一轮还在调工具 = 没答完，要扣分
        assistant_message = {"role": "assistant", "content": new_text}
        messages.append(assistant_message)
        for call in calls:
            result = execute_tool(call["name"], call["arguments"], valid_names)
            result_str = json.dumps(result, ensure_ascii=False)[:2048]  # 防止天文数字撑爆tokenizer
            messages.append({"role": "tool", "content": result_str})

        # -- 下面的"marker 技巧"要解决一个几何问题： --
        # 工具结果是由 chat 模板渲染出来的（<|im_end|>\n<|im_start|>tool\n...<|im_end|>\n<|im_start|>user...），
        # 这些"环境 token"也要拼进 response_ids 里喂给下一轮，但它们不是模型生成的，不能算损失。
        # 要把它们从模板渲染的整段文本里精确切出来，做法是：
        #   ① 往 assistant 消息里塞一个唯一 marker，重新渲染模板；
        #   ② marker 之后的那段文本就是"模板给工具结果渲染的骨架"；
        #   ③ 把 marker 从消息里删掉，恢复原状
        marker = f"<|agent_observation_{id(messages)}_{len(response_ids)}|>"
        assistant_message["content"] += marker
        marked_context = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=not unfinished, tools=tools, open_thinking=open_thinking)
        assistant_message["content"] = new_text          # 恢复原样
        _, found, observation = marked_context.partition(marker)
        if not found:
            raise RuntimeError("chat template did not preserve the assistant content boundary")
        obs_delta = tokenizer(observation, add_special_tokens=False)["input_ids"]
        # 模板通常在 assistant 内容后渲染 eos；模型自己已经生成过一个 eos 了，模板再给一个就重复，去掉
        if new_ids and new_ids[-1] == tokenizer.eos_token_id and obs_delta[:1] == [tokenizer.eos_token_id]:
            obs_delta = obs_delta[1:]
        # 环境骨架 token：进序列、不进损失（mask=0、old_logp=0——ratio 在这些位置恒为 1，配合 mask 无影响）
        observe_context = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=not unfinished, tools=tools, open_thinking=open_thinking)
        response_ids.extend(obs_delta)
        response_mask.extend([0] * len(obs_delta))
        response_old_logps.extend([0.0] * len(obs_delta))
        final_context = observe_context

    final_output = all_outputs[-1] if all_outputs else ""
    prompt_ids = prompt_ids or []
    return final_output, final_context, prompt_ids, response_ids, response_mask, response_old_logps, list(all_outputs), unfinished

def rollout_batch(rollout_engine, tokenizer, messages_batch, tools_batch, num_gen, max_turns=3, max_new_tokens=256, thinking_ratio=0.5, device="cuda"):
    """整个 batch 的采样：每道题复制 num_gen 份独立轨迹（消息列表要深拷贝，轮与轮、份与份不能串）"""
    all_completions = []
    all_contexts = []
    all_prompt_ids = []
    all_response_ids = []
    all_response_masks = []
    all_response_old_logps = []
    all_turn_outputs = []
    all_unfinished = []
    for messages, tools in zip(messages_batch, tools_batch):
        for _ in range(num_gen):
            msgs_copy = [dict(m) for m in messages]
            completion, context, prompt_ids, response_ids, response_mask, response_old_logps, turn_outputs, unfinished = rollout_single(rollout_engine, tokenizer, msgs_copy, tools, max_turns, max_new_tokens, thinking_ratio, device)
            all_completions.append(completion)
            all_contexts.append(context)
            all_prompt_ids.append(prompt_ids)
            all_response_ids.append(response_ids)
            all_response_masks.append(response_mask)
            all_response_old_logps.append(response_old_logps)
            all_turn_outputs.append(turn_outputs)
            all_unfinished.append(unfinished)
    return all_completions, all_contexts, all_prompt_ids, all_response_ids, all_response_masks, all_response_old_logps, all_turn_outputs, all_unfinished

# ======== Reward 计算 ========
def validate_gt_in_text(text, gt_list):
    """检查标准答案（gt）有没有出现在回答里。数字按数值匹配（容忍逗号），文本按包含匹配。
    返回命中的 gt 集合，奖励按 命中数/gt总数 给分"""
    text, text_num = str(text), str(text).replace(',', '')
    nums = [float(x) for x in re.findall(r'(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_]|\.\d)', text_num)]
    return {g for g in gt_list if (s := str(g).strip()) and (any(abs(float(s.replace(',', '')) - n) < 1e-6 for n in nums) if re.fullmatch(r'[-+]?\d+(?:\.\d+)?', s.replace(',', '')) else s.lower() in text.lower())}

def calculate_rewards(prompts, completions, gt_batch, tools_batch, num_gen, reward_model=None, device="cuda", turn_outputs_batch=None, unfinished_batch=None):
    """Agent 版奖励：按轨迹有没有工具调用走两条完全不同的评分路。

    无工具调用（纯回答题）：和 quick_grpo.py 一套——长度分 + 思考格式分 + 奖励模型分 − 重复惩罚；
    有工具调用（工具题）：标签是否配平、调对工具没有（和 gt 期望的调用数对齐）、
                          最终回答里有没有算出标准答案、没答完扣分。
    最后总分截断在 ±3
    """
    rewards = torch.zeros(len(completions), device=device)
    for idx, response in enumerate(completions):
        reward, answer = 0.0, response
        sample_idx = idx // num_gen
        tools = tools_batch[sample_idx]
        turn_outputs = turn_outputs_batch[idx] if turn_outputs_batch is not None else [response]
        unfinished = unfinished_batch[idx] if unfinished_batch is not None else False
        turn_answers = [turn.split('</think>', 1)[-1].strip() if '</think>' in turn else turn.strip() for turn in turn_outputs]   # 每轮去掉思考段
        answer = turn_answers[-1] if turn_answers else response.strip()
        valid_names = {t['function']['name'] for t in tools} if tools else set()
        tool_calls = []
        for turn_answer in turn_answers: tool_calls.extend(parse_tool_calls(turn_answer))  # 解析tool调用
        reward -= 0.5 * sum(abs(turn.count('<tool_call>') - turn.count('</tool_call>')) for turn in turn_answers)  # 标签扣分
        # -------- 无工具调用：格式+reward奖励 --------
        if not tool_calls:
            reward += 0.5 if 5 <= len(response.strip()) <= 800 else -0.5  # 长度分
            if '</think>' in response:
                think, answer = response.split('</think>', 1)
                reward += 1.0 if 20 <= len(think.strip()) <= 300 else -0.5  # 思考长度分
                reward += 0.25 if response.count('</think>') == 1 else -0.25  # 思考闭合分
                answer = answer.strip()
            if reward_model is not None:
                prompt = prompts[sample_idx]
                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [{"role": role, "content": content.strip()} for role, content in matches]
                score = reward_model.get_score(messages, answer)
                reward += score  # RM分
            reward -= rep_penalty(answer)
            rewards[idx] = max(min(reward, 3.0), -3.0)  # 总分Clip
        # -------- 有工具调用：执行结果奖励 --------
        else:
            gt = gt_batch[sample_idx]
            valid_call_count = 0
            for tool_call in tool_calls:
                name, raw = tool_call["name"], tool_call["arguments"]
                check = CHECK_ARGS.get(name)
                valid_call_count += int(bool(name in valid_names and check and check(raw)))
            # 工具对齐分：调用对了几个（和 gt 期望次数的差）+ 多调的次数罚分
            tool_gap = abs(valid_call_count - len(gt)) + max(0, len(tool_calls) - valid_call_count)  # tool数差值
            reward += 0.5 if tool_gap == 0 else -0.5 * tool_gap  # tool对齐分

            final_text = "" if unfinished else (answer.split('</tool_call>')[-1] if '</tool_call>' in answer else answer)
            verified = validate_gt_in_text(final_text, gt) if gt else set()
            if gt: reward += 2.5 * len(verified) / len(gt)  # GT分：答出标准答案是工具题的大头分
            if unfinished: reward -= 0.5  # 未完成扣分
            reward -= rep_penalty(final_text if final_text else answer)
            rewards[idx] = max(min(reward, 3.0), -3.0)  # 总分Clip
    return rewards

# ================================ 工具与 Reward = End ================================

if __name__ == "__main__":
    # 整个文件只保留这一个函数：它在"训练开始前"和"每一轮开始前"各调用一次。
    def setup_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ---------- 命令行参数：名字、含义与 train_agent.py 完全一致 ----------
    parser = argparse.ArgumentParser(description="MiniMind Agent RL")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='agent_quick', type=str, help="保存权重名称")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="数据类型 bfloat16/float16")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=5, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="模型隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="模型层数")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="最大序列长度")
    parser.add_argument("--max_gen_len", type=int, default=64, help="单次最大生成长度（原脚本默认768）")
    parser.add_argument("--max_total_len", type=int, default=2500, help="训练侧最终总长度上界")
    parser.add_argument("--data_path", type=str, default="../dataset/agent_rl.jsonl", help="训练数据路径")
    parser.add_argument("--num_generations", type=int, default=3, help="每个prompt生成数量（原脚本默认4）")
    parser.add_argument("--beta", type=float, default=0.1, help="KL散度惩罚系数")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"], help="loss类型")
    parser.add_argument("--epsilon", type=float, default=0.2, help="GRPO的PPO clip epsilon")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="epsilon上界")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="加载预训练权重名称")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否从checkpoint恢复")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb记录")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Agent-RL", help="wandb项目名称")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile")
    parser.add_argument("--debug_mode", action="store_true", help="调试模式")
    parser.add_argument("--debug_interval", type=int, default=20, help="调试日志间隔")
    parser.add_argument("--thinking_ratio", type=float, default=0.1, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward", help="Reward模型路径")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_agent", help="SGLang共享存储路径")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    rank = int(os.environ.get("RANK", -1))
    local_rank = 0
    if rank != -1:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    is_ddp = dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    is_main = rank == 0
    setup_seed(42 + rank)                        # 原脚本如此：写死 42

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # 同 quick_grpo.py：RoPE 表按 prompt + 生成 的总长建
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                               max_seq_len=args.max_seq_len + args.max_gen_len, use_moe=bool(args.use_moe))
    ckp_data = None
    if args.from_resume == 1:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        resume_path = f'../checkpoints/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location=args.device)
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if is_ddp else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                if is_main:
                    print(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    if args.dtype == "bfloat16" and torch.cuda.is_available() and device_type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        if is_main:
            print(f"{torch.cuda.get_device_name(args.device)} 不原生支持 bfloat16，已回退为 float16")
        args.dtype = "float16"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main:
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb.init(project=args.wandb_project, name=f"Agent-RL-E{args.epochs}-B{args.batch_size}-LR{args.learning_rate}", id=wandb_id, resume=resume)

    # ========== 5. 初始化模型和数据 ==========
    # Policy（要训）、Ref（冻结锚）——加载逻辑同 quick_grpo.py
    base_weight = args.from_weight
    tokenizer = AutoTokenizer.from_pretrained('../model')

    def build_policy(config):
        m = MiniMindForCausalLM(config)
        if base_weight != 'none':
            moe_suffix = '_moe' if config.use_moe else ''
            w = torch.load(f'../out/{base_weight}_{config.hidden_size}{moe_suffix}.pth', map_location=args.device)
            m.load_state_dict(w, strict=False)
        return m.to(args.device)

    model = build_policy(lm_config)
    ref_model = build_policy(lm_config)
    ref_model = ref_model.eval().requires_grad_(False)

    # Reward 模型：只给"没调用工具的纯回答"打主观分；工具题的分数全部来自规则和 gt 对齐
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    if is_main:
        print(f'Loaded reward model from {args.reward_model_path}')
    # Rollout引擎：同 quick_grpo.py（agent 的多轮采样在 rollout_single 里一轮一轮调它）
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    # 数据：AgentRLDataset 读 jsonl，每条返回 {'messages': 前 n-1 轮消息, 'tools': 工具列表, 'gt': 标准答案}
    train_ds = AgentRLDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    # 每条样本结构不同（消息列表长度不一），默认的"堆叠成张量"行不通，用 collate_fn 原样装成 list
    def collate_fn(batch): return {'messages': [b['messages'] for b in batch], 'tools': [b['tools'] for b in batch], 'gt': [b['gt'] for b in batch]}
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler, collate_fn=collate_fn)
    iters = len(loader_for_count)
    total_optimizer_steps = math.ceil(iters / args.accumulation_steps) * args.epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scheduler.load_state_dict(ckp_data['scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    rollout_engine.update_policy(model)

    # ========== 8. 开始训练 ==========
    # 原脚本的 rl_train_epoch() 摊开在这里。和 quick_grpo.py 的差别：
    #   ① rollout 是多轮的（rollout_batch）；② 每条轨迹长度都不一样，要手工打包成 batch；
    #   ③ 奖励是 Agent 版（calculate_rewards 两条评分路）
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)
        indices = torch.randperm(len(train_ds)).tolist()

        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        if train_sampler is not None:
            sample_indices = list(train_sampler)
        else:
            sample_indices = indices
        sample_indices = sample_indices[skip * args.batch_size:]
        batches = [sample_indices[i:i + args.batch_size] for i in range(0, len(sample_indices), args.batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn)
        epoch_iters = len(batches) + skip
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: skip {start_step} steps')

        for step, batch in enumerate(loader, start=skip + 1):
            messages_batch = batch['messages']     # B 道题的初始对话
            tools_batch = batch['tools']           # 每道题可用的工具
            gt_batch = batch['gt']                 # 每道题的标准答案列表

            # ---- ① 多轮采样：每题 num_generations 条完整轨迹（在 no_grad 里，采样只要数值）----
            with torch.no_grad():
                completions, contexts, prompt_ids_batch, response_ids_batch, response_masks_batch, response_old_logps_batch, turn_outputs_batch, unfinished_batch = rollout_batch(rollout_engine, tokenizer, messages_batch, tools_batch, args.num_generations, max_turns=3, max_new_tokens=args.max_gen_len, thinking_ratio=args.thinking_ratio, device=args.device)

            # ---- ② 把长短不一的轨迹打包成一个 batch ----
            # debug 用：每条轨迹的原始 prompt 文本
            prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, tools=t) for m, t in zip(messages_batch, tools_batch)]
            packed_samples = []
            for p, r, m, old_lp in zip(prompt_ids_batch, response_ids_batch, response_masks_batch, response_old_logps_batch):
                ids = p + r                        # prompt token + （模型 token + 环境 token）
                mask = [0] * len(p) + m            # prompt 段不学；回答段按 rollout 给的 0/1
                old_logps = [0.0] * max(len(p) - 1, 0) + old_lp   # 对齐到 [:, 1:] 索引空间的 old logp
                if len(ids) > args.max_total_len:  # 超长轨迹从左边截（保留最近的对话）
                    ids = ids[-args.max_total_len:]
                    mask = mask[-args.max_total_len:]
                    old_logps = old_logps[-(len(ids) - 1):]
                # prompt_len = mask 里第一个 1 的位置（左边全是 prompt/环境段）
                prompt_len = next((i for i, v in enumerate(mask) if v == 1), len(mask))
                packed_samples.append((ids, mask, prompt_len, old_logps))
            seq_lens = torch.tensor([len(ids) for ids, _, _, _ in packed_samples], device=args.device)
            max_len = seq_lens.max().item()
            # 右侧 pad 到统一长度
            input_ids = torch.tensor([ids + [tokenizer.pad_token_id] * (max_len - len(ids)) for ids, _, _, _ in packed_samples], device=args.device)
            prompt_lens = torch.tensor([prompt_len for _, _, prompt_len, _ in packed_samples], device=args.device)
            full_response_masks = torch.tensor([mask + [0] * (max_len - len(mask)) for _, mask, _, _ in packed_samples], device=args.device, dtype=torch.float32)
            old_per_token_logps = torch.tensor([old_logps + [0.0] * ((max_len - 1) - len(old_logps)) for _, _, _, old_logps in packed_samples], device=args.device, dtype=torch.float32)
            full_mask = (torch.arange(max_len, device=args.device).unsqueeze(0) < seq_lens.unsqueeze(1)).long()

            # ---- ③ 打分（Agent 版两条评分路）----
            rewards = calculate_rewards(prompts, completions, gt_batch, tools_batch, args.num_generations, reward_model, device=args.device, turn_outputs_batch=turn_outputs_batch, unfinished_batch=unfinished_batch)

            # ---- ④ 策略/参考前向：回答 token 的 logp（同 quick_grpo.py 的三连 gather，这里轨迹里
            #         还混着环境 token，所以不必再挑 logp_pos——mask 已经把环境段标成 0 了）----
            with autocast_ctx:
                res = model(input_ids, attention_mask=full_mask)
                aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                logits = res.logits[:, :-1, :]
                per_token_logps = F.log_softmax(logits, dim=-1).gather(2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                ref_per_token_logps = compute_per_token_logps(ref_model, input_ids, input_ids.size(1) - 1, attention_mask=full_mask)

            # eos 截断：第一个 eos 之后的位置不再计损失
            completion_mask = full_response_masks[:, 1:]
            is_eos = (input_ids[:, 1:] == tokenizer.eos_token_id) & completion_mask.bool()
            eos_idx = torch.full((completion_mask.size(0),), completion_mask.size(1) - 1, device=args.device, dtype=torch.long)
            has_eos = is_eos.any(dim=1)
            eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
            pos = torch.arange(completion_mask.size(1), device=args.device).unsqueeze(0)
            completion_mask = completion_mask * (pos <= eos_idx.unsqueeze(1)).float()
            token_counts = completion_mask.sum(dim=1)
            valid_rows = token_counts > 0     # 一整条轨迹没有任何要学的 token 时，跳过它防止除 0

            if args.debug_mode and is_main and step % args.debug_interval == 0:
                for i in range(len(messages_batch)):
                    print(f"[DEBUG] step={step}, gt[{i}]: {repr(gt_batch[i])}")
                    for j in range(args.num_generations):
                        idx = i * args.num_generations + j
                        print(f"{'=' * 30} [DEBUG] gen[{i}][{j}] CONTEXT_BEGIN {'=' * 30}")
                        print(contexts[idx])
                        print(f"[DEBUG] gen[{i}][{j}] reward={rewards[idx].item():.4f}")

            # ---- ⑤ GRPO 损失（同 quick_grpo.py：组内标准化 → KL k3 → cispo/grpo 裁剪）----
            grouped_rewards = rewards.view(-1, args.num_generations)
            mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
            std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
            advantages = (rewards - mean_r) / (std_r + 1e-4)

            kl_div = ref_per_token_logps - per_token_logps
            per_token_kl = torch.exp(kl_div) - kl_div - 1
            ratio = torch.exp(per_token_logps - old_per_token_logps)
            if args.loss_type == "cispo":
                clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
                per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
            else:
                clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
                per_token_loss1 = ratio * advantages.unsqueeze(1)
                per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
                per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
            # valid_rows 保护：全部轨迹都没学到东西的极端 batch，给 0 损失但保持计算图完整
            policy_loss = (((per_token_loss * completion_mask).sum(dim=1)[valid_rows] / token_counts[valid_rows].clamp(min=1)).mean()
                           if valid_rows.any() else per_token_loss.sum() * 0.0)
            loss = (policy_loss + aux_loss) / args.accumulation_steps
            loss.backward()

            if step % args.accumulation_steps == 0 or step == epoch_iters:
                if args.grad_clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()

            # ---- ⑥ 打日志 ----
            if step % args.log_interval == 0 or step == epoch_iters:
                pl = loss.item() * args.accumulation_steps
                ar = rewards.mean().item()
                al = token_counts.float().mean().item()
                kl = ((ref_per_token_logps - per_token_logps) * completion_mask).sum().item() / max(token_counts.sum().item(), 1)
                gs = grouped_rewards.std(dim=1, unbiased=False).mean().item()
                am, ast = advantages.mean().item(), advantages.std().item()
                lr = optimizer.param_groups[0]['lr']
                if is_main:
                    print(f'Epoch:[{epoch+1}/{args.epochs}]({step}/{epoch_iters}), Reward:{ar:.4f}, KL:{kl:.4f}, GrpStd:{gs:.4f}, AdvStd:{ast:.4f}, Loss:{pl:.4f}, AvgLen:{al:.2f}, AdvMean:{am:.4f}, LR:{lr:.8f}')
                if wandb and is_main:
                    wandb.log({"reward":ar,"kl_ref":kl,"group_reward_std":gs,"advantages_std":ast,"policy_loss":pl,"avg_response_len":al,"advantages_mean":am,"learning_rate":lr})

            # ---- ⑦ 存盘 + 让 rollout 引擎换新权重 ----
            if (step % args.save_interval == 0 or step == epoch_iters) and is_main:
                model.eval()
                moe_suffix = '_moe' if lm_config.use_moe else ''
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                state_dict = raw_model.state_dict()
                torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
                resume_path = f'../checkpoints/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
                os.makedirs('../checkpoints', exist_ok=True)
                wandb_id = None
                if wandb:
                    if hasattr(wandb, 'get_run'):
                        run = wandb.get_run()
                        wandb_id = getattr(run, 'id', None) if run else None
                    else:
                        wandb_id = getattr(wandb, 'id', None)
                resume_data = {
                    'model': {k: v.cpu() for k, v in raw_model.state_dict().items()},
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': step,
                    'world_size': dist.get_world_size() if is_ddp else 1,
                    'wandb_id': wandb_id,
                    'scheduler': scheduler.state_dict(),
                }
                resume_tmp = resume_path + '.tmp'
                torch.save(resume_data, resume_tmp)
                os.replace(resume_tmp, resume_path)
                model.train()
                del state_dict, resume_data

            if step % args.save_interval == 0 or step == epoch_iters: rollout_engine.update_policy(model)

            del per_token_logps, ref_per_token_logps
            del completions, rewards, grouped_rewards, mean_r, std_r, advantages, completion_mask

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # 没有 quick_pretrain 那样的"附录生成"：工具调用的效果要看"整条轨迹"，日志 + --debug_mode
    # 里的轨迹打印就是实况；训完想试工具对话，用 web demo 加载存出的权重。
