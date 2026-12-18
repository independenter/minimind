# quick_grpo.py —— train_grpo.py 的「拆开版」，从上往下读一遍就是 GRPO（群体相对策略优化）的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_grpo.py 一一对应，1~9 节的标题也相同，方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、init_model、lm_checkpoint、SkipBatchSampler、resolve_dtype）和 grpo_train_epoch()，
#     这里全部摊开写进主流程；
#   · 保留为函数/类的只有四样，各有理由：
#       setup_seed        —— 和其他 quick 脚本一致的惯例；
#       rep_penalty       —— 重复惩罚的 CJK 正则实现，独立小函数便于阅读；
#       calculate_rewards —— 奖励函数是 GRPO 的"考官"，独立出来正好完整读；
#       LMForRewardModel  —— 外部奖励模型的薄封装（加载 internlm2-1_8b-reward）。
#   · rollout 引擎（trainer/rollout_engine.py）没有摊开：它是 torch / sglang 可插拔的抽象边界，
#     摊开反而破坏设计。第 5 节和第 8 节调用处有详细注释解释它内部做了什么。
#
# GRPO 是干什么的（RLHF 的一种，不需要训练奖励模型）：
#   同一道题让模型自己采样 num_generations 份回答 → 每份回答打分 → 组内减均值除标准差得到"相对优势"
#   → 优势大的回答提高概率、优势小的降低 → 同时用 KL 惩罚拉住策略，别偏离参考模型太远。
#   和 PPO 的区别：PPO 用一个 Critic 网络估计每步的价值；GRPO 不用 Critic，
#   直接拿"同一题的多个回答互相比"当基线，省掉一个网络。
#
# 运行方式（必须在 trainer/ 目录下执行）：
#   python quick_grpo.py
# 本机运行的前提（都缺就只能当代码读）：
#   · 数据 ../dataset/rlaif.jsonl（与原脚本同名）——仓库不带，按 README 下载；
#   · 奖励模型 ../../internlm2-1_8b-reward ——HuggingFace 上的外部模型，要单独下载；
#   · 基座权重 ../out/full_sft_768.pth（--from_weight full_sft）。
# 默认参数是「快速验证」档：num_generations 3（原 6）、max_gen_len 64（原 1024），
# CPU 上一个 step 也要一两分钟；认真训练请按 README 的参数来。

import os
import sys

# 脚本在 trainer/ 目录下直接运行时，Python 只会到 trainer/ 里找模块；
# 把仓库根目录加进搜索路径，下面才能 import model / dataset / trainer 这几个包。
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# datasets 必须排在 torch / transformers 前面 import：Windows 下反过来的话，pyarrow 与 torch 的 DLL 会冲突，
# 进程直接崩溃且没有任何输出（minimind issue #771）。真正用它读 jsonl 的地方在 dataset/lm_dataset.py。
import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import math
import re
import random
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModel
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import RLAIFDataset
from trainer.trainer_utils import rep_penalty                     # 其余工具函数已摊开，只有这个正则实现保留
from trainer.rollout_engine import create_rollout_engine          # rollout 引擎：可插拔抽象边界，不摊开

warnings.filterwarnings('ignore')


class LMForRewardModel:
    """外部奖励模型（reward model）：给"一段对话 + 一个回答"打分，分越高回答越好。

    用的不是 MiniMind，而是 HuggingFace 上的 internlm2-1_8b-reward（1.8B，trust_remote_code
    提供了 get_score 方法）。它就是 GRPO 里那个"考官"：没有标准答案的开放回答靠它打分。
    """
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        # 把多轮对话历史压成一段前缀文本，和最新问题拼在一起，作为"题目"
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)      # 奖励分截断在 ±3，防止个别极端分主导整个训练


def calculate_rewards(prompts, responses, reward_model):
    """给每个回答算总分 = 规则分 + 奖励模型分。

    prompts:   [B] 个渲染好的 prompt 文本（含 <|im_start|> 标记）
    responses: [B*num_gen] 个模型自己生成的回答文本
    规则分是"不用任何模型就能算"的硬性要求：长度合适、思考段闭合；奖励模型分是主观质量分。
    """
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        batch_size = len(prompts)

        for i in range(batch_size):
            for j in range(args.num_generations):
                response_idx = i * args.num_generations + j
                response = responses[response_idx]
                prompt = prompts[i]

                # 从 prompt 文本里把 system/user 的原话抠出来（正则配 chat 模板的标记格式），
                # 奖励模型需要知道"题目"是什么
                pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
                matches = re.findall(pattern, prompt, re.DOTALL)
                messages = [{"role": role, "content": content.strip()} for role, content in matches]
                answer = response
                # 规则分①：回答长度 20~800 字符 +0.5，否则 -0.5（太短答非所问，太长注水）
                rewards[response_idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5
                # 规则分②③：带 <think> 思考段的话——思考 20~300 字符 +1.0；</think> 只出现一次（闭合）+0.25
                if '</think>' in response:
                    thinking_content, answer_content = response.split('</think>', 1)
                    rewards[response_idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
                    rewards[response_idx] += 0.25 if response.count('</think>') == 1 else -0.25
                    answer = answer_content.strip()      # 重复惩罚和奖励模型只看思考之后的正文
                # 规则分④：重复惩罚——回答里重复的 CJK 3-gram 越多扣越多（扣到 0.5 封顶）
                rewards[response_idx] -= rep_penalty(answer)

                # 主观质量分：外部奖励模型打分（±3 截断）
                score = reward_model.get_score(messages, answer)
                reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards


if __name__ == "__main__":
    # ---------- 命令行参数：名字、含义与 train_grpo.py 完全一致 ----------
    parser = argparse.ArgumentParser(description="MiniMind GRPO (Group Relative Policy Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='grpo_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size（题目数；每题再采 num_generations 份回答）")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=5, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--max_seq_len', default=768, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=64, help="生成的最大长度（原脚本默认1024）")
    parser.add_argument("--data_path", type=str, default="../dataset/rlaif.jsonl", help="RLAIF数据路径")
    parser.add_argument("--num_generations", type=int, default=3, help="每个prompt生成的样本数（原脚本默认6；组内标准化至少要2）")
    parser.add_argument("--beta", type=float, default=0.1, help="KL惩罚系数")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"], help="loss类型")
    parser.add_argument("--epsilon", type=float, default=0.2, help="GRPO的PPO clip epsilon")
    parser.add_argument("--epsilon_high", type=float, default=5.0, help="epsilon上界")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward", help="Reward模型路径")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-GRPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印训练调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="debug模式下每隔多少step打印一次采样")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_grpo", help="SGLang共享存储路径")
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
    # 注意：这里的 max_seq_len 传给模型结构的是"prompt 上限 + 生成上限"——RoPE 位置编码表要按
    # "一条序列最长能到多长"来建，prompt 768 + 生成 64 = 792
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
        wandb_run_name = f"MiniMind-GRPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 初始化模型和数据 ==========
    base_weight = args.from_weight
    # 加载基座权重的公共部分（原脚本调 init_model，摊开）：
    tokenizer = AutoTokenizer.from_pretrained('../model')

    def build_policy(config):                    # RL 要建三份同结构模型，摊开 init_model 的公共逻辑
        m = MiniMindForCausalLM(config)
        if base_weight != 'none':
            moe_suffix = '_moe' if config.use_moe else ''
            w = torch.load(f'../out/{base_weight}_{config.hidden_size}{moe_suffix}.pth', map_location=args.device)
            m.load_state_dict(w, strict=False)
        return m.to(args.device)

    # Policy模型：要训的那份。RL 阶段它身兼两职——既被 rollout 引擎拿来生成，又在 loss 里前向学梯度
    model = build_policy(lm_config)
    # Reference模型：同一份权重的冻结拷贝，给 KL 惩罚当"锚"，防止 RL 把模型推向看不懂的外星语
    ref_model = build_policy(lm_config)
    ref_model = ref_model.eval().requires_grad_(False)
    # Reward模型：外部考官（见上面类的注释）。它也不是 MiniMind，1.8B，比策略模型大得多
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    # Rollout引擎：专门负责"拿当前策略采样生成"。trainer/rollout_engine.py 里有两个实现可插拔：
    #   torch 引擎：with torch.no_grad() 里调 model.generate(...).clone()（.clone() 是因为 generate
    #     在 @torch.inference_mode() 里，返回的是 inference 张量，后面 RL 要拿它带梯度地前向），
    #     然后再用当前策略对生成的 token 算一遍 logp（old_per_token_logps，当 PPO ratio 的锚）；
    #   sglang 引擎：不在本进程生成，把 prompt 发给独立推理服务器，更快但要先启动服务器。
    # 返回的 RolloutResult 里有五样东西：output_ids（prompt+回答整段 id）、completion_ids（回答部分）、
    # completions（回答文本）、per_token_logps（回答 token 的旧 logp）、prompt_lens / completion_mask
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
    # 数据：RLAIFDataset 只出 prompt（answer 是空串）。每条是 {"conversations": [...]}，
    # 取最后一轮 user 之前的内容、apply_chat_template(add_generation_prompt=True) 渲染成
    # "...<|im_start|>assistant\n" 结尾的文本；thinking_ratio 概率决定渲染的模板里思考标签是否打开
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=lm_config.max_seq_len, thinking_ratio=args.thinking_ratio)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    # 这个 loader 只为数一数"每轮有几个 batch"，真正训练用的 loader 在第 8 节按 batch_sampler 建
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    # RL 脚本的学习率用 torch 官方调度器（SFT 那些是手写 get_lr），余弦退火到 1/10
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
        # broadcast_buffers=False：RoPE 的 cos/sin 表各 rank 由 config 确定性算出、完全一致，
        # 默认的每步广播纯属浪费，关掉
        model = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False)
    # 让 rollout 引擎拿上当前的 policy 引用（sglang 引擎则是把权重落盘、通知服务端加载）
    rollout_engine.update_policy(model)

    # ========== 8. 开始训练 ==========
    # 原脚本的 grpo_train_epoch() 摊开在这里。RL 的"一步"比 SFT 长得多：
    #   采样生成（rollout）→ 打分（reward）→ 组内标准化（advantage）→ 策略前向算 logp → loss → 更新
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
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True)
        epoch_iters = len(batches) + skip
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')

        for step, batch in enumerate(loader, start=skip + 1):
            prompts = batch['prompt']              # list[str]，B 道题的完整 prompt 文本
            # 左 padding！生成式任务的 batch 必须 pad 在左边——右边 pad 会把 prompt 结尾挤散
            prompt_inputs = tokenizer(prompts, return_tensors="pt", padding=True, return_token_type_ids=False,
                                      padding_side="left", add_special_tokens=False).to(args.device)
            if args.max_seq_len:
                prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -args.max_seq_len:]
                prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -args.max_seq_len:]

            # ---- ① 采样：每道题生成 num_generations 份回答 ----
            # [B 道题] → 引擎内部 repeat 成 [B*num_gen 份 prompt] → 生成 → 返回整段 id 和回答部分
            rollout_result = rollout_engine.rollout(
                prompt_ids=prompt_inputs["input_ids"],
                attention_mask=prompt_inputs["attention_mask"],
                num_generations=args.num_generations,
                max_new_tokens=args.max_gen_len,
                temperature=0.8,
            )
            outputs = rollout_result.output_ids            # [B*num_gen, P+R] 整段（prompt+回答）
            completion_ids = rollout_result.completion_ids  # [B*num_gen, R] 回答部分的 id
            completions = rollout_result.completions        # [B*num_gen] 回答文本（给奖励函数读）
            # old_per_token_logps：rollout 当时策略对每个回答 token 的 logp。它是 PPO 类算法 ratio 的
            # 分母锚——训练更新后策略变了，ratio = exp(新logp / 旧logp) 衡量"这次更新改了多少"
            old_per_token_logps = rollout_result.per_token_logps.to(args.device).detach()
            prompt_lens = rollout_result.prompt_lens.to(args.device)
            # full_mask：整段序列的 attention_mask。pad 位置 0；再在"回答段"的位置上补 1
            # （completion_mask 是 1 的地方对应回答 token，scatter 到 logp_pos+1 的位置上）
            full_mask = (outputs != tokenizer.pad_token_id).long()
            logp_pos = prompt_lens.unsqueeze(1) - 1 + torch.arange(completion_ids.size(1), device=args.device).unsqueeze(0)
            full_mask.scatter_(1, logp_pos + 1, rollout_result.completion_mask.to(args.device, dtype=full_mask.dtype))

            # ---- ② 打分 ----
            rewards = calculate_rewards(prompts, completions, reward_model).to(args.device)  # [B*num_gen]

            # ---- ③ 策略前向：拿到"现在"的 logp（带着梯度，loss 就从它回传）----
            with autocast_ctx:
                res = model(outputs, attention_mask=full_mask)
                aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                # 三连 gather：log_softmax → 拿"实际下一个 token"的 logp → 只挑回答段那些位置
                per_token_logps = F.log_softmax(res.logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

            with torch.no_grad():
                # 参考模型对同样位置的 logp（冻结，不建梯度）：KL 要用它
                ref_per_token_logps = F.log_softmax(ref_model(outputs, attention_mask=full_mask).logits[:, :-1, :], dim=-1).gather(2, outputs[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)

            if args.debug_mode and is_main and step % args.debug_interval == 0:
                for i in range(len(prompts)):
                    print(f"[DEBUG] step={step}, sample[{i}]")
                    print(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                    print(prompts[i])
                    for j in range(args.num_generations):
                        idx = i * args.num_generations + j
                        print(f"{'=' * 28} [DEBUG] gen[{j}] RESPONSE_BEGIN {'=' * 28}")
                        print(completions[idx])
                        print(f"[DEBUG] gen[{j}] reward={rewards[idx].item():.4f}")

            # ---- ④ 组内标准化 → 优势（GRPO 的名字就是这么来的：Group Relative）----
            grouped_rewards = rewards.view(-1, args.num_generations)  # [B, num_gen] 每行是一道题的所有回答
            # 组内均值/标准差 → 广播回每个回答。同一道题：比平均好的回答优势为正，差的为负。
            # 这一步就是 PPO 里 Critic 的替代品——不需要额外网络，用"同题互比"当基线
            mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)  # [B*num_gen]
            std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
            advantages = (rewards - mean_r) / (std_r + 1e-4)  # [B*num_gen]

            # 把回答的 mask 在第一个 eos 之后截断：eos 后面那些 pad 掉的回答位置不该有损失
            completion_pad_mask = rollout_result.completion_mask.to(args.device).bool()
            is_eos = (completion_ids == tokenizer.eos_token_id) & completion_pad_mask  # [B*num_gen, R]
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1) - 1, dtype=torch.long, device=args.device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            completion_mask = ((torch.arange(is_eos.size(1), device=args.device).expand(is_eos.size(0), -1) <= eos_idx.unsqueeze(1)) & completion_pad_mask).int()  # [B*num_gen, R]

            # ---- ⑤ 算损失 ----
            # KL 惩罚用 k3 无偏估计：exp(kl) − kl − 1（kl = ref_logp − policy_logp）。策略越偏离参考，
            # 这个值越大（恒 ≥0），乘 beta 加进损失里拽住策略
            kl_div = ref_per_token_logps - per_token_logps
            per_token_kl = torch.exp(kl_div) - kl_div - 1  # [B*num_gen, R]
            # ratio：这次前向的 logp 相对 rollout 时的 logp 变了多少倍（第一次 optimizer.step 前恒为 1）
            ratio = torch.exp(per_token_logps - old_per_token_logps)  # [B*num_gen, R]
            if args.loss_type == "cispo":
                # cispo：把 ratio 截到上限后 detach 当固定系数，只让 per_token_logps 自己承梯度，
                # 避免一次大更新后 ratio 爆炸把训练打崩
                clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()
                per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
            else:
                # 经典 GRPO/PPO 裁剪：ratio 超出 [1−ε, 1+ε] 的部分不再给梯度（min 取更保守的那个）
                clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
                per_token_loss1 = ratio * advantages.unsqueeze(1)
                per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
                per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
            # 每条序列先在回答 token 上求平均，再对整个 batch 求平均
            policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()
            loss = (policy_loss + aux_loss) / args.accumulation_steps  # scalar
            loss.backward()

            if step % args.accumulation_steps == 0 or step == epoch_iters:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()                   # RL 用调度器，step() 在这里调（SFT 是手写公式）
                optimizer.zero_grad()

            # ---- ⑥ 打日志：Reward 是最该盯的数（该涨），KL_ref 该小，Adv Std 反映组内有没有区分度 ----
            if step % args.log_interval == 0 or step == epoch_iters:
                policy_loss_val = loss.item() * args.accumulation_steps
                current_aux_loss = aux_loss.item()
                avg_reward_val = rewards.mean().item()
                avg_len_val = completion_mask.sum(dim=1).float().mean().item()
                kl_ref_val = ((ref_per_token_logps - per_token_logps) * completion_mask).sum().item() / max(completion_mask.sum().item(), 1)
                advantages_mean_val = advantages.mean().item()
                advantages_std_val = advantages.std().item()
                current_lr = optimizer.param_groups[0]['lr']

                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{epoch_iters}), '
                          f'Reward: {avg_reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, '
                          f'Adv Std: {advantages_std_val:.4f}, Adv Mean: {advantages_mean_val:.4f}, '
                          f'Actor Loss: {policy_loss_val:.4f}, Avg Response Len: {avg_len_val:.2f}, Learning Rate: {current_lr:.8f}')

                if wandb and is_main:
                    wandb.log({
                        "reward": avg_reward_val,
                        "kl_ref": kl_ref_val,
                        "advantages_std": advantages_std_val,
                        "advantages_mean": advantages_mean_val,
                        "policy_loss": policy_loss_val,
                        "avg_response_len": avg_len_val,
                        "learning_rate": current_lr
                    })

            # ---- ⑦ 存盘（权重 + 带 scheduler 的断点）----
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
                    'scheduler': scheduler.state_dict(),   # RL 特有：断点里多存调度器进度
                }
                resume_tmp = resume_path + '.tmp'
                torch.save(resume_data, resume_tmp)
                os.replace(resume_tmp, resume_path)
                model.train()
                del state_dict, resume_data
                torch.cuda.empty_cache()

            # 存盘后顺手让 rollout 引擎换上新权重（torch 引擎换引用；sglang 引擎通知服务端重载）
            if step % args.save_interval == 0 or step == epoch_iters: rollout_engine.update_policy(model)

            del prompt_inputs, outputs, completion_ids, per_token_logps, ref_per_token_logps
            del completions, rewards, grouped_rewards, mean_r, std_r, advantages, completion_mask, completion_pad_mask, prompt_lens, logp_pos

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # 没有 quick_pretrain 那样的"附录生成"：RL 每一步的日志里 Reward/KL 已经是实时的效果指标，
    # 训完想看对话效果，用 eval_llm.py / web demo 加载存出的 grpo_quick_768.pth 即可。
