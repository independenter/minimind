# quick_ppo.py —— train_ppo.py 的「拆开版」，从上往下读一遍就是 PPO（近端策略优化）的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_ppo.py 一一对应。注意原脚本没有"第 6 节"标题——
#     第 5 节和第 7 节之间那段"从断点恢复"在原文就是没有编号的，这里保持原样；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、init_model、lm_checkpoint、SkipBatchSampler、resolve_dtype）和 ppo_train_epoch()，
#     这里全部摊开写进主流程；
#   · 保留为类/函数的三样：
#       CriticModel       —— 价值网络（继承 MiniMindForCausalLM 加一个 value_head），PPO 特有；
#       LMForRewardModel  —— 外部奖励模型的薄封装（同 quick_grpo.py）；
#       calculate_rewards —— 奖励函数（同 quick_grpo.py，只是逐样本循环的版本）。
#   · rollout 引擎（trainer/rollout_engine.py）不摊开：可插拔抽象边界，理由见 quick_grpo.py 头部。
#
# PPO 是干什么的：和 GRPO 同属 RLHF，都是"采样回答 → 打分 → 提高好回答的概率"。
# 差别在"怎么给每个 token 分配功劳"：
#   GRPO：同一道题采 N 份回答互相比，整份回答共享一个优势值（不需要额外网络）；
#   PPO：用 Critic 网络估计"每个位置后续还能拿多少分"，配合 GAE（广义优势估计）逐 token 算优势，
#        更精细，但要额外养一个 Critic 网络和它的优化器/调度器。本文件里的四套"模型+优化器"：
#        Actor（策略，SFT 权重出发）+ Critic（价值头，随机初始化的 value_head）+ Ref（冻结锚）+ RM（考官）。
#
# 运行方式（必须在 trainer/ 目录下执行）：
#   python quick_ppo.py
# 本机运行的前提（都缺就只能当代码读）：数据 ../dataset/rlaif.jsonl、奖励模型 ../../internlm2-1_8b-reward、
# 基座权重 ../out/full_sft_768.pth。默认参数是「快速验证」档：max_gen_len 64（原 1024）。
# CPU 上一个 step（rollout 2 份回答 + 两轮 minibatch 更新）要好几分钟；认真训练请按 README 的参数来。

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
import torch.distributed as dist
import torch.nn.functional as F
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import RLAIFDataset
from trainer.trainer_utils import rep_penalty                     # 其余工具函数已摊开，只有这个正则实现保留
from trainer.rollout_engine import create_rollout_engine          # rollout 引擎：可插拔抽象边界，不摊开

warnings.filterwarnings('ignore')


# 自定义的 Critic（价值）模型：在 MiniMindForCausalLM 上加一个线性头。
# 它不看词表打分，只回答一个问题："看到这里为止的对话，后面平均还能拿到多少奖励？"
class CriticModel(MiniMindForCausalLM):
    def __init__(self, params):
        super().__init__(params)
        # 价值头：hidden_size → 1，每个位置输出一个标量"价值"。
        # lm_head 在 forward 里不参与（下面被绕开了），只靠 tie_word_embeddings 和 embed_tokens
        # 共享权重而存在；不解绑的话 DDP 会报"有参数没参与前向"
        self.value_head = nn.Linear(params.hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # 只跑主干（self.model = MiniMindModel，注意力+MoE 那一摞），不跑 lm_head——
        # 我们不需要词表打分，省一大笔计算
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        hidden_states = self.model.norm(outputs[0])       # 最后一层 RMSNorm（forward 里 norm 前的 hidden 也要用到，所以这里补一下）
        values = self.value_head(hidden_states).squeeze(-1)   # [batch, seq_len]：每个位置一个价值估计
        return values


class LMForRewardModel:
    """外部奖励模型（internlm2-1_8b-reward），与 quick_grpo.py 里完全相同。"""
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


def calculate_rewards(prompts, responses, reward_model):
    """给每个回答算总分 = 规则分 + 奖励模型分。逐样本循环版（PPO 每题只采 1 份回答）。

    规则分的算法和 quick_grpo.py 的 calculate_rewards 相同，只是没有 num_generations 维度。
    """
    rewards = torch.zeros(len(responses), device=args.device)

    with torch.no_grad():
        reward_model_scores = []
        for i, (prompt, response) in enumerate(zip(prompts, responses)):
            pattern = r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>"
            matches = re.findall(pattern, prompt, re.DOTALL)
            messages = [{"role": role, "content": content.strip()} for role, content in matches]
            answer = response
            rewards[i] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5      # 长度分
            if '</think>' in response:
                thinking_content, answer_content = response.split('</think>', 1)
                rewards[i] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5   # 思考长度分
                rewards[i] += 0.25 if response.count('</think>') == 1 else -0.25            # 思考闭合分
                answer = answer_content.strip()
            rewards[i] -= rep_penalty(answer)                                       # 重复惩罚

            score = reward_model.get_score(messages, answer)
            reward_model_scores.append(score)

        reward_model_scores = torch.tensor(reward_model_scores, device=args.device)
        rewards += reward_model_scores

    return rewards


if __name__ == "__main__":
    # ---------- 命令行参数：名字、含义与 train_ppo.py 完全一致 ----------
    parser = argparse.ArgumentParser(description="MiniMind PPO (Proximal Policy Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='ppo_actor_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size（题目数，PPO 每题采 1 份回答）")
    parser.add_argument("--learning_rate", type=float, default=3e-7, help="Actor学习率")
    parser.add_argument("--critic_learning_rate", type=float, default=5e-7, help="Critic学习率")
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
    parser.add_argument("--clip_epsilon", type=float, default=0.2, help="PPO裁剪参数")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value function系数")
    parser.add_argument("--kl_coef", type=float, default=0.02, help="KL散度惩罚系数")
    parser.add_argument("--gamma", type=float, default=1.0, help="GAE折扣因子")
    parser.add_argument("--lam", type=float, default=0.95, help="GAE lambda参数")
    parser.add_argument("--cliprange_value", type=float, default=0.2, help="Value function裁剪范围")
    parser.add_argument("--ppo_update_iters", type=int, default=2, help="同一批rollout重复更新次数")
    parser.add_argument("--early_stop_kl", type=float, default=0.25, help="PPO early stop 的 KL 阈值")
    parser.add_argument("--mini_batch_size", type=int, default=2, help="PPO每次更新的minibatch大小")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward", help="Reward模型路径")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-PPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--debug_mode", action="store_true", help="是否打印训练调试采样")
    parser.add_argument("--debug_interval", type=int, default=20, help="debug模式下每隔多少step打印一次采样")
    parser.add_argument("--debug_log_ratio", action="store_true", help="打印首轮首个minibatch的log_ratio差异量级，用于核查ratio≈1是否成立")
    parser.add_argument("--thinking_ratio", type=float, default=0.9, help="按概率开启thinking（0.0~1.0）")
    parser.add_argument("--rollout_engine", type=str, default="torch", choices=["torch", "sglang"], help="rollout引擎类型")
    parser.add_argument("--sglang_base_url", type=str, default="http://localhost:8998", help="SGLang服务器URL")
    parser.add_argument("--sglang_model_path", type=str, default="../model", help="SGLang tokenizer路径")
    parser.add_argument("--sglang_shared_path", type=str, default="./sglang_ckpt_ppo", help="SGLang共享存储路径")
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
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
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
        wandb_run_name = f"MiniMind-PPO-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 初始化模型和数据 ==========
    base_weight = args.from_weight
    tokenizer = AutoTokenizer.from_pretrained('../model')

    def build_policy(config):                    # Actor 和 Ref 同结构同权重，摊开公共加载逻辑
        m = MiniMindForCausalLM(config)
        if base_weight != 'none':
            moe_suffix = '_moe' if config.use_moe else ''
            w = torch.load(f'../out/{base_weight}_{config.hidden_size}{moe_suffix}.pth', map_location=args.device)
            m.load_state_dict(w, strict=False)
        return m.to(args.device)

    # Actor：策略模型，PPO 里真正被更新的那份（对应 GRPO 里的 policy model）
    actor_model = build_policy(lm_config)
    # Ref：冻结锚，KL 惩罚用
    ref_model = build_policy(lm_config)
    ref_model = ref_model.eval().requires_grad_(False)
    # Critic：主干拿 Actor 同款权重初始化（一个会说话的模型对"后面还有多少奖励"有点感觉），
    # 但 value_head 是新加的，基座权重文件里没有它 → strict=False 让它保持随机初始化，训练中从头学
    moe_suffix = '_moe' if lm_config.use_moe else ''
    ckp = f'{args.save_dir}/{base_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
    state_dict = torch.load(ckp, map_location=args.device)
    critic_model = CriticModel(lm_config)
    critic_model.load_state_dict(state_dict, strict=False)
    critic_model = critic_model.to(args.device)
    # Reward：外部考官（类注释见上）
    reward_model = LMForRewardModel(args.reward_model_path, device=args.device, dtype=torch.float16)
    # Rollout引擎：同 quick_grpo.py。区别：PPO rollout 时 num_generations=1（每题只采 1 份回答，
    # 功劳分配交给 Critic+GAE，而不是 GRPO 那样靠同题互比）
    rollout_engine = create_rollout_engine(
        engine_type=args.rollout_engine,
        policy_model=actor_model,
        tokenizer=tokenizer,
        device=args.device,
        autocast_ctx=autocast_ctx,
        sglang_base_url=args.sglang_base_url,
        sglang_model_path=args.sglang_model_path,
        sglang_shared_path=args.sglang_shared_path,
    )
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=(args.max_seq_len + args.max_gen_len), thinking_ratio=args.thinking_ratio)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    # 两套优化器 + 两套调度器：Actor 和 Critic 各自独立更新
    actor_optimizer = optim.AdamW(actor_model.parameters(), lr=args.learning_rate)
    critic_optimizer = optim.AdamW(critic_model.parameters(), lr=args.critic_learning_rate)
    loader_for_count = DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler)
    iters = len(loader_for_count)
    mb_factor = max(1, math.ceil(args.batch_size / args.mini_batch_size))
    # 总优化步数要算上"同一批 rollout 重复 ppo_update_iters 次"和 minibatch 切分，比 GRPO 的公式多两个因子
    total_optimizer_steps = math.ceil(iters * args.epochs * args.ppo_update_iters * mb_factor / args.accumulation_steps)
    actor_scheduler = CosineAnnealingLR(actor_optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)
    critic_scheduler = CosineAnnealingLR(critic_optimizer, T_max=total_optimizer_steps, eta_min=args.critic_learning_rate / 10)

    # （原脚本这里没有第 6 节标题）从ckp恢复状态：Actor/Critic 和它们各自的优化器、调度器都要恢复
    start_epoch, start_step = 0, 0
    if ckp_data:
        actor_model.load_state_dict(ckp_data['model'])
        critic_model.load_state_dict(ckp_data['critic_model'])
        actor_optimizer.load_state_dict(ckp_data['optimizer'])
        critic_optimizer.load_state_dict(ckp_data['critic_optimizer'])
        actor_scheduler.load_state_dict(ckp_data['scheduler'])
        critic_scheduler.load_state_dict(ckp_data['critic_scheduler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        actor_model = torch.compile(actor_model)
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        # broadcast_buffers=False：RoPE 的 cos/sin 表各 rank 确定性一致，每步广播纯属浪费
        actor_model = DistributedDataParallel(actor_model, device_ids=[local_rank], broadcast_buffers=False)
        critic_model = DistributedDataParallel(critic_model, device_ids=[local_rank], broadcast_buffers=False)
    rollout_engine.update_policy(actor_model)

    # ========== 8. 开始训练 ==========
    # 原脚本的 ppo_train_epoch() 摊开在这里。和 quick_grpo.py 的第 8 节比，多了三块：
    #   GAE（用 Critic 逐 token 分配功劳）、minibatch 重复更新、KL 早停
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

        actor_model.train()
        critic_model.train()
        grad_accum_step = 0

        for step, batch in enumerate(loader, start=skip + 1):
            prompts = batch["prompt"]              # B 道题
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_seq_len,
                            padding_side="left").to(args.device)  # 左 padding，理由同 quick_grpo.py

            # ---- ① 采样：每题 1 份回答 ----
            rollout_result = rollout_engine.rollout(
                prompt_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                num_generations=1,
                max_new_tokens=args.max_gen_len,
                temperature=0.8,
            )
            gen_out = rollout_result.output_ids            # [B, P+R] 整段
            completion_ids = rollout_result.completion_ids
            prompt_lens = rollout_result.prompt_lens.to(args.device)
            responses_text = rollout_result.completions
            old_resp_logp = rollout_result.per_token_logps.to(args.device)   # 采样时策略自己的 logp（ratio 的锚）
            rewards = calculate_rewards(prompts, responses_text, reward_model)  # [B] 整份回答一个总分

            if args.debug_mode and is_main and step % args.debug_interval == 0:
                for i in range(len(prompts)):
                    print(f"[DEBUG] step={step}, sample[{i}]")
                    print(f"{'=' * 30} [DEBUG] sample[{i}] CONTEXT_BEGIN {'=' * 30}")
                    print(prompts[i])
                    print(f"{'=' * 28} [DEBUG] sample[{i}] RESPONSE_BEGIN {'=' * 28}")
                    print(responses_text[i])
                    print(f"[DEBUG] gen[{i}] reward={rewards[i].item():.4f}")

            # ---- ② 摆 mask / 位置下标：和 quick_grpo.py 同一套做法 ----
            full_mask = (gen_out != tokenizer.pad_token_id).long()  # [B, P+R]
            labels = gen_out[:, 1:].clone()  # [B, P+R-1] 右移一位：第 i 位置预测第 i+1 个 token
            B = len(prompts)
            resp_labels = completion_ids
            resp_idx = torch.arange(resp_labels.size(1), device=gen_out.device).unsqueeze(0)
            # logp_pos[r] = prompt_len−1+r：回答第 r 个 token 在 [:, :-1] 索引空间里的位置
            logp_pos = prompt_lens.unsqueeze(1) - 1 + resp_idx
            resp_pad_mask = rollout_result.completion_mask.to(args.device).bool()
            full_mask.scatter_(1, logp_pos + 1, resp_pad_mask.to(full_mask.dtype))
            # 回答有效长度：到第一个 eos 为止（含 eos）；没生成出 eos 就取 pad 前的全部
            resp_lengths = resp_pad_mask.sum(dim=1); valid_resp = resp_lengths > 0; eos_mask = resp_labels.eq(tokenizer.eos_token_id) & resp_pad_mask
            has_eos = eos_mask.any(dim=1); eos_pos = torch.argmax(eos_mask.int(), dim=1)
            resp_lengths = torch.where(has_eos, eos_pos + 1, resp_lengths).long().clamp(min=1)
            resp_policy_mask = ((resp_idx < resp_lengths.unsqueeze(1)) & resp_pad_mask).float()   # Actor 的损失只看这些位置
            resp_value_mask = resp_policy_mask.clone()                                            # Critic 同款位置

            # ---- ③ 算 GAE：给回答的每个 token 分配"功劳"（优势）----
            with torch.no_grad():  # Rollout 阶段只要数值不要梯度（old_logp、旧价值、优势都是锚）
                critic_for_rollout = critic_model.module if isinstance(critic_model, DistributedDataParallel) else critic_model
                values_seq = critic_for_rollout(input_ids=gen_out, attention_mask=full_mask)   # 每个位置的价值估计 [B, P+R]
                old_resp_values = values_seq.gather(1, logp_pos) * resp_value_mask             # 只取回答位置的价值
                # 参考模型在回答位置的 logp（KL 惩罚用）
                ref_resp_logp = F.log_softmax(ref_model(input_ids=gen_out, attention_mask=full_mask).logits[:, :-1], dim=-1).gather(2, labels.unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
                # 稀疏奖励：整份回答的总分放在"最后一个有效 token"上，前面位置都是 0（gamma=1 时等价）
                token_rewards = torch.zeros_like(old_resp_logp)
                last_idx = resp_lengths - 1  # [B]
                token_rewards[torch.arange(B, device=args.device)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]  # 末尾加外部奖励

                # GAE 递推（从后往前）：delta_t = r_t + γ·V(t+1) − V(t)（"比预期好多少"），
                # A_t = delta_t + γλ·A_{t+1}（后面越占便宜，前面参与布局的 token 也跟着分功劳）。
                # γ 折扣"晚到的奖励含金量"（这里 =1 不折扣），λ 权衡"单步偏差 vs 长链方差"
                gen_len = old_resp_values.size(1); lastgaelam = torch.zeros(B, device=args.device); advs_rev = []
                for t in reversed(range(gen_len)):
                    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
                    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam
                    advs_rev.append(lastgaelam)
                advantages = torch.stack(advs_rev[::-1], dim=1)  # [B, R] 每个回答 token 一个优势值
                returns = advantages + old_resp_values  # [B, R] return = 优势 + 价值，是 Critic 的回归目标

                # 优势标准化：batch 内压成均值 0 方差 1（只在有效位置上统计），训练更稳
                adv_mean = (advantages * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
                adv_var = ((advantages - adv_mean) ** 2 * resp_policy_mask).sum() / resp_policy_mask.sum().clamp(min=1)
                advantages = (advantages - adv_mean) * torch.rsqrt(adv_var + 1e-8) * resp_policy_mask

            # ---- ④ minibatch 重复更新：同一批 rollout 数据反复用 ppo_update_iters 轮，每轮再切 minibatch ----
            mb_size = max(1, min(args.mini_batch_size, B))
            stop_ppo = False
            policy_loss_sum = 0.0
            value_loss_sum = 0.0
            kl_sum = 0.0
            kl_ref_sum = 0.0
            clipfrac_sum = 0.0
            aux_loss_sum = 0.0
            log_count = 0
            for ppo_epoch in range(args.ppo_update_iters):
                if stop_ppo:
                    break
                b_inds = torch.randperm(B, device=args.device)
                for i in range(0, B, mb_size):
                    inds = b_inds[i:i + mb_size]

                    # Critic 前向：这批位置"现在"的价值（带着梯度，value_loss 从它回传）
                    mb_values_seq = critic_model(input_ids=gen_out[inds], attention_mask=full_mask[inds])
                    mb_resp_values = mb_values_seq.gather(1, logp_pos[inds])

                    with autocast_ctx:
                        # Actor 前向：现在对每个回答 token 的 logp
                        res = actor_model(input_ids=gen_out[inds], attention_mask=full_mask[inds])
                        aux_loss = res.aux_loss if lm_config.use_moe else torch.tensor(0.0, device=args.device)
                        mb_resp_logp = F.log_softmax(res.logits[:, :-1], dim=-1).gather(2, labels[inds].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos[inds])

                    log_ratio = mb_resp_logp - old_resp_logp[inds]

                    if args.debug_log_ratio and ppo_epoch == 0 and i == 0 and is_main:
                        _lr = log_ratio.detach()
                        _m = resp_policy_mask[inds].bool()
                        if _m.any():
                            _lrv = _lr[_m]
                            print(f"[DBG log_ratio] step={step} max|lr|={_lrv.abs().max().item():.6e} "
                                  f"mean|lr|={_lrv.abs().mean().item():.6e} "
                                  f"ratio_max={torch.exp(_lrv).max().item():.6f} "
                                  f"ratio_min={torch.exp(_lrv).min().item():.6f} "
                                  f"dropout={getattr(lm_config, 'dropout', None)} "
                                  f"training={actor_model.training}")
                    # approx_kl：新旧策略差多远了（>0.25 触发早停，防止一次更新走太远）
                    approx_kl = (0.5 * (log_ratio ** 2) * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)

                    # 多卡时先同步各卡的 approx_kl：某卡早停、其他卡继续 forward/backward 会造成 DDP 死锁
                    approx_kl_val = approx_kl.detach().clone()
                    if dist.is_initialized():
                        dist.all_reduce(approx_kl_val, op=dist.ReduceOp.AVG)

                    if approx_kl_val > args.early_stop_kl:
                        stop_ppo = True

                    ratio = torch.exp(log_ratio)
                    # clipfrac：被裁剪罩住的 token 占比（监控更新幅度）
                    clipfrac = ((((ratio - 1.0).abs() > args.clip_epsilon).float() * resp_policy_mask[inds]).sum()
                                / resp_policy_mask[inds].sum().clamp(min=1))
                    # KL 惩罚（k3 估计，同 quick_grpo.py）：把策略拽在参考模型附近
                    kl_ref_penalty = ((torch.exp(ref_resp_logp[inds] - mb_resp_logp) - (ref_resp_logp[inds] - mb_resp_logp) - 1.0)
                                      * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                    # 策略损失：PPO 裁剪目标（取"保守"的那个分支），优势为正就把该 token 的概率往大推
                    policy_loss = ((torch.max(-advantages[inds] * ratio,
                                              -advantages[inds] * torch.clamp(ratio, 1.0 - args.clip_epsilon, 1.0 + args.clip_epsilon))
                                   * resp_policy_mask[inds]).sum() / resp_policy_mask[inds].sum().clamp(min=1)
                                   + args.kl_coef * kl_ref_penalty)
                    # 价值损失：Critic 的回归目标。裁剪版 MSE——价值更新也被限制在旧值 ±cliprange_value 内
                    value_loss = 0.5 * (torch.max((mb_resp_values - returns[inds]) ** 2,
                                                  (torch.clamp(mb_resp_values, old_resp_values[inds] - args.cliprange_value,
                                                               old_resp_values[inds] + args.cliprange_value) - returns[inds]) ** 2)
                                        * resp_value_mask[inds]).sum() / resp_value_mask[inds].sum().clamp(min=1)

                    kl = approx_kl_val
                    kl_ref = kl_ref_penalty.detach()

                    # 早停时也必须把 forward-backward 走完一遍（DDP 的梯度通信要对账），
                    # 所以给 loss 乘 0.0——梯度全零但不破坏图
                    if stop_ppo:
                        loss = (policy_loss + args.vf_coef * value_loss + aux_loss) * 0.0
                    else:
                        loss = (policy_loss + args.vf_coef * value_loss + aux_loss) / args.accumulation_steps

                    loss.backward()

                    policy_loss_sum += policy_loss.item()
                    value_loss_sum += value_loss.item()
                    kl_sum += kl.item()
                    kl_ref_sum += kl_ref.item()
                    clipfrac_sum += clipfrac.item()
                    aux_loss_sum += aux_loss.item()
                    log_count += 1

                    grad_accum_step += 1

                    if grad_accum_step % args.accumulation_steps == 0:
                        clip_grad_norm_(actor_model.parameters(), args.grad_clip)
                        clip_grad_norm_(critic_model.parameters(), args.grad_clip)
                        actor_optimizer.step()
                        critic_optimizer.step()
                        actor_scheduler.step()
                        critic_scheduler.step()
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()

            # 收尾：accumulation_steps 的零头也要更新一次
            if grad_accum_step % args.accumulation_steps != 0:
                clip_grad_norm_(actor_model.parameters(), args.grad_clip)
                clip_grad_norm_(critic_model.parameters(), args.grad_clip)
                actor_optimizer.step()
                critic_optimizer.step()
                actor_scheduler.step()
                critic_scheduler.step()
                actor_optimizer.zero_grad()
                critic_optimizer.zero_grad()

            if step % args.save_interval == 0 or step == epoch_iters: rollout_engine.update_policy(actor_model)

            # ---- ⑤ 打日志（日志里的 loss/kl 是最后一个 minibatch 的瞬时值，累加值取平均）----
            if is_main:
                critic_loss_val = value_loss_sum / max(log_count, 1)
                reward_val = rewards.mean().item()
                approx_kl_val = kl_sum / max(log_count, 1)
                kl_ref_val = kl_ref_sum / max(log_count, 1)
                clipfrac_val = clipfrac_sum / max(log_count, 1)
                avg_len_val = resp_lengths.float().mean().item()
                actor_lr, critic_lr = actor_optimizer.param_groups[0]['lr'], critic_optimizer.param_groups[0]['lr']

                if wandb is not None:
                    wandb.log({
                        "reward": reward_val,
                        "kl_ref": kl_ref_val,
                        "approx_kl": approx_kl_val,
                        "clipfrac": clipfrac_val,
                        "critic_loss": critic_loss_val,
                        "avg_response_len": avg_len_val,
                        "actor_lr": actor_lr,
                        "critic_lr": critic_lr,
                    })

                print(f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{epoch_iters}), "
                      f"Reward: {reward_val:.4f}, KL_ref: {kl_ref_val:.4f}, Approx KL: {approx_kl_val:.4f}, "
                      f"ClipFrac: {clipfrac_val:.4f}, Critic Loss: {critic_loss_val:.4f}, "
                      f"Avg Response Len: {avg_len_val:.2f}, Actor LR: {actor_lr:.8f}, Critic LR: {critic_lr:.8f}")

            # ---- ⑥ 存盘：只存 Actor 的权重文件；断点里 Actor+Critic 两套状态都存 ----
            if (step % args.save_interval == 0 or step == epoch_iters) and is_main:
                actor_model.eval()
                moe_suffix = '_moe' if lm_config.use_moe else ''
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
                raw_actor = actor_model.module if isinstance(actor_model, DistributedDataParallel) else actor_model
                raw_actor = getattr(raw_actor, '_orig_mod', raw_actor)
                actor_state = raw_actor.state_dict()
                torch.save({k: v.half().cpu() for k, v in actor_state.items()}, ckp)

                # 剥外衣函数：DDP/compile 包过的模型取回原始 state_dict
                def raw_sd(m):
                    m = m.module if isinstance(m, DistributedDataParallel) else m
                    m = getattr(m, '_orig_mod', m)
                    return {k: v.cpu() for k, v in m.state_dict().items()}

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
                    'model': {k: v.cpu() for k, v in raw_actor.state_dict().items()},
                    'optimizer': actor_optimizer.state_dict(),
                    'epoch': epoch,
                    'step': step,
                    'world_size': dist.get_world_size() if is_ddp else 1,
                    'wandb_id': wandb_id,
                    'scheduler': actor_scheduler.state_dict(),
                    # PPO 特有：Critic 的三件套也进断点（原脚本通过 lm_checkpoint 的 **kwargs 通道存，
                    # kwargs 里带 state_dict 的对象会被自动 unwrap 后收进字典）
                    'critic_model': raw_sd(critic_model),
                    'critic_optimizer': critic_optimizer.state_dict(),
                    'critic_scheduler': critic_scheduler.state_dict(),
                }
                resume_tmp = resume_path + '.tmp'
                torch.save(resume_data, resume_tmp)
                os.replace(resume_tmp, resume_path)
                actor_model.train()
                del actor_state

            del enc, gen_out, completion_ids, responses_text, rewards, full_mask, values_seq, advantages
            del labels, resp_labels, resp_idx, resp_pad_mask, valid_resp, eos_mask, has_eos, eos_pos, resp_lengths, resp_policy_mask, resp_value_mask, old_resp_logp, ref_resp_logp
            del kl, kl_ref, policy_loss, value_loss, loss, token_rewards, returns, old_resp_values, prompt_lens, logp_pos

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # 没有 quick_pretrain 那样的"附录生成"：每步日志里的 Reward / Approx KL / Critic Loss 已是实时效果指标，
    # 训完想看对话效果，用 eval_llm.py / web demo 加载存出的 ppo_actor_quick_768.pth 即可。
