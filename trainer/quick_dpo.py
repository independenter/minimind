# quick_dpo.py —— train_dpo.py 的「拆开版」，从上往下读一遍就是 DPO（直接偏好优化）的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_dpo.py 一一对应，1~9 节的标题也相同，方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、resolve_dtype、init_model、get_lr、lm_checkpoint、SkipBatchSampler）和 train_epoch()，
#     这里全部摊开写进主流程；
#   · 本文件额外保留两个小函数没摊开：logits_to_log_probs 和 dpo_loss——它们是 DPO 的数学核心，
#     独立成函数配上注释反而更好读，主流程里能一眼看到"在哪调用、传了什么"。
#
# DPO 是干什么的：SFT 只教模型"怎么回答"，DPO 教它"在两个回答里偏向更好的那个"。
# 每条训练数据是一个问题配两个回答：chosen（更好）和 rejected（更差）。
# 训练目标是让策略模型对 chosen 的偏爱程度，比参考模型（ref_model，SFT 权重的冻结副本）更强。
#
# 运行方式（必须在 trainer/ 目录下执行，脚本里的路径都是 ../xxx 这种相对路径）：
#   python quick_dpo.py
# 注意：数据默认是 ../dataset/dpo.jsonl（与原脚本同名），仓库不带这份偏好数据，要按 README 下载；
# 默认在 ../out/full_sft_768.pth 上练（--from_weight full_sft），DPO 的正确用法就是在 SFT 之后。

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
import random
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import DPODataset

warnings.filterwarnings('ignore')

# 训练完拿它让模型按对话模板回答一句，看看 DPO 之后模型说话风格的变化（见文件末尾）。
prompt = [
    [{"role": "user", "content": "你是谁"}],
]


# 整个文件只保留这一个函数：它在"训练开始前"和"每一轮开始前"各调用一次。
def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def logits_to_log_probs(logits, labels):
    """从词表分数里抠出"模型给正确下一个 token 打了多少分"（取 log）。

    logits: [batch, seq_len, vocab_size] —— 模型在每个位置对 6400 个 token 的打分
    labels: [batch, seq_len]           —— 实际出现的 token（就是输入序列右移一位）
    返回:   [batch, seq_len]           —— 每个位置 log P(实际token | 前文)
    做法：log_softmax 把分数变成对数概率，再拿 labels 当下标用 torch.gather 把"实际 token"
    那一列抠出来。DPO 只关心模型对既有回答的对数概率，不需要重新生成。
    """
    log_probs = F.log_softmax(logits, dim=2)
    log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
    return log_probs_per_token


def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    """DPO 损失。直观版：让策略模型"chosen 比 rejected 好"的程度，超过参考模型的程度。

    入参都是 [2B, seq_len]：前 B 行是 chosen，后 B 行是 rejected（第 8 节把两批拼在一起算的）。
      mask          —— 只有 assistant 段是 1，其余（system/user/pad）不参与打分
      ref_log_probs —— 参考模型对每个 token 的 log 概率（冻结，不学）
      policy_log_probs —— 策略模型对每个 token 的 log 概率（要训的模型）
    beta：温度系数。越大越"狠"地拉开 chosen 和 rejected；默认 0.15。
    """
    # ① 按序列求和：每个回答得到一个总的 log 概率（只在 mask=1 的 assistant token 上累加）
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)

    # ② 把 chosen 和 rejected 拆开（前一半 / 后一半）
    batch_size = ref_log_probs.shape[0]
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]

    # ③ DPO 的核心量：
    #    pi_logratios   = 策略模型对 chosen 的得分 - 对 rejected 的得分（策略有多偏爱 chosen）
    #    ref_logratios  = 参考模型同款（SFT 本来就有多偏爱）
    #    logits         = 两者之差 = 策略"变偏爱"了多少。这个数要往正的方向推
    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
    logits = pi_logratios - ref_logratios
    # ④ -logsigmoid(beta·logits)：logits 越大 loss 越小，于是训练就往"策略越来越偏爱 chosen"走；
    #    而它每一步都被 ref_logratios 锚着，不会一口气跑飞（这就是为什么还要留一个冻结的参考模型）
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()


if __name__ == "__main__":
    # ---------- 命令行参数：名字、含义与 train_dpo.py 完全一致 ----------
    # 默认值换成「快速验证」档。learning_rate 保持 4e-8 不敢动：DPO 只是在 SFT 的边缘上"轻推"偏好，
    # 学习率稍大就会把 SFT 学到的语言能力抹掉（原脚本 help 里也写着"建议<=5e-8避免遗忘"）
    parser = argparse.ArgumentParser(description="MiniMind DPO (Direct Preference Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='dpo_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size（一次前向是它的 2 倍：chosen+rejected）")
    parser.add_argument("--learning_rate", type=float, default=4e-8, help="初始学习率（建议<=5e-8避免遗忘）")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=5, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=1024, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/dpo.jsonl", help="DPO训练数据路径")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument('--beta', default=0.15, type=float, help="DPO中的beta参数")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-DPO", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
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
        wandb_run_name = f"MiniMind-DPO-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义模型和参考模型 ==========
    # 策略模型：真正要训的。from_weight 默认 full_sft——DPO 的正确用法是在 SFT 之后接着做
    tokenizer = AutoTokenizer.from_pretrained('../model')
    model = MiniMindForCausalLM(lm_config)
    if args.from_weight != 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'../out/{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=args.device)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        print(f"缺失键: {len(missing)}, 多出键: {len(unexpected)}")
        if missing:
            print("前几个缺失:", missing[:5])
    if is_main:
        print(f'策略模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    model = model.to(args.device)

    # 参考模型（ref_model）：同一份权重的第二份拷贝，整个训练期间一动不动。
    # 它的作用是"锚"：dpo_loss 里的 ref_logratios 用它算出"SFT 本来有多偏爱 chosen"，
    # 策略模型只需要学"比这个基线更偏爱"，防止把语言能力一起拉变形
    ref_model = MiniMindForCausalLM(lm_config)
    if args.from_weight != 'none':
        ref_model.load_state_dict(weights, strict=False)
    ref_model = ref_model.to(args.device)
    ref_model.eval()                    # eval：关掉 dropout（如果有），保证输出稳定
    ref_model.requires_grad_(False)     # 整个模型不建梯度：省显存，也不可能被误更新
    if is_main:
        print(f'参考模型总参数量：{sum(p.numel() for p in ref_model.parameters()) / 1e6:.3f} M')

    # 数据集（dataset/lm_dataset.py 的 DPODataset）。每条样本是
    #   {"chosen": [{role, content}, ...], "rejected": [{role, content}, ...]}
    # 两边都是完整的对话消息列表。__getitem__ 对 chosen / rejected 各做一遍同样的事：
    #   apply_chat_template 渲染成模板文本（80% 概率删空思考标签）→ 分词、截断、pad 到 max_seq_len
    #   → generate_loss_mask 标出 assistant 段（"<|im_start|>assistant\n" 到 "<|im_end|>\n"）为 1，其余 0
    #   → 错位切出 x = ids[:-1]（输入）、y = ids[1:]（要预测的下一个 token）、mask 同步切掉第一位
    #     （这就是语言模型"用第 i 个位置预测第 i+1 个 token"的标准错位做法，labels 在这里改名叫 y）
    train_ds = DPODataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # 优化器只管策略模型；ref_model 永远不进优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])   # 只包策略模型，ref 不需要

    # ========== 8. 开始训练 ==========
    # 结构与 quick_sft.py 第 8 节相同；差别集中在 (2) 前向：chosen 和 rejected 拼成一个 batch，
    # 策略/参考各前向一次，再算 dpo_loss
    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch)                 # 原脚本如此：写死 42
        indices = torch.randperm(len(train_ds)).tolist()

        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        if train_sampler is not None:
            sample_indices = list(train_sampler)
        else:
            sample_indices = indices
        sample_indices = sample_indices[skip * args.batch_size:]
        batches = [sample_indices[i:i + args.batch_size] for i in range(0, len(sample_indices), args.batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True)
        iters = len(batches) + skip
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')

        start_time = time.time()
        for step, batch in enumerate(loader, start=skip + 1):
            # DPODataset 返回的是字典（不是 (input_ids, labels) 元组）：chosen 和 rejected 各一套 x/y/mask
            x_chosen = batch['x_chosen'].to(args.device)          # [B, L-1]
            x_rejected = batch['x_rejected'].to(args.device)
            y_chosen = batch['y_chosen'].to(args.device)          # [B, L-1]
            y_rejected = batch['y_rejected'].to(args.device)
            mask_chosen = batch['mask_chosen'].to(args.device)    # [B, L-1]，assistant 段为 1
            mask_rejected = batch['mask_rejected'].to(args.device)
            # 拼成 2B 行：前 B 行 chosen、后 B 行 rejected。拼在一起只前向两次（策略/参考各一次），
            # 比分开四次省一半计算
            x = torch.cat([x_chosen, x_rejected], dim=0)          # [2B, L-1]
            y = torch.cat([y_chosen, y_rejected], dim=0)
            mask = torch.cat([mask_chosen, mask_rejected], dim=0)

            # (1) 学习率（同 quick_sft.py）
            global_step = epoch * iters + step
            total_steps = args.epochs * iters
            warmup_steps = max(1, int(args.warmup_ratio * total_steps)) if args.warmup_ratio > 0 else 0
            if warmup_steps > 0 and global_step <= warmup_steps:
                lr = args.learning_rate * global_step / warmup_steps
            else:
                angle = math.pi * (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = args.learning_rate * (0.1 + 0.45 * (1 + math.cos(angle)))
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # (2) 前向：同一个 x，两个模型各算一遍
            with autocast_ctx:
                # 参考模型前向：只要它对每个 token 的 log 概率，不需要梯度
                with torch.no_grad():
                    ref_outputs = ref_model(x)
                    ref_logits = ref_outputs.logits               # [2B, L-1, 6400]
                ref_log_probs = logits_to_log_probs(ref_logits, y)

                # 策略模型前向：同样拿 log 概率，但这一份带着计算图，loss 回传时更新它
                outputs = model(x)
                logits = outputs.logits
                policy_log_probs = logits_to_log_probs(logits, y)

                dpo_loss_val = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=args.beta)
                loss = dpo_loss_val + outputs.aux_loss            # 非 MoE 时 aux_loss 恒为 0
                loss = loss / args.accumulation_steps

            # (3) 反向：只有策略模型的参数有梯度，ref 不参与
            scaler.scale(loss).backward()

            # (4) 更新参数
            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # (5) 打日志。dpo_loss 才是真正反映"偏好学得怎么样"的指标
            if step % args.log_interval == 0 or step == iters:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps
                current_dpo_loss = dpo_loss_val.item()
                current_aux_loss = outputs.aux_loss.item()
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - skip, 1) * (iters - step) // 60
                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, dpo_loss: {current_dpo_loss:.4f}, aux_loss: {current_aux_loss:.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
                if wandb:
                    wandb.log({"loss": current_loss, "dpo_loss": current_dpo_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

            # (6) 存盘：DPO 存的是完整权重（和 SFT 一样），不是 LoRA 那种小文件
            if (step % args.save_interval == 0 or step == iters) and is_main:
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
                    'scaler': scaler.state_dict(),
                }
                resume_tmp = resume_path + '.tmp'
                torch.save(resume_data, resume_tmp)
                os.replace(resume_tmp, resume_path)
                model.train()
                del state_dict, resume_data
                torch.cuda.empty_cache()

            del x_chosen, x_rejected, y_chosen, y_rejected, mask_chosen, mask_rejected, x, y, mask
            del ref_outputs, ref_logits, ref_log_probs, outputs, logits, policy_log_probs, loss

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # ========== 附：按对话模板生成一句看看（原脚本没有这一步，只是为了把 quick 验证的闭环走完） ==========
    # DPO 训完后模型答案的"风格倾向"会变（更偏向 chosen 那类回答）。快速验证数据太少，变化有限，
    # 这里只用来说明权重是好的、还能正常对话。想定量比较 DPO 前后，用 eval_llm.py 分别测两份权重
    if is_main:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        raw_model.eval()
        for messages in prompt:
            context = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            input_ids = tokenizer(context, return_tensors="pt").to(args.device)["input_ids"]
            output_ids = raw_model.generate(inputs=input_ids, max_new_tokens=64, do_sample=True, eos_token_id=tokenizer.eos_token_id)
            print(f'\nprompt: {messages[-1]["content"]}')
            print('回答: ' + tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True))
