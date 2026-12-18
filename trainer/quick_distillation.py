# quick_distillation.py —— train_distillation.py 的「拆开版」，从上往下读一遍就是知识蒸馏的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_distillation.py 一一对应，1~9 节的标题也相同，方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、resolve_dtype、init_model、get_lr、lm_checkpoint、SkipBatchSampler）和 train_epoch()，
#     这里全部摊开写进主流程；
#   · 本文件保留一个小函数没摊开：distillation_loss（KL 蒸馏损失）——它是蒸馏的数学核心，
#     独立成函数配上注释更好读；训练循环的其余部分全部摊开。
#
# 知识蒸馏是干什么的：让"学生模型"（要训的小模型）同时向两处学习——
#   ① 真实标签（交叉熵 CE，和 SFT 一样）；
#   ② "教师模型"（一份已训好的、更强的模型）在每个位置对整个词表的打分分布（KL 散度）。
# 总损失 = alpha × CE + (1−alpha) × KL。alpha=0 就是纯蒸馏，alpha=1 就是纯 SFT。
# 教师比学生强在哪：不只告诉你"正确答案是哪个 token"，还告诉你"其他 token 各值多少分"（暗知识）。
#
# 本机运行的前提：需要两份训好的权重（学生、教师各一）。默认参数是"MoE 教师教 dense 学生"：
#   教师是 ../out/full_sft_768.pth 按 teacher_use_moe=1 建 MoE 结构加载（即 full_sft_moe_768.pth），
#   学生是同一名字按 dense 结构加载。权重不存在会直接 FileNotFoundError——先准备好，或改参数。
# 数据默认 ../dataset/sft_t2t_mini.jsonl（1.7G，按 README 下载），可 --data_path 换成任意 SFT 格式 jsonl。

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
from dataset.lm_dataset import SFTDataset

warnings.filterwarnings('ignore')

# 训练完拿它让学生按对话模板回答一句（见文件末尾）。
prompt = [
    [{"role": "user", "content": "你是谁"}],
]


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
    """KL 蒸馏损失：学生和教师在同一批位置上"词表打分分布"的差异。

    入参都是 [N, vocab_size]——已经在外面用 loss_mask 挑出"该学的位置"再拉平的
    （N = 被选中的 token 数，见第 8 节）。temperature：蒸馏温度。
    """
    # 空批次保护：reduction='batchmean' 在 N=0 时会出 nan，这里直接返回 0
    if student_logits.size(0) == 0 and reduction == 'batchmean':
        return student_logits.sum() * 0.0
    # 教师的打分除以 temperature 再 softmax。T>1 会把分布"压软"：第一名和第二名的差距变小，
    # "第二名第三名也很像正确答案"这种暗知识才能透出来给学（T=1 就是教师原始的分布）。
    # detach 等价于 no_grad：教师不参与反向
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()

    # 学生侧同样软化，但取 log（KL 散度的公式要 log P 学生 || P 教师）
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)

    # KL(teacher || student)：学生分布向教师分布靠拢。reduction='batchmean' = 全部 N 个位置的
    # KL 加起来除以 N，得到平均每个 token 的蒸馏损失
    kl = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction=reduction
    )
    # 乘 T² 是 Hinton 蒸馏论文的标准做法：软化会让梯度变小约 1/T²，乘回去让 CE 和 KL 两个损失
    # 在同一个量级上比大小，alpha 才有意义
    return (temperature ** 2) * kl


if __name__ == "__main__":
    # ---------- 命令行参数：名字、含义与 train_distillation.py 完全一致 ----------
    # 学生/教师是两套独立的结构参数。原脚本默认的玩法：MoE 教师（768、8层、use_moe=1）教 dense 学生
    # （768、8层、use_moe=0）——参数总量教师多（MoE 有 198M），推理时每个 token 激活的参数和学生一样
    # （激活 64M），蒸馏就是把教师"装进"一个推理更便宜的身体里。也可以教师更大（如 1024 维）学生更小
    parser = argparse.ArgumentParser(description="MiniMind Knowledge Distillation")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='full_dist_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=5, help="模型保存间隔")
    parser.add_argument("--max_seq_len", type=int, default=340, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument("--data_path", type=str, default="../dataset/sft_t2t_mini.jsonl", help="训练数据路径")
    parser.add_argument('--student_hidden_size', default=768, type=int, help="学生模型隐藏层维度")
    parser.add_argument('--student_num_layers', default=8, type=int, help="学生模型隐藏层数量")
    parser.add_argument('--teacher_hidden_size', default=768, type=int, help="教师模型隐藏层维度")
    parser.add_argument('--teacher_num_layers', default=8, type=int, help="教师模型隐藏层数量")
    parser.add_argument('--student_use_moe', default=0, type=int, choices=[0, 1], help="学生模型是否使用MoE（0=否，1=是）")
    parser.add_argument('--teacher_use_moe', default=1, type=int, choices=[0, 1], help="教师模型是否使用MoE（0=否，1=是）")
    parser.add_argument('--from_student_weight', default='full_sft', type=str, help="学生模型基于哪个权重")
    parser.add_argument('--from_teacher_weight', default='full_sft', type=str, help="教师模型基于哪个权重")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument('--alpha', default=0.5, type=float, help="CE损失权重，总损失=alpha*CE+(1-alpha)*KL")
    parser.add_argument('--temperature', default=1.5, type=float, help="蒸馏温度（推荐范围1.0-2.0）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Distillation", help="wandb项目名")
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
    # 蒸馏有两套结构参数：学生 lm_config_student（要训、要存盘的）和教师 lm_config_teacher（只读）。
    # 断点按学生的结构命名
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config_student = MiniMindConfig(hidden_size=args.student_hidden_size, num_hidden_layers=args.student_num_layers, use_moe=bool(args.student_use_moe))
    lm_config_teacher = MiniMindConfig(hidden_size=args.teacher_hidden_size, num_hidden_layers=args.teacher_num_layers, use_moe=bool(args.teacher_use_moe))
    ckp_data = None
    if args.from_resume == 1:
        moe_suffix = '_moe' if lm_config_student.use_moe else ''
        resume_path = f'../checkpoints/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}_resume.pth'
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
        wandb_run_name = f"MiniMind-Distill-S{args.student_hidden_size}T{args.teacher_hidden_size}-Epoch-{args.epochs}-BS-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义学生和教师模型 ==========
    # 学生：要训的模型。from_student_weight 默认 full_sft——在 SFT 权重上蒸馏，等于"用教师再校准一遍"
    tokenizer = AutoTokenizer.from_pretrained('../model')
    model = MiniMindForCausalLM(lm_config_student)
    if args.from_student_weight != 'none':
        moe_suffix = '_moe' if lm_config_student.use_moe else ''
        weight_path = f'../out/{args.from_student_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=args.device)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        print(f"缺失键: {len(missing)}, 多出键: {len(unexpected)}")
        if missing:
            print("前几个缺失:", missing[:5])
    if is_main:
        print(f'学生模型总参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M')
    model = model.to(args.device)

    # 教师：更强的已训好模型，加载它自己那份权重（注意：文件名按教师的结构拼，MoE 教师是 full_sft_moe_768.pth）。
    # 和 DPO 的 ref_model 一样：eval + 冻结，整个训练期一个参数都不动
    teacher_model = MiniMindForCausalLM(lm_config_teacher)
    if args.from_teacher_weight != 'none':
        moe_suffix = '_moe' if lm_config_teacher.use_moe else ''
        teacher_weight_path = f'../out/{args.from_teacher_weight}_{lm_config_teacher.hidden_size}{moe_suffix}.pth'
        teacher_weights = torch.load(teacher_weight_path, map_location=args.device)
        teacher_model.load_state_dict(teacher_weights, strict=False)
    teacher_model = teacher_model.to(args.device)
    teacher_model.eval()
    teacher_model.requires_grad_(False)
    if is_main:
        print(f'教师模型总参数量：{sum(p.numel() for p in teacher_model.parameters()) / 1e6:.3f} M')

    # 数据与 quick_sft.py 完全同一种 SFTDataset（对话模板 + assistant 段标签），细节看那份注释。
    # 蒸馏里 labels 有双重用途：① 交叉熵的目标；② loss_mask —— labels != -100 的位置才"值得学"，
    # CE 和 KL 都只在这些位置上算
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # 优化器只管学生。教师不进优化器、不建梯度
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
        model = torch.compile(model)           # 只编译学生；教师是只读的，编译与否无所谓
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ========== 8. 开始训练 ==========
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
        iters = len(batches) + skip
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')

        if teacher_model is not None:
            teacher_model.eval()                   # 原脚本在 train_epoch 开头再切一次，双保险
            teacher_model.requires_grad_(False)

        start_time = time.time()
        for step, (input_ids, labels) in enumerate(loader, start=skip + 1):
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)        # 来自 SFTDataset：非 assistant 段是 -100
            # loss_mask：下一个位置的 label 不是 -100 的位置 = "assistant 要说且没被 pad 掉"的位置。
            # 它同时决定 CE 和 KL 在哪里算
            loss_mask = (labels[..., 1:] != -100).float()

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

            # (2) 学生前向。注意不传 labels——交叉熵要在下面手算（普通 CE 覆盖不了 KL 和 mask 的组合）
            with autocast_ctx:
                res = model(input_ids)
                # 掐掉最后一个位置：它后面没有 token 可预测，留着只会污染错位形状
                student_logits = res.logits[..., :-1, :].contiguous()

            # 教师前向（只在 eval & no_grad，没有任何梯度）
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()
                    # 词表对齐：万一教师词表比学生大（比如不同版本分词器），把教师的多余列切掉。
                    # 本仓库两边都是 6400，这一步是防御性的
                    vocab_size_student = student_logits.size(-1)
                    teacher_logits = teacher_logits[..., :vocab_size_student]

            # ========== 计算损失 ==========
            # 1) 真实标签交叉熵（和 SFT 等价的那部分）
            shift_labels = labels[..., 1:].contiguous()            # 第 i 位置的 label = 第 i+1 个 token
            loss_mask_flat = loss_mask.view(-1)
            # reduction='none'：先算每个位置的 CE，下面手动做 mask 平均（模型内部的 labels 版本做不到这个）
            ce_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction='none'
            )
            # mask 平均：只把该学的位置的 CE 加起来除以位置数（+1e-8 防止除 0）
            ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
            if lm_config_student.use_moe: ce_loss = ce_loss_raw + res.aux_loss
            else: ce_loss = ce_loss_raw

            # 2) 蒸馏损失：把 mask=1 的那些位置从学生/教师的 logits 里挑出来，拉平成 [N, vocab] 再算 KL。
            #    只在"assistant 该说话"的位置上跟教师对齐；system/user 段和 pad 位置不蒸馏
            if teacher_model is not None:
                distill_loss = distillation_loss(
                    student_logits.view(-1, student_logits.size(-1))[loss_mask_flat == 1],
                    teacher_logits.view(-1, teacher_logits.size(-1))[loss_mask_flat == 1],
                    temperature=args.temperature
                )
            else:
                distill_loss = torch.tensor(0.0, device=args.device)

            # 3) 总损失 = alpha × CE + (1−alpha) × KL。alpha=0.5 各占一半；除以累积步数同前
            loss = (args.alpha * ce_loss + (1 - args.alpha) * distill_loss) / args.accumulation_steps

            # (3) 反向
            scaler.scale(loss).backward()

            # (4) 更新参数（只有学生的参数有梯度）
            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # (5) 打日志：ce 是"对标签学得怎样"，distill 是"跟教师像不像"，两个都看才知道蒸馏有没有生效
            if step % args.log_interval == 0 or step == iters:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps
                current_ce_loss = ce_loss_raw.item()
                current_aux_loss = res.aux_loss.item() if lm_config_student.use_moe else 0.0
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - skip, 1) * (iters - step) // 60
                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, ce: {current_ce_loss:.4f}, aux_loss: {current_aux_loss:.4f}, distill: {distill_loss.item():.4f}, learning_rate: {current_lr:.8f}, epoch_time: {eta_min:.3f}min')
                if wandb:
                    wandb.log({
                        "loss": current_loss,
                        "ce_loss": current_ce_loss,
                        "aux_loss": current_aux_loss,
                        "distill_loss": distill_loss.item() if teacher_model is not None else 0.0,
                        "learning_rate": current_lr,
                        "epoch_time": eta_min
                    })

            # (6) 存盘：存的是学生（教师本来就是别人的，不存）
            if (step % args.save_interval == 0 or step == iters) and is_main:
                model.eval()
                moe_suffix = '_moe' if lm_config_student.use_moe else ''
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}.pth'
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                state_dict = raw_model.state_dict()
                torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
                resume_path = f'../checkpoints/{args.save_weight}_{lm_config_student.hidden_size}{moe_suffix}_resume.pth'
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

            del input_ids, labels, loss_mask, res, student_logits, ce_loss, distill_loss, loss

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # ========== 附：让学生按对话模板生成一句看看（原脚本没有这一步，只是为了把 quick 验证的闭环走完） ==========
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
