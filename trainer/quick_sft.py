# quick_sft.py —— train_full_sft.py 的「拆开版」，从上往下读一遍就是 SFT（监督微调）的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_full_sft.py 一一对应，1~9 节的标题也相同，方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、resolve_dtype、init_model、get_lr、lm_checkpoint、SkipBatchSampler）和 train_epoch()，
#     这里全部摊开写进主流程；
#   · 训练循环和 quick_pretrain.py 逐行相同，差别只在「数据」和「起点」两处：
#       数据：PretrainDataset 换成 SFTDataset —— 对话模板把多轮对话拼成一段文本，只有 assistant 说的话算 loss；
#       起点：默认加载预训练权重（--from_weight pretrain），在"会顺着补全文章"的底子上学"按指令对话"。
#
# 运行方式（必须在 trainer/ 目录下执行，脚本里的路径都是 ../xxx 这种相对路径）：
#   python quick_sft.py                    # 默认是「快速验证」参数，数据用仓库自带的 quick_sft.jsonl（128 条对话）
#   python quick_sft.py --data_path ../dataset/sft_t2t_mini.jsonl --epochs 2   # 换正式数据（1.7G，按 README 下载）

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
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset

warnings.filterwarnings('ignore')

# 训练完拿它让模型按对话模板回答一句，看看 SFT 的效果（见文件末尾）。
# 这里存的是"一条对话"（messages 列表），不是纯字符串——SFT 模型要按模板格式问话。
prompt = [
    [{"role": "user", "content": "你是谁"}],
]


# 整个文件只保留这一个函数：它在"训练开始前"和"每一轮开始前"各调用一次，不封装就得把下面 7 行抄两遍。
def setup_seed(seed):
    # 固定各处的随机数种子，让"模型的初始权重"和"每轮的数据打乱顺序"都可以复现
    random.seed(seed)                            # Python 自带的 random
    np.random.seed(seed)                         # numpy
    torch.manual_seed(seed)                      # torch（CPU）：模型初始化、torch.randperm 用的都是它
    torch.cuda.manual_seed(seed)                 # 当前这张 GPU
    torch.cuda.manual_seed_all(seed)             # 所有 GPU
    torch.backends.cudnn.deterministic = True    # 让 cuDNN 只用结果固定的算法
    torch.backends.cudnn.benchmark = False       # 关掉"每次自动挑最快算法"，挑出来的算法不同结果也会有细微差别


if __name__ == "__main__":
    # 这层保护的用处：Windows 下 DataLoader 一旦开子进程（--num_workers > 0），子进程会重新导入本文件，
    # 没有保护的话每个子进程都会把下面的训练从头再跑一遍。

    # ---------- 命令行参数：名字、含义与 train_full_sft.py 完全一致 ----------
    # 默认值换成「快速验证」档：128 条对话 + 1 轮 + 每步打日志 + 每 5 步存一次。
    # 和原脚本相比值得注意的 3 个默认值（这两个参数就体现了 SFT 和预训练的思路差异）：
    #   learning_rate 1e-5：预训练是 5e-4。SFT 在训好的权重上继续，学习率必须小，否则把预训练学到的语言能力冲掉
    #   from_weight 'pretrain'：SFT 默认站在预训练权重的肩膀上；原脚本还允许 --from_weight none 从零练，不推荐
    parser = argparse.ArgumentParser(description="MiniMind Full SFT")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='full_sft_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="初始学习率")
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
    parser.add_argument('--max_seq_len', default=768, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/quick_sft.jsonl", help="训练数据路径")
    parser.add_argument('--from_weight', default='pretrain', type=str, help="基于哪个权重训练，为none则不基于任何权重训练")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Full-SFT", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # 两种启动方式：python quick_sft.py（单进程）或 torchrun --nproc_per_node N（多卡 DDP）。
    # 原脚本调 init_distributed_mode()，这里摊开写：
    rank = int(os.environ.get("RANK", -1))       # 进程编号，-1 表示不是 torchrun 启动的
    local_rank = 0                               # 本进程用的是这台机器上的第几张卡
    if rank != -1:                               # 多卡：先建立进程组，之后的多卡通信都靠它
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    is_ddp = dist.is_initialized()               # 之后所有"是不是多卡"的判断都看这个 bool
    rank = dist.get_rank() if is_ddp else 0      # 统一成进程编号：单进程就是 0 号
    is_main = rank == 0                          # 只有主进程（0 号）负责打日志、存权重，其余进程只管算
    if is_main:
        print(f'RANK: {os.environ.get("RANK", -1)}, dist.is_initialized(): {is_ddp}')
    setup_seed(args.seed + rank)

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # lm_config 是模型的结构参数（见 model/model_minimind.py 的 MiniMindConfig）。
    # 后面搭模型、拼权重文件名（{前缀}_{hidden_size}{MoE 再加 _moe}.pth）都靠它
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))

    # 续训：--from_resume 1 时去找上次的断点文件（原脚本调 lm_checkpoint 的加载分支，这里摊开）。
    # 找到了就先读进内存，等第 5 节把模型和优化器建好、第 6 节再恢复进去
    ckp_data = None                              # None 表示没有断点，从头训
    if args.from_resume == 1:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        resume_path = f'../checkpoints/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location=args.device)
            # 断点里的 step 是"每张卡各自数到的步数"。卡数变了要按比例换算
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if is_ddp else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                if is_main:
                    print(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    # bf16 要显卡硬件支持（原脚本调 resolve_dtype，这里摊开）：不原生支持就自动退回 fp16
    if args.dtype == "bfloat16" and torch.cuda.is_available() and device_type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        if is_main:
            print(f"{torch.cuda.get_device_name(args.device)} 不原生支持 bfloat16，已回退为 float16")
        args.dtype = "float16"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # autocast：前向计算时把矩阵乘法这类算子临时降到 bf16/fp16 来算，更快、更省显存；
    # 模型参数本身始终是 fp32。CPU 上不做混合精度，autocast_ctx 换成一个什么都不做的空上下文
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配wandb ==========
    # 可选：加 --use_wandb 才会把 loss 曲线传到网上。只在主进程做，避免每个进程各传一份
    wandb = None
    if args.use_wandb and is_main:
        import swanlab as wandb                # 实际用的是 swanlab（接口和 wandb 兼容），起个别名照样叫 wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None   # 续训时拿到上次实验的 id
        resume = 'must' if wandb_id else None                       # 有 id 就接着上次的曲线继续画
        wandb_run_name = f"MiniMind-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义模型、数据、优化器 ==========
    # 加载分词器和搭模型的细节（model/ 目录里有什么、6400 词表怎么对上、post_init 随机初始化）
    # 在 quick_pretrain.py 第 5 节写过一整页注释，这里不重复，只说 SFT 特有的部分。
    # 原脚本这两步调 init_model(lm_config, args.from_weight)，摊开就是下面 10 行：
    tokenizer = AutoTokenizer.from_pretrained('../model')       # ../model：分词器目录，读 tokenizer_config.json + tokenizer.json
    model = MiniMindForCausalLM(lm_config)                      # 按结构参数建模型，此时权重是随机的
    if args.from_weight != 'none':                              # SFT 默认 from_weight='pretrain'：
        # 加载预训练权重覆盖随机权重。这就是"SFT 是在预训练基础上继续训"这句话在代码里的样子。
        # 如果 ../out/pretrain_768.pth 不存在，这里会直接 FileNotFoundError——先把预训练跑完/准备好
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'../out/{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=args.device)
        missing, unexpected = model.load_state_dict(weights, strict=False)   # strict=False：对得上的就加载，对不上的不报错
        print(f"缺失键: {len(missing)}, 多出键: {len(unexpected)}")
        if missing:
            print("前几个缺失:", missing[:5])

    # ---- 参数量统计（同 quick_pretrain.py）----
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(lm_config, 'n_routed_experts', getattr(lm_config, 'num_experts', 0))
    n_active = getattr(lm_config, 'num_experts_per_tok', 0)
    n_shared = getattr(lm_config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if is_main:
        if active < total:
            print(f'Model Params: {total:.2f}M-A{active:.2f}M')
        else:
            print(f'Model Params: {total:.2f}M')
        print(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    model = model.to(args.device)

    # 数据集：SFT 和预训练唯一有本质差别的地方。每条样本是
    #   {"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}, ...]}
    # 即一段多轮对话。SFTDataset 取第 i 条时依次做四件事（代码在 dataset/lm_dataset.py）：
    #   ① pre_processing_chat：20% 的概率给对话最前面加一条 system 消息（"你是一个知识丰富的AI……"这类）
    #   ② create_chat_prompt：把 messages 喂给 tokenizer.apply_chat_template，按 model 里的对话模板
    #      （chat_template，85 行 Jinja）渲染成一段纯文本，长这样：
    #        <|im_start|>system\n...<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n你好！<|im_end|>\n
    #      message 里的 tools / tool_calls 字段也会被展开成模板认识的格式（到 Agent 阶段才真正用得上）
    #   ③ post_processing_chat：80% 的概率把空思考标签 <think>\n\n</think> 删掉
    #   ④ 分词 → 截断/补 pad 到 max_seq_len → generate_labels 生成 labels：
    #      找出 "<|im_start|>assistant\n" 这串 token（注意：它是 3 个 token 的序列，不是单个 bos）出现的位置，
    #      从它后面到 "<|im_end|>\n" 为止 labels = input_ids，其余位置全是 -100（算交叉熵时被忽略）。
    #      所以 SFT 相对预训练的改变就一句话：预训练整句每个位置都监督，SFT 只监督 assistant 说的话
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # 多卡时把数据集切给各个进程（每张卡看不同的样本）；单进程为 None，下面直接用全量数据
    train_sampler = DistributedSampler(train_ds) if is_ddp else None

    # fp16 要先放大 loss 再反向（见下面 scaler.scale）；bf16 不需要，enabled=False 时 scaler 每步等于空操作
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # AdamW：SFT 是全参数训练（对照 quick_lora.py：那边只把 LoRA 参数交给优化器），所有参数都更新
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
    # 顺序不能反：先恢复状态（第 6 节），再穿外衣。包过之后参数名带前缀，断点就对不上了
    if args.use_compile == 1:
        model = torch.compile(model)
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ========== 8. 开始训练 ==========
    # 循环体与 quick_pretrain.py 第 8 节逐行相同（学习率→前向→反向→更新→日志→存盘），
    # 唯一的差别是 loader 里出来的 (input_ids, labels) 来自 SFTDataset，labels 里只有 assistant 段不是 -100
    for epoch in range(start_epoch, args.epochs):
        # ---- 8.1 准备这一轮的数据 ----
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)     # 多卡：让每轮的打乱结果随轮数变化
        setup_seed(args.seed + epoch)          # 每轮开头重设种子，打乱顺序可复现
        indices = torch.randperm(len(train_ds)).tolist()   # 0 ~ N-1 的随机排列，即本轮样本顺序

        # 续训的恢复点若落在这一轮，跳过已经训过的前 start_step 个 batch
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        if train_sampler is not None:
            sample_indices = list(train_sampler)    # 多卡：只取分给本进程的那部分样本下标
        else:
            sample_indices = indices                # 单进程：全量随机排列
        # 按 batch_size 切成一个个 batch。"跳过前 skip 个 batch"等价于丢掉最前面 skip*batch_size 个下标
        sample_indices = sample_indices[skip * args.batch_size:]
        batches = [sample_indices[i:i + args.batch_size] for i in range(0, len(sample_indices), args.batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True)
        iters = len(batches) + skip    # 本轮总步数。学习率按整轮总步数衰减，跳过的要加回来
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')

        # ---- 8.2 逐个 batch 训练（原脚本的 train_epoch()，摊开在这里）----
        start_time = time.time()
        for step, (input_ids, labels) in enumerate(loader, start=skip + 1):
            input_ids = input_ids.to(args.device)   # [batch_size, max_seq_len]
            labels = labels.to(args.device)         # 同形状；非 assistant 段是 -100

            # (1) 学习率：没有调度器，每步手动算（预热线性升 + 余弦降到 0.1 倍），写回优化器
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

            # (2) 前向：交叉熵在模型内部算，labels 里 -100 的位置（非 assistant 段）不产生损失
            with autocast_ctx:
                res = model(input_ids, labels=labels)
                loss = res.loss + res.aux_loss          # 交叉熵 + MoE 负载均衡损失（非 MoE 恒为 0）
                loss = loss / args.accumulation_steps   # 梯度累积：先除以步数，累加起来的梯度相当于大 batch 平均

            # (3) 反向
            scaler.scale(loss).backward()

            # (4) 更新参数：每累积 accumulation_steps 个 batch 才做一次；step == iters 让收尾的零头也能更新
            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)                               # 把放大的梯度还原成真实数值
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)   # 梯度裁剪
                scaler.step(optimizer)                                   # AdamW 更新参数
                scaler.update()
                optimizer.zero_grad(set_to_none=True)                    # 清空梯度，开始下一轮累积

            # (5) 打日志
            if step % args.log_interval == 0 or step == iters:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps     # 乘回去，显示真实的 loss
                current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
                current_logits_loss = current_loss - current_aux_loss
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - skip, 1) * (iters - step) // 60
                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
                if wandb:
                    wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

            # (6) 存盘：只有主进程做
            if (step % args.save_interval == 0 or step == iters) and is_main:
                model.eval()   # 原脚本如此：存之前切 eval、存完切回 train，保存的是参数数值，与模式无关
                moe_suffix = '_moe' if lm_config.use_moe else ''
                # ① 权重文件：eval_llm.py / web demo / 下一阶段加载的就是它，fp16 减半体积
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
                # 剥外衣：DDP 的参数名带 "module."、torch.compile 的带 "_orig_mod."，不剥掉加载会对不上
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                state_dict = raw_model.state_dict()
                torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
                # ② 断点文件：只给 --from_resume 1 续训用，多存了优化器状态和进度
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
                os.replace(resume_tmp, resume_path)    # 先写临时文件再改名：写到一半被打断也不会留下坏断点
                model.train()
                del state_dict, resume_data
                torch.cuda.empty_cache()

            del input_ids, labels, res, loss           # 及时释放中间结果（尤其很大的 logits），省显存

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # ========== 附：按对话模板生成一句看看（原脚本没有这一步，只是为了把 quick 验证的闭环走完） ==========
    # SFT 模型必须按模板问话：apply_chat_template(..., add_generation_prompt=True) 渲染出
    # "...<|im_start|>assistant\n" 这样的结尾，模型从这里接着写，写到 eos 为止。
    # 这正是 eval_llm.py 和 web demo 加载 full_sft 权重时的用法。快速验证只喂了很少数据，
    # 回答质量有限——这里只用来说明"权重是好的、能按模板对话"。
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
