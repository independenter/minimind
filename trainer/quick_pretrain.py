# quick_pretrain.py —— train_pretrain.py 的「拆开版」，从上往下读一遍就是预训练的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_pretrain.py 一一对应，1~9 节的标题也相同，方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、resolve_dtype、init_model、get_model_params、get_lr、lm_checkpoint、SkipBatchSampler）
#     和 train_epoch()，这里全部摊开写进主流程；
#   · 变量尽量用最朴素的类型：进程编号是 int，是否多卡是 bool，一个 batch 就是装着样本下标的 list。
#
# 运行方式（必须在 trainer/ 目录下执行，脚本里的路径都是 ../xxx 这种相对路径）：
#   python quick_pretrain.py                               # 默认是「快速验证」参数，几分钟跑完
#   python quick_pretrain.py --epochs 2 --batch_size 4     # 参数名与 train_pretrain.py 完全相同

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
from transformers.utils import logging as hf_logging   # transformers 自己的日志模块，起个别名免得和标准库的 logging 混淆
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import PretrainDataset

warnings.filterwarnings('ignore')

# 训练完拿它让模型续写一句，看看产出的权重能不能用（见文件末尾）。
# 预训练模型只会"接着往下写"，还不会对话，所以这里随便给一句话就行。
prompt = [
    "你能帮我做什么"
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

    # ---------- 命令行参数：名字、含义与 train_pretrain.py 完全一致 ----------
    # 默认值换成了「快速验证」档：迷你数据 + 1 轮 + 短序列 + 小 batch + 每步打日志，
    # 与学习笔记「快速验证模式」里 ① 预训练那条命令的参数相同，所以直接 python quick_pretrain.py 就等于它。
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain_quick', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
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
    parser.add_argument('--max_seq_len', default=128, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/quick_pretrain.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument('--use_compile', default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # 两种启动方式：
    #   ① python quick_pretrain.py          → 环境变量里没有 RANK，单进程跑
    #   ② torchrun --nproc_per_node N ...   → torchrun 给每个进程注入 RANK / LOCAL_RANK，多卡并行（DDP）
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
    setup_seed(args.seed + rank)                 # 多卡时每个进程的种子错开、互不相同；单进程就是 args.seed

    # transformers 的日志默认只打印 WARNING 及以上，库里的 logger.info(...) 平时看不到。
    # 这里在主进程把级别调到 INFO，就能看清它内部做了什么，比如加载分词器时依次读了哪些文件。
    # 嫌输出太多就注释掉这一行；想看更细的，把 set_verbosity_info() 换成 set_verbosity_debug()。
    # 不改代码也能打开：运行前设置环境变量 TRANSFORMERS_VERBOSITY=info
    if is_main:
        hf_logging.set_verbosity_info()

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    # lm_config 是模型的结构参数（词表大小、头数、层数……，见 model/model_minimind.py 的 MiniMindConfig）。
    # 后面搭模型、拼权重文件名（{前缀}_{hidden_size}{MoE 再加 _moe}.pth）都靠它。
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))

    # 续训：--from_resume 1 时去找上次的断点文件。找到了就先把内容读进内存，
    # 等第 5 节把模型和优化器建好，第 6 节再把断点里的状态恢复进去
    ckp_data = None                              # 断点内容；None 表示没有断点，从头训
    if args.from_resume == 1:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        resume_path = f'../checkpoints/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location=args.device)
            # 断点里的 step 是"每张卡各自数到的步数"。卡数变了，每轮每张卡要走的步数也跟着变，按比例换算
            saved_ws = ckp_data.get('world_size', 1)                 # 存档时用的卡数
            current_ws = dist.get_world_size() if is_ddp else 1      # 现在的卡数
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                if is_main:
                    print(f'GPU数量变化({saved_ws}→{current_ws})，step已自动转换为{ckp_data["step"]}')

    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    # bf16 要显卡硬件支持（老卡如 RTX 2060 不支持）。不原生支持就自动退回 fp16
    if args.dtype == "bfloat16" and torch.cuda.is_available() and device_type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        if is_main:
            print(f"{torch.cuda.get_device_name(args.device)} 不原生支持 bfloat16，已回退为 float16")
        args.dtype = "float16"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    # autocast（混合精度）：前向计算时把矩阵乘法这类算子临时降到 bf16/fp16 来算，更快、更省显存；
    # 模型参数本身始终是 fp32。CPU 上不做混合精度，所以 autocast_ctx 换成一个什么都不做的空上下文。
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # ========== 4. 配wandb ==========
    # 可选：加 --use_wandb 才会把 loss 曲线传到网上。只在主进程做，避免每个进程各传一份
    wandb = None
    if args.use_wandb and is_main:
        import swanlab as wandb                # 实际用的是 swanlab（接口和 wandb 兼容），起个别名照样叫 wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None   # 续训时拿到上次实验的 id
        resume = 'must' if wandb_id else None                       # 有 id 就接着上次的曲线继续画
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义模型、数据、优化器 ==========
    # 先说清 model/ 目录里有什么。它一共 5 个文件，全部随仓库自带（git clone 下来就有），里面没有训练好的模型权重：
    #   model_minimind.py、model_lora.py、__init__.py   模型结构的源码。上面 import 的 MiniMindConfig、MiniMindForCausalLM 就定义在 model_minimind.py
    #   tokenizer.json         分词器本体：6400 个 token 的"词 → id"对照表（id 为 0~6399）+ BPE 合并规则
    #   tokenizer_config.json  分词器的配置：用哪个类、36 个特殊 token 各对应哪个 id、对话模板 chat_template
    # 两个 tokenizer 文件是 minimind 作者训练好之后提交到仓库里的（对应的训练脚本是 trainer/train_tokenizer.py，
    # 它的第 1 行就写着不建议重跑）。所以这里不是"训练分词器"，只是把现成的加载进来。
    # 从头预训练时，现成的只有这个分词器；模型权重是下面随机初始化出来的，训练完才存进 ../out/

    # AutoTokenizer.from_pretrained('../model') 的参数是一个目录，它到这个目录里依次读两个文件：
    #   tokenizer_config.json → 得知 tokenizer_class 是 PreTrainedTokenizerFast，以及 bos / eos / pad 分别是哪个 token
    #   tokenizer.json        → 拿到 6400 个 token 的词表和 BPE 规则
    # 加载出来的 tokenizer 负责两个方向的翻译：文字 → id（喂给模型），id → 文字（把模型的输出还原成字）
    # 例：'你能帮我做什么' → ['你能', '帮我', '做', '什么'] → [3667, 4834, 1714, 1403]
    tokenizer = AutoTokenizer.from_pretrained('../model')
    # 后面反复用到的 3 个 id（记在 tokenizer_config.json 里）：<|endoftext|>=0 当 pad，<|im_start|>=1 当 bos，<|im_end|>=2 当 eos

    # 搭模型：按 lm_config 里的结构参数（层数、维度……）把网络建出来。它和分词器之间有两个约定：
    #   词表大小：lm_config.vocab_size 默认 6400，必须和 tokenizer 的 6400 一致。
    #             输入端 embed_tokens 是一张 [6400, hidden_size] 的表，负责 id → 向量；
    #             输出端 lm_head 对每个位置算出 6400 个分数，对应"下一个 token 是每个词"的可能性。和分词器对不上就全乱了
    #   bos / eos：lm_config 默认 bos_token_id=1、eos_token_id=2，正好是分词器的 <|im_start|> 和 <|im_end|>
    # 此时的权重是随机的：MiniMindForCausalLM.__init__ 最后一行的 self.post_init() 会把所有 Linear 和 Embedding
    # 的权重设成"均值 0、标准差 0.02"的正态分布，把 RMSNorm 的权重设成 1。
    # 这是第 1 节 setup_seed 之后第一次用到随机数，所以同一个 --seed 每次建出来的初始权重都一样
    model = MiniMindForCausalLM(lm_config)
    if args.from_weight != 'none':   # 不从头训：加载一份训练过的权重，覆盖掉上面的随机权重，在它的基础上继续训
        moe_suffix = '_moe' if lm_config.use_moe else ''
        # 权重文件是之前某次训练存下来的（就是第 8 节的存盘），命名规则 {前缀}_{hidden_size}{MoE 再加 _moe}.pth。
        # 例：--from_weight pretrain 加载的就是 ../out/pretrain_768.pth（SFT 阶段就是在 pretrain 权重上接着训）
        weight_path = f'../out/{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        weights = torch.load(weight_path, map_location=args.device)
        missing, unexpected = model.load_state_dict(weights, strict=False)        # strict=False：名字和形状对得上的就加载，对不上的也不报错
        print(f"缺失键: {len(missing)}, 多出键: {len(unexpected)}")
        if missing:
            print("前几个缺失:", missing[:5])

    # ---- 参数量统计。单位统一成 M（百万个）----
    # MoE 模型里每个专家的结构相同，所以用"0 号专家的参数量 × 专家个数"来算
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(lm_config, 'n_routed_experts', getattr(lm_config, 'num_experts', 0))   # 路由专家的个数
    n_active = getattr(lm_config, 'num_experts_per_tok', 0)                                  # 每个 token 实际走几个专家
    n_shared = getattr(lm_config, 'n_shared_experts', 0)                                     # 共享专家的个数（本模型没有）
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)     # 把专家全去掉，剩下 Attention、Embedding 等
    active = base + (expert * n_active) + (shared_expert * n_shared)    # 一个 token 实际会经过的参数量
    if is_main:
        if active < total:
            print(f'Model Params: {total:.2f}M-A{active:.2f}M')        # 总参数量-A激活参数量
        else:
            print(f'Model Params: {total:.2f}M')                        # 非 MoE：每个 token 都用上全部参数
        print(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    model = model.to(args.device)                           # 搬到训练设备上

    # 数据集：每条样本是 {"text": "..."}。PretrainDataset 取第 i 条时依次做：
    #   分词 → 截断到 max_seq_len-2 个 token → 两头加上 bos / eos → 不足 max_seq_len 的位置补 pad
    #   → labels = input_ids 复制一份，pad 位置改成 -100（算交叉熵时会被忽略）
    # 所以预训练是"整句话每个位置都监督"：用前 i 个 token 预测第 i+1 个
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # 多卡时把数据集切给各个进程（每张卡看不同的样本）；单进程为 None，下面直接用全量数据
    train_sampler = DistributedSampler(train_ds) if is_ddp else None

    # fp16 能表示的范围窄，很小的梯度会下溢成 0，所以要先放大 loss 再反向（见下面的 scaler.scale）。
    # bf16 不存在这个问题，enabled 为 False，scaler 的每一步都等于什么都没做
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # AdamW 优化器：预训练是全参数训练，模型的所有参数都交给它更新。
    # 这里的 lr 只是初值，之后每一步的学习率都在训练循环里手动写回去
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # ========== 6. 从ckp恢复状态 ==========
    # 把第 2 节读到的断点内容装回模型和优化器：从断点停下的那一轮、那一步接着训
    start_epoch, start_step = 0, 0             # 从头训时的起点：第 0 轮、第 0 步
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']        # 0 起始的轮数
        start_step = ckp_data.get('step', 0)   # 那一轮已经训到的步数

    # ========== 7. 编译和分布式包装 ==========
    # 顺序不能反：先恢复状态（第 6 节），再穿外衣。包过之后参数名会带上前缀，断点就对不上了
    if args.use_compile == 1:
        model = torch.compile(model)           # 让 torch 把模型编译成跑得更快的版本，用法不变
        if is_main:
            print('torch.compile enabled')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])  # 反向传播时自动把各张卡的梯度加总取平均

    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        # ---- 8.1 准备这一轮的数据 ----
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)     # 多卡：让每轮的打乱结果随轮数变化，不调的话每轮顺序都一样
        setup_seed(args.seed + epoch)          # 每轮开头重设种子：这一轮的打乱顺序只由 (seed, 轮数) 决定，可复现
        indices = torch.randperm(len(train_ds)).tolist()   # 0 ~ N-1 的一个随机排列，即本轮样本的先后顺序

        # 续训的恢复点若落在这一轮（epoch == start_epoch 且不是从第 0 步开始），要跳过已经训过的前 start_step 个 batch
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0   # 本轮要跳过的 batch 数，也就是本轮 step 的起点
        if train_sampler is not None:
            sample_indices = list(train_sampler)    # 多卡：只取分给本进程（本卡）的那部分样本下标
        else:
            sample_indices = indices               # 单进程：全量随机排列
        # 按 batch_size 把下标切成一个个 batch。"跳过前 skip 个 batch"等价于"丢掉最前面 skip*batch_size 个下标"
        sample_indices = sample_indices[skip * args.batch_size:]
        batches = [sample_indices[i:i + args.batch_size] for i in range(0, len(sample_indices), args.batch_size)]
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=args.num_workers, pin_memory=True)
        iters = len(batches) + skip    # 一个完整 epoch 的总步数。学习率按整轮的总步数来衰减，所以要把跳过的加回来
        if skip > 0 and is_main:
            print(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')

        # ---- 8.2 逐个 batch 训练 ----
        # step 从 skip+1 开始数：续训时接着上次的步数往下数，下面算学习率时才对得上
        start_time = time.time()
        for step, (input_ids, labels) in enumerate(loader, start=skip + 1):
            input_ids = input_ids.to(args.device)   # 形状 [batch_size, max_seq_len]
            labels = labels.to(args.device)         # 形状同上；pad 位置是 -100

            # (1) 学习率：没有调度器，每一步手动算出来再写回优化器
            global_step = epoch * iters + step      # 从训练开始累计的步数（每轮的 step 从 1 数起）
            total_steps = args.epochs * iters       # 整个训练一共多少步
            warmup_steps = max(1, int(args.warmup_ratio * total_steps)) if args.warmup_ratio > 0 else 0
            if warmup_steps > 0 and global_step <= warmup_steps:
                lr = args.learning_rate * global_step / warmup_steps   # 预热：从接近 0 线性升到 learning_rate
            else:
                angle = math.pi * (global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = args.learning_rate * (0.1 + 0.45 * (1 + math.cos(angle)))  # 余弦：从 learning_rate 平滑降到它的 0.1 倍
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # (2) 前向：把 input_ids 和 labels 一起喂给模型，交叉熵在模型内部算
            #     （用第 i 个位置的输出预测第 i+1 个 token，见 model_minimind.py 的 forward）
            with autocast_ctx:
                res = model(input_ids, labels=labels)
                loss = res.loss + res.aux_loss          # 交叉熵 + MoE 各专家的负载均衡损失（非 MoE 模型恒为 0）
                loss = loss / args.accumulation_steps   # 梯度累积：loss 先除以累积步数，累加起来的梯度才相当于大 batch 的平均值

            # (3) 反向：算梯度。fp16 时 scaler 会先把 loss 放大再反向；scaler 关闭时就等于 loss.backward()
            scaler.scale(loss).backward()

            # (4) 更新参数：每累积 accumulation_steps 个 batch 才做一次。
            #     step == iters 是为了本轮最后不足 accumulation_steps 的那几个 batch 也能更新一次，不浪费
            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)                              # 把被放大的梯度还原成真实数值
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)  # 梯度裁剪：总范数超过 grad_clip 就等比缩小
                scaler.step(optimizer)                                   # AdamW 用梯度更新参数（fp16 下梯度里有 inf/nan 则跳过这次）
                scaler.update()                                          # 根据这次有没有 inf/nan，调整下一轮的放缩倍数
                optimizer.zero_grad(set_to_none=True)                    # 清空梯度，开始下一轮累积

            # (5) 打日志
            if step % args.log_interval == 0 or step == iters:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps     # 乘回去，显示没有做累积缩放的真实 loss
                current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
                current_logits_loss = current_loss - current_aux_loss    # 只属于交叉熵的那部分
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - skip, 1) * (iters - step) // 60   # 平均每步耗时 × 剩余步数 = 本轮还要几分钟
                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
                if wandb:
                    wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

            # (6) 存盘：只有主进程做
            if (step % args.save_interval == 0 or step == iters) and is_main:
                model.eval()   # 原脚本如此：存之前切到 eval、存完切回 train。保存的是参数数值，和这两个模式无关
                moe_suffix = '_moe' if lm_config.use_moe else ''
                # ① 权重文件：推理和下一阶段训练加载的就是它。只存参数，转成 fp16 体积减半
                ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
                # 剥外衣：DDP 包过的模型参数名带 "module." 前缀，torch.compile 包过的带 "_orig_mod."。
                # 不剥掉的话，存出来的参数名和原始模型对不上，eval_llm.py 用 strict=True 加载会直接报错
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                state_dict = raw_model.state_dict()
                torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
                # ② 断点文件：只给 --from_resume 1 续训用。光有权重不够，还要带上优化器状态和"训到哪了"
                resume_path = f'../checkpoints/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
                os.makedirs('../checkpoints', exist_ok=True)
                wandb_id = None
                if wandb:
                    if hasattr(wandb, 'get_run'):          # swanlab
                        run = wandb.get_run()
                        wandb_id = getattr(run, 'id', None) if run else None
                    else:                                  # wandb
                        wandb_id = getattr(wandb, 'id', None)
                resume_data = {
                    'model': {k: v.cpu() for k, v in raw_model.state_dict().items()},  # fp32 原样存，所以比权重文件大得多
                    'optimizer': optimizer.state_dict(),   # AdamW 的动量等状态
                    'epoch': epoch,                        # 0 起始的轮数
                    'step': step,                          # 这一轮训到了第几步
                    'world_size': dist.get_world_size() if is_ddp else 1,
                    'wandb_id': wandb_id,
                    'scaler': scaler.state_dict(),
                }
                resume_tmp = resume_path + '.tmp'
                torch.save(resume_data, resume_tmp)
                os.replace(resume_tmp, resume_path)        # 先写临时文件、写完再改名：写到一半被打断也不会留下坏的断点
                model.train()
                del state_dict, resume_data
                torch.cuda.empty_cache()                   # 把缓存着的显存还给显卡

            del input_ids, labels, res, loss               # 及时释放这一步的中间结果（尤其是很大的 logits），省显存

    # ========== 9. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()                         # 等所有进程都训练完
        dist.destroy_process_group()           # 释放进程组

    # ========== 附：拿 prompt 续写一句看看（原脚本没有这一步，只是为了把 quick 验证的闭环走完） ==========
    # 给模型 bos + 一段话，它就顺着往后编。eval_llm.py 评测 pretrain 权重时用的也是这种输入。
    # 快速验证只喂了很少的数据，输出基本是乱码——这里只用来说明"权重是好的、能生成"。
    if is_main:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        raw_model.eval()
        for text in prompt:
            input_ids = tokenizer(tokenizer.bos_token + text, return_tensors="pt").to(args.device)["input_ids"]
            output_ids = raw_model.generate(inputs=input_ids, max_new_tokens=32, do_sample=True, eos_token_id=tokenizer.eos_token_id)
            print(f'\nprompt: {text}')
            print('续写: ' + tokenizer.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True))
