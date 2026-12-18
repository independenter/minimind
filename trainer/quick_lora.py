# quick_lora.py —— train_lora.py 的「拆开版」，从上往下读一遍就是 LoRA 微调的完整流程。
#
# 和原脚本的关系：
#   · 步骤顺序、每一步的逻辑都与 train_lora.py 一一对应，1~10 节的标题也相同（它比 SFT 多一节，
#     把"数据"单独放到了第 6 节），方便两份对照着看；
#   · 原脚本封装在 trainer_utils.py 里的工具函数（Logger、is_main_process、init_distributed_mode、
#     setup_seed、resolve_dtype、init_model、get_lr、lm_checkpoint、SkipBatchSampler）和 train_epoch()，
#     这里全部摊开写进主流程；
#   · 训练循环和 quick_sft.py 几乎一样，差别在三处：
#       ① 模型：先穿 LoRA"外挂"（apply_lora），再冻结除 LoRA 外的全部参数；
#       ② 优化器：只把 LoRA 参数交给 AdamW，梯度裁剪也只裁 LoRA 参数；
#       ③ 存盘：只存 LoRA 那一小部分（约 0.8MB），不是全量权重（约 138MB）。
#
# 运行方式（必须在 trainer/ 目录下执行，脚本里的路径都是 ../xxx 这种相对路径）：
#   python quick_lora.py
# 注意两点：
#   · 数据默认是 ../dataset/lora_medical.jsonl（与原脚本同名，方便对照）。仓库不带这份医疗数据，
#     要按 README 下载，或 --data_path 换成任何一个 SFT 格式的 jsonl；
#   · 默认在 ../out/full_sft_768.pth 上练（--from_weight full_sft）。没有这个权重就先跑 SFT，
#     或改 --from_weight pretrain 拿预训练权重试。
# 产出的权重名默认 lora_quick（原脚本默认 lora_medical，加 quick 是防止覆盖你已训好的同名文件）。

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
from model.model_lora import save_lora, apply_lora   # LoRA 结构与保存，见 model/model_lora.py，下面第 5 节有逐行解释
from dataset.lm_dataset import SFTDataset

warnings.filterwarnings('ignore')

# 训练完拿它让模型按对话模板回答一句，看看 LoRA 的效果（见文件末尾）。
# 默认数据是医疗问答，所以提示词也问一句健康相关的话，风格对口
prompt = [
    [{"role": "user", "content": "我最近总是头晕，应该怎么办？"}],
]


# 整个文件只保留这一个函数：它在"训练开始前"和"每一轮开始前"各调用一次。
def setup_seed(seed):
    # 固定各处的随机数种子，让"LoRA 模块的初始权重"和"每轮的数据打乱顺序"都可以复现
    random.seed(seed)                            # Python 自带的 random
    np.random.seed(seed)                         # numpy
    torch.manual_seed(seed)                      # torch（CPU）
    torch.cuda.manual_seed(seed)                 # 当前这张 GPU
    torch.cuda.manual_seed_all(seed)             # 所有 GPU
    torch.backends.cudnn.deterministic = True    # 让 cuDNN 只用结果固定的算法
    torch.backends.cudnn.benchmark = False       # 关掉"每次自动挑最快算法"


if __name__ == "__main__":
    # 这层保护的用处：Windows 下 DataLoader 一旦开子进程（--num_workers > 0），子进程会重新导入本文件，
    # 没有保护的话每个子进程都会把下面的训练从头再跑一遍。

    # ---------- 命令行参数：名字、含义与 train_lora.py 完全一致 ----------
    # 默认值换成「快速验证」档：1 轮 + 小 batch + 每步打日志。
    # lora_rank 16：LoRA 的"低秩"维度，直接决定新学参数的多少（见第 5 节的算术）。
    # learning_rate 1e-4：比 SFT（1e-5）大一个数量级——LoRA 每步只动很少的参数，学习率可以大一些
    parser = argparse.ArgumentParser(description="MiniMind LoRA Fine-tuning")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument("--lora_rank", default=16, type=int, help="LoRA rank")
    parser.add_argument("--lora_alpha", default=None, type=float, help="LoRA alpha（默认等于 rank，即 scaling=1）")
    parser.add_argument("--lora_name", type=str, default="lora_quick", help="LoRA权重名称(如lora_identity/lora_medical等)")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="初始学习率")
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
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/lora_medical.jsonl", help="LoRA训练数据路径")
    parser.add_argument('--from_weight', default='full_sft', type=str, help="基于哪个权重训练，默认full_sft")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-LoRA", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    # 原脚本调 init_distributed_mode()，这里摊开写。注意：LoRA 原脚本写死种子 42，没有 --seed 参数
    rank = int(os.environ.get("RANK", -1))       # 进程编号，-1 表示不是 torchrun 启动的
    local_rank = 0
    if rank != -1:                               # 多卡：建立进程组
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
    is_ddp = dist.is_initialized()
    rank = dist.get_rank() if is_ddp else 0
    is_main = rank == 0
    setup_seed(42 + rank)                        # 原脚本如此：写死 42，多卡时每个进程 +rank 错开

    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    # 断点按 lora_name 存（../checkpoints/lora_quick_768_resume.pth），不是 save_weight
    ckp_data = None
    if args.from_resume == 1:
        moe_suffix = '_moe' if lm_config.use_moe else ''
        resume_path = f'../checkpoints/{args.lora_name}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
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
        wandb_run_name = f"MiniMind-LoRA-{args.lora_name}-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LR-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)

    # ========== 5. 定义模型、应用LoRA、冻结非LoRA参数 ==========
    # 原脚本调 init_model(lm_config, args.from_weight)，摊开：加载分词器、建模型、加载基座权重。
    # LoRA 从 full_sft 这样的"全会"权重出发，只微调一小部分参数去适配一个垂直场景（这里是医疗问答）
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
    model = model.to(args.device)

    # ---- 给模型穿 LoRA 外挂（model/model_lora.py 的 apply_lora）----
    # LoRA 的思路：原权重 W 一个都不动，给选中的 Linear 并联一条"低秩小路"：
    #     输出 = 原来的 W·x  +  (B·A)·x × scaling
    #   A 是 [rank→in 的映射]（nn.Linear(in, rank)），B 是 [rank→out]（nn.Linear(rank, out)）。
    #   rank=16 远小于 768，所以要学的新参数极少；
    #   A 用高斯(0, 0.02)初始化、B 全 0 ⇒ 一开始 B·A=0，模型行为和基座完全一样，再从基座出发慢慢学出偏移量。
    #   scaling = lora_alpha / rank；lora_alpha 不传时取 rank，即 scaling=1（B·A 原样加上去）。
    # apply_lora 的三步（model_lora.py）：
    #   ① 遍历模型全部子模块，只挑"输入维度==输出维度"的 nn.Linear——在 MiniMind 里就是每层注意力
    #      的 q_proj（768→768）和 o_proj（768→768），8 层 × 2 = 16 个模块；
    #      mlp 的 up/down 投影（768→2048、2048→768）不是方阵，不会被挑中；
    #   ② 每个挑中的模块挂一个 module.lora = LoRA(...)；
    #      16 个模块 × (768×16 + 16×768) = 16 × 24,576 = 393,216 个新参数，只占全模型的 0.6%；
    #   ③ 把 module.forward 换成"原 forward(x) + lora(x)"。闭包里用 layer1=original_forward、layer2=lora
    #      显式绑定，这是 Python 的经典防御：直接引用外层循环变量的话，所有模块都会共享最后一个 lora。
    apply_lora(model, rank=args.lora_rank, lora_alpha=args.lora_alpha)

    # ---- 参数统计：LoRA 到底新增了多少参数 ----
    total_params = sum(p.numel() for p in model.parameters())
    lora_params_count = sum(p.numel() for name, p in model.named_parameters() if 'lora' in name)
    if is_main:
        print(f"LLM 总参数量: {total_params / 1e6:.3f} M")
        print(f"LoRA 参数量: {lora_params_count / 1e6:.3f} M")
        print(f"LoRA 参数占比: {lora_params_count / total_params * 100:.2f}%")

    # ---- 冻结：这一轮只训 LoRA 那一小撮 ----
    # 名字里带 lora 的 requires_grad=True 并收进 lora_params；其余全部 False。
    # 不训的参数前向照常、反向不产生梯度、优化器也碰不到它们——"只训 0.6%"就是这么实现的。
    # 基座权重保持原样，这就是 LoRA 不破坏原模型能力的原因
    lora_params = []
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True
            lora_params.append(param)
        else:
            param.requires_grad = False

    # ========== 6. 定义数据和优化器 ==========
    # 数据格式与 quick_sft.py 第 5 节的 SFTDataset 完全相同（对话模板 + 只监督 assistant 段），细节看那份注释
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if is_ddp else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    # 关键差异：优化器只拿 lora_params。基座参数不在优化器里，就算哪里漏了梯度它也不会被更新
    optimizer = optim.AdamW(lora_params, lr=args.learning_rate)

    # ========== 7. 从ckp恢复状态 ==========
    # 注意 strict=False：断点里存的是"基座+LoRA"的完整权重。如果这次换了 --lora_rank，
    # LoRA 那部分的形状对不上，strict=True 会直接报错；strict=False 则加载对得上的、跳过对不上的
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'], strict=False)
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)

    # ========== 8. 编译和分布式包装 ==========
    if args.use_compile == 1:
        args.use_compile = 0
        if is_main:
            # apply_lora 是直接替换 module.forward 的"猴补丁"（monkey-patch），torch.compile 追踪不了
            # 这种动态替换的图，硬编译会出错或静默失效，所以原脚本在这里强制关掉
            print('[LoRA] monkey-patch forward 与 torch.compile 不兼容，use_compile 已自动关闭')
    if is_ddp:
        model = DistributedDataParallel(model, device_ids=[local_rank])

    # ========== 9. 开始训练 ==========
    # 循环体与 quick_sft.py 第 8 节几乎逐行相同，只有两处差异（下面有行内注释标出）：
    #   梯度裁剪只裁 lora_params；存盘只存 LoRA 权重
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
        for step, (input_ids, labels) in enumerate(loader, start=skip + 1):
            input_ids = input_ids.to(args.device)
            labels = labels.to(args.device)

            # (1) 学习率（同 quick_sft.py：预热 + 余弦，每步手动写回）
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

            # (2) 前向：q_proj 的 forward 已被换成"原 forward + lora forward"，
            #     梯度会自动流进 lora 的 A/B（基座参数 requires_grad=False，不会积累梯度）
            with autocast_ctx:
                res = model(input_ids, labels=labels)
                loss = res.loss + res.aux_loss
                loss = loss / args.accumulation_steps

            # (3) 反向
            scaler.scale(loss).backward()

            # (4) 更新参数。差异①：梯度裁剪只裁 lora_params——其余参数根本没有梯度，裁它们没有意义
            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # (5) 打日志
            if step % args.log_interval == 0 or step == iters:
                spend_time = time.time() - start_time
                current_loss = loss.item() * args.accumulation_steps
                current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
                current_logits_loss = current_loss - current_aux_loss
                current_lr = optimizer.param_groups[-1]['lr']
                eta_min = spend_time / max(step - skip, 1) * (iters - step) // 60
                if is_main:
                    print(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
                if wandb:
                    wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})

            # (6) 存盘。差异②：不存全量权重，只调 save_lora 存 LoRA 的 A/B 张量
            if (step % args.save_interval == 0 or step == iters) and is_main:
                model.eval()
                moe_suffix = '_moe' if lm_config.use_moe else ''
                # save_lora（model_lora.py）遍历所有带 .lora 的模块，把 B.weight 存 fp16、A.weight 存 fp32
                # 拼成 {模块名.lora.A.weight: ...} 这样的字典存盘，约 0.8MB（对照全量权重约 138MB）。
                # 推理时它是"基座全量权重 + load_lora 两件套"合起来用的；要合成一个文件用 merge_lora
                lora_save_path = f'{args.save_dir}/{args.lora_name}_{lm_config.hidden_size}{moe_suffix}.pth'
                save_lora(model, lora_save_path)
                # 断点照旧存"基座+LoRA"完整状态（state_dict 里会带上 lora.* 的键），供续训
                raw_model = model.module if isinstance(model, DistributedDataParallel) else model
                raw_model = getattr(raw_model, '_orig_mod', raw_model)
                resume_path = f'../checkpoints/{args.lora_name}_{lm_config.hidden_size}{moe_suffix}_resume.pth'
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
                del resume_data
                torch.cuda.empty_cache()

            del input_ids, labels, res, loss

    # ========== 10. 清理分布进程 ==========
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()

    # ========== 附：按对话模板生成一句看看（原脚本没有这一步，只是为了把 quick 验证的闭环走完） ==========
    # 注意：这里的 model 内存里还穿着 LoRA（forward 已被换过），所以能直接生成；
    # 但存盘的 lora_quick_768.pth 只有 LoRA 部分，换一个进程想用它，必须"加载基座 + load_lora"两步，
    # 或者用 merge_lora 把 B·A 乘出来加进基座权重、合成一个新文件。仓库里有两个现成例子：
    # scripts/convert_model.py（通用转换）和 chsm_install/merge_chsm_lora.py（你自己写的那份）。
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
