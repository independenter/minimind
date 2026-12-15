# Minimind 学习笔记（修正版）—— 从 0 训练一个"小"模型

> 基于仓库 `jingyaogong/minimind` 当前 `master` 源码逐行核对后修订。
> 原文：腾讯云开发者社区 ｜ 项目地址：https://github.com/jingyaogong/minimind
> 本版相对原 `Learn.md` 的改动集中在：**版本口径、路径与命令、评测方式、文件职责、学习顺序、Todo 清单**六处，文末附「修订对照表」。

---

## 〇、先说清楚：这份笔记对应哪个版本

原笔记写的是 **2500 万参数 / GPT-3 的 1/7000**，那是 2024 年首版 MiniMind（约 25M）的口径。当前 `master` 已经是 **minimind-3**（2026.04 发布），对齐 Qwen3 生态：

| 模型 | 参数量 | 词表 | 层数 | hidden | heads (Q/KV) |
| --- | --- | --- | --- | --- | --- |
| minimind-3 (Dense) | **64M** | 6400 | 8 | 768 | 8 / 4 |
| minimind-3-moe | **198M-A64M**（总 198M，激活 64M） | 6400 | 8 | 768 | 8 / 4 |

**「3 块钱 + 2 小时」的准确口径**（README 第 42 行原话）：
> 「2 小时」指 **SFT 阶段在单张 NVIDIA 3090 上跑完 1 epoch** 的实测耗时，「3 块钱」指对应时段的 GPU 租用成本。

不是整个 pretrain + SFT 全流程，也不是全量数据。默认跑的是 `*_mini.jsonl` 小数据，目的就是快速复现链路。

---

## 一、Minimind 是什么

- 一个 **Decoder-only、64M 参数**（MoE 版 198M-A64M）的小型语言模型
- **不依赖 `Trainer` / `trl` / `peft` 的训练抽象**：模型结构、前向、loss、训练循环、学习率、梯度累积、混合精度、DDP、断点续训、自回归 `generate` 全部手写
- **借壳**：`MiniMindForCausalLM` 继承 `PreTrainedModel + GenerationMixin`，tokenizer 与 `chat_template` 走 `transformers`，因此能被 `AutoModelForCausalLM.from_pretrained` / llama.cpp / vllm / ollama 接住
- 定位是**全阶段开源复现的教学项目**：从预训练一路到 SFT / LoRA / 蒸馏 / DPO / PPO / GRPO / Agent RL

### 全项目最核心的一行代码

`model/model_minimind.py:250` 的 forward：

```python
x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
```

手动错一位对齐：位置 t 的隐状态预测位置 t+1 的 token，`-100` 的位置不计损失。**所有训练阶段都建立在这一行上**，变的只是"哪些位置填 -100"和"loss 怎么加权"。开 MoE 时额外加 `aux_loss`（路由负载均衡，系数 5e-4），训练脚本里统一是 `loss = res.loss + res.aux_loss`。

---

## 二、软硬件配置

### 2.1 作者基准

| 项目 | 配置 |
| --- | --- |
| GPU | NVIDIA 3090 单卡（24 GB） |
| 口径 | SFT 1 epoch ≈ 2 小时 ≈ 3 元 |

### 2.2 笔记复现环境

| 项目 | 配置 |
| --- | --- |
| 云主机 | ModelScope 免费阿里云 PAI-DSW 实例（36 小时额度，本次约耗 4 小时） |
| CPU / 内存 | 8 核 + 32 GB |
| GPU | NVIDIA A10，24 GB |
| 系统 / CUDA | Ubuntu 22.04 / CUDA 12.1 |
| Python | 3.10.16（Miniconda 虚拟环境） |

> 实测：64M 模型 + `max_seq_len=340/768` + bf16，A10 24G 完全够；显存紧张时优先调小 `--batch_size` 并同步调大 `--accumulation_steps`（等效 batch 不变），再考虑降 `--max_seq_len`。

### 2.3 本机实际约束：RTX 2060 / 12 GB（**全文所有命令都按这个前提给**）

| 约束 | 具体表现 | 对策 |
| --- | --- | --- |
| Turing 架构**无原生 bf16** | 启动打印 `NVIDIA GeForce RTX 2060 不原生支持 bfloat16，已回退为 float16` —— `resolve_dtype()` 的正常降级，**不是报错**；`GradScaler(enabled=(dtype=='float16'))` 会自动接管 | 不用改代码；可显式 `--dtype float16` 少看一行日志 |
| 无 FlashAttention | SDPA 走 math / mem-efficient 路径，attention 矩阵实体化，同显存下比 Ampere+ 更容易 OOM | 主要靠降 `--batch_size` 和 `--max_seq_len` |
| 12 GB 实际可用 ≈ 11.5 GiB | 实测 OOM 时 `total: 12384337920`，`free: 151 MiB`，申请 232 MiB 失败 | 每次跑前 `nvidia-smi` 清残留进程 |
| 双模型阶段（蒸馏 / DPO / PPO / GRPO / Agent） | student+teacher 或 policy+ref 同驻，显存直接翻倍 | 见「快速验证模式」与 3.2 的显存账 |

**单模型显存账（fp16，64M）**：权重 ≈128 MB + 梯度 ≈128 MB + AdamW 的 fp32 状态（exp_avg + exp_avg_sq，2×64M×4）≈512 MB ≈ **768 MB 起步**；真正的大头是 `[B, L, V]` 的 logits —— `B=32, L=340, V=6400` 单份就 ≈132 MiB，蒸馏 / DPO 里要同时活 4~8 份。

**三条铁律（每次开跑前照做）**：

```bash
nvidia-smi                                              # 确认没有残留的 eval_llm / web_demo / 上一个 python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 缓解缓存碎片
# OOM 时优先降 --batch_size，再降 --max_seq_len；不要先动模型结构
```

> 附录 A 的"保真复现"命令都给了 2060 可用的 batch；只想**快速学懂流程**请直接看「快速验证模式」一章，别用默认参数硬跑。

---

## 三、环境准备

### 3.1 Conda

```bash
git clone https://github.com/jingyaogong/minimind.git && cd minimind

conda create --name minimind python=3.10.16
conda init
conda activate minimind

pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

### 3.2 uv（更快）

```bash
git clone https://github.com/jingyaogong/minimind.git && cd minimind

curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

uv python install 3.10.16
uv venv --python 3.10.16 && source .venv/bin/activate

# 需要 CUDA 版 torch 时，先装官方 wheel 再装其余依赖
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple
```

### 3.3 命令对照

| Conda | uv |
| --- | --- |
| `conda create -n minimind python=3.10.16` | `uv venv --python 3.10.16` |
| `conda init` | 不需要 |
| `conda activate minimind` | `source .venv/bin/activate` |
| `pip install -r requirements.txt` | `uv pip install -r requirements.txt` |

> `requirements.txt` 里 `torch` 是**注释掉**的，需按自己的 CUDA 版本单独装；`transformers==4.57.6` 已固定。

---

## 四、数据下载（修正：默认不需要 20 GB）

完整数据集 `gongjy/minimind_dataset` 约 20+ GB，**但当前仓库两阶段默认只需要两个 mini 文件**（README 第 326 行）：

```bash
# 只下这两个就能复现 MiniMind Zero 对话模型
modelscope download --dataset gongjy/minimind_dataset \
  --include 'pretrain_t2t_mini.jsonl' 'sft_t2t_mini.jsonl' --local_dir ./dataset

# 想跑完整链路再拉全量
# modelscope download --dataset gongjy/minimind_dataset --local_dir ./dataset
```

| 阶段 | 默认文件 | 格式 |
| --- | --- | --- |
| Pretrain | `pretrain_t2t_mini.jsonl` | `{"text": "..."}` |
| Full SFT | `sft_t2t_mini.jsonl` | `{"conversations": [{"role","content",...}]}` |
| LoRA | `lora_medical.jsonl` / `lora_identity.jsonl` / `lora_exam.jsonl` | 同 SFT |
| DPO | `dpo.jsonl` | `{"chosen": [...], "rejected": [...]}` |
| PPO / GRPO | `rlaif.jsonl` | 只给 prompt，**不给答案**，RL 现场采样 |
| Agent RL | `agent_rl.jsonl` / `agent_rl_math.jsonl` | 多轮工具调用轨迹 + `gt` |

---

## 五、两阶段训练（命令已修正：必须 `cd trainer`）

`trainer/` 与 `scripts/` 下的默认路径全是 `../dataset`、`../out`、`../model`、`../checkpoints`，**在仓库根目录直接 `python train_pretrain.py` 会找不到文件**。

```bash
cd trainer

# ① 预训练：随机初始化，全 token 监督，学会"续写"
python train_pretrain.py

# ② 全参数 SFT：加载 pretrain，只算 assistant 段 loss，学会"对话"
python train_full_sft.py

cd ..
```

### 5.1 两个阶段到底差在哪

| | `train_pretrain.py` | `train_full_sft.py` |
| --- | --- | --- |
| `from_weight` | `none`（随机初始化） | `pretrain` |
| 数据 | `PretrainDataset`：`<bos> + text + <eos>`，除 pad 外**全 token 算 loss** | `SFTDataset`：`apply_chat_template` 渲染，只有命中 `<\|im_start\|>assistant\n` 到 `<\|im_end\|>\n` 之间才填真实 label |
| lr / bs / accum | `5e-4` / 32 / 8 | `1e-5` / 16 / 1 |
| `max_seq_len` | 340 | 768 |
| 产物 | `out/pretrain_768.pth` | `out/full_sft_768.pth` |

**两个脚本的训练循环几乎是逐行相同的**（`get_lr` → autocast → `loss/accum` → `scaler.backward` → clip → step → 存权重）。本质区别全在 `dataset/lm_dataset.py` 的 labels 掩码里 —— 这也是原笔记第六节「微调模型明显更强」的根本原因。

> 实测一条两轮样本：`SFTDataset` 里总 27 个 token，参与 loss 的只有 15 个，被监督的文本正是 `\n\n\n\n你好！有什么可以帮你的？<|im_end|>\n`。user 的问题、system、tool 返回**完全不产生梯度**。

> ⚠️ `chat_template` 与 `generate_labels` 是强耦合的：模板一改，匹配串失效，labels 全变 `-100`，loss 直接 NaN。别手改 `tokenizer_config.json` 里的模板。

### 5.2 "自适应思考"不需要单独阶段

`SFTDataset.post_processing_chat` 有 80% 概率删掉空的 `\n\n\n\n`，同一批数据里既有「直接回答」也有「先思考」。所以**不需要 `train_reason.py`**（当前版本已移除），思考能力就下沉在 SFT 数据增广里。

### 5.3 产物与命名规律

```
out/
├── pretrain_768.pth      # fp16
├── full_sft_768.pth      # fp16，★ 后面所有分支的公共起点
├── full_sft.log / sft.log / train.log
```

权重名由代码自己拼：`{save_dir}/{save_weight}_{hidden_size}[_moe].pth`
（`--use_moe 1` 时多一个 `_moe` 后缀）。两个 `.pth` 体积一致，说明**结构相同，只是权重不同**。

> 除 `train_pretrain.py` 外，**所有训练脚本的 `--from_weight` 默认都是 `full_sft`**。你现在手上这两个权重，已经足够作为后续所有分支的起点，不用回头重训。

---

## 六、效果评测（整节重写：`eval_model.py` 已不存在）

### 6.0 先确认训练没崩

```bash
tail -n 5 out/full_sft.log
```

看三点：**loss 无 NaN**、**从高往低走**、**lr 衰减到 1e-6 量级**（SFT 初始 1e-5，余弦终点是 0.1×lr）。最后一行 lr 还是 1e-5 → epoch 没跑完。

### 6.1 命令行冒烟测试（最关键一条）

**必须回到仓库根目录**（`eval_llm.py` 用 `./out`、`./model`）：

```bash
echo 0 | python3 eval_llm.py --weight full_sft --max_new_tokens 256
```

`echo 0` 是喂给交互菜单的 `[0] 自动测试`，连跑 8 个固定中文 prompt。想自己聊就去掉 `echo 0`，进去输 `1`。

这条命令一次验完四件事：
1. `AutoTokenizer.from_pretrained('model')` 命中本地词表（**不发任何网络请求**）
2. `MiniMindForCausalLM(...)` + `load_state_dict(..., strict=True)` —— 权重键和形状必须完全对得上，最硬的一层校验
3. `apply_chat_template(..., add_generation_prompt=True)` 补上与 SFT 训练完全一致的前缀
4. 自回归采样 + `TextStreamer` 流式输出 + `tokens/s`

> 显式写法：`python3 eval_llm.py --load_from model --save_dir out --weight full_sft --hidden_size 768 --num_hidden_layers 8 --use_moe 0`
>
> ⚠️ **`--load_from` 是「tokenizer / 模型来源目录」，不是权重文件路径**。写成 `--load_from out/pretrain_768.pth` 会被 transformers 当成 HuggingFace repo id 去联网拉 `tokenizer_config.json`，在无外网机器上刷 `huggingface.co/... Network is unreachable` 并重试 5 次。权重文件由 `--save_dir` + `--weight` + 结构参数自己拼出来，不用手动指。

### 6.2 和 pretrain 对照，证明 SFT 真的生效

```bash
echo 0 | python3 eval_llm.py --weight pretrain --max_new_tokens 128
```

`eval_llm.py` 里有专门分支：`if 'pretrain' in args.weight:` → `inputs = tokenizer.bos_token + prompt`，**不套 chat_template**。

| 权重 | 预期腔调 |
| --- | --- |
| `pretrain` | 接着问题往下编，像作文续写，不回答，常常不主动收尾（所以把 `max_new_tokens` 压到 128） |
| `full_sft` | 以「我是…」开头作答，能收尾，带角色感 |

**这个对照比看 loss 数字更直观**：SFT 的全部改动就在模板 + 掩码，输出差不多就说明指令微调没起作用。

> 每轮 `setup_seed(random.randint(...))` + `do_sample=True`，结果不可复现。想让两次接近，加 `--temperature 0.01`（不能设 0，源码会拒绝）。

### 6.3 定量：算一份能写进表格的 loss / PPL

`eval_llm.py` 不给任何数字。在仓库根目录粘贴这段，复用 `SFTDataset` 保证与训练同口径：

```bash
python3 - <<'PY'
import math, torch, torch.nn.functional as F
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Subset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import setup_seed

tok = AutoTokenizer.from_pretrained('./model')
cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

setup_seed(42)
ds = SFTDataset('./dataset/sft_t2t_mini.jsonl', tok, max_length=768)
batches = list(DataLoader(Subset(ds, range(min(200, len(ds)))), batch_size=4))
# 物化一次，两个权重用完全相同的样本，避免 20%/80% 随机增广污染对比

def score(w):
    m = MiniMindForCausalLM(cfg)
    m.load_state_dict(torch.load(f'./out/{w}_768.pth', map_location='cpu'), strict=True)
    m = m.half().to(dev).eval()
    s, n = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            x, y = x.to(dev), y.to(dev)
            logits = m(x).logits[:, :-1, :].float()
            tgt = y[:, 1:]
            s += F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 tgt.reshape(-1), ignore_index=-100,
                                 reduction='sum').item()
            n += (tgt != -100).sum().item()
    return s / n, math.exp(s / n), n

for w in ['pretrain', 'full_sft']:
    l, p, n = score(w)
    print(f'{w:10s}  loss={l:.4f}  ppl={p:.2f}   (supervised tokens={n})')
PY
```

**怎么读**：`full_sft` 应明显低于 `pretrain`。两者接近甚至反超，优先怀疑：权重是旧 epoch 的、`chat_template` 被改过、训练只跑了极少 step。

**口径限制**：用的是训练语料，属 in-sample，只能做**相对诊断**。要真泛化，另备一份没参与训练的 `dataset/holdout.jsonl`（同格式），把路径换掉即可。

### 6.4 按需要再往上加

| 目的 | 命令 | 备注 |
| --- | --- | --- |
| 多轮 + 自适应思考 | `python3 eval_llm.py --weight full_sft --historys 4 --open_thinking 1 --max_new_tokens 512` | `--historys` 必须偶数（一轮 = user + assistant 两条） |
| Tool Call | `cd scripts && python3 eval_toolcall.py --weight full_sft` | 默认 `../model` / `../out`，**必须在 scripts/ 下跑**；内置 8 个 mock 工具，解析 `<tool_call>` 并执行 |
| WebUI | `cd scripts && streamlit run web_demo.py` | 需要先转成 transformers 格式目录（见 6.5） |
| OpenAI 兼容 API | `cd scripts && python3 serve_openai_api.py` + `python3 scripts/chat_api.py` | 接 Dify / OpenWebUI / FastGPT |
| 标准榜单 | `lm_eval --model hf --model_args pretrained="./minimind-3",dtype=auto --tasks ceval-valid --apply_chat_template --trust_remote_code` | 走 `lm-evaluation-harness` |

### 6.5 Transformers 格式是另一条分支的入口

`web_demo.py` / `serve_openai_api.py` / `sglang` / `lm_eval` **只吃 Transformers 格式**（`AutoModelForCausalLM.from_pretrained`）；`ollama` / `llama.cpp` 还要再转成 GGUF（见 6.7）。所以 `.pth` 得先转：

```bash
cd scripts && python3 convert_model.py   # 硬编码 ../out/full_sft_768.pth → ../minimind-3/
# web_demo 只扫描 scripts/ 自身的子目录，必须把转换结果复制进来
cp -r ../minimind-3 ./minimind-3
cd ..
python3 eval_llm.py --load_from ./minimind-3
```

> **别拿 `lm_eval` 当验收标准**：64M 模型在 ceval / cmmlu 这类选择题上本来就贴着随机下界，README 自己注明小于约 3–5 个百分点的差异没有统计意义。它的用途是横评，不是判断「我这次训练成没成」。

### 6.6 最小验收清单

参数量打印 ≈64M ✅ → 8 个 prompt 都能成句并收尾 ✅ → pretrain 是续写腔、full_sft 是回答腔 ✅ → full_sft 的 loss 明显更低 ✅。四条过了，链路就是通的。

### 6.7 第三方推理引擎怎么接住：vLLM / llama.cpp / Ollama

**为什么能接住**：`minimind-3` 对齐 Qwen3 生态（词表、`chat_template`、GQA），`MiniMindConfig.model_type = "minimind"`，转换时用 `register_for_auto_class` 把 `auto_map` 写进 `config.json`。但三种引擎吃的格式不同，**`.pth` 谁都接不住**：

| 引擎 | 直接吃 | 前置转换 | 本机入口 |
| --- | --- | --- | --- |
| vLLM | Transformers 目录 | `convert_model.py`；启动加 `--model-impl transformers` | `/data/repo/uv/venvs/vllm/bin/vllm` |
| llama.cpp | `.gguf` | Transformers 目录 → GGUF（转换器需打补丁） | `/opt/llama/bin/llama-cli`、`llama-server` |
| Ollama | `.gguf`（经 Modelfile） | 同上 + `ollama create` | 已装服务，v0.40.16 |

#### 6.7.1 共用第一步：先转 Transformers 格式

```bash
cd scripts && python3 convert_model.py   # ../out/full_sft_768.pth → ../minimind-3/
cd ..
```

换权重就改 `scripts/convert_model.py:129-134` 的 `lm_config` / `torch_path` / `transformers_path`（例如换成 `full_sft_quick`，或 MoE 时把 `use_moe=1`）。下面三个引擎都从这个目录出发。

#### 6.7.2 vLLM（OpenAI 兼容 API，端口 8998）

```bash
# 仓库 README 的写法；--model-impl transformers 对自定义 model_type 是必需的
vllm serve ./minimind-3 --model-impl transformers \
  --served-model-name minimind --port 8998

curl http://127.0.0.1:8998/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minimind","messages":[{"role":"user","content":"你有什么特长？"}]}'
```

本机还有一套 vLLM + llama.cpp 的服务化脚本（自动切到 `/data/repo/uv/venvs/vllm`，不用手动激活）：

```bash
cd /home_hdd/donghui/projects/github/github_project/vllm
python3 run.py --list-models
python3 install.py -m tinyllama       # 首次下载
python3 run.py -m tinyllama -p 8000   # 启动
python3 chat.py -m tinyllama          # 聊天验证
python3 test_api.py                   # API 冒烟
```

> ⚠️ 这个 wrapper 的 `run.py:_build_vllm_args` **没有**传 `--model-impl transformers`，直接拿它跑 `minimind-3` 会因自定义 `model_type` 失败；要么用上面的原生命令，要么在 wrapper 里补这个参数。`models.json` 里 `engine_hint="llama.cpp"` 的 GGUF 模型会自动走 `llama-server`。2060 12G 上 vLLM 会预分配显存，必要时加 `-g 0.6`。

#### 6.7.3 llama.cpp（本机已有运行时）

本机 `/opt/llama/bin/` 有 `llama-cli` / `llama-server` / `llama-quantize`；`github_project/llama.cpp/` 只有 `build_llama.sh`。**实际可用的转换脚本在另一份源码里**：`/home_hdd/donghui/projects/github/llama.cpp/convert_hf_to_gguf.py`。

你的 `minimind-3/config.json` 是 `Qwen3ForCausalLM` + `vocab_size=6400`，转换器认识 Qwen3 架构，但不认识 MiniMind 的 BPE 预分词，需要先在本机 `llama.cpp/conversion/base.py:1686` 打一个**限定条件**的补丁（不要无条件替换所有 `res is None`，否则会污染其他模型）：

```python
if res is None and self.hf_arch == "Qwen3ForCausalLM" and self.hparams.get("vocab_size") == 6400:
    # MiniMind-3 6400-token BPE: reuse the Qwen2 pre-tokenizer (see MiniMind README).
    res = "qwen2"
```

实测命令（GGUF 输出到已忽略的 `out/`，不会污染 git）：

```bash
cd /home_hdd/donghui/projects/github/llama.cpp

# 先 dry-run 验证，不写文件
/home_hdd/donghui/projects/github/minimind/.venv/bin/python convert_hf_to_gguf.py \
  /home_hdd/donghui/projects/github/minimind/minimind-3 \
  --outtype f16 --dry-run

# 正式转换
/home_hdd/donghui/projects/github/minimind/.venv/bin/python convert_hf_to_gguf.py \
  /home_hdd/donghui/projects/github/minimind/minimind-3 \
  --outtype f16 \
  --outfile /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf

# 可选量化
/opt/llama/bin/llama-quantize \
  /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf \
  /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-Q8_0.gguf Q8_0

# 命令行聊天
/opt/llama/bin/llama-cli -m /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf

# OpenAI 兼容服务（参数沿用本机 vllm/run.py 的调度格式）
/opt/llama/bin/llama-server \
  -m /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf \
  --host 0.0.0.0 --port 8998 -c 8192 -ngl 99 --no-mmap
```

##### yixiu（`full_sft_gmt` → GGUF）

`out/full_sft_gmt_768.pth` 是国密 GMT 语料继续 SFT 后的权重；下面把它转成名为 `yixiu` 的 GGUF。别名只体现在输出文件名，模型结构仍是 64M Dense MiniMind-3，复用 6.7.3 的 tokenizer 补丁。中间 Transformers 目录放在 `out/yixiu-64M`，`out/` 已被忽略。

1. `.pth` → Transformers（不改 `scripts/convert_model.py`，从 `scripts/` 下执行）：

```bash
cd /home_hdd/donghui/projects/github/minimind/scripts
../.venv/bin/python - <<'PY'
import convert_model
from model.model_minimind import MiniMindConfig

convert_model.lm_config = MiniMindConfig(
    hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False
)
convert_model.convert_torch2transformers(
    "../out/full_sft_gmt_768.pth",
    "../out/yixiu-64M",
)
PY
cd ..
```

2. Transformers → GGUF：

```bash
cd /home_hdd/donghui/projects/github/llama.cpp

# 先 dry-run 验证，不写文件
/home_hdd/donghui/projects/github/minimind/.venv/bin/python convert_hf_to_gguf.py \
  /home_hdd/donghui/projects/github/minimind/out/yixiu-64M \
  --outtype f16 --dry-run

# 正式转换，输出 out/yixiu-64M-F16.gguf
/home_hdd/donghui/projects/github/minimind/.venv/bin/python convert_hf_to_gguf.py \
  /home_hdd/donghui/projects/github/minimind/out/yixiu-64M \
  --outtype f16 \
  --outfile /home_hdd/donghui/projects/github/minimind/out/yixiu-64M-F16.gguf
```

3. `llama-cli` 启动（本机若报 `libllama-cli-impl.so` 找不到，先加 `LD_LIBRARY_PATH`）：

```bash
export LD_LIBRARY_PATH=/opt/llama/lib:${LD_LIBRARY_PATH:-}

# 交互式聊天
/opt/llama/bin/llama-cli \
  -m /home_hdd/donghui/projects/github/minimind/out/yixiu-64M-F16.gguf \
  -ngl 99 -c 4096 --no-mmap
```

单次问一句就直接退出：

```bash
/opt/llama/bin/llama-cli \
  -m /home_hdd/donghui/projects/github/minimind/out/yixiu-64M-F16.gguf \
  -ngl 99 -c 4096 --no-mmap \
  -p '请说明《GM/T 0002-2012 SM4分组密码算法》中“4 算法结构”的内容。' -n 512
```

> chat template 由 GGUF 元数据携带；若输出不按 `<|im_start|>` 模板走，回头检查转换时 tokenizer / `chat_template` 是否写全。这个补丁保存在本机 `llama.cpp` 仓库里，更新 llama.cpp 后可能需要重打。

#### 6.7.4 Ollama（服务已装，v0.40.16）

最省事——直接跑作者发布的现成模型：

```bash
ollama run jingyaogong/minimind-3
```

**但 `ollama run` 只接受模型名，不接受本地目录**：`ollama run ./minimind-3` 会报 `Error: invalid model name`。本地模型必须先 `ollama create` 注册成一个名字，再 `run` 这个名字。

本机还有第二个坑：`ollama create ... FROM .`（Safetensors 目录导入）会走 MLX 引擎，而本机是 **Linux x86_64 + Ollama 0.40.16**，`/usr/local/lib/ollama` 只有 `MLX_LICENSE` 而没有 MLX 动态库，于是报：

```text
importing safetensors model
Error: MLX runtime is not available: failed to load MLX dynamic library
```

所以本机走 **GGUF → Modelfile → create** 的路线。GGUF 已由 6.7.3 的命令生成在 `out/minimind-64M-3-F16.gguf`；Modelfile 只需一行 `FROM`，chat template 会随 GGUF 元数据带入：

```text
# scripts/minimind-3/Modelfile
FROM /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf
```

```bash
cd /home_hdd/donghui/projects/github/minimind/scripts
ollama create minimind-local -f minimind-3/Modelfile
ollama list                       # 应出现 minimind-local:latest
ollama run minimind-local "你好，你是谁？"

# Ollama 也暴露 OpenAI 兼容接口（默认端口 11434）
curl http://127.0.0.1:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"minimind-local","messages":[{"role":"user","content":"你有什么特长？"}]}'
```

> `ollama list` 已能看到 qwen3 / deepseek 等模型，说明服务在跑；MiniMind 要先 `ollama create` 或拉官方 tag 才会出现在列表里。若要自定义 system/template，再加 `SYSTEM` / `TEMPLATE`、`PARAMETER`，模板要与训练时的 `chat_template` 一致，否则标记对不上，回答会乱。

#### 6.7.5 怎么选

- 只想快速验证：`eval_llm.py` 或 `ollama run jingyaogong/minimind-3`。
- 要给 WebUI / Dify 提供 OpenAI API：vLLM（`--model-impl transformers`）或 `llama-server`。
- 要低显存 / CPU 离线跑：GGUF + llama.cpp 或 Ollama。

#### 6.7.6 本机已完成记录（2026-12-13）

这一条是把上面流程在本机真实跑通后的留档：

| 项目 | 结果 |
| --- | --- |
| 本机转换器 | `/home_hdd/donghui/projects/github/llama.cpp/convert_hf_to_gguf.py`，已按 6.7.3 打 MiniMind tokenizer 补丁（4 行，仓库内未提交） |
| GGUF | `out/minimind-64M-3-F16.gguf`，约 123 MB；`out/` 已被 `.gitignore` 忽略 |
| Modelfile | `scripts/minimind-3/Modelfile`，内容仅 `FROM /home_hdd/donghui/projects/github/minimind/out/minimind-64M-3-F16.gguf` |
| Ollama 模型 | `ollama create minimind-local -f minimind-3/Modelfile` 成功；`ollama list` 显示 `minimind-local:latest`，128 MB |
| 生成验证 | `ollama run minimind-local "你好，你是谁？"` 正常输出「我是minimind…」 |

> 注意：`minimind-3/` 和 `scripts/minimind-3/` 是当前工作区的本地转换目录，已被 `.gitignore` 忽略；`llama.cpp` 的补丁在**另一个仓库**，更新 llama.cpp 后要重新打。若以后想换权重（如 `grpo_quick`），从 `convert_model.py` 重新生成 Transformers 目录，再重复 6.7.3 → 6.7.4 即可。

### 6.8 traceback 里冒出 `torch/utils/_contextlib.py:121` 怎么办

调用 `model.generate(...)` 报错时，traceback 常会夹一行 torch 的 `decorate_context`（`_contextlib.py:121/123/124`，行号随版本变化）。**这不是错误原因**，而是「装饰器 + 上下文管理器」这层包装：

- `model/model_minimind.py:261` 的 `@torch.inference_mode()` 是装饰器工厂：调用被包装函数时，先进入 `with inference_mode():`，再执行原函数，退出时自动关掉。
- torch 的实现就是 `_contextlib.py` 里的 `decorate_context`：`with ctx_factory(): return func(*args, **kwargs)`（本机 121 行是函数定义，123–124 行是 `with` 和实际调用）。调用栈经过它，报错自然也会打上它。
- 读法：先看 traceback **最后一行**的错误信息，再从下往上找**第一个属于你自己代码的文件/行号**；库里的包装帧跳过。
- 想亲手搞懂这套机制，跑 `parts/python_decorator_context_demo.py`：前半段用纯 Python 复刻一个 `decorate_context`，后半段用真实的 `@torch.inference_mode()` 复现同样的库帧。

> 推理模式下产生的 tensor 不能拿去反传；`eval_llm.py` 只做生成，所以没问题。如果报 inference tensor / backward 相关错误，那是把生成结果拿去训练了，跟包装层无关。

---

## 七、Web 交互（Streamlit）

```bash
# 前置：先把 .pth 转成 Transformers 格式，并放到 scripts/ 下的子目录
cd scripts
python3 convert_model.py            # ../out/full_sft_768.pth → ../minimind-3/
cp -r ../minimind-3 ./minimind-3    # web_demo 只扫描 scripts/ 自己的子目录
streamlit run web_demo.py
```

启动后在浏览器打开对话界面，支持多轮、流式、思考过程与工具调用展示。

> 修正：原笔记写「自动扫描 scripts/ 下含权重的子目录」——更准确的说法是**扫描含 `.bin` / `.safetensors` / `.pt` / `model.safetensors.index.json` 的子目录**，且用 `AutoModelForCausalLM.from_pretrained` 加载，所以必须是转换后的 Transformers 格式，直接把 `out/*.pth` 放进去不会被识别。

**实测报错：`HFValidationError: Repo id ...: ''`**（不是网络问题，也不是权重损坏）：

- `scripts/web_demo.py:244-253` 只扫 `scripts/` 的子目录；找不到任何含权重文件的目录时，会放入占位项 `{"No models found": ["", "No models"]}`。
- `scripts/web_demo.py:257` 从占位项取出 `model_path = ""`。
- `scripts/web_demo.py:204` 把这个空字符串传给 `AutoModelForCausalLM.from_pretrained("")`，HuggingFace 把 `""` 当成非法 repo id，于是报 `HFValidationError: Repo id must use alphanumeric chars ...: ''`。

判断方法：侧栏 `Model` 显示 `No models found` 就是命中了占位分支；执行上面的 `convert_model.py` + `cp -r` 后应显示 `minimind-3`，错误随之消失。换其他权重（如 `grpo_quick`）同理：改 `scripts/convert_model.py:129-134` 的 `torch_path` / `transformers_path`，重新转换并复制到 `scripts/` 下。

---

## 八、总结与后续

- 受时间与成本限制，预训练与微调均只训练 1 个 epoch，模型表现一般 —— 不影响理解完整训练流程
- 当前进度：**pretrain + full_sft 已完成**，得到 `out/pretrain_768.pth` 与 `out/full_sft_768.pth`
- 后续按第九节路线推进，Todo 见**第十节**
- **在 2060 12G 上别用默认参数硬跑**：先读「快速验证模式」一章，用缩小数据 + `--epochs 1` 几分钟跑完每个阶段，学懂流程后再考虑保真训练

---

## 九、Python 文件职责速查表（按当前源码核对）

> 当前仓库共 **24 个 `.py`**（根目录 2 / `model/` 3 / `dataset/` 2 / `trainer/` 11 / `scripts/` 5 / `parts/` 1，含 2 个空 `__init__.py`）。
> 核心结论：**结构看 `model/`，数据看 `dataset/lm_dataset.py`，流程看 `trainer/train_*.py`，落地看 `scripts/` + 根目录 `eval_llm.py`。**

### 9.1 目录总览

```
minimind/
├── eval_llm.py      # 唯一的根目录脚本：命令行推理 / 人工评测
├── model/           # 模型结构 + 分词器（骨架）
├── dataset/         # Dataset 类 + .jsonl 语料
├── trainer/         # 各训练阶段脚本 + 公共工具
├── scripts/         # Web 演示、API 服务、格式转换、Tool Call 评测
└── parts/           # 拆分学习 demo：generate 原理、装饰器/上下文管理器
```

### 9.2 `model/`

| 文件 | 作用 | 关键内容 | 必读 |
| --- | --- | --- | --- |
| `model_minimind.py` | **全项目最该精读的一份** | `MiniMindConfig`、`RMSNorm`、`Attention`（GQA 8/4 + QK-RMSNorm + RoPE θ=1e6 + SDPA + KV Cache）、`FeedForward`（SwiGLU）、`MOEFeedForward`（4 experts / top-1 + aux_loss）、`MiniMindBlock`、`MiniMindModel`、`MiniMindForCausalLM.forward`（shift + CE）、手写 `@torch.inference_mode generate`（temperature → top_k → top_p → multinomial） | ⭐⭐⭐ |
| `model_lora.py` | LoRA 低秩微调 | `LoRA`（A 高斯 0.02 / **B 全 0**，保证挂载瞬间输出不变）、`apply_lora`、`load_lora`、`save_lora`、`merge_lora` | ⭐⭐ |
| `tokenizer.json`、`tokenizer_config.json` | 6400 词表 BPE + Jinja `chat_template` + 36 个特殊 token | 训练侧由 `init_model` 从 `../model` 加载（`trainer/` 下）；推理侧 `eval_llm.py` 从根目录 `./model` 加载 | ⭐⭐ |
| `__init__.py` | 空包标记 | — | — |

> 路径易混点：训练脚本在 `trainer/` 下，tokenizer 相对路径是 `../model`；`eval_llm.py` 在根目录，默认是 `model`（即 `./model`）；`scripts/eval_toolcall.py` 默认 `../model`。三者不是同一个字符串，但都指向仓库里同一份 `model/` 目录。

### 9.3 `dataset/`

| 文件 | 作用 | 关键内容 | 必读 |
| --- | --- | --- | --- |
| `lm_dataset.py` | 所有阶段的数据集类 | `PretrainDataset`（纯文本续写）、`SFTDataset`（多轮 + 20% 注入 system + 80% 删空 think + `generate_labels` 掩码）、`DPODataset`（chosen/rejected + loss_mask）、`RLAIFDataset`（**只给 prompt**）、`AgentRLDataset`（工具轨迹 + gt） | ⭐⭐⭐ |
| `dataset/*.jsonl` | 各阶段语料 | 由 `--data_path` 指定 | ⭐⭐ |
| `__init__.py` | 空包标记 | — | — |

### 9.4 `trainer/` —— 按学习顺序重排

| # | 文件 | 阶段与作用 | 默认数据 | `--from_weight` | 产出 |
| --- | --- | --- | --- | --- | --- |
| ① | `train_pretrain.py` | **预训练**：next-token prediction，全 token 监督 | `pretrain_t2t_mini.jsonl` | `none` | `pretrain_768.pth` |
| ② | `train_full_sft.py` | **全参数 SFT**：仅 assistant 段算 loss | `sft_t2t_mini.jsonl` | `pretrain` | `full_sft_768.pth` ★ |
| ③ | `train_lora.py` | **LoRA**：挂低秩旁路，冻结主干 | `lora_medical.jsonl` | `full_sft` | `lora_medical_768.pth` |
| ④ | `train_distillation.py` | **知识蒸馏**：`α·CE + (1-α)·KL(T=1.5)` | `sft_t2t_mini.jsonl` | 学生/教师均 `full_sft` | `full_dist_768.pth` |
| ⑤ | `train_dpo.py` | **DPO**：偏好对直接优化，**第一次脱离 CE** | `dpo.jsonl` | `full_sft` | `dpo_768.pth` |
| ⑥ | `train_grpo.py` | **GRPO / CISPO**：组内相对优势，**无 Critic** | `rlaif.jsonl` | `full_sft` | `grpo_768.pth` |
| ⑦ | `train_ppo.py` | **PPO**：Actor + Critic + RM，GAE + clip（最重） | `rlaif.jsonl` | `full_sft` | `ppo_actor_768.pth` |
| ⑧ | `train_agent.py` | **Agent RL**：多轮 tool call + 可验证奖励 | `agent_rl.jsonl` | `full_sft` | `agent_768.pth` |
| — | `trainer_utils.py` | **不是训练阶段**，公共库 | — | — | — |
| — | `rollout_engine.py` | **不是训练阶段**，RL 采样引擎抽象层 | — | — | — |
| ⛔ | `train_tokenizer.py` | **仅供学习，别跑** | `sft_t2t_mini.jsonl` | — | `../model_learn_tokenizer/` |

**几个容易看错的点：**

- **`train_lora.py` 不是给所有 Linear 挂 LoRA**。`apply_lora` 的条件是 `isinstance(module, nn.Linear) and module.in_features == module.out_features`（方阵）。768 维下实际命中的是每层 `q_proj` 与 `o_proj`（8 层 × 2 = 16 处）；`k_proj/v_proj` 是 768→384，`gate/up/down` 是 768↔2432，`lm_head` 是 768→6400，都不命中。另外 `use_compile` 被脚本强制关闭（monkey-patch forward 与 `torch.compile` 不兼容）。**loss 一行没改**，只是 optimizer 只吃 `lora_params`、`save_lora` 只存低秩矩阵。
- **`train_distillation.py` 默认 `teacher_use_moe=1`**，这是全仓库最容易直接报错的默认值。`init_model` 会按 `use_moe` 拼权重名：`../out/{from_weight}_{hidden_size}{'_moe' if use_moe else ''}.pth`，于是去找 **`full_sft_768_moe.pth`**——你只有 `full_sft_768.pth`，`torch.load` 直接抛 `FileNotFoundError`。注意 `load_state_dict(..., strict=False)` 在 `torch.load` **之后**，文件不存在时它根本没机会生效，所以这里**不是"静默加载随机 MoE 层"，而是硬报错**（只有当你手动放了一个同名但结构不符的文件时，才会走 `strict=False` 静默）。修复：`--teacher_use_moe 0`。但要意识到这只是**同权重同结构的自蒸馏**（teacher 和 student 都读 `full_sft_768.pth`），KL 项恒接近 0，`loss ≈ α·CE`，只能跑通代码、看懂 loss 结构，没有真正的知识迁移；想要真蒸馏得先有更强的 teacher（见阶段 3）。teacher/student logits 只在 `loss_mask==1` 的位置算 KL，并截到学生词表维度。
- **`train_dpo.py`** 用 `DPODataset` 出 `chosen/rejected` 成对样本，policy + 冻结 ref 双模型，`loss = -logsigmoid(β·(π_logratio − ref_logratio))`。`lr=4e-8`（注释明写 ≤5e-8 防遗忘）、`beta=0.15`、`max_seq_len=1024`。
- **PPO / GRPO / Agent 共用**：`RLAIFDataset`（只给 prompt）、外部奖励模型 `../../internlm2-1_8b-reward`（`LMForRewardModel`，分数 clip 到 ±3）、规则奖励（回答长度、`<think>` 长度与闭合次数、`rep_penalty` 重复惩罚）、冻结 `ref_model` 算 KL、`lr=3e-7`、`CosineAnnealingLR`。
  - `train_grpo.py`：一个 prompt 采 `num_generations=6`，`(r−mean)/std` 当 advantage，默认 `loss_type=cispo`（clamp ratio 上界 5.0）。
  - `train_ppo.py`：多一个 `CriticModel`（`value_head: 768→1`）、GAE(γ/λ)、`returns=adv+values`、clip / `vf_coef` / `kl_coef` / `early_stop_kl`、actor+critic 双优化器双 scheduler（checkpoint 里连 critic 一起存）。
  - `train_agent.py`：最多 3 轮，解析 `<tool_call>` 里的 JSON → 6 个 mock 工具执行 → `<tool_response>` 拼回 messages → 继续生成；用 marker 技巧定位 observation 边界，**工具返回段 `response_mask=0`（不算 loss 也不算 advantage）**；reward 换成可验证 GT（抽数字比对）+ tool 对齐分 + 标签闭合分，RM 只在「无工具调用」分支用。
- **`rollout_engine.py`**：`RolloutEngine`(ABC) → `TorchRolloutEngine`（直接调模型 `generate`）/ `SGLangRolloutEngine`（HTTP `/generate` + `/update_weights_from_disk`）。用 SGLang 需先起服务：
  ```bash
  python -m sglang.launch_server --model-path ./minimind-3 --attention-backend triton --host 0.0.0.0 --port 8998
  ```
- **`train_tokenizer.py` ⛔ 别跑**：文件第 1 行就写着「不建议再重复训练 tokenizer」。它用 BPE 训 6400 词表并生成 `tokenizer.json` + `tokenizer_config.json`（含那套 `chat_template`），还做压缩率 / 流式解码自测。**一旦重训，token id 全变，你现有的两个权重直接报废**。只用来理解「36 个特殊 token、`<think>` / `<tool_call>` 占位符和 chat_template 是怎么来的」。
- **公共库 `trainer_utils.py`**：`get_lr`（线性 warmup + 余弦衰减到 0.1×lr）、`init_model`（按前缀拼权重路径，`strict=False`）、`lm_checkpoint`（续训；`**kwargs` 把 scaler / scheduler / critic_model 一并塞进 `_resume.pth`）、`init_distributed_mode`（DDP）、`SkipBatchSampler`、`Logger`、`resolve_dtype`（bf16 不支持时回退 fp16）、`LMForRewardModel`、`safe_math_eval`、`rep_penalty`、`setup_seed`。**后面 RL 脚本里看不懂的 reward 和 checkpoint，根都在这**。

### 9.5 推理与部署

| 文件 | 作用 | 运行方式 |
| --- | --- | --- |
| `eval_llm.py`（**根目录**） | 命令行交互对话 / 人工评测；`--load_from model` 读原生 torch 权重，`--load_from ./minimind-3` 读 transformers 格式；支持 `--lora_weight`、`--open_thinking`、`--historys`、`--inference_rope_scaling` | `echo 0 \| python3 eval_llm.py --weight full_sft` |
| `scripts/web_demo.py` | Streamlit 网页对话 | `cd scripts && streamlit run web_demo.py` |
| `scripts/serve_openai_api.py` | FastAPI 起 OpenAI 兼容服务 | `cd scripts && python3 serve_openai_api.py` |
| `scripts/chat_api.py` | 上述服务的客户端示例 | 先起服务，再 `python3 scripts/chat_api.py` |
| `scripts/convert_model.py` | torch ↔ transformers 互转 + LoRA 合并导出；改 `__main__` 里的注释切换功能；GGUF 链路的入口见 6.7 | `cd scripts && python3 convert_model.py` |
| `scripts/eval_toolcall.py` | Tool Call 自动化评测，内置 8 个 mock 工具；`--backend api` 可测远端 | `cd scripts && python3 eval_toolcall.py --weight full_sft` |

### 9.6 全流程依赖关系

```
dataset/*.jsonl  ── dataset/lm_dataset.py
                        │  模型结构统一来自 model/model_minimind.py（+ model_lora.py）
                        ▼
   ① train_pretrain.py  ──▶ out/pretrain_768.pth
        ▼
   ② train_full_sft.py  ──▶ out/full_sft_768.pth   ★★★ 分水岭权重（所有后续分支的起点）
        │
        ├─ ③ train_lora.py          ──▶ out/lora_medical_768.pth
        ├─ ④ train_distillation.py  ──▶ out/full_dist_768.pth
        ├─ ⑤ train_dpo.py           ──▶ out/dpo_768.pth
        ├─ ⑥ train_grpo.py          ──▶ out/grpo_768.pth        ┐
        ├─ ⑦ train_ppo.py           ──▶ out/ppo_actor_768.pth   ├─ 用到 rollout_engine
        ├─ ⑧ train_agent.py         ──▶ out/agent_768.pth       ┘   + trainer_utils(LMForRewardModel)
        └─ ⛔ train_tokenizer.py    （只读，不进链路）
        ▼
   scripts/convert_model.py ──▶ minimind-3/（transformers 格式）
        ▼
   eval_llm.py ／ web_demo.py ／ serve_openai_api.py ／ eval_toolcall.py ／ lm_eval ／ sglang
```

> 注意 ③–⑧ 是**并列分支**，不是串行流水线：每个都从 `full_sft` 各自出发，互不依赖。学习时按顺序读，跑的时候按需挑一条。

### 9.7 学习路线（结合"先验收、再读码、后进阶"重排）

| 序 | 内容 | 为什么放在这个位置 |
| --- | --- | --- |
| 0 | **验收已有成果**（第六节 6.0–6.6） | 先拿到"我的训练确实生效了"的确定结论，再往下读代码，否则后面所有实验都失去基线 |
| 1 | `model/model_minimind.py` | 对照论文看懂 Decoder-only + GQA + RoPE + SwiGLU + RMSNorm + MoE 六件套，以及最核心的那行 shift+CE |
| 2 | `dataset/lm_dataset.py` | 理解 label mask —— 这是"预训练"和"SFT"唯一的本质区别，也是所有阶段数据差异的总闸 |
| 3 | `train_pretrain.py` ↔ `train_full_sft.py` diff | 两个脚本 90% 相同，diff 一下收益最大；再读 `trainer_utils.py` 补齐 lr / DDP / 续训 |
| 4 | `model_lora.py` + `rollout_engine.py` + `train_tokenizer.py`（只读） | 三份"支撑件"先认脸：LoRA 的 A/B 初始化、RL 的 RolloutResult 数据结构、chat_template 从哪来 |
| 5 | `train_lora.py` → `train_distillation.py` → `train_dpo.py` | **由"不改 loss"到"改 loss 加权"到"彻底换 loss"**，三级台阶，每级只引入一个新概念 |
| 6 | `train_grpo.py` → `train_ppo.py` → `train_agent.py` | 在线 RL 由简到繁：先看 GRPO（组内标准化，无 Critic），再补 PPO 的 Critic/GAE/clip，最后看多轮工具调用。**先看 GRPO 再看 PPO 明显更轻松** |
| 7 | `convert_model.py` → web_demo / API / `lm_eval` | 落地与横评，放在最后是因为它测的是部署链路，不是训练逻辑 |

---

## 九·补、快速验证模式（RTX 2060 / 12 GB 专用 · 先读这一章）

> **学习验证 ≠ 复现训练。** 目标改成：每个阶段**几分钟内完整跑完一遍 → 看到日志里该有的字段 → 产出一个能被 `eval_llm.py` 加载的 `.pth`**。
> 不追求 loss 收敛、不追求模型变强，也不要求等效 batch 守恒。**先把闭环走通，再谈质量。**

### 为什么默认参数"跑太久"

| 元凶 | 默认值 | 后果 |
| --- | --- | --- |
| `train_lora.py` 的 `--epochs` | **10** | 最狠的一个，10 遍全量数据 |
| `train_distillation.py` 的 `--epochs` | **6** | 第二狠，且双模型每步都慢 |
| 数据量 | 完整 `*_mini.jsonl`（数万条） | 一个 epoch 就几千 step |
| `--max_seq_len` | 340 / 768 / 1024 | 序列越长，attention 与 logits 越吃显存+算力 |
| `--log_interval` | 100 / 10 / 1000 | 小数据上跑半天**一行日志都看不到**，误以为卡死 |
| `--num_workers` | 8 | 小数据集每个 epoch 反复拉起 8 个 worker，纯开销 |
| `--batch_size` | 32（蒸馏 / LoRA / pretrain） | 2060 12G 上直接 OOM（见 3.2 显存账） |

### 四个降本杠杆（按收益排序）

1. **缩数据**：用 `head` 截 64~128 条造 `quick_*.jsonl`。jsonl 一行一条，`head` 截断不会破坏格式。
2. **缩 epoch**：所有阶段统一 `--epochs 1`。
3. **缩序列**：`--max_seq_len 128`（截断会丢内容，但只看 loss 字段 / 权重产出，完全够）；RL 阶段再压 `--max_gen_len 64`。
4. **缩 batch + 关 worker + 密日志**：`--batch_size 2 --accumulation_steps 1 --num_workers 0 --log_interval 1 --save_interval 5`。

> ⚠️ 快速验证时 **`--accumulation_steps` 直接设 1**，不要为了"等效 batch 守恒"设成 8/16 —— 那会让 step 数不变、时间一点不省。等效 batch 守恒是**保真训练**才需要的（见 3.2）。

### 一次性准备（复制执行）

```bash
cd trainer
nvidia-smi                                                # 先确认没残留进程占显存
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 造迷你数据集：文件不存在就跳过那一行，对应阶段也跳过
head -n 128 ../dataset/sft_t2t_mini.jsonl      > ../dataset/quick_sft.jsonl
head -n 128 ../dataset/pretrain_t2t_mini.jsonl > ../dataset/quick_pretrain.jsonl
head -n 128 ../dataset/lora_medical.jsonl      > ../dataset/quick_lora.jsonl
head -n 64  ../dataset/dpo.jsonl               > ../dataset/quick_dpo.jsonl
head -n 32  ../dataset/rlaif.jsonl             > ../dataset/quick_rlaif.jsonl
head -n 32  ../dataset/agent_rl.jsonl          > ../dataset/quick_agent.jsonl

# 偷懒版：LoRA / 蒸馏 / SFT 都是 {"conversations": [...]} 格式，可直接复用 quick_sft.jsonl
```

### 各阶段快速验证命令（完整可复制，均在 `trainer/` 下）

```bash
# ① 预训练 —— 用 *_quick 后缀，避免覆盖已有的 pretrain_768.pth / full_sft_768.pth
python3 train_pretrain.py \
  --data_path ../dataset/quick_pretrain.jsonl --save_weight pretrain_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：loss 从 ln(6400)≈8.76 往下走；产出 ../out/pretrain_quick_768.pth

# ② 全参数 SFT —— 从 quick 预训练权重出发，只算 assistant 段 loss
python3 train_full_sft.py \
  --data_path ../dataset/quick_sft.jsonl --from_weight pretrain_quick --save_weight full_sft_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：loss 明显低于 ①；产出 ../out/full_sft_quick_768.pth
# 验：cd .. && echo 0 | python3 eval_llm.py --weight full_sft_quick --max_new_tokens 32

# ③ LoRA —— 默认 epochs=10 改成 1，是省时最明显的一条
python3 train_lora.py \
  --data_path ../dataset/quick_lora.jsonl --lora_name lora_quick \
  --epochs 1 --batch_size 2 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：LoRA 参数占比 ~0.x%；产出 out/lora_quick_768.pth
# 验：cd .. && echo 0 | python3 eval_llm.py --weight full_sft --lora_weight lora_quick --max_new_tokens 32

# ④ 蒸馏 —— 双模型，batch 必须小；teacher_use_moe=0 避开不存在的 _moe.pth
python3 train_distillation.py --teacher_use_moe 0 \
  --data_path ../dataset/quick_sft.jsonl --save_weight full_dist_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：日志里 ce 有数值、distill ≈ 0.000x（同权重自蒸馏的必然结果）

# ⑤ DPO —— batch 内会把 chosen/rejected 拼起来，bs=2 实际是 4 条序列
python3 train_dpo.py \
  --data_path ../dataset/quick_dpo.jsonl --save_weight dpo_quick \
  --epochs 1 --batch_size 2 --max_seq_len 256 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：dpo_loss 有数值且不 NaN；lr=4e-8 几乎不动权重，属正常

# ⑥⑦⑧ RL 前置：先下载奖励模型（在 trainer/ 下执行，落盘到 minimind/ 同级目录）
modelscope download --model Shanghai_AI_Laboratory/internlm2-1_8b-reward \
  --local_dir ../../internlm2-1_8b-reward

# ⑥ GRPO —— 采样数压到 2、生成压到 64 token（12G 上最关键的三个参数）
python3 train_grpo.py \
  --data_path ../dataset/quick_rlaif.jsonl --save_weight grpo_quick \
  --epochs 1 --batch_size 1 --num_generations 2 \
  --max_seq_len 128 --max_gen_len 64 \
  --log_interval 1 --save_interval 5 --num_workers 0 --debug_mode
# 看：Reward / Adv Std / KL_ref 三个字段；--debug_mode 会打印真实生成文本

# ⑦ PPO —— 比 GRPO 多一个 Critic，同参数即可
python3 train_ppo.py \
  --data_path ../dataset/quick_rlaif.jsonl --save_weight ppo_quick \
  --epochs 1 --batch_size 1 --max_seq_len 128 --max_gen_len 64 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：approx_kl / clipfrac / critic_loss

# ⑧ Agent —— 多轮 rollout 最慢，把采样数与生成长度再砍一半
python3 train_agent.py \
  --data_path ../dataset/quick_agent.jsonl --save_weight agent_quick \
  --epochs 1 --batch_size 1 --num_generations 2 \
  --max_seq_len 128 --max_gen_len 64 --max_total_len 512 \
  --log_interval 1 --save_interval 5 --num_workers 0 --debug_mode
# 看：gt / tool_call 文本 / reward 组成
```

> ①/② 用 `*_quick` 命名是为了**不覆盖**你已经训好的 `pretrain_768.pth` / `full_sft_768.pth`。下面 ③–⑧ 仍默认以 `full_sft`（原版权重）为起点；想让它们从 quick 权重出发对照，把对应脚本的 `--from_weight` 换成 `full_sft_quick` 即可。

### MoE 参数命令（可选，先跑通 Dense 再加）

MoE 版是 **198M 总参 / 64M 激活**，权重名会自动多一个 `_moe` 后缀。铁律：`--use_moe 1` 必须与被加载的权重结构一致，否则 `eval_llm.py` 的 `strict=True` 会直接 `size mismatch`。蒸馏脚本没有 `--use_moe`，师生分别用 `--student_use_moe` / `--teacher_use_moe` 指定。

```bash
# ①-MoE 预训练
python3 train_pretrain.py \
  --data_path ../dataset/quick_pretrain.jsonl --save_weight pretrain_moe_quick --use_moe 1 \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 产出 ../out/pretrain_moe_quick_768_moe.pth

# ②-MoE 全参数 SFT：from_weight 必须指向同结构的 _moe 权重
python3 train_full_sft.py \
  --data_path ../dataset/quick_sft.jsonl --from_weight pretrain_moe_quick \
  --save_weight full_sft_moe_quick --use_moe 1 \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 产出 ../out/full_sft_moe_quick_768_moe.pth

# ④-MoE 真蒸馏：MoE teacher → Dense student，不再是自蒸馏
python3 train_distillation.py \
  --data_path ../dataset/quick_sft.jsonl --save_weight full_dist_moe_teacher_quick \
  --student_use_moe 0 --from_student_weight full_sft_quick \
  --teacher_use_moe 1 --from_teacher_weight full_sft_moe_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0
# 看：distill 不再恒等于 0（师生结构不同，才有真正的知识迁移）

# 评测 MoE 必须显式 --use_moe 1，否则 strict=True 直接 size mismatch
cd ..
echo 0 | python3 eval_llm.py --weight full_sft_moe_quick --use_moe 1 --max_new_tokens 32
```

> 其余分支（LoRA / DPO / GRPO / PPO / Agent）都接受 `--use_moe 1`：把 `--from_weight` 改成 `full_sft_moe_quick` 即可从 MoE 起点出发，其余参数沿用上面各阶段的 quick 值。MoE 更吃显存和时间，仍从 `--batch_size 1~2` 起步。

**时间预期**：SFT 类 128 条 ÷ bs 2 = 64 step，`seq=128` 在 2060 上单步约 0.1~0.4 s，**1 epoch 约 1~3 分钟**；RL 阶段因为要自回归生成 + 跑 1.8B 奖励模型，约 5~15 分钟。相比默认参数（LoRA 10 epoch / 蒸馏 6 epoch / 全量数据）是数量级差别。

### RL 阶段在 12 GB 上的硬约束（重要）

`train_grpo.py` / `train_ppo.py` / `train_agent.py` 都会加载 `LMForRewardModel('../../internlm2-1_8b-reward')`：

| 常驻项 | 估算 |
| --- | --- |
| 1.8B 奖励模型 fp16 | ≈ 3.6 GB |
| policy + ref 双 64M | ≈ 0.4 GB |
| Critic（仅 PPO） | ≈ 0.15 GB |
| rollout KV cache + logits | 随 `--max_gen_len` 线性涨 |

**务必先备好 reward model**（下载命令见上方命令块开头），否则三个脚本直接报错：目录不存在时 `AutoTokenizer.from_pretrained` 会把 `../../internlm2-1_8b-reward` 当作 HuggingFace repo id，抛出 `HFValidationError`。若仍 OOM，按这个顺序退让：

1. `--batch_size 1 --num_generations 2 --max_gen_len 32 --max_seq_len 128`
2. 仍不行 → **只读不跑**：`--debug_mode` 看 rollout 文本与 reward 组成，或直接用 `eval_llm.py` 观察已有权重
3. 明确一条：**RL 阶段在 2060 上"跑通全流程"不是学习目标，"看懂 advantage / KL / clip 怎么算"才是**。卡在显存上就跳过去读代码，别耗时间

### 零训练也能学的三种方式（几秒出结果，不占显存）

**① 单步 forward 探针** —— 不反传、不加载权重，直接看 tensor 形状与 CE 量级（在 `trainer/` 下跑）：

```bash
python3 - <<'PYX'
import torch, torch.nn.functional as F
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset
tok = AutoTokenizer.from_pretrained('../model')
ds = SFTDataset('../dataset/quick_sft.jsonl', tok, max_length=128)
x, y = ds[0]; x, y = x[None].cuda(), y[None].cuda()
m = MiniMindForCausalLM(MiniMindConfig(hidden_size=768, num_hidden_layers=8)).half().cuda().eval()
with torch.no_grad():
    logits = m(x).logits[:, :-1, :]
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                         y[:, 1:].reshape(-1), ignore_index=-100)
    print('logits', tuple(logits.shape),
          '| 参与 loss 的 token', int((y[:, 1:] != -100).sum()),
          '| CE', round(ce.item(), 4))
PYX
```

随机权重下 `CE ≈ ln(6400) ≈ 8.76`，正好用来直观理解「全词表均匀猜」的起点；把 `m.load_state_dict(torch.load('../out/full_sft_768.pth'))` 加上，CE 会明显掉下来 —— 这就是最小版的"训练有没有生效"验证，比跑一个 epoch 还快。

**② 直接对比已有权重**：`echo 0 | python3 eval_llm.py --weight full_sft --max_new_tokens 32` 与 `--weight pretrain`，几秒钟看完腔调差异。

**③ `--debug_mode` 打印采样**：RL 脚本会逐条打印 prompt / 生成文本 / reward，不训练也能看懂奖励是怎么拼出来的。

### 快速验证 → 保真训练 的切换顺序

```
快速验证（head 128 条 / epochs 1 / seq 128 / bs 2）
   → 确认代码闭环、日志字段、权重能加载
   → 想看效果：把数据换回完整 *_mini.jsonl，epochs 调回默认，
     但 batch_size 保持 2060 安全值（见 3.2 与附录 A）
   → 想发结果：换 24G+ 卡，恢复默认 batch / seq / 等效 batch 守恒
```

> **别在快速验证的结果上做质量判断**：128 条 + 1 epoch 训出来的权重一定更差，`eval_llm.py` 输出变差是正常的。这一章只回答"代码跑不跑得通、loss 长什么样"。

---

## 十、Todo 清单（按上面顺序，带原因与验收标准）

> 图例：`[x]` 已完成 ｜ `[ ]` 待办。下方各阶段表格的**每一行也是一条待办**，并附「为什么现在做」与「验收标准」。
> **阶段 1 建议先做完再往下走**，它是后面所有对比实验的基线。
>
> ⏱ **2060 12G 用户：阶段 3–4 的所有「命令 / 文件」列，请改用上一章「快速验证模式」里对应那条命令**（`head` 迷你数据 + `--epochs 1 --batch_size 2 --max_seq_len 128`），不要照表格里的默认参数跑 —— 会 OOM 或跑几十分钟。表格里的命令是 24G 卡的保真版，保留它用于对照理解。

### 总进度（可勾选）

- [x] **阶段 0** · 两阶段训练已完成，拿到 `pretrain_768.pth` + `full_sft_768.pth`
- [ ] **阶段 1** · 验收已有成果（第六节 6.0–6.6）← 先做这个
- [ ] **阶段 2** · 读码：主干 / 数据 / 公共库 / 三份支撑件
- [ ] **阶段 3** · 监督三级台阶：LoRA → 蒸馏 → DPO
- [ ] **阶段 4** · 在线 RL：GRPO → PPO → Agent
- [ ] **阶段 5** · 落地与横评：WebUI / API / lm_eval / 回归脚本

### 阶段 0 · 已完成 ✅

- [x] 搭环境（conda / uv + CUDA 版 torch）
- [x] 下载 `pretrain_t2t_mini.jsonl` + `sft_t2t_mini.jsonl`
- [x] `cd trainer && python train_pretrain.py` → `out/pretrain_768.pth`
- [x] `cd trainer && python train_full_sft.py` → `out/full_sft_768.pth`

### 阶段 1 · 先验收，别急着学新东西 🔍

| # | Todo | 命令 / 文件 | 原因 | 验收标准 |
| --- | --- | --- | --- | --- |
| 1.1 | 日志体检 | `tail -n 5 out/full_sft.log` | 排除"跑了一半 / loss 炸了"这种假性完成 | loss 无 NaN、单调下降、lr ≈1e-6 |
| 1.2 | 冒烟加载 | `echo 0 \| python3 eval_llm.py --weight full_sft --max_new_tokens 256` | 一次性验完 strict 加载 + 词表 + 模板 + 生成 | 打印 `Model Params: 64.xxM`，8 个 prompt 成句并收尾 |
| 1.3 | pretrain 对照 | `echo 0 \| python3 eval_llm.py --weight pretrain --max_new_tokens 128` | 直观证明 SFT 生效（模板 + 掩码是唯一改动） | pretrain 续写腔、full_sft 回答腔，差异明显 |
| 1.4 | 定量 loss / PPL | 第六节 6.3 脚本 | `eval_llm.py` 不给数字，需要可写进表格的基线 | `full_sft` loss 明显低于 `pretrain` |
| 1.5 | 多轮 + 思考 | `--historys 4 --open_thinking 1` | 验证 `<think>` 标签与多轮历史是否学到位 | 能带上下文对话，`<think>` 正常闭合 |
| 1.6 | Tool Call | `cd scripts && python3 eval_toolcall.py --weight full_sft` | 主线 SFT 已混入 toolcall 数据，值得单独验 | 能发起 `<tool_call>` 并组织最终回答 |
| 1.7 | 转 Transformers 格式 | `cd scripts && python3 convert_model.py` | 为 web_demo / API / sglang / lm_eval 铺路，这些都不吃 `.pth` | 生成 `minimind-3/`，`eval_llm.py --load_from ./minimind-3` 可用 |

> 1.7 是**可选但建议早做**：一旦转好，后面每个新权重都能直接在同一套 WebUI / API 里横向比。

### 阶段 2 · 读码，不跑 📖

| # | Todo | 文件 | 原因 | 验收标准 |
| --- | --- | --- | --- | --- |
| 2.1 | 精读主干 | `model/model_minimind.py` | 全项目骨架；重点看 `forward` 的 shift+CE 与手写 `generate` 的 KV Cache 复用 | 能口述「位置 t 预测 t+1」以及 `logits_to_keep` 的作用 |
| 2.2 | 精读数据 | `dataset/lm_dataset.py` | 所有阶段的差异总闸，尤其 `generate_labels` 的扫描逻辑 | 能解释为什么 user 段不产生梯度、为什么模板改了会 NaN |
| 2.3 | 精读公共库 | `trainer/trainer_utils.py` | `get_lr` / `init_model(strict=False)` / `lm_checkpoint(**kwargs)` / `LMForRewardModel` 是后面 RL 的地基 | 能说清 `_resume.pth` 里存了哪些东西 |
| 2.4 | 读 LoRA 实现 | `model/model_lora.py` | 理解 B 全 0 初始化为何保证"挂载瞬间输出不变"、merge 时 delta 怎么算 | 能手写 `delta = B@A * scaling` |
| 2.5 | 读采样层 | `trainer/rollout_engine.py` | RL 的 `RolloutResult` 七个字段贯穿 PPO/GRPO/Agent | 能说清 `completion_mask` 与 `per_token_logps` 的用途 |
| 2.6 | **只读** tokenizer | `trainer/train_tokenizer.py` | 理解 36 个特殊 token 与 `chat_template` 的来源；**绝对不要执行** | 能指出文件第 1 行的警告，并说出重训会让现有权重报废 |

### 阶段 3 · 监督学习变体：三级台阶 🪜

| # | Todo | 命令 / 文件 | 为什么这个顺序 | 验收标准 |
| --- | --- | --- | --- | --- |
| 3.1 | **LoRA** | `train_lora.py`（可换 `--data_path ../dataset/lora_identity.jsonl --lora_name lora_identity`） | **loss 一行没改**，只引入「冻结主干 + 低秩旁路」一个概念，最便宜地理解参数高效微调；CPU 上也能较快跑完 | 打印 `LoRA 参数占比 ~0.x%`；`eval_llm.py --weight full_sft --lora_weight lora_identity` 能加载且风格变化 |
| 3.2 | **蒸馏** | `train_distillation.py --teacher_use_moe 0 --batch_size 4 --accumulation_steps 8 --max_seq_len 256` | 第一次写自定义 loss，但仍是 token 级：`α·CE + (1-α)·KL`，只在 mask==1 处算。**双模型同驻，必须降 batch**（见下方 OOM 说明） | `full_dist_768.pth` 生成，日志里 `ce` / `distill` 都有数值且下降 |
| 3.3 | **DPO** | `train_dpo.py` | **第一次彻底脱离 CE**，引入「偏好对 + policy/ref 双模型 + logratio」；`lr=4e-8` 让人直观感受到对齐阶段要多么小心防遗忘 | `dpo_768.pth` 生成，`dpo_loss` 下降，且主观回答更贴合偏好 |

> ⚠️ **3.2 必须显式加 `--teacher_use_moe 0`**，否则默认 `teacher_use_moe=1` 会去读不存在的 `../out/full_sft_768_moe.pth`，直接 `FileNotFoundError`（实测报错点：`trainer_utils.py:152` 的 `torch.load`）。加上之后 teacher/student 都是同一份 `full_sft_768.pth`，属**自蒸馏**，日志里 `distill` 会贴近 0 —— 这一步的目标是"跑通并读懂 `α·CE+(1-α)·KL`"，不是拿到更强模型。
>
> **⚠️ 实测坑：默认 `batch_size=32` 在小显存上直接 OOM。** 蒸馏是**双模型同驻**（student + teacher），且 `train_epoch` 里同时保留 `student_logits`、`teacher_logits`、`teacher_probs`、`student_log_probs`，以及 `F.cross_entropy(reduction='none')` 为反传保留的整张 `[B*L, V]` 张量。单份 logits 在 `B=32, L=340, V=6400` 下就是 `32×339×6400×2 ≈ 132 MiB`，叠 6~8 份接近 1 GiB；再加双模型权重、AdamW 的 fp32 状态（≈512 MB）和 8 层 attention 激活。RTX 2060 (Turing) 没有 FlashAttention，attention 矩阵会实体化，更吃显存。**实测 `free: 151 MiB` 时申请 232 MiB 失败。**
>
> 修复靠降 batch + 梯度累积（等效 batch 不变，`get_lr` 的 total step 自动随 `iters` 适配，不会破坏调度）：
> ```bash
> python3 train_distillation.py --teacher_use_moe 0 \
>   --batch_size 4 --accumulation_steps 8 --max_seq_len 256
> # 还炸就 --batch_size 2 --accumulation_steps 16
> ```
> 另外先 `nvidia-smi` 确认没有残留的 `eval_llm` / `web_demo` 进程占着显存；可加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 缓解碎片。
>
> 想做**真蒸馏**（脚本注释写的"用 MoE 模型蒸馏 Dense 模型"），前两条是**单模型**训练、能跑，第三条是 **198M teacher + 64M student 双模型**，比上面的 Dense+Dense 更重，**同样必须带显存参数**：
> ```bash
> cd trainer
> python3 train_pretrain.py --use_moe 1 --batch_size 16 --accumulation_steps 16
> python3 train_full_sft.py --use_moe 1 --from_weight pretrain --batch_size 8
> python3 train_distillation.py --batch_size 2 --accumulation_steps 16 --max_seq_len 256
> ```
> 结论：**MoE 不是 OOM 的原因，`batch_size` 才是**；换成 MoE teacher 只是让显存更紧张一点，不会让原本跑不通的变跑得通。
> 另一条路是 `--teacher_hidden_size` 调大（如 1024），同样需要一份对应的 `full_sft_1024.pth`，也得重训。
> 进阶省显存做法：把 teacher logits **离线预计算存盘**，训练时只留 student 单模型；或临时在 `__main__` 里把 `teacher_model` 置为 `None`（脚本第 44/83 行有分支，会跳过 KL 计算），拿来做纯 CE 基线对照。

### 阶段 4 · 在线 RL：由简到繁 🚀

> 前置：先下载 `internlm2-1_8b-reward` 到 `--reward_model_path` 默认位置 `../../internlm2-1_8b-reward`，否则三个脚本都会报错。三份脚本都用 `rlaif.jsonl` / `agent_rl.jsonl`，**只给 prompt，答案由 rollout 现场采样**。

下载命令（`../../` 相对 `trainer/` 解析，结果的目录与 `minimind/` 同级）：

```bash
cd trainer
modelscope download --model Shanghai_AI_Laboratory/internlm2-1_8b-reward \
  --local_dir ../../internlm2-1_8b-reward
```

> 若下载到别处，训练时用 `--reward_model_path /实际路径/internlm2-1_8b-reward` 显式指定。

| # | Todo | 文件 | 为什么这个顺序 | 验收标准 |
| --- | --- | --- | --- | --- |
| 4.1 | **GRPO** | `train_grpo.py` | 先用组内标准化 `(r−mean)/std` 当 advantage，**省掉 Critic**，是理解在线 RL 最短的路径；默认 `cispo` loss 也好读 | 日志 `Reward` 上升、`KL_ref` 不爆、`Adv Std` 有意义 |
| 4.2 | **PPO** | `train_ppo.py` | 在 4.1 基础上补 `CriticModel` + GAE + returns + clipped value loss + 双优化器，是最完整也最难的一份；**先看 GRPO 再看 PPO 明显更轻松** | `approx_kl` / `clipfrac` 在合理范围，无 DDP 死锁，checkpoint 里含 `critic_model` |
| 4.3 | **Agent RL** | `train_agent.py` | GRPO 骨架 + 多轮 tool call，把奖励从「RM 打分」换成「可验证 GT」；理解 `response_mask=0` 如何屏蔽工具返回段 | `agent_768.pth` 生成；`eval_toolcall.py --weight agent` 表现优于 `full_sft` |

> 显存 / 速度吃紧时：`--rollout_engine sglang` 要先起 `sglang.launch_server`（见 9.4）；`--num_generations` 调小；`--batch_size 1`。

### 阶段 5 · 落地与横评 🧪

| # | Todo | 命令 / 文件 | 原因 | 验收标准 |
| --- | --- | --- | --- | --- |
| 5.1 | WebUI | `streamlit run web_demo.py` | 把 1.7 转出的 `minimind-3/` 放进 `scripts/` 即可多轮体验 | 浏览器能流式对话 |
| 5.2 | OpenAI 兼容 API | `serve_openai_api.py` + `chat_api.py` | 接入 Dify / OpenWebUI / FastGPT，验证工程可用性 | 客户端能拿到回复 |
| 5.3 | 客观榜单 | `lm_eval --model hf ... --apply_chat_template --trust_remote_code` | **只作横评，不作验收**；64M 模型贴着随机下界，差异 <3–5pp 无统计意义 | 能跑出带 stderr 的分数即可，别用来判断训练成败 |
| 5.4 | 回归脚本 | 把 6.3 扩成固定 seed、多 prompt、自动对比 `pretrain/full_sft/lora_*/dpo/grpo` 并落 CSV | 后面每训一个新权重都能直接横向比，不用每次临时粘贴 | 一条命令产出对比表 |

---

## 十一、复现踩坑备忘（修订版）

| 坑 | 正确做法 |
| --- | --- |
| **必须先 `cd` 进子目录** | 训练：`cd trainer && python train_*.py`；工具/评测：`cd scripts && python *.py`；`eval_llm.py` 在**仓库根目录**跑 |
| **`eval_model.py` 已不存在** | 改名为根目录 `eval_llm.py`，且**不再一次接收两个模型路径**，改用 `--weight pretrain` / `--weight full_sft` 分别加载对比 |
| **`--load_from` 传 `.pth` 文件** | 会联网拉 HF 报 `Network is unreachable`。它只接受 `model`（哨兵）、Transformers 目录或 HF repo id；权重由 `--save_dir` + `--weight` + 结构参数拼出 |
| **`eval_llm.py` 看似"连不上"** | 大概率是卡在 `input('[0] 自动测试\n[1] 手动输入\n')` 等你输入；用 `echo 0 \|` 喂进去。最外层 `except (EOFError, KeyboardInterrupt): print()` 会吞掉异常静默退出 |
| **`eval_llm.py` 先读菜单再读问题** | `echo '请说明...' \| python3 eval_llm.py ...` 会把问题喂给 `int(input())`，报 `ValueError: invalid literal for int()`；单次问句用 `printf '1\n%s\n' '问题' \| ...`，自动测试用 `echo 0 \| ... --prompt_file ...` |
| **CTF 的 `messages` 格式不能直接喂 MiniMind SFT** | `SFTDataset` 的 `features` 只认 `conversations`；直接拿 `GMT.jsonl` 会报 `CastError: column names don't match`。训练用 `GMT_minimind.jsonl`，由 `messages` 版一一对应转换 |
| **垂直语料全参数 SFT 容易学碎** | 初版 4326 条全是同一模板问句，答案多为表格/函数原型/目录碎片，1 epoch + `lr=1e-5` 后回答碎片化、通用能力受损。已重整为 2699 条（多样问句 + 过滤低质片段 + 保留短条款）；仍建议优先 LoRA 或混合通用 SFT 数据并降 lr |
| **过滤过猛会删掉关键短条款** | 第二轮按 `<200 字` 一刀切，把 SM4「4 算法结构」这种短但完整的条款删掉，模型对该问题无样本而胡编；现在短条款只要有完整句就保留，答案下限 120 字 |
| **`eval_llm.py` 重复惩罚硬编码** | 原代码 `repetition_penalty=1`，64M 小模型容易进入「依次构建…」循环刷屏；已改为 CLI `--repetition_penalty`，默认 1.1，GMT 权重建议 1.2 |
| **`lr=5e-6` 太保守，训完仍像原模型** | 旧 `full_sft_gmt_768.pth` 相对 `full_sft_768.pth` 有 85 / 91 个 tensor 变化，但整体相对 L2 仅 0.0063；数据、GGUF、模板、样本都已排除后，优先用 full SFT `lr=2e-5` + 3 epochs，或 LoRA `lr=1e-4` + 3 epochs 重训 |
| **结构参数不一致** | `eval_llm.py` 用 `strict=True`，训练时改过 `--hidden_size` / `--num_hidden_layers` / `--use_moe` 就必须传同样的值，否则 `size mismatch`。从文件名只能确定 768 + 非 MoE |
| **SFT 加载权重是 `strict=False`** | 结构对不上时**可能不报错**但权重没加载上，这个坑比 pretrain 阶段隐蔽。注意它和蒸馏的 `FileNotFoundError` 不是一回事：后者卡在更前面的 `torch.load`（文件名带 `_moe` 找不到），`strict=False` 还没执行到 |
| **蒸馏默认 `teacher_use_moe=1`** | 去找 `full_sft_768_moe.pth` → 直接报错。加 `--teacher_use_moe 0` 可跑，但退化成自蒸馏；真蒸馏需先训 MoE 版权重 |
| **蒸馏 OOM（双模型同驻）** | 默认 `batch_size=32` 在 2060/12G 上必炸（`free 151 MiB` 申请 232 MiB 失败，报错点在 `scaler.scale(loss).backward()`）。用 `--batch_size 4 --accumulation_steps 8 --max_seq_len 256`；`KeyboardInterrupt` 是你自己按的 Ctrl+C，不是第二个错误 |
| **`alpha=1.0` 不省显存** | 脚本只要 `teacher_model is not None` 就无条件计算 `distill_loss`，设 alpha 只改变加权，不会跳过 teacher 前向 |
| **多卡 / 单卡** | 除 `train_tokenizer.py` 外都支持 `python` 与 `torchrun --nproc_per_node N`，DDP 封装在 `init_distributed_mode()` |
| **断点续训** | `--from_resume 1`，由 `lm_checkpoint()` 存取 optimizer / scaler / scheduler / epoch / step；GPU 数变化时会自动换算 step |
| **显存不够** | 优先调小 `--batch_size` 并同步调大 `--accumulation_steps`，再考虑 `--max_seq_len` |
| **RL 阶段额外依赖** | `train_ppo.py` / `train_grpo.py` / `train_agent.py` 默认 `--reward_model_path ../../internlm2-1_8b-reward`，需自行下载：在 `trainer/` 下执行 `modelscope download --model Shanghai_AI_Laboratory/internlm2-1_8b-reward --local_dir ../../internlm2-1_8b-reward`；目录缺失会报 `HFValidationError` |
| **WebUI 不认 `.pth`** | `web_demo.py` 用 `AutoModelForCausalLM.from_pretrained`，必须先 `convert_model.py` 转成 Transformers 目录，再 `cp -r ../minimind-3 ./minimind-3` 放进 `scripts/`；否则侧栏显示 `No models found`，`model_path=""` 触发 `HFValidationError: ...: ''` |
| **每次答案都不一样** | 设计如此（随机 seed + `do_sample=True`）。`--temperature 0.01` 只能接近确定，不能设 0 |
| **生成刷屏不收尾** | `max_new_tokens` 默认 8192；pretrain 权重尤其容易不停，压到 128–256 |

---

## 十二、修订对照表（相对原 `Learn.md`）

| 原笔记 | 修正 |
| --- | --- |
| 2500 万参数 / GPT-3 的 1/7000 | 当前 master 是 **64M**（MoE 198M-A64M）；25M 是 2024 首版口径，已标注历史 |
| 「训练约 2 小时」 | README 明确：**SFT 阶段单卡 3090 跑 1 epoch**，非全流程；3 元是该时段租用成本 |
| 「共下载 20 多 GB 数据」 | 完整数据集 20+ GB，但**默认两阶段只需 2 个 mini 文件** |
| `python train_pretrain.py` / `train_full_sft.py`（根目录） | 统一为 `cd trainer && python ...` |
| `python eval_model.py`，「接收两个参数分别指向两个模型」 | 已改名 `eval_llm.py`，用 `--weight` 切换；新增完整验收链路（6.0–6.6） |
| 9.4 表格按文件名罗列 | 按**学习顺序**重排为 ①–⑧，补 `rollout_engine.py` 定位与「并列分支而非串行」说明 |
| 「LoRA 挂所有 Linear」 | 实际只挂 `in_features == out_features` 的方阵 Linear（q_proj / o_proj 共 16 处） |
| 9.7 只列 5 步 | 扩为 8 步：验收 → 主干 → 数据 → 公共库 → 支撑件 → 监督三级台阶 → RL 由简到繁 → 落地 |
| 无 Todo | **新增第十节**：5 个阶段、20+ 条 checkbox，每条带原因与验收标准 |
| 只给 24G 卡的默认参数 | 新增「快速验证模式」整章 + 附录 B：`head` 迷你数据 + `--epochs 1 --batch_size 2 --max_seq_len 128`，2060 12G 上每阶段 1~3 分钟闭环；附录 A 全部命令补 2060 安全参数 |
| 附录里 `python train_distillation.py --teacher_use_moe 0` 裸跑 | 已补 `--batch_size 4 --accumulation_steps 8 --max_seq_len 256`；并补 2.3 全局显存账与 OOM / 残留进程排查 |
| `streamlit run web_demo.py` 直接可用 | 需先 `convert_model.py` 生成 Transformers 格式目录并放进 `scripts/` |
| 附录速查里的旧命令 | 全部同步为当前仓库命令 |
| 快速验证只列 ③–⑧、MoE 只提结论 | 补齐 ① pretrain / ② full_sft 的 quick 命令（用 `*_quick` 不覆盖原版权重），新增「MoE 参数命令」小节：MoE 预训练 / SFT、`--student_use_moe` + `--teacher_use_moe` 真蒸馏、`eval_llm.py --use_moe 1` 评测 |
| 第三方框架只说“能接住”，且误把 Ollama 归入 Transformers 格式 | 新增 6.7：按格式分层（Transformers / GGUF），给出 vLLM `--model-impl transformers`、本机 vllm wrapper 的限制、llama.cpp 转换补丁与 `/opt/llama/bin` 命令、Ollama Modelfile + `ollama create`；同时修正 6.5 的表述 |
| traceback 里的 `torch/utils/_contextlib.py:121` 看不懂 | 新增 6.8 说明装饰器 + 上下文管理器这层包装、如何定位自己的代码；配套可运行 demo：`parts/python_decorator_context_demo.py` 与 `parts/eval_llm_generate_拆分学习.md` |
| WebUI 报 `HFValidationError: ...: ''` 的原因没写清 | 第七节补齐错误链（无模型目录 → 占位项 `model_path=""` → 空 repo id）、`cp -r ../minimind-3 ./minimind-3` 前置命令；6.5 与踩坑表同步 |
| Ollama 本地模型路线写成“Safetensors 目录直接导入” | 6.7.3–6.7.6 改为本机已验证的 GGUF 路线：修正转换器路径与 tokenizer 补丁、说明 `run` 只认模型名、Safetensors 导入会因缺 MLX 运行时失败，并记录 `minimind-local` 的创建与生成验证 |

---

## 附录 A：全流程命令速查（修正版 · 2060 12G 安全参数）

```bash
# 1. 拉取代码
git clone https://github.com/jingyaogong/minimind.git && cd minimind

# 2. 建环境
uv python install 3.10.16
uv venv --python 3.10.16 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu121
uv pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple

# 3. 下数据（默认只需两个 mini 文件）
modelscope download --dataset gongjy/minimind_dataset \
  --include 'pretrain_t2t_mini.jsonl' 'sft_t2t_mini.jsonl' --local_dir ./dataset

# 4. 两阶段训练（注意 cd trainer；已完成可跳过）
#    2060 12G 安全参数：pretrain 降 bs 并用 accum 补等效 batch
cd trainer
python3 train_pretrain.py --batch_size 16 --accumulation_steps 16
python3 train_full_sft.py --batch_size 8 --accumulation_steps 2
cd ..

# 5. 评测（根目录）
echo 0 | python3 eval_llm.py --weight full_sft --max_new_tokens 256
echo 0 | python3 eval_llm.py --weight pretrain --max_new_tokens 128

# 6. Tool Call（scripts/ 下）
cd scripts && python3 eval_toolcall.py --weight full_sft && cd ..

# 7. 转格式 → WebUI / API
cd scripts && python3 convert_model.py && cd ..
# 把 minimind-3/ 放进 scripts/ 后：
cd scripts && streamlit run web_demo.py

# 8. 后续分支（都在 trainer/ 下，均以 full_sft 为起点）
#    ★ 全部按 RTX 2060 12G 给的参数；只想快速学流程请看「附录 B」
cd trainer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 train_lora.py --batch_size 4 --accumulation_steps 8 --max_seq_len 256 \
  --log_interval 5 --num_workers 0

python3 train_distillation.py --teacher_use_moe 0 \
  --batch_size 4 --accumulation_steps 8 --max_seq_len 256 \
  --log_interval 5 --num_workers 0

python3 train_dpo.py --batch_size 2 --max_seq_len 512 --log_interval 5 --num_workers 0

# RL 三个脚本需先备好 ../../internlm2-1_8b-reward（仍在 trainer/ 下执行）
modelscope download --model Shanghai_AI_Laboratory/internlm2-1_8b-reward \
  --local_dir ../../internlm2-1_8b-reward

python3 train_grpo.py --batch_size 1 --num_generations 2 --max_gen_len 128 --max_seq_len 256
python3 train_ppo.py  --batch_size 1 --max_gen_len 128 --max_seq_len 256
python3 train_agent.py --batch_size 1 --num_generations 2 --max_gen_len 128 --max_seq_len 256
```

---

## 附录 B：快速验证一键脚本（RTX 2060 12 GB · 推荐先跑这个）

> 完整说明见「快速验证模式」一章。目标：每个阶段 **1~3 分钟**跑完并产出可加载权重，**不追求效果**。

```bash
cd trainer
nvidia-smi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# (1) 造迷你数据（缺哪个文件就跳过哪行，对应阶段也跳过）
head -n 128 ../dataset/sft_t2t_mini.jsonl      > ../dataset/quick_sft.jsonl
head -n 128 ../dataset/lora_medical.jsonl      > ../dataset/quick_lora.jsonl
head -n 64  ../dataset/dpo.jsonl               > ../dataset/quick_dpo.jsonl
head -n 32  ../dataset/rlaif.jsonl             > ../dataset/quick_rlaif.jsonl
head -n 32  ../dataset/agent_rl.jsonl          > ../dataset/quick_agent.jsonl

# (2) 各阶段（逐条跑，每条都是完整闭环）
# ① 预训练（quick 后缀不覆盖原版权重）
python3 train_pretrain.py --data_path ../dataset/quick_pretrain.jsonl --save_weight pretrain_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0

# ② 全参数 SFT（从 quick 预训练权重出发）
python3 train_full_sft.py --data_path ../dataset/quick_sft.jsonl \
  --from_weight pretrain_quick --save_weight full_sft_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0

python3 train_lora.py --data_path ../dataset/quick_lora.jsonl --lora_name lora_quick \
  --epochs 1 --batch_size 2 --max_seq_len 128 --log_interval 1 --save_interval 5 --num_workers 0

python3 train_distillation.py --teacher_use_moe 0 \
  --data_path ../dataset/quick_sft.jsonl --save_weight full_dist_quick \
  --epochs 1 --batch_size 2 --accumulation_steps 1 --max_seq_len 128 \
  --log_interval 1 --save_interval 5 --num_workers 0

python3 train_dpo.py --data_path ../dataset/quick_dpo.jsonl --save_weight dpo_quick \
  --epochs 1 --batch_size 2 --max_seq_len 256 --log_interval 1 --save_interval 5 --num_workers 0

# RL 前置：下载奖励模型到默认位置（仍在 trainer/ 下执行）
modelscope download --model Shanghai_AI_Laboratory/internlm2-1_8b-reward \
  --local_dir ../../internlm2-1_8b-reward

python3 train_grpo.py --data_path ../dataset/quick_rlaif.jsonl --save_weight grpo_quick \
  --epochs 1 --batch_size 1 --num_generations 2 --max_seq_len 128 --max_gen_len 64 \
  --log_interval 1 --save_interval 5 --num_workers 0 --debug_mode

python3 train_ppo.py --data_path ../dataset/quick_rlaif.jsonl --save_weight ppo_quick \
  --epochs 1 --batch_size 1 --max_seq_len 128 --max_gen_len 64 \
  --log_interval 1 --save_interval 5 --num_workers 0

python3 train_agent.py --data_path ../dataset/quick_agent.jsonl --save_weight agent_quick \
  --epochs 1 --batch_size 1 --num_generations 2 --max_seq_len 128 --max_gen_len 64 \
  --max_total_len 512 --log_interval 1 --save_interval 5 --num_workers 0 --debug_mode

# (2b) 可选：MoE 的预训练 / SFT / 真蒸馏 / 评测命令见「MoE 参数命令」小节（先跑通 Dense）

# (3) 回到根目录快速看一眼（不训练，几秒）
cd ..
echo 0 | python3 eval_llm.py --weight full_sft --max_new_tokens 32
```

> 验证新权重用 `--weight full_dist_quick` / `--weight dpo_quick` / `--weight grpo_quick` 等；
> LoRA 用 `echo 0 | python3 eval_llm.py --weight full_sft --lora_weight lora_quick --max_new_tokens 32`。
> **快速验证跑出来的权重回答变差是正常的**，别拿它判断训练成败。

## 附录 C：国密垂直数据集 GMT 训练与运行

`crypto/GM-Standards/GMT.jsonl` 是每条 `{"messages": [user, assistant]}` 的数据，和 CTF 数据集格式一致，用户问题里带 `GM/T 0002-2012` 这样的国密标号。第一版 4326 条全是同一模板问句、答案混入表格/函数原型/目录碎片，训练后模型明显学碎；第二版按长度一刀切到 1913 条，又把 SM4「4 算法结构」这种短而完整的条款删掉了。现已**重新整理为 2699 条**：问句多样但保留标号，答案平均 382 字，下限 120 字，短而完整的条款保留，目录页、HTML 表格、函数原型等低质片段为 0。旧 `full_sft_gmt` 权重需要用新数据重训。MiniMind 的 `SFTDataset` 只认 `conversations` 字段，所以实际训练用同目录的 `GMT_minimind.jsonl`（由前者转换而来，内容一一对应）。如果只想先验证闭环，先截一个小文件即可。

### 训练

在 `trainer/` 下执行：

```bash
cd trainer
source ../.venv/bin/activate          # 若已激活虚拟环境可跳过
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 train_full_sft.py \
  --data_path ../crypto/GM-Standards/GMT_minimind.jsonl \
  --from_weight full_sft --save_weight full_sft_gmt \
  --epochs 2 --batch_size 4 --accumulation_steps 1 --max_seq_len 512 \
  --learning_rate 5e-6 \
  --log_interval 10 --save_interval 200 --num_workers 0
# 产出 ../out/full_sft_gmt_768.pth
```

说明：

- 2060 12G 用 `batch_size 4 + max_seq_len 512`：等效 batch 仍为 4，但比原来的 `batch_size 1 + max_seq_len 1024` 少 4 倍 micro-step，速度更快且显存更稳；若 OOM，退到 `--batch_size 2 --accumulation_steps 2 --max_seq_len 512`。
- **（历史记录，已判定失败）** `--learning_rate 5e-6` 原本是为了避免 64M 模型在窄领域语料上灾难性遗忘；实测太保守，训完仍接近 `full_sft`，具体依据见下文。不要再把 5e-6 当作推荐值。
- 只跑通闭环：`head -n 128 ../crypto/GM-Standards/GMT_minimind.jsonl > ../dataset/quick_gmt.jsonl`，再把 `--data_path` 改成 `../dataset/quick_gmt.jsonl`。

### 新诊断：为什么前面都修了，效果仍不好

上一轮 `full_sft_gmt` / `yixiu` 仍会泛化、胡编（如「密码壁挂」「是的，sm2算法是……」）并不一定是数据或转换又坏了。按实测逐项排除：

- **不是用了旧数据 / 旧 GGUF**：`GMT.jsonl`、`GMT_minimind.jsonl` 都是 2026-12-13 20:59，新权重 `full_sft_gmt_768.pth` 是 21:04，GGUF `yixiu-64M-F16.gguf` 是 21:06；时间线是「数据 → 权重 → GGUF」，没有拿旧产物。
- **不是 GGUF 丢了 chat template**：`out/yixiu-64M/config.json` 里 `architectures=['Qwen3ForCausalLM']`、`model_type='qwen3'`、`vocab_size=6400`；虽然该 `config.json` 自身 `has chat_template: False`，但 GGUF 字节里能查到 `chat_template`、`<|im_start|>`、`<|im_end|>` 和 assistant 生成模板。
- **不是没有对应样本**：`SM2` 相关 314 条，`云服务器密码机` 73 条；「4.2.8 域元素到整数的转换」「A.2.1.4 高斯正规基」各 1 条。精确串 `sm2算法` 为 0 只是大小写/写法不同，不是缺数据。
- **真正问题是权重几乎没动**：`lr=5e-6` + 2 epochs 太保守。虽然多数 tensor 有变化，但整体幅度很小，模型行为仍接近 `full_sft`。

权重变化自检（在仓库根目录执行；对比的是旧失败权重）：

```bash
.venv/bin/python - <<'PY'
import torch
base=torch.load('out/full_sft_768.pth', map_location='cpu')
gmt=torch.load('out/full_sft_gmt_768.pth', map_location='cpu')
print('keys equal:', set(base)==set(gmt), 'n=',len(base))
tot=0.0; bn=0.0; changed=0
for k in base:
    a=base[k].float(); b=gmt[k].float()
    d=(a-b); tot += d.pow(2).sum().item(); bn += a.pow(2).sum().item()
    if d.abs().max().item()>0: changed+=1
print('changed tensors:', changed, '/', len(base))
print('relative L2 change:', (tot/bn)**0.5)
PY
```

> 上面保留的是当时实测命令原样；它只加载本地自己训练出的可信 `.pth`。若 PyTorch 版本支持，可给 `torch.load` 加 `weights_only=True` 更稳妥。

实测结果：

```text
keys equal: True n= 91
changed tensors: 85 / 91
relative L2 change: 0.006292153696797894
```

结论：85 / 91 说明确实训练过、且结构 key 完全一致；但相对 L2 只有 `0.0063`，对 64M 模型来说几乎可以忽略，自然学不出稳定的国密问答行为。这个证据比「感觉没学会」更可靠，所以优先调学习率和轮数，而不是继续改数据格式或 GGUF 模板。

### 新训练记录 / 推荐重试（待在有 GPU 的终端执行）

> 本会话环境 `torch.cuda.is_available()=False`、`nvidia-smi` 连不上驱动，所以下面命令尚未在这里代跑；请在你的 GPU 终端执行。旧 `full_sft_gmt_768.pth` 保留作失败样本，不要直接覆盖。

首选 full SFT（`lr=2e-5`，3 epochs）：

```bash
cd /home_hdd/donghui/projects/github/minimind/trainer
source ../.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 train_full_sft.py \
  --data_path ../crypto/GM-Standards/GMT_minimind.jsonl \
  --from_weight full_sft --save_weight full_sft_gmt_v2 \
  --epochs 3 --batch_size 4 --accumulation_steps 1 --max_seq_len 512 \
  --learning_rate 2e-5 \
  --log_interval 10 --save_interval 200 --num_workers 0
# 产出 ../out/full_sft_gmt_v2_768.pth
```

备选 LoRA（`lr=1e-4`，3 epochs）：

```bash
python3 train_lora.py \
  --data_path ../crypto/GM-Standards/GMT_minimind.jsonl \
  --lora_name lora_gmt_v2 \
  --epochs 3 --batch_size 4 --accumulation_steps 1 --max_seq_len 512 \
  --learning_rate 1e-4 \
  --log_interval 10 --save_interval 200 --num_workers 0
# 产出 ../out/lora_gmt_v2_768.pth
```

回到仓库根目录评测（`--repetition_penalty 1.2` 继续保留）：

```bash
cd /home_hdd/donghui/projects/github/minimind
source .venv/bin/activate

printf '1\n%s\n' '请说明《GM/T 0002-2012 SM4分组密码算法》中“4 算法结构”的内容。' | \
  python3 eval_llm.py --weight full_sft_gmt_v2 --max_new_tokens 512 --repetition_penalty 1.2

printf '1\n%s\n' '请说明 SM2 中“4.2.8 域元素到整数的转换”的内容。' | \
  python3 eval_llm.py --weight full_sft --lora_weight lora_gmt_v2 --max_new_tokens 512 --repetition_penalty 1.2
```

重训后的自检：把上面权重对比片段里的 `out/full_sft_gmt_768.pth` 改为 `out/full_sft_gmt_v2_768.pth`，期望相对 L2 明显大于 `0.0063`；如果仍在 0.01 量级，先查数据路径、学习率和 `--from_weight full_sft` 是否生效。

> 下文「运行 / 推理」里的 `--weight full_sft_gmt` 是旧失败权重的命令，保留作对照；按新记录重训后请改用 `--weight full_sft_gmt_v2`。若走 GGUF / Ollama，也要用新权重重新转换，不要继续复用 `out/yixiu-64M-F16.gguf`。

### 进一步排查：v2 仍不理想 → 过采样定位实验（已验证）

v2 把 lr 提到 `2e-5`、跑满 3 epochs 后，低温度评测（`--temperature 0.01 --top_p 1.0`）仍会胡编。继续往训练管线里查，最终结论是：**管线本身没问题，关键是目标条款在语料里占比太低，模型只弱记住了原句，没有学会规则**。

#### 排查证据

- **样本没丢、没截断**：`crypto/GM-Standards/GMT_minimind.jsonl:57` 是「4.2.8 域元素到整数的转换」的唯一一条样本。用训练侧 `SFTDataset(max_length=512)` 复现：prompt 451 字符 / 302 token，未截断，228 个答案 token 全部进入 loss，末尾 `<|im_end|>` 也在监督范围内。
- **训练确实跑完**：`checkpoints/full_sft_gmt_v2_768_resume.pth` 里 `epoch=2, step=675`，而 `675 = ceil(2699 / 4)`，即完整 3 epochs，不是半途保存。
- **确实学到了这条样本**：三版权重对该答案的 teacher-forcing loss：
  ```text
  full_sft             2.3292
  full_sft_gmt         1.6022
  full_sft_gmt_v2      0.7229
  ```
- **不是采样随机性**：CPU 上用同一 v2 权重复现，`temperature=0.01` 仍胡编；换掉空 `<think>` 前缀、把 `--repetition_penalty` 从 1.2 改成 1.0，输出依旧不对。空 think 前缀的 loss 是 `0.7218`，无 think 前缀是 `0.7229`，`--open_thinking 1` 是 `0.7778`，差异可忽略，都不是主因。
- **只是弱背原句，不是学会规则**：v2 在原问句 loss `0.7218`，两种改写问句分别是 `1.3020`、`1.2021`。
- **占比极低**：这条样本 228 个监督 token，全量约 `2699 × 273` 个监督 token，占约 `0.03%`；3 epochs 也只有约 684 个相关 token，基本被其余 2698 条淹没。

上面的 loss 可在仓库根目录用 CPU 复现（不需要 GPU）：

```bash
.venv/bin/python - <<'PY'
import json, torch
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
tok=AutoTokenizer.from_pretrained('model')
obj=json.loads(open('crypto/GM-Standards/GMT_minimind.jsonl').readlines()[56])
ans=obj['conversations'][1]['content']
questions={
  'original': obj['conversations'][0]['content'],
  'paraphrase1': 'SM2 标准里 4.2.8 节讲的是域元素到整数的转换，请问具体怎么转换？',
  'paraphrase2': '在 GM/T 0003.1-2012 中，若 q=2^m，如何把域元素 α 转换成整数 x？',
}
cfg=MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
for w in ['full_sft', 'full_sft_gmt', 'full_sft_gmt_v2', 'full_sft_gmt_428probe']:
    m=MiniMindForCausalLM(cfg)
    m.load_state_dict(torch.load(f'out/{w}_768.pth', map_location='cpu'), strict=True)
    m.eval()
    for name, q in questions.items():
        pre=f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        pid=tok(pre, add_special_tokens=False).input_ids
        ids=tok(pre+ans+'<|im_end|>\n', add_special_tokens=False).input_ids
        labels=[-100]*len(pid)+ids[len(pid):]
        with torch.no_grad():
            loss=m(torch.tensor([ids]), labels=torch.tensor([labels])).loss.item()
        print(w, name, round(loss, 4))
PY
```

> 同上面的权重自检片段：这里只加载本地自己训练出的可信 `.pth`；若 PyTorch 版本支持，可给 `torch.load` 加 `weights_only=True`。

#### 定位实验（已验证）：过采样 4.2.8

把这一条临时扩成 100 条（原句 40 份 + 4 种问法各 15 份），从 `full_sft` 重新训练：

```bash
cd /home_hdd/donghui/projects/github/minimind
.venv/bin/python - <<'PY'
import json
src='crypto/GM-Standards/GMT_minimind.jsonl'
obj=json.loads(open(src).readlines()[56])
q0=obj['conversations'][0]['content']
ans=obj['conversations'][1]['content']
qs=[
  q0,
  'SM2 标准中 4.2.8 节“域元素到整数的转换”是如何规定的？',
  '在 GM/T 0003.1-2012 里，域元素 α 转成整数 x 的规则是什么？',
  '请写出 q=2^m 时域元素到整数的转换公式。',
  '4.2.8 域元素到整数的转换，输入和输出分别是什么？'
]
with open('/tmp/gmt_428_overfit.jsonl','w') as f:
    for i, q in enumerate(qs):
        for _ in range(40 if i == 0 else 15):
            f.write(json.dumps({'conversations':[
                {'role':'user','content':q},
                {'role':'assistant','content':ans}
            ]}, ensure_ascii=False)+'\n')
print('wrote 100 samples')
PY

cd trainer
source ../.venv/bin/activate
python3 train_full_sft.py \
  --data_path /tmp/gmt_428_overfit.jsonl \
  --from_weight full_sft --save_weight full_sft_gmt_428probe \
  --epochs 3 --batch_size 4 --accumulation_steps 1 --max_seq_len 512 \
  --learning_rate 2e-5 --log_interval 5 --save_interval 25 --num_workers 0
```

评测（已实测正常复述公式）：

```bash
cd /home_hdd/donghui/projects/github/minimind
printf '1\n%s\n' '请依据《GM/T 0003.1-2012 SM2 椭圆曲线公钥密码算法 第 1 部分: 总则》说明“4.2.8 域元素到整数的转换”的规定。' | \
  python3 eval_llm.py --weight full_sft_gmt_428probe --max_new_tokens 256 \
  --repetition_penalty 1.2 --temperature 0.01 --top_p 1.0
```

结果：

```text
权重                           原问句    改写1     改写2    rel_L2_vs_full_sft
full_sft_gmt_v2               0.7218   1.3020   1.2021   0.040849
full_sft_gmt_428probe         0.0008   0.0011   0.0053   0.007041
```

注意：probe 的权重变化反而更小（`0.0070 < 0.0408`），效果却完美。**相对 L2 变化量不能当质量指标**，关键是训练信号有没有集中到目标知识上。

#### 修复方案

- 不再盲目加 lr 或 epochs：v2 已证明权重动得够多，瓶颈是数据分布。
- 正式做法是**多问法增强 + 过采样**：每条关键条款生成 5–10 种问法，答案保持标准原文或改写成自然说明；让关键条款合计占训练步数约 10%–20%，同时继续混合通用 SFT 数据，避免通用能力受损。
- 增强数据集放在 `crypto/GM-Standards/GMT_minimind_aug.jsonl`（`crypto/` 已被 `.gitignore` 忽略，不进 git），训练时改 `--data_path` 指向它：
  ```bash
  python3 train_full_sft.py \
    --data_path ../crypto/GM-Standards/GMT_minimind_aug.jsonl \
    --from_weight full_sft --save_weight full_sft_gmt_aug \
    --epochs 3 --batch_size 4 --accumulation_steps 1 --max_seq_len 512 \
    --learning_rate 2e-5 --log_interval 10 --save_interval 200 --num_workers 0
  ```
- 如果目标是**精确复述标准条文**，优先走 RAG：检索原文 + 让 64M 模型组织语言，比让它硬记公式可靠得多。
- 验收不要只看相对 L2；用「原问句 + 多种改写问句」的固定测试集看是否都能正确复述关键步骤。

### 运行 / 推理

回到仓库根目录执行：

```bash
cd ..
source .venv/bin/activate             # 若已激活虚拟环境可跳过
printf '1\n%s\n' '请说明《GM/T 0002-2012 SM4分组密码算法》中“4 算法结构”的内容。' | \
  python3 eval_llm.py --weight full_sft_gmt --max_new_tokens 512 --repetition_penalty 1.2
```

> `eval_llm.py` 先读 `[0] 自动测试 / [1] 手动输入` 菜单，再读提问。直接 `echo '问题' | python3 eval_llm.py ...` 会把问题当成菜单输入，报 `ValueError: invalid literal for int()`。上面的 `printf '1\n%s\n'` 是先选手动输入，再送问题。
> `--repetition_penalty` 原先硬编码为 1，64M 小模型在窄领域问答里容易进入「依次构建…」循环刷屏；现在已改成命令行参数，默认 1.1，GMT 权重建议显式给 1.2。
> 若走自动测试模式（`echo 0`），默认跑内置 8 条问题；指定自己的问题要用 `--prompt_file`，例如 `echo 0 | python3 eval_llm.py --weight full_sft_gmt --prompt_file /tmp/gmt_prompts.txt`。

交互式对话：

```bash
python3 eval_llm.py --weight full_sft_gmt --max_new_tokens 512
```

`eval_llm.py` 默认 `--load_from model --save_dir out`，会加载 `out/full_sft_gmt_768.pth`；模型结构参数要与训练一致（默认 `hidden_size 768` / `num_hidden_layers 8` / `--use_moe 0`）。
