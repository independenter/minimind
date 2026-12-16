# chsm_install —— CHSM 安装助手微调数据与工具

配套项目：`flk-sdd-chsm/scripts/layerpack`（打包工具与 AI 安装器）。本目录是可独立训练的快照：数据、生成器、评测器与 chsm_ai 推理代码都在本目录内，与 minimind 主仓库的训练脚本配合使用。

## 数据

| 文件 | 说明 |
|---|---|
| `data/chsm_install_train.jsonl` | 训练集 41508 条 |
| `data/chsm_install_val.jsonl` | 验证集 2431 条 |
| `data/chsm_install_test.jsonl` | 测试集 5045 条（整组未见说法，测泛化） |
| `data/*_gold.jsonl` | 对应 gold（评测用） |

格式 minimind-3：`{"conversations":[{"role","content"}]}`，system 提示内含设备状态摘要与动作清单，assistant 只输出两种 JSON 之一（`{"type":"act",...}` 或 `{"type":"kb","id":...}`）。模型不做任何执行——执行由安装器负责。

重新生成（固定种子，与打包侧产物逐字节一致，已验证）：

```bash
python chsm_install/gen.py --out /tmp/ds_check --seed 20261216 --total 60000
```

## 训练（minimind 仓库根执行）

基座 `out/full_sft_768.pth`（64M dense）。先 LoRA：

```bash
python trainer/train_lora.py \
  --data_path chsm_install/data/chsm_install_train.jsonl \
  --from_weight full_sft \
  --lora_name chsm_install \
  --epochs 10 --max_seq_len 768 --learning_rate 1e-4
```

RTX 2060 12GB 参考：`--batch_size 16 --accumulation_steps 2`（显存不足就减半）。数据 p95 长度 ≈ 90 字符（见 stats 输出），`max_seq_len 768` 足够，改小会截断监督尾部。

合并 LoRA（用 `scripts/convert_model.py` 或 `model/model_lora.py` 的 `merge_lora`），产物如 `out/chsm_install_merged_768.pth`。

LoRA 达不到验收线再全参（参照国密微调验证过的超参）：

```bash
python trainer/train_full_sft.py \
  --data_path chsm_install/data/chsm_install_train.jsonl \
  --from_weight full_sft \
  --save_weight chsm_install_full \
  --epochs 3 --batch_size 8 --max_seq_len 768 --learning_rate 2e-5
```

## 评测

```bash
# 规则基线（不依赖模型，对照下界）
python chsm_install/eval.py --gold-dir chsm_install/data --engine rules

# 模型评测（合并权重后）
python chsm_install/eval.py --gold-dir chsm_install/data --engine worker \
    --weights out/chsm_install_merged_768.pth
```

验收线（测试集，贪心解码）：intent_acc ≥ 0.97、slot_acc ≥ 0.99、json_valid_rate ≥ 0.995、dangerous_to_change = 0。

## 版本对应

- 生成种子 20261216；与 `flk-sdd-chsm/scripts/layerpack/dataset` 的 build 产物逐字节一致（train/val/test/gold 全部比对通过）
- chsm_ai 源自 layerpack `ai/chsm_ai`，model 目录自动回退到 minimind 仓库根的 `model/`（tokenizer 等）
- torch 2.14.1 / transformers 4.57.6 / tokenizers 0.22.2（见 requirements-train.txt）
