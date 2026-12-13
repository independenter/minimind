# `eval_llm.py` 的 `model.generate` 是怎么跑起来的

> 对应源码：`eval_llm.py:81-105`、`model/model_minimind.py:239-293`、`trainer/trainer_utils.py:78-86`
>
> 这份拆分只回答两个疑问：**随机种子在干什么**，以及 **`model` 为什么有 `generate` 方法**。

## 0. 一句话结论

`model` 确实有 `generate`：`MiniMindForCausalLM` 虽然继承了 `GenerationMixin`，但在 `model/model_minimind.py:262` **自己覆盖了一个 `generate`**。所以 `eval_llm.py:100` 调用的不是 transformers 的默认实现，而是 MiniMind 手写的逐 token 采样循环。

## 1. 先确认 `model` 是什么

`eval_llm.py:init_model()` 有两条分支：

| `--load_from` | 怎么拿到模型 | 最终类 |
| --- | --- | --- |
| `model`（默认） | `MiniMindForCausalLM(MiniMindConfig(...))` + `load_state_dict(..., strict=True)` 读 `out/*.pth` | `MiniMindForCausalLM` |
| `./minimind-3` 等目录 | `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` | 仍是 `MiniMindForCausalLM`（转换时 `register_for_auto_class` 把 `auto_map` 写进了 config，`trust_remote_code=True` 就是为解析它） |

两条路径的最后都是这个类（`model/model_minimind.py:239`）：

```python
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
```

继承 `GenerationMixin` 是为了“借壳”拿到 HF 的 `generate` 接口形态；但类里又定义了同名方法，按 Python 的 MRO，**子类自己的 `generate` 优先**，父类版本被覆盖。

可以在仓库根目录用一条命令自证：

```bash
.venv/bin/python - <<'PY'
import inspect
from model.model_minimind import MiniMindForCausalLM
print(MiniMindForCausalLM.generate.__qualname__)
print(inspect.getsourcefile(MiniMindForCausalLM.generate))
PY
# MiniMindForCausalLM.generate
# .../minimind/model/model_minimind.py
```

## 2. 拆开 `generate`（`model/model_minimind.py:262-293`）

```text
eval_llm.py:100  model.generate(...)
        │
        ▼
MiniMindForCausalLM.generate          model_minimind.py:262
        │
        ├─ 每次循环只把「新 token」送进 forward，旧的 KV cache 直接复用
        ▼
MiniMindForCausalLM.forward           model_minimind.py:250
        ▼
MiniMindModel → Attention(QK-RMSNorm + RoPE + SDPA) + FFN/MoE
```

按行号逐段看：

| 行号 | 做什么 | 为什么要这样 |
| --- | --- | --- |
| 263 | 校验 `0 < temperature < inf`（`do_sample=True` 时） | 这就是 `eval_llm.py` 里 temperature 不能设 0 的原因 |
| 264-265 | `input_ids` / `attention_mask` 按 `num_return_sequences` 复制 | 一条 prompt 同时生成多条候选 |
| 266-267 | 取出外部传入的 `past_key_values`；`finished` 记录每条序列是否已遇到 EOS | 支持续写和多序列独立结束 |
| 268 | `streamer.put(input_ids.cpu())` | 先把 prompt 交给 `TextStreamer`，它按 `skip_prompt=True` 拦住不打印 |
| 269 | `for _ in range(max_new_tokens)` | 一个迭代 = 生成一个 token，不是一次前向出整句 |
| 270-271 | `past_len = past_key_values[0][0].shape[1]`；`forward(input_ids[:, past_len:], ..., past_key_values, use_cache=True)` | **KV cache 的核心**：第一步吃完整 prompt，之后只吃刚生成的 1 个 token，避免重复计算 |
| 272 | `attention_mask` 尾部补 1 | 序列变长，mask 要同步增长 |
| 273 | `logits = outputs.logits[:, -1] / temperature` | 只取最后位置的词表分布；温度越大分布越平，采样越随机 |
| 274-276 | `repetition_penalty` | 对已出现过的 token 的 logit 做缩放，抑制复读 |
| 277-278 | `top_k` 截断 | 只保留概率最高的 k 个候选 |
| 279-282 | `top_p` 截断 | 按累计概率超过 `top_p` 的位置屏蔽尾部候选（nucleus sampling） |
| 283 | `torch.multinomial(softmax(logits))` 或 `argmax` | 有采样按概率抽，无采样取最大——**随机性就发生在这里** |
| 284 | 已 `finished` 的序列强制填 EOS | 短序列结束后不再“偷跑” |
| 285-287 | 拼回 `input_ids`、更新 `past_key_values`、推给 streamer | 流式输出就是这一步逐 token 打印的 |
| 288-290 | 更新 `finished`，全部结束就 `break` | 不必等满 `max_new_tokens` |
| 291-293 | `streamer.end()`；按需返回 `(generated_ids, past_kv)` | 默认只返回 **prompt + 新 token** 拼好的完整序列 |

## 3. 回到 `eval_llm.py` 怎么接住返回值

`generated_ids` 包含 prompt，所以 `eval_llm.py:106` 要把前面一段切掉：

```python
response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
```

`eval_llm.py:108-109` 用总长度减去 prompt 长度，得到实际生成 token 数并算 `tokens/s`。

## 4. 随机种子的意义（`eval_llm.py:87`）

```python
setup_seed(random.randint(0, 31415926))
```

- `setup_seed`（`trainer/trainer_utils.py:78-86`）会一次固定 `random`、`numpy`、`torch`、`torch.cuda` 的随机数，并打开 cuDNN 确定性、关掉 benchmark。
- 真正被消费的是第 283 行的 `torch.multinomial`：同一个 seed + 同一个 prompt + 同一份权重 → 输出序列一致。
- 外面套 `random.randint(...)` 是让**批量测试里每条问题换一个种子**，否则 8 条问题会用同一串随机流，难以看出模型对不同输入的真实反应，也不方便复现单条结果。
- 想让某条问题可复现：把这一行换成 `setup_seed(42)` 即可；注意别去设 `temperature=0`，源码会拒绝。

## 5. 常见误解

- **“继承了 `GenerationMixin`，就不用自己写 `generate` 了”** —— 可以继承，但这里显式覆盖了；想看父类版本得写 `super().generate(...)`，代码里并没有。
- **“`--load_from ./minimind-3` 会是另一套生成逻辑”** —— 仍是这个类，转格式只是把权重和 config 换成 Transformers 目录形态。
- **“`streamer` 会改变生成结果”** —— 不会；它只接收 `put()` 来的 token 做解码打印，采样结果由 `multinomial` 决定。
- **“种子固定了，输出就一定逐字一致”** —— 同一台机器、同一权重、同一 prompt 下成立；换卡/换精度/换 transformers 版本都可能变化。

## 6. 想继续往下读

- KV cache 在模型侧的实现：`model/model_minimind.py` 里 `Attention.forward` 的 `past_key_values` 拼接逻辑。
- 训练侧为什么也有 `setup_seed`：`trainer/train_*.py` 里同样调用它，目的是让训练数据顺序和 mask 增广可复现。
- 部署侧为什么第三方引擎也能接住：见 `Minimind_学习笔记_修正版.md` 6.7 节（Transformers → GGUF → Ollama / llama.cpp / vLLM）。
