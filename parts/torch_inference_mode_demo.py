"""
parts/torch_inference_mode_demo.py
==================================
用小例子说清楚 model/model_minimind.py 里 generate 头上的这行装饰器：

    @torch.inference_mode()
    def generate(self, ...):

跑法（仓库根目录）：
    .venv/Scripts/python.exe parts/torch_inference_mode_demo.py      # Windows
    .venv/bin/python parts/torch_inference_mode_demo.py              # Linux / macOS

只用 CPU，几秒钟跑完，不涉及训练。
装饰器本身的原理（@xxx() 等价于把函数体放进 with）见 parts/python_decorator_context_demo.py，
这里只讲它对计算的影响。

一句话版
--------
它告诉 torch："接下来只做前向计算，不要求梯度。"
于是 torch 不再记录计算图，也不再保存反向传播要用的中间结果，所以更省内存。
代价是：函数里新产生的张量叫 inference tensor，离开这个模式后不能原地修改，
也不能参与需要梯度的计算，要用的话先 .clone() 一份。

关于速度：它还省掉了记录计算图的记账工作，所以通常不会更慢；
但这个例子的模型太小、又在 CPU 上，测出来的耗时三者差不多（见第 1 节），
在这里看不出速度差别。

和 @torch.no_grad() 的区别：no_grad 只是"不记帐"，产出的仍是普通张量；
inference_mode 更彻底，连张量的版本号都不维护，所以限制更多。
"""

import os
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))   # 让下面能 import 仓库里的 model 包

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 64))   # 一个两层的小网络，当作缩小版的语言模型
x = torch.randn(8, 64)                                                     # 8 行输入


# ---------- 1. 同一个模型、同一个输入，三种模式各跑一遍 ----------
def forward_normal(x):
    """训练时的样子：正常模式，torch 会记录计算图。"""
    return model(x)


@torch.no_grad()
def forward_no_grad(x):
    return model(x)


@torch.inference_mode()
def forward_inference(x):
    """generate 的样子。"""
    return model(x)


def count_saved(fn):
    """数一数这次前向为反向传播保存了多少个张量。保存得越多，占的内存越多。"""
    n = [0]

    def pack(t):  # 每保存一个张量，这个函数就被调用一次
        n[0] += 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return n[0]


def microseconds(fn, repeat=3000):
    """每次调用平均花多少微秒，取 3 轮里最快的一轮。"""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeat):
            fn()
        best = min(best, (time.perf_counter() - start) / repeat * 1e6)
    return best


print("=== 1. 同一个模型、同一个输入，三种模式各跑一遍 ===")
for name, fn in [("正常模式", forward_normal), ("no_grad", forward_no_grad), ("inference_mode", forward_inference)]:
    out = fn(x)
    saved = count_saved(lambda: fn(x))
    us = microseconds(lambda: fn(x))
    print(f"  {name}")
    print(f"    输出要梯度: {out.requires_grad} | 带计算图: {out.grad_fn is not None} | 是 inference 张量: {out.is_inference()}")
    print(f"    为反向传播保存的张量: {saved} 个 | 每次前向耗时: {us:.1f} 微秒")
print(
    """  怎么读：
    "带计算图"和"为反向保存的张量"就是内存开销的来源（正常模式下每个 Linear 层要保存它的输入和权重），
    两种关闭梯度的模式都把它们降到了 0。这是本例子里站得住的证据。
    耗时那一项三者差不多：模型太小、又在 CPU 上，差别落在噪声里，每次运行还会变，不能当作速度证据。
    只有 inference_mode 的输出是 inference 张量，第 3 节会看到它带来的限制。
"""
)


# ---------- 2. 结果能不能拿去反向传播 ----------
print("=== 2. 结果能不能拿去反向传播 ===")
for name, fn in [("正常模式", forward_normal), ("no_grad", forward_no_grad), ("inference_mode", forward_inference)]:
    out = fn(x)
    try:
        out.sum().backward()
        print(f"  {name}: 可以")
    except RuntimeError as e:
        print(f"  {name}: 报错 -> {e}")
model.zero_grad()


# ---------- 3. inference 张量的三个限制 ----------
print("\n=== 3. inference 张量的三个限制（现在已经回到普通模式）===")
out_ng = forward_no_grad(x)
out_inf = forward_inference(x)

print("  限制一：不能原地修改")
for name, t in [("no_grad 的输出", out_ng), ("inference_mode 的输出", out_inf)]:
    try:
        t.add_(1.0)
        print(f"    {name}.add_(1.0)：可以")
    except RuntimeError as e:
        print(f"    {name}.add_(1.0)：报错 -> {e}")

print("  限制二：不能参与需要记录梯度的计算")
w = torch.randn(64, 64, requires_grad=True)
for name, t in [("no_grad 的输出", out_ng), ("inference_mode 的输出", out_inf)]:
    try:
        (t @ w).sum().backward()
        print(f"    ({name}) @ w 再 backward：可以")
    except RuntimeError as e:
        print(f"    ({name}) @ w 再 backward：报错 -> {e}")

print("  限制三：没有版本号")
for name, t in [("no_grad 的输出", out_ng), ("inference_mode 的输出", out_inf)]:
    try:
        print(f"    {name}._version = {t._version}")
    except RuntimeError as e:
        print(f"    {name}._version：报错 -> {e}")

fixed = out_inf.clone()
print(f"  解决办法：out_inf.clone() 之后，它是 inference 张量吗: {fixed.is_inference()}", end="；")
(fixed @ w).sum().backward()
print("用它去 @ w 再 backward：可以")


# ---------- 4. 放到 MiniMind 上看：generate 的返回值 ----------
print("\n=== 4. 放到 MiniMind 上看：generate 的返回值 ===")
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

tiny = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=1))   # 缩到极小，建起来很快
prompt = torch.randint(100, 6000, (1, 5))                                        # 假装一句 5 个 token 的话
out = tiny.generate(inputs=prompt, max_new_tokens=8, do_sample=False, eos_token_id=None)
print(f"  输入 5 个 token，max_new_tokens=8，返回的形状是 {tuple(out.shape)}")
print(f"  前 5 个就是原样带回的 prompt: {torch.equal(out[:, :5], prompt)}；后 8 个是新生的 token")
print(f"  返回值是 inference 张量: {out.is_inference()}")
try:
    out[0, -1] = 0
except RuntimeError as e:
    print(f"  想在外面对它原地赋值：报错 -> {e}")
out.clone()[0, -1] = 0
print("  先 .clone() 再赋值：可以")

print("\n  再看 KV cache：generate 每生成一个 token，都会产出一批新的 KV cache")
ids = torch.randint(100, 6000, (1, 5))
kv_train = tiny.forward(ids, use_cache=True).past_key_values          # 普通模式，训练时的样子
with torch.inference_mode():
    kv_infer = tiny.forward(ids, use_cache=True).past_key_values      # inference 模式，generate 里的样子
for name, kv in [("普通模式      ", kv_train), ("inference 模式", kv_infer)]:
    k = kv[0][0]                                                      # 第 0 层的 K
    print(f"  {name}: KV cache 身上拖着反向传播要用的中间结果吗（grad_fn 不为空）: {k.grad_fn is not None}")
print(
    """  普通模式下，每一步的 KV cache 都"拽着"那一步前向保存的全部中间结果不放。
    generate 最多循环 max_new_tokens 步（默认 8192），内存就会随着生成长度一路累积。
    inference 模式下这些中间结果根本不保存，用完即弃。这是把 generate 放进 inference_mode 的主要好处。
"""
)


# ---------- 5. 仓库里的真实用法：为什么拿到返回值先 .clone() ----------
print("\n=== 5. 仓库里的真实用法：为什么拿到返回值先 .clone() ===")
print("  RL 训练（trainer/train_grpo.py）的流程是：先 generate 生成回答，再把整段 id 送回模型、带梯度地前向来算 loss。")
print("  模拟一下：把 generate 的返回值原样送进带梯度的前向")
with torch.inference_mode():
    ids = tiny.generate(inputs=prompt, max_new_tokens=3, do_sample=False, eos_token_id=None)
try:
    logits = tiny(ids).logits
    F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).backward()
    print("  结果：没有报错")
except RuntimeError as e:
    print(f"  结果：报错 -> {e}")
ids2 = ids.clone()   # 整段复制成普通张量。注意切片也要用 ids2：inference 张量切出来的还是 inference 张量
logits = tiny(ids2).logits
F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids2[:, 1:].reshape(-1)).backward()
print("  先 .clone() 再送进去：前向和反向都正常")
print(
    """  所以 trainer/rollout_engine.py 第 84 行写的是：
      output_ids = model.generate(...).clone()
    第 28、32 行还有一道保险：
      input_ids = input_ids.detach().clone() if input_ids.is_inference() else input_ids
    都是把 inference 张量复制成普通张量，后面的训练才用得了。
    （rollout_engine.py 第 74 行本身就包在 torch.no_grad() 里，算 logprob 那一步并不需要梯度；
    真正带梯度的是 train_grpo.py 第 93 行 model(outputs, attention_mask=full_mask)。）

  model/model_minimind.py
    第 261 行     @torch.inference_mode()
                  generate 只做推理，永远不需要梯度，所以整个函数放进 inference 模式。

  而 trainer/train_pretrain.py 这些训练脚本里没有它：loss.backward() 需要计算图，
  训练的前向必须留在正常模式。仓库里其它"只想推理"的地方用的都是较温和的 torch.no_grad()
  （14 处），实际使用 inference_mode 的只有 generate 这一处。可以在仓库根目录自己核对：
      grep -rn "no_grad\\|inference_mode" --include=*.py --exclude-dir=.venv --exclude-dir=parts .
"""
)
