"""
parts/python_decorator_context_demo.py
=====================================
用最小代码理解你在 traceback 里看到的这一行：

    torch/utils/_contextlib.py:121  def decorate_context(*args, **kwargs):

跑法（仓库根目录）：
    .venv/bin/python parts/python_decorator_context_demo.py

不用 torch 也能跑前半段；装了 torch 会自动跑后半段。

不同 torch 版本里这行可能显示 121 / 123 / 124，都是同一个包装函数 decorate_context。

一句话版
--------
@xxx() 把你的函数装进一个"带开关的盒子"：
调用时先打开开关（with 上下文），再执行函数，退出时自动关上。
traceback 里出现盒子的那一行，只是因为函数调用"路过"了它，
真正的错误在更下面你自己的函数里。
"""

import functools
import traceback


# ---------- 第 1 步：什么是"上下文"（with） ----------
class MyMode:
    """一个最简上下文管理器：进入时开灯，退出时关灯。"""

    def __enter__(self):
        print("  [开关] 进入：打开模式")
        return self

    def __exit__(self, exc_type, exc, tb):
        print("  [开关] 退出：关闭模式")
        return False  # False = 不吞掉异常，让它继续往外抛


# 不用装饰器的写法：
print("=== 1. 直接用 with ===")
with MyMode():
    print("  [函数] 我在模式里面执行")


# ---------- 第 2 步：装饰器 = 自动帮你写 with ----------
def my_mode(func):
    """模仿 torch 的做法：把函数包进 with，再返回新函数。"""

    @functools.wraps(func)
    def decorate_context(*args, **kwargs):  # ← 对应 torch 的 _contextlib.py:121
        with MyMode():
            return func(*args, **kwargs)

    return decorate_context


@my_mode
def hello(name):
    print(f"  [原函数] 你好，{name}")
    return name


print("\n=== 2. 用 @my_mode 装饰 ===")
hello("MiniMind")
print("  被包装后的名字:", hello.__name__, "（functools.wraps 保留了原名）")
print("  真正的原函数:", hello.__wrapped__)


# ---------- 第 3 步：为什么 traceback 会指到库里的那一行 ----------
@my_mode
def boom():
    raise RuntimeError("这是我自己函数里故意造的错误")


print("\n=== 3. 报错时 traceback 长什么样 ===")
try:
    boom()
except RuntimeError:
    traceback.print_exc()

print(
    """  怎么读上面这串 traceback（从下往上找）：
    1) 最后一行 RuntimeError: ... 是错误原因；
    2) 紧挨着的 boom() 那一行，才是你要改的代码；
    3) decorate_context / with MyMode() 那一行只是"盒子"，
       说明函数被调用时路过了包装层，不是出错的地方。
"""
)


# ---------- 第 4 步：torch 的真实版本 ----------
try:
    import torch
except ImportError:
    print("=== 4. 当前解释器没有 torch，跳过真实演示 ===")
else:
    print("=== 4. torch 的真实对应物：@torch.inference_mode() ===")

    @torch.inference_mode()
    def add_one(x):
        return x + 1

    print("  包装后的函数:", add_one)
    print("  被藏起来的原函数:", add_one.__wrapped__)
    print("  调用结果:", add_one(torch.tensor([1, 2])))

    @torch.inference_mode()
    def fail_inside_generate():
        # 模拟 generate 内部报错：traceback 会经过 torch 的 decorate_context
        raise RuntimeError("模拟 generate 内部出错")

    print("  下面这次 traceback 里就会出现 torch/utils/_contextlib.py 的包装行：")
    try:
        fail_inside_generate()
    except RuntimeError:
        traceback.print_exc()

    print(
        """  对照到 MiniMind：
    model/model_minimind.py:261 的 @torch.inference_mode()
    和上面 @my_mode 是同一个套路——推理时关掉 autograd 记账，省显存、更快。
    所以 eval_llm.py 里只管生成、不反传；一旦把它的输出拿去 backward，
    就会报 inference tensor 相关的错，而不是这里包装层的问题。
"""
    )
