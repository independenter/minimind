#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 CHSM 安装助手 LoRA 权重到 full_sft 基座，输出 fp16 全量权重。

用法（minimind 仓库根执行）: python chsm_install/merge_chsm_lora.py
产物: out/chsm_install_merged_768.pth（约 137MB，设备端 AI 层直接可用）
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora

BASE = "out/full_sft_768.pth"
LORA = "out/lora_chsm_install_768.pth"
OUT = "out/chsm_install_merged_768.pth"


def main():
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8)
    model = MiniMindForCausalLM(config)
    state = torch.load(BASE, map_location="cpu")
    payload = state.get("model", state) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(payload, strict=False)
    assert not missing, "基座权重缺失: %s" % missing[:5]
    apply_lora(model, rank=16)
    merge_lora(model, LORA, OUT)
    size = os.path.getsize(OUT)
    print("MERGED %s (%d bytes, %.2f MB)" % (OUT, size, size / 1048576))


if __name__ == "__main__":
    main()
