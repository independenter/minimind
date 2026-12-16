# -*- coding: utf-8 -*-
"""minimind 模型加载与生成（延迟导入 torch）。

设备端约束：CPU 推理、单核。torch.set_num_threads(1) 在加载前设置；
taskset 绑核由 ai_client 负责。贪心解码保证同输入同输出。
"""
import os

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "model")
# vendored 布局（如 minimind 仓库 chsm_install/chsm_ai）：仓库根的 model/
_REPO_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "model")


def _model_dir():
    env = os.environ.get("CHSM_AI_MODEL_DIR")
    if env and os.path.isdir(env):
        return env
    if os.path.isdir(_MODEL_DIR):
        return _MODEL_DIR
    if os.path.isdir(_REPO_MODEL_DIR):
        return _REPO_MODEL_DIR
    return _MODEL_DIR


def _kb_ids():
    """加载知识库 id 集合供校验。"""
    try:
        import yaml
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "kb", "topics.yaml")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {t["id"] for t in data.get("topics", [])}
    except Exception:  # noqa: BLE001
        return None


class ModelHolder(object):
    """真实模型持有者。torch 导入失败或权重缺失时 ready=False。

    device/threads：部署默认 cpu + 单核（taskset 由 ai_client 负责）；
    离线评测可传 device="cuda"、threads=None 提速。
    """

    def __init__(self, weights_path=None, model_dir=None, device="cpu", threads=1):
        self.weights_path = weights_path
        self.model_dir = model_dir or _model_dir()
        self.device = device
        self.threads = threads
        self.model = None
        self.tokenizer = None
        self.ready = False
        self.error = None

    def load(self):
        try:
            import torch  # noqa: F401
        except ImportError as e:
            self.error = "torch unavailable: %s" % e
            return False
        torch = __import__("torch")
        if self.threads:
            torch.set_num_threads(self.threads)
        weights = self.weights_path or os.path.join(
            os.path.dirname(self.model_dir), "weights", "chsm_install_768.pth")
        if not os.path.isfile(weights):
            self.error = "weights missing: %s" % weights
            return False
        try:
            from transformers import AutoTokenizer
            from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            state = torch.load(weights, map_location=self.device)
            cfg = state.get("config", {}) if isinstance(state, dict) else {}
            config = MiniMindConfig(hidden_size=cfg.get("hidden_size", 768),
                                    num_hidden_layers=cfg.get("num_hidden_layers", 8))
            self.model = MiniMindForCausalLM(config)
            payload = state.get("model", state) if isinstance(state, dict) else state
            missing, unexpected = self.model.load_state_dict(payload, strict=False)
            if missing:
                raise RuntimeError("weights mismatch: missing=%s" % missing[:5])
            self.model.eval().to(self.device)
            self.ready = True
            return True
        except Exception as e:  # noqa: BLE001
            self.error = "load failed: %s" % e
            return False

    def generate(self, text, state_summary=""):
        """贪心生成：max_new_tokens=64。返回原始文本。"""
        import torch
        from chsm_ai import prompt as prompt_mod
        prompt = prompt_mod.build_prompt(text, state_summary, self.tokenizer)
        input_ids = torch.tensor(prompt["input_ids"], dtype=torch.long).to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids.unsqueeze(0),
                max_new_tokens=64,
                do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = output_ids[0][input_ids.shape[0]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=False)
