"""Frozen local backbone, LoRA setup and state restoration for both phases."""

import math
from pathlib import Path
import os

from .paths import MODEL

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    WANDB_MODE="disabled",
)
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 20261223
WEIGHT = "adapter/adapter_model.safetensors"


def seed():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


def delta(a, b):
    d = sum((v - b[k]).square().sum().item() for k, v in a.items()) ** 0.5
    if not math.isfinite(d) or d <= 0:
        raise RuntimeError("Adapter did not change")
    return d


def update(model, opt):
    norm = torch.nn.utils.clip_grad_norm_(model.params, 1, error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(norm)


class Qwen:
    def __init__(self, model_dir=MODEL, micro=8):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 is required for this training profile")
        if torch.cuda.mem_get_info()[0] < (12 << 30):
            raise RuntimeError("Need 12 GiB free for this profile")
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.micro = micro
        backbone = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        backbone.config.use_cache = False
        self.model = get_peft_model(
            backbone,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )
        # Eval mode keeps the sampling and optimization networks identical. No
        # dropout is used. Training passes still have gradients enabled.
        self.model.eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if not self.params or any(
            "lora_" not in k
            for k, p in self.model.named_parameters()
            if p.requires_grad
        ):
            raise ValueError("Only low-rank adapters may be trained")

    def weights(self):
        return {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(
                self.model, save_embedding_layers=False
            ).items()
        }

    def restore(self, source):
        data = (
            load_file(str(source / "adapter_model.safetensors"))
            if isinstance(source, Path)
            else source
        )
        set_peft_model_state_dict(self.model, data)
        result = self.weights()
        if result.keys() != data.keys() or not all(
            torch.equal(result[k], v) for k, v in data.items()
        ):
            raise RuntimeError("Adapter restore mismatch")

    def save(self, out):
        out.mkdir(parents=True, exist_ok=False)
        save_file(
            self.weights(),
            str(out / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        cfg = self.model.peft_config["default"]
        cfg.inference_mode = True
        try:
            cfg.save_pretrained(out)
        finally:
            cfg.inference_mode = False
