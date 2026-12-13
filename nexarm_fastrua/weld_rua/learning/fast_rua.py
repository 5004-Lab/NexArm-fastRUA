"""Optional Fast-RUA-4B-SFT backbone. Local only. No generated Python is executed."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..files import digest

PROMPT = (
    "你在离线运枪模拟器中。依据工件图像、经验和任务选择运枪工具。只写一行 Python 模拟调用，不访问设备。"
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Offline trajectory simulator only.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
]


def check_base(path: Path):
    info = json.loads((path / "config.json").read_text("utf-8"))
    if info["model_type"] != "qwen3_5" or info["text_config"]["hidden_size"] != 2560:
        raise ValueError("需要本地 Fast-RUA-4B-SFT (Qwen3.5)")
    sha = digest(path / "model.safetensors")
    manifest = path / ".verified.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text("utf-8-sig"))["files"]
        expected = next(r["Sha256"] for r in files if r["Path"] == "model.safetensors")
        if sha.lower() != expected.lower():
            raise ValueError("基座文件摘要不一致")
    return sha


class FastRUA(nn.Module):
    """Graph soft tokens -> VLM prompt hidden state -> continuous decoder.

    Keep the visual placeholders and multimodal rotary positions on the native
    Qwen path. At block 27 inject into four prefix positions. Frozen lower
    layers need no activation gradients, even during paired training.
    """

    def __init__(self, path: Path, device="cuda", quantized=False, adapter=None):
        super().__init__()
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.sha = check_base(path)
        self.device_name = device
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        kw = {}
        if quantized:
            if device != "cuda":
                raise ValueError("NF4 requires CUDA")
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
        base = AutoModelForImageTextToText.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="sdpa",
            **kw,
        )
        base.config.use_cache = False
        base.requires_grad_(False)
        if adapter:
            self.net = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
        else:
            # Attention in the last two full-attention layers of the 4B checkpoint.
            cfg = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                bias="none",
                target_modules=r".*language_model\.layers\.(27|31)\.self_attn\.(q_proj|v_proj)",
            )
            self.net = get_peft_model(base, cfg)
        self.bridge = nn.ModuleDict(
            {
                "prefix": nn.Sequential(nn.Linear(48, 2560), nn.Tanh()),
                "hidden": nn.Sequential(nn.LayerNorm(2560), nn.Linear(2560, 48), nn.Tanh()),
            }
        ).to(device)
        self.cached = {}

    def encode(self, item, image, supervise=True, caption=False):
        from PIL import Image

        prompt = "描述图中已有记录的人工操作。" if caption else item["instruction"]
        continuation = item.get("continuation", False)
        system = "根据画面和已观测的动作估计后续二维位移。" if continuation else PROMPT
        messages = [
            {"role": "system", "content": "简述可见动作。" if caption else system},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.open(image).convert("RGB").resize((192, 128))},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        proc = self.processor
        data = proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
            tools=None if caption or continuation else TOOLS,
        )
        targets = []
        if supervise:
            if caption:
                text = item["caption"]
            else:
                code = "sim.trace('" + item["geometry"] + "')"
                text = (
                    "<tool_call>\n<function=python>\n<parameter=code>\n"
                    + code
                    + "\n</parameter>\n</function>\n</tool_call>"
                )
                if item.get("kind") == "expert" and item.get("reviewed"):
                    # Expert rationale is a supervised answer. It cannot be part
                    # of the input readout used for generating the same motion.
                    text = item["description"] + "。" + item["reason"] + "\n" + text
            targets = proc.tokenizer.encode(text, add_special_tokens=False) + [
                proc.tokenizer.eos_token_id
            ]
        # Insert positions before the conversation, outside all image spans.
        ids = data["input_ids"]
        pad = proc.tokenizer.pad_token_id
        length = ids.shape[1] + 4
        extra = ids.new_tensor([targets])
        data["input_ids"] = torch.cat([ids.new_full((1, 4), pad), ids, extra], dim=1)
        data["attention_mask"] = torch.ones_like(data["input_ids"])
        if "mm_token_type_ids" in data:
            data["mm_token_type_ids"] = F.pad(data["mm_token_type_ids"], (4, len(targets)))
        return {k: v for k, v in data.items() if torch.is_tensor(v)}, length

    def forward(self, tokens, item, image, supervise=True, caption=False):
        # Single-example microbatches. LM labels are strictly after the readout.
        cache_key = (item["id"], supervise, caption, item.get("continuation", False))
        if cache_key not in self.cached:
            self.cached[cache_key] = self.encode(item, image, supervise, caption)
        inputs, n = self.cached[cache_key]
        inputs = {
            k: v.to(self.device_name, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        base = self.net.get_base_model()
        block = base.model.language_model.layers[27]
        prefix = self.bridge["prefix"](tokens)

        def inject(_, args):
            hidden = args[0]
            if hidden.shape[1] != inputs["input_ids"].shape[1]:
                raise ValueError("图前缀长度不匹配")
            rms = hidden[:, :4].float().square().mean(-1, keepdim=True).sqrt().detach()
            edited = hidden[:, :4] + (prefix * rms * 0.5).to(hidden.dtype)
            return (torch.cat([edited, hidden[:, 4:]], dim=1), *args[1:])

        handle = block.register_forward_pre_hook(inject)
        try:
            out = base.model(**inputs, use_cache=False, return_dict=True)
        finally:
            handle.remove()
        hidden = out.last_hidden_state
        state = self.bridge["hidden"](hidden[:, n - 1].float())
        if supervise:
            scores = base.lm_head(hidden[:, n - 1 : -1])[0].float()
            loss = F.cross_entropy(scores, inputs["input_ids"][0, n:])
        else:
            loss = state.new_zeros(())
        return state, loss
