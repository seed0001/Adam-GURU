"""
Lineage Mistral 7B QLoRA: Fine-tune Mistral 7B (open weights) on Adam's voice via QLoRA.
Uses the same lineage_training_data.txt as the small custom transformer.
Saves LoRA adapters; inference loads base + adapters.

Requires: transformers, peft, bitsandbytes, trl, accelerate
For AMD RX 9070: Install PyTorch ROCm and bitsandbytes ROCm wheel (see docs/MISTRAL_QLORA_SETUP.md).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

# Lazy imports to allow system to run without QLoRA deps
def _check_imports() -> tuple[bool, str]:
    try:
        import torch
        import transformers
        import peft
        import trl
    except ImportError as e:
        return False, str(e)
    return True, ""

def _get_device() -> str:
    """Prefer cuda (ROCm PyTorch on AMD also reports cuda), else cpu."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _parse_training_pairs(text: str, max_seq_length: int) -> list[dict]:
    """
    Parse User:/Child: pairs from lineage_training_data.txt.
    Returns list of {"text": "[INST] User: X [/INST] Child: Y"} for SFT.
    Skips lines that don't match the pair format (e.g. legacy narrative).
    """
    import re
    rows = []
    # Find all User: ... Child: ... pairs (sequential)
    pattern = re.compile(
        r"User:\s*(.+?)\s*Child:\s*(.+?)(?=\s*User:|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        user_part = m.group(1).strip()
        child_part = m.group(2).strip()
        if user_part and child_part and len(user_part) > 2 and len(child_part) > 2:
            formatted = f"[INST] User: {user_part} [/INST] Child: {child_part}"
            rows.append({"text": formatted})
    return rows


def train(
    state_dir: Path,
    steps: int = 300,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 2e-4,
    max_seq_length: int = 512,
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
    lora_r: int = 32,
    lora_alpha: int = 64,
    device: Optional[str] = None,
) -> tuple[float, int]:
    """
    Fine-tune Mistral 7B with QLoRA on lineage_training_data.txt.
    Returns (final_loss, steps_run). Saves LoRA adapters to state_dir/lineage_mistral_lora/.
    """
    ok, err = _check_imports()
    if not ok:
        raise RuntimeError(f"QLoRA dependencies missing: {err}. Install with: pip install -r requirements_qlora.txt")

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    state_dir = Path(state_dir)
    data_path = state_dir / "lineage_training_data.txt"
    adapter_dir = state_dir / "lineage_mistral_lora"

    if not data_path.exists():
        return 0.0, 0

    text = data_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
    if len(text) < 200:
        return 0.0, 0

    # On Windows, bf16 is used (no bitsandbytes ROCm); cap seq length to fit 16GB VRAM
    if os.name == "nt" and max_seq_length > 256:
        max_seq_length = 256

    # Parse User:/Child: pairs and format as [INST] ... [/INST] ... for instruction tuning
    rows = _parse_training_pairs(text, max_seq_length)
    if not rows:
        return 0.0, 0

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list(rows)
    device = device or _get_device()
    if device != "cuda":
        raise RuntimeError(
            "QLoRA training requires a GPU (CUDA or ROCm). "
            "Install PyTorch for your GPU. See docs/MISTRAL_QLORA_SETUP.md for AMD RX 9070."
        )

    # 4-bit QLoRA needs bitsandbytes ROCm, which isn't available on Windows. Use bf16 LoRA directly.
    use_4bit = False
    if os.name != "nt":  # Try 4-bit only on non-Windows (Linux has bitsandbytes ROCm)
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=bnb_config,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
            )
            model.gradient_checkpointing_enable()
            model = prepare_model_for_kbit_training(model)
            use_4bit = True
        except (RuntimeError, OSError) as e:
            if any(x in str(e).lower() for x in ("bitsandbytes", "rocm", "libbitsandbytes", "conversion", "quantize")):
                print(f"[lineage_mistral] bitsandbytes 4-bit unavailable, falling back to bf16 LoRA")
    if not use_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        )
        model.gradient_checkpointing_enable()
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(adapter_dir),
        per_device_train_batch_size=batch_size if use_4bit else 1,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        max_steps=steps,
        save_strategy="steps",
        save_steps=max(1, steps // 3),
        save_total_limit=2,
        logging_steps=max(1, steps // 10),
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        fp16=False,
        bf16=torch.cuda.is_bf16_supported() if device == "cuda" else True,
        report_to="none",
        dataset_text_field="text",
        max_length=max_seq_length,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    log_history = trainer.state.log_history
    final_loss = 0.0
    for entry in reversed(log_history):
        if "loss" in entry:
            final_loss = float(entry["loss"])
            break
    return final_loss, steps


def generate(
    state_dir: Path,
    prompt: str,
    max_new_tokens: int = 150,
    temperature: float = 0.85,
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
    device: Optional[str] = None,
) -> str:
    """
    Run fine-tuned Mistral + LoRA on a prompt; return generated text (the child's reply).
    Returns empty string if adapters missing or on error.
    """
    ok, err = _check_imports()
    if not ok:
        return ""

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    state_dir = Path(state_dir)
    adapter_dir = state_dir / "lineage_mistral_lora"
    if not adapter_dir.exists():
        return ""

    device = device or _get_device()
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Skip 4-bit on Windows (no bitsandbytes ROCm); use bf16
    if os.name == "nt":
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True,
        )
    else:
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=bnb_config,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True,
            )
        except (RuntimeError, OSError) as e:
            if any(x in str(e).lower() for x in ("bitsandbytes", "rocm", "libbitsandbytes", "conversion", "quantize")):
                model = AutoModelForCausalLM.from_pretrained(
                    base_model,
                    torch_dtype=torch.bfloat16,
                    device_map={"": 0} if device == "cuda" else None,
                    trust_remote_code=True,
                )
            else:
                raise
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    # Wrap prompt in Mistral instruction format to match training
    inst_prompt = f"[INST] User: {prompt.strip()} [/INST] Child: "
    inputs = tokenizer(inst_prompt, return_tensors="pt", truncation=True, max_length=1024)
    if device == "cuda":
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=max(temperature, 1e-5),
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Return only the newly generated part
    prompt_len = len(tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=True))
    reply = full[prompt_len:].strip()
    return reply[:1500] if reply else ""


def is_available(state_dir: Path) -> bool:
    """Return True if Mistral LoRA adapters exist and can be loaded."""
    state_dir = Path(state_dir)
    adapter_dir = state_dir / "lineage_mistral_lora"
    if not adapter_dir.exists():
        return False
    ok, _ = _check_imports()
    return ok and (adapter_dir / "adapter_config.json").exists()


def reset_mistral_lora(state_dir: Path) -> bool:
    """Remove Mistral LoRA adapters. Returns True if deleted."""
    state_dir = Path(state_dir)
    adapter_dir = state_dir / "lineage_mistral_lora"
    if not adapter_dir.exists():
        return False
    import shutil
    try:
        shutil.rmtree(adapter_dir)
        return True
    except Exception as e:
        print(f"Mistral LoRA reset error: {e}")
        return False
