# Mistral 7B QLoRA Setup (AMD Radeon RX 9070)

This guide sets up QLoRA fine-tuning of Mistral 7B on your AMD RX 9070 (16GB VRAM) for the lineage succession system. The fine-tuned model learns Adam's voice from `state/lineage_training_data.txt`.

---

## Prerequisites

- **GPU:** AMD Radeon RX 9070 XT (16GB VRAM)
- **OS:** Windows 11
- **Python:** 3.12

---

## 1. Install AMD ROCm PyTorch for Windows

AMD provides a PyTorch build with ROCm that supports RX 9000 series on Windows.

1. **Update AMD drivers** to the latest Adrenalin release for your card.

2. **Install PyTorch with ROCm** from AMD's repository:
   - See: https://gpuopen.com/learn/pytorch-windows-amd-llm-guide/
   - Or AMD ROCm for Windows: https://rocm.docs.amd.com/projects/install-on-windows/
   - The RX 9070 (RDNA4 / gfx1201) is supported in ROCm 7.1.1+

   ```powershell
   # Example: create venv and install from AMD's wheel index
   python -m venv venv_qlora
   .\venv_qlora\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2  # or AMD's ROCm Windows wheel
   ```

   **Note:** AMD's Windows ROCm PyTorch distribution may change. Check the [GPUOpen PyTorch Windows guide](https://gpuopen.com/learn/pytorch-windows-amd-llm-guide/) for the current install command.

3. **Verify GPU is used:**
   ```python
   import torch
   print(torch.cuda.is_available())  # Should be True with ROCm PyTorch
   print(torch.cuda.get_device_name(0))  # Your GPU name
   ```

---

## 2. Install bitsandbytes for ROCm (AMD)

Standard `bitsandbytes` is CUDA-only. For AMD you need a ROCm-compatible build.

**Option A:** Use bitsandbytes from source with ROCm (if available):
```powershell
pip install bitsandbytes
# If that fails on AMD, try:
# pip install git+https://github.com/bitsandbytes-foundation/bitsandbytes.git
# Check their releases for ROCm wheels
```

**Option B:** AMD has documented bitsandbytes ROCm support. See:
- https://rocm.blogs.amd.com/artificial-intelligence/bnb-8bit/README.html
- https://rocm.blogs.amd.com/artificial-intelligence/llama-Qlora/README.html

Install the ROCm bitsandbytes wheel from AMD's instructions or their GitHub releases.

---

## 3. Install QLoRA Dependencies

```powershell
pip install -r requirements_qlora.txt
```

This installs: `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate`, `datasets`.

---

## 4. Download Mistral 7B (First Run)

On first use, the script downloads `mistralai/Mistral-7B-Instruct-v0.2` from Hugging Face (~14GB). Ensure you have disk space and optionally a Hugging Face token if the model requires it:

```powershell
# Optional: login for gated models (Mistral 7B is typically open)
huggingface-cli login
```

---

## 5. Run Training

**Manual trigger from Discord:**  
Say `start lineage training` in the lineage channel or an allowed channel. This runs the **small custom transformer** by default. To run Mistral QLoRA instead, use the config option below.

**Config:** Add to `config.json`:
```json
"lineage_mistral_enabled": true,
"lineage_mistral_base_model": "mistralai/Mistral-7B-Instruct-v0.2"
```

**Or run training directly:**
```powershell
python -c "
from pathlib import Path
from lineage_mistral_qlora import train
loss, steps = train(Path('state'), steps=100, batch_size=2, gradient_accumulation_steps=4)
print(f'Done: loss={loss:.4f}, steps={steps}')
"
```

LoRA adapters are saved to `state/lineage_mistral_lora/`.

---

## 6. Use Fine-Tuned Mistral for Seed

With `lineage_mistral_enabled: true`, Seed's replies (and lineage test sessions) will use the fine-tuned Mistral + LoRA instead of the small custom transformer when adapters exist.

---

## 7. Reset Mistral LoRA

To wipe adapters and start fresh:
- Say `reset lineage mistral` or `reset mistral lora` in Discord (when configured)
- Or: delete the `state/lineage_mistral_lora/` folder

---

## Memory and Performance

- **Training:** ~12–14GB VRAM with QLoRA (4-bit base + LoRA). Fits on 16GB.
- **Inference:** ~5–6GB VRAM with 4-bit + LoRA. Plenty of headroom.
- **Training time:** ~100 steps on 500 lines of text ≈ 15–30 min depending on hardware.

---

## Troubleshooting

### "bitsandbytes not available" or CUDA errors
- Ensure PyTorch sees your GPU (`torch.cuda.is_available()` is True).
- Install the ROCm-compatible bitsandbytes build for AMD.

### OOM (Out of Memory)
- Reduce `batch_size` to 1 and increase `gradient_accumulation_steps` to 8.
- Reduce `max_seq_length` to 256.

### Model downloads slowly
- Set `HF_HOME` or `TRANSFORMERS_CACHE` to a fast drive.
- Pre-download: `python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('mistralai/Mistral-7B-Instruct-v0.2')"`

---

## References

- [AMD Fine-Tuning Llama 3 on Radeon GPUs](https://www.amd.com/en/blogs/2024/fine-tuning-llama-3-on-amd-radeon-gpus.html)
- [PyTorch on AMD Windows (GPUOpen)](https://gpuopen.com/learn/pytorch-windows-amd-llm-guide/)
- [QLoRA on AMD (ROCm blog)](https://rocm.blogs.amd.com/artificial-intelligence/llama-Qlora/README.html)
