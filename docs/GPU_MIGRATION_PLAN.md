# Plan: Adam on AMD Radeon RX 9070 XT (GPU)

**Goal:** Move Adam’s heavy compute to the GPU so responses are faster and CPU load is lower. No full rewrite—targeted changes and configuration.

**Hardware:** AMD Radeon RX 9070 XT (~16 GB VRAM)  
**OS:** Windows

---

## 1. Current State

| Component | Where it runs | Who runs it |
|-----------|----------------|-------------|
| **LLM (chat, vision, all text)** | CPU (today) | Ollama process |
| **Stable Diffusion** (optional) | CPU | Adam (PyTorch) |
| **TTS** (LuxTTS / XTTS) (optional) | CPU | Adam (PyTorch) |
| **Everything else** (Discord, I/O, profiles, memory) | CPU | Adam / OS |

Adam does **not** run the LLM himself; he sends HTTP requests to Ollama. So the main fix is making **Ollama** use the GPU.

---

## 2. Phase 1: Ollama on GPU (main win)

**Objective:** Ollama uses the Radeon for LLM inference. No Adam code changes.

### 2.1 Prerequisites

- [ ] **Ollama** — Install or update to a version that supports AMD on Windows ([ollama.com](https://ollama.com/download)).
- [ ] **AMD driver** — Update to the latest Adrenalin driver for the RX 9070 XT.
- [ ] Confirm **no** ROCm or extra SDK is required for Ollama on Windows (driver-only is enough for supported builds).

### 2.2 Verify GPU usage

1. Start Ollama (tray or `ollama serve`).
2. Trigger a chat from Adam (or run `ollama run <model>` in a terminal).
3. Open **Task Manager → Performance**.
4. Watch **GPU** and **CPU** while the model is generating.
   - **Success:** GPU utilization goes up (e.g. 70–99%); CPU stays moderate.
   - **Still on CPU:** GPU ~0%, CPU very high → Ollama is not using the GPU.

### 2.3 If Ollama is still on CPU

- [ ] Check [Ollama GPU docs](https://github.com/ollama/ollama/blob/main/docs/gpu.md) for Windows + AMD.
- [ ] Run Ollama with `OLLAMA_DEBUG=1` (or any env vars in their docs) and inspect logs for device selection.
- [ ] Ensure no env var is forcing CPU (e.g. `OLLAMA_NUM_GPU=0`).
- [ ] If needed, try a clean reinstall of Ollama after the latest AMD driver is installed.

### 2.4 Model choice (VRAM)

- **16 GB VRAM:** 7B and 13B models are comfortable; many 34B quantized (e.g. Q4) can run fully on GPU.
- Keep `ollama_model` / `ollama_vision_model` in Adam’s config to models that fit; no code change required.

**Exit criteria:** Adam’s chat and vision replies are clearly faster and GPU shows load during generation.

---

## 3. Phase 2: Stable Diffusion on GPU (optional) — **Implemented**

**Objective:** Use the Radeon for image generation when Adam has SD enabled. Requires a GPU backend that works on Windows + AMD (e.g. DirectML).

### 3.1 Approach

- **Current:** Adam uses PyTorch with `STABLE_DIFFUSION_DEVICE`; default is `cuda` or `cpu`. On AMD, `cuda` is false → CPU.
- **Target:** Add support for an AMD-friendly device (e.g. **DirectML** via `torch-directml`) and a config option `stable_diffusion_device: "dml"`.

### 3.2 Tasks

- [x] Use **torch-directml** (PyTorch DirectML backend); device is resolved via `torch_directml.device()` in `_load_stable_diffusion_model` (see `adam.py`).
- [x] Config key `stable_diffusion_device` accepts `"cpu"` | `"cuda"` | `"dml"` (alias `"directml"`).
- [x] In `adam.py`: optional import of `torch_directml`, `DIRECTML_AVAILABLE` flag; device resolution and pipeline `.to(device)` for dml; float32 used for dml (float16 for cuda).
- [x] Document below.
- [ ] **You:** Test: generate an image via Adam and confirm GPU utilization when `stable_diffusion_device` is `"dml"`.

### 3.3 Using Stable Diffusion on AMD (Radeon)

1. **Install:** `pip install torch-directml` (Windows; use a venv if you have both CUDA and DirectML machines).
2. **Config:** In `config.json`, set `"stable_diffusion_device": "dml"` (instead of `"cuda"`).
3. **Run Adam:** On first image generation, the pipeline loads on the DirectML device; Task Manager → Performance → GPU should show use during generation. If DirectML is not available, Adam falls back to CPU and logs a message.

### 3.4 Scope

- **In scope:** Device selection and load path for the existing SD pipeline.
- **Out of scope:** Rewriting the rest of Adam; other SD features stay as-is.

**Exit criteria:** Image generation uses the Radeon when configured; no regression on CPU/CUDA setups.

---

## 4. Phase 3: TTS on GPU (optional, lower priority)

**Objective:** Optionally run LuxTTS or XTTS on the GPU to reduce CPU load and speed up voice/avatar.

### 4.1 Approach

- Same idea as SD: current code uses `cuda` → `mps` → `cpu`. On AMD Windows, add a path for DirectML (or leave on CPU if acceptable).
- TTS is often acceptable on CPU for short clips; prioritize after Phase 1 and 2.

### 4.2 Tasks

- [x] Confirm whether LuxTTS/XTTS support DirectML. XTTS can use torch_directml.device(); LuxTTS only accepts cuda|mps|cpu.
- [x] Add config `tts_device` (cpu|cuda|dml) and use in _load_xtts_model, _load_luxtts_model via _resolve_tts_device(engine).
- [x] When tts_device is dml: XTTS uses DirectML; LuxTTS falls back to CPU with console note.

**Exit criteria:** TTS uses GPU when supported and configured; otherwise no change.

### 4.3 Using TTS on AMD (Radeon)

- **Config:** In `config.json`, set `"tts_device": "dml"` (already set if you continued the migration).
- **XTTS:** Loads on DirectML when available; GPU use during voice generation.
- **LuxTTS:** No DirectML support; when `tts_device` is `"dml"` it uses CPU and logs a message. Use XTTS for GPU voice on AMD, or keep LuxTTS on CPU.

---

## 5. Hybrid CPU + GPU (no extra work)

**What you get by default once Ollama uses the GPU:**

- **GPU:** LLM inference (Ollama), and—if implemented—Stable Diffusion and optionally TTS.
- **CPU:** Adam process (Discord, HTTP, profiles, memory, I/O, RAG, commands).

No additional “hybrid” implementation is required; the split is natural. Optional: add a short note in Adam’s config or README that the bot is designed to run with inference on GPU and orchestration on CPU.

---

## 6. Order of operations

| Phase | What | Adam code changes | Depends on |
|-------|------|--------------------|------------|
| **1** | Ollama on GPU | None | Ollama + AMD driver + config/verification |
| **2** | Stable Diffusion on GPU | Yes (device + config) | Phase 1 done; DirectML (or equivalent) chosen |
| **3** | TTS on GPU | Yes (device + config) | Optional; after Phase 2 if desired |

---

## 7. What we are not doing

- **Rebuilding Adam** — Only targeted changes for device selection and config.
- **ROCm on Windows** — Using Ollama’s native AMD support and, for in-process models, DirectML (or similar) where needed.
- **Splitting a single model across CPU and GPU** — Prefer full GPU when the model fits in VRAM (e.g. 7B–13B on 16 GB).

---

## 8. Summary

1. **Phase 1:** Get Ollama to use the Radeon (driver + Ollama version + verification). This fixes the main slowness and CPU load with no Adam code changes.
2. **Phase 2 (optional):** Add DirectML (or equivalent) support for Stable Diffusion in Adam so image gen uses the GPU.
3. **Phase 3 (optional):** Add GPU path for TTS if the stack supports it and you want it.
4. **Hybrid:** CPU runs the bot and orchestration; GPU runs inference—by design, once Phase 1 is done.

---

Document version: 1.0. **Last updated: 2026-02-12.** Update this file as you complete steps or change decisions.
