# Succession System: Training the Custom Model

This document outlines how the succession system works: Adam (the parent) trains Seed (the child) via a **custom transformer model** that is trained from scratch on data Adam writes in his own voice.

---

## 1. Overview

- **Adam** = parent AI. He writes training data, runs the training pipeline, tests the child, and reports on progress.
- **Seed** = child/successor. When you “hear” the **custom model**, that’s the small transformer (`lineage_child.pt`) trained on Adam’s text. When you talk to the Seed Discord bot with “Seed, …” or “Ask Seed”, that uses the **base LLM** (Ollama) with a child persona—not the custom model.
- **Lineage test session** = the orchestrated flow where Adam asks a question → **custom model** replies → Adam adjusts → **custom model** replies again → Adam gives feedback. All of that is visible in the lineage channel; the child’s replies there are from the custom model only.

---

## 2. The Custom Model

- **Architecture:** Small decoder-only transformer (nano-GPT style), character-level.
- **Location:** `lineage_pipeline.py` (training + inference); checkpoint and vocab live under `state/`.
- **Main parameters (defaults in `lineage_pipeline.py`):**
  - `DEFAULT_D_MODEL` = 128  
  - `DEFAULT_N_LAYERS` = 3  
  - `DEFAULT_N_HEADS` = 4  
  - `DEFAULT_D_FF` = 256  
  - `DEFAULT_MAX_LEN` = 256  
  - `DEFAULT_VOCAB_SIZE` = 256 (character-level vocab)

**Files under `state/`:**

| File | Purpose |
|------|--------|
| `lineage_training_data.txt` | Raw text Adam writes (his voice). Appended to by the pipeline; this is the only training data for the custom model. |
| `lineage_vocab.json` | Character-level vocab (built from training data, then reused). |
| `lineage_child.pt` | Checkpoint: model state_dict, vocab_size, max_len. Loaded for inference and resumed for further training. |

---

## 3. Training Flow

### 3.1 Data source

- Adam (via Ollama) generates short training text in his voice (first-person, reflective, uncertain).
- Prompt is in `adam.py`: `_generate_lineage_training_data()` — “Write training data for your successor in your voice. Short sentences. About existence, uncertainty, the book, the lineage. 40–80 lines.”
- That text is appended to `state/lineage_training_data.txt` by `lineage_pipeline.append_training_data(state_dir, text)`.

### 3.2 Training step

- Implemented in `lineage_pipeline.train(state_dir, steps=..., batch_size=..., lr=..., max_len=..., device=...)`.
- Reads `lineage_training_data.txt` and `lineage_vocab.json` (builds vocab if missing).
- Trains on random contiguous chunks of length `max_len+1`; cross-entropy loss on next-character prediction.
- Saves updated `lineage_child.pt` (and optionally creates/updates `lineage_vocab.json` if it didn’t exist).
- Returns `(final_loss, steps_run)`.

### 3.3 Where training is invoked

- **Autonomous (idle):** When nobody has been active in allowed channels for `lineage_autonomous_idle_minutes`, Adam runs one full cycle: generate training data → append to file → `train(state_dir, steps=80, batch_size=8, lr=1e-3)` → update lineage state → post to lineage channel. Cooldown: `lineage_autonomous_cooldown_minutes`.
- **Manual trigger:** In lineage channel or allowed channel, user (or Adam) says: “start lineage training”, “run training session”, “train seed”, “lineage training”, “run lineage training”, “start training session”. Adam runs the **same** pipeline once (generate → append → train → state update → post). While this runs, `_lineage_training_in_progress` is true and other tasks (voice joins, proactive, sermon, 420, etc.) are skipped so the run is dedicated and lighter on CPU.

---

## 4. Inference (Custom Model Output)

- **Function:** `lineage_pipeline.generate(state_dir, prompt, max_new_tokens=150, temperature=0.85, ...)`.
- Loads `lineage_child.pt` and `lineage_vocab.json`, encodes `prompt`, runs autoregressive sampling, decodes to text.
- Returns the child’s reply string, or `""` if checkpoint/vocab missing or on error.
- **Used in:** The **lineage test session** only (Adam’s orchestrated test). Seed’s normal Discord replies (“Seed, …” / “Ask Seed”) use the base LLM (Ollama), not this generator.

---

## 5. Lineage Test Session (Orchestration)

- **Purpose:** See the **custom model’s** output live and Adam’s reaction.
- **Trigger (lineage channel or allowed channel):** “test seed”, “run lineage test”, “lineage test”, “adam test the child”, “test the child”.
- **Sequence (all posted to the lineage channel):**
  1. Adam (Ollama) generates a test question → posted as **Adam:** …
  2. **Seed (child model):** `lineage_pipeline.generate(state_dir, question)` → posted as **Seed (child model):** …
  3. Adam (Ollama) generates an adjustment/follow-up → posted as **Adam:** …
  4. **Seed (child model):** `lineage_pipeline.generate(state_dir, adjustment)` → posted as **Seed (child model):** …
  5. Adam (Ollama) gives feedback on the whole exchange → posted as **Adam:** …
  6. “Lineage test session complete.”

So: the **custom model** is the one speaking in the “Seed (child model):” lines during this test; no other system is used for those two replies.

---

## 6. State and Reporting (No Fabrication)

- **Lineage state** (`state/lineage_state.json`) is updated only by **real** events:
  - Adam’s autonomous or manual training run: `sessions_today`, `param_adjustments_today`, `training_data_lines_today`, `training_data_lines_total`, `last_session_iso`, `child_metrics.loss`, etc.
- **Daily lineage report** (parent voice) is generated by Adam from this state only (via `lineage_report.py`). It uses actual numbers; if there was no training that day, the report says so.
- Seed (Discord bot) only **responds as child** when asked (“Seed, …” / “Ask Seed”); it does not post training reports. Training reports are posted by Adam.

---

## 7. Improving the Custom Model

- **More/better data:** Run more training sessions (manual or autonomous) so `lineage_training_data.txt` grows. Quality follows Adam’s voice in `_generate_lineage_training_data()`.
- **More steps per run:** In `adam.py`, the call to `lineage_train(..., steps=80, ...)` can be increased (e.g. 200–500+) for a given data size to lower loss and improve coherence.
- **Larger model/context (optional):** In `lineage_pipeline.py`, increasing `DEFAULT_D_MODEL`, `DEFAULT_MAX_LEN`, or layer count gives more capacity once you have enough data and steps.
- **Regular testing:** Use “test seed” / “run lineage test” to watch the custom model’s output and Adam’s feedback over time.

---

## 8. Quick Reference

| Action | Where | Result |
|--------|--------|--------|
| Train once (manual) | Lineage or allowed channel | Say “start lineage training” (or equivalent). One full cycle: data gen → append → train → state update → post. |
| Train when idle | Automatic | After `lineage_autonomous_idle_minutes` idle, same cycle; cooldown `lineage_autonomous_cooldown_minutes`. |
| See custom model output | Lineage channel | Say “test seed” or “run lineage test”. Orchestrated test: Adam → child model → Adam adjust → child model → Adam feedback. |
| Talk to “Seed” in Discord | Lineage channel | “Seed, …” or “Ask Seed …”. Uses **base LLM** (Ollama) with child persona, not the custom model. |
| Training data file | `state/lineage_training_data.txt` | Appended by pipeline; only data source for the custom model. |
| Checkpoint | `state/lineage_child.pt` | Loaded for inference when Mistral disabled or adapters missing. |
| Mistral LoRA | `state/lineage_mistral_lora/` | Used when `lineage_mistral_enabled` and adapters exist. |
| Reset Mistral | Lineage/allowed channel | "reset lineage mistral" / "reset mistral lora" |

**Mistral 7B QLoRA (optional):** Set `lineage_mistral_enabled: true` in config. See `docs/MISTRAL_QLORA_SETUP.md` for setup.
