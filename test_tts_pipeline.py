"""
TTS pipeline test: config -> import Lux -> load model -> generate a few seconds of audio.
Run from project root: python test_tts_pipeline.py

Findings when run:
1. protobuf too old (cannot import runtime_version) -> pip install -U "protobuf>=4.21,<6"
2. After protobuf upgrade: TensorFlow error "DType already has SerializedDType" -> usually
   means duplicate/conflicting TensorFlow install (e.g. tensorflow + tensorflow-intel).
   Fix: use a clean venv with only Adam/Lux deps, or: pip uninstall tensorflow tensorflow-intel
   then pip install tensorflow (one TF only).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

def step(name):
    print(f"\n--- {name} ---")

# 1. Config
step("1. Load config")
try:
    import json
    with open(ROOT / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    tts_engine = (config.get("tts_engine") or "luxtts").strip().lower()
    tts_engine = "luxtts" if tts_engine in ("lux", "luxtts") else tts_engine
    voice_path = config.get("tts_voice_path")
    print(f"   tts_engine={tts_engine!r}, tts_voice_path={voice_path!r}")
except Exception as e:
    print(f"   FAIL: {e}")
    sys.exit(1)

# 2. Lux path and import
step("2. LuxTTS path and import")
luxtts_dir = (ROOT / "temp_luxtts").resolve()
print(f"   temp_luxtts path: {luxtts_dir}")
print(f"   exists: {luxtts_dir.exists()}")
if luxtts_dir.exists():
    sys.path.insert(0, str(luxtts_dir))
try:
    from zipvoice.luxvoice import LuxTTS
    import soundfile
    import torch
    print("   Import OK")
except Exception as e:
    print(f"   FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. Load model
step("3. Load LuxTTS model")
try:
    device = "cpu"
    model = LuxTTS("YatharthS/LuxTTS", device=device)
    print("   Model load OK")
except Exception as e:
    print(f"   FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 4. Voice file for prompt
step("4. Voice file (prompt)")
voice_file = ROOT / (voice_path or "voices/Meditation/sample_1.wav")
if not voice_file.is_absolute():
    voice_file = ROOT / voice_file
print(f"   path: {voice_file}")
print(f"   exists: {voice_file.exists()}")
if not voice_file.exists():
    voices_dir = ROOT / "voices"
    if voices_dir.exists():
        for p in voices_dir.rglob("*.wav"):
            voice_file = p
            print(f"   using instead: {voice_file}")
            break
if not voice_file.exists():
    print("   No voice file found; encode/generate may fail.")

# 5. Encode prompt + generate short clip
step("5. Encode prompt + generate speech")
try:
    enc = model.encode_prompt(str(voice_file) if voice_file.exists() else None, duration=3, rms=0.001)
    print("   Encode OK")
    wav = model.generate_speech("Hello. This is a test.", enc, num_steps=4, speed=1.0)
    print(f"   Generate OK, type={type(wav)}, shape={getattr(wav, 'shape', 'N/A')}")
    out_path = ROOT / "test_tts_out.wav"
    import soundfile as sf
    import numpy as np
    if hasattr(wav, "numpy"):
        data = wav.numpy()
    else:
        data = np.array(wav)
    # soundfile expects (samples,) or (samples, channels), float32 or int16
    data = np.squeeze(data)
    if data.ndim > 1:
        data = data.T
    if data.dtype != np.float32 and data.dtype != np.int16:
        data = data.astype(np.float32)
    sf.write(str(out_path), data, 24000)
    print(f"   Wrote {out_path}")
except Exception as e:
    print(f"   FAIL: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n--- Pipeline test PASSED ---")
