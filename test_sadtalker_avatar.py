"""
Test SadTalker avatar generation with stoner.png.
Run from Adam GURU root: python test_sadtalker_avatar.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SADTALKER = ROOT / "SadTalker"
IMAGE = ROOT / "stoner.png"
AUDIO = ROOT / "voices" / "Travis" / "sample_1.wav"
OUTPUT_DIR = ROOT / "avatar_test_output"

def main():
    if not SADTALKER.exists():
        print("SadTalker not found. Run: git clone https://github.com/OpenTalker/SadTalker.git")
        sys.exit(1)
    if not IMAGE.exists():
        print(f"Image not found: {IMAGE}")
        sys.exit(1)
    if not AUDIO.exists():
        # Fallback to SadTalker example
        AUDIO_FALLBACK = SADTALKER / "examples" / "driven_audio" / "imagine.wav"
        if AUDIO_FALLBACK.exists():
            audio_path = AUDIO_FALLBACK
        else:
            print(f"Audio not found: {AUDIO}")
            sys.exit(1)
    else:
        audio_path = AUDIO

    OUTPUT_DIR.mkdir(exist_ok=True)
    inference_py = SADTALKER / "inference.py"

    print(f"Image:  {IMAGE}")
    print(f"Audio:  {audio_path}")
    print(f"Output: {OUTPUT_DIR}")
    print("Running SadTalker inference...")
    print()

    result = subprocess.run(
        [
            sys.executable,
            str(inference_py),
            "--source_image", str(IMAGE),
            "--driven_audio", str(audio_path),
            "--result_dir", str(OUTPUT_DIR),
            "--enhancer", "gfpgan",
        ],
        cwd=str(SADTALKER),
    )

    if result.returncode == 0:
        # SadTalker saves to result_dir/<timestamp>.mp4
        mp4s = list(OUTPUT_DIR.glob("*.mp4"))
        if mp4s:
            print(f"\nDone. Avatar video: {mp4s[-1]}")
        else:
            subdirs = [d for d in OUTPUT_DIR.iterdir() if d.is_dir()]
            for d in subdirs:
                mp4s = list(d.glob("*.mp4"))
                if mp4s:
                    print(f"\nDone. Avatar video: {mp4s[-1]}")
                    break
    else:
        print("SadTalker failed.")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()
