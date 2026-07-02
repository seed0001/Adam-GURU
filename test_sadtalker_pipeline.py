"""
SadTalker pipeline test: config -> paths -> run inference.py with avatar image + short audio -> check output.
Run from project root: python test_sadtalker_pipeline.py

Creates a short test WAV if needed, runs SadTalker the same way Adam does, and prints each step
so you can see where it fails. Output: test_sadtalker_out.mp4 in project root.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(name):
    print(f"\n--- {name} ---")


def main():
    # 1. Config
    step("1. Load config")
    try:
        with open(ROOT / "config.json", "r", encoding="utf-8") as f:
            config = json.load(f)
        avatar_image = (config.get("avatar_image_path") or "hope_avatar.jpg").strip()
        sadtalker_path = config.get("avatar_sadtalker_path")
        print(f"   avatar_image_path={avatar_image!r}")
        print(f"   avatar_sadtalker_path={sadtalker_path!r}")
    except Exception as e:
        print(f"   FAIL: {e}")
        return 1

    # 2. Paths
    step("2. Resolve paths")
    avatar_path = ROOT / avatar_image if not Path(avatar_image).is_absolute() else Path(avatar_image)
    if not avatar_path.exists():
        avatar_path = ROOT / "hope_avatar.jpg"
    sadtalker_dir = Path(sadtalker_path) if sadtalker_path else ROOT / "SadTalker"
    if not sadtalker_dir.is_absolute():
        sadtalker_dir = ROOT / sadtalker_dir
    inference_py = sadtalker_dir / "inference.py"
    print(f"   avatar_path={avatar_path}")
    print(f"   exists={avatar_path.exists()}")
    print(f"   sadtalker_dir={sadtalker_dir}")
    print(f"   exists={sadtalker_dir.exists()}")
    print(f"   inference.py={inference_py}")
    print(f"   exists={inference_py.exists()}")
    if not avatar_path.exists():
        print("   FAIL: Avatar image not found.")
        return 1
    if not inference_py.exists():
        print("   FAIL: SadTalker inference.py not found. Clone SadTalker repo into ./SadTalker")
        return 1

    # 3. Driven audio (short WAV)
    step("3. Driven audio")
    driven_audio = ROOT / "test_sadtalker_driven.wav"
    if not driven_audio.exists():
        # Create ~2s of silence so SadTalker has something to lip-sync to
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                "-t", "2", "-acodec", "pcm_s16le", str(driven_audio),
            ],
            capture_output=True,
            timeout=10,
        )
        if r.returncode != 0:
            print(f"   FAIL: Could not create test WAV: {r.stderr.decode('utf-8', errors='replace')[:300]}")
            return 1
        print(f"   Created {driven_audio} (2s silence)")
    else:
        print(f"   Using existing {driven_audio}")
    if not driven_audio.exists():
        print("   FAIL: No driven audio.")
        return 1

    # 4. Run SadTalker inference
    step("4. Run SadTalker inference.py")
    output_dir = tempfile.mkdtemp(prefix="sadtalker_test_")
    output_path = Path(output_dir)
    cmd = [
        sys.executable,
        str(inference_py),
        "--source_image", str(avatar_path.resolve()),
        "--driven_audio", str(driven_audio.resolve()),
        "--result_dir", str(output_path),
        "--preprocess", "full",
        "--enhancer", "gfpgan",
    ]
    print(f"   cwd={sadtalker_dir}")
    print(f"   cmd={cmd}")
    try:
        result = subprocess.run(
            cmd,
            cwd=str(sadtalker_dir),
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        print("   FAIL: SadTalker timed out (300s)")
        return 1
    except Exception as e:
        print(f"   FAIL: {e}")
        import traceback
        traceback.print_exc()
        return 1

    stdout = (result.stdout or "")[-2000:]
    stderr = (result.stderr or "")[-2000:]
    print(f"   returncode={result.returncode}")
    if result.returncode != 0:
        print("   FAIL: SadTalker exited non-zero")
        if stderr:
            print("   stderr (last 2000 chars):")
            print(stderr)
        if stdout:
            print("   stdout (last 2000 chars):")
            print(stdout)
        return 1

    # 5. Find output MP4
    step("5. Find output video")
    mp4s = sorted(output_path.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
    if not mp4s:
        print("   FAIL: No .mp4 found in result_dir")
        if stderr:
            print("   stderr:")
            print(stderr)
        if stdout:
            print("   stdout:")
            print(stdout)
        return 1
    out_mp4 = mp4s[-1]
    print(f"   found {out_mp4} ({out_mp4.stat().st_size} bytes)")

    # 6. Copy to project root for inspection
    step("6. Copy to test_sadtalker_out.mp4")
    dest = ROOT / "test_sadtalker_out.mp4"
    import shutil
    shutil.copy(str(out_mp4), str(dest))
    print(f"   {dest}")

    # Clean temp dir
    try:
        for f in output_path.iterdir():
            f.unlink()
        output_path.rmdir()
    except Exception:
        pass

    print("\n--- SadTalker pipeline test PASSED ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
