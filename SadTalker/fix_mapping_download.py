"""
Re-download mapping_00229-model.pth.tar (was truncated/corrupt).
Run: python fix_mapping_download.py
"""
import urllib.request
import os
import sys

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
URL = "https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00229-model.pth.tar"
OUT = os.path.join(CHECKPOINT_DIR, "mapping_00229-model.pth.tar")
EXPECTED_SIZE = 155521183  # bytes from GitHub release

def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    current = os.path.getsize(OUT) if os.path.exists(OUT) else 0
    if current == EXPECTED_SIZE:
        print(f"OK: {OUT} already correct size ({EXPECTED_SIZE} bytes)")
        return 0
    if current > 0:
        print(f"Removing corrupt file ({current} bytes, expected {EXPECTED_SIZE})...")
        os.remove(OUT)
    print(f"Downloading {URL}...")
    print("(This may take a few minutes)")
    urllib.request.urlretrieve(URL, OUT, reporthook=lambda b, bsz, tot: print(f"\r  {b*bsz/1024/1024:.1f} MB", end="") if tot and (b+1) % 10 == 0 else None)
    size = os.path.getsize(OUT)
    if size == EXPECTED_SIZE:
        print(f"\nDone. {OUT} ({size} bytes)")
        return 0
    print(f"\nWARNING: size {size} != expected {EXPECTED_SIZE}. May still be corrupt.")
    return 1

if __name__ == "__main__":
    sys.exit(main())
