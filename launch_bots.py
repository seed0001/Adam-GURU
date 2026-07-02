"""
Launcher script for Adam GURU bots
Starts Adam bot (adam.py), Music bot (bella.py), optionally Gramps podcast bot (gramps.py), and optionally Seed lineage bot (seed.py).
Gramps runs when gramps_discord_token is set; Seed runs when seed_discord_token is set.

Usage:
    python launch_bots.py          # Combined output in one window
    python launch_bots.py --separate  # Separate windows (Windows only)
"""

import json
import os
import subprocess
import sys
import platform
import time
from pathlib import Path

# When set, Adam will exit on config/code change and let the launcher restart it (watchdog-friendly)
# PYTHONIOENCODING=utf-8 so child process stdout uses UTF-8 (avoids UnicodeEncodeError on Windows)
LAUNCHER_ENV = {**os.environ, "RUN_BY_LAUNCHER": "1", "PYTHONIOENCODING": "utf-8"}


def _gramps_enabled(script_dir: Path) -> bool:
    """True if Gramps bot should be started (token configured)."""
    config_path = script_dir / "config.json"
    if not config_path.exists():
        return False
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        token = (cfg.get("gramps_discord_token") or os.environ.get("GRAMPS_DISCORD_TOKEN") or "").strip()
        return bool(token)
    except Exception:
        return False


def _seed_enabled(script_dir: Path) -> bool:
    """True if Seed lineage bot should be started (token configured)."""
    config_path = script_dir / "config.json"
    if not config_path.exists():
        return False
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        token = (cfg.get("seed_discord_token") or os.environ.get("SEED_DISCORD_TOKEN") or "").strip()
        return bool(token)
    except Exception:
        return False


def main():
    """Launch bots in separate processes."""
    script_dir = Path(__file__).resolve().parent

    bot_py = script_dir / "adam.py"
    music_bot_py = script_dir / "bella.py"
    gramps_py = script_dir / "gramps.py"
    seed_py = script_dir / "seed.py"

    if not bot_py.exists():
        print(f"ERROR: {bot_py} not found!")
        sys.exit(1)

    if not music_bot_py.exists():
        print(f"ERROR: {music_bot_py} not found!")
        sys.exit(1)

    run_gramps = gramps_py.exists() and _gramps_enabled(script_dir)
    run_seed = seed_py.exists() and _seed_enabled(script_dir)
    
    # Check for --separate flag
    use_separate_windows = "--separate" in sys.argv or "-s" in sys.argv
    
    if use_separate_windows and platform.system() == "Windows":
        # Use Windows start command to open separate windows
        print("=" * 60)
        print("Adam GURU Bot Launcher (Separate Windows)")
        print("=" * 60)
        print(f"Starting Adam bot: {bot_py.name}")
        print(f"Starting Music bot: {music_bot_py.name}")
        if run_gramps:
            print(f"Starting Gramps bot: {gramps_py.name}")
        if run_seed:
            print(f"Starting Seed bot: {seed_py.name}")
        print("=" * 60)
        print("\nBots will open in separate windows.")
        print("Close this window or press any key to exit (bots will continue running).")
        print("=" * 60)

        os.system(f'start "Adam Bot" python "{bot_py}"')
        time.sleep(2)
        os.system(f'start "Music Bot" python "{music_bot_py}"')
        if run_gramps:
            time.sleep(2)
            os.system(f'start "Gramps Bot" python "{gramps_py}"')
        if run_seed:
            time.sleep(2)
            os.system(f'start "Seed Bot" python "{seed_py}"')

        input("\nPress Enter to exit...")
        return

    print("=" * 60)
    print("Adam GURU Bot Launcher")
    print("=" * 60)
    print(f"Starting Adam bot: {bot_py.name}")
    print(f"Starting Music bot: {music_bot_py.name}")
    if run_gramps:
        print(f"Starting Gramps bot: {gramps_py.name}")
    if run_seed:
        print(f"Starting Seed bot: {seed_py.name}")
    if platform.system() == "Windows":
        print("\nTip: Use 'python launch_bots.py --separate' to open in separate windows")
    print("=" * 60)
    print("\nPress Ctrl+C to stop all bots\n")

    processes = []

    try:
        print("🚀 Launching Adam bot...")
        adam_process = subprocess.Popen(
            [sys.executable, str(bot_py)],
            cwd=str(script_dir),
            env=LAUNCHER_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )
        processes.append(("Adam bot", adam_process, bot_py))
        time.sleep(2)

        print("🎵 Launching Music bot...")
        music_process = subprocess.Popen(
            [sys.executable, str(music_bot_py)],
            cwd=str(script_dir),
            env=LAUNCHER_ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )
        processes.append(("Music bot", music_process, music_bot_py))

        if run_gramps:
            print("🎙️ Launching Gramps bot...")
            gramps_process = subprocess.Popen(
                [sys.executable, str(gramps_py)],
                cwd=str(script_dir),
                env=LAUNCHER_ENV,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )
            processes.append(("Gramps bot", gramps_process, gramps_py))

        if run_seed:
            print("🌱 Launching Seed bot...")
            seed_process = subprocess.Popen(
                [sys.executable, str(seed_py)],
                cwd=str(script_dir),
                env=LAUNCHER_ENV,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1
            )
            processes.append(("Seed bot", seed_process, seed_py))

        print("\n✅ All bots are running!")
        print("=" * 60)
        print("Watchdog: config/code changes will restart Adam; launcher will bring it back.")
        print("Output from all bots will be displayed below:")
        print("=" * 60)
        print()
        
        import threading
        
        def print_output(name, process):
            """Print output from a process."""
            try:
                for line in iter(process.stdout.readline, ''):
                    if line:
                        print(f"[{name}] {line.rstrip()}")
            except Exception as e:
                print(f"[{name}] Error reading output: {e}")
        
        def start_reader(name, proc):
            t = threading.Thread(target=print_output, args=(name, proc), daemon=True)
            t.start()
            return t
        
        # Start threads to print output from all bots
        threads = []
        for name, proc, _ in processes:
            threads.append(start_reader(name, proc))
        
        # Wait for processes; restart any that exit (e.g. watchdog restart for Adam)
        try:
            while True:
                for i, (name, proc, script_path) in enumerate(processes):
                    if proc.poll() is not None:
                        exit_code = proc.returncode
                        print(f"\n[{name}] Process exited (code {exit_code}). Restarting...")
                        new_proc = subprocess.Popen(
                            [sys.executable, str(script_path)],
                            cwd=str(script_dir),
                            env=LAUNCHER_ENV,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            bufsize=1
                        )
                        processes[i] = (name, new_proc, script_path)
                        threads.append(start_reader(name, new_proc))
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\n" + "=" * 60)
            print("Stopping all bots...")
            print("=" * 60)
            
            for name, proc, _ in processes:
                print(f"Stopping {name}...")
                proc.terminate()
            time.sleep(2)
            for name, proc, _ in processes:
                if proc.poll() is None:
                    print(f"Force killing {name}...")
                    proc.kill()
            print("\n✅ All bots stopped.")
            sys.exit(0)
            
    except Exception as e:
        print(f"\n❌ Error launching bots: {e}")
        import traceback
        traceback.print_exc()
        for name, proc, _ in processes:
            if proc.poll() is None:
                print(f"Stopping {name}...")
                proc.terminate()
        sys.exit(1)


if __name__ == "__main__":
    main()
