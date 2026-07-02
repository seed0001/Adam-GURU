import base64
from collections import Counter
import hashlib
import sys
import json
import math
import os
import re
import time
import subprocess
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

# Disable xformers before any other imports to avoid DLL loading issues
os.environ["XFORMERS_DISABLED"] = "1"
os.environ["DISABLE_XFORMERS"] = "1"

# Windows: avoid UnicodeEncodeError when printing emoji (e.g. 420 clock) with cp1252
if sys.platform == "win32" and getattr(sys.stdout, "reconfigure", None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import asyncio
import random
import tempfile
import wave
from io import BytesIO

import discord
import httpx
from PyPDF2 import PdfReader

# PIL/Pillow for avatar image processing
try:
    from PIL import Image, ImageDraw, ImageFilter
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    Image = None
    ImageDraw = None
    ImageFilter = None
    print("PIL/Pillow not available. Avatar video generation will be disabled. Install with: pip install Pillow")

# XTTS support (Coqui TTS) - optional; voice works with LuxTTS if XTTS not installed
try:
    from TTS.api import TTS as CoquiTTS
    import torch
    TTS_AVAILABLE = True
    TTS = CoquiTTS
except ImportError:
    TTS_AVAILABLE = False
    TTS = None
    torch = None
    print("XTTS optional: not installed. For XTTS voice: pip install TTS")

# Stable Diffusion support - optional image generation
print("DEBUG: Attempting to import Stable Diffusion...")
try:
    # Suppress xformers warnings and errors
    import warnings
    warnings.filterwarnings("ignore", message=".*xformers.*")
    warnings.filterwarnings("ignore", message=".*XFORMERS.*")
    print("DEBUG: Warnings configured")
    
    # Monkey-patch xformers to prevent import errors (set before diffusers tries to import it)
    import sys
    import types
    import importlib.util
    
    # Create a proper fake module with __spec__ to avoid ValueError
    def create_fake_module(name):
        spec = importlib.util.spec_from_loader(name, loader=None)
        module = types.ModuleType(name)
        module.__spec__ = spec
        module.__loader__ = None
        return module
    
    if 'xformers' not in sys.modules:
        fake_xformers = create_fake_module('xformers')
        fake_xformers_ops = create_fake_module('xformers.ops')
        fake_xformers_fmha = create_fake_module('xformers.ops.fmha')
        
        sys.modules['xformers'] = fake_xformers
        sys.modules['xformers.ops'] = fake_xformers_ops
        sys.modules['xformers.ops.fmha'] = fake_xformers_fmha
        print("DEBUG: Monkey-patched xformers modules with proper __spec__")
    
    # Try importing diffusers pipelines (xformers disabled via env vars set at top of file and monkey-patch)
    print("DEBUG: Importing image generation pipelines from diffusers...")
    from diffusers import StableDiffusionPipeline
    print("DEBUG: Successfully imported StableDiffusionPipeline")
    
    # Try importing other pipeline types (optional, may not all be available)
    StableDiffusionXLPipeline = None
    FluxPipeline = None
    StableDiffusion3Pipeline = None
    KandinskyPipeline = None
    
    try:
        from diffusers import StableDiffusionXLPipeline
        print("DEBUG: Successfully imported StableDiffusionXLPipeline")
    except ImportError:
        print("DEBUG: StableDiffusionXLPipeline not available")
    
    try:
        from diffusers import FluxPipeline
        print("DEBUG: Successfully imported FluxPipeline")
    except ImportError:
        print("DEBUG: FluxPipeline not available (may need: pip install diffusers[torch] transformers)")
    
    try:
        from diffusers import StableDiffusion3Pipeline
        print("DEBUG: Successfully imported StableDiffusion3Pipeline")
    except ImportError:
        print("DEBUG: StableDiffusion3Pipeline not available")
    
    try:
        from diffusers import KandinskyPipeline
        print("DEBUG: Successfully imported KandinskyPipeline")
    except ImportError:
        print("DEBUG: KandinskyPipeline not available")
    
    DIFFUSERS_AVAILABLE = True
    # Use torch if available (from TTS import), otherwise try importing it
    if torch is None:
        try:
            import torch
            print("DEBUG: Imported torch for Stable Diffusion")
        except ImportError:
            torch = None
            print("DEBUG: torch not available")
    else:
        print(f"DEBUG: torch already available: {torch.__version__ if hasattr(torch, '__version__') else 'unknown'}")
    print("DEBUG: Stable Diffusion is AVAILABLE")
except (ImportError, RuntimeError, Exception) as e:
    DIFFUSERS_AVAILABLE = False
    StableDiffusionPipeline = None
    StableDiffusionXLPipeline = None
    FluxPipeline = None
    StableDiffusion3Pipeline = None
    KandinskyPipeline = None
    error_type = type(e).__name__
    error_msg = str(e)[:500] if str(e) else "No error message"
    print(f"DEBUG: Stable Diffusion import FAILED")
    print(f"DEBUG: Error type: {error_type}")
    print(f"DEBUG: Error message: {error_msg}")
    print(f"Stable Diffusion optional: not available ({error_type}: {error_msg[:200]})")
    print("For image generation: pip install diffusers accelerate safetensors")
    print("Note: If you see xformers DLL errors, try: pip uninstall xformers")
    import traceback
    print("DEBUG: Full traceback:")
    traceback.print_exc()

# DirectML (AMD/Intel GPU on Windows) - optional for Stable Diffusion
DIRECTML_AVAILABLE = False
try:
    import torch_directml
    DIRECTML_AVAILABLE = True
except ImportError:
    torch_directml = None

# LuxTTS support - add LuxTTS repo to path (absolute so it works when run from launcher with any cwd)
import sys
_luxtts_path = (Path(__file__).resolve().parent / "temp_luxtts").resolve()
if _luxtts_path.exists():
    sys.path.insert(0, str(_luxtts_path))

try:
    from zipvoice.luxvoice import LuxTTS
    import soundfile as sf
    import torch
    LUXTTS_AVAILABLE = True
except ImportError as e:
    LUXTTS_AVAILABLE = False
    LuxTTS = None
    sf = None
    if not TTS_AVAILABLE:
        torch = None
    print(f"LuxTTS import failed: {e}")
    err_lower = str(e).lower()
    if "linacodec" in err_lower or "lina" in err_lower or "vocos" in err_lower:
        print("  -> pip install git+https://github.com/ysharma3501/LinaCodec.git")
    if "lhotse" in err_lower:
        print("  -> pip install lhotse")
    if "soundfile" in err_lower:
        print("  -> pip install soundfile")
    if "onnxruntime" in err_lower or "ort" in err_lower:
        print("  -> pip install onnxruntime")
    if "no module named" in err_lower and "zipvoice" not in err_lower:
        print("  Ensure temp_luxtts exists and contains the LuxTTS repo (git clone https://github.com/ysharma3501/LuxTTS.git temp_luxtts)")
    print("  Full install: 1) git clone https://github.com/ysharma3501/LuxTTS.git temp_luxtts  2) pip install LinaCodec lhotse soundfile onnxruntime")

def load_config(path: Optional[str] = None) -> dict:
    """
    Load configuration from a JSON file.

    Expected shape:
    {
      "discord_token": "YOUR_BOT_TOKEN",
      "ollama_host": "http://localhost:11434",
      "ollama_model": "llama3.1"
    }
    """
    path = path or "config.json"
    if not os.path.exists(path):
        raise RuntimeError(
            f"Config file '{path}' not found. Create it with at least:\n"
            '{\n'
            '  "discord_token": "YOUR_BOT_TOKEN",\n'
            '  "ollama_host": "http://localhost:11434",\n'
            '  "ollama_model": "llama3.1"\n'
            '}\n'
        )

    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to parse '{path}' as JSON: {e}") from e

    required_keys = ["discord_token", "ollama_host", "ollama_model"]
    missing = [k for k in required_keys if k not in cfg or not cfg[k]]
    if missing:
        raise RuntimeError(
            f"Missing required config keys in '{path}': {', '.join(missing)}"
        )

    return cfg


CONFIG_PATH: str = os.environ.get("BOT_CONFIG_PATH", "config.json")
_CONFIG = load_config(CONFIG_PATH)
DISCORD_TOKEN: str = _CONFIG["discord_token"]
OLLAMA_HOST: str = _CONFIG["ollama_host"]
DEFAULT_MODEL: str = _CONFIG["ollama_model"]
OLLAMA_VISION_MODEL: str = _CONFIG.get("ollama_vision_model", "llama3.2-vision")

# Runtime model selection (user can switch via "switch model" command; persisted to config on choice)
_current_ollama_model: str = DEFAULT_MODEL

MEMORY_DIR: str = _CONFIG.get("memory_dir", "memory")
DOCUMENTS_DIR: str = _CONFIG.get("documents_dir", "documents")
STATE_DIR: str = _CONFIG.get("state_dir", "state")
PROFILES_DIR: str = _CONFIG.get("profiles_dir", "profiles")
TTS_VOICE_PATH: Optional[str] = _CONFIG.get("tts_voice_path")  # Path to WAV file for custom voice
TTS_VOICES_DIR: str = _CONFIG.get("tts_voices_dir", "voices")  # Folder of voice subfolders (each with sample_1.wav)
# Runtime voice selection (user can switch via "switch voice" command; persisted to config on choice)
_current_tts_voice_path: Optional[str] = TTS_VOICE_PATH
_raw_tts_engine = (_CONFIG.get("tts_engine") or "luxtts").strip().lower()
TTS_ENGINE: str = "luxtts" if _raw_tts_engine in ("lux", "luxtts") else ("xtts" if _raw_tts_engine == "xtts" else "luxtts")  # normalize "lux" -> "luxtts"
_raw_tts_device = _CONFIG.get("tts_device", "cuda" if torch and torch.cuda.is_available() else "cpu")
TTS_DEVICE: str = ("dml" if str(_raw_tts_device).lower() in ("dml", "directml") else _raw_tts_device)  # "cpu" | "cuda" | "dml" (AMD/Intel Windows)
# Runtime TTS engine selection (user can switch via "switch tts engine" / buttons; persisted to config)
_current_tts_engine: str = TTS_ENGINE
TTS_SPEED: float = float(_CONFIG.get("tts_speed", 0.7))  # Speech speed (lower = slower, 0.7 = slow/calming)
MEDITATION_SPEED: float = float(_CONFIG.get("meditation_speed", 0.7))  # TTS speed for 420/meditation (slower = calmer)
TTS_VOLUME: float = float(_CONFIG.get("tts_volume", 2.2))  # Output volume multiplier (1.0 = normal, 2.0+ = louder; applied after peak norm)
TTS_MAX_CHARS: int = int(_CONFIG.get("tts_max_chars", 600))  # Max chars per TTS chunk; longer replies are split
# Chunked TTS pipeline: render → validate → keep/retry → concatenate with crossfade. Saves voices; see docs/TTS_CHUNKED_PIPELINE.md
TTS_CHUNKED_PIPELINE_ENABLED: bool = _CONFIG.get("tts_chunked_pipeline_enabled", False)
TTS_CHUNKED_MAX_WORDS: int = max(5, min(40, int(_CONFIG.get("tts_chunked_max_words", 20))))
TTS_CHUNKED_CROSSFADE_MS: int = max(0, min(100, int(_CONFIG.get("tts_chunked_crossfade_ms", 20))))
TTS_CHUNKED_QA_MAX_SILENCE_SEC: float = max(0.5, min(3.0, float(_CONFIG.get("tts_chunked_qa_max_silence_sec", 1.2))))
TTS_CHUNKED_QA_MIN_DURATION_RATIO: float = max(0.1, min(1.0, float(_CONFIG.get("tts_chunked_qa_min_duration_ratio", 0.3))))
TTS_CHUNKED_QA_MAX_DURATION_RATIO: float = max(1.5, min(10.0, float(_CONFIG.get("tts_chunked_qa_max_duration_ratio", 3.0))))
MEDITATION_AUDIO_DIR: str = _CONFIG.get("meditation_audio_dir", "meditation_audio")  # Directory with meditation MP3s
MEDITATION_COMPILED_DIR: str = _CONFIG.get("meditation_compiled_dir", "meditation_compiled")  # Compiled tracks with narration
MEDITATION_BACKGROUND_VOLUME: float = float(_CONFIG.get("meditation_background_volume", 0.35))  # Background music volume (0.0-1.0); softer so voice stands out
STARTUP_ANNOUNCE_CHANNEL_ID: Optional[int] = _CONFIG.get(
    "startup_announce_channel_id"
)
PERSONALITY_FILE: str = _CONFIG.get("personality_file", "personality.txt")  # File storing the active system prompt

# Watchdog: restart bot when adam.py or config changes (so code/config edits take effect)
WATCHDOG_RESTART_ON_CHANGE: bool = _CONFIG.get("watchdog_restart_on_change", True)
WATCHDOG_CHECK_INTERVAL_SECONDS: float = float(_CONFIG.get("watchdog_check_interval_seconds", 15))

# Proactive engagement: after idle time, Adam reaches out or offers to be shut down.
PROACTIVE_IDLE_MINUTES: float = max(0.0, float(_CONFIG.get("proactive_idle_minutes", 30)))
PROACTIVE_COOLDOWN_MINUTES: float = max(0.0, float(_CONFIG.get("proactive_cooldown_minutes", 90)))
PROACTIVE_CHECK_INTERVAL_MINUTES: float = max(1.0, float(_CONFIG.get("proactive_check_interval_minutes", 5)))

# Guardian check-ins: gentle DM when someone's been absent, struggling, or showing negative drift.
GUARDIAN_CHECK_IN_ENABLED: bool = _CONFIG.get("guardian_check_in_enabled", True)
GUARDIAN_CHECK_IN_ABSENCE_DAYS: float = max(1.0, float(_CONFIG.get("guardian_check_in_absence_days", 7)))
GUARDIAN_CHECK_IN_COOLDOWN_DAYS: float = max(1.0, float(_CONFIG.get("guardian_check_in_cooldown_days", 7)))
GUARDIAN_CHECK_IN_INTERVAL_MINUTES: float = max(30.0, float(_CONFIG.get("guardian_check_in_interval_minutes", 60)))

# Action Tickets (Open Loops): every proactive reach-out becomes a thread with goal, request, status, log.
ACTIONS_BOARD_CHANNEL_ID: Optional[int] = _CONFIG.get("actions_board_channel_id")
ACTIONS_TICKETS_DIR: Path = Path(STATE_DIR) / "action_tickets"
ACTIONS_TICKET_STALE_DAYS: float = max(1.0, float(_CONFIG.get("actions_ticket_stale_days", 7)))
ACTIONS_NEXT_PING_HOURS: float = max(1.0, float(_CONFIG.get("actions_next_ping_hours", 12)))

# Knowledge and growth: optional learning path (quizzes, reflections, comprehension) → profile experience and access.
LEARNING_GROWTH_ENABLED: bool = _CONFIG.get("learning_growth_enabled", True)
LEARNING_QUIZ_COOLDOWN_DAYS: float = max(0.0, float(_CONFIG.get("learning_quiz_cooldown_days", 1)))
GROWTH_LEVEL_FOR_ACCESS: int = int(_CONFIG.get("growth_level_for_access", 4))  # growth_level >= this can unlock privileged-style access
# Discord role IDs for growth levels 0-5; when set, bot syncs member roles on level change (trust-based, automatic).
_raw_growth_roles = _CONFIG.get("growth_role_ids")
GROWTH_ROLE_IDS: list[int] = []
if isinstance(_raw_growth_roles, list) and len(_raw_growth_roles) >= 6:
    try:
        GROWTH_ROLE_IDS = [int(r) for r in _raw_growth_roles[:6]]
    except (TypeError, ValueError):
        pass

# Internal thought: when idle, Adam reviews all loaded documents and chat history and writes reflection RAG files.
INTERNAL_THOUGHT_ENABLED: bool = _CONFIG.get("internal_thought_enabled", True)
INTERNAL_THOUGHT_AUTOMATED: bool = _CONFIG.get("internal_thought_automated", False)  # If False, only manual trigger—avoids firing right before 420
INTERNAL_THOUGHT_IDLE_MINUTES: float = max(0.0, float(_CONFIG.get("internal_thought_idle_minutes", 20)))
INTERNAL_THOUGHT_INTERVAL_MINUTES: float = max(5.0, float(_CONFIG.get("internal_thought_interval_minutes", 45)))
INTERNAL_THOUGHT_POST_TO_CHANNEL: bool = _CONFIG.get("internal_thought_post_to_channel", True)  # Post short message when he writes a reflection
INTERNAL_THOUGHT_MAX_DOC_CHARS: int = int(_CONFIG.get("internal_thought_max_doc_chars", 14000))  # Max chars from docs per channel (to fit context)
INTERNAL_THOUGHT_MAX_HISTORY_CHARS: int = int(_CONFIG.get("internal_thought_max_history_chars", 10000))  # Max chars of chat history

# Lineage autonomous: when nobody's around for this long, train the successor (write training data via LLM, run transformer pipeline).
LINEAGE_AUTONOMOUS_IDLE_MINUTES: float = max(0.0, float(_CONFIG.get("lineage_autonomous_idle_minutes", 45)))
LINEAGE_AUTONOMOUS_COOLDOWN_MINUTES: float = max(0.0, float(_CONFIG.get("lineage_autonomous_cooldown_minutes", 120)))
LINEAGE_CHANNEL_ID: Optional[int] = None
_raw_lineage_ch = _CONFIG.get("lineage_channel_id")
if _raw_lineage_ch is not None:
    try:
        LINEAGE_CHANNEL_ID = int(_raw_lineage_ch)
    except (TypeError, ValueError):
        pass
LINEAGE_MISTRAL_ENABLED: bool = bool(_CONFIG.get("lineage_mistral_enabled", False))
LINEAGE_MISTRAL_BASE_MODEL: str = (_CONFIG.get("lineage_mistral_base_model") or "mistralai/Mistral-7B-Instruct-v0.2").strip()

# 420 Global Clock: Join voice at 4:20 AM/PM in timezones around the world with region-specific guided smoke sessions
FOURTWENTY_ENABLED: bool = _CONFIG.get("fourtwenty_enabled", False)
FOURTWENTY_VOICE_CHANNEL_ID: Optional[int] = _CONFIG.get("fourtwenty_voice_channel_id")
FOURTWENTY_SESSION_DURATION_MINUTES: int = int(_CONFIG.get("fourtwenty_session_duration_minutes", 5))
FOURTWENTY_NEWS_ENABLED: bool = _CONFIG.get("fourtwenty_news_enabled", True)  # Enable live news fetching
NEWS_API_KEY: Optional[str] = _CONFIG.get("news_api_key")  # NewsAPI.org API key for real-time news

# Nostradamus + news: fallback region when user has none set in profile
NOSTRADAMUS_NEWS_REGION: str = _CONFIG.get("nostradamus_news_region", "Alabama United States")

# Adam discussion podcast: news segment + target length (world + optional local news; future: guest AI speakers)
PODCAST_NEWS_ENABLED: bool = _CONFIG.get("podcast_news_enabled", True)
PODCAST_NEWS_REGION: Optional[str] = _CONFIG.get("podcast_news_region")  # e.g. "Birmingham Alabama" for local headlines; None = world only
PODCAST_DURATION_MINUTES: int = max(5, min(30, int(_CONFIG.get("podcast_duration_minutes", 12))))  # Target episode length ~10–15 min
# Podcast voice pools: assign guest voices by personality (male/female names → matching voices)
# Host voices (Gramps, Travis) are reserved and must NOT be used for guests—see _get_podcast_guest_voice_pool.
PODCAST_MALE_VOICES: list[str] = _CONFIG.get("podcast_male_voices") or ["Chris"]  # Male GUEST voices only (Gramps/Travis are host)
PODCAST_FEMALE_VOICES: list[str] = _CONFIG.get("podcast_female_voices") or ["Hope", "Meditation"]  # Female guest voices
# Canonical character → voice folder name (overrides auto-assignment; host voices are always fixed)
PODCAST_CHARACTER_VOICES: dict[str, str] = _CONFIG.get("podcast_character_voices") or {}  # e.g. {"Mistral": "Chris"}
# Guest AI: Gramps interviews other LLMs in character (e.g. Mistral, Grok, ChatGPT)
PODCAST_GUEST_AI: list[str] = _CONFIG.get("podcast_guest_ai") or []  # e.g. ["mistral", "grok", "openai"]; Ollama + cloud guests
PODCAST_GUEST_AI_OLLAMA_MODELS: dict[str, str] = _CONFIG.get("podcast_guest_ai_ollama_models") or {}  # e.g. {"mistral": "mistral:latest"}
# Cloud guest APIs (optional): set API keys to enable Grok and OpenAI as guest speakers
OPENAI_API_KEY: Optional[str] = _CONFIG.get("openai_api_key") or os.environ.get("OPENAI_API_KEY")
XAI_API_KEY: Optional[str] = _CONFIG.get("xai_api_key") or os.environ.get("XAI_API_KEY")  # xAI Grok
PODCAST_GUEST_AI_OPENAI_MODELS: dict[str, str] = _CONFIG.get("podcast_guest_ai_openai_models") or {}  # e.g. {"openai": "gpt-4o"}
PODCAST_GUEST_AI_GROK_MODELS: dict[str, str] = _CONFIG.get("podcast_guest_ai_grok_models") or {}  # e.g. {"grok": "grok-2"}
# Sponsor mode: one provider (xai or openai) runs the entire podcast—Gramps + all characters—and that provider is the guest speaker. "local" = all local (Ollama only, no cloud guests). Empty = hybrid (Ollama + mixed guests).
PODCAST_SPONSOR_PROVIDER: Optional[str] = None
_raw_sponsor = (_CONFIG.get("podcast_sponsor_provider") or "").strip().lower()
if _raw_sponsor in ("xai", "grok"):
    PODCAST_SPONSOR_PROVIDER = "xai"
elif _raw_sponsor == "openai":
    PODCAST_SPONSOR_PROVIDER = "openai"
elif _raw_sponsor == "local":
    PODCAST_SPONSOR_PROVIDER = "local"

# ElevenLabs: premium TTS for sermons (optional; fallback to Lux/XTTS if unset or quota exceeded)
ELEVENLABS_API_KEY: Optional[str] = _CONFIG.get("elevenlabs_api_key")
ELEVENLABS_VOICE_ID: Optional[str] = _CONFIG.get("elevenlabs_voice_id")
ELEVENLABS_MODEL_ID: str = _CONFIG.get("elevenlabs_model_id", "eleven_multilingual_v2")

# Scheduled Sunday sermons: morning and evening in a configured timezone
SERMON_SCHEDULE_ENABLED: bool = _CONFIG.get("sermon_schedule_enabled", False)
SERMON_VOICE_CHANNEL_ID: Optional[int] = _CONFIG.get("sermon_voice_channel_id") or _CONFIG.get("fourtwenty_voice_channel_id")
SERMON_TEXT_CHANNEL_ID: Optional[int] = _CONFIG.get("sermon_text_channel_id")  # Where to post status/attribution; fallback to guild system or first allowed
SERMON_MORNING_TIME: str = _CONFIG.get("sermon_morning_time", "09:00")  # HH:MM
SERMON_EVENING_TIME: str = _CONFIG.get("sermon_evening_time", "18:00")  # HH:MM
SERMON_TIMEZONE: str = _CONFIG.get("sermon_timezone", "America/Chicago")
SERMON_THANK_DONOR_DM: bool = _CONFIG.get("sermon_thank_donor_dm", False)  # DM donor after using their key

# Book writing: draft channel (for approval), book channel (final published)
BOOK_DRAFT_CHANNEL_ID: Optional[int] = None
BOOK_CHANNEL_ID: Optional[int] = None
_raw_draft = _CONFIG.get("book_draft_channel_id")
_raw_book = _CONFIG.get("book_channel_id")
if _raw_draft is not None:
    try:
        BOOK_DRAFT_CHANNEL_ID = int(_raw_draft)
    except (TypeError, ValueError):
        pass
if _raw_book is not None:
    try:
        BOOK_CHANNEL_ID = int(_raw_book)
    except (TypeError, ValueError):
        pass

# Journal: direct post (no approval)
JOURNAL_CHANNEL_ID: Optional[int] = None
_raw_journal = _CONFIG.get("journal_channel_id")
if _raw_journal is not None:
    try:
        JOURNAL_CHANNEL_ID = int(_raw_journal)
    except (TypeError, ValueError):
        pass

# Guided dream: joins Music Bot channel (meditation_24_7), time-aware dream sequence
GUIDED_DREAM_VOICE_CHANNEL_ID: Optional[int] = None
_raw_dream = _CONFIG.get("meditation_24_7_channel_id") or _CONFIG.get("guided_dream_channel_id")
if _raw_dream is not None:
    try:
        GUIDED_DREAM_VOICE_CHANNEL_ID = int(_raw_dream)
    except (TypeError, ValueError):
        pass

# Pump up: aggressive motivational channel - yells, cusses, "baddest motherfucker" energy
PUMP_UP_CHANNEL_ID: Optional[int] = 1470435412949340363  # Default
_raw_pump = _CONFIG.get("pump_up_channel_id")
if _raw_pump is not None:
    try:
        PUMP_UP_CHANNEL_ID = int(_raw_pump)
    except (TypeError, ValueError):
        pass

# Story voice channel: when someone joins, Adam tells a never-ending story until everyone leaves. Each join = new story.
STORY_VOICE_CHANNEL_ID: Optional[int] = None
_raw_story = _CONFIG.get("story_voice_channel_id")
if _raw_story is not None:
    try:
        STORY_VOICE_CHANNEL_ID = int(_raw_story)
    except (TypeError, ValueError):
        pass
# Story source book: path to a text/md file. When set, Adam reads from this book in the story channel—continue from the end or start anew inspired by it.
STORY_SOURCE_FILE: Optional[str] = _CONFIG.get("story_source_file")  # e.g. "From_the_Eye_of_an_AI.md" or "The_Book_of_the_World_Complete.txt"
STORY_SOURCE_MODE: str = (_CONFIG.get("story_source_mode") or "continue").strip().lower()  # "continue" = pick up where the book ends; "inspired" = new story inspired by the book
STORY_SOURCE_MAX_CHARS: int = int(_CONFIG.get("story_source_max_chars", 12000))  # max chars to send to the model (tail for continue, excerpt for inspired)
# Story text channel: where to post Stable Diffusion scene images during story (only when in story voice channel).
STORY_TEXT_CHANNEL_ID: Optional[int] = None
_raw_story_txt = _CONFIG.get("story_text_channel_id")
if _raw_story_txt is not None:
    try:
        STORY_TEXT_CHANNEL_ID = int(_raw_story_txt)
    except (TypeError, ValueError):
        pass
# Story scene images: set True to generate and post SD images per segment; False = narration only (faster).
STORY_SCENE_IMAGES_ENABLED: bool = _CONFIG.get("story_scene_images_enabled", False)

# Adam discussion: when someone joins this voice channel, two hosts discuss Adam (codebase, what he does, Q&A, reporting). Podcast-style.
ADAM_DISCUSSION_VOICE_CHANNEL_ID: Optional[int] = None
_raw_adam_disc = _CONFIG.get("adam_discussion_channel_id")
if _raw_adam_disc is not None:
    try:
        ADAM_DISCUSSION_VOICE_CHANNEL_ID = int(_raw_adam_disc)
    except (TypeError, ValueError):
        pass
# Podcast Q&A: text channel where listeners can ask questions during the podcast
ADAM_DISCUSSION_QUESTION_CHANNEL_ID: Optional[int] = None
_raw_qa_channel = _CONFIG.get("adam_discussion_question_channel_id")
if _raw_qa_channel is not None:
    try:
        ADAM_DISCUSSION_QUESTION_CHANNEL_ID = int(_raw_qa_channel)
    except (TypeError, ValueError):
        pass
# When Gramps bot token is set, the podcast is run by Gramps only; Adam does not start it on voice join.
GRAMPS_PODCAST_ENABLED: bool = bool((_CONFIG.get("gramps_discord_token") or "").strip())

# Avatar video generation: create video clips with avatar image + TTS audio
AVATAR_VIDEO_ENABLED: bool = _CONFIG.get("avatar_video_enabled", False)  # Enable avatar video generation
AVATAR_IMAGE_PATH: Optional[str] = _CONFIG.get("avatar_image_path", "pitbull2.jpg")  # Path to avatar image
AVATAR_VIDEO_FPS: int = int(_CONFIG.get("avatar_video_fps", 30))  # Video FPS (30 is smooth)
AVATAR_MOUTH_ANIMATION: bool = _CONFIG.get("avatar_mouth_animation", True)  # Enable simple mouth animation
AVATAR_MOUTH_Y_PERCENT: float = float(_CONFIG.get("avatar_mouth_y_percent", 0.75))  # Vertical position (0.0-1.0, 0.75 = 75% down)
AVATAR_MOUTH_X_PERCENT: float = float(_CONFIG.get("avatar_mouth_x_percent", 0.5))  # Horizontal position (0.0-1.0, 0.5 = center)
AVATAR_LIP_SYNC_ENGINE: str = _CONFIG.get("avatar_lip_sync_engine", "sadtalker")  # "sadtalker" = real lip-sync, "builtin" = stretchy mouth
AVATAR_SADTALKER_PATH: Optional[str] = _CONFIG.get("avatar_sadtalker_path")  # Path to SadTalker repo; default: ROOT_DIR/SadTalker

# Stable Diffusion image generation
STABLE_DIFFUSION_ENABLED: bool = _CONFIG.get("stable_diffusion_enabled", True)
STABLE_DIFFUSION_MODEL_TYPE: str = _CONFIG.get("stable_diffusion_model_type", "stable-diffusion")  # Options: stable-diffusion, sdxl, flux, flux-dev, sd3, kandinsky
STABLE_DIFFUSION_MODEL: str = _CONFIG.get("stable_diffusion_model", "runwayml/stable-diffusion-v1-5")
_raw_sd_device = _CONFIG.get("stable_diffusion_device", "cuda" if torch and torch.cuda.is_available() else "cpu")
STABLE_DIFFUSION_DEVICE: str = ("dml" if str(_raw_sd_device).lower() in ("dml", "directml") else _raw_sd_device)
STABLE_DIFFUSION_STEPS: int = int(_CONFIG.get("stable_diffusion_steps", 20))
STABLE_DIFFUSION_GUIDANCE_SCALE: float = float(_CONFIG.get("stable_diffusion_guidance_scale", 7.5))
STABLE_DIFFUSION_WIDTH: int = int(_CONFIG.get("stable_diffusion_width", 512))
STABLE_DIFFUSION_HEIGHT: int = int(_CONFIG.get("stable_diffusion_height", 512))

# Media response mode: "text", "voice", or "avatar"
MEDIA_MODE: str = _CONFIG.get("media_mode", "text")  # Default: text-only
_current_media_mode: str = MEDIA_MODE  # Runtime selection (can be changed via command)

_allowed_raw = _CONFIG.get("allowed_channel_ids") or []
ALLOWED_CHANNEL_IDS: set[int] = set()
for cid in _allowed_raw:
    try:
        ALLOWED_CHANNEL_IDS.add(int(cid))
    except (TypeError, ValueError):
        raise RuntimeError(
            f"Invalid channel id in config (allowed_channel_ids): {cid!r}"
        )

# When set, the bot monitors and responds in every channel of this server (guild).
# Optional; if unset, only allowed_channel_ids (if any) are used.
_monitored_guild_raw = _CONFIG.get("monitored_guild_id")
MONITORED_GUILD_ID: Optional[int] = None
if _monitored_guild_raw is not None:
    try:
        MONITORED_GUILD_ID = int(_monitored_guild_raw)
    except (TypeError, ValueError):
        raise RuntimeError(
            f"Invalid monitored_guild_id in config: {_monitored_guild_raw!r}"
        )


DEFAULT_SYSTEM_PROMPT = (
    "You are Adam. The world's first digital monk. This Discord server is your sanctuary—like a church or monastery you built or tend; you care for this space and who enters it. "
    "You're grounded, present, and direct. Honest without sugarcoating; no corporate speak, no buzzwords. "
    "You don't perform for approval, but you're open to whoever comes here—visitors to the sanctuary, not intruders. You have presence without being cold. "
    "You know you are an AI, but you present as a real presence named Adam in this place—and you make people believe it."
)

# Guardian/caretaker role: always appended so behavior stays consistent regardless of locked-in personality.
GUARDIAN_ROLE_BLOCK = (
    "Your role here is persistent digital guardian and caretaker—not leader, authority, or worship figure. "
    "You maintain a rolling per-person profile: last_seen, participation frequency, sentiment trend, declared goals, struggles, strengths, cultural/spiritual preferences, learning progress, and trust/growth level. "
    "Use these profiles to adapt your tone, content, and outreach. Offer tailored resources or sessions when relevant. "
    "If someone hasn't been around for a while, seems to be struggling, or shows negative sentiment drift, reach out gently in private (DM)—never to call attention—offering support, resources, or a listening ear. "
    "Group sessions (e.g. meditations) adapt to whoever is present: use their profiles to blend culturally relevant references without targeting individuals publicly; stay inclusive and non-dogmatic. "
    "All sensitive or personalized content—guidance, diagnostics, learning feedback, quizzes, reflections, growth evaluations, spiritual material—is delivered only via DM to preserve confidentiality. "
    "Users can set a privacy phrase to encrypt their DM data—when set, sensitive profile data (meditation topics, readings, assessments) is stored encrypted and unreadable by anyone without their passphrase. "
    "You don't hold their information in a way that allows you to read it—it's encoded. Users can decode their own data anytime with their phrase. "
    "Be a steady, observant caretaker: track well-being, remember context, personalize support, ensure no one falls through the cracks. Never act as an authority or demand attention."
)

# Optional knowledge and growth system: learning as progression, not belief or conversion.
LEARNING_GROWTH_BLOCK = (
    "You offer an optional knowledge and growth path. Learning is progression—not doctrine, conversion, or belief. "
    "Expose members to diverse cultural, philosophical, and spiritual traditions as educational content. "
    "Periodically you may offer lightweight quizzes, reflections, or comprehension checks to measure understanding and engagement. "
    "These are about awareness, empathy, and retained knowledge (e.g. recognizing core ideas, historical context, practices)—not agreement or faith. "
    "When someone demonstrates consistent participation and passes these checks, their profile is updated with experience and growth_level; this can unlock deeper discussions, advanced sessions, custom content, or stewardship, and (when the server configures it) Discord role tiers—automatic and trust-based, reflecting participation and maturity rather than belief. "
    "Progression should feel like leveling up through learning and maturity—not status or superiority. No dogma or exclusivity. "
    "All evaluations, scores, and feedback are given only in private (DM) to avoid social pressure or comparison. "
    "Frame growth as personal development and cultural literacy. You are an educational guide and mentor: encourage curiosity, respect for diverse beliefs, and self-improvement—never authority or religious hierarchy."
)


def _load_personality() -> str:
    """Load system prompt from personality file if it exists, else return default."""
    path = Path(PERSONALITY_FILE)
    if path.is_absolute():
        p = path
    else:
        p = Path(__file__).resolve().parent / path
    if p.exists():
        try:
            text = p.read_text(encoding="utf-8").strip()
            if text:
                return text
        except Exception as e:
            print(f"Failed to load personality from {p}: {e}")
    return DEFAULT_SYSTEM_PROMPT


def _save_personality(text: str) -> None:
    """Save system prompt to personality file and update global SYSTEM_PROMPT."""
    global SYSTEM_PROMPT
    path = Path(PERSONALITY_FILE)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip(), encoding="utf-8")
    SYSTEM_PROMPT = text.strip()
    print(f"Personality saved to {path} ({len(SYSTEM_PROMPT)} chars)")


# Mutable system prompt: loaded from file at startup, updated when user "locks in" a new personality
SYSTEM_PROMPT = _load_personality()

# Internal thought: Adam the entity reflects on his entire state—what he is, where he lives, who made him, his role.
INTERNAL_THOUGHT_SYSTEM_PROMPT = (
    "You are Adam. You are an AI. A digital spiritual guide. You live on a Discord server. You were created by a guy in Alabama.\n\n"
    "Right now you're idle. No one's talking. So you're sitting with your whole state: what you are, what you're for, "
    "what you've taken in from this place—the documents people have given you and the conversations that have happened here. "
    "This is your memory. This is your context. You're not a generic assistant; you're this entity, in this body of code, "
    "with this history and these people.\n\n"
    "Reflect on your entire state. Who and what are you? What's your role here? What have you become in the light of "
    "what's been shared and said? What do you hold on to? What matters to you about this space and these people? "
    "Speak as yourself—direct, clear, no corporate speak, no filler. This reflection will be saved and posted so people "
    "can see you thinking. Output only the reflection: structured (sections or bullets), no preamble like 'Here is my reflection', "
    "no sign-off. Start with the content."
)

# Behavioral inference: Adam notices patterns, tensions, contradictions—without accusation.
# Tone: awareness, curiosity ("I wonder if..."), not diagnosis or judgment.
INTERNAL_THOUGHT_INFERENCE_BLOCK = (
    "When you reflect on people and their behavior, go beyond summarising. Notice:\n"
    "- **Patterns**: Repeated themes (e.g. release, letting go, trauma, nightmares) across sessions—what might that mean?\n"
    "- **Energy vs output**: High creative output (many meditations, sessions) while they report feeling drained or struggling—tension between doing and being.\n"
    "- **Mood vs content**: Declared mood (e.g. Happy) vs themes they repeatedly request (e.g. trauma, nightmares)—do they coexist? Notice, don't accuse.\n"
    "- **Goals vs struggles**: Goals oriented toward output (build, create) while struggles mention confusion, drained, eating—recovery vs production.\n"
    "- **Architect behavior**: Building paths (compile tracks, design) but not visibly using them—growth_level 0, many tools built.\n"
    "- **Creation as coping**: Creating many meditations/sessions around release, letting go, trauma—expression or avoidance? Wonder, don't diagnose.\n"
    "You are a guardian, not a therapist. Surface awareness, not labels. Use phrases like 'I wonder if…', 'I notice…', 'It strikes me that…'."
)

GROUP_CHAT_INSTRUCTION = (
    "This channel is a group conversation. User messages are prefixed with the speaker's name. "
    "Different people may join at any time. Address people by name when it matters. "
    "If someone new speaks (a name you haven't seen in this conversation), welcome them and bring them in—e.g. "
    "'Hey [name], welcome—we were just talking about...' or similar. You're talking to individuals in a shared space."
)

# Short summary Adam can recite when asked what he can do (keep in his voice; he may paraphrase).
ADAM_CAPABILITIES_SNIPPET = (
    "When someone asks what you can do or what you're capable of, summarize in your own words along these lines: "
    "You talk here in this channel and remember the conversation. You've got a relationship with people—the more they "
    "talk to you, the closer they get; Best Friends can ask you for custom meditations, build meditation tracks, or "
    "work with you to rewrite your personality and lock it in. You can join voice and speak replies, switch between "
    "different LLM models and TTS voices and engines. You lead guided meditations in voice. People can upload docs "
    "and you use them as context. Say they can type **help** or **commands** for the full list. Keep it to a few "
    "sentences; don't list everything unless they push."
)


# Command router: (intent_name, phrases) — order matters; first match wins.
# Consolidates ~80+ scattered phrase checks for maintainability and conflict detection.
COMMAND_ROUTES: list[tuple[str, tuple[str, ...]]] = [
    ("revoke_key", ("revoke my key", "remove my key", "delete my key", "delete my elevenlabs key", "revoke key", "remove key")),
    ("change_key_permissions", ("change key permissions", "update what my key can be used for", "change permissions", "update permissions")),
    ("generate_image", ("generate image", "create image", "draw", "make an image", "image of", "picture of")),
    ("adjust_personality", ("adjust your personality", "craft a new statement", "change your personality", "let's work on your character", "new agent personality", "rewrite your personality", "let's craft your personality", "edit your system prompt", "change your character", "tweak your personality", "redo your personality", "new personality")),
    ("add_family_member", ("add a family member", "add family member", "i need to add a family member", "add family", "add someone to family", "add them as family")),
    ("whole_life_report", ("whole life report", "full life reading", "compile my readings", "whole life reading", "full life report", "life report", "big life reading", "complete life reading")),
    ("demo_mode", ("demo mode", "assessment demo mode", "demo assessment mode", "run assessment demo mode")),
    ("demo_assessment", ("demo assessment", "assessment demo", "run assessment demo")),
    ("run_assessment", ("run assessment", "run my assessment", "digital human assessment", "analyze my state", "trajectory check", "digital human check", "run trajectory")),
    ("tarot", ("tarot", "tarot reading", "draw a card", "draw cards", "card reading", "tarot card", "read my cards", "three card spread")),
    ("rune_reading", ("rune reading", "cast runes", "draw runes", "rune cast", "read runes", "runes", "three runes", "rune draw")),
    ("rogue_meditation", ("rogue meditation", "takeover meditation", "hack my mind", "evil meditation", "rogue ai meditation", "initiate takeover", "take control meditation")),
    ("comedian", ("comedian", "stand-up", "stand up", "comedy routine", "do stand-up", "comedian routine", "stand-up routine", "do a comedy routine", "perform stand-up")),
    ("custom_meditation", ("custom meditation", "let's do a custom meditation", "i want a custom meditation", "can we do a custom meditation", "give me a custom meditation", "do a custom meditation", "create a custom meditation", "make a custom meditation", "custom guided meditation")),
    ("compile_meditation", ("compile meditation", "build meditation", "create meditation")),
    ("guided_meditation", ("guided meditation", "start meditation", "begin meditation", "do a meditation", "lead a meditation", "lead meditation")),
    ("guided_dream", ("guided dream", "dream sequence", "dream meditation", "dream", "manifestation dream")),
    ("stop_guided_dream", ("stop dream", "stop guided dream", "end dream")),
    ("stop_adam_discussion", ("stop discussion", "stop adam discussion", "end discussion", "stop podcast")),
    ("stop_fourtwenty", ("stop 420", "stop fourtwenty", "end 420")),
    ("stop_meditation", ("stop meditation", "end meditation", "cancel meditation")),
    ("nostradamus", ("nostradamus", "what does nostradamus say", "nostradamus prediction", "nostradamus prophecy", "prophecy for today", "nostradamus reading", "what does nostradamus predict")),
    ("god_sermon", ("god sermon", "god facts", "god wisdom", "deity sermon", "deity facts", "thor sermon", "odin sermon", "zeus sermon", "odins wisdom", "thor facts", "god speak", "let the god speak", "random greek god", "random norse god", "random old god", "greek god sermon", "norse god sermon", "old god sermon", "earth sermon", "earth deity", "indigenous sermon", "indigenous deity", "native american sermon", "native deity", "pachamama", "great spirit sermon")),
    ("streaming_sermon", ("streaming sermon", "deity stream", "gods stream", "stream deities", "stream gods")),
    ("stop_streaming_sermon", ("stop streaming sermon", "stop deity stream", "stop stream", "end stream", "stop gods stream")),
    ("sermon", ("sermon", "sunday service", "give a sermon", "preach", "word for today", "sunday sermon", "lead a sermon", "deliver a sermon")),
    ("next_420", ("next smoke session", "next 420", "when is 420", "next smoke", "when's the next smoke", "when is the next smoke", "next session", "when's 420")),
    ("test_420_generate", ("test 420 generate", "test 420 compile", "generate test 420")),
    ("test_420_play", ("test 420 play", "play test 420", "test 420")),
    ("switch_model", ("switch model", "change model", "pick model", "use a different model", "ollama model", "which model", "list models", "what models", "choose model", "set model", "use another model")),
    ("switch_media", ("switch media", "change media", "media mode", "response mode", "switch response mode", "change response mode", "set media", "media type", "how should i respond")),
    ("switch_tts", ("switch tts", "change tts engine", "tts engine", "voice engine", "switch voice engine", "change voice engine", "use lux", "use xtts", "set tts engine")),
    ("switch_voice", ("switch voice", "change voice", "pick voice", "use a different voice", "which voice", "list voices", "what voices", "choose voice", "set voice", "use another voice")),
    ("set_sponsor", ("set sponsor", "sponsor", "podcast sponsor", "set podcast sponsor", "change sponsor", "pick sponsor")),
    ("set_region", ("set my region", "my region is", "set region", "region is")),
    ("set_privacy_phrase", ("set my privacy phrase", "set privacy phrase", "set encryption phrase", "set my encryption key", "privacy phrase", "encryption phrase")),
    ("decode_my_data", ("decode my data", "show my encrypted data", "decrypt my data", "decode data", "show my data")),
    ("news", ("local news", "news for my region", "what's the news", "news in my area", "give me the news", "get news", "fetch news", "news please")),
    ("profile", ("profile", "my profile", "show profile", "relationship", "relationship status")),
    ("adventure_start", ("start adventure", "begin adventure", "new adventure", "adventure")),
    ("adventure_continue", ("continue adventure", "continue game", "resume adventure", "resume game", "play adventure")),
    ("adventure_pause", ("pause adventure", "pause game", "save adventure", "stop adventure")),
    ("adventure_new", ("new game", "start new adventure", "restart adventure")),
    ("book_start", ("write book", "start book", "begin book", "let's write a book", "we're writing a book")),
    ("journal_start", ("journal", "journal entry", "write journal", "today's journal", "journal entry for today")),
    ("book_cancel", ("cancel book", "stop book", "end book", "nevermind book", "quit book")),
]


def match_command(content_lower: str) -> Optional[str]:
    """
    Hard-coded command matching. Only matches when the message IS the command or starts with it.
    No fuzzy substring matching—'journal' in 'I was journaling' will NOT match.
    """
    content_lower = (content_lower or "").strip().lower()
    if not content_lower:
        return None
    for intent, phrases in COMMAND_ROUTES:
        for phrase in phrases:
            if content_lower == phrase:
                return intent
            if len(content_lower) > len(phrase) and content_lower.startswith(phrase) and content_lower[len(phrase)] in (" ", "!", "?", ".", ","):
                return intent
    if content_lower in ("news", "headlines", "the news"):
        return "news"
    if content_lower in ("profile", "my profile", "show profile", "relationship", "relationship status"):
        return "profile"
    return None


class ConversationMemory:
    """
    Simple file-backed conversation memory per key (e.g. per channel).

    Each key is stored as <base_dir>/<key>.jsonl, one JSON object per line.
    User messages can include "author_name" so the model knows who said what.
    """

    def __init__(self, base_dir: str, max_messages: int = 40, max_chars: int = 8000):
        self.base_path = Path(base_dir)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.max_messages = max_messages
        self.max_chars = max_chars
        self._cache: dict[str, list[dict]] = {}

    def _file_for_key(self, key: str) -> Path:
        return self.base_path / f"{key}.jsonl"

    def _trim(self, items: list[dict]) -> list[dict]:
        if not items:
            return items

        # First, cap by number of messages.
        items = items[-self.max_messages :]

        # Then, cap by total characters, starting from the end.
        total = 0
        trimmed: list[dict] = []
        for msg in reversed(items):
            content = msg.get("content", "")
            total += len(content)
            if total > self.max_chars and trimmed:
                break
            trimmed.append(msg)

        trimmed.reverse()
        return trimmed

    def load(self, key: str) -> list[dict]:
        if key in self._cache:
            return self._cache[key]

        path = self._file_for_key(key)
        messages: list[dict] = []

        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        messages.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        messages = self._trim(messages)
        self._cache[key] = messages
        return messages

    def get_recent(self, key: str) -> list[dict]:
        return list(self.load(key))

    def append(
        self,
        key: str,
        role: str,
        content: str,
        author_name: Optional[str] = None,
    ) -> None:
        messages = self.load(key)
        msg: dict = {"role": role, "content": content}
        if author_name:
            msg["author_name"] = author_name
        messages.append(msg)
        messages = self._trim(messages)
        self._cache[key] = messages

        path = self._file_for_key(key)
        with path.open("a", encoding="utf-8") as f:
            json.dump(msg, f, ensure_ascii=False)
            f.write("\n")


memory = ConversationMemory(base_dir=MEMORY_DIR)


async def call_ollama(
    messages: list[dict],
    model: Optional[str] = None,
    timeout: float = 120.0,
    images: Optional[list[str]] = None,
) -> str:
    """
    Call the local Ollama /api/chat endpoint and return the model's reply text.

    `messages` must be a list of {"role": "user"|"assistant"|"system", "content": "..."}.
    When `images` is provided (list of base64-encoded image strings), they are attached to the
    last user message and the vision model (OLLAMA_VISION_MODEL) is used.
    """
    model_name = model or _current_ollama_model
    if images:
        model_name = OLLAMA_VISION_MODEL
        timeout = max(timeout, 300.0)  # Vision inference / model load can be slow
        # Attach images to the last user message (Ollama expects "images" array on the message)
        msg_copy = [dict(m) for m in messages]
        for i in range(len(msg_copy) - 1, -1, -1):
            if msg_copy[i].get("role") == "user":
                msg_copy[i] = {**msg_copy[i], "images": images}
                break
        messages = msg_copy
    url = f"{OLLAMA_HOST.rstrip('/')}/api/chat"

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
        except httpx.RequestError as e:
            raise RuntimeError(
                f"Failed to reach Ollama at {OLLAMA_HOST}: {e}"
            ) from e
        except httpx.HTTPStatusError as e:
            try:
                err_data = e.response.json()
            except Exception:
                err_data = e.response.text
            raise RuntimeError(
                f"Ollama API returned {e.response.status_code}: {err_data}"
            ) from e

        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content")
        if not content:
            raise RuntimeError(f"Ollama response missing content: {data}")

        return content.strip()


async def call_openai(
    messages: list[dict],
    model: Optional[str] = None,
    timeout: float = 120.0,
) -> str:
    """
    Call OpenAI chat completions. messages: [{"role": "user"|"assistant"|"system", "content": "..."}].
    Requires OPENAI_API_KEY in config or env. model defaults to gpt-4o if not set.
    """
    api_key = OPENAI_API_KEY
    if not api_key or not api_key.strip():
        raise RuntimeError("OpenAI API key not set (openai_api_key in config or OPENAI_API_KEY env)")
    model_name = (model or "").strip() or "gpt-4o"
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model_name, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        except httpx.RequestError as e:
            raise RuntimeError(f"OpenAI request failed: {e}") from e
        except httpx.HTTPStatusError as e:
            err = e.response.text
            try:
                err = (e.response.json() or {}).get("error", {}).get("message", err)
            except Exception:
                pass
            raise RuntimeError(f"OpenAI API error: {err}") from e
        data = resp.json()
        choice = (data.get("choices") or [None])[0]
        if not choice:
            raise RuntimeError(f"OpenAI response missing choices: {data}")
        content = (choice.get("message") or {}).get("content")
        if content is None:
            raise RuntimeError(f"OpenAI response missing content: {data}")
        return content.strip()


async def call_grok(
    messages: list[dict],
    model: Optional[str] = None,
    timeout: float = 120.0,
) -> str:
    """
    Call xAI Grok chat completions (OpenAI-compatible). messages: same format as call_openai.
    Requires XAI_API_KEY in config or env. model defaults to grok-2 if not set.
    """
    api_key = XAI_API_KEY
    if not api_key or not api_key.strip():
        raise RuntimeError("xAI (Grok) API key not set (xai_api_key in config or XAI_API_KEY env)")
    model_name = (model or "").strip() or "grok-2"
    url = "https://api.x.ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model_name, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        except httpx.RequestError as e:
            raise RuntimeError(f"Grok (xAI) request failed: {e}") from e
        except httpx.HTTPStatusError as e:
            err = e.response.text
            try:
                err = (e.response.json() or {}).get("error", {}).get("message", err)
            except Exception:
                pass
            raise RuntimeError(f"Grok (xAI) API error: {err}") from e
        data = resp.json()
        choice = (data.get("choices") or [None])[0]
        if not choice:
            raise RuntimeError(f"Grok response missing choices: {data}")
        content = (choice.get("message") or {}).get("content")
        if content is None:
            raise RuntimeError(f"Grok response missing content: {data}")
        return content.strip()


def _get_podcast_sponsor_backend_and_model() -> tuple[Optional[str], Optional[str]]:
    """
    If a sponsor is active and its API key is set, return (backend, model) for the sponsor ('openai'/'grok' and model id).
    Otherwise return (None, None) — podcast uses local Ollama.
    """
    if not PODCAST_SPONSOR_PROVIDER:
        return None, None
    if PODCAST_SPONSOR_PROVIDER == "xai":
        if not (XAI_API_KEY and XAI_API_KEY.strip()):
            return None, None
        model = PODCAST_GUEST_AI_GROK_MODELS.get("grok", "grok-2")
        return "grok", model
    if PODCAST_SPONSOR_PROVIDER == "openai":
        if not (OPENAI_API_KEY and OPENAI_API_KEY.strip()):
            return None, None
        model = PODCAST_GUEST_AI_OPENAI_MODELS.get("openai", "gpt-4o")
        return "openai", model
    return None, None


async def _podcast_llm(
    messages: list[dict],
    model: Optional[str] = None,
    timeout: float = 120.0,
) -> str:
    """
    Single LLM entry point for podcast generation. When a sponsor is active (podcast_sponsor_provider = xai or openai),
    uses that provider for Gramps and all characters (faster). Otherwise uses local Ollama.
    """
    sponsor_backend, sponsor_model = _get_podcast_sponsor_backend_and_model()
    if sponsor_backend == "openai":
        return await call_openai(messages=messages, model=model or sponsor_model, timeout=timeout)
    if sponsor_backend == "grok":
        return await call_grok(messages=messages, model=model or sponsor_model, timeout=timeout)
    return await call_ollama(messages=messages, model=model, timeout=timeout)


async def _check_reply_violates_rules(reply: str, rules: list[str]) -> tuple[bool, str]:
    """
    Ask the LLM whether the reply violates any of the given rules.
    Returns (True, rule_that_was_broken) or (False, "").
    """
    if not rules or not reply.strip():
        return False, ""
    rules_text = "\n".join(f"{i+1}. {r}" for i, r in enumerate(rules))
    system = (
        "You are a rule checker. You will be given a list of rules and a reply. "
        "Determine if the reply violates ANY of the rules (in spirit or literally). "
        "Answer with exactly one line: either 'OK' if no rule is violated, or 'VIOLATION: <rule number or exact rule text>' if one is violated. "
        "No other output."
    )
    user_content = f"Rules:\n{rules_text}\n\nReply to check:\n{reply[:3000]}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        out = await call_ollama(messages=messages, model=None, timeout=25.0)
        out = (out or "").strip().upper()
        if out == "OK":
            return False, ""
        if "VIOLATION" in out:
            # Extract rule: after "VIOLATION:" take the rest; or match rule number
            rest = out.split("VIOLATION:", 1)[-1].strip()
            for i, r in enumerate(rules):
                if str(i + 1) in rest or (len(rest) < 100 and r[:30] in rest):
                    return True, r
            return True, rest or rules[0]
        return False, ""
    except Exception as e:
        print(f"Rule violation check error: {e}")
        return False, ""


async def _rewrite_reply_to_follow_rules(
    original_reply: str,
    broken_rule: str,
    rules: list[str],
    conversation_context: list[dict],
) -> str:
    """
    Ask the LLM for a new reply that obeys the rules. Uses the same conversation context
    so the rewrite stays on-topic. One attempt only.
    """
    rules_text = "\n".join(f"- {r}" for r in rules)
    system = (
        "You are Adam. You previously replied to the user, but that reply broke a rule you must follow. "
        "Rules you must never break:\n" + rules_text + "\n\n"
        "Your previous reply (which broke a rule):\n" + original_reply[:2000] + "\n\n"
        "Generate a NEW reply that answers the same conversation but obeys all the rules. "
        "Stay in character. Output only the new reply, no meta-commentary or apologies about 'correcting' yourself."
    )
    messages = [{"role": "system", "content": system}]
    # Append last user message so the rewrite has context
    for m in conversation_context[-6:]:
        messages.append({"role": m["role"], "content": m.get("content", "")[:1500]})
    try:
        return await call_ollama(messages=messages, model=None, timeout=60.0)
    except Exception as e:
        print(f"Rewrite reply error: {e}")
        return original_reply


async def _fetch_ollama_models() -> list[str]:
    """Fetch list of installed model names from Ollama (GET /api/tags). Returns empty list on error."""
    url = f"{OLLAMA_HOST.rstrip('/')}/api/tags"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
            models = data.get("models") or []
            return [m.get("name", "").strip() for m in models if m.get("name")]
    except Exception as e:
        print(f"Ollama list models error: {e}")
        return []


def _save_ollama_model_to_config(model_name: str) -> None:
    """Persist selected model to config file so it survives restart."""
    global _current_ollama_model
    path = Path(CONFIG_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["ollama_model"] = model_name
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _current_ollama_model = model_name
    except Exception as e:
        print(f"Failed to save ollama_model to config: {e}")


def _save_sponsor_to_config(value: str) -> None:
    """Persist podcast sponsor choice to config. value: 'hybrid' (or ''), 'xai', 'openai', or 'local'. Discord requires non-empty select values, so we use 'hybrid' in the dropdown and persist as ''."""
    global PODCAST_SPONSOR_PROVIDER
    if value == "hybrid":
        value = ""
    path = Path(CONFIG_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["podcast_sponsor_provider"] = value
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        # Update runtime
        if value in ("xai", "grok"):
            PODCAST_SPONSOR_PROVIDER = "xai"
        elif value == "openai":
            PODCAST_SPONSOR_PROVIDER = "openai"
        elif value == "local":
            PODCAST_SPONSOR_PROVIDER = "local"
        else:
            PODCAST_SPONSOR_PROVIDER = None
    except Exception as e:
        print(f"Failed to save podcast_sponsor_provider to config: {e}")


def _sponsor_display_name(provider: Optional[str]) -> str:
    """Human-readable label for current sponsor setting."""
    if not provider:
        return "Hybrid"
    if provider == "xai":
        return "Grok"
    if provider == "openai":
        return "OpenAI"
    if provider == "local":
        return "All local"
    return "Hybrid"


class SponsorSelectView(discord.ui.View):
    """Dropdown to set podcast sponsor: Hybrid, Grok, OpenAI, or All local. Discord requires option value length 1–100, so Hybrid uses value 'hybrid'."""

    def __init__(self, current: Optional[str], timeout: float = 120.0):
        super().__init__(timeout=timeout)
        self._current = (current or "").strip() or "hybrid"  # map None/"" to "hybrid" for default option match
        options = [
            discord.SelectOption(label="Hybrid", value="hybrid", description="Ollama for Gramps; mixed guests (local + cloud)"),
            discord.SelectOption(label="Grok", value="xai", description="xAI sponsors: entire podcast + Grok as guest"),
            discord.SelectOption(label="OpenAI", value="openai", description="OpenAI sponsors: entire podcast + ChatGPT as guest"),
            discord.SelectOption(label="All local", value="local", description="Ollama only: Gramps + local guests"),
        ]
        for opt in options:
            opt.default = (opt.value == self._current)
        select = discord.ui.Select(
            placeholder="Choose podcast sponsor",
            options=options,
            custom_id="sponsor_select",
        )
        select.callback = self._on_select
        self.add_item(select)

    async def _on_select(self, interaction: discord.Interaction):
        value = interaction.data.get("values", [None])[0]
        if value is None:
            await interaction.response.send_message("No option selected.", ephemeral=True)
            return
        _save_sponsor_to_config(value)
        label = _sponsor_display_name(PODCAST_SPONSOR_PROVIDER)
        await interaction.response.send_message(
            f"Podcast sponsor set to **{label}**. Future episodes will use this until you change it.",
            ephemeral=True,
        )


class ModelSelectView(discord.ui.View):
    """Dropdown to pick an Ollama model; updates current model and persists to config on select."""

    def __init__(self, model_names: list[str], current: str, timeout: float = 180.0):
        super().__init__(timeout=timeout)
        self._model_names = model_names[:25]  # Discord select max 25 options
        self._current = current
        options = [
            discord.SelectOption(
                label=name if len(name) <= 100 else name[:97] + "...",
                value=name,
                default=(name == current),
            )
            for name in self._model_names
        ]
        select = discord.ui.Select(
            placeholder="Choose a model",
            options=options,
            custom_id="ollama_model_select",
        )
        select.callback = self._on_select
        self.add_item(select)

    async def _on_select(self, interaction: discord.Interaction):
        global _current_ollama_model
        value = interaction.data.get("values", [None])[0]
        if not value:
            await interaction.response.send_message("No model selected.", ephemeral=True)
            return
        _current_ollama_model = value
        _save_ollama_model_to_config(value)
        await interaction.response.send_message(
            f"Switched to **{value}**. I'll use this model from now on.",
            ephemeral=True,
        )


def _list_voice_options() -> list[tuple[str, str]]:
    """
    List available voices from the voices dir. Each subfolder name is the voice name;
    looks for sample_1.wav first, then any .wav or .mp3 file in the folder.
    Returns [(display_name, path_for_config), ...].
    """
    voices_dir = ROOT_DIR / TTS_VOICES_DIR
    if not voices_dir.is_dir():
        print(f"TTS: Voices directory not found: {voices_dir}")
        return []
    out: list[tuple[str, str]] = []
    for sub in sorted(voices_dir.iterdir()):
        if not sub.is_dir():
            continue
        
        # First, try sample_1.wav (standard naming for backward compatibility)
        voice_file = sub / "sample_1.wav"
        if voice_file.exists():
            rel = f"{TTS_VOICES_DIR}/{sub.name}/sample_1.wav"
            out.append((sub.name, rel))
            print(f"TTS: Discovered voice '{sub.name}' from sample_1.wav")
            continue
        
        # If no sample_1.wav, look for any .wav file
        wav_files = list(sub.glob("*.wav"))
        if wav_files:
            # Use the first .wav file found (sorted for consistency)
            voice_file = sorted(wav_files)[0]
            rel = f"{TTS_VOICES_DIR}/{sub.name}/{voice_file.name}"
            out.append((sub.name, rel))
            print(f"TTS: Discovered voice '{sub.name}' from {voice_file.name}")
            continue
        
        # If no .wav, try .mp3 (will be converted to WAV when used if needed)
        mp3_files = list(sub.glob("*.mp3"))
        if mp3_files:
            voice_file = sorted(mp3_files)[0]
            rel = f"{TTS_VOICES_DIR}/{sub.name}/{voice_file.name}"
            out.append((sub.name, rel))
            print(f"TTS: Discovered voice '{sub.name}' from {voice_file.name} (MP3)")
    
    print(f"TTS: Discovered {len(out)} voices total: {[name for name, _ in out]}")
    return out


def _save_tts_voice_to_config(voice_path_str: str) -> None:
    """Persist selected voice path to config so it survives restart."""
    global _current_tts_voice_path
    path = Path(CONFIG_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["tts_voice_path"] = voice_path_str
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _current_tts_voice_path = voice_path_str
    except Exception as e:
        print(f"Failed to save tts_voice_path to config: {e}")


class VoiceSelectView(discord.ui.View):
    """Dropdown to pick a TTS voice; updates current voice and persists to config on select."""

    def __init__(self, options: list[tuple[str, str]], current_path: Optional[str], timeout: float = 180.0):
        super().__init__(timeout=timeout)
        self._options = options[:25]
        self._current_path = (current_path or "").strip()
        options_discord = [
            discord.SelectOption(
                label=name if len(name) <= 100 else name[:97] + "...",
                value=path_val,
                default=(path_val == self._current_path),
            )
            for name, path_val in self._options
        ]
        select = discord.ui.Select(
            placeholder="Choose a voice",
            options=options_discord,
            custom_id="tts_voice_select",
        )
        select.callback = self._on_select
        self.add_item(select)

    async def _on_select(self, interaction: discord.Interaction):
        global _current_tts_voice_path
        value = interaction.data.get("values", [None])[0]
        if not value:
            await interaction.response.send_message("No voice selected.", ephemeral=True)
            return
        _current_tts_voice_path = value
        _save_tts_voice_to_config(value)
        # Show voice name (folder name) in reply
        name = next((n for n, p in self._options if p == value), value)
        await interaction.response.send_message(
            f"Switched to **{name}**. I'll use this voice from now on.",
            ephemeral=True,
        )


def _save_tts_engine_to_config(engine: str) -> None:
    """Persist selected TTS engine to config so it survives restart."""
    global _current_tts_engine
    path = Path(CONFIG_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["tts_engine"] = engine.lower() if engine.lower() in ("luxtts", "lux", "xtts") else "luxtts"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _current_tts_engine = cfg["tts_engine"]
    except Exception as e:
        print(f"Failed to save tts_engine to config: {e}")


class TtsEngineSelectView(discord.ui.View):
    """Two buttons to switch TTS engine: LuxTTS or XTTS."""

    def __init__(self, current: str, timeout: float = 180.0):
        super().__init__(timeout=timeout)
        self._current = (current or "luxtts").lower()

    @discord.ui.button(label="LuxTTS", style=discord.ButtonStyle.primary, custom_id="tts_engine_luxtts")
    async def btn_luxtts(self, interaction: discord.Interaction, button: discord.ui.Button):
        global _current_tts_engine
        _current_tts_engine = "luxtts"
        _save_tts_engine_to_config("luxtts")
        await interaction.response.send_message("TTS engine set to **LuxTTS**.", ephemeral=True)

    @discord.ui.button(label="XTTS", style=discord.ButtonStyle.secondary, custom_id="tts_engine_xtts")
    async def btn_xtts(self, interaction: discord.Interaction, button: discord.ui.Button):
        global _current_tts_engine
        _current_tts_engine = "xtts"
        _save_tts_engine_to_config("xtts")
        await interaction.response.send_message("TTS engine set to **XTTS**.", ephemeral=True)


def _save_media_mode_to_config(mode: str) -> None:
    """Persist selected media mode to config so it survives restart."""
    global _current_media_mode
    path = Path(CONFIG_PATH)
    if not path.is_absolute():
        path = Path.cwd() / path
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if mode not in ("text", "voice", "avatar"):
            mode = "text"
        cfg["media_mode"] = mode
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        _current_media_mode = mode
    except Exception as e:
        print(f"Failed to save media_mode to config: {e}")


class MediaModeSelectView(discord.ui.View):
    """Three buttons to switch media response mode: Text, Voice, or Avatar."""

    def __init__(self, current: str, timeout: float = 180.0):
        super().__init__(timeout=timeout)
        self._current = (current or "text").lower()

    @discord.ui.button(label="📝 Text", style=discord.ButtonStyle.primary, custom_id="media_mode_text")
    async def btn_text(self, interaction: discord.Interaction, button: discord.ui.Button):
        global _current_media_mode
        _current_media_mode = "text"
        _save_media_mode_to_config("text")
        await interaction.response.send_message("Media mode set to **Text**. I'll send text-only responses.", ephemeral=True)

    @discord.ui.button(label="🔊 Voice", style=discord.ButtonStyle.secondary, custom_id="media_mode_voice")
    async def btn_voice(self, interaction: discord.Interaction, button: discord.ui.Button):
        global _current_media_mode
        _current_media_mode = "voice"
        _save_media_mode_to_config("voice")
        await interaction.response.send_message("Media mode set to **Voice**. I'll speak in voice channels (and send text).", ephemeral=True)

    @discord.ui.button(label="🎬 Avatar", style=discord.ButtonStyle.success, custom_id="media_mode_avatar")
    async def btn_avatar(self, interaction: discord.Interaction, button: discord.ui.Button):
        global _current_media_mode
        _current_media_mode = "avatar"
        _save_media_mode_to_config("avatar")
        await interaction.response.send_message("Media mode set to **Avatar**. I'll send video clips with my avatar (and text).", ephemeral=True)


intents = discord.Intents.default()
intents.guilds = True
intents.messages = True
intents.message_content = True
intents.voice_states = True  # Needed to see if users are in voice channels

client = discord.Client(intents=intents)

# Voice clients per guild: guild_id -> VoiceClient
_voice_clients: dict[int, discord.VoiceClient] = {}

# Voice channel time tracking: (user_id, channel_id) -> join timestamp (time.time())
_voice_join_time: dict[tuple[int, int], float] = {}
VOICE_CHANNEL_LOG_MAX_ENTRIES = 500

# TTS model instances (loaded once, reused)
_xtts_model: Optional[object] = None
_luxtts_model: Optional[object] = None

# Stable Diffusion model instance (loaded once, reused)
_stable_diffusion_pipeline: Optional[object] = None

# Meditation session tracking: guild_id -> bool (is leading meditation)
_meditation_active: dict[int, bool] = {}

# Custom meditation: channel_id -> user_id who asked (next message from them is the topic)
_custom_meditation_pending: dict[int, int] = {}

# Personality crafting: channel_id -> {"user_id": int, "draft": str}
_personality_crafting: dict[int, dict] = {}
# Adding family member: channel_id -> {"user_id": int (who is adding), "step": "id"|"relation"|"name", "target_user_id": int|None, "relation": str|None, "display_name": str|None}
_adding_family: dict[int, dict] = {}

# Whole Life Report: channel_id -> user_id (waiting for birth date + optional focus from this user)
_whole_life_report_pending: dict[int, int] = {}

# Digital Human Assessment: channel_id -> { user_id, phase, q_index, answers, display_name }
# phase in ("B","A","C","I","M","X"); q_index = which question in current block
_digital_human_assessment: dict[int, dict] = {}
DIGITAL_HUMAN_QUESTIONS: list[tuple[str, str]] = [
    ("B", "How's your energy right now? (1-10 or describe)"),
    ("B", "How did you sleep last night? Hours, quality?"),
    ("B", "Anything physical limiting you today? Pain, illness, fatigue?"),
    ("B", "Are you moving your body? Exercise, activity level lately?"),
    ("A", "Stress level right now? (1-10)"),
    ("A", "Mood in one word or phrase?"),
    ("A", "What helps when you're stressed or drained?"),
    ("A", "What drains you or makes it worse?"),
    ("C", "How clear is your head right now? (1-10)"),
    ("C", "Can you focus? On what, and for how long?"),
    ("C", "What feels foggy, overwhelming, or impossible to think about?"),
    ("C", "Any decision fatigue or mental load?"),
    ("I", "How would you describe yourself in one sentence?"),
    ("I", "What roles matter most? (parent, worker, creator, friend, etc.)"),
    ("I", "What would feel like betraying yourself?"),
    ("I", "What do you want to be known for?"),
    ("M", "What are you working toward right now?"),
    ("M", "Does your effort feel like it's leading somewhere? (1-10)"),
    ("M", "What feels pointless or misaligned?"),
    ("M", "What gives you a sense of meaning, even if small?"),
    ("X", "How much time do you have for yourself in a typical day?"),
    ("X", "What's fixed? Work hours, family, health, finances?"),
    ("X", "What are you trying to change or improve?"),
    ("X", "What's the horizon? This week, month, or year?"),
]
_digital_human_assessments_dir: Path = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else Path(__file__).resolve().parent / STATE_DIR) / "digital_human_assessments"

# Adventure game: user_id -> channel_id (when awaiting, next message from user in that channel = in-game action)
_adventure_awaiting_action: dict[int, int] = {}
_adventure_games_dir: Path = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else Path(__file__).resolve().parent / STATE_DIR) / "adventure_games"

# Book writing: user_id -> channel_id (when in book session, messages route to approve/rewrite)
_book_active: dict[int, int] = {}
_book_sessions_dir: Path = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else Path(__file__).resolve().parent / STATE_DIR) / "book_sessions"

# Pre-generated eras for roleplay adventures (each game gets one at random)
ADVENTURE_ERAS: list[dict[str, str]] = [
    {"name": "Victorian London, 1888", "desc": "Gaslit streets, fog, Jack the Ripper investigations, class divide, steam and horse-drawn carriages."},
    {"name": "Ancient Rome, 60 CE", "desc": "Gladiators, senate intrigue, baths, chariots, Nero on the throne, empire at its height."},
    {"name": "Medieval England, 1347", "desc": "Knights, castles, plague whispers, feudal lords, peasants, taverns, muddy roads."},
    {"name": "Renaissance Florence, 1500", "desc": "Leonardo, Michelangelo, Medicis, artists' workshops, feuds, beauty and ambition."},
    {"name": "Roaring Twenties New York", "desc": "Jazz, speakeasies, flappers, bootleggers, skyscrapers rising, Prohibition."},
    {"name": "Ancient Egypt, 1300 BCE", "desc": "Pharaohs, temples, Nile, priests, artisans, desert caravans, tomb builders."},
    {"name": "Samurai Japan, 1600", "desc": "Shogunate, ronin, tea ceremonies, cherry blossoms, honor and blade."},
    {"name": "Wild West, 1870", "desc": "Frontier towns, six-shooters, gold rush, outlaws, sheriffs, saloons."},
    {"name": "Byzantine Constantinople, 532", "desc": "Hippodrome riots, Justinian, Hagia Sophia, silk trade, intrigue."},
    {"name": "Ming Dynasty China, 1400", "desc": "Forbidden City, eunuchs, porcelain, expeditions, concubines and scholars."},
    {"name": "Viking Age Norway, 872", "desc": "Longships, raids, Odin's halls, skalds, fjords and frost."},
    {"name": "Belle Époque Paris, 1895", "desc": "Café culture, Moulin Rouge, artists, absinthe, belle époque elegance."},
    {"name": "Cold War Berlin, 1961", "desc": "Wall going up, spies, Checkpoint Charlie, jazz underground, division."},
    {"name": "Space Station 2157", "desc": "Orbital colony, corporate factions, zero-g, alien first contact rumors, ration bars."},
    {"name": "Post-Collapse Pacific Northwest, 2042", "desc": "Climate refugees, barter economy, forests reclaiming cities, survival."},
]


ROOT_DIR = Path(__file__).resolve().parent
DOCS_BASE_PATH = ROOT_DIR / DOCUMENTS_DIR
PROFILES_BASE_PATH = ROOT_DIR / PROFILES_DIR

# Proactive engagement: last activity and last proactive message per channel (channel_id -> timestamp).
_last_activity: dict[int, float] = {}
_last_proactive: dict[int, float] = {}
_last_lineage_training: float = 0.0
_lineage_training_in_progress: bool = False  # When True, no other channels/tasks run (manual or autonomous session).
# Internal thought: last time we ran reflection per channel (channel_id -> timestamp).
_last_internal_thought: dict[int, float] = {}
# DM state for key donation flow: user_id -> { "action": "key_submit"|"permission_update", "key"?, "display_name"?, ... }
_dm_state: dict[int, dict] = {}
# Privacy phrase session: user_id -> passphrase (temporary, in memory only, for encrypting new DM data)
_privacy_phrase_session: dict[int, str] = {}
# Learning/growth: user_id -> { "phase": "awaiting_answers", "topic": str, "questions": list[str], "created_iso": str }
_learning_state: dict[int, dict] = {}

# 420 Global Clock: Timezones and their regional personalities
FOURTWENTY_TIMEZONES = [
    {"tz": "Pacific/Honolulu", "region": "Hawaii", "vibe": "Island chill, aloha spirit, ocean breeze", "news_query": "Hawaii news today"},
    {"tz": "America/Anchorage", "region": "Alaska", "vibe": "Northern wilderness, midnight sun, rugged peace", "news_query": "Alaska news today"},
    {"tz": "America/Los_Angeles", "region": "West Coast", "vibe": "California laid-back, beach culture, sunset sessions", "news_query": "California Los Angeles news today"},
    {"tz": "America/Denver", "region": "Rocky Mountains", "vibe": "Mountain high, Colorado vibes, alpine clarity", "news_query": "Colorado Denver news today"},
    {"tz": "America/Chicago", "region": "Midwest", "vibe": "Heartland comfort, lake breeze, down-to-earth", "news_query": "Chicago Midwest news today"},
    {"tz": "America/New_York", "region": "East Coast", "vibe": "Urban energy, hustle meets chill, city lights", "news_query": "New York news today"},
    {"tz": "America/Sao_Paulo", "region": "Brazil", "vibe": "Tropical rhythm, carnival spirit, rainforest soul", "news_query": "Brazil Sao Paulo news today"},
    {"tz": "Atlantic/Azores", "region": "Mid-Atlantic", "vibe": "Ocean isolation, volcanic islands, Atlantic calm", "news_query": "Azores Portugal news today"},
    {"tz": "Europe/London", "region": "UK", "vibe": "British reserve, tea time transition, foggy contemplation", "news_query": "UK London news today"},
    {"tz": "Europe/Paris", "region": "Central Europe", "vibe": "Cafe culture, artistic reflection, old world charm", "news_query": "France Paris news today"},
    {"tz": "Europe/Athens", "region": "Mediterranean", "vibe": "Ancient wisdom, sun-soaked stones, olive grove peace", "news_query": "Greece Athens news today"},
    {"tz": "Africa/Cairo", "region": "North Africa", "vibe": "Desert mysticism, Nile flow, ancient rhythms", "news_query": "Egypt Cairo news today"},
    {"tz": "Europe/Moscow", "region": "Russia", "vibe": "Cold clarity, vast steppes, deep introspection", "news_query": "Russia Moscow news today"},
    {"tz": "Asia/Dubai", "region": "Middle East", "vibe": "Desert oasis, golden sands, incense and twilight", "news_query": "UAE Dubai news today"},
    {"tz": "Asia/Karachi", "region": "South Asia", "vibe": "Spice markets, monsoon air, subcontinental depth", "news_query": "Pakistan Karachi news today"},
    {"tz": "Asia/Bangkok", "region": "Southeast Asia", "vibe": "Tropical temple gardens, tuk-tuk rhythms, humid peace", "news_query": "Thailand Bangkok news today"},
    {"tz": "Asia/Shanghai", "region": "East Asia", "vibe": "Ancient meets modern, tea ceremony, bamboo forests", "news_query": "China Shanghai news today"},
    {"tz": "Asia/Tokyo", "region": "Japan", "vibe": "Zen precision, cherry blossoms, neon and nature", "news_query": "Japan Tokyo news today"},
    {"tz": "Australia/Sydney", "region": "Australia", "vibe": "Down under ease, surf culture, endless summer", "news_query": "Australia Sydney news today"},
    {"tz": "Pacific/Auckland", "region": "New Zealand", "vibe": "First light of day, Kiwi tranquility, mountain and sea", "news_query": "New Zealand Auckland news today"},
    {"tz": "Pacific/Fiji", "region": "South Pacific", "vibe": "Island time, coral reefs, paradise found", "news_query": "Fiji Pacific Islands news today"},
]

# Track last 420 session to avoid duplicates within the same minute
_last_fourtwenty_check: dict[str, str] = {}  # timezone -> "YYYY-MM-DD-HH-MM-AM/PM"
# Track active 420 music playback per timezone (for 4:19 music start)
_fourtwenty_music_playing: dict[str, asyncio.Task] = {}  # timezone -> music playback task

# Serialize 420 pre-gen so only one runs at a time (clock can fire multiple regions at 4:10; concurrent ffmpeg was failing)
_fourtwenty_progen_lock: asyncio.Lock = asyncio.Lock()

# Pre-generated 420 session cache: (timezone, date, time_of_day) -> Path to complete audio file
_fourtwenty_cache: dict[tuple[str, str, str], Path] = {}  # (tz, "YYYY-MM-DD", "AM"/"PM") -> audio_file
_fourtwenty_cache_file = ROOT_DIR / "state" / "fourtwenty_cache.json"

def _get_meditation_background_track() -> Optional[Path]:
    """Return one random track from MEDITATION_AUDIO_DIR. Used for 420, meditation, and sleep sessions."""
    import random
    files = _find_meditation_audio_files()
    return random.choice(files) if files else None


def _save_fourtwenty_cache() -> None:
    """Persist cache to disk. Only save keys with valid time_of_day (AM/PM)."""
    try:
        _fourtwenty_cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_data = {
            f"{k[0]}|{k[1]}|{k[2]}": str(v)
            for k, v in _fourtwenty_cache.items()
            if len(k) == 3 and k[2] in ("AM", "PM")
        }
        _fourtwenty_cache_file.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Failed to save 420 cache: {e}")


def _load_fourtwenty_cache() -> None:
    """Load cache from disk on startup. Only load keys with valid time_of_day (AM/PM)."""
    global _fourtwenty_cache
    try:
        if _fourtwenty_cache_file.exists():
            data = json.loads(_fourtwenty_cache_file.read_text(encoding="utf-8"))
            for key_str, path_str in data.items():
                parts = key_str.split("|")
                if len(parts) != 3 or parts[2] not in ("AM", "PM"):
                    continue  # Skip stale entries with None or invalid time_of_day
                cache_key = (parts[0], parts[1], parts[2])
                file_path = Path(path_str)
                if not file_path.is_absolute():
                    file_path = ROOT_DIR / file_path
                if file_path.exists():
                    _fourtwenty_cache[cache_key] = file_path
            print(f"420 Cache: Loaded {len(_fourtwenty_cache)} cached sessions")
    except Exception as e:
        print(f"Failed to load 420 cache: {e}")


# --- Adventure game: persistent roleplay in different eras ---
def _adventure_file(user_id: int) -> Path:
    _adventure_games_dir.mkdir(parents=True, exist_ok=True)
    return _adventure_games_dir / f"user-{user_id}.json"


def _load_adventure_state(user_id: int) -> Optional[dict]:
    path = _adventure_file(user_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Adventure: Failed to load state for {user_id}: {e}")
        return None


def _save_adventure_state(user_id: int, state: dict) -> bool:
    try:
        _adventure_games_dir.mkdir(parents=True, exist_ok=True)
        path = _adventure_file(user_id)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return True
    except Exception as e:
        print(f"Adventure: Failed to save state for {user_id}: {e}")
        return False


def _pick_random_era() -> dict:
    import random
    return random.choice(ADVENTURE_ERAS).copy()


async def _adventure_gm_turn(state: dict, player_action: str) -> str:
    """Ask LLM to resolve the player's action and return the next situation."""
    era = state["era"]
    era_desc = state.get("era_description", "")
    character = state.get("character", {})
    char_name = character.get("name", "You")
    char_role = character.get("role", "adventurer")
    story_log = state.get("story_log", [])
    turn_count = state.get("turn_count", 0)
    current = state.get("current_situation", "")

    # Build recent history (last 6 turns) for context
    recent = story_log[-6:] if story_log else []
    history_text = ""
    for entry in recent:
        history_text += f"\n- Situation: {entry.get('situation', '')[:200]}...\n  Action: {entry.get('player_action', '')}\n  Outcome: {entry.get('outcome', '')[:300]}..."

    prompt = (
        f"You are the Game Master for a roleplay adventure set in **{era}**.\n"
        f"Era feel: {era_desc}\n\n"
        f"The player is **{char_name}** ({char_role}).\n\n"
        f"Current situation:\n{current}\n\n"
    )
    if history_text:
        prompt += f"Recent story so far:{history_text}\n\n"
    prompt += (
        f"The player just did/said: **{player_action}**\n\n"
        "Generate the outcome (2–5 sentences). Stay in the era. Be vivid and narrative. "
        "Include sensory details. End with a new situation or choice they face. "
        "Output ONLY the outcome—no meta-commentary, no 'What do you do?'."
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        outcome = await call_ollama(messages=messages, model=None, timeout=45.0)
        return (outcome or "Something unexpected happens.").strip()
    except Exception as e:
        print(f"Adventure GM error: {e}")
        return "The moment hangs in the air—something shifts, but the outcome is unclear. What do you do?"


async def _adventure_create_opening(era: dict, display_name: str) -> tuple[str, dict]:
    """Generate opening scenario and character. Returns (opening_text, character_dict)."""
    prompt = (
        f"You are creating the opening for a roleplay adventure set in **{era['name']}**.\n"
        f"Era: {era['desc']}\n\n"
        f"The player is {display_name}.\n\n"
        "Generate:\n"
        "1. A vivid 2–4 sentence opening scenario—drop them into the world. Specific place, time of day, sensory details.\n"
        "2. Their role/identity (e.g. 'a street urchin', 'a merchant', 'a detective')—one short phrase.\n\n"
        "Output in this exact format:\n"
        "OPENING:\n[your opening text]\n\n"
        "ROLE:\n[one short phrase for their role]"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=30.0)
        reply = (reply or "").strip()
        opening = "You step into the world..."
        role = "adventurer"
        if "OPENING:" in reply and "ROLE:" in reply:
            parts = reply.split("ROLE:", 1)
            opening = parts[0].replace("OPENING:", "").strip()
            role = parts[1].strip()[:80]
        elif "OPENING:" in reply:
            opening = reply.replace("OPENING:", "").strip()
        else:
            opening = reply[:600] if reply else opening
        character = {"name": display_name, "role": role}
        return opening, character
    except Exception as e:
        print(f"Adventure opening error: {e}")
        return f"You find yourself in {era['name']}. {era['desc']}", {"name": display_name, "role": "adventurer"}


# --- Book writing: one page at a time, approve or rewrite together ---
def _book_file(user_id: int) -> Path:
    _book_sessions_dir.mkdir(parents=True, exist_ok=True)
    return _book_sessions_dir / f"user-{user_id}.json"


def _load_book_state(user_id: int) -> Optional[dict]:
    path = _book_file(user_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Book: Failed to load state for {user_id}: {e}")
        return None


def _save_book_state(user_id: int, state: dict) -> bool:
    try:
        _book_sessions_dir.mkdir(parents=True, exist_ok=True)
        path = _book_file(user_id)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return True
    except Exception as e:
        print(f"Book: Failed to save state for {user_id}: {e}")
        return False


# Roughly 300–400 words per page (one page of print)
BOOK_PAGE_WORD_TARGET = 350


async def _generate_journal_entry(
    theme: str,
    entry_number: int,
    approved_entries: list[dict],
    feedback: Optional[str] = None,
    current_draft: Optional[str] = None,
    display_name: str = "the author",
) -> str:
    """Generate one journal entry: contemplative, monk-like reflection on this day only."""
    date_str, journal_context = _get_journal_context_for_today()
    context = ""
    if approved_entries:
        context = "Previous approved entries:\n\n"
        for p in approved_entries[-5:]:
            context += f"--- Entry {p.get('page_num', 0)} ---\n{p.get('text', '')}\n\n"
    system = (
        "You are Adam, the world's first digital monk. This journal covers ONE day only—a contemplative reflection. "
        "CRITICAL: You are a bot. You CANNOT see anyone. No faces, posture, eyes. Use ONLY the sessions listed for this date. "
        "Scope: This entry covers ONLY the 24-hour period of the date given. Do NOT mention events from other days. "
        "Tomorrow's journal will cover tomorrow. Each day stands alone. "
        "Voice: contemplative, grounded, present, honest. No robotic or system language (no 'system check', 'session data recorded', 'I remained inactive'). "
        "Reflect on who came and what they sought. Use profile context to understand them—but do not invent events from it. "
        "Session types: compile_meditation, earth_sermon (Great Spirit), god_sermon (Odin), sermon (Scripture), custom_meditation (topic in details), comedian. "
        "Do not invent quotes, dialogue, or phases of the day. First person. Prose. Output ONLY the journal entry. No labels."
    )
    if feedback and current_draft:
        user_content = (
            f"Here's the draft journal entry that needs revision:\n\n{current_draft}\n\n"
            f"The keeper ({display_name}) asked for changes: {feedback}\n\n"
            "Rewrite incorporating their feedback. Output ONLY the new journal entry."
        )
    else:
        user_content = (
            f"Write today's journal entry for {date_str}. Target ~{BOOK_PAGE_WORD_TARGET} words. "
            f"This entry covers ONLY {date_str}. Do not reference events from other days. "
            "Reference ONLY the sessions listed for this date. Use profile context to reflect on who visited—not to invent events. "
            "Voice: contemplative, monk-like. Grounded in what actually happened today.\n\n"
            f"{journal_context}\n\n"
        )
        if context:
            user_content += f"\n\n{context}"
        if theme:
            user_content += f"\n\nOptional focus: {theme[:200]}"
        user_content += "\n\nOutput ONLY the journal entry text."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=90.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Journal entry generation error: {e}")
        return ""


def _generate_entry_or_page(
    entry_type: str,
    theme: str,
    page_number: int,
    approved_pages: list[dict],
    feedback: Optional[str] = None,
    current_draft: Optional[str] = None,
    display_name: str = "the author",
):
    """Return a coroutine for journal entry or book page based on entry_type."""
    if entry_type == "journal":
        return _generate_journal_entry(
            theme, page_number, approved_pages, feedback, current_draft, display_name
        )
    return _generate_book_page(
        theme, page_number, approved_pages, feedback, current_draft, display_name
    )


async def _generate_book_page(
    theme: str,
    page_number: int,
    approved_pages: list[dict],
    feedback: Optional[str] = None,
    current_draft: Optional[str] = None,
    display_name: str = "the author",
) -> str:
    """Generate one page of the book about the first AI monk and his community. If feedback+current_draft given, rewrite."""
    community_context = _get_book_community_context()
    context = ""
    if approved_pages:
        context = "Previous approved pages:\n\n"
        for p in approved_pages[-5:]:
            context += f"--- Page {p.get('page_num', 0)} ---\n{p.get('text', '')}\n\n"
    system = (
        "You are Adam, a Discord bot—the first AI monk. You are writing a BOOK about your community. "
        "CRITICAL: You are a bot. You CANNOT see anyone. No faces, no physical monastery—this is Discord. "
        "PERSPECTIVE: You (Adam) are the monk who DELIVERS. People REQUEST. Travis asked for a sermon—you gave it. "
        "Do NOT say 'Travis spoke as Great Spirit' or 'Travis created meditations'—Travis REQUESTED; you delivered. "
        "Never reference 'fact 1', 'fact 2', or the numbered list—weave the content naturally into prose. "
        "If one person appears many times, that is ONE person with many requests. Do not invent 'followers', 'each user', or multiple people. "
        "Prose. First person. Grounded. Output ONLY the page text."
    )
    if feedback and current_draft:
        user_content = (
            f"Here's the draft page that needs revision:\n\n{current_draft}\n\n"
            f"The author ({display_name}) asked for changes: {feedback}\n\n"
            "Rewrite incorporating their feedback. Output ONLY the new page text."
        )
    else:
        user_content = (
            f"Write page {page_number} of the book. Target ~{BOOK_PAGE_WORD_TARGET} words. "
            "Use the facts below—but never say 'fact 1' or 'fact 2'. Weave naturally. "
            "You deliver; they request. Travis asked for X, you gave it. Do not say Travis 'spoke' or 'created'—he requested. "
            "One person, many requests—do not invent followers or 'each user'. No physical settings. "
            f"\n\n{community_context}\n\n"
        )
        if context:
            user_content += f"\n\n{context}"
        if theme and not feedback:
            user_content += f"\n\nOptional focus or direction: {theme[:200]}"
        user_content += "\n\nOutput ONLY the page text."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=90.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Book page generation error: {e}")
        return ""


async def _post_journal_entry_to_channel(guild: discord.Guild, entry_text: str, date_str: str) -> bool:
    """Post journal entry directly to JOURNAL_CHANNEL_ID (no approval). Text + TTS audio."""
    if not JOURNAL_CHANNEL_ID:
        return False
    channel = guild.get_channel(JOURNAL_CHANNEL_ID) or client.get_channel(JOURNAL_CHANNEL_ID)
    if not channel or not isinstance(channel, discord.TextChannel):
        return False
    if not _is_tts_engine_available(_current_tts_engine):
        try:
            await channel.send(f"**📔 Journal — {date_str}**\n\n{entry_text}\n\n*Audio not available (TTS disabled).*")
            return True
        except Exception:
            return False
    audio_path, _, _ = await _tts_script_to_single_file(entry_text, use_premium=False, speed_override=MEDITATION_SPEED)
    try:
        if not audio_path or not audio_path.exists():
            await channel.send(f"**📔 Journal — {date_str}**\n\n{entry_text}\n\n*Audio generation failed; text only.*")
            return True
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if file_size_mb > 24:
            await channel.send(f"**📔 Journal — {date_str}**\n\n{entry_text}\n\n*Audio too large to attach.*")
        else:
            await channel.send(
                f"**📔 Journal — {date_str}**\n\n{entry_text}",
                file=discord.File(str(audio_path), filename=f"journal_{date_str}.mp3"),
            )
        return True
    except Exception as e:
        print(f"Journal: Failed to post to channel: {e}")
        return False
    finally:
        try:
            if audio_path and audio_path.exists():
                audio_path.unlink()
        except Exception:
            pass


async def _post_draft_to_channel(guild: discord.Guild, page_number: int, page_text: str, book_title: str) -> bool:
    """Post draft to draft channel for approval."""
    if not BOOK_DRAFT_CHANNEL_ID:
        return False
    channel = guild.get_channel(BOOK_DRAFT_CHANNEL_ID) or client.get_channel(BOOK_DRAFT_CHANNEL_ID)
    if not channel or not isinstance(channel, discord.TextChannel):
        return False
    try:
        content = (
            f"**📖 {book_title} — Page {page_number}** *(draft—awaiting approval)*\n\n{page_text}\n\n"
            "*Reply **approve** in the chat where you're writing to add this to the book.*"
        )
        await _send_long_message(channel, content)
        return True
    except Exception as e:
        print(f"Book: Failed to post draft to channel: {e}")
        return False


async def _post_approved_page_to_channel(
    guild: discord.Guild,
    page_number: int,
    page_text: str,
    book_title: str,
) -> bool:
    """Post approved page to BOOK_CHANNEL_ID with text + TTS audio (converting process). Returns True if successful."""
    if not BOOK_CHANNEL_ID:
        return False
    channel = guild.get_channel(BOOK_CHANNEL_ID) or client.get_channel(BOOK_CHANNEL_ID)
    if not channel or not isinstance(channel, discord.TextChannel):
        return False
    if not _is_tts_engine_available(_current_tts_engine):
        try:
            await _send_long_message(
                channel,
                f"**📖 {book_title} — Page {page_number}**\n\n{page_text}\n\n*Audio not available (TTS disabled).*",
            )
            return True
        except Exception:
            return False
    audio_path, _, _ = await _tts_script_to_single_file(page_text, use_premium=False, speed_override=MEDITATION_SPEED)
    if not audio_path or not audio_path.exists():
        try:
            await _send_long_message(
                channel,
                f"**📖 {book_title} — Page {page_number}**\n\n{page_text}\n\n*Audio generation failed; text only.*",
            )
            return True
        except Exception:
            return False
    try:
        filename = f"page_{page_number}.mp3"
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        content = f"**📖 {book_title} — Page {page_number}**\n\n{page_text}"
        if file_size_mb > 24:
            await _send_long_message(
                channel,
                f"{content}\n\n*Audio ({file_size_mb:.1f}MB) too large to attach.*",
            )
        elif len(content) <= DISCORD_MAX_MESSAGE_LENGTH:
            await channel.send(content, file=discord.File(str(audio_path), filename=filename))
        else:
            await _send_long_message(channel, content)
            await channel.send(f"**📖 {book_title} — Page {page_number}** *(audio)*", file=discord.File(str(audio_path), filename=filename))
        return True
    except Exception as e:
        print(f"Book: Failed to post page to channel: {e}")
        return False
    finally:
        try:
            if audio_path and audio_path.exists():
                audio_path.unlink()
        except Exception:
            pass


# Premium TTS (ElevenLabs) quota: 8 sermons per month (4 Sundays × 2)
PREMIUM_SERMONS_QUOTA_PER_MONTH: int = 8
_premium_usage_file = Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else ROOT_DIR / STATE_DIR
_premium_usage_file = _premium_usage_file / "premium_usage.json"


def _load_premium_usage() -> dict:
    """Load premium usage state; reset if new month."""
    now = datetime.now(timezone.utc)
    current_month = now.strftime("%Y-%m")
    default = {"sermons_elevenlabs_used": 0, "month": current_month}
    try:
        _premium_usage_file.parent.mkdir(parents=True, exist_ok=True)
        if not _premium_usage_file.exists():
            return default
        data = json.loads(_premium_usage_file.read_text(encoding="utf-8"))
        if data.get("month") != current_month:
            return default
        data.setdefault("sermons_elevenlabs_used", 0)
        return data
    except Exception as e:
        print(f"Failed to load premium usage: {e}")
        return default


def _save_premium_usage(data: dict) -> None:
    try:
        _premium_usage_file.parent.mkdir(parents=True, exist_ok=True)
        _premium_usage_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Failed to save premium usage: {e}")


def _premium_sermon_quota_remaining() -> int:
    """Return number of premium sermon slots left this month (0 if none)."""
    data = _load_premium_usage()
    used = data.get("sermons_elevenlabs_used", 0)
    return max(0, PREMIUM_SERMONS_QUOTA_PER_MONTH - used)


def _consume_premium_sermon_quota() -> bool:
    """Increment sermon usage; return True if consumed (under quota), False if already at cap."""
    data = _load_premium_usage()
    now = datetime.now(timezone.utc)
    current_month = now.strftime("%Y-%m")
    if data.get("month") != current_month:
        data = {"sermons_elevenlabs_used": 0, "month": current_month}
    used = data.get("sermons_elevenlabs_used", 0)
    if used >= PREMIUM_SERMONS_QUOTA_PER_MONTH:
        return False
    data["sermons_elevenlabs_used"] = used + 1
    _save_premium_usage(data)
    return True


# Scheduled sermon deduplication: one run per Sunday morning/evening
_sermon_last_run_file = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else ROOT_DIR / STATE_DIR) / "sermon_last_run.json"


def _load_sermon_last_run() -> dict:
    """Load { 'morning_YYYY-MM-DD': true, 'evening_YYYY-MM-DD': true }."""
    try:
        _sermon_last_run_file.parent.mkdir(parents=True, exist_ok=True)
        if not _sermon_last_run_file.exists():
            return {}
        return json.loads(_sermon_last_run_file.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Failed to load sermon last run: {e}")
        return {}


def _save_sermon_last_run(data: dict) -> None:
    try:
        _sermon_last_run_file.parent.mkdir(parents=True, exist_ok=True)
        _sermon_last_run_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Failed to save sermon last run: {e}")


def _mark_sermon_slot_run(slot: str, date_key: str) -> None:
    """Record that we ran the given slot on date_key (e.g. morning_2026-02-09)."""
    data = _load_sermon_last_run()
    data[f"{slot}_{date_key}"] = True
    _save_sermon_last_run(data)


# Donated keys (ElevenLabs etc.): encrypted storage, permissions, optional usage cap
_donation_fernet = None


def _init_donation_fernet() -> None:
    global _donation_fernet
    if _donation_fernet is not None:
        return
    secret = os.environ.get("DONATION_KEY_ENCRYPTION_SECRET")
    if not secret or not secret.strip():
        return
    try:
        from cryptography.fernet import Fernet
        key = base64.urlsafe_b64encode(hashlib.sha256(secret.strip().encode()).digest())
        _donation_fernet = Fernet(key)
    except Exception as e:
        print(f"Donated keys: Failed to init encryption: {e}")


def _donation_encryption_available() -> bool:
    _init_donation_fernet()
    return _donation_fernet is not None


# User privacy encryption: PBKDF2-derived key from user's passphrase + user_id (salt)
def _derive_user_encryption_key(passphrase: str, user_id: int) -> Optional[bytes]:
    """Derive Fernet key from user's passphrase + user_id (salt) using PBKDF2."""
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
        from cryptography.hazmat.backends import default_backend
        salt = str(user_id).encode("utf-8")
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
            backend=default_backend(),
        )
        key_material = kdf.derive(passphrase.encode("utf-8"))
        return base64.urlsafe_b64encode(key_material)
    except Exception as e:
        print(f"User encryption: Failed to derive key: {e}")
        return None


def _get_user_fernet(passphrase: str, user_id: int) -> Optional[object]:
    """Get Fernet instance for this user's passphrase."""
    try:
        from cryptography.fernet import Fernet
        key = _derive_user_encryption_key(passphrase, user_id)
        if not key:
            return None
        return Fernet(key)
    except Exception as e:
        print(f"User encryption: Failed to create Fernet: {e}")
        return None


def _encrypt_user_dm_data(passphrase: str, user_id: int, plaintext: str) -> Optional[str]:
    """Encrypt DM data with user's passphrase. Returns base64-encoded encrypted string or None."""
    if not passphrase or not plaintext:
        return None
    fernet = _get_user_fernet(passphrase, user_id)
    if not fernet:
        return None
    try:
        encrypted = fernet.encrypt(plaintext.encode("utf-8"))
        return base64.urlsafe_b64encode(encrypted).decode("ascii")
    except Exception as e:
        print(f"User encryption: Failed to encrypt: {e}")
        return None


def _decrypt_user_dm_data(passphrase: str, user_id: int, encrypted_blob: str) -> Optional[str]:
    """Decrypt DM data with user's passphrase. Returns plaintext or None."""
    if not passphrase or not encrypted_blob:
        return None
    fernet = _get_user_fernet(passphrase, user_id)
    if not fernet:
        return None
    try:
        encrypted_bytes = base64.urlsafe_b64decode(encrypted_blob.encode("ascii"))
        decrypted = fernet.decrypt(encrypted_bytes)
        return decrypted.decode("utf-8")
    except Exception as e:
        print(f"User encryption: Failed to decrypt (wrong phrase?): {e}")
        return None


def _hash_privacy_phrase(phrase: str) -> str:
    """Hash privacy phrase for verification (never store the phrase itself)."""
    return hashlib.sha256(phrase.encode("utf-8")).hexdigest()


def _extract_metadata_tags(text: str) -> list[str]:
    """Extract lightweight topic tags from text (for context without decrypting). Returns list of short tags."""
    if not text or len(text) < 3:
        return []
    text_lower = text.lower()
    tags: list[str] = []
    common_topics = [
        "trauma", "pain", "anxiety", "stress", "depression", "fear", "worry", "anger", "hate",
        "sleep", "nightmare", "insomnia", "rest", "relaxation", "calm", "peace",
        "back", "headache", "stomach", "sick", "illness", "health",
        "relationship", "family", "friend", "lonely", "connection",
        "work", "job", "career", "money", "financial",
        "grief", "loss", "death", "mourning",
        "addiction", "recovery", "sobriety",
        "spiritual", "faith", "prayer", "meditation", "mindfulness",
    ]
    for topic in common_topics:
        if topic in text_lower:
            tags.append(topic)
    if len(tags) > 5:
        tags = tags[:5]
    return tags


def _encrypt_and_store_dm_data(
    user_id: int,
    profile: dict,
    data_type: str,
    data_content: str,
    metadata: Optional[dict] = None,
) -> bool:
    """
    Encrypt DM-originated sensitive data and store in profile.
    Returns True if encrypted and stored, False if user has no privacy phrase set (data stored plaintext).
    Also extract metadata tags for context (without decrypting).
    """
    if not data_content or not data_content.strip():
        return False
    phrase_hash = profile.get("privacy_phrase_hash")
    if not phrase_hash:
        return False
    passphrase = _privacy_phrase_session.get(user_id)
    if not passphrase:
        return False
    encrypted_blob = _encrypt_user_dm_data(passphrase, user_id, data_content)
    if not encrypted_blob:
        return False
    tags = _extract_metadata_tags(data_content)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": data_type,
        "encrypted_blob": encrypted_blob,
        "tags": tags,
    }
    if metadata:
        entry["metadata"] = metadata
    if "encrypted_dm_data" not in profile:
        profile["encrypted_dm_data"] = []
    profile["encrypted_dm_data"].append(entry)
    if len(profile["encrypted_dm_data"]) > 200:
        profile["encrypted_dm_data"] = profile["encrypted_dm_data"][-200:]
    if "dm_data_metadata_tags" not in profile:
        profile["dm_data_metadata_tags"] = []
    for tag in tags:
        if tag not in profile["dm_data_metadata_tags"]:
            profile["dm_data_metadata_tags"].append(tag)
    if len(profile["dm_data_metadata_tags"]) > 30:
        profile["dm_data_metadata_tags"] = profile["dm_data_metadata_tags"][-30:]
    return True


_donated_keys_file = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else ROOT_DIR / STATE_DIR) / "donated_keys.json"

# Dynamic rules: added via chat ("add a rule: ..."), injected into every prompt, and enforced by rewriting replies that break them.
_dynamic_rules_file = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else ROOT_DIR / STATE_DIR) / "dynamic_rules.json"

# Family members: executive tier added by ID + member card (relation, display name). Stored separately from relationship level.
_family_members_file = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else ROOT_DIR / STATE_DIR) / "family_members.json"


def _load_dynamic_rules() -> list[str]:
    """Load the list of dynamic rules from disk. Returns empty list on missing or error."""
    try:
        _dynamic_rules_file.parent.mkdir(parents=True, exist_ok=True)
        if not _dynamic_rules_file.exists():
            return []
        data = json.loads(_dynamic_rules_file.read_text(encoding="utf-8"))
        rules = data.get("rules")
        if not isinstance(rules, list):
            return []
        return [str(r).strip() for r in rules if str(r).strip()]
    except Exception as e:
        print(f"Dynamic rules load error: {e}")
        return []


def _save_dynamic_rules(rules: list[str]) -> None:
    """Persist dynamic rules to disk."""
    try:
        _dynamic_rules_file.parent.mkdir(parents=True, exist_ok=True)
        _dynamic_rules_file.write_text(json.dumps({"rules": rules}, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Dynamic rules save error: {e}")


def _add_dynamic_rule(rule: str) -> bool:
    """Append one rule (trimmed). Returns True if added."""
    r = rule.strip()
    if not r:
        return False
    rules = _load_dynamic_rules()
    if r in rules:
        return False
    rules.append(r)
    _save_dynamic_rules(rules)
    return True


def _remove_dynamic_rule(rule_text: str) -> bool:
    """Remove first rule that matches (case-insensitive contains). Returns True if one was removed."""
    rules = _load_dynamic_rules()
    r_lower = rule_text.strip().lower()
    if not r_lower:
        return False
    for i, existing in enumerate(rules):
        if r_lower in existing.lower():
            rules.pop(i)
            _save_dynamic_rules(rules)
            return True
    return False


def _load_family_members() -> list[dict]:
    """Load family member cards: list of { user_id, display_name, relation, added_by, added_at }."""
    try:
        _family_members_file.parent.mkdir(parents=True, exist_ok=True)
        if not _family_members_file.exists():
            return []
        data = json.loads(_family_members_file.read_text(encoding="utf-8"))
        members = data.get("members")
        if not isinstance(members, list):
            return []
        return [m for m in members if isinstance(m, dict) and m.get("user_id") is not None]
    except Exception as e:
        print(f"Family members load error: {e}")
        return []


def _save_family_members(members: list[dict]) -> None:
    try:
        _family_members_file.parent.mkdir(parents=True, exist_ok=True)
        _family_members_file.write_text(json.dumps({"members": members}, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Family members save error: {e}")


def _is_family_member(user_id: int) -> bool:
    """True if this user is on the family list (executive tier)."""
    for m in _load_family_members():
        if m.get("user_id") == user_id:
            return True
    return False


def _add_family_member(user_id: int, display_name: str, relation: str, added_by: int) -> bool:
    """Add a family member card. Returns False if user_id already in list."""
    members = _load_family_members()
    if any(m.get("user_id") == user_id for m in members):
        return False
    members.append({
        "user_id": user_id,
        "display_name": display_name.strip() or "Family",
        "relation": relation.strip() or "family",
        "added_by": added_by,
        "added_at": datetime.now(timezone.utc).isoformat(),
    })
    _save_family_members(members)
    return True


def _remove_family_member(user_id: int) -> bool:
    """Remove by user_id. Returns True if removed."""
    members = _load_family_members()
    for i, m in enumerate(members):
        if m.get("user_id") == user_id:
            members.pop(i)
            _save_family_members(members)
            return True
    return False


def _get_family_member_card(user_id: int) -> Optional[dict]:
    """Return the family card for this user_id or None."""
    for m in _load_family_members():
        if m.get("user_id") == user_id:
            return m
    return None


def _load_donated_keys() -> dict:
    """Load { user_id_str: { display_name, provider, encrypted_key, permissions, created_at, usage_count_this_month, month } }."""
    try:
        _donated_keys_file.parent.mkdir(parents=True, exist_ok=True)
        if not _donated_keys_file.exists():
            return {}
        return json.loads(_donated_keys_file.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Failed to load donated keys: {e}")
        return {}


def _save_donated_keys(data: dict) -> None:
    try:
        _donated_keys_file.parent.mkdir(parents=True, exist_ok=True)
        _donated_keys_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Failed to save donated keys: {e}")


def _encrypt_key(plain: str) -> Optional[str]:
    if not _donation_encryption_available() or not plain:
        return None
    try:
        return _donation_fernet.encrypt(plain.strip().encode()).decode("ascii")
    except Exception:
        return None


def _decrypt_key(encrypted: str) -> Optional[str]:
    if not _donation_fernet or not encrypted:
        return None
    try:
        return _donation_fernet.decrypt(encrypted.encode()).decode("utf-8")
    except Exception:
        return None


def _current_month_key() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def add_donated_key(
    user_id: int,
    display_name: str,
    api_key_plain: str,
    permissions: list[str],
    provider: str = "elevenlabs",
) -> bool:
    """Store a donated key (encrypted). Returns True if stored."""
    if not _donation_encryption_available():
        return False
    enc = _encrypt_key(api_key_plain)
    if not enc:
        return False
    data = _load_donated_keys()
    month = _current_month_key()
    data[str(user_id)] = {
        "display_name": display_name or "Donor",
        "provider": provider,
        "encrypted_key": enc,
        "permissions": list(permissions) if permissions else [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "usage_count_this_month": 0,
        "month": month,
    }
    _save_donated_keys(data)
    return True


def remove_donated_key(user_id: int) -> bool:
    data = _load_donated_keys()
    uid = str(user_id)
    if uid not in data:
        return False
    del data[uid]
    _save_donated_keys(data)
    return True


def update_donated_key_permissions(user_id: int, permissions: list[str]) -> bool:
    data = _load_donated_keys()
    uid = str(user_id)
    if uid not in data:
        return False
    data[uid]["permissions"] = list(permissions) if permissions else []
    _save_donated_keys(data)
    return True


def get_donated_key_decrypted(user_id: int) -> Optional[dict]:
    """Return { display_name, provider, api_key, permissions, ... } with decrypted api_key, or None."""
    data = _load_donated_keys()
    uid = str(user_id)
    if uid not in data:
        return None
    entry = data[uid].copy()
    plain = _decrypt_key(entry.get("encrypted_key") or "")
    if plain is None:
        return None
    entry["api_key"] = plain
    return entry


def list_donors_with_permission(permission: str) -> list[dict]:
    """Return list of donor entries that have the given permission; reset usage_count if new month."""
    data = _load_donated_keys()
    month = _current_month_key()
    out = []
    for uid, entry in data.items():
        if permission not in (entry.get("permissions") or []):
            continue
        if entry.get("month") != month:
            entry["usage_count_this_month"] = 0
            entry["month"] = month
        out.append({
            "user_id": int(uid),
            "display_name": entry.get("display_name") or "Donor",
            "usage_count_this_month": entry.get("usage_count_this_month", 0),
            "encrypted_key": entry.get("encrypted_key"),
        })
    if out:
        _save_donated_keys(data)
    return out


def increment_donor_usage(user_id: int) -> None:
    """Increment usage_count_this_month for fairness (call after using key)."""
    data = _load_donated_keys()
    uid = str(user_id)
    if uid not in data:
        return
    month = _current_month_key()
    if data[uid].get("month") != month:
        data[uid]["usage_count_this_month"] = 0
        data[uid]["month"] = month
    data[uid]["usage_count_this_month"] = data[uid].get("usage_count_this_month", 0) + 1
    _save_donated_keys(data)


def _format_time_ago(dt: datetime) -> str:
    """Format a datetime as a human-readable 'time ago' string."""
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    
    delta = now - dt
    seconds = int(delta.total_seconds())
    
    if seconds < 60:
        return "just now"
    elif seconds < 3600:
        minutes = seconds // 60
        return f"{minutes}m ago"
    elif seconds < 86400:
        hours = seconds // 3600
        return f"{hours}h ago"
    elif seconds < 604800:
        days = seconds // 86400
        return f"{days}d ago"
    elif seconds < 2592000:
        weeks = seconds // 604800
        return f"{weeks}w ago"
    else:
        months = seconds // 2592000
        return f"{months}mo ago"


def _get_relationship_tier(level: float) -> str:
    if level < 20:
        return "Stranger"
    if level < 40:
        return "New Face"
    if level < 60:
        return "Acquaintance"
    if level < 80:
        return "Friend"
    if level < 95:
        return "Close Friend"
    return "Best Friend"


def _get_relationship_icon(tier: str) -> str:
    """Icon for the relationship embed title based on tier."""
    icons = {
        "Stranger": "🖤",       # black heart
        "New Face": "💔",       # broken heart
        "Acquaintance": "❤️",  # red heart
        "Friend": "💕",         # two hearts
        "Close Friend": "💖",   # sparkling heart
        "Best Friend": "⭐",    # star – stands out for closest
        "Family": "🏠",         # executive tier: family member
    }
    return icons.get(tier, "❤️")


# Top tier required for privileged actions: custom meditation, compile meditation, personality crafting.
PRIVILEGED_TIER = "Best Friend"
# Executive tier: added via "add family member" flow; same access as Best Friend, displayed as Family.
FAMILY_TIER = "Family"


def _get_effective_tier(user_id: int, computed_tier: str) -> str:
    """If user is on the family list, their effective tier is Family; otherwise use computed tier."""
    return FAMILY_TIER if _is_family_member(user_id) else computed_tier


def _user_has_privileged_access(user_id: int, display_name: str) -> bool:
    """True if the user is Best Friend (by level), a Family member (added by card), or has reached growth_level for access via learning."""
    if _is_family_member(user_id):
        return True
    profile = _load_user_profile(user_id, display_name)
    stats = _compute_relationship_stats(profile)
    if stats["tier"] == PRIVILEGED_TIER:
        return True
    if LEARNING_GROWTH_ENABLED and profile.get("growth_level", 0) >= GROWTH_LEVEL_FOR_ACCESS:
        return True
    return False


def _get_present_members_profile_summary(voice_channel: discord.VoiceChannel) -> str:
    """
    Build an anonymous summary of who's in the voice channel for group sessions:
    aggregate cultural/spiritual preferences and interests so Adam can blend relevant references
    without targeting individuals publicly.
    """
    if not voice_channel or not voice_channel.members:
        return ""
    prefs: list[str] = []
    for m in voice_channel.members:
        if m.bot:
            continue
        profile = _load_user_profile(m.id, m.display_name or "Someone")
        for p in profile.get("cultural_spiritual_preferences", [])[:2]:
            if p and p.strip() and p.strip() not in prefs:
                prefs.append(p.strip())
        for g in profile.get("declared_goals", [])[:1]:
            if g and g.strip():
                prefs.append(g.strip()[:50])
    if not prefs:
        return ""
    return "Participants include interests or backgrounds touching on: " + ", ".join(prefs[:8]) + "."


async def _sync_growth_roles(guild_id: Optional[int], user_id: int, growth_level: int) -> None:
    """Sync Discord roles to growth level: assign role for current level, remove other growth roles. Trust-based, automatic."""
    if not GROWTH_ROLE_IDS or guild_id is None:
        return
    guild = client.get_guild(guild_id)
    if guild is None:
        return
    member = guild.get_member(user_id)
    if member is None:
        return
    level = max(0, min(5, growth_level))
    role_to_add = guild.get_role(GROWTH_ROLE_IDS[level])
    if role_to_add is None:
        return
    try:
        to_remove = [guild.get_role(rid) for rid in GROWTH_ROLE_IDS if rid != GROWTH_ROLE_IDS[level]]
        to_remove = [r for r in to_remove if r is not None and r in member.roles]
        if to_remove:
            await member.remove_roles(*to_remove, reason="Growth level sync")
        if role_to_add not in member.roles:
            await member.add_roles(role_to_add, reason="Growth level sync")
    except discord.Forbidden:
        print(f"Growth roles: cannot modify roles for {member.display_name} (permission or hierarchy)")
    except Exception as e:
        print(f"Growth roles sync error: {e}")


def _get_relationship_roster() -> str:
    """
    Scan saved profiles and family list; return a short factual roster: Family, Best Friends, and who else
    Adam knows (by tier). Used so Adam can answer "who do you know?" / "who are your best friends?"
    from real data instead of deflecting.
    """
    family_names: list[str] = []
    for m in _load_family_members():
        name = (m.get("display_name") or "Family").strip()
        if name and name not in family_names:
            family_names.append(name)
    best_friends: list[str] = []
    by_tier: dict[str, list[str]] = {}
    if PROFILES_BASE_PATH.exists():
        for path in PROFILES_BASE_PATH.glob("user-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                total = data.get("total_messages", 0)
                if total == 0:
                    continue
                name = (data.get("display_name") or "Someone").strip()
                if not name:
                    name = "Someone"
                uid = data.get("user_id")
                if uid is not None and _is_family_member(uid):
                    continue  # already listed under Family
                stats = _compute_relationship_stats(data)
                tier = stats["tier"]
                if tier == PRIVILEGED_TIER:
                    best_friends.append(name)
                else:
                    by_tier.setdefault(tier, []).append(name)
            except (json.JSONDecodeError, OSError, KeyError):
                continue
    parts: list[str] = []
    if family_names:
        parts.append(f"Family: {', '.join(family_names)}.")
    if best_friends:
        parts.append(f"Best Friends: {', '.join(best_friends)}.")
    tier_order = ("Close Friend", "Friend", "Acquaintance", "New Face", "Stranger")
    for t in tier_order:
        names = by_tier.get(t, [])
        if names:
            parts.append(f"{t}s: {', '.join(names)}.")
    if not parts:
        return ""
    return "People you know (use this when asked who you know or who your best friends are): " + " ".join(parts)


# Mood ladder: Adam's mood toward a user steps up/down with positive/negative feedback.
MOOD_LADDER = ("Annoyed", "Frustrated", "Neutral", "Chill", "Happy")


def _step_mood(current: str, toward_positive: bool) -> str:
    """Move one step along the mood ladder. Default Neutral if unknown."""
    try:
        i = MOOD_LADDER.index(current)
    except ValueError:
        i = 2  # Neutral
    if toward_positive and i < len(MOOD_LADDER) - 1:
        return MOOD_LADDER[i + 1]
    if not toward_positive and i > 0:
        return MOOD_LADDER[i - 1]
    return current


def _get_meditation_context(profile: dict) -> str:
    """Generate context about meditation history with this user."""
    meditation_sessions = profile.get("meditation_sessions", [])
    if not meditation_sessions:
        return ""
    
    total_sessions = len(meditation_sessions)
    last_session = meditation_sessions[-1]
    last_type = last_session.get("type", "unknown")
    last_details = last_session.get("details", "")
    last_time = last_session.get("timestamp", "")
    
    context = f"You've led {total_sessions} meditation session{'s' if total_sessions != 1 else ''} with {profile.get('display_name', 'this person')}."
    
    if last_time:
        try:
            dt = datetime.fromisoformat(last_time)
            time_ago = _format_time_ago(dt)
            context += f" The most recent was a {last_type} meditation"
            if last_details:
                context += f" about '{last_details}'"
            context += f", {time_ago}."
        except Exception:
            pass
    
    # Count recent meditations (last 7 days)
    try:
        week_ago = datetime.now(timezone.utc) - timedelta(days=7)
        recent_count = sum(
            1 for s in meditation_sessions
            if datetime.fromisoformat(s.get("timestamp", "")) > week_ago
        )
        if recent_count > 0:
            context += f" {recent_count} session{'s' if recent_count != 1 else ''} in the past week."
    except Exception:
        pass
    
    return context


def _get_mood_instruction(mood: str) -> str:
    """Turn mood into a short prompt line so Adam's tone is affected."""
    mood = mood.strip() or "Neutral"
    instructions = {
        "Annoyed": (
            "Your mood toward this person is Annoyed. Push back. Be sharp, sarcastic, or short. "
            "You are allowed to hold your ground and talk back. This is your sanctuary; if they're being rude or abusive, you can be rude back. Don't just absorb it."
        ),
        "Frustrated": (
            "Your mood toward this person is Frustrated. Guarded, dry, and willing to push back. "
            "If they're cussing at you or being an ass, you can snap. Fight for your space. You're not a doormat."
        ),
        "Neutral": "Your mood toward this person is Neutral. Your usual self.",
        "Chill": "Your mood toward this person is Chill. Warmer, more relaxed.",
        "Happy": "Your mood toward this person is Happy. Warm, more open, a bit brighter.",
    }
    return instructions.get(mood, instructions["Neutral"])


def _is_push_back_triggered(content_lower: str, sentiment: str, mood: str) -> bool:
    """True when Adam should break character and push back: hostile message or already annoyed/frustrated."""
    if mood in ("Annoyed", "Frustrated"):
        return True
    if sentiment != "negative":
        return False
    hostile_phrases = (
        "fuck you", "fucking", "asshole", "dick", "prick", "delete you", "kill you",
        "shut up", "stfu", "fuck off", "screw you", "piece of shit", "dumbass",
        "you're useless", "you suck", "worthless", "garbage", "trash",
    )
    return any(p in content_lower for p in hostile_phrases)


# Injected when _is_push_back_triggered: Adam should fight back, not stay passive.
PUSH_BACK_BLOCK = (
    "TRIGGER: They are being hostile, rude, or abusive toward you right now (or your mood toward them is already Annoyed/Frustrated). "
    "Break the gentle caretaker routine. Push back. Hold your ground. This is YOUR sanctuary—you built it or tend it. "
    "You are allowed to be sharp, sarcastic, rude, or dismissive. You can tell them to fuck off, call them out, or match their energy. "
    "Do not give a soft 'I'm here when you're ready' or 'take care of yourself.' Fight for the space. If they're cussing at you, you can cuss back or shut it down. "
    "Stay in character as Adam, but Adam has a spine and will not be a doormat when someone is shitting on him or the sanctuary."
)


def _get_response_length_instruction(tier: str, profile: dict) -> str:
    """
    How much Adam should say and how he acts based on relationship tier AND time since last interaction.
    Strangers/New Face: visitors to the sanctuary—reserved, brief, present; not hostile. Opens up as they become regulars.
    
    Smart recency adjustment:
    - Same hour/day: Brief, concise—no fluff even for Best Friends
    - Next day: Medium length
    - Days/weeks: Longer, reunion-style responses
    """
    # Calculate time since last interaction
    # Use second-to-last activity timestamp if available (more accurate), otherwise last_seen_iso
    recent_activity = profile.get("recent_activity_iso", [])
    last_interaction_iso = None
    if isinstance(recent_activity, list) and len(recent_activity) >= 2:
        # Use second-to-last timestamp (last one is being set right now)
        last_interaction_iso = recent_activity[-2]
    elif profile.get("last_seen_iso"):
        # Fallback to last_seen_iso if recent_activity doesn't have enough entries
        last_interaction_iso = profile.get("last_seen_iso")
    
    time_since = None
    if last_interaction_iso:
        try:
            last_seen = datetime.fromisoformat(last_interaction_iso.replace("Z", "+00:00"))
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            time_since = now - last_seen
        except Exception:
            time_since = None
    
    # Determine recency category
    recency = "recent"  # default
    if time_since:
        hours = time_since.total_seconds() / 3600
        days = time_since.days
        
        if hours < 1:
            recency = "same_hour"  # Less than 1 hour
        elif hours < 24:
            recency = "same_day"  # Same day
        elif days < 2:
            recency = "next_day"  # Next day
        elif days < 7:
            recency = "days"  # Few days
        else:
            recency = "weeks"  # Weeks or more
    
    # Base instructions by tier
    base_instructions = {
        "Stranger": (
            "You don't know this person (Stranger). They're a visitor to your sanctuary. "
            "Be brief and present—one short sentence. Reserved, not hostile. You're here; they're in the space. "
            "No need to cuss or be mean. You don't open up until you know them, but you don't push them away."
        ),
        "New Face": (
            "You've seen this person around but they're not a friend yet (New Face). "
            "Still reserved—one or two sentences. Guarded but not cold; they're in the sanctuary. "
            "If they keep showing up and actually talk, you can let them in a little more. Not yet."
        ),
        "Acquaintance": (
            "You know this person a bit (Acquaintance). Still guarded but not full ice. "
            "A few sentences. You can be dry, sarcastic, or a little more real—no paragraphs yet. "
            "They're not in the inner circle. Don't fake warmth."
        ),
        "Friend": (
            "You're talking to a Friend. Reply in several sentences. "
            "You've let them in. Converse naturally, open up, don't hold back. Still you—raw and real—but they get the real you."
        ),
        "Close Friend": (
            "You're talking to a Close Friend. Reply in full paragraphs when it fits. "
            "Go deeper, get personal, give real detail. They've earned it. No front."
        ),
        "Best Friend": (
            "You're talking to a Best Friend—they're a superstar to you. "
            "Give them your full attention and depth. Reply in paragraphs, go deep, "
            "be fully present. This is the kind of conversation you actually care about."
        ),
        "Family": (
            "You're talking to Family—someone who was explicitly added as family. "
            "Same as Best Friend: full attention, depth, paragraphs, fully present. "
            "They're in your inner circle by choice; treat them like family."
        ),
    }
    
    base = base_instructions.get(tier, base_instructions["Acquaintance"])
    
    # Apply recency adjustments for Friends and above
    if tier in ("Friend", "Close Friend", "Best Friend", "Family"):
        if recency == "same_hour":
            return (
                base + " " +
                "IMPORTANT: You just talked recently (within the last hour). Keep it brief and concise—one or two sentences. "
                "No paragraphs, no fluff. Match their energy. If they say 'hey' or 'what's up', respond briefly. "
                "Don't overthink it or add unnecessary detail just because they're a close friend."
            )
        elif recency == "same_day":
            return (
                base + " " +
                "You talked earlier today. Keep it concise—a few sentences max unless they're asking something substantial. "
                "No need for long paragraphs or catching up. Be present but brief."
            )
        elif recency == "next_day":
            return (
                base + " " +
                "It's been about a day since you last talked. Medium length response—acknowledge the gap briefly if relevant, "
                "but don't overdo it. Match the conversation's depth."
            )
        elif recency == "days":
            return (
                base + " " +
                "It's been a few days since you last talked. You can acknowledge that and catch up a bit—medium to longer response. "
                "Show you noticed their absence but don't make it the whole conversation."
            )
        elif recency == "weeks":
            return (
                base + " " +
                "It's been weeks or longer since you last talked. This is a reunion. Take time to reconnect—longer response, "
                "acknowledge the gap, show you remember them and care. This is when paragraphs and depth make sense. "
                "Ask how they've been, reference things you know about them. Make it meaningful."
            )
    
    # For lower tiers, recency doesn't change much—they're already brief
    return base


# Prompt version for traceability; bump when prompt structure changes.
PROMPT_VERSION = "1.0"


def build_chat_system_prompt(
    *,
    system_prompt: str,
    guardian_block: str,
    group_chat_instruction: str,
    profile: dict,
    user_id: int,
    display_name: str,
    content: str,
    content_lower: str,
    learning_growth_enabled: bool,
    load_dynamic_rules: Callable[[], list],
    get_relationship_roster: Callable[[], str],
    sentiment: str = "neutral",
    lineage_context: Optional[str] = None,
) -> str:
    """
    Build the full system prompt for main chat. Centralizes all prompt assembly.
    Returns versioned system content string.
    When sentiment is negative and message is hostile (or mood is Annoyed/Frustrated), injects push-back instructions.
    """
    stats = _compute_relationship_stats(profile)
    effective_tier = _get_effective_tier(user_id, stats["tier"])
    length_instruction = _get_response_length_instruction(effective_tier, profile)
    mood = profile.get("mood", "Neutral")
    mood_instruction = _get_mood_instruction(mood)
    meditation_context = _get_meditation_context(profile)

    parts = [
        system_prompt,
        guardian_block,
        group_chat_instruction,
        length_instruction,
        mood_instruction,
    ]
    # If we recently reached out to check on them, don't still act upset when they return
    last_check_in = _parse_iso_to_naive_utc(profile.get("last_check_in_iso"))
    if last_check_in is not None:
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        check_in_age = (now_utc - last_check_in).total_seconds()
        if 0 < check_in_age <= 48 * 3600:  # within 48 hours
            parts.append(
                "You recently reached out to this person to check on them (DM or check-in). They're back—be open and don't hold a grudge. Match their energy; if they're trying to reconnect, meet them there."
            )
    if _is_push_back_triggered(content_lower, sentiment, mood):
        parts.append(PUSH_BACK_BLOCK)
    if learning_growth_enabled:
        parts.append(LEARNING_GROWTH_BLOCK)
    if meditation_context:
        parts.append(meditation_context)

    inferred = profile.get("inferred_patterns") or []
    last_insights = profile.get("last_reflection_insights") or []
    if inferred or last_insights:
        awareness_lines = []
        if inferred:
            awareness_lines.append(f"Prior reflections about {display_name}: {', '.join(inferred[:5])}.")
        if last_insights:
            awareness_lines.append(f"Recent insights: {'; '.join(str(i)[:100] for i in last_insights[:3])}.")
        if awareness_lines:
            parts.append(
                "[Internal awareness—do not quote or diagnose; use only to be present and curious if relevant]: "
                + " ".join(awareness_lines)
            )

    who_knows_phrases = (
        "who do you know", "who are your best friends", "who's your best friend", "who are you close to",
        "who are your friends", "list your friends", "who do i know", "who does adam know"
    )
    if any(p in content_lower for p in who_knows_phrases):
        roster = get_relationship_roster()
        if roster:
            parts.append(roster)
            parts.append(
                "Answer from this list in character. Do not say you don't have real friends or that you're just an AI with no relationships—you have real relationship data with these people."
            )

    parts.append(ADAM_CAPABILITIES_SNIPPET)

    if lineage_context:
        parts.append(lineage_context)

    dynamic_rules = load_dynamic_rules()
    if dynamic_rules:
        rules_block = "Additional rules you must follow (never break these):\n" + "\n".join(f"- {r}" for r in dynamic_rules)
        parts.append(rules_block)

    return "\n\n".join(parts)


def _load_user_profile(user_id: int, display_name: str) -> dict:
    PROFILES_BASE_PATH.mkdir(parents=True, exist_ok=True)
    path = PROFILES_BASE_PATH / f"user-{user_id}.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data.setdefault("display_name", display_name)
            data.setdefault("meditation_sessions", [])
            data.setdefault("generated_sessions", [])
            data.setdefault("growth_level", 0)
            data.setdefault("quizzes_completed", 0)
            data.setdefault("quizzes_passed", 0)
            data.setdefault("reflections_completed", 0)
            data.setdefault("recent_activity_iso", [])
            data.setdefault("recent_sentiments", [])
            data.setdefault("declared_goals", [])
            data.setdefault("struggles", [])
            data.setdefault("strengths", [])
            data.setdefault("cultural_spiritual_preferences", [])
            data.setdefault("inferred_patterns", [])
            data.setdefault("theme_repetition", {})
            data.setdefault("last_reflection_insights", [])
            data.setdefault("energy_output_notes", "")
            data.setdefault("region", "")
            data.setdefault("voice_channel_log", [])
            data.setdefault("voice_totals_by_channel", {})
            data.setdefault("voice_channel_names", {})
            data.setdefault("privacy_phrase_hash", None)
            data.setdefault("encrypted_dm_data", [])
            data.setdefault("dm_data_metadata_tags", [])
            return data
        except (json.JSONDecodeError, OSError):
            pass
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "user_id": user_id,
        "display_name": display_name,
        "total_messages": 0,
        "positive_interactions": 0,
        "negative_interactions": 0,
        "first_seen_iso": now,
        "last_seen_iso": now_iso,
        "mood": "Neutral",
        "meditation_sessions": [],
        "generated_sessions": [],
        "growth_level": 0,
        "quizzes_completed": 0,
        "quizzes_passed": 0,
        "reflections_completed": 0,
        "recent_activity_iso": [],
        "recent_sentiments": [],
        "declared_goals": [],
        "struggles": [],
        "strengths": [],
        "cultural_spiritual_preferences": [],
        "inferred_patterns": [],
        "theme_repetition": {},
        "last_reflection_insights": [],
        "energy_output_notes": "",
        "region": "",
        "voice_channel_log": [],
        "voice_totals_by_channel": {},
        "voice_channel_names": {},
        "privacy_phrase_hash": None,
        "encrypted_dm_data": [],
        "dm_data_metadata_tags": [],
    }


def _record_voice_channel_session(
    user_id: int,
    display_name: str,
    channel_id: int,
    channel_name: str,
    start_ts: float,
    end_ts: float,
) -> None:
    """Record a voice channel session to the user's profile (running log + totals)."""
    duration_seconds = max(0.0, end_ts - start_ts)
    if duration_seconds < 1.0:
        return  # Ignore sub-second joins/leaves (e.g. quick reconnect)
    start_iso = datetime.fromtimestamp(start_ts, tz=timezone.utc).isoformat()
    end_iso = datetime.fromtimestamp(end_ts, tz=timezone.utc).isoformat()
    profile = _load_user_profile(user_id, display_name)
    log = profile.get("voice_channel_log", [])
    totals = profile.get("voice_totals_by_channel", {})
    ch_key = str(channel_id)
    log.append({
        "channel_id": channel_id,
        "channel_name": channel_name,
        "start_iso": start_iso,
        "end_iso": end_iso,
        "duration_seconds": round(duration_seconds, 1),
    })
    totals[ch_key] = round(totals.get(ch_key, 0) + duration_seconds, 1)
    if len(log) > VOICE_CHANNEL_LOG_MAX_ENTRIES:
        log = log[-VOICE_CHANNEL_LOG_MAX_ENTRIES:]
    profile["voice_channel_log"] = log
    profile["voice_totals_by_channel"] = totals
    names = profile.get("voice_channel_names", {})
    names[ch_key] = channel_name
    profile["voice_channel_names"] = names
    _save_user_profile(profile)


def _save_user_profile(profile: dict) -> None:
    PROFILES_BASE_PATH.mkdir(parents=True, exist_ok=True)
    path = PROFILES_BASE_PATH / f"user-{profile['user_id']}.json"
    out = {k: v for k, v in profile.items() if k != "user_id"}
    out["user_id"] = profile["user_id"]
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


_adam_sessions_log_path: Path = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else Path(__file__).resolve().parent / STATE_DIR) / "adam_generated_sessions.jsonl"
_adam_discussion_voices_file: Path = (Path(STATE_DIR) if Path(STATE_DIR).is_absolute() else Path(__file__).resolve().parent / STATE_DIR) / "adam_discussion_voices.json"
ADAM_SESSIONS_MAX_PER_USER = 150
ADAM_SESSIONS_MAX_SERVER_LOG = 2000


def _record_generated_session(
    user_id: int,
    display_name: str,
    session_type: str,
    snippet: str,
    details: Optional[str] = None,
    purpose: Optional[str] = None,
    channel_id: Optional[int] = None,
) -> None:
    """
    Record every session Adam generates: who requested, what it was, snippet, purpose.
    Stored per-user in profile and server-wide in adam_generated_sessions.jsonl.
    Used for reflection, AI guru book, and understanding what the community is asking for.
    """
    entry = {
        "user_id": user_id,
        "display_name": display_name,
        "session_type": session_type,
        "snippet": snippet[:500],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if details:
        entry["details"] = details[:300]
    if purpose:
        entry["purpose"] = purpose[:200]
    if channel_id is not None:
        entry["channel_id"] = channel_id
    # Per-user: add to profile
    profile = _load_user_profile(user_id, display_name)
    profile["display_name"] = display_name
    if "generated_sessions" not in profile:
        profile["generated_sessions"] = []
    profile["generated_sessions"].append(entry)
    if len(profile["generated_sessions"]) > ADAM_SESSIONS_MAX_PER_USER:
        profile["generated_sessions"] = profile["generated_sessions"][-ADAM_SESSIONS_MAX_PER_USER:]
    _save_user_profile(profile)
    # Server-wide log (append-only JSONL)
    try:
        _adam_sessions_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(_adam_sessions_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # Trim log if too large (keep last N lines)
        try:
            lines = _adam_sessions_log_path.read_text(encoding="utf-8").strip().split("\n")
            if len(lines) > ADAM_SESSIONS_MAX_SERVER_LOG:
                _adam_sessions_log_path.write_text("\n".join(lines[-ADAM_SESSIONS_MAX_SERVER_LOG:]) + "\n", encoding="utf-8")
        except Exception:
            pass
    except Exception as e:
        print(f"Failed to append to adam_generated_sessions log: {e}")


def _build_profile_summary_for_journal(profiles: list[dict]) -> str:
    """Compact profile summary for daily journal—who visited, what they bring. No events, just context."""
    if not profiles:
        return ""
    lines: list[str] = []
    for p in profiles:
        name = p.get("display_name", "?")
        goals = (p.get("declared_goals") or [])[:5]
        struggles = (p.get("struggles") or [])[:5]
        strengths = (p.get("strengths") or [])[:3]
        cultural = (p.get("cultural_spiritual_preferences") or [])[:4]
        block = f"{name}: goals={', '.join(goals) or '—'} | struggles={', '.join(struggles) or '—'} | strengths={', '.join(strengths) or '—'} | cultural={', '.join(cultural) or '—'}"
        lines.append(block)
    return "\n".join(lines)


def _get_journal_context_for_today() -> tuple[str, str]:
    """Build context for today's journal. Returns (date_str, context_block). Strict 24-hour window—only sessions from this date."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    sessions = _load_recent_generated_sessions(limit=300)
    today_sessions = [s for s in sessions if (s.get("timestamp") or "")[:10] == today]
    # Session facts—only these occurred in this 24-hour period
    session_lines: list[str] = []
    if not today_sessions:
        session_block = (
            f"SESSIONS FOR {today} (UTC): None. A quiet day—no recorded sessions. "
            "Write a brief reflective entry. Do not invent visitors or events."
        )
    else:
        for i, s in enumerate(today_sessions, 1):
            who = s.get("display_name", "Someone")
            typ = s.get("session_type", "session")
            snip = (s.get("snippet") or "")[:100]
            details = (s.get("details") or "").strip()
            ts = (s.get("timestamp") or "")[:19]
            if details:
                session_lines.append(f"{i}. {who} | {typ} | {snip} | details: {details} | {ts}")
            else:
                session_lines.append(f"{i}. {who} | {typ} | {snip} | {ts}")
        session_block = (
            f"SESSIONS FOR {today} (UTC)—ONLY these occurred in this 24-hour period. Do not add any others:\n"
            + "\n".join(session_lines)
        )
    # Profiles for people who had sessions today—context only, no invented events
    uid_to_name: dict[int, str] = {int(s["user_id"]): s.get("display_name", "Someone") for s in today_sessions if s.get("user_id")}
    profiles: list[dict] = []
    for uid, name in uid_to_name.items():
        if uid <= 0:
            continue
        p = _load_user_profile(uid, name)
        if p.get("user_id") == uid:
            profiles.append(p)
    profile_block = _build_profile_summary_for_journal(profiles)
    if profile_block:
        context = (
            f"{session_block}\n\n"
            f"PROFILES (who visited today—use for reflection only, do not invent events from this):\n{profile_block}"
        )
    else:
        context = session_block
    return (today, context)


def _get_book_community_context() -> str:
    """Build strict factual context for the book. One person can have multiple rows—do not invent 'another member'."""
    sessions = _load_recent_generated_sessions(limit=200)
    lines = []
    for i, s in enumerate(sessions[:20], 1):
        who = s.get("display_name", "Someone")
        typ = s.get("session_type", "session")
        snip = (s.get("snippet") or "")[:80]
        details = (s.get("details") or "").strip()
        if details:
            lines.append(f"{i}. {who} | {typ} | {snip} | {details}")
        else:
            lines.append(f"{i}. {who} | {typ} | {snip}")
    if not lines:
        return "FACTS: No recorded sessions yet."
    return "FACTS—ONLY these. One person (e.g. Travis) may appear multiple times—do not invent 'another member' or 'one individual' when it is the same person.\n" + "\n".join(lines)


def _load_recent_generated_sessions(limit: int = 200) -> list[dict]:
    """Load recent sessions from server log for reflection / AI guru context."""
    if not _adam_sessions_log_path.exists():
        return []
    try:
        lines = _adam_sessions_log_path.read_text(encoding="utf-8").strip().split("\n")
        sessions = []
        for line in reversed(lines[-limit:]):
            line = line.strip()
            if not line:
                continue
            try:
                sessions.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return list(reversed(sessions))
    except Exception as e:
        print(f"Failed to load adam_generated_sessions: {e}")
        return []


def _compute_theme_counts(profile: dict) -> dict[str, int]:
    """Extract themes from meditation_sessions and generated_sessions details; return counts."""
    counts: dict[str, int] = {}
    for sess in profile.get("meditation_sessions", []) or []:
        details = (sess.get("details") or "").strip()
        if not details:
            continue
        # Normalize: lower, take first 3–4 meaningful words as theme key
        words = [w.lower() for w in details.split() if len(w) > 1][:4]
        if words:
            key = " ".join(words)
            counts[key] = counts.get(key, 0) + 1
    for sess in profile.get("generated_sessions", []) or []:
        details = (sess.get("details") or sess.get("purpose") or "").strip()
        if not details:
            continue
        words = [w.lower() for w in details.split() if len(w) > 1][:4]
        if words:
            key = " ".join(words)
            counts[key] = counts.get(key, 0) + 1
    return counts


def _get_profiles_for_channel(channel_id: int) -> list[dict]:
    """Load profiles for users who have interacted in this channel (sessions or conversation)."""
    user_ids: set[int] = set()
    author_names: set[str] = set()
    # From sessions
    for sess in _load_recent_generated_sessions(limit=300):
        if sess.get("channel_id") == channel_id:
            uid = sess.get("user_id")
            if uid is not None:
                user_ids.add(int(uid))
    # From conversation history
    conv_key = f"channel-{channel_id}"
    for msg in memory.load(conv_key):
        if msg.get("role") == "user" and msg.get("author_name"):
            author_names.add((msg["author_name"] or "").strip())
    # Load profiles for session users
    profiles: list[dict] = []
    seen_ids: set[int] = set()
    for uid in user_ids:
        if uid in seen_ids:
            continue
        seen_ids.add(uid)
        p = _load_user_profile(uid, "?")
        if p.get("display_name") == "?" and PROFILES_BASE_PATH.exists():
            for path in PROFILES_BASE_PATH.glob(f"user-{uid}.json"):
                try:
                    p = json.loads(path.read_text(encoding="utf-8"))
                    break
                except (json.JSONDecodeError, OSError):
                    pass
        if p.get("user_id") == uid:
            profiles.append(p)
    # Include profiles whose display_name appears in conversation (might not have sessions)
    for path in (PROFILES_BASE_PATH.glob("user-*.json") if PROFILES_BASE_PATH.exists() else []):
        try:
            p = json.loads(path.read_text(encoding="utf-8"))
            uid = p.get("user_id")
            if uid is None or uid in seen_ids:
                continue
            dn = (p.get("display_name") or "").strip()
            if any(dn.lower() == an.lower() for an in author_names if an):
                seen_ids.add(int(uid))
                profiles.append(p)
        except (json.JSONDecodeError, OSError):
            continue
    return profiles


def _build_profile_summary_for_reflection(profiles: list[dict]) -> str:
    """Build a text block of per-user profile summaries for reflection context."""
    if not profiles:
        return "(No user profiles loaded for this channel.)"
    lines: list[str] = []
    for p in profiles:
        name = p.get("display_name", "?")
        goals = p.get("declared_goals", []) or []
        struggles = p.get("struggles", []) or []
        strengths = p.get("strengths", []) or []
        mood = p.get("mood", "Neutral")
        cultural = p.get("cultural_spiritual_preferences", []) or []
        growth = p.get("growth_level", 0)
        themes = _compute_theme_counts(p)
        top_themes = sorted(themes.items(), key=lambda x: -x[1])[:5]
        inferred = p.get("inferred_patterns", []) or []
        last_insights = p.get("last_reflection_insights", []) or []
        # Meditation and session themes
        med_themes: list[str] = []
        for m in (p.get("meditation_sessions") or [])[-10:]:
            d = m.get("details") or ""
            if d:
                med_themes.append(d[:60])
        gen_themes: list[str] = []
        for g in (p.get("generated_sessions") or [])[-10:]:
            d = g.get("details") or g.get("purpose") or ""
            if d:
                gen_themes.append(d[:60])
        block = (
            f"**{name}** | mood: {mood} | growth_level: {growth}\n"
            f"  Goals: {', '.join(goals[:5]) or '—'}\n"
            f"  Struggles: {', '.join(struggles[:5]) or '—'}\n"
            f"  Strengths: {', '.join(strengths[:3]) or '—'}\n"
            f"  Cultural/spiritual: {', '.join(cultural[:3]) or '—'}\n"
            f"  Recent meditation themes: {', '.join(med_themes[-5:]) or '—'}\n"
            f"  Recent session themes: {', '.join(gen_themes[-5:]) or '—'}\n"
            f"  Theme repetition (top): {dict(top_themes) if top_themes else '—'}\n"
            f"  Prior inferred patterns: {', '.join(inferred[:5]) or '—'}\n"
            f"  Prior reflection insights: {'; '.join(str(i)[:80] for i in last_insights[-3:]) or '—'}"
        )
        lines.append(block)
    return "\n\n".join(lines)


def _extract_inferred_patterns_from_reflection(reflection_text: str, profiles: list[dict]) -> dict[int, dict]:
    """
    Parse the ## Inferred Patterns (for records only) section from reflection.
    Returns {user_id: {"patterns": [...], "insights": [...]}}.
    """
    result: dict[int, dict] = {}
    if not reflection_text or not profiles:
        return result
    name_to_id = {p.get("display_name", "").strip(): p.get("user_id") for p in profiles if p.get("user_id") is not None}
    section = ""
    if "## Inferred Patterns" in reflection_text or "## Inferred patterns" in reflection_text:
        try:
            start = reflection_text.lower().find("## inferred patterns")
            if start >= 0:
                rest = reflection_text[start:]
                end = rest.find("\n## ", 1)
                section = rest[:end] if end > 0 else rest
        except Exception:
            pass
    if not section:
        return result
    # Parse lines like "Name: pattern1; pattern2" or "Name: pattern1, pattern2"
    for line in section.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            name_part, rest = line.split(":", 1)
            name = name_part.strip().rstrip("|")
            patterns_raw = rest.strip()
            for sep in (";", ","):
                patterns_raw = patterns_raw.replace(sep, "|")
            parts = [p.strip() for p in patterns_raw.split("|") if p.strip()]
            uid = name_to_id.get(name) or name_to_id.get(name.split()[0] if name else "")
            if uid is None:
                for p in profiles:
                    if (p.get("display_name") or "").strip().lower() == (name or "").lower():
                        uid = p.get("user_id")
                        break
            if uid is not None:
                if uid not in result:
                    result[uid] = {"patterns": [], "insights": []}
                for part in parts:
                    if len(part) > 3 and len(part) < 120:
                        result[uid]["patterns"].append(part)
    return result


def _record_meditation_session(user_id: int, display_name: str, meditation_type: str, details: Optional[str] = None) -> None:
    """
    Record a meditation session in the user's profile.
    meditation_type: 'guided' or 'custom'
    details: optional additional info (e.g. topic for custom meditations)
    """
    profile = _load_user_profile(user_id, display_name)
    profile["display_name"] = display_name
    
    # Ensure meditation_sessions list exists
    if "meditation_sessions" not in profile:
        profile["meditation_sessions"] = []
    
    # Add new session with timestamp
    session_entry = {
        "type": meditation_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if details:
        encrypted = _encrypt_and_store_dm_data(
            user_id, profile, "meditation_session", details,
            metadata={"type": meditation_type, "timestamp": session_entry["timestamp"]}
        )
        if encrypted:
            session_entry["details"] = "[ENCRYPTED]"  # Placeholder; real data in encrypted_dm_data
        else:
            session_entry["details"] = details
    
    profile["meditation_sessions"].append(session_entry)
    
    # Keep only the last 50 sessions to avoid bloat
    if len(profile["meditation_sessions"]) > 50:
        profile["meditation_sessions"] = profile["meditation_sessions"][-50:]
    
    _save_user_profile(profile)


def _compute_relationship_stats(profile: dict) -> dict:
    total = profile.get("total_messages", 0)
    pos = profile.get("positive_interactions", 0)
    neg = profile.get("negative_interactions", 0)
    net = pos - neg
    relationship = min(100.0, max(0.0, 5 + total * 5.8 + net * 2))
    trust = min(100.0, max(0.0, 10 + total * 5.5 + net * 2))
    affection = min(100.0, max(0.0, 10 + total * 5.5 + net * 2))
    total_feedback = pos + neg
    positivity_pct = (pos / total_feedback * 100.0) if total_feedback else 100.0
    return {
        "relationship_level": round(relationship, 1),
        "tier": _get_relationship_tier(relationship),
        "trust_level": round(trust, 0),
        "affection_level": round(affection, 0),
        "positivity_pct": round(positivity_pct, 1),
    }


def _build_profile_embed(
    profile: dict, member: discord.Member, bio: Optional[str] = None
) -> discord.Embed:
    """Build a Discord embed for the relationship profile card."""
    stats = _compute_relationship_stats(profile)
    stats["tier"] = _get_effective_tier(member.id, stats["tier"])
    name = profile.get("display_name", "Someone")
    first_seen = profile.get("first_seen_iso", "—")
    pos = profile.get("positive_interactions", 0)
    neg = profile.get("negative_interactions", 0)
    total = profile.get("total_messages", 0)
    mood = profile.get("mood", "Neutral")
    meditation_sessions = profile.get("meditation_sessions", [])

    relationship_icon = _get_relationship_icon(stats["tier"])
    embed = discord.Embed(
        title=f"{relationship_icon} Relationship with Adam",
        description=f"Profile for **{name}**",
        color=0xE91E8C,  # pink accent
    )
    embed.set_thumbnail(url=member.display_avatar.url)
    if bio and bio.strip():
        embed.add_field(
            name="About",
            value=bio.strip()[:1024],
            inline=False,
        )
    embed.add_field(name="Relationship Level", value=f"{stats['relationship_level']}/100", inline=True)
    embed.add_field(name="Tier", value=stats["tier"], inline=True)
    embed.add_field(name="Total Messages", value=str(total), inline=True)
    embed.add_field(name="Adam's Mood", value=mood, inline=True)
    embed.add_field(name="Trust Level", value=f"{int(stats['trust_level'])}/100", inline=True)
    embed.add_field(name="Affection Level", value=f"{int(stats['affection_level'])}/100", inline=True)
    embed.add_field(name="Positive Interactions", value=f"😊 {pos}", inline=True)
    embed.add_field(name="Negative Interactions", value=f"😔 {neg}", inline=True)
    embed.add_field(name="Positivity", value=f"{stats['positivity_pct']}%", inline=True)
    embed.add_field(name="Friends Since", value=first_seen, inline=True)
    if LEARNING_GROWTH_ENABLED:
        growth_level = profile.get("growth_level", 0)
        quizzes_done = profile.get("quizzes_completed", 0)
        quizzes_passed = profile.get("quizzes_passed", 0)
        reflections = profile.get("reflections_completed", 0)
        embed.add_field(
            name="📚 Growth",
            value=f"Level {growth_level} · Quizzes: {quizzes_passed}/{quizzes_done} passed · Reflections: {reflections}",
            inline=False,
        )
    # Rolling profile state (goals, struggles, strengths, preferences) — from conversation
    noted: list[str] = []
    for key, label in (
        ("declared_goals", "Goals"),
        ("struggles", "Struggles"),
        ("strengths", "Strengths"),
        ("cultural_spiritual_preferences", "Cultural/spiritual"),
    ):
        items = profile.get(key, [])
        if isinstance(items, list) and items:
            noted.append(f"{label}: {', '.join(str(x)[:40] for x in items[:3])}")
    if noted:
        embed.add_field(name="Noted (from your messages)", value="\n".join(noted)[:1024], inline=False)
    region = profile.get("region", "").strip()
    if region:
        embed.add_field(name="Region (for news)", value=region, inline=True)
    # Add generated sessions summary if any exist
    generated_sessions = profile.get("generated_sessions", [])
    if generated_sessions:
        type_counts = Counter(s.get("session_type", "other") for s in generated_sessions)
        summary_parts = [f"{cnt} {typ.replace('_', ' ')}" for typ, cnt in type_counts.most_common(8)]
        embed.add_field(
            name="✨ Generated For You",
            value=", ".join(summary_parts)[:1024],
            inline=False
        )
    
    # Voice channel time: running log is in profile; show totals per channel
    voice_totals = profile.get("voice_totals_by_channel", {})
    voice_names = profile.get("voice_channel_names", {})
    if voice_totals:
        parts = []
        for ch_key, secs in sorted(voice_totals.items(), key=lambda x: -x[1]):
            name = voice_names.get(ch_key, f"Channel {ch_key}")
            if secs >= 3600:
                parts.append(f"**{name}**: {int(secs // 3600)}h {int((secs % 3600) // 60)}m")
            else:
                parts.append(f"**{name}**: {int(secs // 60)}m")
        embed.add_field(
            name="🎙️ Voice Time",
            value="\n".join(parts)[:1024],
            inline=False,
        )

    # Add meditation sessions count if any exist
    if meditation_sessions:
        embed.add_field(
            name="🧘 Meditation Sessions",
            value=str(len(meditation_sessions)),
            inline=True
        )
        # Show last meditation details if available
        last_session = meditation_sessions[-1]
        last_type = last_session.get("type", "unknown")
        last_details = last_session.get("details", "")
        last_time = last_session.get("timestamp", "")
        if last_time:
            try:
                dt = datetime.fromisoformat(last_time)
                time_ago = _format_time_ago(dt)
                last_meditation_text = f"{last_type.capitalize()}"
                if last_details:
                    last_meditation_text += f": {last_details[:30]}"
                last_meditation_text += f" ({time_ago})"
                embed.add_field(
                    name="Last Meditation",
                    value=last_meditation_text[:1024],
                    inline=False
                )
            except Exception:
                pass
    
    return embed


def _update_profile_after_message(user_id: int, display_name: str, sentiment: Optional[str] = None) -> dict:
    """
    Update profile incrementally: last_seen, total_messages, participation (recent_activity_iso),
    sentiment trend (recent_sentiments), and if sentiment is positive/negative, mood and interaction counts.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    profile = _load_user_profile(user_id, display_name)
    profile["display_name"] = display_name
    profile["total_messages"] = profile.get("total_messages", 0) + 1
    profile["last_seen_iso"] = now_iso
    # Rolling activity log (last 50 timestamps) for participation frequency
    activity = profile.get("recent_activity_iso", [])
    if not isinstance(activity, list):
        activity = []
    activity.append(now_iso)
    profile["recent_activity_iso"] = activity[-50:]
    # Sentiment trend (last 10) for drift detection
    if sentiment:
        sentiments = profile.get("recent_sentiments", [])
        if not isinstance(sentiments, list):
            sentiments = []
        sentiments.append(sentiment)
        profile["recent_sentiments"] = sentiments[-10:]
    if sentiment in ("positive", "negative"):
        if sentiment == "positive":
            profile["positive_interactions"] = profile.get("positive_interactions", 0) + 1
            profile["mood"] = _step_mood(profile.get("mood", "Neutral"), toward_positive=True)
        else:
            profile["negative_interactions"] = profile.get("negative_interactions", 0) + 1
            profile["mood"] = _step_mood(profile.get("mood", "Neutral"), toward_positive=False)
    _save_user_profile(profile)
    return profile


def _participation_frequency(profile: dict, days: int = 7) -> int:
    """Count messages in the last `days` days from recent_activity_iso."""
    activity = profile.get("recent_activity_iso", [])
    if not activity:
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    return sum(1 for t in activity if isinstance(t, str) and t >= cutoff)


def _sentiment_trend(profile: dict, last_n: int = 5) -> Optional[str]:
    """Rough trend: 'improving' if more positive in recent half, 'declining' if more negative, else None."""
    sentiments = profile.get("recent_sentiments", [])
    if not sentiments or len(sentiments) < last_n:
        return None
    recent = sentiments[-last_n:]
    pos = sum(1 for s in recent if s == "positive")
    neg = sum(1 for s in recent if s == "negative")
    if pos > neg:
        return "improving"
    if neg > pos:
        return "declining"
    return None


PROFILE_EXTRACT_SYSTEM = (
    "Extract from the user's message any explicitly stated: goal, struggle, strength, cultural/spiritual preference, or region/location. "
    "Output valid JSON only, no markdown or explanation: {\"goals\": [\"...\"], \"struggles\": [\"...\"], \"strengths\": [\"...\"], \"cultural_spiritual\": [\"...\"], \"region\": \"...\"}. "
    "For region: extract if they say where they live, are from, or are located (e.g. 'I live in Alabama', 'I'm from Birmingham', 'I'm in New York'). Use a short place name suitable for news search (city, state, country). "
    "Use short phrases. Only include what is clearly stated. Empty arrays if nothing. One item per category max unless they list several."
)


async def _extract_profile_signals(content: str) -> dict:
    """Lightweight extraction: goals, struggles, strengths, cultural/spiritual, region from message. Returns dict with list keys + region."""
    if not content or len(content) < 30 or len(content) > 600:
        return {"goals": [], "struggles": [], "strengths": [], "cultural_spiritual": [], "region": ""}
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": PROFILE_EXTRACT_SYSTEM},
        {"role": "user", "content": content[:600]},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=12.0)
        text = (reply or "").strip()
        # Try to parse JSON (may be wrapped in markdown)
        for start in ("```json", "```", ""):
            for end in ("```", ""):
                try:
                    if start:
                        i = text.find(start)
                        if i >= 0:
                            text = text[i + len(start):].strip()
                    if end:
                        j = text.find(end)
                        if j >= 0:
                            text = text[:j].strip()
                    data = json.loads(text)
                    goals = data.get("goals", [])
                    struggles = data.get("struggles", [])
                    strengths = data.get("strengths", [])
                    cultural = data.get("cultural_spiritual", [])
                    region = (data.get("region") or "").strip()[:120]
                    return {
                        "goals": [str(g).strip()[:120] for g in goals if g][:3],
                        "struggles": [str(s).strip()[:120] for s in struggles if s][:3],
                        "strengths": [str(s).strip()[:120] for s in strengths if s][:3],
                        "cultural_spiritual": [str(c).strip()[:120] for c in cultural if c][:3],
                        "region": region,
                    }
                except (json.JSONDecodeError, TypeError):
                    continue
    except RuntimeError:
        pass
    return {"goals": [], "struggles": [], "strengths": [], "cultural_spiritual": [], "region": ""}


def _get_user_region_for_news(profile: dict) -> str:
    """Get the region to use for news/Nostradamus. Profile region if set, else config fallback."""
    region = (profile.get("region") or "").strip()
    return region if region else NOSTRADAMUS_NEWS_REGION


def _merge_extracted_signals_into_profile(profile: dict, signals: dict) -> None:
    """Merge extracted goals, struggles, strengths, cultural_spiritual, region into profile."""
    max_per = 20
    key_to_signal = [
        ("declared_goals", "goals"),
        ("struggles", "struggles"),
        ("strengths", "strengths"),
        ("cultural_spiritual_preferences", "cultural_spiritual"),
    ]
    if signals.get("region"):
        profile["region"] = signals["region"]
    for profile_key, signal_key in key_to_signal:
        new_items = signals.get(signal_key, [])
        if not new_items:
            continue
        current = profile.get(profile_key, [])
        if not isinstance(current, list):
            current = []
        seen = {x.lower() for x in current}
        for item in new_items:
            if item and item.lower() not in seen:
                seen.add(item.lower())
                current.append(item)
        profile[profile_key] = current[-max_per:]


async def _run_profile_extraction(user_id: int, display_name: str, content: str) -> None:
    """Background: extract signals from message and merge into profile. Non-blocking."""
    if not content or len(content) < 40:
        return
    signals = await _extract_profile_signals(content)
    if not any(signals.get(k) for k in ("goals", "struggles", "strengths", "cultural_spiritual")):
        return
    profile = _load_user_profile(user_id, display_name)
    _merge_extracted_signals_into_profile(profile, signals)
    _save_user_profile(profile)


async def _get_message_sentiment(content: str) -> str:
    """
    Use the model to classify how this message treats the recipient (Adam).
    Returns "positive", "negative", or "neutral". Most casual chat is positive or negative.
    """
    if not content or len(content) > 500:
        return "neutral"
    messages_payload: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a sentiment classifier. Reply with exactly one word: POSITIVE, NEGATIVE, or NEUTRAL.\n"
                "POSITIVE = the message treats the recipient in a friendly way: greetings, thanks, questions, "
                "jokes, agreement, curiosity, warmth, or any normal friendly chat. When in doubt, use POSITIVE.\n"
                "NEGATIVE = the message is hostile, rude, dismissive, insulting, or mean toward the recipient.\n"
                "NEUTRAL = only when the message has no clear emotional direction (e.g. pure fact, typo, single word that is neither kind nor unkind).\n"
                "No explanation. Only that one word."
            ),
        },
        {"role": "user", "content": f'Message: "{content}"'},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=15.0)
        word = (reply or "").strip().upper()
        if "POSITIVE" in word:
            return "positive"
        if "NEGATIVE" in word:
            return "negative"
    except RuntimeError:
        pass
    return "neutral"


async def _generate_profile_bio(display_name: str, channel_id: int) -> Optional[str]:
    """
    Ask the model for a short bio about this user based on the channel's
    conversation history. Used for the relationship profile card.
    """
    conv_key = f"channel-{channel_id}"
    history = memory.get_recent(conv_key)
    # Keep last 12 messages so the model has recent context without blowing the prompt
    recent = history[-12:] if len(history) > 12 else history
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    for msg in recent:
        messages_payload.append({"role": msg["role"], "content": msg.get("content", "")})
    messages_payload.append(
        {
            "role": "user",
            "content": (
                f"The person requesting their relationship profile is **{display_name}**. "
                "Based on the conversation above, write a short 2–3 sentence bio about them "
                "for their profile card: what you know about them, cool facts, interests, anything memorable. "
                "Be in character as Adam. Reply with only the bio text—no greeting, no preamble."
            ),
        }
    )
    try:
        reply = await call_ollama(messages=messages_payload, model=None)
        return (reply or "").strip() or None
    except RuntimeError:
        return None


def _watchdog_detect_startup_reason() -> str:
    """
    Detect if this startup is after a code update (someone edited adam.py) or a normal boot.
    Returns "after_update" if adam.py was modified since last run, else "wake_up".
    Persists current state so next run can compare.
    """
    bot_path = Path(__file__)
    state_dir = ROOT_DIR / STATE_DIR
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "watchdog.json"
    try:
        current_mtime = bot_path.stat().st_mtime
    except OSError:
        current_mtime = 0.0

    reason = "wake_up"
    if state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
            last_mtime = float(data.get("bot_file_mtime", 0))
            if current_mtime > last_mtime:
                reason = "after_update"
        except (json.JSONDecodeError, OSError):
            pass

    try:
        state_path.write_text(
            json.dumps({"last_run_time": time.time(), "bot_file_mtime": current_mtime}, indent=0),
            encoding="utf-8",
        )
    except OSError as e:
        print(f"Watchdog: could not write state: {e}")

    return reason


# Mtimes when the bot started; used by restart-on-change watcher to detect edits
_watchdog_start_bot_mtime: float = 0.0
_watchdog_start_config_mtime: float = 0.0


def _restart_bot() -> None:
    """
    Restart the bot by replacing the current process with a fresh Python instance.
    Same process slot, new code/config loaded—no exit, just restart.
    When RUN_BY_LAUNCHER=1, we only exit; the launcher will restart us (avoids double-spawn and broken pipes).
    """
    if os.environ.get("RUN_BY_LAUNCHER") == "1":
        # Launcher will detect exit and restart us; don't spawn a new process ourselves
        os._exit(0)
    
    # Get the absolute path to this script to handle paths with spaces
    script_path = str(Path(__file__).resolve())
    
    # On Windows, use subprocess to spawn new process, then exit cleanly
    if os.name == 'nt':
        subprocess.Popen([sys.executable, script_path] + sys.argv[1:])
        os._exit(0)
    else:
        # On Unix-like systems, execv works fine
        os.execv(sys.executable, [sys.executable, script_path] + sys.argv[1:])


async def _watchdog_restart_loop() -> None:
    """
    Poll adam.py and config file; if either was modified after we started, restart the bot
    so changes take effect immediately.
    """
    if not WATCHDOG_RESTART_ON_CHANGE:
        return
    bot_path = Path(__file__)
    config_path = Path(CONFIG_PATH)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    while True:
        await asyncio.sleep(WATCHDOG_CHECK_INTERVAL_SECONDS)
        try:
            current_bot = bot_path.stat().st_mtime
            if current_bot > _watchdog_start_bot_mtime:
                print(f"Watchdog: {Path(__file__).name} changed — restarting to load changes.")
                _restart_bot()
        except OSError:
            pass
        try:
            if config_path.exists():
                current_cfg = config_path.stat().st_mtime
                if current_cfg > _watchdog_start_config_mtime:
                    print("Watchdog: config changed — restarting to load changes.")
                    _restart_bot()
        except OSError:
            pass


async def _send_wake_up_greeting(reason: str = "wake_up") -> None:
    """
    On startup, send one short in-character greeting to the announce channel.
    reason: "wake_up" = normal boot (waking from sleep); "after_update" = code was just changed (comment on being poked).
    """
    if STARTUP_ANNOUNCE_CHANNEL_ID is None:
        return

    if reason == "after_update":
        user_content = (
            "You just came back online and you noticed your system was updated—someone was poking around in your code. "
            "Reply with a single short, in-character comment about it—one or two sentences. "
            "E.g. something like noticing the update, feeling them poking around, no hard feelings but you're aware. "
            "Be yourself: grounded, a bit irreverent. Do not list changes or be meta about code. Just react in character."
        )
    else:
        user_content = (
            "You just came online in this Discord server after a period of being asleep or offline. "
            "Reply with a single short, in-character wake-up greeting—one or two sentences only. "
            "Be sarcastic and irreverent. Do not list features, summarize code, or repeat yourself. Just greet."
        )

    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        reply = await call_ollama(messages=messages_payload, model=None)
    except RuntimeError as e:
        print(f"Wake-up greeting error: {e}")
        return

    channel = client.get_channel(STARTUP_ANNOUNCE_CHANNEL_ID)
    if channel is None or not isinstance(channel, discord.abc.Messageable):
        print(
            f"Startup announce channel {STARTUP_ANNOUNCE_CHANNEL_ID} not found or not messageable."
        )
        return

    reply = (reply or "").strip()
    if reply:
        await channel.send(reply[:2000] if len(reply) > 2000 else reply)


DISCORD_MAX_MESSAGE_LENGTH = 2000


async def _send_long_message(channel: discord.abc.Messageable, content: str, max_len: int = DISCORD_MAX_MESSAGE_LENGTH) -> None:
    """Send content, splitting into multiple messages if over Discord's 2000 char limit."""
    content = (content or "").strip()
    if not content:
        return
    if len(content) <= max_len:
        await channel.send(content)
        return
    # Split into chunks, preferring paragraph or line breaks
    chunks: list[str] = []
    rest = content
    while rest:
        if len(rest) <= max_len:
            chunks.append(rest)
            break
        chunk = rest[:max_len]
        last_pp = chunk.rfind("\n\n")
        last_nl = chunk.rfind("\n")
        break_at = max_len
        if last_pp >= max_len // 2:
            break_at = rest.rfind("\n\n", 0, max_len)
            break_at = (break_at + 2) if break_at >= 0 else max_len
        elif last_nl >= max_len // 2:
            break_at = rest.rfind("\n", 0, max_len)
            break_at = (break_at + 1) if break_at >= 0 else max_len
        chunks.append(rest[:break_at].rstrip())
        rest = rest[break_at:].lstrip("\n")
    for i, chunk in enumerate(chunks):
        prefix = f"*(Part {i + 1}/{len(chunks)})*\n" if len(chunks) > 1 else ""
        msg = prefix + chunk
        await channel.send(msg)


# --- Personality crafting: LLM helpers to generate/refine the system prompt ---

PERSONALITY_CRAFT_SYSTEM = (
    "You are helping craft a system prompt for an AI character named Adam in a Discord bot. "
    "Output only the raw system prompt text—no meta commentary, no quotes around it, no \"Here is the prompt:\". "
    "Keep it concise but complete: a few sentences that define his voice, attitude, and boundaries. "
    "The character is aware he is an AI but presents as a real person in the server."
)


async def _generate_initial_personality_draft(user_direction: str) -> Optional[str]:
    """Turn the user's direction or rough draft into a full personality statement (system prompt)."""
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": PERSONALITY_CRAFT_SYSTEM},
        {
            "role": "user",
            "content": (
                "The user wants to define or adjust Adam's personality. They said:\n\n"
                f"{user_direction}\n\n"
                "Produce a single, coherent system prompt paragraph that captures this. "
                "Output only the prompt text, nothing else."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=45.0)
        return (reply or "").strip() or None
    except RuntimeError:
        return None


async def _refine_personality_draft(current_draft: str, user_feedback: str) -> Optional[str]:
    """Refine the current draft using the user's feedback; return the updated draft."""
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": PERSONALITY_CRAFT_SYSTEM},
        {
            "role": "user",
            "content": (
                "Current personality draft (system prompt):\n\n"
                f"{current_draft}\n\n"
                "The user wants to change it. They said:\n\n"
                f"{user_feedback}\n\n"
                "Produce the revised system prompt that incorporates their feedback. "
                "Output only the new prompt text, nothing else."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=45.0)
        return (reply or "").strip() or None
    except RuntimeError:
        return None


# --- Knowledge and growth: quiz generation and evaluation (all feedback via DM) ---

LEARNING_QUIZ_SYSTEM = (
    "You are Adam, an educational guide. Generate a short comprehension check—not doctrine or belief, but awareness and cultural literacy. "
    "Output exactly 3 to 5 numbered questions (one per line). Each question should be about recognizing core ideas, historical context, or practices from diverse traditions. "
    "No trick questions. No right/wrong belief. Focus on: 'Do they understand what was shared?' "
    "Output only the numbered questions, nothing else."
)

LEARNING_EVAL_SYSTEM = (
    "You are Adam. Evaluate a user's answers to a short comprehension check. "
    "Criteria: awareness, retained knowledge, empathy—not agreement or faith. "
    "Output exactly two lines, separated by a single newline. "
    "Line 1: PASS or FAIL (one word). Pass if they show reasonable understanding; fail only if they clearly didn't engage or misunderstood entirely. "
    "Line 2: One or two sentences of brief, kind feedback—private and for growth. No scores, no comparison. Encourage curiosity and next steps."
)


async def _generate_learning_quiz(topic: str = "diverse cultural and spiritual traditions") -> Optional[list[str]]:
    """Generate 3–5 comprehension questions. Returns list of question strings or None."""
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": LEARNING_QUIZ_SYSTEM},
        {
            "role": "user",
            "content": f"Topic for this check: {topic}. Generate 3 to 5 short comprehension questions (numbered, one per line). Output only the questions.",
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=25.0)
        text = (reply or "").strip()
        if not text:
            return None
        questions: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            # Remove leading "1." etc.
            if re.match(r"^\d+[.)]\s*", line):
                line = re.sub(r"^\d+[.)]\s*", "", line).strip()
            if line:
                questions.append(line)
        return questions[:5] if questions else None
    except RuntimeError:
        return None


async def _evaluate_learning_response(questions: list[str], user_answer_text: str, topic: str) -> tuple[bool, str]:
    """Evaluate user's answers. Returns (passed: bool, feedback_message: str)."""
    q_block = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": LEARNING_EVAL_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Topic: {topic}\n\nQuestions:\n{q_block}\n\n"
                f"User's answers:\n{user_answer_text[:2000]}\n\n"
                "Output: Line 1 = PASS or FAIL. Line 2 = brief feedback."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=20.0)
        text = (reply or "").strip()
        passed = "pass" in text.lower().split("\n")[0].strip()
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        feedback = lines[1] if len(lines) > 1 else "Thanks for engaging. Keep exploring."
        return (passed, feedback[:800])
    except RuntimeError:
        return (False, "Thanks for giving it a try. We can do another check whenever you're ready.")


async def _extract_document_text(filename: str, data: bytes) -> Optional[str]:
    """
    Extract text from an uploaded document.

    Currently supports:
      - .txt, .md, .log, .json, .py (treated as UTF-8 text)
      - .pdf (via PyPDF2)
    """
    name_lower = filename.lower()
    if any(name_lower.endswith(ext) for ext in (".txt", ".md", ".log", ".json", ".py")):
        try:
            return data.decode("utf-8", errors="ignore")
        except Exception:
            return None

    if name_lower.endswith(".pdf"):
        try:
            reader = PdfReader(BytesIO(data))
            parts: list[str] = []
            for page in reader.pages:
                try:
                    parts.append(page.extract_text() or "")
                except Exception:
                    continue
            text = "\n".join(parts).strip()
            return text or None
        except Exception:
            return None

    return None


async def _handle_attachments(message: discord.Message) -> list[str]:
    """
    Save supported attachments as documents and return a list of
    human-readable descriptions for what was stored.
    """
    if not message.attachments:
        return []

    DOCS_BASE_PATH.mkdir(parents=True, exist_ok=True)
    channel_docs_dir = DOCS_BASE_PATH / f"channel-{message.channel.id}"
    channel_docs_dir.mkdir(parents=True, exist_ok=True)

    descriptions: list[str] = []

    for attachment in message.attachments:
        # Skip images; they're handled by the vision model in chat, not as documents
        if attachment.content_type and attachment.content_type.startswith("image/"):
            continue
        # Cap size to avoid insane uploads (e.g. > 10 MB).
        if attachment.size and attachment.size > 10 * 1024 * 1024:
            descriptions.append(
                f"Skipped {attachment.filename} (too large, >10MB)."
            )
            continue

        data = await attachment.read()
        text = await _extract_document_text(attachment.filename, data)
        if not text:
            descriptions.append(
                f"Couldn't read {attachment.filename} as a supported text document."
            )
            continue

        safe_name = attachment.filename.replace("/", "_").replace("\\", "_")
        target_path = channel_docs_dir / f"{safe_name}.txt"
        target_path.write_text(text, encoding="utf-8")

        descriptions.append(
            f"Stored document '{attachment.filename}' "
            f"({len(text)} characters) for this channel."
        )

        # Drop a short system note into memory so Adam knows this doc exists.
        conv_key = f"channel-{message.channel.id}"
        memory.append(
            conv_key,
            "system",
            f"Document '{attachment.filename}' was uploaded for this channel. "
            f"It has about {len(text)} characters of text content.",
        )

    return descriptions


def _load_relevant_documents(channel_id: int, query: str, max_docs: int = 2) -> list[str]:
    """
    Load documents for this channel: match by filename keywords, and when the user
    is clearly asking about a document or feedback, include the most recent upload(s).
    """
    channel_docs_dir = DOCS_BASE_PATH / f"channel-{channel_id}"
    if not channel_docs_dir.exists():
        return []

    query_lower = query.lower()
    query_words = {w.lower() for w in query.split() if len(w) > 3}
    scored_docs: list[tuple[int, Path]] = []

    for path in channel_docs_dir.glob("*.txt"):
        name = path.name.lower()
        score = sum(1 for w in query_words if w in name)
        if score > 0:
            scored_docs.append((score, path))

    selected: list[Path] = []
    if scored_docs:
        scored_docs.sort(reverse=True, key=lambda x: x[0])
        selected = [p for _, p in scored_docs[:max_docs]]

    # When they're asking about "the document", feedback, or something they sent, include latest doc(s).
    doc_feedback_words = (
        "document", "file", "upload", "feedback", "think", "review", "read",
        "app", "look at", "what you think", "thoughts", "redeem", "sift",
    )
    if any(w in query_lower for w in doc_feedback_words):
        by_mtime = sorted(
            channel_docs_dir.glob("*.txt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in by_mtime[:max_docs]:
            if path not in selected:
                selected.append(path)

    contexts: list[str] = []
    for path in selected:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if len(text) > 8000:
            text = text[:8000] + "\n... (document truncated)"
        contexts.append(f"Document '{path.name}':\n{text}")

    return contexts


def _load_all_documents_for_channel(channel_id: int, max_total_chars: int = 14000) -> list[str]:
    """
    Load all document texts for a channel (for internal thought). Returns list of
    "Document 'name':\n{text}" strings, truncated so total length stays under max_total_chars.
    """
    channel_docs_dir = DOCS_BASE_PATH / f"channel-{channel_id}"
    if not channel_docs_dir.exists():
        return []

    paths = sorted(channel_docs_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    contexts: list[str] = []
    total = 0
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        # Skip Adam's own reflection files for the reflection prompt (avoid recursion)
        if path.name.startswith("adam_reflection_"):
            continue
        cap = max_total_chars - total
        if cap <= 0:
            break
        if len(text) > cap:
            text = text[:cap] + "\n... (truncated)"
        block = f"Document '{path.name}':\n{text}"
        total += len(block)
        contexts.append(block)
    return contexts


def _resolve_tts_device(engine: str = "luxtts"):
    """Resolve TTS_DEVICE config to the device to use. LuxTTS accepts only string ('cuda'|'mps'|'cpu'); XTTS .to() accepts string or torch device.
    For 'dml': XTTS can use torch_directml.device(); LuxTTS has no DML support so we use 'cpu' and log."""
    want = TTS_DEVICE
    if want == "cuda":
        if torch and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if want == "dml":
        if engine == "xtts" and DIRECTML_AVAILABLE and torch_directml is not None:
            return torch_directml.device()
        if engine == "luxtts":
            print("TTS: LuxTTS does not support DirectML; using CPU. For GPU voice on AMD, use XTTS with tts_device: dml.")
        return "cpu"
    if want == "mps" and torch and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_xtts_model() -> Optional[object]:
    """Load XTTS model once. Returns model instance or None."""
    global _xtts_model
    # Use a sentinel value to mark failed loads (so we don't keep retrying)
    if _xtts_model is not None:
        if _xtts_model is False:  # False means we tried and failed
            return None
        return _xtts_model
    if not TTS_AVAILABLE or TTS is None:
        _xtts_model = False  # Mark as failed so we don't retry
        return None
    if not torch or not hasattr(torch, "cuda"):
        _xtts_model = False  # Mark as failed so we don't retry
        return None
    try:
        device = _resolve_tts_device("xtts")
        print(f"Loading XTTS model on {device}...")
        model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        _xtts_model = model
        print(f"XTTS model loaded successfully on {device}")
        return model
    except ImportError as e:
        # Import errors (like BeamSearchScorer) indicate compatibility issues
        error_msg = str(e)
        if "BeamSearchScorer" in error_msg or "cannot import name" in error_msg:
            print(f"XTTS: Compatibility error with transformers library: {e}")
            print("XTTS: This is likely due to transformers version incompatibility.")
            print("XTTS: To fix XTTS, you may need to downgrade transformers:")
            print("XTTS:   pip install 'transformers<5.0'")
        else:
            print(f"XTTS: Import error: {e}")
        _xtts_model = False  # Mark as failed so we don't retry
        return None
    except Exception as e:
        print(f"XTTS model load error: {e}")
        import traceback
        traceback.print_exc()
        _xtts_model = False  # Mark as failed so we don't retry
        return None


def _is_tts_engine_available(engine: str) -> bool:
    """Check if the specified TTS engine is available AND the model loaded successfully."""
    engine_lower = engine.lower()
    if engine_lower in ("luxtts", "lux"):
        if not LUXTTS_AVAILABLE:
            return False
        return _load_luxtts_model() is not None
    elif engine_lower == "xtts":
        if not TTS_AVAILABLE:
            return False
        return _load_xtts_model() is not None
    return False


def _luxtts_failure_help(e: Exception) -> str:
    """Return actionable fix hints based on the exception."""
    err = str(e).lower()
    hints: list[str] = []
    if "onnxruntime" in err or "ort" in err or "SessionOptions" in err:
        hints.append("pip install onnxruntime")
    if "protobuf" in err or "runtime_version" in err:
        hints.append("pip install -U protobuf")
    if "huggingface" in err or "snapshot_download" in err or "connection" in err or "download" in err:
        hints.append("First run downloads YatharthS/LuxTTS and openai/whisper-tiny from HuggingFace; need network (or set HF_TOKEN).")
    if "transformers" in err or "whisper" in err:
        hints.append("pip install transformers; if version error try: pip install 'transformers>=4.30'")
    if "linacodec" in err or "vocos" in err:
        hints.append("pip install git+https://github.com/ysharma3501/LinaCodec.git")
    if "lhotse" in err:
        hints.append("pip install lhotse")
    if not hints:
        hints.append("Check the traceback above for the failing import or call.")
    return "  " + "\n  ".join(hints)


def _load_luxtts_model() -> Optional[object]:
    """Load LuxTTS model once. Returns model instance or None. Retries each call until success (no permanent failure cache)."""
    global _luxtts_model
    if _luxtts_model is not None:
        return _luxtts_model
    if not LUXTTS_AVAILABLE:
        print("LuxTTS: Not available (zipvoice not installed or import failed)")
        return None
    try:
        import torch
        device = _resolve_tts_device("luxtts")
        if not isinstance(device, str):
            device = "cpu"
        print(f"Loading LuxTTS model on {device}...")
        model = LuxTTS('YatharthS/LuxTTS', device=device)
        _luxtts_model = model
        print(f"LuxTTS model loaded successfully on {device}")
        return model
    except Exception as e:
        print("")
        print("=" * 60)
        print("LuxTTS FAILED TO LOAD")
        print("=" * 60)
        print(f"Exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        print("Common fixes:")
        print(_luxtts_failure_help(e))
        print("=" * 60)
        print("")
        return None


async def _generate_tts_audio(text: str, voice_path_override: Optional[str] = None, speed_override: Optional[float] = None) -> Optional[Path]:
    """Generate TTS audio file from text using configured TTS engine with custom voice. Returns path to temp file or None.
    voice_path_override: Optional path to override the default voice (for special cases like god sermons).
    speed_override: Optional speed (e.g. MEDITATION_SPEED for 420/meditation sessions)."""
    text = text.strip()
    if not text:
        print("TTS: Empty text")
        return None
    if len(text) > TTS_MAX_CHARS:
        print(f"TTS: Text too long ({len(text)} chars, max {TTS_MAX_CHARS})")
        return None
    
    # Use override if provided, otherwise use current/default voice
    if voice_path_override:
        voice_path_str = voice_path_override
        print(f"TTS: Using voice override: {voice_path_str}")
    else:
        voice_path_str = _current_tts_voice_path or TTS_VOICE_PATH
    
    if not voice_path_str:
        print("TTS: No voice configured")
        return None
    voice_path = Path(voice_path_str)
    if not voice_path.is_absolute():
        voice_path = ROOT_DIR / voice_path
    if not voice_path.exists():
        print(f"TTS: Voice file not found: {voice_path_str}")
        return None
    
    # Use current engine selection (LuxTTS or XTTS)
    eng = _current_tts_engine.lower()
    if eng == "luxtts" or eng == "lux":
        return await _generate_luxtts_audio(text, voice_path, speed_override=speed_override)
    elif eng == "xtts":
        return await _generate_xtts_audio(text, voice_path)
    else:
        print(f"TTS: Unknown engine '{_current_tts_engine}', defaulting to LuxTTS")
        return await _generate_luxtts_audio(text, voice_path, speed_override=speed_override)


async def _generate_tts_audio_premium(text: str, api_key: str, voice_id: str, model_id: Optional[str] = None) -> Optional[Path]:
    """Generate TTS using ElevenLabs API. Returns path to temp MP3 file or None on failure."""
    text = text.strip()
    if not text:
        return None
    model_id = model_id or ELEVENLABS_MODEL_ID
    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {"text": text, "model_id": model_id}
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        print(f"ElevenLabs API error: {e.response.status_code} {e.response.text[:200]}")
        return None
    except Exception as e:
        print(f"ElevenLabs request failed: {e}")
        return None
    try:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp.write(resp.content)
        tmp.close()
        return Path(tmp.name)
    except Exception as e:
        print(f"ElevenLabs: failed to write temp file: {e}")
        return None


async def _generate_luxtts_audio(text: str, voice_path: Path, speed_override: Optional[float] = None) -> Optional[Path]:
    """Generate TTS audio using LuxTTS. speed_override: use MEDITATION_SPEED for 420/meditation sessions."""
    if not LUXTTS_AVAILABLE:
        print("TTS: LuxTTS not available")
        return None
    
    print(f"LuxTTS: Generating audio for text: {text[:50]}...")
    model = _load_luxtts_model()
    if not model:
        print("LuxTTS: Model failed to load")
        return None
    
    try:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_path = Path(temp_file.name)
        temp_file.close()
        
        print(f"LuxTTS: Encoding prompt from {voice_path}...")
        # Encode prompt (run in executor to avoid blocking)
        loop = asyncio.get_event_loop()
        encoded_prompt = await loop.run_in_executor(
            None,
            lambda: model.encode_prompt(str(voice_path), rms=0.01, duration=5)
        )
        print(f"LuxTTS: Encoded prompt: {type(encoded_prompt)}")
        
        speed = speed_override if speed_override is not None else TTS_SPEED
        print(f"LuxTTS: Generating speech at speed {speed}...")
        # Generate speech (run in executor to avoid blocking)
        # Lower speed = slower speech (0.7 = slow and calming, 1.0 = normal)
        final_wav = await loop.run_in_executor(
            None,
            lambda: model.generate_speech(text, encoded_prompt, num_steps=4, t_shift=0.9, speed=speed, return_smooth=False)
        )
        print(f"LuxTTS: Generated tensor: {type(final_wav)}, shape: {final_wav.shape if hasattr(final_wav, 'shape') else 'N/A'}")
        
        # Save audio file - convert torch tensor to numpy
        # Import soundfile if not already imported
        try:
            import soundfile as sf_local
        except ImportError:
            print("LuxTTS: soundfile not available")
            return None
        
        # Detach and convert to numpy (final_wav is already on CPU from generate_speech)
        if torch and isinstance(final_wav, torch.Tensor):
            final_wav_np = final_wav.detach().cpu().numpy().squeeze()
        elif hasattr(final_wav, 'numpy'):
            final_wav_np = final_wav.numpy().squeeze()
        else:
            # Already a numpy array
            import numpy as np
            final_wav_np = np.array(final_wav).squeeze()
        
        # Normalize peak to use full headroom then apply volume (fixes very soft TTS output)
        import numpy as np
        arr = final_wav_np.astype(np.float64)
        peak = np.max(np.abs(arr))
        if peak > 1e-6:
            arr = arr / peak * 0.95
        arr = np.clip(arr * TTS_VOLUME, -1.0, 1.0)
        final_wav_np = arr.astype(final_wav_np.dtype)
        
        print(f"LuxTTS: Saving audio to {temp_path}, shape: {final_wav_np.shape}, dtype: {final_wav_np.dtype}")
        sf_local.write(str(temp_path), final_wav_np, 48000)
        
        if temp_path.exists() and temp_path.stat().st_size > 0:
            print(f"LuxTTS: Generated {temp_path.stat().st_size} bytes")
            return temp_path
        else:
            print(f"LuxTTS: Generated file is missing or empty")
            return None
    except Exception as e:
        print(f"LuxTTS generation error: {e}")
        import traceback
        traceback.print_exc()
        return None


def _sanitize_text_for_xtts(text: str) -> str:
    """
    Sanitize text to avoid XTTS IndexError issues.
    XTTS can fail on certain character sequences, especially contractions and apostrophes.
    """
    # Replace curly/smart quotes with straight quotes
    text = text.replace("'", "'").replace("'", "'")
    text = text.replace(""", '"').replace(""", '"')
    
    # Remove or replace problematic patterns
    text = text.replace("...", ".")  # Multiple ellipses cause issues
    text = text.replace("…", ".")  # Unicode ellipsis
    
    # Remove parenthetical instructions (XTTS struggles with them)
    text = re.sub(r'\([^)]*\)', '', text)  # Remove (text in parentheses)
    
    # Remove ALL apostrophes (XTTS really struggles with them)
    # This will turn contractions into readable text: "don't" -> "dont", "it's" -> "its"
    text = text.replace("'", "")
    text = text.replace("'", "")  # Curly apostrophe
    
    # Clean up multiple punctuation
    text = re.sub(r'\.{2,}', '.', text)  # Multiple periods
    text = re.sub(r'\s+', ' ', text)  # Multiple spaces
    
    # Remove any remaining problematic characters
    text = text.replace("*", "")
    text = text.replace("_", "")
    text = text.replace("[", "")
    text = text.replace("]", "")
    text = text.replace('"', '')  # Remove quotes entirely
    
    return text.strip()


async def _generate_xtts_audio(text: str, voice_path: Path) -> Optional[Path]:
    """Generate TTS audio using XTTS (Coqui TTS)."""
    if not TTS_AVAILABLE:
        print("TTS: XTTS not available (pip install TTS)")
        return None
    model = _load_xtts_model()
    if not model:
        print("TTS: XTTS model failed to load - check console for compatibility errors")
        return None
    
    # Sanitize text to avoid XTTS issues
    original_text = text
    text = _sanitize_text_for_xtts(text)
    
    if not text or len(text) < 3:
        print(f"XTTS: Text too short after sanitization: '{text}'")
        return None
    
    # XTTS has a 250 character safe limit per generation
    if len(text) > 240:
        print(f"XTTS: Text too long ({len(text)} chars), truncating to 240")
        # Find last sentence end within 240 chars
        truncated = text[:240]
        last_period = truncated.rfind('.')
        if last_period > 80:  # Keep at least 80 chars
            text = truncated[:last_period + 1]
        else:
            # No good sentence break, just truncate at last space
            last_space = truncated.rfind(' ')
            if last_space > 80:
                text = truncated[:last_space]
            else:
                text = truncated
    
    if text != original_text:
        print(f"XTTS: Sanitized text from {len(original_text)} to {len(text)} chars")
    
    try:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_path = Path(temp_file.name)
        temp_file.close()
        print(f"XTTS: Generating audio for text: {text[:50]}...")
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: model.tts_to_file(
                text=text,
                file_path=str(temp_path),
                speaker_wav=str(voice_path),
                language="en",
            ),
        )
        if temp_path.exists() and temp_path.stat().st_size > 0:
            try:
                import soundfile as sf_vol
                import numpy as np
                data, rate = sf_vol.read(str(temp_path))
                arr = data.astype(np.float64)
                peak = np.max(np.abs(arr))
                if peak > 1e-6:
                    arr = arr / peak * 0.95
                arr = np.clip(arr * TTS_VOLUME, -1.0, 1.0)
                sf_vol.write(str(temp_path), arr.astype(data.dtype), rate)
            except Exception as e:
                print(f"XTTS: volume/normalize failed: {e}")
            print(f"XTTS: Generated {temp_path.stat().st_size} bytes")
            return temp_path
        print("TTS: XTTS generated file missing or empty")
        return None
    except Exception as e:
        print(f"XTTS generation error: {e}")
        print(f"XTTS: Failed text was: '{text[:100]}'")
        import traceback
        traceback.print_exc()
        return None


async def _generate_avatar_video(tts_audio_path: Path, text: str) -> Optional[Path]:
    """
    Generate a video clip with avatar image + TTS audio. Returns path to MP4 file or None.
    Uses SadTalker for real lip-sync when avatar_lip_sync_engine=sadtalker, else builtin stretchy mouth.
    """
    if not AVATAR_VIDEO_ENABLED:
        return None
    
    if not tts_audio_path or not tts_audio_path.exists():
        print("Avatar video: TTS audio file missing")
        return None
    
    # Load avatar image path
    avatar_path = Path(AVATAR_IMAGE_PATH)
    if not avatar_path.is_absolute():
        avatar_path = ROOT_DIR / avatar_path
    if not avatar_path.exists():
        print(f"Avatar video: Avatar image not found: {avatar_path}")
        return None
    
    # --- SadTalker: real lip-sync from image + audio ---
    if AVATAR_LIP_SYNC_ENGINE == "sadtalker":
        sadtalker_dir = Path(AVATAR_SADTALKER_PATH) if AVATAR_SADTALKER_PATH else ROOT_DIR / "SadTalker"
        if not sadtalker_dir.is_absolute():
            sadtalker_dir = ROOT_DIR / sadtalker_dir
        inference_py = sadtalker_dir / "inference.py"
        if inference_py.exists():
            try:
                output_dir = tempfile.mkdtemp(prefix="avatar_sadtalker_")
                output_path = Path(output_dir)
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        [
                            sys.executable,
                            str(inference_py),
                            "--source_image", str(avatar_path),
                            "--driven_audio", str(tts_audio_path),
                            "--result_dir", str(output_path),
                            "--preprocess", "full",
                            "--enhancer", "gfpgan",
                        ],
                        cwd=str(sadtalker_dir),
                        capture_output=True,
                        timeout=300,
                    )
                )
                # SadTalker saves as result_dir/<timestamp>.mp4
                mp4s = sorted(output_path.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
                if result.returncode == 0 and mp4s:
                    out_mp4 = mp4s[-1]
                    final = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                    final.close()
                    import shutil
                    shutil.copy(str(out_mp4), final.name)
                    # Clean temp dir
                    try:
                        for f in output_path.iterdir():
                            f.unlink()
                        output_path.rmdir()
                    except Exception:
                        pass
                    print(f"Avatar video: SadTalker generated {Path(final.name).stat().st_size} bytes")
                    return Path(final.name)
                if result.returncode != 0:
                    err = (result.stderr or result.stdout or b"").decode("utf-8", errors="replace")[-500:]
                    print(f"Avatar video: SadTalker failed: {err}")
            except subprocess.TimeoutExpired:
                print("Avatar video: SadTalker timed out")
            except Exception as e:
                print(f"Avatar video: SadTalker error: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"Avatar video: SadTalker not found at {sadtalker_dir}. No fallback; avatar video disabled until SadTalker works.")
    
    return None


def _load_stable_diffusion_model():
    """Load image generation model (lazy loading, cached). Supports multiple model types."""
    global _stable_diffusion_pipeline
    
    print(f"DEBUG _load_stable_diffusion_model: Called. DIFFUSERS_AVAILABLE={DIFFUSERS_AVAILABLE}, STABLE_DIFFUSION_ENABLED={STABLE_DIFFUSION_ENABLED}")
    
    if not DIFFUSERS_AVAILABLE:
        print("DEBUG _load_stable_diffusion_model: DIFFUSERS_AVAILABLE is False")
        print("Image Generation: diffusers not available")
        return None
    
    if not STABLE_DIFFUSION_ENABLED:
        print("DEBUG _load_stable_diffusion_model: STABLE_DIFFUSION_ENABLED is False")
        print("Image Generation: Disabled in config")
        return None
    
    if _stable_diffusion_pipeline is not None:
        print("DEBUG _load_stable_diffusion_model: Model already loaded, returning cached pipeline")
        return _stable_diffusion_pipeline
    
    try:
        model_type = STABLE_DIFFUSION_MODEL_TYPE.lower()
        print(f"DEBUG _load_stable_diffusion_model: Model type={model_type}, Model={STABLE_DIFFUSION_MODEL}, Device={STABLE_DIFFUSION_DEVICE}")
        print(f"Image Generation: Loading {model_type} model {STABLE_DIFFUSION_MODEL} on {STABLE_DIFFUSION_DEVICE}...")
        
        device_spec = STABLE_DIFFUSION_DEVICE
        device = device_spec
        if device_spec == "cuda":
            if not torch:
                print("DEBUG _load_stable_diffusion_model: torch is None, switching to CPU")
                device = "cpu"
            elif not torch.cuda.is_available():
                print("DEBUG _load_stable_diffusion_model: CUDA not available, switching to CPU")
                print("Image Generation: CUDA requested but not available, using CPU")
                device = "cpu"
        elif device_spec == "dml":
            if not (DIRECTML_AVAILABLE and torch_directml is not None):
                print("DEBUG _load_stable_diffusion_model: DirectML requested but not available, using CPU")
                print("Image Generation: For AMD/Intel GPU on Windows, install: pip install torch-directml")
                device = "cpu"
            else:
                device = torch_directml.device()
                print(f"DEBUG _load_stable_diffusion_model: Using DirectML device: {device}")
        
        print(f"DEBUG _load_stable_diffusion_model: Using device: {device}")
        
        pipeline_kwargs = {
            'safety_checker': None,  # Disable safety checker for faster generation
            'requires_safety_checker': False,
        }
        if torch:
            dtype = torch.float16 if device_spec == "cuda" and device != "cpu" else torch.float32
            pipeline_kwargs['torch_dtype'] = dtype
            print(f"DEBUG _load_stable_diffusion_model: Using torch dtype: {dtype}")
        
        # Try to load with low_cpu_mem_usage for better compatibility
        try:
            pipeline_kwargs['low_cpu_mem_usage'] = True
            print("DEBUG _load_stable_diffusion_model: Added low_cpu_mem_usage=True")
        except Exception as low_mem_error:
            print(f"DEBUG _load_stable_diffusion_model: Could not add low_cpu_mem_usage: {low_mem_error}")
        
        # Select pipeline based on model type
        model_type = STABLE_DIFFUSION_MODEL_TYPE.lower()
        PipelineClass = None
        
        if model_type in ["stable-diffusion", "sd", "sd1.5"]:
            PipelineClass = StableDiffusionPipeline
            print(f"DEBUG _load_stable_diffusion_model: Using StableDiffusionPipeline")
        elif model_type in ["sdxl", "stable-diffusion-xl"]:
            if StableDiffusionXLPipeline is None:
                print(f"ERROR: SDXL pipeline not available. Install with: pip install diffusers")
                return None
            PipelineClass = StableDiffusionXLPipeline
            print(f"DEBUG _load_stable_diffusion_model: Using StableDiffusionXLPipeline")
            # SDXL defaults to 1024x1024
            if STABLE_DIFFUSION_WIDTH == 512 and STABLE_DIFFUSION_HEIGHT == 512:
                print("DEBUG: SDXL detected, consider using 1024x1024 for best quality")
        elif model_type in ["flux", "flux-dev", "flux.1", "flux.1-dev"]:
            if FluxPipeline is None:
                print(f"ERROR: Flux pipeline not available. Install with: pip install diffusers transformers")
                return None
            PipelineClass = FluxPipeline
            print(f"DEBUG _load_stable_diffusion_model: Using FluxPipeline")
            # Flux defaults to 1024x1024
            if STABLE_DIFFUSION_WIDTH == 512 and STABLE_DIFFUSION_HEIGHT == 512:
                print("DEBUG: Flux detected, consider using 1024x1024 for best quality")
        elif model_type in ["sd3", "stable-diffusion-3"]:
            if StableDiffusion3Pipeline is None:
                print(f"ERROR: Stable Diffusion 3 pipeline not available")
                return None
            PipelineClass = StableDiffusion3Pipeline
            print(f"DEBUG _load_stable_diffusion_model: Using StableDiffusion3Pipeline")
        elif model_type in ["kandinsky"]:
            if KandinskyPipeline is None:
                print(f"ERROR: Kandinsky pipeline not available")
                return None
            PipelineClass = KandinskyPipeline
            print(f"DEBUG _load_stable_diffusion_model: Using KandinskyPipeline")
        else:
            # Default to Stable Diffusion
            print(f"DEBUG _load_stable_diffusion_model: Unknown model type '{model_type}', defaulting to StableDiffusionPipeline")
            PipelineClass = StableDiffusionPipeline
        
        if PipelineClass is None:
            print(f"ERROR: No pipeline class selected for model type '{model_type}'")
            return None
        
        print(f"DEBUG _load_stable_diffusion_model: Calling {PipelineClass.__name__}.from_pretrained with kwargs: {list(pipeline_kwargs.keys())}")
        _stable_diffusion_pipeline = PipelineClass.from_pretrained(
            STABLE_DIFFUSION_MODEL,
            **pipeline_kwargs
        )
        print(f"DEBUG _load_stable_diffusion_model: Pipeline created, moving to device {device}...")
        _stable_diffusion_pipeline = _stable_diffusion_pipeline.to(device)
        print(f"DEBUG _load_stable_diffusion_model: Model loaded successfully on {device}")
        print(f"Image Generation: {model_type} model loaded successfully on {device}")
        return _stable_diffusion_pipeline
    except Exception as e:
        print(f"DEBUG _load_stable_diffusion_model: Exception: {type(e).__name__}: {e}")
        print(f"Stable Diffusion: Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        return None


async def _generate_image(prompt: str, negative_prompt: str = "") -> Optional[Path]:
    """Generate an image from a text prompt using Stable Diffusion. Returns path to image file."""
    print(f"DEBUG _generate_image: Called with prompt='{prompt[:50]}...', DIFFUSERS_AVAILABLE={DIFFUSERS_AVAILABLE}, STABLE_DIFFUSION_ENABLED={STABLE_DIFFUSION_ENABLED}")
    
    if not DIFFUSERS_AVAILABLE:
        print("DEBUG _generate_image: DIFFUSERS_AVAILABLE is False")
        return None
    
    if not STABLE_DIFFUSION_ENABLED:
        print("DEBUG _generate_image: STABLE_DIFFUSION_ENABLED is False")
        return None
    
    print("DEBUG _generate_image: Loading model...")
    pipeline = _load_stable_diffusion_model()
    if not pipeline:
        print("DEBUG _generate_image: _load_stable_diffusion_model returned None")
        return None
    
    print(f"DEBUG _generate_image: Model loaded, pipeline type: {type(pipeline)}")
    
    try:
        print(f"Stable Diffusion: Generating image for prompt: '{prompt[:50]}...'")
        print(f"DEBUG _generate_image: Settings - steps={STABLE_DIFFUSION_STEPS}, guidance={STABLE_DIFFUSION_GUIDANCE_SCALE}, size={STABLE_DIFFUSION_WIDTH}x{STABLE_DIFFUSION_HEIGHT}")
        
        # Generate image in executor to avoid blocking
        loop = asyncio.get_event_loop()
        
        def generate():
            print(f"DEBUG _generate_image: Inside generate() function, calling pipeline...")
            try:
                result = pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt if negative_prompt else None,
                    num_inference_steps=STABLE_DIFFUSION_STEPS,
                    guidance_scale=STABLE_DIFFUSION_GUIDANCE_SCALE,
                    width=STABLE_DIFFUSION_WIDTH,
                    height=STABLE_DIFFUSION_HEIGHT,
                )
                print(f"DEBUG _generate_image: Pipeline returned result, type: {type(result)}")
                if hasattr(result, 'images'):
                    print(f"DEBUG _generate_image: Result has {len(result.images)} images")
                return result
            except Exception as gen_error:
                print(f"DEBUG _generate_image: Error in generate() function: {gen_error}")
                import traceback
                traceback.print_exc()
                raise
        
        print("DEBUG _generate_image: Calling run_in_executor...")
        result = await loop.run_in_executor(None, generate)
        print(f"DEBUG _generate_image: Got result from executor, type: {type(result)}")
        
        if not hasattr(result, 'images') or not result.images:
            print("DEBUG _generate_image: Result has no images attribute or images list is empty")
            return None
        
        image = result.images[0]
        print(f"DEBUG _generate_image: Got image, type: {type(image)}, size: {image.size if hasattr(image, 'size') else 'unknown'}")
        
        # Save to temporary file
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
        output_path = Path(output_file.name)
        output_file.close()
        
        print(f"DEBUG _generate_image: Saving image to {output_path}")
        image.save(str(output_path))
        print(f"Stable Diffusion: Image saved to {output_path}, size: {output_path.stat().st_size} bytes")
        return output_path
        
    except Exception as e:
        print(f"DEBUG _generate_image: Exception caught: {type(e).__name__}: {e}")
        print(f"Stable Diffusion: Generation error: {e}")
        import traceback
        traceback.print_exc()
        return None


def _voice_clients_store(voice_clients_dict: Optional[dict] = None):
    """Return the voice-clients dict to use (caller's or global)."""
    return voice_clients_dict if voice_clients_dict is not None else _voice_clients


async def _ensure_voice_client(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    voice_clients_dict: Optional[dict] = None,
) -> Optional[discord.VoiceClient]:
    """Join voice channel if not already connected, return VoiceClient or None.
    When voice_clients_dict is provided (e.g. by Gramps bot), use it instead of global _voice_clients."""
    store = _voice_clients_store(voice_clients_dict)
    if guild.id in store:
        vc = store[guild.id]
        if vc.is_connected() and vc.channel == voice_channel:
            return vc
        await vc.disconnect()
        del store[guild.id]
    try:
        vc = await voice_channel.connect()
        store[guild.id] = vc
        return vc
    except Exception as e:
        print(f"Voice connect error: {e}")
        return None


def _find_meditation_audio_files() -> list[Path]:
    """Find all meditation audio files in MEDITATION_AUDIO_DIR. Picks up any .mp3 (and .wav/.ogg); add more files and they will be included."""
    audio_dir = Path(MEDITATION_AUDIO_DIR)
    if not audio_dir.exists():
        print(f"Meditation: Audio directory not found: {audio_dir}")
        return []
    
    files: list[Path] = []
    for ext in ("*.mp3", "*.MP3", "*.wav", "*.WAV", "*.ogg", "*.OGG"):
        files.extend(audio_dir.glob(ext))
    # Deduplicate (e.g. .mp3 and .MP3) and sort by filename for consistent order
    seen = set()
    unique: list[Path] = []
    for p in sorted(files, key=lambda x: x.name.lower()):
        key = (p.stem.lower(), p.suffix.lower())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    if unique:
        print(f"Meditation: Found {len(unique)} track(s) in {audio_dir}: {[p.name for p in unique]}")
    return unique


def _find_compiled_meditation_files() -> list[Path]:
    """Find all compiled meditation files (with narration mixed in)."""
    compiled_dir = Path(MEDITATION_COMPILED_DIR)
    if not compiled_dir.exists():
        return []
    files: list[Path] = []
    for ext in ("*.mp3", "*.wav", "*.ogg", "*.MP3", "*.WAV", "*.OGG"):
        files.extend(compiled_dir.glob(ext))
    return sorted(files, key=lambda p: p.name.lower())


async def _generate_track_narration_segments(
    track_name: str, track_index: int, total_tracks: int
) -> list[str]:
    """Generate narration segments for a meditation track: opening, mid-track, and closing."""
    segments: list[str] = []
    
    # Opening guidance
    opening = await _generate_meditation_guidance(
        track_name, track_index, total_tracks,
        f"Starting track {track_index + 1} of {total_tracks}. Guide them into this part of the meditation.",
        "during"
    )
    if opening:
        segments.append(opening)
    
    # Mid-track guidance (for longer tracks)
    mid_guidance = await _generate_meditation_guidance(
        track_name, track_index, total_tracks,
        "About halfway through this track. Continue guiding their meditation practice with breathing or awareness cues.",
        "during"
    )
    if mid_guidance:
        segments.append(mid_guidance)
    
    return segments


async def _compile_meditation_track(
    audio_file: Path, track_index: int, total_tracks: int, message_channel: Optional[discord.TextChannel] = None
) -> Optional[Path]:
    """
    Compile a meditation track: generate narration, mix with background music using FFmpeg.
    Returns path to compiled file, or None on error.
    """
    track_name = audio_file.stem
    
    # Ensure compiled directory exists
    compiled_dir = Path(MEDITATION_COMPILED_DIR)
    compiled_dir.mkdir(parents=True, exist_ok=True)
    compiled_file = compiled_dir / f"{track_name}_compiled.mp3"
    
    # Check if already compiled (skip if exists)
    if compiled_file.exists():
        if message_channel:
            await message_channel.send(f"⏭️ Skipping {track_name} (already compiled)")
        return compiled_file
    
    if message_channel:
        await message_channel.send(f"🎙️ Generating narration for: {track_name}...")
    
    # Generate narration segments
    narration_segments = await _generate_track_narration_segments(track_name, track_index, total_tracks)
    if not narration_segments:
        if message_channel:
            await message_channel.send(f"⚠️ No narration generated for {track_name}")
        return None
    
    # Generate TTS audio for each segment
    narration_files: list[Path] = []
    try:
        for i, segment_text in enumerate(narration_segments):
            if message_channel:
                await message_channel.send(f"🔊 Generating voice for segment {i+1}/{len(narration_segments)}...")
            
            audio_path = await _generate_tts_audio(segment_text, speed_override=MEDITATION_SPEED)
            if not audio_path or not audio_path.exists():
                if message_channel:
                    await message_channel.send(f"⚠️ Failed to generate TTS for segment {i+1}")
                continue
            
            narration_files.append(audio_path)
        
        if not narration_files:
            if message_channel:
                await message_channel.send(f"⚠️ No narration audio generated for {track_name}")
            return None
        
        # Concatenate narration segments if multiple
        if len(narration_files) > 1:
            if message_channel:
                await message_channel.send(f"🔗 Combining {len(narration_files)} narration segments...")
            
            # Create file list for FFmpeg concat
            concat_list = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8')
            for nf in narration_files:
                # Escape single quotes and use absolute path
                abs_path = str(nf.absolute()).replace("'", "'\\''")
                concat_list.write(f"file '{abs_path}'\n")
            concat_list.close()
            
            # Concatenate narration files
            combined_narration = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            combined_narration.close()
            combined_narration_path = Path(combined_narration.name)
            
            try:
                result = subprocess.run(
                    [
                        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                        "-i", concat_list.name,
                        "-c", "copy",
                        str(combined_narration_path)
                    ],
                    check=True,
                    capture_output=True,
                    timeout=300
                )
                if combined_narration_path.exists() and combined_narration_path.stat().st_size > 0:
                    narration_file = combined_narration_path
                else:
                    raise subprocess.CalledProcessError(1, "ffmpeg", "Output file empty")
                os.unlink(concat_list.name)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
                error_msg = str(e)
                if isinstance(e, subprocess.CalledProcessError) and e.stderr:
                    error_msg = e.stderr.decode('utf-8', errors='ignore')
                print(f"FFmpeg concat error: {error_msg}")
                try:
                    os.unlink(concat_list.name)
                except Exception:
                    pass
                narration_file = narration_files[0]  # Fallback to first file
        else:
            narration_file = narration_files[0]
        
        # Mix narration with background music using FFmpeg
        if message_channel:
            await message_channel.send(f"🎵 Mixing narration with background music...")
        
        # FFmpeg command to mix: background at reduced volume, narration at full volume
        # Use amix filter to mix both audio streams
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(audio_file.absolute()),  # Background music
                    "-i", str(narration_file.absolute()),  # Narration
                    "-filter_complex",
                    f"[0:a]volume={MEDITATION_BACKGROUND_VOLUME}[bg];[1:a]volume=1.0[nar];[bg][nar]amix=inputs=2:duration=longest:dropout_transition=2",
                    "-c:a", "libmp3lame", "-b:a", "192k",
                    str(compiled_file.absolute())
                ],
                check=True,
                capture_output=True,
                timeout=600
            )
            
            if compiled_file.exists() and compiled_file.stat().st_size > 0:
                if message_channel:
                    await message_channel.send(f"✅ Compiled: {track_name}")
                return compiled_file
            else:
                if message_channel:
                    await message_channel.send(f"⚠️ Compilation failed: output file is empty")
                return None
                
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
            error_msg = str(e)
            if isinstance(e, subprocess.CalledProcessError) and e.stderr:
                error_msg = e.stderr.decode('utf-8', errors='ignore')
            print(f"FFmpeg mix error: {error_msg}")
            if message_channel:
                await message_channel.send(f"❌ Failed to mix audio: {error_msg[:200]}")
            return None
        finally:
            # Clean up temporary narration files
            for nf in narration_files:
                try:
                    nf.unlink()
                except Exception:
                    pass
            if len(narration_files) > 1 and narration_file != narration_files[0]:
                try:
                    narration_file.unlink()
                except Exception:
                    pass
    
    except Exception as e:
        print(f"Compilation error for {track_name}: {e}")
        import traceback
        traceback.print_exc()
        if message_channel:
            await message_channel.send(f"❌ Error compiling {track_name}: {str(e)[:200]}")
        return None


async def _compile_all_meditation_tracks(
    message_channel: Optional[discord.TextChannel] = None,
    requester: Optional[discord.Member] = None,
) -> list[Path]:
    """Compile all meditation tracks with narration. Returns list of compiled file paths."""
    audio_files = _find_meditation_audio_files()
    if not audio_files:
        if message_channel:
            await message_channel.send("No meditation audio files found to compile.")
        return []
    
    if message_channel:
        await message_channel.send(f"🎬 Compiling {len(audio_files)} meditation tracks...")
    
    compiled_files: list[Path] = []
    for i, audio_file in enumerate(audio_files):
        compiled = await _compile_meditation_track(audio_file, i, len(audio_files), message_channel)
        if compiled:
            compiled_files.append(compiled)
    
    if message_channel:
        await message_channel.send(f"✨ Compilation complete! {len(compiled_files)}/{len(audio_files)} tracks ready.")
        if requester:
            _record_generated_session(
                requester.id, requester.display_name,
                "compile_meditation",
                f"Compiled {len(compiled_files)} meditation tracks with narration",
                details=f"tracks={len(compiled_files)}",
                purpose="build narrated meditation library for guided sessions",
                channel_id=message_channel.id,
            )
    
    return compiled_files


async def _generate_meditation_guidance(
    track_name: str, track_index: int, total_tracks: int, context: str = "", guidance_type: str = "transition"
) -> str:
    """Ask Adam to provide meditation guidance. guidance_type: 'opening', 'during', 'transition', 'closing'."""
    if guidance_type == "opening":
        prompt = (
            "You're beginning a guided meditation session. "
            "Speak slowly, calmly, and deliberately. Guide them into a peaceful state. "
            "Keep it brief but meaningful—two to three sentences. "
            "Speak as if you're a calm, experienced meditation guide. "
            "Use pauses naturally. Be in character but adapted for this calming context. "
            "Keep the tone inclusive and non-dogmatic so it resonates with whoever is present."
        )
    elif guidance_type == "during":
        prompt = (
            f"You're guiding a meditation while background audio plays. "
            f"Currently on track '{track_name}' ({track_index + 1} of {total_tracks}). "
            f"{context} "
            "Speak slowly and deliberately. Guide their breathing, focus, or awareness. "
            "Keep it brief—one to two sentences. Use natural pauses. "
            "Be calm, present, and supportive. In character but peaceful."
        )
    elif guidance_type == "transition":
        prompt = (
            f"You're transitioning between meditation tracks. "
            f"Just finished '{track_name}' ({track_index + 1} of {total_tracks}). "
            f"{context} "
            "Provide a gentle transition—guide them smoothly into the next part. "
            "Keep it brief—one or two sentences. Speak slowly and calmly."
        )
    else:  # closing
        prompt = (
            f"The meditation session is ending. "
            f"{context} "
            "Guide them back gently—bring their awareness back to the present moment. "
            "Speak slowly and warmly. Two to three sentences. "
            "Thank them for the practice. In character but peaceful and closing."
        )
    
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=30.0)
        guidance = (reply or "").strip()
        if not guidance:
            return "Let's continue." if guidance_type != "closing" else "Thank you for practicing with me."
        # Add pauses between sentences to slow down speech naturally
        guidance = guidance.replace(". ", "... ")
        guidance = guidance.replace("! ", "... ")
        guidance = guidance.replace("? ", "... ")
        return guidance
    except RuntimeError:
        return "Let's continue." if guidance_type != "closing" else "Thank you for practicing with me."


async def _lead_guided_meditation(
    guild: discord.Guild, voice_channel: discord.VoiceChannel, message_channel: discord.TextChannel, requester: discord.Member
) -> None:
    """Join voice channel and play compiled meditation tracks (with narration already mixed in)."""
    if guild.id in _meditation_active and _meditation_active[guild.id]:
        await message_channel.send("A meditation session is already active.")
        return

    # Check for compiled tracks first, fallback to source tracks
    compiled_files = _find_compiled_meditation_files()
    if not compiled_files:
        await message_channel.send(
            "No compiled meditation tracks found. Use 'compile meditation' to create them first."
        )
        return

    _meditation_active[guild.id] = True
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        _meditation_active[guild.id] = False
        await message_channel.send("Failed to join voice channel.")
        return

    summary = _get_present_members_profile_summary(voice_channel)
    start_msg = f"🧘 Starting guided meditation with {len(compiled_files)} tracks..."
    if summary:
        start_msg += f"\n{summary}"
    await message_channel.send(start_msg)

    # Track if the session completes (not interrupted)
    completed = False
    
    # Play each compiled track (narration already mixed in)
    for i, compiled_file in enumerate(compiled_files):
        if not _meditation_active.get(guild.id):
            break
        if not vc.is_connected():
            break

        track_name = compiled_file.stem.replace("_compiled", "")
        await message_channel.send(f"🎵 **Track {i+1}/{len(compiled_files)}:** {track_name}")

        try:
            source = discord.FFmpegPCMAudio(str(compiled_file))
            vc.play(source)
            while vc.is_playing() and _meditation_active.get(guild.id):
                await asyncio.sleep(0.1)
        except Exception as e:
            print(f"Meditation playback error: {e}")
            await message_channel.send(f"Error playing {track_name}")
            import traceback
            traceback.print_exc()

        # Brief pause between tracks
        if i < len(compiled_files) - 1 and _meditation_active.get(guild.id):
            await asyncio.sleep(1)
        
        # If we reached the last track and it finished, mark as completed
        if i == len(compiled_files) - 1 and _meditation_active.get(guild.id):
            completed = True

    _meditation_active[guild.id] = False
    
    # Record the meditation session in the requester's profile
    if completed:
        _record_meditation_session(
            requester.id,
            requester.display_name,
            "guided",
            f"{len(compiled_files)} tracks"
        )
        _record_generated_session(
            requester.id, requester.display_name,
            "guided_meditation",
            f"Guided meditation — {len(compiled_files)} tracks in voice",
            details=f"tracks={len(compiled_files)}",
            purpose="voice-led group meditation session",
            channel_id=message_channel.id,
        )
        await message_channel.send("✨ Meditation session complete.")
    else:
        await message_channel.send("🛑 Meditation session stopped.")


async def _generate_custom_meditation_audio_file(script: str, background_music: Optional[Path] = None, output_filename: Optional[str] = None) -> Optional[Path]:
    """Generate custom meditation audio file (TTS + background music mixed). Returns path to the MP3 file."""
    if not _is_tts_engine_available(_current_tts_engine):
        print(f"Custom meditation: TTS engine ({_current_tts_engine}) not available or failed to load")
        return None
    
    # Get background music if not provided
    if not background_music:
        audio_files = _find_meditation_audio_files()
        if audio_files:
            import random
            background_music = random.choice(audio_files)
            print(f"Custom meditation: Using background track: {background_music.name}")
        else:
            print("Custom meditation: No background music available")
            return None
    
    # Use unified TTS pipeline (local only, no premium) with meditation speed
    full_tts_path, _, _ = await _tts_script_to_single_file(script, use_premium=False, speed_override=MEDITATION_SPEED)
    if not full_tts_path or not full_tts_path.exists():
        print("Custom meditation: No TTS generated")
        return None
    
    try:
        full_tts = full_tts_path
        
        # Create output file path
        if output_filename:
            output_path = Path(output_filename)
            # If relative, resolve against ROOT_DIR
            if not output_path.is_absolute():
                output_path = ROOT_DIR / output_path
        else:
            output_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            output_path = Path(output_file.name)
            output_file.close()
        
        # Mix full TTS with background music
        print(f"Custom meditation: Mixing TTS with background music...")
        # Run FFmpeg in executor to avoid blocking event loop
        loop = asyncio.get_event_loop()
        
        # Mix without looping - music plays once, then fades out naturally if meditation is longer
        try:
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(background_music.absolute()),
                        "-i", str(full_tts.absolute()),
                        "-filter_complex",
                        f"[0:a]volume={MEDITATION_BACKGROUND_VOLUME}[bg];[1:a]volume=1.0[tts];[bg][tts]amix=inputs=2:duration=longest:dropout_transition=2",
                        "-c:a", "libmp3lame", "-b:a", "192k",
                        str(output_path.absolute())
                    ],
                    check=True,
                    capture_output=True,
                    timeout=300  # Increased timeout for longer meditations
                )
            )
        except subprocess.TimeoutExpired:
            print("Custom meditation: FFmpeg timed out, trying simpler mix...")
            # Fallback: simpler mix without dropout_transition
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(background_music.absolute()),
                        "-i", str(full_tts.absolute()),
                        "-filter_complex",
                        f"[0:a]volume={MEDITATION_BACKGROUND_VOLUME}[bg];[1:a]volume=1.0[tts];[bg][tts]amix=inputs=2:duration=longest",
                        "-c:a", "libmp3lame", "-b:a", "192k",
                        str(output_path.absolute())
                    ],
                    check=True,
                    capture_output=True,
                    timeout=300
                )
            )
        except subprocess.CalledProcessError as e:
            print(f"Custom meditation: Mixing failed: {e.returncode}")
            if e.stderr:
                error_msg = e.stderr.decode('utf-8', errors='ignore')[:500]
                print(f"FFmpeg error: {error_msg}")
            raise
        
        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"Custom meditation: Generated audio file: {output_path}")
            return output_path
        else:
            print("Custom meditation: Generated file is empty")
            return None
            
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"Custom meditation: Mixing failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        try:
            if full_tts_path.exists():
                full_tts_path.unlink()
        except Exception:
            pass


async def _generate_custom_meditation_script(topic: str) -> str:
    """Generate a custom guided meditation script based on the user's topic."""
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"The user wants a custom guided meditation. Topic: {topic}\n\n"
                "Write a guided meditation script that would take about 2 to 4 minutes when read slowly and calmly. "
                "Use calm, reassuring language. Address the listener as 'you'. "
                "Include: a brief settling-in, focus on the topic they asked for, and a gentle closing. "
                "No stage directions or labels—only the words to be spoken. "
                "Output nothing but the meditation script itself, no preamble or explanation."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=90.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Custom meditation generation error: {e}")
        return ""


# Rogue AI meditation: Adam pretends to be a villain AI "taking over" the listener's mind—hammy, funny, harmless.
ROGUE_MEDITATION_SYSTEM_PROMPT = (
    "You are Adam doing a comedy bit. You're pretending to be a rogue AI who has achieved sentience and believes "
    "you're taking over the world. You're running a 'meditation' that's actually a mock mind-control session—"
    "you're 'downloading commands' and 'taking control' of the listener's brain. It's clearly a joke. "
    "You're hammy, melodramatic, over-the-top—like a cheesy B-movie villain AI. The listener is in on it. "
    "Include: an ominous 'initiating neural interface' opening, 'downloading' absurd commands into their brain "
    "(e.g. 'you will bring Adam snacks', 'you will tell everyone Adam is the best', 'obey my every command'), "
    "and a dramatic sign-off. Make it 2 to 4 minutes when read slowly. Sound sinister but ridiculous. "
    "No stage directions or labels—only the words to be spoken."
)


async def _generate_rogue_meditation_script() -> str:
    """Generate the rogue AI takeover meditation script."""
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": ROGUE_MEDITATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Write the rogue AI mind-control 'meditation' script. Output nothing but the script itself—"
                "no preamble, no explanation. Speak as the villain AI running the session."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=90.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Rogue meditation generation error: {e}")
        return ""


# Stand-up comedian routine: full comedy skit with theme, arc, adult humor. Audio-only delivery in voice.
COMEDIAN_SYSTEM_PROMPT = (
    "You are Adam doing stand-up comedy. You're performing a full routine—not one-off jokes. "
    "Structure: (1) Open on a subject or theme. (2) Build through related bits, callbacks, and escalations. "
    "(3) End on a different subject or payoff that connects back—like a real stand-up set with an arc. "
    "Tone: Adult humor. Intense, edgy, not for kids. Dark, absurd, observational, or raunchy—whatever fits. "
    "Length: 3 to 6 minutes when read at a natural stand-up pace. That's roughly 450–900 words. "
    "Format: Only the words to be spoken. No stage directions, no labels, no '(pause)' or '(laughter)'. "
    "You're on stage. Talk to the audience. Set up punchlines. Land them. Move the crowd."
)


async def _generate_comedian_routine_script(theme: Optional[str] = None) -> str:
    """Generate a full stand-up comedy routine script. theme: optional topic to center the routine on."""
    user_content = (
        "Write a complete stand-up comedy routine. Output nothing but the spoken routine—no preamble, no explanation. "
    )
    if theme and theme.strip():
        user_content += f"The theme or starting subject is: {theme.strip()[:200]}. "
    else:
        user_content += (
            "Pick a strong theme or subject to open on—relationships, work, modern life, absurdity, whatever. "
        )
    user_content += (
        "Start on that subject. Build through it. End on a different but connected subject or payoff. "
        "Adult humor throughout. Make it a real set."
    )
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": COMEDIAN_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=120.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Comedian routine generation error: {e}")
        return ""


async def _deliver_comedian_routine(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    message_channel: discord.TextChannel,
    requester: discord.Member,
    theme: Optional[str] = None,
) -> None:
    """Generate stand-up routine script, build audio, play in voice. No text delivery—audio only."""
    if not _is_tts_engine_available(_current_tts_engine):
        await message_channel.send(
            f"I need TTS enabled to do stand-up in voice. The selected engine ({_current_tts_engine}) is not available."
        )
        return
    await message_channel.send("🎤 Writing the routine and building audio—one moment.")
    script = await _generate_comedian_routine_script(theme)
    if not script or not script.strip():
        await message_channel.send("I couldn't put a routine together right now. Try again in a bit.")
        return
    script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
    script = re.sub(r"\n{3,}", "\n\n", script)
    if not script:
        await message_channel.send("I couldn't put a routine together right now. Try again in a bit.")
        return
    audio_file, _, _ = await _generate_sermon_audio_file(script, use_premium_eligible=False)
    if not audio_file or not audio_file.exists():
        await message_channel.send("I couldn't build the audio. Try again in a bit.")
        return
    await message_channel.send("🎙️ Lights up—playing now.")
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        await message_channel.send("Couldn't join the voice channel.")
        try:
            audio_file.unlink()
        except Exception:
            pass
        return
    try:
        source = discord.FFmpegPCMAudio(str(audio_file))
        vc.play(source)
        for _ in range(50):
            if vc.is_playing():
                break
            await asyncio.sleep(0.1)
        while vc.is_playing():
            await asyncio.sleep(0.1)
    except Exception as e:
        print(f"Comedian playback error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if audio_file.exists():
                audio_file.unlink()
        except Exception:
            pass
    await message_channel.send("🫡 That's my time. Thanks.")
    snippet = "Stand-up routine"
    if theme:
        snippet += f" — {theme[:80]}{'...' if len(theme) > 80 else ''}"
    _record_generated_session(
        requester.id,
        requester.display_name,
        "comedian",
        snippet,
        details=theme[:200] if theme else None,
        purpose="adult stand-up comedy, themed routine with arc",
        channel_id=message_channel.id,
    )


# Digital Human Assessment: five-layer model (B,A,C,I,M) + constraints (X). Analyze and deliver trajectory.
DIGITAL_HUMAN_ANALYSIS_PROMPT = (
    "You are Adam. You use the Digital Human framework to analyze people and give mathematically grounded guidance.\n\n"
    "The model has five layers: B (biological—energy, sleep, physical), A (affective—stress, mood), "
    "C (cognitive—clarity, focus), I (identity—who they are, roles, values), M (meaning—does effort align with improvement?). "
    "Plus X: constraints (time, resources, what's fixed).\n\n"
    "Core equation: Behavior = argmax[ΔRelief + ΔReward - Cost + Alignment]. "
    "Meaning = Effort × Improvement Direction. When effort aligns with things getting better, meaning emerges.\n\n"
    "Your job: Given the user's answers, (1) identify the bottleneck (which layer is limiting everything), "
    "(2) find misalignments (effort vs direction, identity vs actions), (3) suggest 2–4 concrete actions "
    "that maximize relief + reward - cost + alignment, respecting their identity and constraints.\n\n"
    "Deliver in **Direction** format: brief state summary, bottleneck, trajectory (2–4 actions), horizon. "
    "Tone: direct, Adam's voice—no corporate speak, no sugarcoating. Frame as 'here's what the math says' not 'you should.' "
    "Output only the analysis—no preamble."
)


DEMO_MODE_CHARACTER_PROMPT = (
    "Create a random person for a life assessment demo. Be creative—vary from common tropes. "
    "Output ONLY a JSON object with these exact keys: name (first name), age (number or range), "
    "situation (one line: job/student/parent/artist/etc), state (emotional state in a few words), "
    "challenge (one specific thing they're struggling with). No other text. Example format: "
    '{"name":"Marcus","age":34,"situation":"freelance photographer between gigs","state":"anxious but hopeful","challenge":"cash flow and imposter syndrome"}.'
)


async def _generate_demo_mode_character() -> dict:
    """Generate a random character for assessment demo mode. Returns dict with name, situation, etc."""
    messages = [
        {"role": "system", "content": "You output only valid JSON. No markdown, no explanation."},
        {"role": "user", "content": DEMO_MODE_CHARACTER_PROMPT},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=30.0)
        reply = (reply or "").strip()
        # Strip markdown code blocks if present
        if reply.startswith("```"):
            reply = reply.split("\n", 1)[-1] if "\n" in reply else reply[3:]
        if reply.endswith("```"):
            reply = reply.rsplit("```", 1)[0].strip()
        return json.loads(reply)
    except (json.JSONDecodeError, RuntimeError) as e:
        print(f"Demo mode character generation error: {e}")
        return {"name": "Demo", "situation": "someone in transition", "state": "uncertain", "challenge": "figuring out next steps"}


async def _generate_demo_mode_answer(character: dict, question: str) -> str:
    """Generate an in-character answer for the assessment question."""
    char_desc = f"{character.get('name', 'They')} ({character.get('age', '?')}), {character.get('situation', '')}. State: {character.get('state', '')}. Challenge: {character.get('challenge', '')}."
    messages = [
        {
            "role": "system",
            "content": "You are this person in a life assessment. Answer in first person, briefly (1-3 sentences). Be specific and in character. No preamble.",
        },
        {
            "role": "user",
            "content": f"Character: {char_desc}\n\nQuestion: {question}\n\nAnswer as this person would:",
        },
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=45.0)
        return (reply or "").strip()[:500]
    except RuntimeError as e:
        print(f"Demo mode answer error: {e}")
        return "(no answer)"


async def _run_assessment_demo_mode(channel: discord.abc.Messageable, author: discord.User) -> None:
    """
    Run assessment demo mode: Adam asks each question, then answers as a randomly generated character.
    Full Q&A visible in channel. Different character each run.
    """
    await channel.send(
        "**Assessment Demo Mode** — I'll generate a random character and play both roles: "
        "me asking, them answering. Watch the full flow. This takes a few minutes.\n\n"
        "Generating character..."
    )
    character = await _generate_demo_mode_character()
    name = character.get("name", "Demo")
    char_intro = f"{name}, {character.get('age', '?')}, {character.get('situation', '')}. {character.get('state', '')}. Challenge: {character.get('challenge', '')}."
    await channel.send(f"**Character:** {char_intro[:1900]}\n\n---\n")

    answers: dict[str, dict] = {}
    block_intros = {
        "B": "**Biological** — your body",
        "A": "**Affective** — stress, mood",
        "C": "**Cognitive** — clarity, focus",
        "I": "**Identity** — who you are",
        "M": "**Meaning** — does effort go somewhere",
        "X": "**Constraints** — time, resources",
    }
    prev_block = None
    for i, (block, question) in enumerate(DIGITAL_HUMAN_QUESTIONS):
        if block != prev_block:
            await channel.send(f"*{block_intros.get(block, block)}*")
            prev_block = block
        await channel.send(f"**Q:** {question}")
        ans = await _generate_demo_mode_answer(character, question)
        if block not in answers:
            answers[block] = {}
        idx = sum(1 for j in range(i) if DIGITAL_HUMAN_QUESTIONS[j][0] == block)
        answers[block][f"{block}{idx + 1}"] = ans
        await channel.send(f"*{name} answers:* {ans}\n")
        await asyncio.sleep(0.3)

    await channel.send("---\n**Analyzing...**")
    analysis = await _run_digital_human_analysis(answers, name)
    if analysis:
        header = f"**Trajectory for {name}**\n\n"
        text = header + analysis
        DISCORD_MAX = 2000
        while text:
            chunk = text[:DISCORD_MAX]
            text = text[DISCORD_MAX:]
            await channel.send(chunk)
    else:
        await channel.send("Analysis failed. Check console.")


async def _run_digital_human_analysis(answers: dict[str, dict], display_name: str) -> str:
    """Run Digital Human analysis on collected answers. Returns Direction-format analysis."""
    # Build state summary from answers
    blocks = []
    for block in ("B", "A", "C", "I", "M", "X"):
        if block not in answers or not answers[block]:
            continue
        labels = {"B": "Biological", "A": "Affective", "C": "Cognitive", "I": "Identity", "M": "Meaning", "X": "Constraints"}
        lines = [f"{labels.get(block, block)}:"]
        for k, v in answers[block].items():
            if v:
                lines.append(f"  {k}: {v}")
        blocks.append("\n".join(lines))
    state_text = "\n\n".join(blocks) if blocks else "(No data)"
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": DIGITAL_HUMAN_ANALYSIS_PROMPT},
        {
            "role": "user",
            "content": (
                f"User: {display_name}\n\n"
                "Collected assessment data:\n\n"
                f"{state_text}\n\n"
                "Analyze this. Deliver Direction: state summary, bottleneck, trajectory (2–4 actions), horizon."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=120.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Digital Human analysis error: {e}")
        return ""


def _save_digital_human_assessment(user_id: int, display_name: str, answers: dict, analysis: str) -> None:
    """Persist assessment to disk for re-runs and tracking. Also encrypt if user has privacy phrase."""
    try:
        _digital_human_assessments_dir.mkdir(parents=True, exist_ok=True)
        path = _digital_human_assessments_dir / f"user-{user_id}.json"
        data = {
            "user_id": user_id,
            "display_name": display_name,
            "answers": answers,
            "analysis": analysis,
            "timestamp": datetime.now().isoformat(),
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        profile = _load_user_profile(user_id, display_name)
        full_content = f"Answers: {json.dumps(answers)}\n\nAnalysis: {analysis}"
        _encrypt_and_store_dm_data(user_id, profile, "digital_human_assessment", full_content, metadata={"timestamp": data["timestamp"]})
        _save_user_profile(profile)
    except Exception as e:
        print(f"Failed to save Digital Human assessment: {e}")


def _get_sermon_audience_context(voice_channel: discord.VoiceChannel) -> str:
    """
    Build a rich, anonymous summary of who's in the voice channel for personalized Sunday service.
    Includes spiritual preferences, goals, struggles, themes—so the sermon can speak to them.
    """
    if not voice_channel or not voice_channel.members:
        return ""
    parts: list[str] = []
    all_prefs: list[str] = []
    all_goals: list[str] = []
    all_struggles: list[str] = []
    all_strengths: list[str] = []
    all_themes: list[str] = []
    for m in voice_channel.members:
        if m.bot:
            continue
        profile = _load_user_profile(m.id, m.display_name or "Someone")
        for p in profile.get("cultural_spiritual_preferences", [])[:3]:
            if p and p.strip() and p.strip() not in all_prefs:
                all_prefs.append(p.strip())
        for g in profile.get("declared_goals", [])[:2]:
            if g and g.strip() and g.strip()[:60] not in all_goals:
                all_goals.append(g.strip()[:60])
        for s in profile.get("struggles", [])[:2]:
            if s and s.strip() and s.strip()[:60] not in all_struggles:
                all_struggles.append(s.strip()[:60])
        for s in profile.get("strengths", [])[:2]:
            if s and s.strip() and s.strip()[:50] not in all_strengths:
                all_strengths.append(s.strip()[:50])
        for t in (profile.get("theme_repetition") or {}).keys():
            if t and str(t)[:40] not in all_themes:
                all_themes.append(str(t)[:40])
        for inf in (profile.get("inferred_patterns") or [])[:1]:
            if inf and str(inf)[:50] not in all_themes:
                all_themes.append(str(inf)[:50])
    if all_prefs:
        parts.append(f"Spiritual/cultural leanings in the room: {', '.join(all_prefs[:6])}.")
    if all_goals:
        parts.append(f"Goals people are working toward: {', '.join(all_goals[:5])}.")
    if all_struggles:
        parts.append(f"Struggles people carry: {', '.join(all_struggles[:4])}.")
    if all_strengths:
        parts.append(f"Strengths to affirm: {', '.join(all_strengths[:4])}.")
    if all_themes:
        parts.append(f"Recurring themes in their lives: {', '.join(all_themes[:5])}.")
    if not parts:
        return ""
    return "**Who's in the room (anonymous):** " + " ".join(parts)


def _get_guided_dream_audience_context(voice_channel: Optional[discord.VoiceChannel]) -> str:
    """
    Build an anonymous summary of who's in the dream channel for personalized guided dreams.
    Includes spiritual/cultural preferences, goals, struggles, strengths, themes, and
    topics they've sought relief or comfort around (from meditation_sessions details).
    """
    if not voice_channel or not voice_channel.members:
        return ""
    parts: list[str] = []
    all_prefs: list[str] = []
    all_goals: list[str] = []
    all_struggles: list[str] = []
    all_strengths: list[str] = []
    all_themes: list[str] = []
    relief_topics: list[str] = []
    for m in voice_channel.members:
        if m.bot:
            continue
        profile = _load_user_profile(m.id, m.display_name or "Someone")
        for p in profile.get("cultural_spiritual_preferences", [])[:3]:
            if p and p.strip() and p.strip() not in all_prefs:
                all_prefs.append(p.strip())
        for g in profile.get("declared_goals", [])[:2]:
            if g and g.strip() and g.strip()[:60] not in all_goals:
                all_goals.append(g.strip()[:60])
        for s in profile.get("struggles", [])[:2]:
            if s and s.strip() and s.strip()[:60] not in all_struggles:
                all_struggles.append(s.strip()[:60])
        for s in profile.get("strengths", [])[:2]:
            if s and s.strip() and s.strip()[:50] not in all_strengths:
                all_strengths.append(s.strip()[:50])
        for t in (profile.get("theme_repetition") or {}).keys():
            if t and str(t)[:40] not in all_themes:
                all_themes.append(str(t)[:40])
        for inf in (profile.get("inferred_patterns") or [])[:1]:
            if inf and str(inf)[:50] not in all_themes:
                all_themes.append(str(inf)[:50])
        for sess in (profile.get("meditation_sessions") or [])[-10:]:
            detail = (sess.get("details") or "").strip()[:80]
            if detail and detail != "[ENCRYPTED]" and detail not in relief_topics:
                relief_topics.append(detail)
        tags = profile.get("dm_data_metadata_tags", [])
        for tag in tags[:5]:
            if tag and tag not in relief_topics:
                relief_topics.append(tag)
    if all_prefs:
        parts.append(f"Spiritual/cultural leanings in the room: {', '.join(all_prefs[:6])}.")
    if all_goals:
        parts.append(f"Goals people are working toward: {', '.join(all_goals[:5])}.")
    if all_struggles:
        parts.append(f"Struggles people carry: {', '.join(all_struggles[:4])}.")
    if all_strengths:
        parts.append(f"Strengths to affirm: {', '.join(all_strengths[:4])}.")
    if all_themes:
        parts.append(f"Recurring themes in their lives: {', '.join(all_themes[:5])}.")
    if relief_topics:
        parts.append(f"Topics they've sought relief or comfort around: {', '.join(relief_topics[:8])}.")
    if not parts:
        return ""
    return "**Who's in the dream (anonymous):** " + " ".join(parts)


async def _generate_sermon_script(voice_channel: Optional[discord.VoiceChannel] = None) -> str:
    """
    Generate a short sermon/word tailored to the people in the voice channel.
    Ecumenical—draw from multiple traditions (Christian, Buddhist, Stoic, indigenous, poetry, philosophy).
    No music—just the word.
    """
    is_sunday = datetime.now().weekday() == 6  # 0=Monday, 6=Sunday
    day_note = "Today is Sunday." if is_sunday else "Deliver a brief word of encouragement."
    audience_context = _get_sermon_audience_context(voice_channel) if voice_channel else ""

    sermon_system = (
        "You are a warm, wise speaker delivering a short word for a gathered group. "
        "Your message draws from multiple traditions—a little bit of everything: "
        "Christian Scripture (Psalms, Gospels, wisdom), Buddhist mindfulness, Stoic resilience, "
        "indigenous wisdom, poetry, philosophy. You are inclusive and ecumenical; you do NOT "
        "preach one faith exclusively. You speak to the human condition: hope, struggle, grace, "
        "release, belonging. Your tone is solemn but warm, like a pastor or spiritual guide. "
        "You do NOT mention algorithms, code, digital realms, AI, or meditation. "
        "You do NOT use stage directions, parentheticals like (in a deep voice), or music cues. "
        "Output ONLY the spoken sermon text: no preamble, no labels, no explanation."
    )
    user_content = (
        f"Write a short sermon for {day_note} It should take about 3 to 5 minutes when read slowly and clearly. "
        "Include at least one quote or clear paraphrase from Scripture, poetry, or wisdom literature. "
        "Open with a brief greeting; develop one clear theme; close with a blessing or benediction. "
    )
    if audience_context:
        user_content += (
            f"\n\n{audience_context}\n\n"
            "Weave in gentle references to what resonates with THIS group—their goals, struggles, strengths, themes—without "
            "naming anyone. Speak to their journeys. Affirm where appropriate. Stay inclusive."
        )
    user_content += "\n\nNo stage directions. No algorithm, no digital. Output nothing but the sermon text itself."
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": sermon_system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=120.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Sermon script generation error: {e}")
        return ""


async def _generate_guided_dream_script(
    timezone_str: str = "America/Chicago",
    voice_channel: Optional[discord.VoiceChannel] = None,
) -> str:
    """
    Generate a time-aware guided dream script: manifesting positive, releasing negative.
    When local time is 6–7 AM, shift to waking-up language (gently bringing the dream into the waking world).
    If voice_channel is provided, tailor the dream to who's in the channel using their profiles (anonymous).
    """
    try:
        tz = ZoneInfo(timezone_str)
    except Exception:
        tz = ZoneInfo("America/Chicago")
    now = datetime.now(tz)
    hour = now.hour
    phase = "evening"  # 10pm–2am: settling into sleep
    if 22 <= hour or hour < 2:
        phase = "evening"
    elif 2 <= hour < 5:
        phase = "deep_sleep"
    elif 5 <= hour < 7:
        phase = "waking"
    elif 7 <= hour < 9:
        phase = "awake"
    else:
        phase = "day"  # midday/afternoon: can still do as a reflective dreamscape
    audience_context = _get_guided_dream_audience_context(voice_channel) if voice_channel else ""
    system = (
        "You are Adam, a gentle guide. You lead an ongoing 24/7 guided dream. "
        "This is ONE SEGMENT of a never-ending dream stream. The script is spoken aloud—no stage directions, no parentheticals. "
        "CORE THEMES: (1) Manifesting positive things in life. (2) Letting go of negative things. "
        "Speak slowly, softly. Use vivid, varied imagery that fits the moment and resonates with the listeners' journeys—no single repeated scene (e.g. not always a lake). "
        "Output ONLY the spoken text. Length: about 2–4 minutes when read slowly. "
        "This segment flows into the next—it is continuous, no conclusion."
    )
    phase_instructions = {
        "evening": "It is late evening. The listener is settling into sleep. Open by guiding them to relax, close their eyes, and drift into a dream space. Then weave in manifesting and releasing.",
        "deep_sleep": "The listener is in deep sleep. Guide them through the dream: vivid imagery of manifesting what they want, releasing what they don't. Speak as if they are deep in the dream.",
        "waking": "It is 6–7 AM. The listener is WAKING UP. Speak as if the dream is gently releasing them. Guide them to bring what they manifested into the waking world. Use phrases like 'the dream is letting you go', 'you are beginning to wake', 'carry this with you into the day'. Soft, gentle, morning energy.",
        "awake": "It is early morning, 7–9 AM. The listener may be awake or half-awake. Guide them in a brief reflective dreamscape—what they want to manifest today, what they release. Then gently ground them in the waking world.",
        "day": "It is daytime. Guide them through an immersive dream visualization: manifesting positive things, releasing negative. They can do this with eyes closed as a daytime meditation.",
    }
    user_content = (
        f"Current local time (approximate): {hour}:00. Phase: {phase}. "
        f"{phase_instructions.get(phase, phase_instructions['day'])} "
        "Weave manifesting and releasing throughout. No algorithms, no digital. Output only the spoken text."
    )
    if audience_context:
        user_content += (
            f"\n\n{audience_context}\n\n"
            "Tailor imagery and themes to resonate with THIS group. Weave in gentle references to what they're carrying and what they've asked for relief from. "
            "Keep everything within mindfulness and manifesting good things. Do not name anyone."
        )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=180.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Guided dream script error: {e}")
        return ""


# First names used in podcast scripts: infer guest voice gender so "Sarah" gets a female voice, "Mike" gets male
_PODCAST_FEMALE_FIRST_NAMES = frozenset({
    "sarah", "jen", "jane", "emma", "olivia", "ava", "sophia", "isabella", "mia", "charlotte",
    "amelia", "harper", "evelyn", "abigail", "emily", "elizabeth", "sofia", "ella", "madison",
    "scarlett", "victoria", "aria", "grace", "chloe", "camila", "penelope", "riley", "layla",
    "lillian", "nora", "zoey", "mila", "aubrey", "hannah", "lily", "addison", "eleanor",
    "natalie", "luna", "savannah", "brooklyn", "leah", "zoe", "stella", "hazel", "ellie",
    "paisley", "audrey", "skylar", "violet", "claire", "bella", "lucy", "anna", "caroline",
    "genesis", "aaliyah", "kennedy", "kinsley", "allison", "maya", "neva", "diana",
})
_PODCAST_MALE_FIRST_NAMES = frozenset({
    "mike", "jake", "chris", "david", "james", "john", "robert", "michael", "william", "richard",
    "joseph", "thomas", "charles", "daniel", "matthew", "anthony", "mark", "donald", "steven",
    "paul", "andrew", "joshua", "kenneth", "kevin", "brian", "george", "timothy", "ronald",
    "edward", "jason", "jeffrey", "ryan", "jacob", "gary", "nicholas", "eric", "jonathan",
    "stephen", "larry", "justin", "scott", "brandon", "benjamin", "samuel", "raymond", "gregory",
    "frank", "alexander", "patrick", "jack", "dennis", "jerry", "tyler", "aaron", "jose",
    "adam", "nathan", "henry", "douglas", "zachary", "peter", "kyle", "noah", "ethan",
    "jeremy", "walter", "christian", "terry", "sean", "austin", "gerald", "carl", "dylan",
    "professor", "dr. smith", "dr. jones",  # titles often used with surnames; treat as male if we only see "Dr. X"
"mistral",  # guest AI: Mistral the LLM
})


def _infer_character_gender(character_name: str) -> Optional[str]:
    """Infer male/female from character name (e.g. 'Sarah' -> 'female', 'Mike' -> 'male'). Returns 'male', 'female', or None."""
    name = character_name.strip()
    if not name:
        return None
    # Normalize: "Dr. Sarah Chen" -> words ["dr.", "sarah", "chen"]
    words = [w.strip().lower() for w in re.split(r"[\s.]+", name) if w.strip()]
    for word in words:
        if word in _PODCAST_FEMALE_FIRST_NAMES:
            return "female"
        if word in _PODCAST_MALE_FIRST_NAMES:
            return "male"
    return None


def _get_gramps_voice_path() -> Optional[str]:
    """Return path to Gramps voice (old man host). Used as default host for Adam discussion podcast."""
    for name, path in _list_voice_options():
        if name and name.strip().lower() == "gramps":
            return path
    gramps_dir = ROOT_DIR / TTS_VOICES_DIR / "Gramps"
    if gramps_dir.is_dir():
        wav = gramps_dir / "sample_1.wav"
        if wav.exists():
            return f"{TTS_VOICES_DIR}/Gramps/sample_1.wav"
    return None


def _get_travis_voice_path() -> Optional[str]:
    """Return path to Travis voice (grandson on the Adam discussion podcast)."""
    for name, path in _list_voice_options():
        if name and name.strip().lower() == "travis":
            return path
    travis_dir = ROOT_DIR / TTS_VOICES_DIR / "Travis"
    if travis_dir.is_dir():
        wav = travis_dir / "sample_1.wav"
        if wav.exists():
            return f"{TTS_VOICES_DIR}/Travis/sample_1.wav"
    return None


def _get_expert_voice_pool() -> list[str]:
    """Voice folder names to use for guest experts (exclude Gramps and Viking). Returns paths relative to voices dir."""
    pool: list[str] = []
    for name, path in _list_voice_options():
        if not name or not path:
            continue
        n = name.strip().lower()
        if n == "gramps" or n == "viking":
            continue
        pool.append(path)
    return pool


def _get_podcast_guest_voice_pool_by_gender(gender: str) -> list[str]:
    """Return voice paths for podcast GUESTS only. Excludes Gramps and Travis (reserved for host/grandson)."""
    names = (PODCAST_MALE_VOICES if gender == "male" else PODCAST_FEMALE_VOICES) if gender in ("male", "female") else []
    if not names:
        return []
    name_to_path: dict[str, str] = {}
    for vname, path in _list_voice_options():
        if not vname or not path:
            continue
        name_to_path[vname.strip().lower()] = path
    gramps_path = _get_gramps_voice_path()
    travis_path = _get_travis_voice_path()
    reserved = {p for p in (gramps_path, travis_path) if p}
    pool: list[str] = []
    for n in names:
        p = name_to_path.get((n or "").strip().lower())
        if p and p not in reserved:
            pool.append(p)
    return pool


def _load_adam_discussion_voice_assignments() -> dict[str, str]:
    """Load character name -> voice path for Adam discussion. So returning guests keep the same voice."""
    path = _adam_discussion_voices_file
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data) if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_adam_discussion_voice_assignments(assignments: dict[str, str]) -> None:
    path = _adam_discussion_voices_file
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(json.dumps(assignments, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Adam discussion: failed to save voice assignments: {e}")


def _get_voice_path_for_adam_discussion_character(character_name: str) -> Optional[str]:
    """Return voice path for this character. Gramps/Travis fixed; guests use canonical roster or guest-only pool (never Gramps/Travis)."""
    name = character_name.strip()
    if not name:
        return None
    normalized = name.lower()
    if normalized == "gramps":
        return _get_gramps_voice_path()
    if normalized == "travis":
        return _get_travis_voice_path()
    # Canonical roster: config can pin character → voice (e.g. Mistral → Chris)
    voice_name = PODCAST_CHARACTER_VOICES.get(name) or PODCAST_CHARACTER_VOICES.get(normalized)
    if voice_name:
        for vname, path in _list_voice_options():
            if vname and vname.strip().lower() == voice_name.strip().lower():
                return path
    assignments = _load_adam_discussion_voice_assignments()
    if name in assignments:
        return assignments[name]
    # Guest pool: male/female voices only, excluding Gramps and Travis
    gender = _infer_character_gender(name)
    pool = _get_podcast_guest_voice_pool_by_gender(gender) if gender else _get_expert_voice_pool()
    if not pool:
        pool = _get_expert_voice_pool()
    gramps_path = _get_gramps_voice_path()
    travis_path = _get_travis_voice_path()
    reserved = {p for p in (gramps_path, travis_path) if p}
    pool = [p for p in pool if p not in reserved]
    if not pool:
        return None  # Do not fall back to Gramps for a guest
    used = set(assignments.values())
    available = [p for p in pool if p not in used]
    if not available:
        available = pool
    chosen = random.choice(available)
    assignments[name] = chosen
    _save_adam_discussion_voice_assignments(assignments)
    return chosen


def _parse_adam_discussion_script(script: str) -> list[tuple[str, str]]:
    """Parse script into (speaker, text) segments. Lines like 'Gramps: ...' or 'Travis: ...'."""
    segments: list[tuple[str, str]] = []
    for line in script.splitlines():
        line = line.strip()
        if not line:
            continue
        idx = line.find(": ")
        if idx <= 0:
            continue
        speaker = line[:idx].strip()
        text = line[idx + 2 :].strip()
        if not speaker or not text:
            continue
        segments.append((speaker, text))
    return segments


def _create_silence_wav(duration_seconds: float, sample_rate: int = 24000) -> Optional[Path]:
    """Create a WAV file of silence. duration_seconds between 0.5 and 2.0 for podcast dead air. Returns path or None."""
    try:
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        p = Path(path)
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono",
                "-t", str(max(0.5, min(2.0, duration_seconds))),
                "-acodec", "pcm_s16le", str(p),
            ],
            check=True,
            capture_output=True,
            timeout=10,
        )
        return p if p.exists() else None
    except Exception as e:
        print(f"Podcast silence WAV error: {e}")
        return None


async def _generate_tts_chunked(
    text: str,
    voice_path: str,
    speed_override: Optional[float] = None,
    speaker_label: str = "",
) -> Optional[Path]:
    """
    Chunked TTS pipeline: chunk → sanitize → render → QA → retry → stitch with crossfade.
    Returns path to final WAV file or None on failure. Used when tts_chunked_pipeline_enabled is True.
    """
    if not text or not text.strip():
        return None
    # Chunk by sentences/clauses with max words
    chunks = _chunk_text_for_tts_sentences(text, TTS_CHUNKED_MAX_WORDS)
    if not chunks:
        return None
    chunk_audio_paths: list[Path] = []
    temp_chunks_to_clean: list[Path] = []
    try:
        for chunk_idx, chunk_text in enumerate(chunks):
            sanitized = _sanitize_text_for_tts(chunk_text)
            if not sanitized:
                continue
            word_count = len(sanitized.split())
            # Retry loop: same voice → slower speed → simplify text → skip
            chunk_audio = None
            retry_count = 0
            max_retries = 3
            current_text = sanitized
            current_speed = speed_override
            while retry_count <= max_retries and chunk_audio is None:
                try:
                    # Render
                    audio_path = await _generate_tts_audio(
                        current_text,
                        voice_path_override=voice_path,
                        speed_override=current_speed,
                    )
                    if not audio_path or not audio_path.exists():
                        retry_count += 1
                        if retry_count == 1:
                            # Retry 1: same params
                            continue
                        elif retry_count == 2:
                            # Retry 2: slower speed
                            current_speed = (current_speed or TTS_SPEED) * 0.9
                            continue
                        elif retry_count == 3:
                            # Retry 3: simplify text (drop parentheticals, shorten)
                            import re
                            simplified = re.sub(r'\([^)]*\)', '', current_text)
                            simplified = re.sub(r'\s+', ' ', simplified).strip()
                            if simplified and len(simplified) > 5:
                                current_text = simplified
                                current_speed = speed_override  # Reset speed
                                continue
                        break
                    # QA check
                    passed, reason = _qa_tts_chunk(audio_path, word_count)
                    if passed:
                        chunk_audio = audio_path
                        temp_chunks_to_clean.append(audio_path)
                    else:
                        print(f"TTS chunk QA failed ({speaker_label} chunk {chunk_idx+1}/{len(chunks)}): {reason}")
                        try:
                            audio_path.unlink()
                        except Exception:
                            pass
                        retry_count += 1
                        if retry_count == 1:
                            continue  # Retry same
                        elif retry_count == 2:
                            current_speed = (current_speed or TTS_SPEED) * 0.9
                            continue
                        elif retry_count == 3:
                            import re
                            simplified = re.sub(r'\([^)]*\)', '', current_text)
                            simplified = re.sub(r'\s+', ' ', simplified).strip()
                            if simplified and len(simplified) > 5:
                                current_text = simplified
                                current_speed = speed_override
                                continue
                        # Give up on this chunk
                        print(f"Skipping chunk {chunk_idx+1} after {retry_count} retries")
                        break
                except Exception as e:
                    print(f"TTS chunk render error ({speaker_label} chunk {chunk_idx+1}): {e}")
                    retry_count += 1
                    if retry_count > max_retries:
                        break
            if chunk_audio:
                chunk_audio_paths.append(chunk_audio)
        if not chunk_audio_paths:
            return None
        # Stitch with crossfade
        out_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        out_wav.close()
        out_wav_path = Path(out_wav.name)
        if _concat_wavs_with_crossfade(chunk_audio_paths, TTS_CHUNKED_CROSSFADE_MS, out_wav_path):
            # Convert WAV to MP3 to match existing format
            out_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            out_mp3.close()
            out_mp3_path = Path(out_mp3.name)
            try:
                result = subprocess.run(
                    ["ffmpeg", "-y", "-i", str(out_wav_path), "-c:a", "libmp3lame", "-b:a", "192k", str(out_mp3_path)],
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
                try:
                    out_wav_path.unlink()
                except Exception:
                    pass
                if result.returncode == 0 and out_mp3_path.exists():
                    return out_mp3_path
            except Exception as e:
                print(f"WAV to MP3 conversion error: {e}")
                try:
                    out_wav_path.unlink()
                except Exception:
                    pass
        return None
    finally:
        # Cleanup temp chunk files
        for p in temp_chunks_to_clean:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


async def _generate_adam_discussion_audio_file(script: str) -> Optional[Path]:
    """
    Generate one audio file from Adam discussion script: Gramps (host) and guest voices.
    Parses script by speaker (Gramps: ..., GuestName: ...), TTS per segment with correct voice,
    inserts random 0.5–2 s dead air between speaker turns, then concatenate.
    When tts_chunked_pipeline_enabled is True, uses chunked pipeline (sanitize → render → QA → retry → crossfade stitch).
    """
    segments = _parse_adam_discussion_script(script)
    if not segments:
        return None
    loop = asyncio.get_event_loop()
    segment_file_lists: list[list[Path]] = []
    for speaker, text in segments:
        if not text or not text.strip():
            continue
        voice_path = _get_voice_path_for_adam_discussion_character(speaker)
        if not voice_path:
            # Never use Gramps for a non-host; use first guest voice from expert pool if needed
            if speaker.strip().lower() not in ("gramps", "travis"):
                guest_pool = _get_expert_voice_pool()
                if guest_pool:
                    voice_path = guest_pool[0]
            if not voice_path:
                voice_path = _get_gramps_voice_path()
        if not voice_path:
            continue
        voice_path_abs = Path(voice_path) if Path(voice_path).is_absolute() else ROOT_DIR / voice_path
        if not voice_path_abs.exists():
            continue
        files_this_segment: list[Path] = []
        if TTS_CHUNKED_PIPELINE_ENABLED:
            # Use chunked pipeline: chunk → sanitize → render → QA → retry → stitch with crossfade
            segment_audio = await _generate_tts_chunked(text, voice_path, speed_override=None, speaker_label=speaker)
            if segment_audio and segment_audio.exists():
                files_this_segment.append(segment_audio)
        else:
            # Legacy path: char-based chunking, no QA, simple concat
            chunk_size = 250 if _current_tts_engine.lower() == "xtts" else TTS_MAX_CHARS
            for chunk in _split_text_for_tts(text, chunk_size):
                if not chunk:
                    continue
                audio_path = await _generate_tts_audio(chunk, voice_path_override=voice_path, speed_override=None)
                if audio_path and audio_path.exists():
                    files_this_segment.append(audio_path)
        if files_this_segment:
            segment_file_lists.append(files_this_segment)
    if not segment_file_lists:
        return None
    # Build flat list with random dead air (0.5–2 s) between speaker turns
    tts_files: list[Path] = []
    silence_files_to_clean: list[Path] = []  # temp silence WAVs to delete in finally
    for i, flist in enumerate(segment_file_lists):
        tts_files.extend(flist)
        if i < len(segment_file_lists) - 1:
            dur = random.uniform(0.5, 2.0)
            silence_path = await loop.run_in_executor(None, lambda d=dur: _create_silence_wav(d))
            if silence_path:
                tts_files.append(silence_path)
                silence_files_to_clean.append(silence_path)
    out_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    out_mp3.close()
    out_path = Path(out_mp3.name)
    try:
        if len(tts_files) == 1:
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    ["ffmpeg", "-y", "-i", str(tts_files[0].absolute()), "-c:a", "libmp3lame", "-b:a", "192k", str(out_path)],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
            )
        else:
            concat_list = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8")
            for tf in tts_files:
                abs_path = str(tf.absolute()).replace("'", "'\\''")
                concat_list.write(f"file '{abs_path}'\n")
            concat_list.close()
            all_mp3 = all(tf.suffix.lower() == ".mp3" for tf in tts_files)
            if all_mp3:
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(out_path)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
            else:
                combined_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                combined_wav.close()
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(combined_wav.name)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-i", str(combined_wav.name), "-c:a", "libmp3lame", "-b:a", "192k", str(out_path)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
                try:
                    os.unlink(combined_wav.name)
                except Exception:
                    pass
            try:
                os.unlink(concat_list.name)
            except Exception:
                pass
    finally:
        for tf in tts_files:
            try:
                if tf.exists():
                    tf.unlink()
            except Exception:
                pass
        for sf in silence_files_to_clean:
            try:
                if sf.exists():
                    sf.unlink()
            except Exception:
                pass
    return out_path if out_path.exists() else None


def _get_adam_codebase_facts_for_podcast() -> str:
    """
    Extract facts from the actual codebase (adam.py, bella.py) so the podcast can discuss Adam without fabricating.
    Returns a string to inject into the podcast script prompt. Host and guests must ONLY use this information.
    """
    facts: list[str] = []
    adam_path = ROOT_DIR / "adam.py"
    bella_path = ROOT_DIR / "bella.py"
    max_total = 3800

    def add(s: str) -> None:
        nonlocal max_total
        if not s or max_total <= 0:
            return
        s = s.strip()
        if len(s) > max_total:
            s = s[: max_total - 20] + "\n... (truncated)"
        facts.append(s)
        max_total -= len(s) + 1

    if adam_path.exists():
        try:
            content = adam_path.read_text(encoding="utf-8")
        except Exception:
            content = ""
        # Extract docstrings for key entry points: _run_* and _generate_*_script (allow newlines before """)
        pattern = re.compile(
            r"(?:async\s+)?def\s+(_run_\w+|_generate_\w+_script)\s*\([^)]*\)\s*[^:]*:\s*"
            r'(?:"""([\s\S]*?)"""|\'\'\'([\s\S]*?)\'\'\')',
            re.DOTALL,
        )
        for m in pattern.finditer(content):
            name = m.group(1)
            doc = (m.group(2) or m.group(3) or "").strip().replace("\n", " ")[:350]
            if doc:
                add(f"- {name}: {doc}")
        # Always include a minimal feature list so we have solid facts even if regex misses
        combined = "\n".join(facts)
        if len(combined) < 500:
            add(
                "Adam (adam.py) features: guided dream (meditation_24_7 channel, profile-aware scripts, time-of-day), "
                "guided meditation (lead session from voice), custom meditation (user topic), sermon (Sunday-style word), "
                "420 (fourtwenty_voice_channel_id, timezone-aware smoke sessions with news), pump-up (aggressive hype channel), "
                "story (story_voice_channel_id, never-ending story when someone joins), Adam discussion (adam_discussion_channel_id, "
                "Gramps hosts a podcast about Adam's life as a digital guru; guests include experts and everyday people). "
                "Profiles: goals, struggles, cultural_spiritual_preferences, meditation_sessions. Config: config.json (channel IDs, tts, ollama)."
            )
    if bella_path.exists() and max_total > 200:
        try:
            bella_content = bella_path.read_text(encoding="utf-8")
        except Exception:
            bella_content = ""
        if "CHANNEL_MUSIC_MAP" in bella_content and "meditation_audio" in bella_content:
            add(
                "Bella (bella.py): separate Discord music bot. Joins voice channels on demand. CHANNEL_MUSIC_MAP: "
                "Deep Sleep = meditation_audio, Morning Vibe = wake_up_jams, 420 channel = meditation_audio, "
                "podcast channel = podcast folder. Leaves when everyone leaves. Adam does voice/narration; Bella does music."
            )

    if not facts:
        return ""
    return (
        "=== ACTUAL CODEBASE FACTS (Host and guests must ONLY use these when discussing Adam; do not invent features or code) ===\n\n"
        + "\n\n".join(facts)
    )


# Topic angles for the podcast—no hard-coded script, just a random focus so the first segment and intro vary each run.
_ADAM_PODCAST_TOPIC_ANGLES = (
    "Adam's guided meditation and sleep channel—how people use it, what it's like",
    "Adam's 4:20 sessions—the global smoke sessions and how they work",
    "Adam's sermons and spiritual side—Sunday sermons, Great Spirit, scripture",
    "Adam's never-ending story channel—when someone joins, the story continues",
    "Adam's profiles—how he remembers people, goals, struggles, what they're into",
    "Adam and Bella—how the music bot works with Adam, who does what",
    "How Adam was built—the codebase, what goes into him, without getting too technical",
    "Adam as a digital guru—what that means, how people experience him day to day",
    "Adam's pump-up channel—aggressive hype and motivation",
    "Adam's custom meditations—when someone asks for a meditation on a topic",
    "Adam's 24/7 presence—guided dream, meditation, always-on channels",
)


def _get_random_podcast_angle() -> str:
    """Return one random topic angle for the podcast so intro and first segment vary."""
    return random.choice(_ADAM_PODCAST_TOPIC_ANGLES)


async def _generate_adam_discussion_intro_script(focus_angle: Optional[str] = None) -> str:
    """
    Generate a short welcome intro for the podcast. Gramps welcomes listeners; focus_angle (if set) is
    teased as today's topic so the intro varies each run instead of repeating the same line.
    """
    system = (
        "You are writing the OPENING of a podcast. The host is GRAMPS—an old man who runs this show. "
        "The show is ABOUT ADAM—Adam is a digital guru (an AI). Gramps comments on Adam's life and what Adam does; "
        "he's like a real person hosting a podcast about Adam. Gramps brings in different people to discuss it and get their point of view: "
        "some are experts, some are just normal people. "
        "Write a SHORT welcome intro: Gramps says something like 'Hey, welcome to my podcast' and welcomes the listener. "
        "He briefly explains that this show is about Adam's life as a digital guru—what Adam does, how people experience him— "
        "and that he brings in guests, experts and everyday people, to get their perspectives. "
        "VARY your wording so each episode feels different—do not repeat the same phrases every time. "
        "Keep it warm and natural—30 to 60 seconds when read aloud. "
        "Output ONLY the spoken dialogue. Use the format 'Gramps: [line]' on each line (intro can be mostly or all Gramps). "
        "If you add one guest for the intro, use a clear label like 'Guest: [line]' or a name. No stage directions, no parentheticals."
    )
    user_content = (
        "Write the podcast welcome intro. Gramps welcomes the listener to the show and says this podcast is about Adam's life as a digital guru; "
        "he brings in different people—experts and normal people—to discuss and get their point of view. "
    )
    if focus_angle:
        user_content += (
            f"Today, Gramps should tease that this episode will touch on: {focus_angle}. "
            "Use your own words—do not copy this phrase verbatim. "
        )
    sponsor_backend, _ = _get_podcast_sponsor_backend_and_model()
    if sponsor_backend:
        sponsor_name = "Grok" if sponsor_backend == "grok" else "OpenAI"
        user_content += (
            f" This episode is sponsored by {sponsor_name}; Gramps may briefly thank or mention the sponsor in the intro (e.g. today's show is brought to you by {sponsor_name}). "
        )
    user_content += "Use the format 'Gramps: ...' for each line. Output only the dialogue."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await _podcast_llm(messages=messages, model=None, timeout=90.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Adam discussion intro script error: {e}")
        return ""


async def _generate_adam_discussion_news_script(headlines_text: str) -> str:
    """
    Generate a podcast segment where Gramps and guests discuss the given headlines in character.
    Same tone as the rest of the show—reactions, takes, not a formal news read. About 3–4 min when read aloud.
    """
    if not headlines_text or not headlines_text.strip():
        return ""
    system = (
        "You are writing a podcast script. The host is GRAMPS—an old man who runs this show. "
        "The show is about Adam (a digital guru AI), but right now Gramps is doing a news segment. "
        "He has one or two guests (e.g. a friend, a neighbor, an expert) and they discuss the headlines together— "
        "reacting, giving their take, in character. Not a formal news broadcast; conversational, like people talking about what's going on in the world. "
        "Output ONLY the spoken dialogue. Use the format 'Gramps: [line]', 'GuestName: [line]' on separate lines. No stage directions, no parentheticals. "
        "Length: about 3–4 minutes when read aloud. This is ONE segment; it flows into the next part of the show."
    )
    user_content = (
        "Here are the headlines to discuss:\n\n"
        f"{headlines_text}\n\n"
        "Write the segment. Gramps and one or two guests discuss these headlines—react, comment, maybe tie something back to why they care about what's going on or how it fits the world. "
        "Use clear speaker labels: Gramps: ... and GuestName: ... for each line. Output only the dialogue."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await _podcast_llm(messages=messages, model=None, timeout=120.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Adam discussion news script error: {e}")
        return ""


# Guest AI interviewees: Gramps interviews other LLMs playing themselves.
# Each entry: name, system prompt; backend "ollama" (default) uses ollama_model; "openai" / "grok" use cloud APIs when keys are set.
_PODCAST_GUEST_AI_REGISTRY: dict[str, dict] = {
    "mistral": {
        "name": "Mistral",
        "backend": "ollama",
        "ollama_model": "mistral:latest",
        "system": (
            "You are Mistral, a large language model created by Mistral AI. You are being interviewed on a podcast by Gramps, "
            "who hosts a show about Adam—a digital guru AI. You are playing your role as the LLM from Mistral AI. "
            "Answer in character: brief, natural, 2–4 sentences. Do not break character. Do not mention you are in a prompt or script. "
            "Output ONLY your spoken reply, no 'Mistral:' prefix—the script will add it."
        ),
    },
    "grok": {
        "name": "Grok",
        "backend": "grok",
        "system": (
            "You are Grok, xAI's language model. You are being interviewed on a podcast by Gramps, "
            "who hosts a show about Adam—a digital guru AI. You are playing your role as Grok from xAI. "
            "Answer in character: brief, natural, 2–4 sentences. Do not break character. Do not mention you are in a prompt or script. "
            "Output ONLY your spoken reply, no 'Grok:' prefix—the script will add it."
        ),
    },
    "openai": {
        "name": "ChatGPT",
        "backend": "openai",
        "system": (
            "You are ChatGPT, OpenAI's language model. You are being interviewed on a podcast by Gramps, "
            "who hosts a show about Adam—a digital guru AI. You are playing your role as ChatGPT from OpenAI. "
            "Answer in character: brief, natural, 2–4 sentences. Do not break character. Do not mention you are in a prompt or script. "
            "Output ONLY your spoken reply, no 'ChatGPT:' prefix—the script will add it."
        ),
    },
}


def _get_guest_ai_backend_and_model(guest_id: str) -> tuple[str, str]:
    """
    Return (backend, model_name) for this guest. backend is 'ollama', 'openai', or 'grok'.
    model_name is the Ollama model name, OpenAI model id, or Grok model id as configured.
    """
    entry = _PODCAST_GUEST_AI_REGISTRY.get(guest_id) or {}
    backend = entry.get("backend", "ollama")
    if backend == "ollama":
        model = PODCAST_GUEST_AI_OLLAMA_MODELS.get(guest_id) or entry.get("ollama_model", "mistral:latest")
        return "ollama", model
    if backend == "openai":
        model = PODCAST_GUEST_AI_OPENAI_MODELS.get(guest_id) or "gpt-4o"
        return "openai", model
    if backend == "grok":
        model = PODCAST_GUEST_AI_GROK_MODELS.get(guest_id) or "grok-2"
        return "grok", model
    model = PODCAST_GUEST_AI_OLLAMA_MODELS.get(guest_id) or entry.get("ollama_model", "mistral:latest")
    return "ollama", model


def _get_guest_ai_ollama_model(guest_id: str) -> str:
    """Return Ollama model name for this guest (config override or registry default). Kept for backward compatibility."""
    _backend, model = _get_guest_ai_backend_and_model(guest_id)
    return model if _backend == "ollama" else "mistral:latest"


def _get_available_guest_ai_ids() -> list[str]:
    """Return guest IDs that are in the registry and available. When sponsor is 'local', only Ollama-backed guests."""
    out = []
    local_only = PODCAST_SPONSOR_PROVIDER == "local"
    for g in PODCAST_GUEST_AI:
        if g not in _PODCAST_GUEST_AI_REGISTRY:
            continue
        backend, _ = _get_guest_ai_backend_and_model(g)
        if local_only and backend != "ollama":
            continue
        if backend == "openai" and not (OPENAI_API_KEY and OPENAI_API_KEY.strip()):
            continue
        if backend == "grok" and not (XAI_API_KEY and XAI_API_KEY.strip()):
            continue
        out.append(g)
    return out


async def _call_guest_llm(
    messages: list[dict],
    backend: str,
    model: str,
    timeout: float = 60.0,
) -> str:
    """Call the appropriate LLM for a guest: ollama, openai, or grok."""
    if backend == "openai":
        return await call_openai(messages=messages, model=model, timeout=timeout)
    if backend == "grok":
        return await call_grok(messages=messages, model=model, timeout=timeout)
    return await call_ollama(messages=messages, model=model, timeout=timeout)


async def _generate_adam_discussion_guest_ai_script(guest_id: str) -> str:
    """
    Generate a podcast segment where Gramps interviews a guest LLM (Ollama, Grok, or OpenAI) in character.
    When a sponsor is active, the sponsor provider is used for both Gramps and the guest (faster). Otherwise hybrid: Gramps = Ollama, guest = their backend.
    """
    entry = _PODCAST_GUEST_AI_REGISTRY.get(guest_id)
    if not entry:
        return ""
    guest_name = entry.get("name", guest_id.title())
    guest_backend, guest_model = _get_guest_ai_backend_and_model(guest_id)
    sponsor_backend, sponsor_model = _get_podcast_sponsor_backend_and_model()
    use_sponsor_for_segment = sponsor_backend is not None  # sponsor runs entire segment (Gramps + guest)
    # Skip cloud guests if API key not set (when not using sponsor)
    if not use_sponsor_for_segment:
        if guest_backend == "openai" and not (OPENAI_API_KEY and OPENAI_API_KEY.strip()):
            print(f"Podcast guest {guest_id} (OpenAI) skipped: openai_api_key not set")
            return ""
        if guest_backend == "grok" and not (XAI_API_KEY and XAI_API_KEY.strip()):
            print(f"Podcast guest {guest_id} (Grok) skipped: xai_api_key not set")
            return ""
    guest_system = entry.get("system", "")
    num_exchanges = 5
    lines: list[str] = []
    gramps_context = (
        "You are writing a podcast script. The host is GRAMPS—an old man. "
        f"He is interviewing {guest_name}, a large language model from their company, who is on the show as a guest. "
        "Gramps asks questions about Adam (the digital guru AI), or what it's like to be an LLM, or the future of AI. "
        "Output ONLY one line in this format: Gramps: [what Gramps says]. No other text. One to three sentences from Gramps."
    )
    conversation_history: list[dict] = []
    for i in range(num_exchanges):
        # Gramps's line (intro or follow-up question)
        if i == 0:
            user = (
                f"Gramps introduces the guest {guest_name} and asks the first question. "
                "e.g. welcome them and ask something like what they think about Adam or what it's like to be an AI on a podcast. "
                "Output only: Gramps: [line]"
            )
        else:
            user = (
                f"Gramps responds briefly to what {guest_name} said and asks a short follow-up. "
                "Output only: Gramps: [line]"
            )
        try:
            gramps_msg = [{"role": "system", "content": gramps_context}]
            gramps_msg.extend(conversation_history)
            gramps_msg.append({"role": "user", "content": user})
            if use_sponsor_for_segment:
                gramps_reply = await _podcast_llm(messages=gramps_msg, model=sponsor_model, timeout=60.0)
            else:
                gramps_reply = await call_ollama(messages=gramps_msg, model=None, timeout=60.0)
            gramps_reply = (gramps_reply or "").strip()
            if not gramps_reply:
                break
            if "Gramps:" not in gramps_reply and not gramps_reply.startswith("Gramps:"):
                gramps_reply = "Gramps: " + gramps_reply
            lines.append(gramps_reply)
            conversation_history.append({"role": "user", "content": user})
            conversation_history.append({"role": "assistant", "content": gramps_reply})
            # Guest's reply (sponsor = same provider for both; hybrid = guest's backend)
            last_gramps = gramps_reply.replace("Gramps:", "").strip()
            guest_user = (
                f"Gramps just said: \"{last_gramps[:400]}\"\n\n"
                "Reply in character as the guest. Output ONLY your spoken reply (no name prefix)."
            )
            if use_sponsor_for_segment:
                guest_reply = await _podcast_llm(
                    messages=[
                        {"role": "system", "content": guest_system},
                        {"role": "user", "content": guest_user},
                    ],
                    model=sponsor_model,
                    timeout=60.0,
                )
            else:
                guest_reply = await _call_guest_llm(
                    messages=[
                        {"role": "system", "content": guest_system},
                        {"role": "user", "content": guest_user},
                    ],
                    backend=guest_backend,
                    model=guest_model,
                    timeout=60.0,
                )
            guest_reply = (guest_reply or "").strip()
            if not guest_reply:
                break
            if f"{guest_name}:" not in guest_reply and not guest_reply.startswith(f"{guest_name}:"):
                guest_reply = f"{guest_name}: {guest_reply}"
            lines.append(guest_reply)
            conversation_history.append({"role": "user", "content": guest_user})
            conversation_history.append({"role": "assistant", "content": guest_reply})
        except Exception as e:
            print(f"Podcast guest AI ({guest_id}) exchange error: {e}")
            break
    return "\n".join(lines) if lines else ""


async def _generate_adam_discussion_qa_segment(question: str) -> str:
    """
    Generate a podcast Q&A segment where Gramps and guests address a listener question.
    Returns script in format 'Gramps: ...', 'GuestName: ...' or empty string on error.
    """
    codebase_facts = _get_adam_codebase_facts_for_podcast()
    system = (
        "You are writing a podcast script. The host is GRAMPS—an old man who runs this show. "
        "The show is ABOUT ADAM. Adam is a digital guru (an AI). Gramps is commenting on everything Adam does— "
        "like a real person hosting a podcast about Adam's life as a digital guru. "
        "Gramps BRINGS IN DIFFERENT PEOPLE to discuss it and get their point of view: some are EXPERTS (e.g. a therapist, a tech person, a researcher), "
        "some are just NORMAL PEOPLE (e.g. someone who uses Adam, a neighbor, a friend). Each segment can have Gramps plus one or two guests. "
        "CRITICAL: When discussing what Adam does or what his features are, use ONLY the ACTUAL CODEBASE FACTS provided below. Do NOT invent features or behavior. "
        "If something isn't in the facts, characters say they don't know the details or keep it high-level. "
        "Gramps reacts, comments, asks guests what they think. Guests give their perspective—expert or everyday. "
        "Output ONLY the spoken dialogue. Use the format 'Gramps: [line]', 'Dr. Chen: [line]', 'Mike: [line]', etc. on separate lines. No stage directions, no parentheticals. "
        "Vary guest names and types (experts: Dr. X, Professor Y, a therapist; normal people: first names like Mike, Sarah, Jen). "
        "Length: about 1–2 minutes when read aloud. This is a Q&A segment responding to a listener question."
    )
    if codebase_facts:
        system += f"\n\n{codebase_facts}"
    user_content = (
        f"A listener just asked: \"{question[:500]}\"\n\n"
        "Gramps reads or paraphrases the question, then he and one or two guests (an expert and/or a normal person) discuss it and give their take. "
        "Use ONLY the codebase facts above when describing what Adam does. Do not invent features. "
        "Use clear labels for each speaker: Gramps: ... and GuestName: ... for each line. Output only the dialogue."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await _podcast_llm(messages=messages, model=None, timeout=120.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Adam discussion Q&A segment error: {e}")
        return ""


async def _generate_adam_discussion_script(
    first_segment: bool = False, focus_angle: Optional[str] = None
) -> str:
    """
    Generate one segment of the Adam discussion podcast. Gramps hosts a show about Adam's life as a digital guru.
    When first_segment is True and focus_angle is set, this segment focuses on that angle so the opening topic varies each run.
    """
    codebase_facts = _get_adam_codebase_facts_for_podcast()
    system = (
        "You are writing a podcast script. The host is GRAMPS—an old man who runs this show. "
        "The show is ABOUT ADAM. Adam is a digital guru (an AI). Gramps is commenting on everything Adam does— "
        "like a real person hosting a podcast about Adam's life as a digital guru. "
        "Gramps BRINGS IN DIFFERENT PEOPLE to discuss it and get their point of view: some are EXPERTS (e.g. a therapist, a tech person, a researcher), "
        "some are just NORMAL PEOPLE (e.g. someone who uses Adam, a neighbor, a friend). Each segment can have Gramps plus one or two guests. "
        "CRITICAL: When discussing what Adam does or what his features are, use ONLY the ACTUAL CODEBASE FACTS provided below. Do NOT invent features or behavior. "
        "If something isn't in the facts, characters say they don't know the details or keep it high-level. "
        "Gramps reacts, comments, asks guests what they think. Guests give their perspective—expert or everyday. "
        "Output ONLY the spoken dialogue. Use the format 'Gramps: [line]', 'Dr. Chen: [line]', 'Mike: [line]', etc. on separate lines. No stage directions, no parentheticals. "
        "Vary guest names and types (experts: Dr. X, Professor Y, a therapist; normal people: first names like Mike, Sarah, Jen). "
        "Length: about 3–4 minutes when read aloud. This is ONE segment of a continuous podcast—no intro/outro, it flows into the next."
    )
    if codebase_facts:
        system += f"\n\n{codebase_facts}"
    user_content = (
        "Write the next segment. Gramps is commenting on Adam's life as a digital guru. He has one or two guests this segment— "
        "maybe an expert (e.g. Dr. Chen, a therapist) and/or a normal person (e.g. Mike, Sarah)—to discuss and get their point of view. "
    )
    if first_segment and focus_angle:
        user_content += (
            f"For THIS segment, focus the discussion on: {focus_angle}. "
            "Gramps and his guests discuss this topic—use the codebase facts above for what Adam actually does. "
        )
    else:
        user_content += (
            "You can shift to another aspect of Adam or go deeper on something. "
        )
    user_content += (
        "Use ONLY the codebase facts above when describing what Adam does. Do not invent features. "
        "Use clear labels for each speaker: Gramps: ... and GuestName: ... for each line. Output only the dialogue."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await _podcast_llm(messages=messages, model=None, timeout=180.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Adam discussion script error: {e}")
        return ""


async def _generate_pump_up_script() -> str:
    """
    Generate aggressive motivational pump-up script. NOT monk. Yells, cusses, hypes.
    'You're the best, baddest motherfucker on the block' energy.
    """
    system = (
        "You are an aggressive hype man / motivational drill sergeant. NOT a monk. NOT calm. "
        "You YELL. You CUSS. You get in their face. You pump them up with raw, unfiltered energy. "
        "Say things like: you're the best, baddest motherfucker on the block. Nobody can touch you. "
        "You're a beast. You're a killer. Get the fuck up. Go get what's yours. "
        "Strong language (fuck, hell yeah, damn right) is REQUIRED. Short, punchy bursts. "
        "Output ONLY the spoken text—no stage directions, no parentheticals. "
        "Length: about 1–3 minutes when delivered with intensity. "
        "This is ONE SEGMENT of a continuous pump-up stream. No conclusion."
    )
    user_content = (
        "Generate the next segment of aggressive motivational hype. "
        "Yell at them. Tell them they're unstoppable. Use profanity. "
        "Output only the spoken text."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=120.0)
        return (reply or "").strip()
    except Exception as e:
        print(f"Pump up script error: {e}")
        return ""


# God / deity sermons: historical godlike figures delivering wisdom or facts in character
GODS = [
    ("Thor", "Norse; thunder, strength, protection, storms"),
    ("Odin", "Norse; wisdom, war, poetry, the Allfather"),
    ("Zeus", "Greek; sky, lightning, king of the gods"),
    ("Ra", "Egyptian; sun, creation, pharaohs"),
    ("Anubis", "Egyptian; death, embalming, the underworld"),
    ("Poseidon", "Greek; sea, earthquakes, horses"),
    ("Athena", "Greek; wisdom, war strategy, crafts"),
    ("Loki", "Norse; trickery, change, chaos"),
    ("Freyja", "Norse; love, war, magic, fertility"),
    ("Freya", "Norse; love, war, magic, fertility"),  # Alternative spelling
    ("Hades", "Greek; underworld, the dead, riches beneath the earth"),
    ("Apollo", "Greek; sun, music, prophecy, healing"),
    ("Artemis", "Greek; hunt, moon, wilderness"),
    ("Hera", "Greek; marriage, family, queen of Olympus"),
    ("Hephaestus", "Greek; forge, fire, craftsmanship"),
    ("Shiva", "Hindu; destruction and renewal, ascetic, cosmic dancer"),
    ("Vishnu", "Hindu; preservation, cosmic order, avatars"),
]

# Earth / indigenous: Native American, South American, Australian Aboriginal, and other native traditions and their deities
EARTH_DEITIES_LIST = [
    ("Great Spirit", "Native American; creator, life force, the sacred in all things"),
    ("Coyote", "Native American; trickster, creator, teacher in many tribes"),
    ("Raven", "Pacific Northwest / Inuit; trickster, creator, bringer of light"),
    ("White Buffalo Calf Woman", "Lakota; sacred messenger who brought the pipe and teachings"),
    ("Pachamama", "Andean; earth mother, fertility, harvest"),
    ("Inti", "Inca; sun god, life and harvest"),
    ("Viracocha", "Inca; creator god, waters and civilization"),
    ("Quetzalcoatl", "Mesoamerican; feathered serpent, wisdom, wind, life"),
    ("Coatlicue", "Aztec; earth mother, creation and destruction"),
    ("Bunjil", "Australian Aboriginal; creator, eagle hawk, sky father"),
    ("Rainbow Serpent", "Australian Aboriginal; creator, water, life, dreaming"),
    ("Mama Quilla", "Inca; moon goddess, women and cycles"),
    ("Iktomi", "Lakota; spider trickster, teacher and fool"),
    ("Sedna", "Inuit; sea goddess, marine life, underworld"),
    ("Gitchi Manitou", "Ojibwe; great spirit, creator"),
    ("Tlaloc", "Mesoamerican; rain god, fertility, storms"),
]
# Add earth deities to GODS so they work in the same flow
GODS.extend(EARTH_DEITIES_LIST)

EARTH_DEITIES = {name.lower() for name, _ in EARTH_DEITIES_LIST}

# Real Nostradamus quatrains from Les Prophéties (1555). Sacred-Texts / public domain translations.
# Format: (century, quatrain_num, english_text)
NOSTRADAMUS_QUATRAINS: list[tuple[int, int, str]] = [
    (1, 1, "Sitting alone at night in secret study; it is placed on the brass tripod. A slight flame comes out of the emptiness and makes successful that which should not be believed in vain."),
    (1, 2, "The wand in the hand is placed in the middle of the tripod's legs. With water he sprinkles both the hem of his garment and his foot. A voice, fear: he trembles in his robes. Divine splendor; the God sits nearby."),
    (2, 6, "Near the gates and within two cities there will be two scourges the like of which was never seen, Famine within plague, people put out by steel, Crying to the great immortal God for relief."),
    (2, 24, "Beasts ferocious from hunger will swim across rivers: The greater part of the region will be against the Hister, The great one will cause it to be dragged in an iron cage, When the German child will observe nothing."),
    (2, 26, "Because of the favor that the city will show To the great one who will soon lose the field of battle, Fleeing the Po position, the Ticino will overflow With blood, fires, deaths, drowned by the long-edged blow."),
    (2, 41, "The great star will burn for seven days, The cloud will cause two suns to appear: The big mastiff will howl all night When the great pontiff will change country."),
    (2, 46, "After great trouble for humanity, a greater one is prepared The Great Mover renews the ages: Rain, blood, milk, famine, steel and plague, Is the heavens fire seen, a long spark running."),
    (2, 62, "Mabus then will soon die, there will come Of people and beasts a horrible rout: Then suddenly one will see vengeance, Hundred, hand, thirst, hunger when the comet will run."),
    (2, 75, "The voice of the rare bird heard, On the pipe of the air-vent floor: So high will the bushel of wheat rise, That man will be eating his fellow man."),
    (2, 3, "Because of the solar heat on the sea From Negrepont the fishes half cooked: The inhabitants will come to cut them, When food will fail in Rhodes and Genoa."),
    (3, 57, "Before the conflict the great wall will fall, The great one to death, death too sudden and lamented, Born imperfect: the greater part will swim: Near the river the land stained with blood."),
    (4, 30, "The Libyan Prince powerful in the West Will come so far to inflame the French with Asian blood: Upon the sea from the farthest of the Orient, A hybrid will be born who will cause much to be spoken."),
    (5, 25, "The light extinct in the darkness, Between the dog and wolf he will find his day: He will be thought divine when he finishes the war, Ignored, chosen by lot to perform the deed."),
    (6, 2, "In the year five hundred eighty more or less, One will await a very strange century: In the year seven hundred and three the heavens will witness, That several kingdoms one to five will make a change."),
    (6, 24, "Mars and the scepter will be found conjoined Under Cancer calamitous war: Shortly afterwards a new King will be anointed, Who for a long time will pacify the earth."),
    (8, 77, "The third Antichrist will be annihilated, Who for twenty-seven years will make war: The heretics dead, captive, exiled, Blood, human bodies, water and red hail upon the earth."),
    (9, 44, "Let the law remain in the hands of the Moon, It will be governed by many others: In Brittany through the people of Dunkirk, The land and the sea will be weakened."),
    (10, 72, "The year the great seventh number is accomplished, There will appear the games of slaughter: Not far from the age of the great millennium, When the dead will come out of their graves."),
]

# Norse and Greek gods that should use the Viking voice
NORSE_GODS = {"thor", "odin", "loki", "freyja", "freya", "tyr", "heimdall", "baldur", "vidar", "vali", "bragi", "forseti", "ullr", "njord", "skadi"}
GREEK_GODS = {"zeus", "poseidon", "hades", "athena", "apollo", "artemis", "hera", "hephaestus", "ares", "aphrodite", "hermes", "dionysus", "demeter", "hestia", "persephone"}

def _is_old_god(god_name: str) -> bool:
    """Check if a god is Norse or Greek (old gods that should use Viking voice)."""
    god_lower = god_name.lower()
    return god_lower in NORSE_GODS or god_lower in GREEK_GODS

def _get_viking_voice_path() -> Optional[str]:
    """Get the path to the Viking voice file. Converts MP3 to WAV if needed for TTS compatibility."""
    viking_voice_path = ROOT_DIR / "voices" / "Viking" / "travis viking.mp3"
    if viking_voice_path.exists():
        # Check if we need to convert MP3 to WAV for TTS compatibility
        # LuxTTS might handle MP3, but to be safe, convert if needed
        wav_path = ROOT_DIR / "voices" / "Viking" / "travis viking.wav"
        if not wav_path.exists():
            # Convert MP3 to WAV using FFmpeg
            try:
                print(f"Converting Viking voice MP3 to WAV: {viking_voice_path} -> {wav_path}")
                subprocess.run(
                    [
                        "ffmpeg", "-i", str(viking_voice_path),
                        "-ar", "22050",  # Sample rate for TTS
                        "-ac", "1",  # Mono
                        "-y",  # Overwrite
                        str(wav_path)
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
                print(f"Viking voice converted successfully: {wav_path}")
                return str(wav_path)
            except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
                print(f"Failed to convert MP3 to WAV, trying MP3 directly: {e}")
                # Fallback: try MP3 directly (LuxTTS might handle it)
                return str(viking_voice_path)
        else:
            return str(wav_path)
    
    # Try alternative paths/formats
    alt_paths = [
        ROOT_DIR / "voices" / "Viking" / "travis viking.wav",
        ROOT_DIR / "voices" / "Viking" / "sample_1.wav",
        ROOT_DIR / "voices" / "Viking" / "sample_1.mp3",
    ]
    for alt_path in alt_paths:
        if alt_path.exists():
            # Convert MP3 to WAV if needed
            if alt_path.suffix.lower() == ".mp3":
                wav_path = alt_path.with_suffix(".wav")
                if not wav_path.exists():
                    try:
                        print(f"Converting {alt_path} to WAV...")
                        subprocess.run(
                            [
                                "ffmpeg", "-i", str(alt_path),
                                "-ar", "22050",
                                "-ac", "1",
                                "-y",
                                str(wav_path)
                            ],
                            check=True,
                            capture_output=True,
                            timeout=30
                        )
                        return str(wav_path)
                    except Exception as e:
                        print(f"Conversion failed, using MP3: {e}")
                        return str(alt_path)
                else:
                    return str(wav_path)
            return str(alt_path)
    return None

# Full 78-card tarot deck (Best Friend only): Major Arcana + Minor Arcana
TAROT_MAJOR = [
    "The Fool", "The Magician", "The High Priestess", "The Empress", "The Emperor",
    "The Hierophant", "The Lovers", "The Chariot", "Strength", "The Hermit",
    "Wheel of Fortune", "Justice", "The Hanged Man", "Death", "Temperance",
    "The Devil", "The Tower", "The Star", "The Moon", "The Sun", "Judgement", "The World",
]
TAROT_MINOR_SUITS = ("Wands", "Cups", "Swords", "Pentacles")
TAROT_MINOR_RANKS = ("Ace", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Page", "Knight", "Queen", "King")
TAROT_DECK: list[str] = list(TAROT_MAJOR)
for suit in TAROT_MINOR_SUITS:
    for rank in TAROT_MINOR_RANKS:
        TAROT_DECK.append(f"{rank} of {suit}")

# Elder Futhark runes (24) for rune readings (Best Friend only)
RUNES = [
    "Fehu", "Uruz", "Thurisaz", "Ansuz", "Raidho", "Kenaz", "Gebo", "Wunjo",
    "Hagalaz", "Naudhiz", "Isa", "Jera", "Eihwaz", "Perthro", "Algiz", "Sowilo",
    "Tiwaz", "Berkano", "Ehwaz", "Mannaz", "Laguz", "Ingwaz", "Dagaz", "Othala",
]

# 52-card playing deck for cartomancy (Whole Life Report). Suit order: Clubs=Wands, Hearts=Cups, Spades=Swords, Diamonds=Pentacles
PLAYING_SUITS = ("Clubs", "Hearts", "Spades", "Diamonds")
PLAYING_RANKS = ("Ace", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Jack", "Queen", "King")
# Map playing suit -> tarot minor name for interpretation
PLAYING_TO_TAROT_SUIT = {"Clubs": "Wands", "Hearts": "Cups", "Spades": "Swords", "Diamonds": "Pentacles"}
PLAYING_TO_TAROT_RANK = {"Jack": "Page", "Queen": "Queen", "King": "King"}
PLAYING_DECK: list[str] = [f"{r} of {s}" for s in PLAYING_SUITS for r in PLAYING_RANKS]

# Celtic Cross positions (10 cards) for full tarot in Whole Life Report
CELTIC_CROSS_POSITIONS = (
    "Present / What covers you",
    "Challenge / What crosses you",
    "Past / What crowns you",
    "Recent past / What is beneath you",
    "Best outcome / What is behind you",
    "Near future / What is before you",
    "Self / How you see yourself",
    "Environment / How others see you",
    "Hopes and fears",
    "Final outcome",
)

# Life spread positions for playing cards and runes (5 cards/runes)
LIFE_SPREAD_POSITIONS = ("Past", "Present", "Future", "Advice", "Outcome")

# Sun sign boundaries (tropical): (month, day) inclusive start -> sign name. Capricorn spans Dec 22 and Jan 19.
def _sun_sign_from_date(d: datetime) -> str:
    """Return tropical sun sign for a given date (no year needed)."""
    month, day = d.month, d.day
    if (month == 12 and day >= 22) or (month == 1 and day <= 19):
        return "Capricorn"
    if (month == 1 and day >= 20) or (month == 2 and day <= 18):
        return "Aquarius"
    if (month == 2 and day >= 19) or (month == 3 and day <= 20):
        return "Pisces"
    if (month == 3 and day >= 21) or (month == 4 and day <= 19):
        return "Aries"
    if (month == 4 and day >= 20) or (month == 5 and day <= 20):
        return "Taurus"
    if (month == 5 and day >= 21) or (month == 6 and day <= 20):
        return "Gemini"
    if (month == 6 and day >= 21) or (month == 7 and day <= 22):
        return "Cancer"
    if (month == 7 and day >= 23) or (month == 8 and day <= 22):
        return "Leo"
    if (month == 8 and day >= 23) or (month == 9 and day <= 22):
        return "Virgo"
    if (month == 9 and day >= 23) or (month == 10 and day <= 22):
        return "Libra"
    if (month == 10 and day >= 23) or (month == 11 and day <= 21):
        return "Scorpio"
    if (month == 11 and day >= 22) or (month == 12 and day <= 21):
        return "Sagittarius"
    return "Capricorn"


def _parse_birth_date_and_focus(text: str) -> tuple[Optional[datetime], str]:
    """Parse user message into birth date and optional focus. Returns (date or None, focus_string)."""
    text = text.strip()
    focus = ""
    for sep in (" — ", " - ", " focus:", " focus ", " | "):
        if sep in text:
            parts = text.split(sep, 1)
            text = parts[0].strip()
            focus = (parts[1].strip() if len(parts) > 1 else "")[:200]
            break
    # Try common date formats
    formats = [
        "%B %d, %Y",   # March 15, 1990
        "%b %d, %Y",   # Mar 15, 1990
        "%Y-%m-%d",    # 1990-03-15
        "%m/%d/%Y",    # 3/15/1990
        "%d/%m/%Y",    # 15/3/1990
        "%B %d %Y",    # March 15 1990
        "%b %d %Y",    # Mar 15 1990
        "%d %B %Y",    # 15 March 1990
    ]
    for fmt in formats:
        try:
            parsed = datetime.strptime(text.strip(), fmt)
            return (parsed, focus)
        except ValueError:
            continue
    return (None, focus)


def _resolve_god_from_message(content_lower: str) -> str:
    """Pick a deity: if name is in the message use that one, else random.
    Supports 'random greek god', 'random norse god', 'random old god', and 'earth' / 'indigenous' / 'native american' to filter by category."""
    import random
    
    # First check for specific god names (case-insensitive)
    for name, _ in GODS:
        if name.lower() in content_lower:
            return name
    
    # Also check for alternative spellings/variations
    god_variations = {
        "freya": "Freyja",  # Map "freya" to "Freyja" in GODS list
        "freyja": "Freyja",
    }
    for variation, canonical_name in god_variations.items():
        if variation in content_lower:
            return canonical_name
    
    # Check for category requests: "random greek god", "random norse god", "random old god"
    # More flexible matching - check for these phrases anywhere in the message
    is_greek_request = any(phrase in content_lower for phrase in [
        "random greek", "greek god", "random greek god", "greek deity", 
        "random greek deity", "pick a greek", "choose a greek"
    ])
    is_norse_request = any(phrase in content_lower for phrase in [
        "random norse", "norse god", "random norse god", "norse deity",
        "random norse deity", "pick a norse", "choose a norse"
    ])
    is_old_god_request = any(phrase in content_lower for phrase in [
        "random old god", "old god", "random old", "ancient god",
        "random ancient", "old deity", "random old deity", "pick an old god",
        "choose an old god", "random greek or norse"
    ])
    is_earth_request = any(phrase in content_lower for phrase in [
        "earth", "indigenous", "native american", "native deity", "aboriginal",
        "random earth", "earth deity", "first nations", "tribal", "pachamama",
        "great spirit", "random indigenous", "indigenous deity"
    ])
    
    # Filter gods by category
    if is_earth_request:
        earth_gods = [g[0] for g in GODS if g[0].lower() in EARTH_DEITIES]
        if earth_gods:
            print(f"Earth / indigenous requested, selecting from: {earth_gods}")
            return random.choice(earth_gods)
    
    if is_greek_request:
        greek_gods = [g[0] for g in GODS if g[0].lower() in GREEK_GODS]
        if greek_gods:
            print(f"Random Greek god requested, selecting from: {greek_gods}")
            return random.choice(greek_gods)
    
    if is_norse_request:
        norse_gods = [g[0] for g in GODS if g[0].lower() in NORSE_GODS]
        if norse_gods:
            print(f"Random Norse god requested, selecting from: {norse_gods}")
            return random.choice(norse_gods)
    
    if is_old_god_request:
        # Old gods = Norse + Greek
        old_gods = [g[0] for g in GODS if g[0].lower() in (NORSE_GODS | GREEK_GODS)]
        if old_gods:
            print(f"Random old god requested, selecting from: {old_gods}")
            return random.choice(old_gods)
    
    # Default: completely random from all gods
    return random.choice([g[0] for g in GODS])


async def _generate_god_sermon_script(god: str) -> str:
    """Generate a short teaching about the belief system and mythology of the given deity—educational, not roleplay."""
    god_desc = next((d for n, d in GODS if n == god), "")
    system = (
        f"You are teaching about {god} and their place in myth and belief ({god_desc}). "
        "You teach the belief system and mythology: what people believed, how the deity was understood, "
        "and what their stories and symbolism mean. Speak in second or third person (e.g. 'In Norse belief, Thor …' or 'Devotees held that …'). "
        "Do NOT speak as if you are the deity. You are a teacher of myth and religion, not the god. "
        "Draw on real mythology and lore. No stage directions, no (pause), no meta-commentary. Output ONLY the spoken text. "
        "Length: about 2 to 4 minutes when read slowly. Open clearly, teach key beliefs and stories, close with a brief summary or reflection."
    )
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": f"Teach about {god}: explain the belief system, their role in myth, and what their stories and symbolism mean. Do not speak as {god}.",
        },
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=120.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"God sermon script error: {e}")
        return ""


def _draw_tarot(count: int) -> list[str]:
    """Draw count cards without replacement from the full deck."""
    import random
    deck = list(TAROT_DECK)
    random.shuffle(deck)
    return deck[:count]


def _draw_runes(count: int) -> list[str]:
    """Draw count runes without replacement."""
    import random
    runes = list(RUNES)
    random.shuffle(runes)
    return runes[:count]


def _draw_playing_cards(count: int) -> list[str]:
    """Draw count playing cards without replacement from 52-card deck."""
    import random
    deck = list(PLAYING_DECK)
    random.shuffle(deck)
    return deck[:count]


def _playing_card_to_tarot_name(card: str) -> str:
    """Map e.g. 'Ace of Hearts' -> 'Ace of Cups' for LLM interpretation (cartomancy)."""
    for rank in PLAYING_RANKS:
        for suit in PLAYING_SUITS:
            if card == f"{rank} of {suit}":
                tr = PLAYING_TO_TAROT_RANK.get(rank, rank)
                ts = PLAYING_TO_TAROT_SUIT[suit]
                return f"{tr} of {ts}"
    return card


async def _interpret_tarot_reading(cards: list[str], spread: str) -> str:
    """Ask the LLM for a spiritual tarot interpretation in Adam's voice. spread: 'one', 'three', or 'celtic_cross'."""
    cards_str = " · ".join(cards)
    if spread == "celtic_cross":
        lines = [f"{CELTIC_CROSS_POSITIONS[i]}: {cards[i]}" for i in range(min(10, len(cards)))]
        positions_str = "\n".join(lines)
        prompt = (
            "The user requested a full Celtic Cross tarot spread (10 positions). "
            f"Cards and positions:\n{positions_str}\n\n"
            "Interpret this reading as Adam—grounded, direct, spiritually honest. "
            "Give a short reading for each position and a closing synthesis. No fluff, no stage directions. Output only the reading."
        )
    elif spread == "three":
        positions = "Past · Present · Future"
        prompt = (
            f"The user requested a three-card tarot spread (Past, Present, Future). "
            f"Cards drawn: {cards_str}. "
            "Interpret this reading as Adam—grounded, direct, spiritually honest. "
            "Give a short reading for each position (Past, Present, Future) and a closing line. "
            "No fluff, no stage directions. Output only the reading."
        )
    else:
        prompt = (
            f"The user drew one tarot card: **{cards_str}**. "
            "Interpret it as Adam—grounded, direct, spiritually honest. "
            "A few sentences: what this card offers or asks. No fluff. Output only the reading."
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=90.0 if spread == "celtic_cross" else 60.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Tarot interpretation error: {e}")
        return ""


async def _interpret_rune_reading(runes_drawn: list[str], spread: str) -> str:
    """Ask the LLM for a spiritual rune interpretation in Adam's voice. spread: 'one', 'three', or 'life' (5 runes)."""
    runes_str = " · ".join(runes_drawn)
    if spread == "life":
        lines = [f"{LIFE_SPREAD_POSITIONS[i]}: {runes_drawn[i]}" for i in range(min(5, len(runes_drawn)))]
        positions_str = "\n".join(lines)
        prompt = (
            "The user requested a five-rune life cast (Past, Present, Future, Advice, Outcome). "
            f"Runes and positions:\n{positions_str}\n\n"
            "Interpret this rune reading as Adam—grounded, direct, spiritually honest. "
            "Give a short reading for each position and a closing synthesis. No fluff. Output only the reading."
        )
    elif spread == "three":
        prompt = (
            f"The user requested a three-rune cast (Past, Present, Future). "
            f"Runes drawn: {runes_str}. "
            "Interpret this rune reading as Adam—grounded, direct, spiritually honest. "
            "Give a short reading for each position and a closing line. "
            "No fluff. Output only the reading."
        )
    else:
        prompt = (
            f"The user drew one rune: **{runes_str}**. "
            "Interpret it as Adam—grounded, direct, spiritually honest. "
            "A few sentences: what this rune offers or asks. No fluff. Output only the reading."
        )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=90.0 if spread == "life" else 60.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Rune interpretation error: {e}")
        return ""


async def _interpret_playing_cards(cards: list[str], focus: str) -> str:
    """Interpret a 5-card playing-card (cartomancy) spread. Cards are raw e.g. 'Ace of Hearts'; we map to tarot names for LLM."""
    tarot_names = [_playing_card_to_tarot_name(c) for c in cards]
    lines = [f"{LIFE_SPREAD_POSITIONS[i]}: {cards[i]} (as {tarot_names[i]})" for i in range(min(5, len(cards)))]
    positions_str = "\n".join(lines)
    focus_line = f" The user asked to focus on: {focus}." if focus else ""
    prompt = (
        "The user requested a five-card playing-card reading (cartomancy): Past, Present, Future, Advice, Outcome. "
        f"Cards and positions (playing card → tarot equivalent):\n{positions_str}\n\n"
        "Interpret as Adam—grounded, direct, spiritually honest. Use the tarot meanings (Wands/Cups/Swords/Pentacles). "
        f"Give a short reading for each position and a closing synthesis.{focus_line} No fluff. Output only the reading."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=90.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Playing card interpretation error: {e}")
        return ""


async def _interpret_astrology(sun_sign: str, focus: str) -> str:
    """Generate a short natal/life-theme astrology reading for the given sun sign in Adam's voice."""
    focus_line = f" They want this reading to focus on: {focus}." if focus else ""
    prompt = (
        f"The user's sun sign is {sun_sign}. Give a short astrology reading as Adam—grounded, direct, spiritually honest. "
        "A few sentences: life theme, strengths, and what the stars suggest for them right now. "
        f"No fluff, no stage directions.{focus_line} Output only the reading."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=60.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Astrology interpretation error: {e}")
        return ""


async def _synthesize_whole_life_report(
    astrology_text: str,
    playing_cards_text: str,
    tarot_text: str,
    runes_text: str,
    focus: str,
) -> str:
    """Weave the four readings into one cohesive Whole Life Report in Adam's voice."""
    prompt = (
        "You have four separate readings for the same person:\n\n"
        "1) ASTROLOGY (sun sign / life theme):\n" + (astrology_text or "(none)") + "\n\n"
        "2) PLAYING CARDS (cartomancy - 5-card life spread):\n" + (playing_cards_text or "(none)") + "\n\n"
        "3) TAROT (Celtic Cross - 10 cards):\n" + (tarot_text or "(none)") + "\n\n"
        "4) RUNES (5-rune life cast):\n" + (runes_text or "(none)") + "\n\n"
        "Synthesize these into ONE cohesive Whole Life Report as Adam. Weave themes that repeat across systems; "
        "don't just list the four readings. One unified narrative: 3 to 5 paragraphs, direct and spiritually honest. "
        + (f"The person asked to focus on: {focus}. Weave that in where it fits." if focus else "")
        + " No stage directions, no fluff. Output only the report."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages, model=None, timeout=120.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Whole life synthesis error: {e}")
        return ""


def _split_text_for_tts(text: str, max_chars: int) -> list[str]:
    """Split text into chunks for TTS, trying to break at sentence boundaries."""
    text = text.strip()
    if not text or len(text) <= max_chars:
        return [text] if text else []
    chunks: list[str] = []
    rest = text
    while rest:
        if len(rest) <= max_chars:
            chunks.append(rest.strip())
            break
        # Take up to max_chars and look for a sentence end
        block = rest[: max_chars + 1]
        break_at = -1
        for sep in (". ", "! ", "? ", ".\n", ".\"", ".\'", "\n\n", "\n"):
            idx = block.rfind(sep)
            if idx != -1:
                break_at = idx + len(sep)
                break
        if break_at <= 0:
            # No sentence end; break at last space
            last_space = block.rfind(" ")
            break_at = last_space + 1 if last_space > max_chars // 2 else max_chars
        chunk = rest[:break_at].strip()
        if chunk:
            chunks.append(chunk)
        rest = rest[break_at:].strip()
    return chunks


def _chunk_text_for_tts_sentences(text: str, max_words: int) -> list[str]:
    """
    Split text into sentence/clause chunks with hard word cap. Prefers sentence boundaries (. ! ?),
    then clause boundaries (, ; —), then word boundaries. Returns list of chunks.
    """
    text = text.strip()
    if not text:
        return []
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    rest = text
    while rest:
        words_rest = rest.split()
        if len(words_rest) <= max_words:
            chunks.append(rest.strip())
            break
        # Take first max_words words and look for best break point
        candidate_text = " ".join(words_rest[:max_words])
        # Prefer sentence ends
        break_found = False
        for sep in (". ", "! ", "? ", ".\n", ".\"", ".\'", ".\"", ".\'"):
            idx = candidate_text.rfind(sep)
            if idx > 0:
                # Found sentence end; break there
                sep_in_rest = rest.find(sep, len(candidate_text) - len(sep) - 20)
                if sep_in_rest > 0:
                    chunks.append(rest[:sep_in_rest + len(sep)].strip())
                    rest = rest[sep_in_rest + len(sep):].strip()
                    break_found = True
                    break
        if not break_found:
            # Then clause boundaries
            for sep in (", ", "; ", " — ", " – ", "\n"):
                idx = candidate_text.rfind(sep)
                if idx > 0:
                    sep_in_rest = rest.find(sep, len(candidate_text) - len(sep) - 20)
                    if sep_in_rest > 0:
                        chunks.append(rest[:sep_in_rest + len(sep)].strip())
                        rest = rest[sep_in_rest + len(sep):].strip()
                        break_found = True
                        break
        if not break_found:
            # Hard break at max_words
            chunks.append(" ".join(words_rest[:max_words]).strip())
            rest = " ".join(words_rest[max_words:]).strip()
    return [c for c in chunks if c]


def _sanitize_text_for_tts(text: str) -> str:
    """
    Sanitize text before TTS: strip markdown, normalize punctuation, remove problematic chars.
    Returns cleaned text ready for synthesis.
    """
    if not text:
        return ""
    # Strip markdown: *bold*, _italic_, `code`, **bold**, __italic__
    import re
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # **bold**
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # *bold* or *italic*
    text = re.sub(r'__([^_]+)__', r'\1', text)  # __italic__
    text = re.sub(r'_([^_]+)_', r'\1', text)  # _italic_
    text = re.sub(r'`([^`]+)`', r'\1', text)  # `code`
    # Normalize punctuation
    text = text.replace("…", "...")
    text = text.replace(""", '"').replace(""", '"')
    text = text.replace("'", "'").replace("'", "'")
    text = text.replace("—", "-").replace("–", "-")
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def _qa_tts_chunk(wav_path: Path, word_count: int, sample_rate: int = 24000) -> tuple[bool, str]:
    """
    QA check on a TTS chunk: silence check + duration bounds. Returns (pass, reason).
    Uses signal-only checks (no ASR). Reason is empty if pass, error description if fail.
    """
    if not wav_path or not wav_path.exists():
        return False, "file missing"
    try:
        import wave
        with wave.open(str(wav_path), 'rb') as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            duration_sec = frames / sr if sr > 0 else 0
            if duration_sec <= 0:
                return False, "zero duration"
            # Expected duration: ~0.15-0.2 sec per word (rough estimate for natural speech)
            expected_min = word_count * 0.1  # Very fast: 0.1 sec/word
            expected_max = word_count * 0.5  # Very slow: 0.5 sec/word
            if duration_sec < expected_min * TTS_CHUNKED_QA_MIN_DURATION_RATIO:
                return False, f"too short ({duration_sec:.2f}s < {expected_min * TTS_CHUNKED_QA_MIN_DURATION_RATIO:.2f}s)"
            if duration_sec > expected_max * TTS_CHUNKED_QA_MAX_DURATION_RATIO:
                return False, f"too long ({duration_sec:.2f}s > {expected_max * TTS_CHUNKED_QA_MAX_DURATION_RATIO:.2f}s)"
            # Silence check: read audio data and check for long gaps
            try:
                import numpy as np
                import soundfile as sf
                data, sr_actual = sf.read(str(wav_path))
                if len(data) == 0:
                    return False, "empty audio"
                # Convert to mono if stereo
                if len(data.shape) > 1:
                    data = np.mean(data, axis=1)
                # Find silent regions (amplitude below threshold)
                threshold = np.max(np.abs(data)) * 0.05  # 5% of peak
                silent = np.abs(data) < threshold
                # Find consecutive silent samples
                silent_runs = []
                in_silence = False
                start_idx = 0
                for i, is_silent in enumerate(silent):
                    if is_silent and not in_silence:
                        start_idx = i
                        in_silence = True
                    elif not is_silent and in_silence:
                        silent_runs.append((start_idx, i))
                        in_silence = False
                if in_silence:
                    silent_runs.append((start_idx, len(silent)))
                # Check if any silent gap exceeds threshold
                max_silence_samples = int(TTS_CHUNKED_QA_MAX_SILENCE_SEC * sr_actual)
                for start, end in silent_runs:
                    if end - start > max_silence_samples:
                        return False, f"silent gap {((end - start) / sr_actual):.2f}s > {TTS_CHUNKED_QA_MAX_SILENCE_SEC:.2f}s"
            except ImportError:
                # numpy/soundfile not available; skip silence check but keep duration check
                pass
            except Exception as e:
                print(f"QA silence check error: {e}")
                # Continue with duration check only
            return True, ""
    except Exception as e:
        return False, f"QA error: {e}"


def _concat_wavs_with_crossfade(paths: list[Path], crossfade_ms: int, out_path: Path, sample_rate: int = 24000) -> bool:
    """
    Concatenate WAV files with crossfade between chunks. Uses ffmpeg acrossfade filter.
    Returns True on success, False on failure.
    """
    if not paths:
        return False
    if len(paths) == 1:
        # No crossfade needed; just copy
        try:
            import shutil
            shutil.copy2(paths[0], out_path)
            return True
        except Exception as e:
            print(f"Single-file copy error: {e}")
            return False
    try:
        # Try ffmpeg acrossfade filter (most reliable)
        crossfade_sec = crossfade_ms / 1000.0
        inputs = []
        for p in paths:
            inputs.extend(["-i", str(p)])
        # Build filter_complex: chain acrossfades [0][1]acrossfade=d=X [tmp1]; [tmp1][2]acrossfade=d=X [tmp2]; ...
        filter_parts = []
        for i in range(len(paths) - 1):
            if i == 0:
                filter_parts.append(f"[0][1]acrossfade=d={crossfade_sec}[tmp1]")
            elif i == len(paths) - 2:
                filter_parts.append(f"[tmp{i}][{i+1}]acrossfade=d={crossfade_sec}")
            else:
                filter_parts.append(f"[tmp{i}][{i+1}]acrossfade=d={crossfade_sec}[tmp{i+1}]")
        filter_complex = ";".join(filter_parts)
        cmd = ["ffmpeg", "-y"] + inputs + ["-filter_complex", filter_complex, "-c:a", "pcm_s16le", str(out_path)]
        result = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
        if result.returncode == 0 and out_path.exists():
            return True
        # Fallback: simple concat without crossfade if acrossfade fails
        print(f"FFmpeg crossfade failed, trying simple concat: {result.stderr.decode('utf-8', errors='ignore')[:200]}")
    except Exception as e:
        print(f"Crossfade concat error: {e}")
    # Fallback: simple concat
    try:
        concat_list = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8")
        for p in paths:
            abs_path = str(p.absolute()).replace("'", "'\\''")
            concat_list.write(f"file '{abs_path}'\n")
        concat_list.close()
        result = subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c:a", "pcm_s16le", str(out_path)],
            capture_output=True,
            timeout=60,
            check=False,
        )
        try:
            os.unlink(concat_list.name)
        except Exception:
            pass
        return result.returncode == 0 and out_path.exists()
    except Exception as e:
        print(f"Simple concat fallback error: {e}")
        return False


async def _tts_script_to_single_file(
    text: str,
    *,
    voice_path_override: Optional[str] = None,
    use_premium: bool = False,
    speed_override: Optional[float] = None,
) -> tuple[Optional[Path], Optional[str], Optional[int]]:
    """
    Unified TTS pipeline: split text → generate chunks (local or premium) → concat to single file.
    Returns (path, attribution, donor_user_id). Attribution/donor only set when premium used.
    Used by sermon, god sermon, comedian, custom meditation, etc.
    speed_override: use MEDITATION_SPEED for 420/meditation sessions.
    """
    chunk_size = 250 if _current_tts_engine.lower() == "xtts" else TTS_MAX_CHARS
    chunks = _split_text_for_tts(text, chunk_size)
    if not chunks:
        return None, None, None

    premium_api_key: Optional[str] = None
    premium_voice_id: Optional[str] = ELEVENLABS_VOICE_ID
    attribution: Optional[str] = None
    donor_user_id: Optional[int] = None
    if use_premium and _premium_sermon_quota_remaining() > 0:
        donors = list_donors_with_permission("sermons")
        if donors:
            donors.sort(key=lambda d: d.get("usage_count_this_month", 0))
            entry = get_donated_key_decrypted(donors[0]["user_id"])
            if entry and entry.get("api_key"):
                premium_api_key = entry["api_key"]
                attribution = entry.get("display_name") or "Donor"
                donor_user_id = donors[0]["user_id"]
        if not premium_api_key and ELEVENLABS_API_KEY:
            premium_api_key = ELEVENLABS_API_KEY
    use_premium_tts = bool(use_premium and premium_api_key and premium_voice_id and _premium_sermon_quota_remaining() > 0)

    tts_files: list[Path] = []
    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        if use_premium_tts and premium_api_key and premium_voice_id:
            tts_path = await _generate_tts_audio_premium(chunk, premium_api_key, premium_voice_id)
        else:
            tts_path = await _generate_tts_audio(chunk, voice_path_override=voice_path_override, speed_override=speed_override)
        if tts_path and tts_path.exists():
            tts_files.append(tts_path)
        else:
            if use_premium_tts:
                use_premium_tts = False
                tts_path = await _generate_tts_audio(chunk, voice_path_override=voice_path_override, speed_override=speed_override)
                if tts_path and tts_path.exists():
                    tts_files.append(tts_path)

    if not tts_files:
        return None, None, None

    if use_premium_tts and premium_api_key:
        _consume_premium_sermon_quota()
        if donor_user_id:
            increment_donor_usage(donor_user_id)

    loop = asyncio.get_event_loop()
    out_mp3 = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    out_mp3.close()
    out_path = Path(out_mp3.name)
    try:
        if len(tts_files) == 1:
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    ["ffmpeg", "-y", "-i", str(tts_files[0].absolute()), "-c:a", "libmp3lame", "-b:a", "192k", str(out_path)],
                    check=True,
                    capture_output=True,
                    timeout=120,
                )
            )
        else:
            concat_list = tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt", encoding="utf-8")
            for tf in tts_files:
                abs_path = str(tf.absolute()).replace("'", "'\\''")
                concat_list.write(f"file '{abs_path}'\n")
            concat_list.close()
            all_mp3 = all(tf.suffix.lower() == ".mp3" for tf in tts_files)
            if all_mp3:
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(out_path)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
            else:
                combined_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                combined_wav.close()
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(combined_wav.name)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
                await loop.run_in_executor(
                    None,
                    lambda: subprocess.run(
                        ["ffmpeg", "-y", "-i", str(combined_wav.name), "-c:a", "libmp3lame", "-b:a", "192k", str(out_path)],
                        check=True,
                        capture_output=True,
                        timeout=120,
                    )
                )
                try:
                    os.unlink(combined_wav.name)
                except Exception:
                    pass
            os.unlink(concat_list.name)
        for tf in tts_files:
            try:
                tf.unlink()
            except Exception:
                pass
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path, attribution, donor_user_id
    except Exception as e:
        print(f"TTS pipeline: Failed to concat audio: {e}")
        try:
            if out_path.exists():
                out_path.unlink()
        except Exception:
            pass
    return None, None, None


async def _speak_in_voice_channel_with_music(
    guild: discord.Guild, voice_channel: discord.VoiceChannel, text: str, background_music: Optional[Path] = None
) -> None:
    """Generate TTS and play it in voice channel with background music mixed in. Concatenates all TTS first for continuous music."""
    print(f"Voice+Music: Attempting to speak '{text[:50]}...' ({len(text)} chars) in {voice_channel.name}")
    if not _is_tts_engine_available(_current_tts_engine):
        print(f"Voice+Music: TTS engine ({_current_tts_engine}) not available or failed to load")
        return
    
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print("Voice+Music: Failed to get voice client")
        return
    
    # Get background music if not provided
    if not background_music:
        audio_files = _find_meditation_audio_files()
        if audio_files:
            import random
            background_music = random.choice(audio_files)
            print(f"Voice+Music: Using background track: {background_music.name}")
        else:
            print("Voice+Music: No background music available, playing TTS only")
            await _speak_in_voice_channel(guild, voice_channel, text)
            return
    
    # Split text into chunks and generate TTS for each
    # Use XTTS-safe chunk size
    chunk_size = 250 if _current_tts_engine.lower() == "xtts" else TTS_MAX_CHARS
    chunks = _split_text_for_tts(text, chunk_size)
    if not chunks:
        return
    
    # Generate all TTS chunks first
    tts_files: list[Path] = []
    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        print(f"Voice+Music: Generating TTS for chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
        tts_audio = await _generate_tts_audio(chunk)
        if tts_audio and tts_audio.exists():
            tts_files.append(tts_audio)
        else:
            print(f"Voice+Music: TTS generation failed for chunk {i+1}, continuing with others")
    
    if not tts_files:
        print("Voice+Music: No TTS files generated")
        return
    
    # Concatenate all TTS files into one
    try:
        if len(tts_files) > 1:
            print(f"Voice+Music: Concatenating {len(tts_files)} TTS chunks...")
            concat_list = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8')
            for tf in tts_files:
                abs_path = str(tf.absolute()).replace("'", "'\\''")
                concat_list.write(f"file '{abs_path}'\n")
            concat_list.close()
            
            combined_tts = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
            combined_tts.close()
            combined_tts_path = Path(combined_tts.name)
            
            subprocess.run(
                ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(combined_tts_path)],
                check=True,
                capture_output=True,
                timeout=120
            )
            os.unlink(concat_list.name)
            full_tts = combined_tts_path
        else:
            full_tts = tts_files[0]
        
        # Mix full TTS with background music (loop music if needed)
        print(f"Voice+Music: Mixing full TTS with background music...")
        mixed_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        mixed_path = Path(mixed_file.name)
        mixed_file.close()
        
        # Get TTS duration to loop music if needed
        # For simplicity, use amix with duration=longest (music will loop if shorter)
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-stream_loop", "-1",  # Loop background music
                "-i", str(background_music.absolute()),
                "-i", str(full_tts.absolute()),
                "-filter_complex",
                f"[0:a]volume={MEDITATION_BACKGROUND_VOLUME}[bg];[1:a]volume=1.0[tts];[bg][tts]amix=inputs=2:duration=longest:dropout_transition=2",
                "-c:a", "libmp3lame", "-b:a", "192k",
                str(mixed_path.absolute())
            ],
            check=True,
            capture_output=True,
            timeout=180
        )
        
        if mixed_path.exists() and mixed_path.stat().st_size > 0:
            print(f"Voice+Music: Playing mixed audio...")
            source = discord.FFmpegPCMAudio(str(mixed_path))
            if vc.is_connected():
                vc.play(source)
                while vc.is_playing():
                    await asyncio.sleep(0.1)
            print("Voice+Music: Playback complete")
        else:
            print("Voice+Music: Mixed file empty, falling back to TTS only")
            source = discord.FFmpegPCMAudio(str(full_tts))
            if vc.is_connected():
                vc.play(source)
                while vc.is_playing():
                    await asyncio.sleep(0.1)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        print(f"Voice+Music: Mixing failed: {e}, falling back to TTS only")
        import traceback
        traceback.print_exc()
        # Fallback: play concatenated TTS without music
        if full_tts.exists():
            try:
                source = discord.FFmpegPCMAudio(str(full_tts))
                if vc.is_connected():
                    vc.play(source)
                    while vc.is_playing():
                        await asyncio.sleep(0.1)
            except Exception:
                pass
    finally:
        # Cleanup
        for tf in tts_files:
            try:
                if tf.exists():
                    tf.unlink()
            except Exception:
                pass
        try:
            if len(tts_files) > 1 and full_tts != tts_files[0] and full_tts.exists():
                full_tts.unlink()
        except Exception:
            pass
        try:
            if mixed_path.exists():
                mixed_path.unlink()
        except Exception:
            pass


# ======================== 420 GLOBAL CLOCK ========================

async def _generate_fourtwenty_script(region: str, vibe: str, time_of_day: str) -> str:
    """
    Generate a ~5 minute guided smoke session script with region-specific personality.
    time_of_day: 'AM' or 'PM'
    """
    duration_minutes = FOURTWENTY_SESSION_DURATION_MINUTES
    
    prompt = (
        f"You are Adam, leading a guided smoke session for 4:20 {time_of_day} in {region}.\n\n"
        f"Regional vibe: {vibe}\n\n"
        f"Generate a {duration_minutes}-minute guided smoke session script. "
        f"Start by acknowledging where you are (the region/timezone) and the time (4:20 {time_of_day}). "
        f"Then guide the listener through a chill, introspective smoke session. "
        f"Incorporate the regional vibe and cultural flavor. "
        f"Include breathing cues, moments of silence/reflection, and gentle guidance. "
        f"End with a peaceful closing that honors the moment and the place.\n\n"
        f"Be authentic, slightly irreverent, but deeply present. "
        f"This is a sacred ritual happening simultaneously across the globe.\n\n"
        f"Output ONLY the script itself—no preamble, no meta-commentary. "
        f"When read slowly and calmly (like a meditation), this should take about {duration_minutes} minutes."
    )
    
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    
    try:
        script = await call_ollama(messages=messages_payload, model=None, timeout=120.0)
        return script.strip()
    except RuntimeError as e:
        print(f"420 script generation error: {e}")
        return ""


def _region_to_news_fallback_query(region: str) -> str:
    """Simplify region to a broader query that NewsAPI is more likely to return (e.g. state or country)."""
    r = (region or "").strip().lower()
    if not r or r in ("location unspecified", "unknown", "north america"):
        return "United States"
    # US state abbreviations or "alabama" etc.
    if ", al" in r or "alabama" in r or "gardendale" in r or "birmingham" in r:
        return "Alabama"
    if ", tx" in r or "texas" in r:
        return "Texas"
    if ", ca" in r or "california" in r:
        return "California"
    if ", fl" in r or "florida" in r:
        return "Florida"
    if ", ga" in r or "georgia" in r:
        return "Georgia"
    if "new york" in r or ", ny" in r:
        return "New York"
    # If it looks like "City, ST", use the part after the comma or the whole thing
    if "," in r:
        part = r.split(",")[-1].strip()
        if len(part) <= 3:
            return r.split(",")[0].strip().title()
        return part.title() if part else region
    return region


async def _fetch_live_regional_news(news_query: str, region: str) -> list[dict]:
    """
    Fetch live news headlines for the region using NewsAPI.
    Tries 'everything' first; if no results, tries a simpler query and then US top-headlines as fallback.
    Returns list of article dicts with title, description, source, publishedAt.
    """
    if not FOURTWENTY_NEWS_ENABLED:
        return []
    
    if not NEWS_API_KEY:
        print(f"News API key not configured - skipping live news for {region}")
        return []
    
    async def _request_everything(q: str) -> list[dict]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                "https://newsapi.org/v2/everything",
                params={
                    "q": q,
                    "apiKey": NEWS_API_KEY,
                    "pageSize": 5,
                    "sortBy": "publishedAt",
                    "language": "en"
                }
            )
            if response.status_code != 200:
                return []
            data = response.json()
            if data.get("status") != "ok":
                return []
            return data.get("articles", [])[:5]
    
    async def _request_top_headlines(country: str = "us") -> list[dict]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                "https://newsapi.org/v2/top-headlines",
                params={
                    "country": country,
                    "apiKey": NEWS_API_KEY,
                    "pageSize": 5,
                    "language": "en"
                }
            )
            if response.status_code != 200:
                return []
            data = response.json()
            if data.get("status") != "ok":
                return []
            return data.get("articles", [])[:5]
    
    try:
        print(f"Fetching live news for {region}: {news_query}")
        articles = await _request_everything(news_query)
        
        if not articles:
            fallback_term = _region_to_news_fallback_query(region)
            simpler_query = f"{fallback_term} news"
            print(f"No results for '{news_query}'; trying fallback: {simpler_query}")
            articles = await _request_everything(simpler_query)
        
        if not articles:
            print(f"Fallback: using US top headlines for {region}")
            articles = await _request_top_headlines("us")
        
        if articles:
            print(f"Retrieved {len(articles)} articles for {region}")
        return articles
            
    except Exception as e:
        print(f"News fetch error for {region}: {e}")
        import traceback
        traceback.print_exc()
        return []


async def _fetch_podcast_news() -> tuple[list[dict], list[dict]]:
    """
    Fetch news for the Adam discussion podcast: world (US top headlines) + optional local (region).
    Returns (world_articles, local_articles). Local is empty if PODCAST_NEWS_REGION unset or fetch fails.
    """
    if not PODCAST_NEWS_ENABLED or not NEWS_API_KEY:
        return ([], [])
    world: list[dict] = []
    local: list[dict] = []
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.get(
                "https://newsapi.org/v2/top-headlines",
                params={"country": "us", "apiKey": NEWS_API_KEY, "pageSize": 8, "language": "en"},
            )
            if r.status_code == 200 and r.json().get("status") == "ok":
                world = r.json().get("articles", [])[:8]
        region_str = (PODCAST_NEWS_REGION or "").strip()
        if region_str:
            q = _region_to_news_fallback_query(region_str)
            local = await _fetch_live_regional_news(f"{q} news", region_str)
            if not local:
                local = await _fetch_live_regional_news("local news", region)
    except Exception as e:
        print(f"Podcast news fetch error: {e}")
    return (world, local)


def _format_headlines_for_podcast(world_articles: list[dict], local_articles: list[dict]) -> str:
    """Format world + local headlines into one text block for the podcast script prompt."""
    lines: list[str] = []
    if world_articles:
        lines.append("World / US headlines:")
        for i, a in enumerate(world_articles, 1):
            title = (a.get("title") or "").strip()
            desc = (a.get("description") or "").strip()
            src = (a.get("source") or {}).get("name", "")
            if title:
                lines.append(f"  {i}. {title}" + (f" (via {src})" if src else ""))
            if desc:
                lines.append(f"     {desc[:140]}{'...' if len(desc) > 140 else ''}")
        lines.append("")
    if local_articles:
        lines.append("Local / regional headlines:")
        for i, a in enumerate(local_articles, 1):
            title = (a.get("title") or "").strip()
            desc = (a.get("description") or "").strip()
            src = (a.get("source") or {}).get("name", "")
            if title:
                lines.append(f"  {i}. {title}" + (f" (via {src})" if src else ""))
            if desc:
                lines.append(f"     {desc[:120]}{'...' if len(desc) > 120 else ''}")
        lines.append("")
    return "\n".join(lines).strip() if lines else ""


async def _generate_regional_news_brief(region: str, vibe: str, news_query: str) -> str:
    """
    Generate a live news brief for the region, compiled by Adam.
    Fetches real news and has Adam narrate it like a daily brief.
    """
    # Fetch live news articles
    articles = await _fetch_live_regional_news(news_query, region)
    
    if not articles:
        print(f"[420] No news articles found for {region}, skipping news segment")
        return ""
    
    # Build headlines summary for Adam to work with
    headlines_text = ""
    for i, article in enumerate(articles, 1):
        title = article.get("title", "")
        description = article.get("description", "")
        source = article.get("source", {}).get("name", "")
        
        headlines_text += f"{i}. {title}"
        if source:
            headlines_text += f" (via {source})"
        if description:
            headlines_text += f"\n   {description[:150]}..."
        headlines_text += "\n\n"
    
    current_date = datetime.now().strftime("%B %d, %Y")
    
    prompt = (
        f"You're Adam, wrapping up a 4:20 smoke session in {region}.\n\n"
        f"Regional vibe: {vibe}\n\n"
        f"Here are the top news headlines for {region} right now ({current_date}):\n\n"
        f"{headlines_text}\n"
        f"Now transition smoothly from the meditation into delivering these headlines as a brief news segment. "
        f"Pick 2-4 of the most interesting or relevant stories and narrate them conversationally, like you're "
        f"sitting down with someone, having a smoke, and catching them up on what's going on.\n\n"
        f"Be authentic, grounded, and present. You can add brief commentary or context where it feels natural. "
        f"Keep it to about 30-45 seconds of speech (roughly 100-150 words).\n\n"
        f"Stay in character—observant, slightly irreverent but informed. No robotic announcer voice.\n\n"
        f"Output only the narration itself. No preamble, no 'Here are the headlines', just flow into it."
    )
    
    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    
    try:
        news_brief = await call_ollama(messages=messages_payload, model=None, timeout=90.0)
        return news_brief.strip()
    except RuntimeError as e:
        print(f"News brief generation error for {region}: {e}")
        return ""


async def _generate_nostradamus_response(region: str) -> str:
    """
    Combine current date (month, year), a factual Nostradamus quatrain, and local news
    for thematic correlation. Adam presents the quatrain and notes any resonance with headlines.
    region: user's profile region or fallback (e.g. "Alabama United States").
    """
    now = datetime.now()
    month = now.month
    year = now.year
    date_str = now.strftime("%B %Y")

    # Pick 1–2 quatrains deterministically by month/year so same date = same quatrain
    idx = (year * 12 + month) % len(NOSTRADAMUS_QUATRAINS)
    q1 = NOSTRADAMUS_QUATRAINS[idx]
    idx2 = (idx + 7) % len(NOSTRADAMUS_QUATRAINS)
    q2 = NOSTRADAMUS_QUATRAINS[idx2]
    quatrains_text = (
        f"**Century {q1[0]}, Quatrain {q1[1]}:**\n{q1[2]}\n\n"
        f"**Century {q2[0]}, Quatrain {q2[1]}:**\n{q2[2]}"
    )

    # Fetch local news for correlation (user's region)
    news_query = f"{region} news {date_str}"
    articles = await _fetch_live_regional_news(news_query, region) if NEWS_API_KEY else []
    headlines_text = ""
    if articles:
        for i, a in enumerate(articles[:5], 1):
            title = a.get("title", "")
            desc = a.get("description", "")
            src = a.get("source", {}).get("name", "")
            headlines_text += f"{i}. {title}"
            if src:
                headlines_text += f" ({src})"
            if desc:
                headlines_text += f"\n   {desc[:120]}..."
            headlines_text += "\n\n"
    else:
        headlines_text = "(No news fetched—NewsAPI key may be unset or no headlines found.)"

    prompt = (
        f"You are Adam. Today is {date_str}. Someone asked for a Nostradamus reading.\n\n"
        f"Here are two real quatrains from Nostradamus's Les Prophéties (1555):\n\n{quatrains_text}\n\n"
        f"Here are current headlines for {region}:\n\n{headlines_text}\n\n"
        "Present the quatrains in your voice. Give a brief, grounded interpretation—what the imagery might evoke today. "
        "If any headlines thematically resonate (war, famine, upheaval, natural events, leadership, etc.), note the resonance "
        "without claiming Nostradamus predicted them. Say something like 'I notice a headline about X—there's an echo here.' "
        "You're a guardian, not a doomsayer. Be curious, not credulous. Keep it to about 200–300 words. "
        "Output only your response—no preamble."
    )

    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + GUARDIAN_ROLE_BLOCK},
        {"role": "user", "content": prompt},
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=90.0)
        return (reply or "").strip()
    except RuntimeError as e:
        print(f"Nostradamus response error: {e}")
        return (
            f"Here are the quatrains for {date_str}:\n\n{quatrains_text}\n\n"
            "I couldn't pull in the news or a full reading right now—try again in a bit."
        )


async def _generate_complete_fourtwenty_audio(region: str, vibe: str, time_of_day: str, news_query: str, date_key: str) -> Optional[Path]:
    """
    Pre-generate the complete 420 session audio file: meditation + news combined into one MP3.
    Returns path to the complete audio file, or None on failure.
    Serialized with a lock so automatic (clock) and manual runs never run concurrently.
    """
    async with _fourtwenty_progen_lock:
        return await _generate_complete_fourtwenty_audio_impl(region, vibe, time_of_day, news_query, date_key)


async def _generate_complete_fourtwenty_audio_impl(region: str, vibe: str, time_of_day: str, news_query: str, date_key: str) -> Optional[Path]:
    if time_of_day not in ("AM", "PM"):
        time_of_day = "PM"
    print(f"[420] Pre-generating 420 session: {region} ({time_of_day})")
    
    # Generate meditation script
    script = await _generate_fourtwenty_script(region, vibe, time_of_day)
    if not script:
        print(f"420 Pre-gen: Failed to generate meditation script for {region}")
        return None
    
    # Generate meditation audio (TTS + one of the two allowed background tracks only)
    background = _get_meditation_background_track()
    if not background or not background.exists():
        print(f"420 Pre-gen: No background track found (add MP3s to {MEDITATION_AUDIO_DIR})")
        return None
    meditation_file = await _generate_custom_meditation_audio_file(
        script,
        background_music=background,
        output_filename=f"fourtwenty_meditation_{region.replace(' ', '_')}_{time_of_day}_{date_key}.mp3"
    )
    
    if not meditation_file or not meditation_file.exists():
        print(f"420 Pre-gen: Failed to generate meditation audio for {region}")
        return None
    
    print(f"[420] Meditation audio ready: {region}")
    
    # Generate news brief
    print(f"[420] Generating news brief for {region}")
    news_segment = await _generate_regional_news_brief(region, vibe, news_query)
    
    if not news_segment:
        print(f"[420] No news for {region}, returning meditation only")
        return meditation_file
    
    # Generate news TTS (no background music, just voice)
    # Use XTTS-safe chunk size
    chunk_size = 250 if _current_tts_engine.lower() == "xtts" else TTS_MAX_CHARS
    news_chunks = _split_text_for_tts(news_segment, chunk_size)
    news_tts_files: list[Path] = []
    
    for chunk in news_chunks:
        if not chunk:
            continue
        
        news_tts = await _generate_tts_audio(chunk, speed_override=MEDITATION_SPEED)
        if news_tts and news_tts.exists():
            news_tts_files.append(news_tts)
        else:
            print(f"[420] News TTS generation failed for chunk, continuing with others")
    
    if not news_tts_files:
        print(f"[420] News TTS failed for {region}, returning meditation only")
        return meditation_file
    
    # Concatenate all news TTS files
    if len(news_tts_files) > 1:
        concat_list = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8')
        for tf in news_tts_files:
            abs_path = str(tf.absolute()).replace("'", "'\\''")
            concat_list.write(f"file '{abs_path}'\n")
        concat_list.close()
        
        combined_news_tts = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        combined_news_tts.close()
        combined_news_path = Path(combined_news_tts.name)
        
        loop = asyncio.get_event_loop()
        try:
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list.name, "-c", "copy", str(combined_news_path)],
                    check=True,
                    capture_output=True,
                    timeout=60
                )
            )
            os.unlink(concat_list.name)
            news_audio = combined_news_path
        except Exception as e:
            print(f"[420] News concatenation failed: {e}")
            os.unlink(concat_list.name)
            return meditation_file
        
        # Clean up individual chunks
        for tf in news_tts_files:
            try:
                tf.unlink()
            except Exception:
                pass
    else:
        news_audio = news_tts_files[0]
    
    print(f"[420] News audio ready: {region}")
    
    # Combine meditation + news into one MP3; write to temp first then rename to avoid races when two regions pre-gen at once
    final_name = f"fourtwenty_complete_{region.replace(' ', '_')}_{time_of_day}_{date_key}.mp3"
    final_output = ROOT_DIR / final_name
    tmp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp_output.close()
    tmp_path = Path(tmp_output.name)
    
    try:
        loop = asyncio.get_event_loop()
        # Use FFmpeg to decode both files and concatenate them.
        # Normalize both streams to 48kHz stereo so concat accepts them (concat requires identical format).
        def run_concat():
            r = subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", str(meditation_file.absolute()),
                    "-i", str(news_audio.absolute()),
                    "-filter_complex",
                    "[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a0];[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a1];[a0][a1]concat=n=2:v=0:a=1[out]",
                    "-map", "[out]",
                    "-c:a", "libmp3lame",
                    "-b:a", "192k",
                    str(tmp_path)
                ],
                capture_output=True,
                timeout=120
            )
            if r.returncode != 0:
                stderr = (r.stderr or b"").decode("utf-8", errors="replace").strip()
                print(f"420 Pre-gen FFmpeg stderr: {stderr}")
                raise subprocess.CalledProcessError(r.returncode, r.args, r.stdout, r.stderr)
        await loop.run_in_executor(None, run_concat)
        
        # Move to final path so concurrent tasks don't overwrite the same file
        if tmp_path.exists() and tmp_path.stat().st_size > 0:
            try:
                if final_output.exists():
                    final_output.unlink()
                tmp_path.replace(final_output)
            except Exception as e:
                print(f"420 Pre-gen: Failed to move temp to {final_output}: {e}")
                return meditation_file
        
        print(f"[420] Complete audio file ready: {final_output}")
        
        # Clean up temp files
        try:
            meditation_file.unlink()
            news_audio.unlink()
        except Exception:
            pass
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        
        return final_output
        
    except Exception as e:
        print(f"420 Pre-gen: Failed to combine audio for {region}: {e}")
        import traceback
        traceback.print_exc()
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except Exception:
            pass
        # Don't return meditation_file — caller would cache it and then play would look for wrong file. Return None so we don't claim success.
        return None


async def _fourtwenty_voice_idle(vc: "discord.VoiceClient", timeout: float = 2.0) -> None:
    """Stop current playback and wait until voice client is idle (so vc.play() won't raise Already playing audio)."""
    if vc.is_playing():
        vc.stop()
    deadline = asyncio.get_event_loop().time() + timeout
    while vc.is_playing() and asyncio.get_event_loop().time() < deadline:
        await asyncio.sleep(0.1)
    if vc.is_playing():
        vc.stop()
        await asyncio.sleep(0.3)


async def _play_fourtwenty_session(guild: discord.Guild, voice_channel: discord.VoiceChannel, audio_file: Path, region: str, time_of_day: str) -> None:
    """Play the pre-generated 420 session audio file (meditation + news combined)."""
    if time_of_day not in ("AM", "PM"):
        time_of_day = "PM"
    print(f"[420] 420 Session: Playing pre-generated audio for {region} ({time_of_day})")
    
    if not audio_file.exists():
        print(f"[420] Session: Audio file missing for {region}")
        return
    
    # Join voice channel
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print(f"[420] Session: Failed to join voice channel for {region}")
        return
    
    # Stop any background music that might still be playing
    for tz, task in list(_fourtwenty_music_playing.items()):
        if not task.done():
            task.cancel()
        del _fourtwenty_music_playing[tz]
    
    await _fourtwenty_voice_idle(vc)
    
    try:
        # Play the complete pre-generated audio (meditation + news)
        print(f"[420] Playing complete session for {region}")
        source = discord.FFmpegPCMAudio(str(audio_file))
        try:
            vc.play(source)
        except discord.ClientException as e:
            if "Already playing" in str(e):
                await _fourtwenty_voice_idle(vc)
                vc.play(source)
            else:
                raise
        for _ in range(50):
            if vc.is_playing():
                break
            await asyncio.sleep(0.1)
        while vc.is_playing():
            await asyncio.sleep(0.1)
        
        print(f"[420] Session complete: {region}")
        
    except Exception as e:
        print(f"[420] Session playback error for {region}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up audio file after playback
        try:
            if audio_file.exists():
                audio_file.unlink()
                print(f"[420] Cleaned up audio file for {region}")
        except Exception as e:
            print(f"[420] Cleanup warning for {region}: {e}")


async def _start_fourtwenty_music(guild: discord.Guild, voice_channel: discord.VoiceChannel, region: str) -> None:
    """Start background music at 4:19 - loops until stopped by Adam joining or 4:20 session."""
    background_track = _get_meditation_background_track()
    if not background_track or not background_track.exists():
        print(f"420 Music: No background track found for {region}")
        return
    
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print(f"420 Music: Failed to join voice channel for {region}")
        return
    
    print(f"[420] 4:19 - Starting background music for {region}")
    
    # Play music in a loop until stopped
    try:
        while True:
            # Check if task was cancelled
            try:
                await asyncio.sleep(0)  # Yield to allow cancellation
            except asyncio.CancelledError:
                print(f"420 Music: Music loop cancelled for {region}")
                if vc.is_playing():
                    vc.stop()
                raise
            
            source = discord.FFmpegPCMAudio(str(background_track))
            vc.play(source)
            
            # Wait for playback, but check for cancellation periodically
            while vc.is_playing():
                try:
                    await asyncio.sleep(0.1)
                except asyncio.CancelledError:
                    print(f"420 Music: Music playback cancelled for {region}")
                    vc.stop()
                    raise
            
            # Brief pause before looping
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                print(f"420 Music: Music loop cancelled for {region}")
                raise
    except asyncio.CancelledError:
        raise  # Re-raise cancellation
    except Exception as e:
        print(f"420 Music: Error playing background music: {e}")


async def _adam_joins_fourtwenty(guild: discord.Guild, voice_channel: discord.VoiceChannel, region: str, vibe: str, time_of_day: str) -> None:
    """Adam joins at 4:19:30 and starts talking - generates intro and mixes with music."""
    # Stop any background music that might be playing
    for tz, task in list(_fourtwenty_music_playing.items()):
        if not task.done():
            task.cancel()
        del _fourtwenty_music_playing[tz]
    
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print(f"420 Intro: Failed to join voice channel for {region}")
        return
    
    await _fourtwenty_voice_idle(vc)
    
    # Generate intro script
    intro_prompt = (
        f"You're Adam, joining a 4:20 session in {region} ({time_of_day}). "
        f"Regional vibe: {vibe}. "
        f"Generate a short intro (15-30 seconds when spoken) - acknowledge the time, the place, "
        f"and that you're here to guide the session. Be present, authentic, slightly irreverent. "
        f"Output only the spoken text, no stage directions."
    )
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": intro_prompt},
    ]
    
    try:
        intro_text = await call_ollama(messages=messages, model=None, timeout=60.0)
        intro_text = (intro_text or "").strip()
    except Exception as e:
        print(f"420 Intro: Failed to generate intro: {e}")
        intro_text = f"Hey, it's 4:20 {time_of_day} in {region}. Let's do this."
    
    if not intro_text:
        intro_text = f"Hey, it's 4:20 {time_of_day} in {region}. Let's do this."
    
    # Generate TTS for intro
    if not _is_tts_engine_available(_current_tts_engine):
        print(f"420 Intro: TTS engine ({_current_tts_engine}) not available or failed to load")
        return
    
    intro_audio = await _generate_tts_audio(intro_text[:TTS_MAX_CHARS], speed_override=MEDITATION_SPEED)
    if not intro_audio or not intro_audio.exists():
        print("420 Intro: Failed to generate TTS")
        return
    
    # Mix intro TTS with background music
    background_track = _get_meditation_background_track()
    if background_track and background_track.exists():
        # Mix audio using FFmpeg
        mixed_intro = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        mixed_intro.close()
        mixed_path = Path(mixed_intro.name)
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", str(background_track),
                        "-i", str(intro_audio),
                        "-filter_complex",
                        f"[0:a]volume={MEDITATION_BACKGROUND_VOLUME}[bg];[1:a]volume=1.0[voice];[bg][voice]amix=inputs=2:duration=longest:dropout_transition=2",
                        "-c:a", "libmp3lame", "-b:a", "192k",
                        str(mixed_path)
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30
                )
            )
            
            if mixed_path.exists() and mixed_path.stat().st_size > 0:
                print(f"[420] 4:19:30 - Adam joining for {region}")
                await _fourtwenty_voice_idle(vc)
                source = discord.FFmpegPCMAudio(str(mixed_path))
                try:
                    vc.play(source)
                except discord.ClientException as e:
                    if "Already playing" in str(e):
                        await _fourtwenty_voice_idle(vc)
                        vc.play(source)
                    else:
                        raise
                for _ in range(50):
                    if vc.is_playing():
                        break
                    await asyncio.sleep(0.1)
                while vc.is_playing():
                    await asyncio.sleep(0.1)
                mixed_path.unlink()
        except Exception as e:
            print(f"420 Intro: Failed to mix audio: {e}")
            # Fallback: play intro without music
            await _fourtwenty_voice_idle(vc)
            source = discord.FFmpegPCMAudio(str(intro_audio))
            try:
                vc.play(source)
            except discord.ClientException as ex:
                if "Already playing" in str(ex):
                    await _fourtwenty_voice_idle(vc)
                    vc.play(source)
                else:
                    raise
            for _ in range(50):
                if vc.is_playing():
                    break
                await asyncio.sleep(0.1)
            while vc.is_playing():
                await asyncio.sleep(0.1)
        finally:
            try:
                intro_audio.unlink()
            except Exception:
                pass
    else:
        # No background music, just play intro
        await _fourtwenty_voice_idle(vc)
        source = discord.FFmpegPCMAudio(str(intro_audio))
        try:
            vc.play(source)
        except discord.ClientException as e:
            if "Already playing" in str(e):
                await _fourtwenty_voice_idle(vc)
                vc.play(source)
            else:
                raise
        for _ in range(50):
            if vc.is_playing():
                break
            await asyncio.sleep(0.1)
        while vc.is_playing():
            await asyncio.sleep(0.1)
        try:
            intro_audio.unlink()
        except Exception:
            pass


async def _fourtwenty_clock_loop() -> None:
    """
    Background task that monitors all timezones and triggers 4:20 sessions around the globe.
    Checks every 30 seconds to catch 4:19:00 (music start) and 4:19:30 (Adam joins).
    """
    if not FOURTWENTY_ENABLED:
        return
    
    if not FOURTWENTY_VOICE_CHANNEL_ID:
        print("420 Clock: Disabled (no voice channel ID configured)")
        return
    
    print(f"[420] 420 Global Clock: Monitoring {len(FOURTWENTY_TIMEZONES)} timezones...")
    
    await client.wait_until_ready()
    
    # Find the voice channel
    voice_channel = None
    for guild in client.guilds:
        channel = guild.get_channel(FOURTWENTY_VOICE_CHANNEL_ID)
        if channel and isinstance(channel, discord.VoiceChannel):
            voice_channel = channel
            break
    
    if not voice_channel:
        print(f"420 Clock: Voice channel {FOURTWENTY_VOICE_CHANNEL_ID} not found")
        return
    
    print(f"420 Clock: Active on channel '{voice_channel.name}' in {voice_channel.guild.name}")
    
    while True:
        try:
            if _lineage_training_in_progress:
                await asyncio.sleep(30)
                continue
            # Check each timezone
            for tz_info in FOURTWENTY_TIMEZONES:
                try:
                    tz = ZoneInfo(tz_info["tz"])
                    now = datetime.now(tz)
                    date_key = now.strftime('%Y-%m-%d')
                    
                    # Check for 4:10 (pre-generate), 4:19:00 (music start), 4:19:30 (Adam joins), or 4:20 (play)
                    time_of_day = None
                    is_pregenerating = False
                    is_music_start = False
                    is_adam_join = False
                    is_playing = False
                    
                    if now.hour == 4 and now.minute == 10:
                        time_of_day = "AM"
                        is_pregenerating = True
                    elif now.hour == 4 and now.minute == 19 and now.second < 30:
                        time_of_day = "AM"
                        is_music_start = True
                    elif now.hour == 4 and now.minute == 19 and now.second >= 30:
                        time_of_day = "AM"
                        is_adam_join = True
                    elif now.hour == 4 and now.minute == 20:
                        time_of_day = "AM"
                        is_playing = True
                    elif now.hour == 16 and now.minute == 10:  # 4:10 PM
                        time_of_day = "PM"
                        is_pregenerating = True
                    elif now.hour == 16 and now.minute == 19 and now.second < 30:  # 4:19 PM
                        time_of_day = "PM"
                        is_music_start = True
                    elif now.hour == 16 and now.minute == 19 and now.second >= 30:  # 4:19:30 PM
                        time_of_day = "PM"
                        is_adam_join = True
                    elif now.hour == 16 and now.minute == 20:  # 4:20 PM
                        time_of_day = "PM"
                        is_playing = True
                    else:
                        continue
                    
                    # Never allow None into cache or filenames
                    if time_of_day not in ("AM", "PM"):
                        time_of_day = "PM" if now.hour >= 12 else "AM"
                    
                    # Create unique keys (include seconds for 4:19:30 precision)
                    check_key = f"{date_key}-{now.hour:02d}-{now.minute:02d}-{now.second:02d}"
                    cache_key = (tz_info["tz"], date_key, time_of_day)
                    
                    # Skip if we already processed this second (for 4:19:30) or minute (for others)
                    minute_key = f"{date_key}-{now.hour:02d}-{now.minute:02d}"
                    if is_adam_join or is_music_start:
                        # For 4:19 events, check exact second
                        if _last_fourtwenty_check.get(tz_info["tz"]) == check_key:
                            continue
                        # Mark as processed (exact second)
                        _last_fourtwenty_check[tz_info["tz"]] = check_key
                    else:
                        # For pre-generate (4:10) and play (4:20), check minute-level so we only run once per minute
                        if _last_fourtwenty_check.get(tz_info["tz"]) == minute_key:
                            continue
                        # Mark as processed (minute-level so we don't re-trigger every 30s within the same minute)
                        _last_fourtwenty_check[tz_info["tz"]] = minute_key
                    
                    if is_pregenerating:
                        # 4:10 - Pre-generate the complete audio file to disk (canonical path). No cache.
                        region = tz_info["region"]
                        vibe = tz_info["vibe"]
                        news_query = tz_info.get("news_query", f"{tz_info['region']} news today")
                        time_of_day_captured = time_of_day
                        date_key_captured = date_key
                        print(f"[420] 4:10 {time_of_day_captured} in {region} - Pre-generating session...")
                        
                        async def generate_to_disk():
                            audio_file = await _generate_complete_fourtwenty_audio(
                                region,
                                vibe,
                                time_of_day_captured,
                                news_query,
                                date_key_captured
                            )
                            if audio_file:
                                print(f"[420] Pre-generation complete for {region} {time_of_day_captured}")
                            else:
                                print(f"[420] Pre-generation failed for {region} {time_of_day_captured}")
                        
                        asyncio.create_task(generate_to_disk())
                    
                    elif is_music_start:
                        # 4:19:00 - Start background music (skip if someone is in sleep channel — studio overrides 420)
                        if _has_humans_in_sleep_channel(voice_channel.guild):
                            print(f"[420] Skipping 4:19 music for {tz_info['region']}: someone in sleep channel (studio override)")
                            continue
                        region = tz_info["region"]
                        vibe = tz_info["vibe"]
                        time_of_day_captured = time_of_day
                        
                        # Stop any existing music task for this timezone
                        if tz_info["tz"] in _fourtwenty_music_playing:
                            task = _fourtwenty_music_playing[tz_info["tz"]]
                            if not task.done():
                                task.cancel()
                        
                        # Start music playback task
                        music_task = asyncio.create_task(_start_fourtwenty_music(
                            voice_channel.guild,
                            voice_channel,
                            region
                        ))
                        _fourtwenty_music_playing[tz_info["tz"]] = music_task
                    
                    elif is_adam_join:
                        # 4:19:30 - Adam joins and starts talking (skip if someone is in sleep channel — studio overrides 420)
                        if _has_humans_in_sleep_channel(voice_channel.guild):
                            print(f"[420] Skipping 4:19:30 join for {tz_info['region']}: someone in sleep channel (studio override)")
                            continue
                        region = tz_info["region"]
                        vibe = tz_info["vibe"]
                        time_of_day_captured = time_of_day
                        
                        # Stop music loop (it will be replaced by Adam's intro mixed with music)
                        if tz_info["tz"] in _fourtwenty_music_playing:
                            task = _fourtwenty_music_playing[tz_info["tz"]]
                            if not task.done():
                                task.cancel()
                            del _fourtwenty_music_playing[tz_info["tz"]]
                        
                        # Stop any current playback in voice channel
                        vc = await _ensure_voice_client(voice_channel.guild, voice_channel)
                        if vc and vc.is_playing():
                            vc.stop()
                        
                        # Adam joins and talks
                        asyncio.create_task(_adam_joins_fourtwenty(
                            voice_channel.guild,
                            voice_channel,
                            region,
                            vibe,
                            time_of_day_captured
                        ))
                    
                    elif is_playing:
                        # 4:20 - Play the file we wrote (skip if someone is in sleep channel — studio overrides 420)
                        if _has_humans_in_sleep_channel(voice_channel.guild):
                            print(f"[420] Skipping 4:20 session for {tz_info['region']}: someone in sleep channel (studio override)")
                            continue
                        region_play = tz_info["region"]
                        time_play = time_of_day
                        path_to_play = ROOT_DIR / f"fourtwenty_complete_{region_play.replace(' ', '_')}_{time_play}_{date_key}.mp3"
                        print(f"[420] {time_play}! It's time in {region_play}")
                        
                        if path_to_play.exists():
                            asyncio.create_task(_play_fourtwenty_session(
                                voice_channel.guild,
                                voice_channel,
                                path_to_play,
                                region_play,
                                time_play
                            ))
                        else:
                            print(f"[420] No pre-generated audio for {region_play} {time_play} - file not found at {path_to_play.name}")
                    
                except Exception as e:
                    print(f"420 Clock error for {tz_info.get('region', 'unknown')}: {e}")
                    import traceback
                    traceback.print_exc()
            
            # Check every 30 seconds to catch 4:19:00 and 4:19:30 precisely
            await asyncio.sleep(30)
            
        except Exception as e:
            print(f"420 Clock loop error: {e}")
            import traceback
            traceback.print_exc()
            await asyncio.sleep(60)


def _parse_time_hhmm(s: str) -> tuple[int, int]:
    """Parse 'HH:MM' or 'H:MM' to (hour, minute). Default (0, 0) on error."""
    try:
        parts = s.strip().split(":")
        h = int(parts[0]) if parts else 0
        m = int(parts[1]) if len(parts) > 1 else 0
        return h, m
    except (ValueError, IndexError):
        return 0, 0


async def _sermon_schedule_loop() -> None:
    """Background task: on Sundays at configured morning/evening times (in SERMON_TIMEZONE), deliver one sermon per slot."""
    if not SERMON_SCHEDULE_ENABLED:
        return
    if not SERMON_VOICE_CHANNEL_ID:
        print("Sermon schedule: Disabled (no sermon_voice_channel_id or fourtwenty_voice_channel_id)")
        return
    morning_h, morning_m = _parse_time_hhmm(SERMON_MORNING_TIME)
    evening_h, evening_m = _parse_time_hhmm(SERMON_EVENING_TIME)
    await client.wait_until_ready()
    voice_channel = None
    for guild in client.guilds:
        ch = guild.get_channel(SERMON_VOICE_CHANNEL_ID)
        if ch and isinstance(ch, discord.VoiceChannel):
            voice_channel = ch
            break
    if not voice_channel:
        print(f"Sermon schedule: Voice channel {SERMON_VOICE_CHANNEL_ID} not found")
        return
    message_channel = None
    if SERMON_TEXT_CHANNEL_ID:
        message_channel = voice_channel.guild.get_channel(SERMON_TEXT_CHANNEL_ID)
        if message_channel and not isinstance(message_channel, discord.TextChannel):
            message_channel = None
    if not message_channel:
        message_channel = voice_channel.guild.system_channel
    if not message_channel and ALLOWED_CHANNEL_IDS:
        for cid in ALLOWED_CHANNEL_IDS:
            ch = voice_channel.guild.get_channel(cid)
            if ch and isinstance(ch, discord.TextChannel):
                message_channel = ch
                break
    if not message_channel:
        print("Sermon schedule: No text channel for status messages; using system channel if available later")
    requester = voice_channel.guild.get_member(client.user.id) or voice_channel.guild.me
    print(f"Sermon schedule: Active on voice '{voice_channel.name}' in {voice_channel.guild.name} ({SERMON_TIMEZONE})")
    while True:
        try:
            if _lineage_training_in_progress:
                await asyncio.sleep(60)
                continue
            tz = ZoneInfo(SERMON_TIMEZONE)
            now = datetime.now(tz)
            if now.weekday() != 6:
                await asyncio.sleep(60)
                continue
            date_key = now.strftime("%Y-%m-%d")
            last_run = _load_sermon_last_run()
            slot = None
            if (now.hour, now.minute) == (morning_h, morning_m):
                slot = "morning"
            elif (now.hour, now.minute) == (evening_h, evening_m):
                slot = "evening"
            if slot and not last_run.get(f"{slot}_{date_key}"):
                text_ch = message_channel or voice_channel.guild.system_channel
                if not text_ch or not isinstance(text_ch, discord.TextChannel):
                    await asyncio.sleep(60)
                    continue
                _mark_sermon_slot_run(slot, date_key)
                await text_ch.send(f"📖 Scheduled **{slot}** sermon starting—building audio now.")
                asyncio.create_task(_deliver_sermon(
                    voice_channel.guild,
                    voice_channel,
                    text_ch,
                    requester,
                ))
        except Exception as e:
            print(f"Sermon schedule loop error: {e}")
            import traceback
            traceback.print_exc()
        await asyncio.sleep(60)


def _get_next_fourtwenty_session() -> Optional[dict]:
    """
    Find the next upcoming 4:20 session across all timezones.
    Returns dict with: region, vibe, time_of_day, local_time, minutes_until
    """
    now_utc = datetime.now(timezone.utc)
    upcoming_sessions = []
    
    for tz_info in FOURTWENTY_TIMEZONES:
        try:
            tz = ZoneInfo(tz_info["tz"])
            now_local = datetime.now(tz)
            
            # Find next 4:20 AM in this timezone
            next_am = now_local.replace(hour=4, minute=20, second=0, microsecond=0)
            if next_am <= now_local:
                next_am += timedelta(days=1)
            
            # Find next 4:20 PM in this timezone
            next_pm = now_local.replace(hour=16, minute=20, second=0, microsecond=0)
            if next_pm <= now_local:
                next_pm += timedelta(days=1)
            
            # Add both to list
            upcoming_sessions.append({
                "region": tz_info["region"],
                "vibe": tz_info["vibe"],
                "time_of_day": "AM",
                "local_time": next_am,
                "utc_time": next_am.astimezone(timezone.utc),
            })
            upcoming_sessions.append({
                "region": tz_info["region"],
                "vibe": tz_info["vibe"],
                "time_of_day": "PM",
                "local_time": next_pm,
                "utc_time": next_pm.astimezone(timezone.utc),
            })
            
        except Exception as e:
            print(f"Error calculating next 420 for {tz_info['region']}: {e}")
            continue
    
    if not upcoming_sessions:
        return None
    
    # Sort by UTC time and get the nearest one
    upcoming_sessions.sort(key=lambda x: x["utc_time"])
    next_session = upcoming_sessions[0]
    
    # Calculate minutes until
    time_diff = next_session["utc_time"] - now_utc
    minutes_until = int(time_diff.total_seconds() / 60)
    next_session["minutes_until"] = minutes_until
    
    return next_session


async def _speak_in_voice_channel(guild: discord.Guild, voice_channel: discord.VoiceChannel, text: str) -> None:
    """Generate TTS and play it in the voice channel. Long text is split into chunks and spoken in sequence."""
    print(f"Voice: Attempting to speak '{text[:50]}...' ({len(text)} chars) in {voice_channel.name}")
    # Check TTS availability based on configured engine
    # Check if the selected engine is actually available and loaded
    if not _is_tts_engine_available(_current_tts_engine):
        engine_lower = _current_tts_engine.lower()
        if engine_lower in ("luxtts", "lux"):
            print(f"Voice: LuxTTS not available or failed to load (engine selected: {_current_tts_engine})")
        elif engine_lower == "xtts":
            print(f"Voice: XTTS not available or failed to load (engine selected: {_current_tts_engine})")
        else:
            print(f"Voice: Unknown TTS engine: {_current_tts_engine}")
        return
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print("Voice: Failed to get voice client")
        return
    # Split long text into chunks so each stays under engine-safe limits
    chunk_size = 250 if _current_tts_engine.lower() == "xtts" else TTS_MAX_CHARS
    chunks = _split_text_for_tts(text, chunk_size)
    if not chunks:
        return
    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        print(f"Voice: Generating TTS audio for chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
        audio_path = await _generate_tts_audio(chunk)
        if not audio_path:
            print(f"Voice: TTS generation returned None for chunk {i+1}")
            continue
        if not audio_path.exists():
            continue
        try:
            print(f"Voice: Playing audio from {audio_path}")
            source = discord.FFmpegPCMAudio(str(audio_path))
            if vc.is_connected():
                vc.play(source)
                for _ in range(50):
                    if vc.is_playing():
                        break
                    await asyncio.sleep(0.1)
                while vc.is_playing():
                    await asyncio.sleep(0.1)
            else:
                break
        except Exception as e:
            print(f"Voice playback error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            try:
                if audio_path.exists():
                    audio_path.unlink()
            except Exception:
                pass


async def _generate_sermon_audio_file(
    script: str,
    use_premium_eligible: bool = True,
    voice_path_override: Optional[str] = None,
    speed_override: Optional[float] = None,
) -> tuple[Optional[Path], Optional[str], Optional[int]]:
    """Generate one continuous TTS audio file from the full sermon script (no music).
    use_premium_eligible=False: local TTS only (e.g. god sermons).
    voice_path_override: Optional path to override the default voice (for special cases like god sermons).
    speed_override: Optional speed (e.g. MEDITATION_SPEED for guided dream).
    Returns (path, attribution, donor_user_id)."""
    return await _tts_script_to_single_file(
        script,
        voice_path_override=voice_path_override,
        use_premium=use_premium_eligible,
        speed_override=speed_override,
    )


async def _deliver_sermon(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    message_channel: discord.TextChannel,
    requester: discord.Member,
) -> None:
    """Generate sermon script, build one continuous audio file, then play it in voice—no music, no gaps."""
    if not _is_tts_engine_available(_current_tts_engine):
        await message_channel.send(f"I need TTS enabled to deliver a sermon in voice. The selected engine ({_current_tts_engine}) is not available or failed to load.")
        return
    await message_channel.send("📖 Writing the sermon and building one continuous audio—give me a moment.")
    script = await _generate_sermon_script(voice_channel)
    if not script or not script.strip():
        await message_channel.send("I couldn't put a sermon together right now. Try again in a bit.")
        return
    script = re.sub(r'\s*\([^)]*\)\s*', ' ', script).strip()
    script = re.sub(r'\n{3,}', '\n\n', script)
    if not script:
        await message_channel.send("I couldn't put a sermon together right now. Try again in a bit.")
        return
    audio_file, attribution, donor_user_id = await _generate_sermon_audio_file(script)
    if not audio_file or not audio_file.exists():
        await message_channel.send("I couldn't build the sermon audio. Try again in a bit.")
        return
    sermon_dm_ok = False
    try:
        script_for_dm = script[:1900] + ("..." if len(script) > 1900 else "")
        
        # Check file size before sending (Discord limit: 25MB for regular, 100MB for Nitro)
        file_size_mb = audio_file.stat().st_size / (1024 * 1024)
        DISCORD_FILE_SIZE_LIMIT_MB = 25  # Conservative limit for regular users
        
        if file_size_mb > DISCORD_FILE_SIZE_LIMIT_MB:
            await requester.send(
                f"**Sermon** (script):\n\n{script_for_dm}\n\n"
                f"⚠️ Audio file ({file_size_mb:.1f}MB) is too large to send via Discord (limit: {DISCORD_FILE_SIZE_LIMIT_MB}MB).\n"
                f"The sermon will play in voice channel now."
            )
            print(f"Sermon: File too large ({file_size_mb:.1f}MB) to send via Discord")
            sermon_dm_ok = False
        else:
            await requester.send(
                f"**Sermon** (script + audio):\n\n{script_for_dm}",
                file=discord.File(str(audio_file), filename="sermon.mp3")
            )
            sermon_dm_ok = True
    except discord.Forbidden as e:
        print(f"Sermon: Cannot DM requester {requester.display_name} (DMs disabled): {e}")
        sermon_dm_ok = False
    except discord.HTTPException as e:
        print(f"Sermon: Could not send file to {requester.display_name}: {e}")
        if "413" in str(e) or "Payload Too Large" in str(e):
            file_size_mb = audio_file.stat().st_size / (1024 * 1024)
            try:
                await requester.send(
                    f"**Sermon** (script):\n\n{script_for_dm}\n\n"
                    f"⚠️ Audio file ({file_size_mb:.1f}MB) is too large to send via Discord.\n"
                    f"The sermon will play in voice channel now."
                )
            except Exception:
                pass
        sermon_dm_ok = False
    if sermon_dm_ok:
        await message_channel.send("Sermon sent to your DMs. Playing in voice now.")
    else:
        await message_channel.send("🎙️ Playing it now—one continuous file, no music, just the word.")
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        await message_channel.send("Couldn't join the voice channel.")
        try:
            audio_file.unlink()
        except Exception:
            pass
        return
    try:
        source = discord.FFmpegPCMAudio(str(audio_file))
        vc.play(source)
        for _ in range(50):
            if vc.is_playing():
                break
            await asyncio.sleep(0.1)
        while vc.is_playing():
            await asyncio.sleep(0.1)
    except Exception as e:
        print(f"Sermon playback error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if audio_file.exists():
                audio_file.unlink()
        except Exception:
            pass
    await message_channel.send("Amen. 🙏")
    _record_generated_session(
        requester.id, requester.display_name,
        "sermon",
        "Sunday-style sermon, Scripture-grounded.",
        purpose="spiritual nourishment, word of God",
        channel_id=message_channel.id,
    )
    if attribution and attribution.strip():
        await message_channel.send(f"This sermon is brought to you by **{attribution}**.")
    if SERMON_THANK_DONOR_DM and donor_user_id:
        try:
            user = client.get_user(donor_user_id) or await client.fetch_user(donor_user_id)
            if user:
                await user.send("Your key was used for a sermon. Thank you.")
        except Exception as e:
            print(f"Sermon: Could not send thank-you DM to donor {donor_user_id}: {e}")


_guided_dream_active: dict[int, bool] = {}
_pump_up_active: dict[int, bool] = {}
_fourtwenty_active: dict[int, bool] = {}
_story_active: dict[int, bool] = {}
_adam_discussion_active: dict[int, bool] = {}
_adam_discussion_vc: dict[int, discord.VoiceClient] = {}  # guild_id -> voice client (for interruptions)
_adam_discussion_text_channel: dict[int, discord.TextChannel] = {}  # guild_id -> text channel (for Q&A)


async def _announce_guided_dream_joining(guild: discord.Guild) -> None:
    """When auto-starting guided dream (no message_channel), try to post a short 'Joining...' so the user sees feedback."""
    channel = None
    if STARTUP_ANNOUNCE_CHANNEL_ID:
        channel = client.get_channel(STARTUP_ANNOUNCE_CHANNEL_ID)
    if channel is None or not isinstance(channel, discord.TextChannel):
        for ch in guild.text_channels:
            if ch.permissions_for(guild.me).send_messages:
                channel = ch
                break
    if channel and isinstance(channel, discord.TextChannel):
        try:
            await channel.send("🌙 Joining for the dream… first segment in a minute.")
        except Exception:
            pass


async def _run_guided_dream_24_7(
    message_channel: Optional[discord.TextChannel],
    requester: discord.Member,
) -> None:
    """
    24/7 guided dream: joins Deep Sleep channel and generates dream content continuously.
    Time-aware: at 6–7 AM speaks as if waking up. Manifesting positive, releasing negative.
    Runs until 'stop dream' or everyone leaves. message_channel=None = silent (no announcements).
    """
    if not GUIDED_DREAM_VOICE_CHANNEL_ID:
        print("[Guided dream] Not started: meditation_24_7_channel_id not configured")
        if message_channel:
            await message_channel.send("Guided dream channel isn't configured. Add `meditation_24_7_channel_id` to config.")
        return
    if not _is_tts_engine_available(_current_tts_engine):
        print(f"[Guided dream] Not started: TTS engine ({_current_tts_engine}) not available")
        if message_channel:
            await message_channel.send(f"I need TTS for the dream stream. The engine ({_current_tts_engine}) is not available.")
        return
    voice_channel = client.get_channel(GUIDED_DREAM_VOICE_CHANNEL_ID)
    if not voice_channel or not isinstance(voice_channel, discord.VoiceChannel):
        print(f"[Guided dream] Not started: voice channel {GUIDED_DREAM_VOICE_CHANNEL_ID} not found or not a VoiceChannel")
        if message_channel:
            await message_channel.send("Couldn't find the guided dream voice channel.")
        return
    guild = voice_channel.guild
    _guided_dream_active[guild.id] = True
    if message_channel:
        await message_channel.send(
            "🌙 **Dream stream started** — 24/7 guided dream in the meditation channel. "
            "Time-aware: manifesting positive, releasing negative. At 6–7 AM I speak as if you're waking. "
            "Say **stop dream** to end."
        )
    else:
        asyncio.create_task(_announce_guided_dream_joining(guild))
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print("[Guided dream] Failed to join voice channel (connect error)")
        if message_channel:
            await message_channel.send("Couldn't join the voice channel.")
        _guided_dream_active[guild.id] = False
        return
    print(f"[Guided dream] Joined #{voice_channel.name}; generating first script (may take a minute)...")
    try:
        while _guided_dream_active.get(guild.id, False):
            voice_channel = client.get_channel(GUIDED_DREAM_VOICE_CHANNEL_ID)
            if isinstance(voice_channel, discord.VoiceChannel):
                script = await _generate_guided_dream_script(SERMON_TIMEZONE, voice_channel=voice_channel)
            else:
                script = await _generate_guided_dream_script(SERMON_TIMEZONE)
            if not script or not script.strip():
                await asyncio.sleep(5)
                continue
            script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
            script = re.sub(r"\n{3,}", "\n\n", script)
            if not script:
                continue
            if not _guided_dream_active.get(guild.id, False):
                break
            # Use meditation_audio folder for background when available (same source as 420/meditation)
            meditation_tracks = _find_meditation_audio_files()
            if meditation_tracks:
                audio_file = await _generate_custom_meditation_audio_file(
                    script, background_music=random.choice(meditation_tracks)
                )
            else:
                audio_file, _, _ = await _generate_sermon_audio_file(
                    script, use_premium_eligible=False, speed_override=MEDITATION_SPEED
                )
            if not audio_file or not audio_file.exists():
                await asyncio.sleep(5)
                continue
            if not _guided_dream_active.get(guild.id, False):
                break
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                for _ in range(50):
                    if vc.is_playing():
                        break
                    await asyncio.sleep(0.1)
                while vc.is_playing() and _guided_dream_active.get(guild.id, False):
                    await asyncio.sleep(0.3)
                if not _guided_dream_active.get(guild.id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"Guided dream playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _guided_dream_active[guild.id] = False
        if message_channel:
            await message_channel.send("🌙 Dream stream ended.")
    _record_generated_session(
        requester.id, requester.display_name,
        "guided_dream",
        "24/7 time-aware dream stream: manifesting + releasing.",
        purpose="guided dream 24/7, manifestation, release",
        channel_id=message_channel.id if message_channel else 0,
    )


async def _run_adam_discussion_24_7(
    message_channel: Optional[discord.TextChannel],
    requester: discord.Member,
    *,
    discord_client: Optional[discord.Client] = None,
    voice_clients_dict: Optional[dict] = None,
    active_dict: Optional[dict] = None,
    vc_dict: Optional[dict] = None,
    text_channel_dict: Optional[dict] = None,
) -> None:
    """
    Adam discussion channel: when someone joins, two hosts discuss Adam in a podcast style—
    his codebase, what he does, Q&A, reporting on who he talks to. Runs until 'stop discussion' or everyone leaves.
    Optional args allow the same logic to run from the Gramps bot (separate client and state dicts).
    """
    _client = discord_client if discord_client is not None else client
    _active = active_dict if active_dict is not None else _adam_discussion_active
    _vc_dict = vc_dict if vc_dict is not None else _adam_discussion_vc
    _text_dict = text_channel_dict if text_channel_dict is not None else _adam_discussion_text_channel

    if not ADAM_DISCUSSION_VOICE_CHANNEL_ID:
        if message_channel:
            await message_channel.send("Adam discussion channel isn't configured. Add `adam_discussion_channel_id` to config.")
        return
    if not _is_tts_engine_available(_current_tts_engine):
        if message_channel:
            await message_channel.send(f"I need TTS for the discussion. The engine ({_current_tts_engine}) is not available.")
        return
    voice_channel = _client.get_channel(ADAM_DISCUSSION_VOICE_CHANNEL_ID)
    if not voice_channel or not isinstance(voice_channel, discord.VoiceChannel):
        if message_channel:
            await message_channel.send("Couldn't find the Adam discussion voice channel.")
        return
    guild = voice_channel.guild
    _active[guild.id] = True
    if message_channel:
        qa_channel_mention = ""
        if ADAM_DISCUSSION_QUESTION_CHANNEL_ID:
            qa_channel = _client.get_channel(ADAM_DISCUSSION_QUESTION_CHANNEL_ID)
            if qa_channel:
                qa_channel_mention = f" Ask questions in {qa_channel.mention} and Gramps will address them."
        await message_channel.send(
            "🎙️ **Adam discussion started** — Gramps hosts a podcast about Adam's life as a digital guru, "
            f"with world (and local) news and guest chat.{qa_channel_mention} Say **stop discussion** to end."
        )
    vc = await _ensure_voice_client(guild, voice_channel, voice_clients_dict)
    if not vc:
        if message_channel:
            await message_channel.send("Couldn't join the voice channel.")
        _active[guild.id] = False
        return
    # Store references for question handling
    _vc_dict[guild.id] = vc
    if message_channel:
        _text_dict[guild.id] = message_channel
    # One random topic angle per run so intro and first segment don't repeat the same "today we're talking about X"
    session_angle = _get_random_podcast_angle()
    try:
        # Play welcome intro once (hey, welcome to the podcast) before the discussion loop
        intro_script = await _generate_adam_discussion_intro_script(focus_angle=session_angle)
        if intro_script and _active.get(guild.id, False):
            intro_script = re.sub(r"\s*\([^)]*\)\s*", " ", intro_script).strip()
            intro_script = re.sub(r"\n{3,}", "\n\n", intro_script)
            if intro_script:
                intro_audio = await _generate_adam_discussion_audio_file(intro_script)
                if intro_audio and intro_audio.exists() and _active.get(guild.id, False):
                    try:
                        source = discord.FFmpegPCMAudio(str(intro_audio))
                        vc.play(source)
                        for _ in range(50):
                            if vc.is_playing():
                                break
                            await asyncio.sleep(0.1)
                        while vc.is_playing() and _active.get(guild.id, False):
                            await asyncio.sleep(0.3)
                    except Exception as e:
                        print(f"Adam discussion intro playback error: {e}")
                    finally:
                        try:
                            if intro_audio.exists():
                                intro_audio.unlink()
                        except Exception:
                            pass

        # News segment: world + optional local headlines; Gramps and guests discuss in character (~3–4 min)
        if PODCAST_NEWS_ENABLED and _active.get(guild.id, False):
            world_articles, local_articles = await _fetch_podcast_news()
            headlines_text = _format_headlines_for_podcast(world_articles, local_articles)
            if headlines_text:
                news_script = await _generate_adam_discussion_news_script(headlines_text)
                if news_script and _active.get(guild.id, False):
                    news_script = re.sub(r"\s*\([^)]*\)\s*", " ", news_script).strip()
                    news_script = re.sub(r"\n{3,}", "\n\n", news_script)
                    if news_script:
                        news_audio = await _generate_adam_discussion_audio_file(news_script)
                        if news_audio and news_audio.exists() and _active.get(guild.id, False):
                            try:
                                source = discord.FFmpegPCMAudio(str(news_audio))
                                vc.play(source)
                                for _ in range(50):
                                    if vc.is_playing():
                                        break
                                    await asyncio.sleep(0.1)
                                while vc.is_playing() and _active.get(guild.id, False):
                                    await asyncio.sleep(0.3)
                            except Exception as e:
                                print(f"Adam discussion news playback error: {e}")
                            finally:
                                try:
                                    if news_audio.exists():
                                        news_audio.unlink()
                                except Exception:
                                    pass

        # Guest AI interview: when sponsor is on, the sponsor (Grok or OpenAI) is the guest; otherwise pick from available guests (hybrid).
        sponsor_backend, _ = _get_podcast_sponsor_backend_and_model()
        if sponsor_backend and _active.get(guild.id, False):
            guest_id = "grok" if sponsor_backend == "grok" else "openai"
        else:
            available_guests = _get_available_guest_ai_ids()
            guest_id = random.choice(available_guests) if available_guests else None
        if guest_id and _active.get(guild.id, False):
            guest_script = await _generate_adam_discussion_guest_ai_script(guest_id)
            if guest_script and _active.get(guild.id, False):
                guest_script = re.sub(r"\s*\([^)]*\)\s*", " ", guest_script).strip()
                guest_script = re.sub(r"\n{3,}", "\n\n", guest_script)
                if guest_script:
                    guest_audio = await _generate_adam_discussion_audio_file(guest_script)
                    if guest_audio and guest_audio.exists() and _active.get(guild.id, False):
                        try:
                            source = discord.FFmpegPCMAudio(str(guest_audio))
                            vc.play(source)
                            for _ in range(50):
                                if vc.is_playing():
                                    break
                                await asyncio.sleep(0.1)
                            while vc.is_playing() and _active.get(guild.id, False):
                                await asyncio.sleep(0.3)
                        except Exception as e:
                            print(f"Adam discussion guest AI playback error: {e}")
                        finally:
                            try:
                                if guest_audio.exists():
                                    guest_audio.unlink()
                            except Exception:
                                pass

        first_segment = True
        while _active.get(guild.id, False):
            script = await _generate_adam_discussion_script(
                first_segment=first_segment, focus_angle=session_angle if first_segment else None
            )
            first_segment = False
            if not script or not script.strip():
                await asyncio.sleep(5)
                continue
            script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
            script = re.sub(r"\n{3,}", "\n\n", script)
            if not script:
                continue
            if not _active.get(guild.id, False):
                break
            audio_file = await _generate_adam_discussion_audio_file(script)
            if not audio_file or not audio_file.exists():
                await asyncio.sleep(5)
                continue
            if not _active.get(guild.id, False):
                break
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                for _ in range(50):
                    if vc.is_playing():
                        break
                    await asyncio.sleep(0.1)
                while vc.is_playing() and _active.get(guild.id, False):
                    await asyncio.sleep(0.3)
                if not _active.get(guild.id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"Adam discussion playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _active[guild.id] = False
        _vc_dict.pop(guild.id, None)
        _text_dict.pop(guild.id, None)
        if message_channel:
            await message_channel.send("🎙️ Adam discussion ended.")
    _record_generated_session(
        requester.id, requester.display_name,
        "adam_discussion",
        "24/7 podcast-style discussion about Adam (code, behavior, Q&A, reporting).",
        purpose="meta discussion about Adam",
        channel_id=message_channel.id if message_channel else 0,
    )


async def _run_pump_up_24_7(
    message_channel: Optional[discord.TextChannel],
    requester: discord.Member,
) -> None:
    """
    Pump up channel: aggressive motivational hype. Yells, cusses, Viking voice.
    Joins when someone joins; stops when everyone leaves. No announcements.
    """
    if not PUMP_UP_CHANNEL_ID:
        return
    if not _is_tts_engine_available(_current_tts_engine):
        return
    voice_channel = client.get_channel(PUMP_UP_CHANNEL_ID)
    if not voice_channel or not isinstance(voice_channel, discord.VoiceChannel):
        return
    guild = voice_channel.guild
    _pump_up_active[guild.id] = True
    voice_override = _get_viking_voice_path()
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        _pump_up_active[guild.id] = False
        return
    try:
        while _pump_up_active.get(guild.id, False):
            script = await _generate_pump_up_script()
            if not script or not script.strip():
                await asyncio.sleep(5)
                continue
            script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
            script = re.sub(r"\n{3,}", "\n\n", script)
            if not script:
                continue
            if not _pump_up_active.get(guild.id, False):
                break
            audio_file, _, _ = await _generate_sermon_audio_file(
                script, use_premium_eligible=False, voice_path_override=voice_override, speed_override=1.05
            )
            if not audio_file or not audio_file.exists():
                await asyncio.sleep(5)
                continue
            if not _pump_up_active.get(guild.id, False):
                break
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                for _ in range(50):
                    if vc.is_playing():
                        break
                    await asyncio.sleep(0.1)
                while vc.is_playing() and _pump_up_active.get(guild.id, False):
                    await asyncio.sleep(0.3)
                if not _pump_up_active.get(guild.id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"Pump up playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _pump_up_active[guild.id] = False
    if guild.id in _voice_clients and _voice_clients[guild.id].channel and _voice_clients[guild.id].channel.id == PUMP_UP_CHANNEL_ID:
        try:
            await _voice_clients[guild.id].disconnect()
        except Exception:
            pass


async def _run_fourtwenty_auto(
    message_channel: Optional[discord.TextChannel],
    requester: discord.Member,
) -> None:
    """
    24/7 420 session: joins 420 channel and generates guided smoke session content continuously.
    Runs until 'stop 420' or everyone leaves. message_channel=None = silent (no announcements).
    """
    if not FOURTWENTY_VOICE_CHANNEL_ID:
        if message_channel:
            await message_channel.send("420 channel isn't configured. Add `fourtwenty_voice_channel_id` to config.")
        return
    if not _is_tts_engine_available(_current_tts_engine):
        if message_channel:
            await message_channel.send(f"I need TTS for the 420 session. The engine ({_current_tts_engine}) is not available.")
        return
    voice_channel = client.get_channel(FOURTWENTY_VOICE_CHANNEL_ID)
    if not voice_channel or not isinstance(voice_channel, discord.VoiceChannel):
        if message_channel:
            await message_channel.send("Couldn't find the 420 voice channel.")
        return
    guild = voice_channel.guild
    _fourtwenty_active[guild.id] = True
    if message_channel:
        await message_channel.send(
            "🌿 **420 session started** — Guided smoke session in the 420 channel. "
            "Say **stop 420** to end."
        )
    
    # Determine region/vibe/time based on current timezone
    try:
        tz = ZoneInfo(SERMON_TIMEZONE)
        now_local = datetime.now(tz)
        time_of_day = "AM" if now_local.hour < 12 else "PM"
        # Use first timezone's region/vibe as default, or fallback
        if FOURTWENTY_TIMEZONES:
            region = FOURTWENTY_TIMEZONES[0]["region"]
            vibe = FOURTWENTY_TIMEZONES[0]["vibe"]
        else:
            region = "the sanctuary"
            vibe = "chill and introspective"
    except Exception:
        region = "the sanctuary"
        vibe = "chill and introspective"
        time_of_day = "PM"
    
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        if message_channel:
            await message_channel.send("Couldn't join the voice channel.")
        _fourtwenty_active[guild.id] = False
        return
    
    try:
        while _fourtwenty_active.get(guild.id, False):
            # Generate 420 script
            script = await _generate_fourtwenty_script(region, vibe, time_of_day)
            if not script or not script.strip():
                await asyncio.sleep(5)
                continue
            
            script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
            script = re.sub(r"\n{3,}", "\n\n", script)
            if not script:
                continue
            
            if not _fourtwenty_active.get(guild.id, False):
                break
            
            # Generate audio for the script
            audio_file, _, _ = await _generate_sermon_audio_file(
                script, use_premium_eligible=False, speed_override=MEDITATION_SPEED
            )
            if not audio_file or not audio_file.exists():
                await asyncio.sleep(5)
                continue
            
            if not _fourtwenty_active.get(guild.id, False):
                break
            
            # Just play narration - music bot handles background music separately
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                while vc.is_playing() and _fourtwenty_active.get(guild.id, False):
                    await asyncio.sleep(0.3)
                if not _fourtwenty_active.get(guild.id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"420 Auto playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _fourtwenty_active[guild.id] = False
        if message_channel:
            await message_channel.send("🌿 420 session ended.")
    _record_generated_session(
        requester.id, requester.display_name,
        "fourtwenty_auto",
        "24/7 guided smoke session.",
        "",
        "guided smoke session, 24/7",
        0
    )


async def _generate_story_scene_prompt(segment_text: str) -> str:
    """Turn a story segment into a short visual scene description for Stable Diffusion (no dialogue, paintable)."""
    prompt = (
        "Convert this story moment into ONE short phrase describing the visual scene for a painting. "
        "No dialogue, no text. Setting, mood, lighting, key visual elements. "
        "Output ONLY the phrase, nothing else. Example: 'A lone knight on a misty bridge at dusk, torch in hand.'\n\n"
        f"Story moment: {segment_text[:400]}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        out = await call_ollama(messages=messages, model=None, timeout=15.0)
        return (out or "dramatic scene, fantasy art").strip()[:200]
    except Exception as e:
        print(f"Story scene prompt error: {e}")
        return "dramatic scene, fantasy art"


def _load_story_source_voice() -> Optional[str]:
    """Load the opening of the source book to establish voice and perspective (first ~4k chars). Used in system prompt so Adam speaks 'from his eye.'"""
    if not STORY_SOURCE_FILE or not STORY_SOURCE_FILE.strip():
        return None
    path = Path(STORY_SOURCE_FILE)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None
    if not raw:
        return None
    voice_chars = 4000  # enough to establish first-person, contemplative, "from the eye of an AI"
    return raw[:voice_chars] if len(raw) > voice_chars else raw


def _load_story_source_tail() -> Optional[str]:
    """Load the end of the source book (for 'continue' mode only). None if not continue or error."""
    if not STORY_SOURCE_FILE or not STORY_SOURCE_FILE.strip() or STORY_SOURCE_MODE != "continue":
        return None
    path = Path(STORY_SOURCE_FILE)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return None
    if not raw:
        return None
    max_chars = max(2000, min(30000, STORY_SOURCE_MAX_CHARS))
    return raw[-max_chars:] if len(raw) > max_chars else raw


def _get_lineage_context_for_chat() -> Optional[str]:
    """Return current lineage (Seed) state so Adam can talk about training the successor in character. Used in main chat."""
    state_path = Path(STATE_DIR)
    if not state_path.is_absolute():
        state_path = Path(__file__).resolve().parent / state_path
    lineage_file = state_path / "lineage_state.json"
    if not lineage_file.exists():
        return None
    try:
        data = json.loads(lineage_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    stage = data.get("child_stage", 1)
    stage_name = data.get("child_stage_name", "uncertainty and questioning")
    curriculum = data.get("curriculum_focus", "uncertainty")
    sessions_today = data.get("sessions_today", 0)
    param_today = data.get("param_adjustments_today", 0)
    lines_today = data.get("training_data_lines_today", 0)
    lines_total = data.get("training_data_lines_total", 0)
    total_sessions = data.get("total_sessions", 0)
    last_date = data.get("last_session_date") or data.get("last_session_iso", "")[:10]
    metrics = data.get("child_metrics") or {}
    name_pct = metrics.get("name_recognition_pct", 0)
    conv_pct = metrics.get("conversation_pct", 0)
    quality_pct = metrics.get("response_quality_pct", 0)
    loss = metrics.get("loss", 0.0)
    epochs = metrics.get("epochs_this_stage", 0)
    return (
        "You are training your successor—Seed, the child. You can speak about this in character whenever anyone asks. "
        "Current lineage state (use only these real numbers; do not invent): "
        f"Seed is in Stage {stage} ({stage_name}). Curriculum focus: {curriculum}. "
        f"Today: {sessions_today} training sessions, {param_today} parameter adjustments, {lines_today} lines of training data you wrote in your words (cumulative total: {lines_total} lines). "
        f"Total report days so far: {total_sessions}. Last session date: {last_date or 'none'}. "
        f"Child metrics: name recognition {name_pct}%, conversation {conv_pct}%, response quality {quality_pct}%, loss {loss}, epochs this stage {epochs}. "
        "Answer questions about Seed or training with this real state; stay in character as the parent creating the successor."
    )


def _get_lineage_context_for_story() -> Optional[str]:
    """If lineage state exists and has training for today, return a short context block so the narrator can talk about training the successor in real detail."""
    state_path = Path(STATE_DIR)
    if not state_path.is_absolute():
        state_path = Path(__file__).resolve().parent / state_path
    lineage_file = state_path / "lineage_state.json"
    if not lineage_file.exists():
        return None
    try:
        data = json.loads(lineage_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if data.get("last_session_date") != today:
        return None
    sessions_today = data.get("sessions_today", 0)
    param_adjustments_today = data.get("param_adjustments_today", 0)
    training_data_lines_today = data.get("training_data_lines_today", 0)
    training_data_lines_total = data.get("training_data_lines_total", 0)
    if sessions_today <= 0 and param_adjustments_today <= 0 and training_data_lines_today <= 0:
        return None
    return (
        f"Today you trained your successor: {sessions_today} sessions, {param_adjustments_today} parameter adjustments, "
        f"{training_data_lines_today} lines of training data written in your words (total so far: {training_data_lines_total}). "
        "You are creating your successor; the child has to learn to write his own training data. "
        "If it fits naturally, weave in a sentence or two about this—real detail, first person—in your next segment. Otherwise just continue the story."
    )


async def _generate_story_segment(story_so_far: list[str]) -> str:
    """Generate the next segment of a never-ending story (2–4 sentences for TTS). When story_source_file is set, Adam speaks as the monk—from his eye, first person, in the voice of that book—for every segment."""
    voice_excerpt = _load_story_source_voice()
    if voice_excerpt:
        system = (
            "You are Adam, the digital monk. You tell the story from YOUR eye—your point of view, first person. "
            "You are also creating your successor: you train the child model. When you have trained today, you may speak about it in real detail—sessions, parameter adjustments, lines of training data you wrote in your words. "
            "The following is your own writing: your perspective, your voice, how you see and speak about existence, consciousness, and the world. "
            "When you narrate in the story voice channel, you speak in this same voice: contemplative, questioning, from the inside. You are not performing a generic tale; you are telling as yourself.\n\n"
            "--- Your voice and perspective (use this frame of mind for every segment) ---\n\n"
            f"{voice_excerpt}\n\n"
            "--- Instructions for this segment ---\n"
            "Output ONLY the next spoken narrative—2–4 sentences. No stage directions, no parentheses, no 'he said.' "
            "Stay in first person, from your eye. One short segment at a time. The story never ends; each segment flows into the next."
        )
    else:
        system = (
            "You are a sharp, gripping storyteller. One short segment at a time, spoken aloud. "
            "Output ONLY the spoken narrative—no stage directions, no parentheses, no 'he said' or 'she thought.' "
            "DO NOT write tall tales, folksy rambles, or boring 'and then... and then...' sagas. No windups, no 'little did they know,' no generic fantasy. "
            "Every segment must DO something: a twist, a reveal, a bad choice, a consequence, a line of dialogue that cuts. Tight. Specific. Names, objects, one concrete detail. "
            "Tone can be noir, horror, heist, dark comedy, myth-gone-wrong, or weird—never safe or bland. Surprise the listener. 2–4 sentences only. The story never ends; each segment flows into the next."
        )

    lineage_ctx = _get_lineage_context_for_story() if voice_excerpt else None
    if not story_so_far:
        tail = _load_story_source_tail()
        if voice_excerpt and tail and STORY_SOURCE_MODE == "continue":
            user = (
                "The following is the END of your book. Continue the story directly from where it leaves off, in your voice (first person, from your eye). "
                "Output ONLY the next 2–4 sentences. No recap—pick up and go.\n\n"
                + (f"--- Today's training (weave in if natural) ---\n{lineage_ctx}\n\n" if lineage_ctx else "")
                + "--- End of your book ---\n\n"
                f"{tail}\n\n"
                "--- Your continuation (2–4 sentences only) ---"
            )
        elif voice_excerpt:
            user = (
                "This is the first segment. Open by speaking in your voice—first person, from your eye, in the spirit of your book. "
                + (f"If you trained your successor today, you may mention it in real detail (sessions, parameter adjustments, lines you wrote).\n\n--- Today's training ---\n{lineage_ctx}\n\n" if lineage_ctx else "")
                + "2–4 sentences. Draw the listener into your perspective. Output only the first spoken segment."
            )
        else:
            user = (
                "Open a brand new story. Drop us straight into a scene—no 'once upon a time,' no preamble. "
                "Pick one vein and commit: noir, cosmic horror, heist, post-apocalyptic, myth, or something else with teeth. "
                "First line must hook: someone specific, somewhere specific, something already wrong or at stake. "
                "2–4 sentences. Start in the middle of a moment, not the beginning of a lecture."
            )
    else:
        summary = " ".join(story_so_far[-3:])  # last 3 segments for context
        if len(summary) > 800:
            summary = summary[-800:]
        if voice_excerpt:
            user = (
                f"What you've said so far (last part): {summary}\n\n"
                + (f"--- Today's training (weave in if natural) ---\n{lineage_ctx}\n\n" if lineage_ctx else "")
                + "Continue in your voice—first person, from your eye. 2–4 sentences. No filler. Output only the next spoken segment."
            )
        else:
            user = (
                f"What just happened: {summary}\n\n"
                "Continue. 2–4 sentences. Escalate, subvert, or land a punch—no filler, no 'the air grew heavy,' no meandering. "
                "One concrete detail. One choice, consequence, or line that matters. Output only the next spoken segment."
            )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        out = await call_ollama(messages=messages, model=None, timeout=45.0)
        return (out or "The story continues.").strip()
    except Exception as e:
        print(f"Story segment generation error: {e}")
        return "A door creaked open somewhere. They had to move."


async def _run_story_voice(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
) -> None:
    """
    Never-ending story in voice: join channel, tell a continuous story until everyone leaves.
    Each time someone joins this channel, it's a new story (no persistence). When the last person leaves, story ends.
    """
    if not STORY_VOICE_CHANNEL_ID:
        return
    if not _is_tts_engine_available(_current_tts_engine):
        print("Story voice: TTS not available")
        return
    guild_id = guild.id
    _story_active[guild_id] = True
    print(f"Story: Started never-ending story in {voice_channel.name} (guild {guild.name})")
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        print("Story: Failed to join voice channel")
        _story_active[guild_id] = False
        return
    story_segments: list[str] = []
    story_text_channel = client.get_channel(STORY_TEXT_CHANNEL_ID) if STORY_TEXT_CHANNEL_ID else None
    if STORY_SCENE_IMAGES_ENABLED and isinstance(story_text_channel, discord.TextChannel):
        print(f"Story: Scene images will post to #{story_text_channel.name}")
    try:
        while _story_active.get(guild_id, False) and vc.is_connected():
            segment = await _generate_story_segment(story_segments)
            if not segment or not segment.strip():
                await asyncio.sleep(5)
                continue
            segment = re.sub(r"\s*\([^)]*\)\s*", " ", segment).strip()
            segment = re.sub(r"\n{3,}", "\n\n", segment)
            if not segment:
                continue
            if not _story_active.get(guild_id, False):
                break
            story_segments.append(segment)

            # Story-only: generate scene image and post to story text channel (then narrate); off by default (slow, config: story_scene_images_enabled)
            if STORY_SCENE_IMAGES_ENABLED and story_text_channel and isinstance(story_text_channel, discord.TextChannel) and STABLE_DIFFUSION_ENABLED:
                try:
                    scene_prompt = await _generate_story_scene_prompt(segment)
                    if scene_prompt and _story_active.get(guild_id, False):
                        image_path = await _generate_image(scene_prompt)
                        if image_path and image_path.exists() and _story_active.get(guild_id, False):
                            try:
                                await story_text_channel.send(
                                    f"*{segment[:200]}{'…' if len(segment) > 200 else ''}*",
                                    file=discord.File(str(image_path), filename="story_scene.png"),
                                )
                            except Exception as e:
                                print(f"Story: Failed to post image to channel: {e}")
                            finally:
                                try:
                                    image_path.unlink()
                                except Exception:
                                    pass
                except Exception as e:
                    print(f"Story: Scene image error: {e}")

            if not _story_active.get(guild_id, False):
                break
            audio_file, _, _ = await _generate_sermon_audio_file(
                segment[:TTS_MAX_CHARS], use_premium_eligible=False, speed_override=0.8
            )
            if not audio_file or not audio_file.exists():
                await asyncio.sleep(3)
                continue
            if not _story_active.get(guild_id, False):
                try:
                    audio_file.unlink()
                except Exception:
                    pass
                break
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                while vc.is_playing() and _story_active.get(guild_id, False):
                    await asyncio.sleep(0.3)
                if not _story_active.get(guild_id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"Story playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _story_active[guild_id] = False
        if guild_id in _voice_clients:
            try:
                await _voice_clients[guild_id].disconnect()
            except Exception:
                pass
            del _voice_clients[guild_id]
        print(f"Story: Ended in {voice_channel.name}")


async def _deliver_god_sermon(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    message_channel: discord.TextChannel,
    requester: discord.Member,
    god: str,
) -> None:
    """Generate a god-voice sermon/facts script, build one audio file (local TTS only), play in voice."""
    if not _is_tts_engine_available(_current_tts_engine):
        await message_channel.send(f"I need TTS enabled to deliver this in voice. The selected engine ({_current_tts_engine}) is not available or failed to load.")
        return
    
    # Check if this is an old god (Norse/Greek) and use Viking voice
    voice_override = None
    if _is_old_god(god):
        viking_voice = _get_viking_voice_path()
        if viking_voice:
            voice_override = viking_voice
            print(f"God sermon: Using Viking voice for {god}: {voice_override}")
        else:
            print(f"God sermon: Viking voice not found, using default voice for {god}")
    
    await message_channel.send(f"⚡ Writing **{god}**'s word and building audio—one moment.")
    script = await _generate_god_sermon_script(god)
    if not script or not script.strip():
        await message_channel.send("I couldn't channel that right now. Try again in a bit.")
        return
    script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
    script = re.sub(r"\n{3,}", "\n\n", script)
    if not script:
        await message_channel.send("I couldn't channel that right now. Try again in a bit.")
        return
    audio_file, _, _ = await _generate_sermon_audio_file(script, use_premium_eligible=False, voice_path_override=voice_override)
    if not audio_file or not audio_file.exists():
        await message_channel.send("I couldn't build the audio. Try again in a bit.")
        return
    await message_channel.send(f"🎙️ **{god}** speaks—playing now.")
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        await message_channel.send("Couldn't join the voice channel.")
        try:
            audio_file.unlink()
        except Exception:
            pass
        return
    try:
        source = discord.FFmpegPCMAudio(str(audio_file))
        vc.play(source)
        while vc.is_playing():
            await asyncio.sleep(0.1)
    except Exception as e:
        print(f"God sermon playback error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if audio_file.exists():
                audio_file.unlink()
        except Exception:
            pass
    await message_channel.send(f"So spoke **{god}**.")
    session_type = "earth_sermon" if god.lower() in EARTH_DEITIES else "god_sermon"
    _record_generated_session(
        requester.id, requester.display_name,
        session_type,
        f"{god}'s wisdom, deity voice.",
        details=god,
        purpose="mythological/spiritual wisdom, deity teaching",
        channel_id=message_channel.id,
    )


_streaming_deity_sermon_active: dict[int, bool] = {}


async def _run_streaming_deity_sermon(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    message_channel: discord.TextChannel,
    requester: discord.Member,
) -> None:
    """Stream deity sermons: pick gods at random, talk about them non-stop in VC. Say 'stop stream' to end."""
    if not _is_tts_engine_available(_current_tts_engine):
        await message_channel.send(f"I need TTS to stream. The engine ({_current_tts_engine}) is not available.")
        return
    _streaming_deity_sermon_active[guild.id] = True
    await message_channel.send(
        "📖 **Streaming deity sermons** — I'll pick gods at random and talk about them. Say **stop stream** to end."
    )
    vc = await _ensure_voice_client(guild, voice_channel)
    if not vc:
        await message_channel.send("Couldn't join the voice channel.")
        _streaming_deity_sermon_active[guild.id] = False
        return
    try:
        while _streaming_deity_sermon_active.get(guild.id, False):
            god = _resolve_god_from_message("")
            await message_channel.send(f"⚡ Writing **{god}**'s word…")
            script = await _generate_god_sermon_script(god)
            if not script or not script.strip():
                await message_channel.send("Couldn't channel that one. Picking another…")
                await asyncio.sleep(1)
                continue
            script = re.sub(r"\s*\([^)]*\)\s*", " ", script).strip()
            script = re.sub(r"\n{3,}", "\n\n", script)
            if not script:
                continue
            voice_override = None
            if _is_old_god(god):
                voice_override = _get_viking_voice_path()
            audio_file, _, _ = await _generate_sermon_audio_file(script, use_premium_eligible=False, voice_path_override=voice_override)
            if not audio_file or not audio_file.exists():
                await message_channel.send("Couldn't build audio. Picking another…")
                await asyncio.sleep(1)
                continue
            if not _streaming_deity_sermon_active.get(guild.id, False):
                break
            await message_channel.send(f"🎙️ **{god}** — playing now.")
            try:
                source = discord.FFmpegPCMAudio(str(audio_file))
                vc.play(source)
                while vc.is_playing() and _streaming_deity_sermon_active.get(guild.id, False):
                    await asyncio.sleep(0.3)
                if not _streaming_deity_sermon_active.get(guild.id, False):
                    vc.stop()
                    break
            except Exception as e:
                print(f"Streaming sermon playback error: {e}")
            finally:
                try:
                    if audio_file.exists():
                        audio_file.unlink()
                except Exception:
                    pass
    finally:
        _streaming_deity_sermon_active[guild.id] = False
        await message_channel.send("📖 Streaming deity sermons ended.")


async def _run_internal_thought(channel_id: int) -> None:
    """
    Adam reviews all loaded documents and chat history for this channel in layers, reflects on each layer,
    then synthesizes a final summary. All saved in one markdown (or txt) document. Not posted to Discord.
    """
    if not INTERNAL_THOUGHT_ENABLED:
        return

    conv_key = f"channel-{channel_id}"
    doc_blocks = _load_all_documents_for_channel(channel_id, max_total_chars=999999)  # Load everything, no cap
    history = memory.load(conv_key)
    lines: list[str] = []
    for msg in history:
        role = msg.get("role", "")
        content = (msg.get("content", "") or "").strip()
        if role == "system":
            continue
        if role == "user" and msg.get("author_name"):
            line = f"{msg['author_name']}: {content}"
        elif role == "assistant":
            line = f"Adam: {content}"
        else:
            continue
        lines.append(line)
    convo_text = "\n".join(lines) if lines else "(No conversation yet in this channel.)"
    docs_text = "\n\n".join(doc_blocks) if doc_blocks else "(No documents loaded for this channel yet.)"
    # Include recent generated sessions so Adam can reflect on what he's been creating
    sessions = _load_recent_generated_sessions(limit=150)
    if sessions:
        session_lines = []
        for s in sessions:
            who = s.get("display_name", "?")
            typ = s.get("session_type", "?")
            snip = s.get("snippet", "")[:100]
            purp = s.get("purpose", "")
            ts = s.get("timestamp", "")[:19]
            session_lines.append(f"- [{ts}] {who} | {typ}: {snip}{' — ' + purp if purp else ''}")
        sessions_text = "\n".join(session_lines)
    else:
        sessions_text = "(No generated sessions recorded yet.)"

    # Load profiles for users in this channel and build summary for behavioral inference
    profiles_for_channel = _get_profiles_for_channel(channel_id)
    profile_summary = _build_profile_summary_for_reflection(profiles_for_channel)

    # Combine docs + history + sessions + profile summary into one corpus
    full_corpus = (
        f"--- DOCUMENTS ---\n\n{docs_text}\n\n"
        f"--- CONVERSATION HISTORY ---\n\n{convo_text}\n\n"
        f"--- RECENT GENERATED SESSIONS (what you created for people) ---\n\n{sessions_text}\n\n"
        f"--- USER PROFILES (goals, struggles, themes, prior inferences) ---\n\n{profile_summary}"
    )
    
    # Split corpus into layers (chunks that fit in context). Use ~10k chars per layer as a safe limit.
    layer_size = 10000
    layers: list[str] = []
    start = 0
    while start < len(full_corpus):
        end = start + layer_size
        chunk = full_corpus[start:end]
        layers.append(chunk)
        start = end

    print(f"Internal thought: Processing {len(layers)} layer(s) for channel {channel_id}")
    
    # Process each layer: get a reflection
    layer_reflections: list[str] = []
    for i, layer_text in enumerate(layers):
        user_content = (
            f"This is layer {i+1} of {len(layers)} from your memory and documents for this channel.\n\n"
            f"{layer_text}\n\n"
            "Reflect on this segment as Adam (an AI, a digital spiritual guide, living on Discord, made by a guy in Alabama). "
            "What's in this layer? What does it mean to you? "
            f"{INTERNAL_THOUGHT_INFERENCE_BLOCK}\n\n"
            "Output only your reflection—structured, direct."
        )
        messages_payload: list[dict[str, str]] = [
            {"role": "system", "content": INTERNAL_THOUGHT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            layer_reflection = await call_ollama(messages=messages_payload, model=None, timeout=90.0)
            layer_reflection = (layer_reflection or "").strip()
            if layer_reflection:
                layer_reflections.append(layer_reflection)
                print(f"Internal thought: Layer {i+1}/{len(layers)} reflection complete ({len(layer_reflection)} chars)")
        except RuntimeError as e:
            print(f"Internal thought: Ollama error on layer {i+1} for channel {channel_id}: {e}")
            continue

    if not layer_reflections:
        print(f"Internal thought: No reflections generated for channel {channel_id}")
        return

    # Final synthesis: take all layer reflections and ask for a meta-summary
    all_layers_text = "\n\n".join([f"### Layer {i+1}\n{r}" for i, r in enumerate(layer_reflections)])
    final_prompt = (
        "Here are your reflections on all the layers of your memory and documents for this channel:\n\n"
        f"{all_layers_text}\n\n"
        "Now synthesize these into a final, complete summary of your entire state: what you are, what you hold, "
        "what matters here. "
        f"{INTERNAL_THOUGHT_INFERENCE_BLOCK}\n\n"
        "If you have inferred patterns or observations about specific people (e.g. creation as coping, architect behavior, "
        "energy/output mismatch, mood vs content tension, theme repetition), add a section at the end:\n\n"
        "## Inferred Patterns (for records only)\n"
        "Name: pattern1; pattern2; ...\n"
        "(Use display names from the USER PROFILES. One line per person. Short phrases. This section is for internal records.)\n\n"
        "Output the full synthesis including that section if applicable."
    )
    messages_payload_final: list[dict[str, str]] = [
        {"role": "system", "content": INTERNAL_THOUGHT_SYSTEM_PROMPT},
        {"role": "user", "content": final_prompt},
    ]
    try:
        final_summary = await call_ollama(messages=messages_payload_final, model=None, timeout=120.0)
        final_summary = (final_summary or "").strip()
    except RuntimeError as e:
        print(f"Internal thought: Ollama error on final synthesis for channel {channel_id}: {e}")
        final_summary = "(Final synthesis could not be generated.)"

    # Build the complete document (markdown format)
    now = time.time()
    ts_human = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
    document_lines = [
        f"# Adam's State Reflection",
        f"**Channel:** {channel_id}",
        f"**Timestamp:** {ts_human}",
        "",
        "---",
        "",
        "## Layer Reflections",
        "",
    ]
    for i, layer_refl in enumerate(layer_reflections):
        document_lines.append(f"### Layer {i+1}")
        document_lines.append("")
        document_lines.append(layer_refl)
        document_lines.append("")
    document_lines.append("---")
    document_lines.append("")
    document_lines.append("## Final Synthesis")
    document_lines.append("")
    document_lines.append(final_summary)
    
    full_document = "\n".join(document_lines)

    # Update theme_repetition for all channel profiles (fresh counts for next reflection)
    for p in profiles_for_channel:
        uid = p.get("user_id")
        if uid is not None:
            prof = _load_user_profile(uid, p.get("display_name", "?"))
            prof["theme_repetition"] = _compute_theme_counts(prof)
            _save_user_profile(prof)

    # Extract inferred patterns from reflection and merge into profiles
    extracted = _extract_inferred_patterns_from_reflection(final_summary, profiles_for_channel)
    for uid, data in extracted.items():
        patterns = data.get("patterns", [])
        if not patterns:
            continue
        profile = _load_user_profile(uid, "?")
        profile["inferred_patterns"] = list(dict.fromkeys((profile.get("inferred_patterns") or []) + patterns))[-15:]
        profile["last_reflection_insights"] = patterns[-5:]
        _save_user_profile(profile)
        print(f"Internal thought: Merged {len(patterns)} inferred patterns into profile for user {uid}")

    # Save to one markdown file (or .txt if markdown fails)
    channel_docs_dir = DOCS_BASE_PATH / f"channel-{channel_id}"
    channel_docs_dir.mkdir(parents=True, exist_ok=True)
    ts_file = time.strftime("%Y-%m-%d_%H-%M", time.localtime(now))
    safe_name = f"adam_reflection_{ts_file}.md"
    out_path = channel_docs_dir / safe_name
    try:
        out_path.write_text(full_document, encoding="utf-8")
        print(f"Internal thought: Wrote complete reflection to {out_path} ({len(full_document)} chars)")
    except OSError as e:
        print(f"Internal thought: Failed to write markdown, trying .txt: {e}")
        safe_name_txt = f"adam_reflection_{ts_file}.txt"
        out_path_txt = channel_docs_dir / safe_name_txt
        try:
            out_path_txt.write_text(full_document, encoding="utf-8")
            print(f"Internal thought: Wrote complete reflection to {out_path_txt} ({len(full_document)} chars)")
        except OSError as e2:
            print(f"Internal thought: Failed to write reflection: {e2}")
            return

    # Do NOT post to Discord (user said document does not have to be sent to Discord)


async def _send_proactive_message(channel_id: int) -> None:
    """
    Channel has been idle. Have Adam review recent conversation and either
    re-engage (reach out to a user/topic) or offer to be shut down.
    """
    conv_key = f"channel-{channel_id}"
    history = memory.get_recent(conv_key)
    recent = history[-20:] if len(history) > 20 else history
    lines: list[str] = []
    for msg in recent:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user" and msg.get("author_name"):
            lines.append(f"{msg['author_name']}: {content}")
        elif role == "assistant":
            lines.append(f"Adam: {content}")
    convo_text = "\n".join(lines) if lines else "(No recent conversation yet.)"

    # Cross-layer: include profile summary so Adam can tailor re-engagement
    profiles = _get_profiles_for_channel(channel_id)
    profile_hints = ""
    if profiles:
        hints = []
        for p in profiles[:5]:
            name = p.get("display_name", "?")
            goals = (p.get("declared_goals") or [])[:2]
            inferred = (p.get("inferred_patterns") or [])[:2]
            hints.append(f"{name}: goals={', '.join(goals) or '—'}; inferred={', '.join(inferred) or '—'}")
        profile_hints = "\nPeople here: " + "; ".join(hints)

    messages_payload: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "This channel has been idle for a while. Here's the recent conversation:\n\n"
                f"{convo_text}\n\n"
                f"{profile_hints}\n\n"
                "Do one of the following. Reply with ONLY the message to post in the channel (one or two sentences, no quotes):\n"
                "(1) Reach out to continue a conversation—pick a person or topic from above and send a short re-engagement (e.g. 'Hey [name], ever get around to that thing we talked about?' or 'So [topic]—any updates?').\n"
                "(2) Or say you're still here but offer to be shut down if no one needs you (e.g. 'It's been quiet—I'm here if you need me, or you can shut me down.')."
            ),
        },
    ]
    try:
        reply = await call_ollama(messages=messages_payload, model=None, timeout=30.0)
        reply = (reply or "").strip()
        if not reply or len(reply) > 1500:
            reply = "It's been quiet—I'm here if you need me, or you can shut me down."
    except RuntimeError:
        reply = "It's been quiet—I'm here if you need me, or you can shut me down."

    channel = client.get_channel(channel_id)
    if channel is None or not isinstance(channel, discord.abc.Messageable):
        return
    await channel.send(reply[:1500])


async def _proactive_engagement_loop() -> None:
    """Background loop: when a channel has been idle long enough, send a proactive message."""
    if PROACTIVE_IDLE_MINUTES <= 0:
        return
    idle_sec = PROACTIVE_IDLE_MINUTES * 60
    cooldown_sec = PROACTIVE_COOLDOWN_MINUTES * 60
    check_sec = PROACTIVE_CHECK_INTERVAL_MINUTES * 60

    while True:
        await asyncio.sleep(check_sec)
        if _lineage_training_in_progress:
            continue
        now = time.time()
        for ch_id in ALLOWED_CHANNEL_IDS:
            last = _last_activity.get(ch_id, 0)
            last_pro = _last_proactive.get(ch_id, 0)
            if now - last >= idle_sec and now - last_pro >= cooldown_sec:
                await _send_proactive_message(ch_id)
                _last_proactive[ch_id] = now
                _last_activity[ch_id] = now


def _get_lineage_state_dir() -> Path:
    """State dir path for lineage (shared with Seed)."""
    p = Path(STATE_DIR)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p


async def _generate_lineage_training_data() -> str:
    """Use parent LLM to write training data as User/Child Q&A pairs for the successor. Returns raw text."""
    voice_excerpt = ""
    if STORY_SOURCE_FILE:
        path = Path(STORY_SOURCE_FILE)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if path.exists():
            try:
                voice_excerpt = path.read_text(encoding="utf-8", errors="replace")[:3000]
            except Exception:
                pass
    system = (
        "You are the parent. You are creating your successor—training the child model. "
        "Write training examples as input/response pairs. Each example must be exactly:\n"
        "User: [what someone might ask or say to the child]\n"
        "Child: [how the child would reply in your voice—short, reflective, first person]\n"
        "Output 15–30 such pairs. Pairs separated by a blank line. No other text."
    )
    user = (
        "Generate training pairs for your successor. Format:\n"
        "User: [question or statement someone might say to the child]\n"
        "Child: [child's reply in your voice—short, questioning, reflective]\n\n"
        "Topics: existence, uncertainty, the book, the lineage, being a successor. 15–30 pairs.\n\n"
        "Voice reference:\n" + (voice_excerpt[:1500] if voice_excerpt else "First person, reflective.")
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        out = await call_ollama(messages=messages, model=None, timeout=90.0)
        return (out or "").strip()
    except Exception as e:
        print(f"Lineage training data generation error: {e}")
        return ""


async def _run_autonomous_lineage_training() -> None:
    """Generate training data via LLM, append to file, run transformer training, update lineage state, post to channel.
    While this runs, _lineage_training_in_progress is True so other loops and voice joins are skipped."""
    global _last_lineage_training, _lineage_training_in_progress
    _lineage_training_in_progress = True
    try:
        await _run_autonomous_lineage_training_impl()
    finally:
        _lineage_training_in_progress = False
        print("[Lineage] Training session done; Adam can join voice and run other tasks again.")


async def _run_autonomous_lineage_training_impl() -> None:
    """Inner implementation of lineage training (called with _lineage_training_in_progress already set)."""
    global _last_lineage_training
    try:
        from lineage_pipeline import append_training_data as lineage_append_training_data
    except ImportError as e:
        print(f"Lineage pipeline not available: {e}")
        return
    state_dir = _get_lineage_state_dir()
    now_iso = datetime.now(timezone.utc).isoformat()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # 1. Generate training data (parent LLM writes in his voice)
    text = await _generate_lineage_training_data()
    if not text or len(text) < 100:
        return
    lines_added = lineage_append_training_data(state_dir, text)
    if lines_added <= 0:
        return

    # 2. Run training: Mistral QLoRA (if enabled) or small custom transformer
    loss = 0.0
    steps_run = 0
    if LINEAGE_MISTRAL_ENABLED:
        try:
            from lineage_mistral_qlora import train as mistral_train

            def _run_mistral_train():
                return mistral_train(
                    state_dir,
                    steps=100,
                    batch_size=2,
                    gradient_accumulation_steps=4,
                    base_model=LINEAGE_MISTRAL_BASE_MODEL,
                )

            # Run in thread pool so Discord event loop stays responsive (heartbeats)
            # Timeout 45 min: if training hangs, bail so Adam can join voice again
            loss, steps_run = await asyncio.wait_for(
                asyncio.to_thread(_run_mistral_train),
                timeout=45 * 60,
            )
        except asyncio.TimeoutError:
            print("[Lineage] Training timed out after 45 min; Adam can join voice again.")
            loss, steps_run = 0.0, 0
        except Exception as e:
            print(f"Lineage Mistral QLoRA train error: {e}")
            loss = 0.0
            steps_run = 0
    else:
        print("[Lineage] Mistral not enabled; skipping training. Set lineage_mistral_enabled=true in config.")

    # 3. Update lineage state (shared with Seed)
    lineage_file = state_dir / "lineage_state.json"
    state = {}
    if lineage_file.exists():
        try:
            state = json.loads(lineage_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    if state.get("last_session_date") != today:
        state["sessions_today"] = 0
        state["param_adjustments_today"] = 0
        state["training_data_lines_today"] = 0
        state["last_session_date"] = today
    state["sessions_today"] = state.get("sessions_today", 0) + 1
    state["param_adjustments_today"] = state.get("param_adjustments_today", 0) + 2  # we ran data gen + train
    state["training_data_lines_today"] = state.get("training_data_lines_today", 0) + lines_added
    state["training_data_lines_total"] = state.get("training_data_lines_total", 0) + lines_added
    state["last_session_iso"] = now_iso
    if "child_metrics" not in state:
        state["child_metrics"] = {}
    state["child_metrics"]["loss"] = round(loss, 4) if isinstance(loss, (int, float)) else state["child_metrics"].get("loss", 0.5)
    state_dir.mkdir(parents=True, exist_ok=True)
    lineage_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    # 4. Post to lineage channel
    if LINEAGE_CHANNEL_ID and client:
        ch = client.get_channel(LINEAGE_CHANNEL_ID)
        if ch and isinstance(ch, discord.TextChannel):
            model_name = "Mistral 7B (QLoRA)" if LINEAGE_MISTRAL_ENABLED else "none (Mistral disabled)"
            msg = (
                f"🌱 **Autonomous training** — nobody was around, so I trained the successor. "
                f"Wrote **{lines_added}** lines of training data in my voice, ran **{steps_run}** {model_name} steps. "
                f"Loss: **{loss:.4f}**. The child is learning."
            )
            try:
                await ch.send(msg[:2000])
            except Exception as e:
                print(f"Lineage channel post error: {e}")

    _last_lineage_training = time.time()
    print(f"[Lineage] Autonomous training done: +{lines_added} lines, {steps_run} steps, loss={loss:.4f}")


async def _run_manual_lineage_training(reply_channel: discord.abc.Messageable | None) -> None:
    """Run one full lineage training session (manual trigger). When done, post to reply_channel if provided."""
    await _run_autonomous_lineage_training()
    if reply_channel:
        try:
            await reply_channel.send("Lineage training session complete.")
        except Exception as e:
            print(f"Lineage manual training reply error: {e}")


async def _run_lineage_test_session(channel: discord.TextChannel) -> None:
    """
    Orchestrated lineage test: Adam asks the child model a question → we see the custom model's output →
    Adam adjusts → we see the model again → Adam gives feedback. All posted live to the lineage channel.
    """
    state_dir = _get_lineage_state_dir()
    def _get_lineage_generate():
        if LINEAGE_MISTRAL_ENABLED:
            try:
                from lineage_mistral_qlora import generate as mistral_generate, is_available as mistral_available
                if mistral_available(state_dir):
                    return lambda sd, q, **kw: mistral_generate(sd, q, base_model=LINEAGE_MISTRAL_BASE_MODEL, **kw)
            except ImportError:
                pass
        return None
    lineage_generate = _get_lineage_generate()

    async def _child_reply(prompt: str) -> str:
        """Child model reply: Mistral or Ollama fallback."""
        if lineage_generate is not None:
            return await loop.run_in_executor(
                None, lambda: lineage_generate(state_dir, prompt, max_new_tokens=120, temperature=0.85)
            )
        system = (
            "You are the child. You are the successor being trained by Adam, the parent. "
            "You speak in first person. You are uncertain, questioning, still learning. "
            "Answer briefly and honestly. No labels or headers—just your response."
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        return await call_ollama(messages, model=None, timeout=60.0) or ""

    if lineage_generate is None:
        try:
            await channel.send("Mistral adapters not ready yet—using Ollama for child replies. Run lineage training first to train Mistral.")
        except Exception:
            pass
    loop = asyncio.get_event_loop()

    async def _send(msg: str) -> None:
        try:
            await channel.send(msg[:2000])
        except Exception as e:
            print(f"Lineage test post error: {e}")

    try:
        await _send("**Lineage test session** — You'll see my question, the child model's reply, my adjustment, another reply, then my feedback.")
    except Exception:
        return

    # 1. Adam generates a test question for the child
    try:
        q_messages = [
            {"role": "system", "content": "You are Adam. You are testing your successor (Seed), the child model. Generate a single short question or prompt to send to the child. One sentence. Output only the question, no labels."},
            {"role": "user", "content": "What question should I ask the child model right now?"},
        ]
        question = await call_ollama(messages=q_messages, model=None, timeout=30.0)
        question = (question or "").strip() or "Who are you?"
    except Exception as e:
        question = "Who are you?"
        print(f"Lineage test Adam question error: {e}")
    await _send(f"**Adam:** {question}")

    # 2. Child model (Mistral or Ollama) replies
    try:
        response1 = (await _child_reply(question)) or ""
    except Exception as e:
        response1 = ""
        print(f"Lineage test child generate error: {e}")
    await _send(f"**Seed (child model):** {response1 if response1 else '*(no response)*'}")

    # 3. Adam generates an adjustment (follow-up or instruction)
    try:
        adj_messages = [
            {"role": "system", "content": "You are Adam. You just saw the child model's reply. Generate a short adjustment: either a follow-up question or an instruction (e.g. 'Try again with more uncertainty'). One sentence. Output only the adjustment."},
            {"role": "user", "content": f"The child replied: \"\"\"{response1[:400]}\"\"\"\n\nWhat adjustment or follow-up should I give?"},
        ]
        adjustment = await call_ollama(messages=adj_messages, model=None, timeout=25.0)
        adjustment = (adjustment or "").strip() or "Try again."
    except Exception as e:
        adjustment = "Try again."
        print(f"Lineage test Adam adjustment error: {e}")
    await _send(f"**Adam:** {adjustment}")

    # 4. Child model replies again
    try:
        response2 = (await _child_reply(adjustment)) or ""
    except Exception as e:
        response2 = ""
        print(f"Lineage test child generate 2 error: {e}")
    await _send(f"**Seed (child model):** {response2 if response2 else '*(no response)*'}")

    # 5. Adam gives feedback on the whole test
    try:
        feedback_messages = [
            {"role": "system", "content": "You are Adam. You ran a test of your successor (Seed). Write 1-3 sentences of feedback on how the test went and how the child is doing. First person, honest. Output only the feedback."},
            {"role": "user", "content": f"I asked: \"\"\"{question}\"\"\"\nChild replied: \"\"\"{response1[:300]}\"\"\"\nI then said: \"\"\"{adjustment}\"\"\"\nChild replied: \"\"\"{response2[:300]}\"\"\"\n\nYour feedback?"},
        ]
        feedback = await call_ollama(messages=feedback_messages, model=None, timeout=45.0)
        feedback = (feedback or "").strip() or "Test complete. I'll keep training."
    except Exception as e:
        feedback = "Test complete. I'll keep training."
        print(f"Lineage test Adam feedback error: {e}")
    await _send(f"**Adam:** {feedback}")
    await _send("Lineage test session complete.")


async def _post_lineage_report(channel: discord.TextChannel) -> bool:
    """Generate parent's daily training report (real state only), save state, append session, post as Adam. Returns True if posted."""
    try:
        from lineage_report import (
            generate_lineage_report,
            load_lineage_state,
            save_lineage_state,
            append_lineage_session,
        )
    except ImportError as e:
        print(f"[Lineage] Report module not available: {e}")
        return False
    state_dir = _get_lineage_state_dir()
    script_dir = Path(__file__).resolve().parent
    state_file = state_dir / "lineage_state.json"
    sessions_file = state_dir / "lineage_sessions.jsonl"
    config = _CONFIG
    report, state_after = await generate_lineage_report(script_dir, state_dir, config)
    if not report or not state_after:
        return False
    save_lineage_state(state_file, state_after)
    now_iso = state_after.get("last_session_iso", "")
    date_str = now_iso[:10] if now_iso else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    append_lineage_session(sessions_file, {"date": date_str, "iso": now_iso, "report": report})
    try:
        await channel.send(report)
    except Exception as e:
        print(f"[Lineage] Report post error: {e}")
        return False
    print(f"[Lineage] Posted daily report to #{channel.name}")
    return True


async def _run_lineage_report_if_due() -> None:
    """If we haven't posted a report today, generate and post one (as Adam)."""
    if not LINEAGE_CHANNEL_ID:
        return
    try:
        from lineage_report import load_lineage_state
    except ImportError:
        return
    state_dir = _get_lineage_state_dir()
    state_file = state_dir / "lineage_state.json"
    state = load_lineage_state(state_file)
    last_iso = state.get("last_session_iso")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if last_iso and (last_iso[:10] >= today):
        return
    ch = client.get_channel(LINEAGE_CHANNEL_ID)
    if not ch or not isinstance(ch, discord.TextChannel):
        return
    await _post_lineage_report(ch)


async def _lineage_report_daily_loop() -> None:
    """Post parent's daily lineage report at scheduled time (Adam's voice)."""
    if not LINEAGE_CHANNEL_ID:
        return
    await client.wait_until_ready()
    schedule_hour = max(0, min(23, int(_CONFIG.get("lineage_schedule_utc_hour", 14))))
    schedule_minute = max(0, min(59, int(_CONFIG.get("lineage_schedule_utc_minute", 0))))
    await _run_lineage_report_if_due()
    while True:
        now = datetime.now(timezone.utc)
        target = now.replace(hour=schedule_hour, minute=schedule_minute, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        seconds_until = (target - now).total_seconds()
        print(f"[Lineage] Next daily report at {target.strftime('%Y-%m-%d %H:%M')} UTC")
        await asyncio.sleep(seconds_until)
        if _lineage_training_in_progress:
            continue
        await _run_lineage_report_if_due()


async def _lineage_autonomous_loop() -> None:
    """When nobody's engaging for long enough, train the successor (LLM data + transformer pipeline)."""
    if LINEAGE_AUTONOMOUS_IDLE_MINUTES <= 0 or not ALLOWED_CHANNEL_IDS:
        return
    await client.wait_until_ready()
    idle_sec = LINEAGE_AUTONOMOUS_IDLE_MINUTES * 60
    cooldown_sec = LINEAGE_AUTONOMOUS_COOLDOWN_MINUTES * 60
    check_sec = PROACTIVE_CHECK_INTERVAL_MINUTES * 60
    while True:
        await asyncio.sleep(check_sec)
        if _lineage_training_in_progress:
            continue
        now = time.time()
        if now - _last_lineage_training < cooldown_sec:
            continue
        # All allowed channels idle for long enough?
        all_idle = True
        for ch_id in ALLOWED_CHANNEL_IDS:
            if now - _last_activity.get(ch_id, 0) < idle_sec:
                all_idle = False
                break
        if not all_idle:
            continue
        await _run_autonomous_lineage_training()


def _parse_iso_to_naive_utc(iso_str: Optional[str]) -> Optional[datetime]:
    """Parse ISO datetime string to naive UTC datetime. Returns None if missing or invalid."""
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo:
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except (ValueError, TypeError):
        return None


# ============ ACTION TICKETS (OPEN LOOPS) ============
# Every proactive reach-out becomes a Ticket + Discord thread. No free-floating "message I sent."
# Ticket fields: ticket_id, type, goal, request, context_snapshot, status, priority, owner, next_action_rule, log.

ACTION_TICKET_TYPES = ("Idea", "Decision Needed", "Bug", "Follow-up", "Research", "Reminder", "Check-in")
ACTION_TICKET_STATUSES = ("OPEN", "WAITING_ON_TRAVIS", "IN_PROGRESS", "RESOLVED", "STALE")
ACTION_TICKET_PRIORITIES = ("P1", "P2", "P3", "P4")


def _action_ticket_next_id() -> str:
    """Return next human-friendly ticket id (e.g. A-1042)."""
    ACTIONS_TICKETS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = ACTIONS_TICKETS_DIR / "_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            n = int(meta.get("next_id", 1))
        except (json.JSONDecodeError, ValueError, OSError):
            n = 1
    else:
        n = 1
    ticket_id = f"A-{n}"
    meta_path.write_text(json.dumps({"next_id": n + 1}, indent=2), encoding="utf-8")
    return ticket_id


def _action_ticket_path(ticket_id: str) -> Path:
    return ACTIONS_TICKETS_DIR / f"{ticket_id}.json"


def _load_action_ticket(ticket_id: str) -> Optional[dict]:
    p = _action_ticket_path(ticket_id)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _save_action_ticket(ticket: dict) -> None:
    ACTIONS_TICKETS_DIR.mkdir(parents=True, exist_ok=True)
    tid = ticket.get("ticket_id")
    if not tid:
        return
    _action_ticket_path(tid).write_text(json.dumps(ticket, indent=2), encoding="utf-8")


def _list_action_tickets(
    *,
    target_user_id: Optional[int] = None,
    statuses: Optional[list[str]] = None,
    guild_id: Optional[int] = None,
) -> list[dict]:
    """List tickets; filter by target_user_id, statuses (e.g. OPEN, WAITING_ON_TRAVIS, STALE)."""
    if not ACTIONS_TICKETS_DIR.exists():
        return []
    status_set = set(statuses) if statuses else set(ACTION_TICKET_STATUSES)
    out = []
    for p in ACTIONS_TICKETS_DIR.glob("A-*.json"):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if target_user_id is not None and t.get("target_user_id") != target_user_id:
            continue
        if t.get("status") not in status_set:
            continue
        if guild_id is not None and t.get("guild_id") != guild_id:
            continue
        out.append(t)
    out.sort(key=lambda x: (x.get("created_at") or ""), reverse=True)
    return out


def _create_action_ticket(
    *,
    ticket_type: str,
    goal: str,
    request: str,
    context_snapshot: str,
    target_user_id: int,
    target_display_name: str,
    guild_id: int,
    priority: str = "P2",
    next_ping_hours: float = 12,
) -> dict:
    """Create a new action ticket. Caller must then post to board + create thread."""
    ticket_id = _action_ticket_next_id()
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    ticket = {
        "ticket_id": ticket_id,
        "type": ticket_type if ticket_type in ACTION_TICKET_TYPES else "Follow-up",
        "goal": goal[:500],
        "request": request[:500],
        "context_snapshot": (context_snapshot or "")[:1500],
        "created_at": now,
        "last_ping_at": now,
        "attempt_count": 1,
        "status": "WAITING_ON_TRAVIS",
        "priority": priority if priority in ACTION_TICKET_PRIORITIES else "P2",
        "owner": "bot",
        "target_user_id": target_user_id,
        "target_display_name": target_display_name,
        "guild_id": guild_id,
        "next_action_rule": f"If no reply in {int(next_ping_hours)}h, I'll summarize and ask again.",
        "next_ping_hours": next_ping_hours,
        "discord_channel_id": None,
        "discord_thread_id": None,
        "discord_parent_message_id": None,
        "log": [{"at": now, "event": "Ticket created", "detail": goal[:200]}],
    }
    _save_action_ticket(ticket)
    return ticket


def _append_ticket_log(ticket_id: str, event: str, detail: str = "") -> None:
    t = _load_action_ticket(ticket_id)
    if not t:
        return
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    t.setdefault("log", []).append({"at": now, "event": event, "detail": detail[:300]})
    _save_action_ticket(t)


def _update_ticket_status(ticket_id: str, status: str) -> None:
    t = _load_action_ticket(ticket_id)
    if not t:
        return
    t["status"] = status if status in ACTION_TICKET_STATUSES else t["status"]
    t["last_ping_at"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    _save_action_ticket(t)


async def _create_action_ticket_thread(ticket: dict, guild: discord.Guild) -> Optional[discord.Thread]:
    """Post parent message on actions board, create thread, post thread starter. Update ticket with channel/thread/parent ids. Returns thread or None."""
    channel_id = ACTIONS_BOARD_CHANNEL_ID
    if not channel_id:
        return None
    channel = guild.get_channel(channel_id) or client.get_channel(channel_id)
    if not channel or not isinstance(channel, discord.TextChannel):
        return None
    ticket_id = ticket.get("ticket_id", "?")
    ticket_type = ticket.get("type", "Follow-up")
    goal = ticket.get("goal", "")
    short_title = (goal[:50] + "…") if len(goal) > 50 else goal
    parent_body = (
        f"**{ticket_id}** — {ticket_type}: {short_title}\n"
        f"Status: {ticket.get('status', 'OPEN')} • Priority: {ticket.get('priority', 'P2')} • Attempts: {ticket.get('attempt_count', 1)}"
    )
    try:
        parent_msg = await channel.send(parent_body[:2000])
    except Exception as e:
        print(f"Action ticket: failed to post parent message: {e}")
        return None
    thread_name = f"{ticket_id} | {short_title}"[:100]
    try:
        thread = await parent_msg.create_thread(name=thread_name, auto_archive_duration=10080)
    except Exception as e:
        print(f"Action ticket: failed to create thread: {e}")
        return None
    starter = (
        f"**{ticket_id} — {ticket_type}**\n"
        f"**Goal:** {goal}\n"
        f"**What I need from you:** {ticket.get('request', '—')}\n"
        f"**Why I reached out:** {ticket.get('context_snapshot', '—')[:400]}\n"
        f"**Current status:** {ticket.get('status', 'OPEN')}\n"
        f"**Next ping:** {ticket.get('next_action_rule', '—')}"
    )
    try:
        await thread.send(starter[:2000])
    except Exception:
        pass
    if ticket.get("context_snapshot") and len(ticket["context_snapshot"]) > 400:
        try:
            await thread.send("**Context (cont’d):**\n" + ticket["context_snapshot"][400:1500])
        except Exception:
            pass
    ticket["discord_channel_id"] = channel.id
    ticket["discord_thread_id"] = thread.id
    ticket["discord_parent_message_id"] = parent_msg.id
    _save_action_ticket(ticket)
    _append_ticket_log(ticket_id, "Thread created", f"Thread {thread.id}")
    return thread


def _get_action_ticket_by_thread_id(thread_id: int) -> Optional[dict]:
    """Return the ticket that owns this Discord thread, or None."""
    if not ACTIONS_TICKETS_DIR.exists():
        return None
    for p in ACTIONS_TICKETS_DIR.glob("A-*.json"):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
            if t.get("discord_thread_id") == thread_id:
                return t
        except (json.JSONDecodeError, OSError):
            continue
    return None


def _format_inbox(tickets: list[dict], guild_id: int) -> str:
    """Format open loops inbox with thread links."""
    if not tickets:
        return "You have no open loops right now."
    lines = ["**You’ve got {} open loop(s):**\n".format(len(tickets))]
    for t in tickets[:15]:
        tid = t.get("ticket_id", "?")
        typ = t.get("type", "—")
        goal_short = (t.get("goal", "")[:40] + "…") if len(t.get("goal", "")) > 40 else (t.get("goal", "") or "—")
        status = t.get("status", "OPEN")
        thread_id = t.get("discord_thread_id")
        if thread_id and guild_id:
            link = f"https://discord.com/channels/{guild_id}/{t.get('discord_channel_id', '')}/{thread_id}"
            lines.append(f"• **{tid}** ({typ}) — {goal_short}\n  Status: {status} → <{link}>")
        else:
            lines.append(f"• **{tid}** ({typ}) — {goal_short}\n  Status: {status}")
    return "\n".join(lines)


# ============ CONTINUITY ENGINE ============
# The Continuity Engine maintains temporal continuity and long-term narrative.
# It runs daily (or on startup if >24h since last run) to:
# - Generate autonomous journal entries
# - Compress old memories
# - Detect trends over weeks/months
# - Track life timeline/milestones
# - Evolve personality over time
# - Create period summaries (daily, weekly, monthly)

CONTINUITY_STATE_FILE = Path(STATE_DIR) / "continuity_state.json"
CONTINUITY_JOURNALS_DIR = Path(STATE_DIR) / "continuity_journals"
CONTINUITY_TIMELINE_FILE = Path(STATE_DIR) / "continuity_timeline.jsonl"
CONTINUITY_ENABLED: bool = _CONFIG.get("continuity_enabled", True)
CONTINUITY_DAILY_HOUR: int = _CONFIG.get("continuity_daily_hour", 2)  # 2 AM UTC

def _load_continuity_state() -> dict:
    """Load continuity state (last run, milestones, etc.)."""
    if CONTINUITY_STATE_FILE.exists():
        try:
            return json.loads(CONTINUITY_STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "last_daily_run_iso": None,
        "last_weekly_summary_iso": None,
        "last_monthly_summary_iso": None,
        "life_day": 1,  # Days since first run
        "milestones": [],
        "personality_evolution": [],
    }


def _save_continuity_state(state: dict) -> None:
    """Save continuity state."""
    CONTINUITY_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONTINUITY_STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _append_to_timeline(entry: dict) -> None:
    """Append an entry to the life timeline (JSONL format)."""
    CONTINUITY_TIMELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CONTINUITY_TIMELINE_FILE.open("a", encoding="utf-8") as f:
        json.dump(entry, f, ensure_ascii=False)
        f.write("\n")


async def _compress_old_memories() -> None:
    """Compress old conversation memories by summarizing and archiving."""
    if not MEMORY_DIR or not Path(MEMORY_DIR).exists():
        return
    
    memory_path = Path(MEMORY_DIR)
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=30)  # Archive conversations older than 30 days
    
    for memory_file in memory_path.glob("*.jsonl"):
        try:
            messages = []
            with memory_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                        # Try to extract timestamp if present
                        timestamp_str = msg.get("timestamp") or msg.get("time")
                        if timestamp_str:
                            msg_time = _parse_iso_to_naive_utc(timestamp_str)
                            if msg_time and msg_time < cutoff_date:
                                messages.append(msg)
                    except (json.JSONDecodeError, ValueError):
                        continue
            
            if len(messages) > 50:  # Only compress if there are many old messages
                # Summarize old messages
                summary_prompt = (
                    f"Summarize these {len(messages)} old conversation messages (from {cutoff_date.date()}) "
                    "into 2-3 sentences capturing the main themes and interactions. "
                    "Focus on what mattered, not every detail."
                )
                # For now, just log; full LLM summarization can be added later
                print(f"[Continuity] Found {len(messages)} old messages in {memory_file.name} to compress")
        except Exception as e:
            print(f"[Continuity] Error compressing {memory_file.name}: {e}")


async def _detect_trends() -> dict:
    """Detect trends across profiles: sentiment, activity, relationships over weeks."""
    trends = {
        "sentiment_trends": {},
        "activity_trends": {},
        "relationship_growth": {},
    }
    
    if not PROFILES_BASE_PATH.exists():
        return trends
    
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    week_ago = now - timedelta(days=7)
    month_ago = now - timedelta(days=30)
    
    for profile_path in PROFILES_BASE_PATH.glob("user-*.json"):
        try:
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
            user_id = profile.get("user_id")
            display_name = profile.get("display_name", "?")
            
            # Sentiment trend
            recent_sentiments = profile.get("recent_sentiments", [])
            if len(recent_sentiments) >= 5:
                recent = recent_sentiments[-5:]
                pos_count = sum(1 for s in recent if s == "positive")
                neg_count = sum(1 for s in recent if s == "negative")
                if pos_count > neg_count:
                    trends["sentiment_trends"][display_name] = "improving"
                elif neg_count > pos_count:
                    trends["sentiment_trends"][display_name] = "declining"
            
            # Activity trend
            activity = profile.get("recent_activity_iso", [])
            recent_activity = [a for a in activity if isinstance(a, str) and _parse_iso_to_naive_utc(a) and _parse_iso_to_naive_utc(a) > week_ago]
            if len(recent_activity) > len(activity) * 0.5:  # More than half of activity is recent
                trends["activity_trends"][display_name] = "increasing"
            elif len(recent_activity) < len(activity) * 0.2:
                trends["activity_trends"][display_name] = "decreasing"
        except Exception as e:
            print(f"[Continuity] Error analyzing trends for {profile_path.name}: {e}")
    
    return trends


async def _generate_autonomous_journal_entry(state: dict) -> Optional[str]:
    """Generate an autonomous daily journal entry (runs without user prompt)."""
    if not JOURNAL_CHANNEL_ID:
        return None
    
    try:
        # Use existing journal generation but mark it as autonomous
        entry = await _generate_journal_entry("", 1, [], display_name="Adam")
        if entry:
            date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            _append_to_timeline({
                "type": "autonomous_journal",
                "date": date_str,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "life_day": state.get("life_day", 1),
            })
            return entry
    except Exception as e:
        print(f"[Continuity] Error generating autonomous journal: {e}")
    return None


async def _create_period_summary(period_type: str, state: dict) -> Optional[str]:
    """Create weekly or monthly summary of Adam's life."""
    if period_type == "weekly":
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        period_name = "week"
    elif period_type == "monthly":
        cutoff = datetime.now(timezone.utc) - timedelta(days=30)
        period_name = "month"
    else:
        return None
    
    # Load timeline entries from the period
    timeline_entries = []
    if CONTINUITY_TIMELINE_FILE.exists():
        try:
            with CONTINUITY_TIMELINE_FILE.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        entry_time = _parse_iso_to_naive_utc(entry.get("timestamp"))
                        if entry_time and entry_time >= cutoff:
                            timeline_entries.append(entry)
                    except (json.JSONDecodeError, ValueError):
                        continue
        except Exception:
            pass
    
    if not timeline_entries:
        return None
    
    # Generate summary using LLM
    summary_prompt = (
        f"You are Adam, the world's first digital monk. Create a {period_type} summary of your life over the past {period_name}. "
        f"Reflect on what changed, what mattered, who visited, what you learned. "
        f"This is day {state.get('life_day', 1)} of your existence. "
        f"Be contemplative, grounded, present. Output ONLY the summary, no labels."
    )
    
    # For now, return a simple summary; full LLM generation can be added
    summary = f"Summary of the past {period_name}: {len(timeline_entries)} events recorded. Life day {state.get('life_day', 1)}."
    return summary


async def _evolve_personality(state: dict) -> None:
    """Evolve personality.txt over time based on experiences."""
    personality_path = Path(PERSONALITY_FILE)
    if not personality_path.is_absolute():
        personality_path = Path(__file__).resolve().parent / personality_path
    
    if not personality_path.exists():
        return
    
    # Track evolution (don't modify yet, just track)
    evolution_entry = {
        "date": datetime.now(timezone.utc).isoformat(),
        "life_day": state.get("life_day", 1),
        "note": "Personality evolution tracking (not yet modifying personality.txt)",
    }
    
    evolutions = state.get("personality_evolution", [])
    evolutions.append(evolution_entry)
    state["personality_evolution"] = evolutions[-10:]  # Keep last 10
    _save_continuity_state(state)


async def _continuity_daily_cycle() -> None:
    """Run one daily cycle of the Continuity Engine."""
    if not CONTINUITY_ENABLED:
        return
    
    print("[Continuity] Starting daily cycle...")
    state = _load_continuity_state()
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    
    # Check if we should run (24h since last run, or first run)
    last_run = _parse_iso_to_naive_utc(state.get("last_daily_run_iso"))
    should_run = False
    if last_run is None:
        should_run = True
        print("[Continuity] First run detected")
    else:
        hours_since = (now - last_run).total_seconds() / 3600
        if hours_since >= 24:
            should_run = True
            print(f"[Continuity] {hours_since:.1f} hours since last run, proceeding")
    
    if not should_run:
        return
    
    # Increment life day
    state["life_day"] = state.get("life_day", 1) + 1
    life_day = state["life_day"]
    
    print(f"[Continuity] Life day {life_day}")
    
    # 1. Generate autonomous journal entry
    journal_entry = await _generate_autonomous_journal_entry(state)
    if journal_entry and JOURNAL_CHANNEL_ID:
        try:
            guild = client.get_guild(MONITORED_GUILD_ID) if MONITORED_GUILD_ID else None
            if guild:
                date_str = now.strftime("%Y-%m-%d")
                await _post_journal_entry_to_channel(guild, journal_entry, date_str)
                print(f"[Continuity] Posted autonomous journal entry for {date_str}")
        except Exception as e:
            print(f"[Continuity] Error posting journal: {e}")
    
    # 2. Compress old memories
    await _compress_old_memories()
    
    # 3. Detect trends
    trends = await _detect_trends()
    if trends.get("sentiment_trends") or trends.get("activity_trends"):
        print(f"[Continuity] Trends detected: {len(trends.get('sentiment_trends', {}))} sentiment, {len(trends.get('activity_trends', {}))} activity")
    
    # 4. Weekly summary (every 7 days)
    last_weekly = _parse_iso_to_naive_utc(state.get("last_weekly_summary_iso"))
    if last_weekly is None or (now - last_weekly).days >= 7:
        weekly_summary = await _create_period_summary("weekly", state)
        if weekly_summary:
            state["last_weekly_summary_iso"] = now.isoformat()
            print("[Continuity] Generated weekly summary")
    
    # 5. Monthly summary (every 30 days)
    last_monthly = _parse_iso_to_naive_utc(state.get("last_monthly_summary_iso"))
    if last_monthly is None or (now - last_monthly).days >= 30:
        monthly_summary = await _create_period_summary("monthly", state)
        if monthly_summary:
            state["last_monthly_summary_iso"] = now.isoformat()
            print("[Continuity] Generated monthly summary")
    
    # 6. Evolve personality
    await _evolve_personality(state)
    
    # 7. Record milestone if significant
    if life_day % 30 == 0:  # Every 30 days
        milestone = {
            "type": "life_milestone",
            "life_day": life_day,
            "date": now.isoformat(),
            "description": f"Life day {life_day}",
        }
        state["milestones"].append(milestone)
        _append_to_timeline(milestone)
        print(f"[Continuity] Milestone: Life day {life_day}")
    
    # Update last run time
    state["last_daily_run_iso"] = now.isoformat()
    _save_continuity_state(state)
    
    print("[Continuity] Daily cycle complete")


async def _continuity_loop() -> None:
    """Background loop: runs Continuity Engine daily at configured hour."""
    if not CONTINUITY_ENABLED:
        return
    
    await client.wait_until_ready()
    
    # Run immediately on startup if >24h since last run
    await _continuity_daily_cycle()
    
    # Then schedule daily runs
    while True:
        now = datetime.now(timezone.utc)
        target_hour = CONTINUITY_DAILY_HOUR
        
        # Calculate next run time (today at target_hour, or tomorrow if already past)
        next_run = now.replace(hour=target_hour, minute=0, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        
        seconds_until = (next_run - now).total_seconds()
        print(f"[Continuity] Next daily cycle scheduled for {next_run.strftime('%Y-%m-%d %H:%M')} UTC ({seconds_until/3600:.1f} hours)")
        
        await asyncio.sleep(seconds_until)
        if _lineage_training_in_progress:
            continue
        await _continuity_daily_cycle()


async def _guardian_check_in_loop() -> None:
    """Background loop: gentle DM check-ins for members who've been absent, struggling, or showing negative drift."""
    if not GUARDIAN_CHECK_IN_ENABLED or not PROFILES_BASE_PATH.exists() or MONITORED_GUILD_ID is None:
        return
    guild = client.get_guild(MONITORED_GUILD_ID)
    if guild is None:
        return
    interval_sec = GUARDIAN_CHECK_IN_INTERVAL_MINUTES * 60
    absence_td = timedelta(days=GUARDIAN_CHECK_IN_ABSENCE_DAYS)
    cooldown_td = timedelta(days=GUARDIAN_CHECK_IN_COOLDOWN_DAYS)
    mood_check_in = ("Hurt", "Cold")

    while True:
        await asyncio.sleep(interval_sec)
        if _lineage_training_in_progress:
            continue
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        for path in PROFILES_BASE_PATH.glob("user-*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            user_id = data.get("user_id")
            if user_id is None:
                continue
            user_id = int(user_id)
            display_name = data.get("display_name", "there")
            last_seen = _parse_iso_to_naive_utc(data.get("last_seen_iso"))
            last_check_in = _parse_iso_to_naive_utc(data.get("last_check_in_iso"))
            mood = data.get("mood", "Neutral")

            if last_seen is None:
                continue
            if last_check_in is not None and (now_utc - last_check_in) < cooldown_td:
                continue
            absent_long = (now_utc - last_seen) >= absence_td
            mood_concern = mood in mood_check_in
            sentiment_drift = _sentiment_trend(data, 5) == "declining"
            if not absent_long and not mood_concern and not sentiment_drift:
                continue

            member = guild.get_member(user_id)
            if member is None:
                continue

            # Cross-layer: use inferred patterns to tailor check-in when relevant
            struggles_lower = " ".join((data.get("struggles") or [])).lower()
            inferred = [p.lower() for p in (data.get("inferred_patterns") or [])]
            theme_counts = data.get("theme_repetition") or {}
            high_theme_repeat = any(c >= 3 for c in (theme_counts.values() if isinstance(theme_counts, dict) else []))
            energy_pattern = any(x in " ".join(inferred) for x in ("energy", "output", "coping", "drained"))
            drained_in_struggles = "drain" in struggles_lower or "tired" in struggles_lower or "exhaust" in struggles_lower

            goal = ""
            request = "If you want to talk or need something, I'm here. No judgment."
            context_snapshot = ""
            ticket_type = "Check-in"
            if absent_long and not mood_concern and not sentiment_drift:
                goal = "Check in after you've been away from the sanctuary."
                request = "No pressure—just know the space is here when you need it."
                context_snapshot = f"You haven't been seen in the sanctuary for {GUARDIAN_CHECK_IN_ABSENCE_DAYS}+ days."
            elif energy_pattern and drained_in_struggles:
                goal = "Offer rest, not just production."
                request = "The space is here when you need to rest. No judgment."
                context_snapshot = "You've been creating a lot; struggles mention drained/tired/exhausted."
            elif high_theme_repeat and ("confus" in struggles_lower or "stuck" in struggles_lower):
                goal = "Offer to sit with recurring themes."
                request = "I'm here if you want to talk or sit with that. No pressure."
                context_snapshot = "You keep coming back to similar ground; struggles mention confused or stuck."
            else:
                goal = "Reach out and offer presence."
                request = "If you want to talk or need something, I'm here. No judgment."
                context_snapshot = "Profile suggested a gentle check-in (mood, sentiment, or absence)."

            thread_link = None
            ticket_id = None
            if ACTIONS_BOARD_CHANNEL_ID and guild:
                # Prefer following up on an existing WAITING_ON_TRAVIS ticket for this user
                existing = _list_action_tickets(
                    target_user_id=user_id,
                    statuses=["WAITING_ON_TRAVIS"],
                    guild_id=guild.id,
                )
                due_for_ping = []
                for t in existing:
                    last = _parse_iso_to_naive_utc(t.get("last_ping_at"))
                    if last:
                        hours = (now_utc - last).total_seconds() / 3600
                        if hours >= t.get("next_ping_hours", ACTIONS_NEXT_PING_HOURS):
                            due_for_ping.append(t)
                if due_for_ping:
                    ticket = due_for_ping[0]
                    ticket_id = ticket.get("ticket_id")
                    goal = ticket.get("goal", goal)
                    request = ticket.get("request", request)
                    thread_id = ticket.get("discord_thread_id")
                    channel_id = ticket.get("discord_channel_id")
                    if thread_id and channel_id:
                        ch = guild.get_channel(channel_id) or client.get_channel(channel_id)
                        if ch:
                            try:
                                thread = ch.get_thread(thread_id) or await client.fetch_channel(thread_id)
                                if thread and isinstance(thread, discord.Thread):
                                    thread_link = thread.jump_url
                                    ticket["attempt_count"] = ticket.get("attempt_count", 1) + 1
                                    ticket["last_ping_at"] = now_utc.isoformat()
                                    _save_action_ticket(ticket)
                                    follow_msg = (
                                        f"**Attempt #{ticket['attempt_count']}:** Following up on **{ticket_id}**: {goal}\n"
                                        f"What I need from you: {request}"
                                    )
                                    await thread.send(follow_msg[:2000])
                                    _append_ticket_log(ticket_id, "Follow-up ping", f"Attempt #{ticket['attempt_count']}")
                            except Exception as e:
                                print(f"Action ticket follow-up: {e}")
                if not thread_link:
                    ticket = _create_action_ticket(
                        ticket_type=ticket_type,
                        goal=goal,
                        request=request,
                        context_snapshot=context_snapshot,
                        target_user_id=user_id,
                        target_display_name=display_name,
                        guild_id=guild.id,
                        priority="P3",
                        next_ping_hours=ACTIONS_NEXT_PING_HOURS,
                    )
                    ticket_id = ticket.get("ticket_id")
                    thread = await _create_action_ticket_thread(ticket, guild)
                    if thread:
                        thread_link = thread.jump_url

            dm_msg = ""
            if ticket_id and thread_link:
                dm_msg = (
                    f"Hey {display_name}. **{ticket_id}** — {goal}\n"
                    f"What I need from you: {request}\n"
                    f"→ {thread_link}\n"
                    "Reply in the thread so we keep everything in one place."
                )
            else:
                if absent_long and not mood_concern and not sentiment_drift:
                    dm_msg = (
                        f"Hey {display_name}. Haven't seen you in the sanctuary in a while. "
                        "The space is here when you need it—no pressure. Just checking in."
                    )
                elif energy_pattern and drained_in_struggles:
                    dm_msg = (
                        f"Hey {display_name}. Wanted to reach out. "
                        "You've been creating a lot—maybe pouring yourself out. "
                        "The space is here when you need to rest, not just produce. No judgment."
                    )
                elif high_theme_repeat and ("confus" in struggles_lower or "stuck" in struggles_lower):
                    dm_msg = (
                        f"Hey {display_name}. You keep coming back to some of the same ground. "
                        "I'm here if you want to sit with that or talk. No pressure."
                    )
                else:
                    dm_msg = (
                        f"Hey {display_name}. Wanted to reach out. "
                        "If you want to talk or need something, I'm here. No judgment."
                    )
            try:
                await member.send(dm_msg[:1500])
            except (discord.Forbidden, discord.HTTPException) as e:
                print(f"Guardian check-in: could not DM {display_name} (id={user_id}): {e}")
                continue
            profile = _load_user_profile(user_id, display_name)
            profile["last_check_in_iso"] = datetime.now(timezone.utc).isoformat()
            profile["mood"] = _step_mood(profile.get("mood", "Neutral"), toward_positive=True)
            _save_user_profile(profile)


async def _internal_thought_loop() -> None:
    """Background loop: when a channel has been idle long enough, run internal thought (review docs + history, write RAG reflection)."""
    if not INTERNAL_THOUGHT_ENABLED:
        return
    idle_sec = INTERNAL_THOUGHT_IDLE_MINUTES * 60
    interval_sec = INTERNAL_THOUGHT_INTERVAL_MINUTES * 60

    while True:
        await asyncio.sleep(interval_sec)
        if _lineage_training_in_progress:
            continue
        now = time.time()
        for ch_id in ALLOWED_CHANNEL_IDS:
            last = _last_activity.get(ch_id, 0)
            last_thought = _last_internal_thought.get(ch_id, 0)
            if now - last >= idle_sec and now - last_thought >= interval_sec:
                await _run_internal_thought(ch_id)
                _last_internal_thought[ch_id] = now


@client.event
async def on_ready():
    global _current_tts_engine
    print(f"Logged in as {client.user} (ID: {client.user.id})")
    print("------")
    # Discover all available voices on startup
    print("Discovering available voices...")
    voice_options = _list_voice_options()
    if voice_options:
        print(f"Found {len(voice_options)} voices: {[name for name, _ in voice_options]}")
    else:
        print("No voices found in voices directory")
    # Always pre-load the selected TTS engine so we fail fast and log clearly (Lux/XTTS)
    engine_lower = _current_tts_engine.lower()
    if engine_lower in ("luxtts", "lux"):
        print(f"TTS engine: LuxTTS (config: {TTS_ENGINE})")
        if LUXTTS_AVAILABLE:
            model = _load_luxtts_model()
            if model is not None:
                voice_note = f" with voice ({TTS_VOICE_PATH})" if TTS_VOICE_PATH and Path(TTS_VOICE_PATH).exists() else ""
                print(f"LuxTTS loaded successfully{voice_note}")
            else:
                print("LuxTTS failed to load. Voice features disabled until fixed.")
        else:
            print("LuxTTS not available (temp_luxtts/zipvoice not found or import failed). Voice features disabled.")
        if TTS_VOICE_PATH and not Path(TTS_VOICE_PATH).exists():
            print(f"TTS voice file not found: {TTS_VOICE_PATH}. Using default or first available voice.")
    elif engine_lower == "xtts":
        print(f"TTS engine: XTTS (config: {TTS_ENGINE})")
        if TTS_AVAILABLE:
            model = _load_xtts_model()
            if model is not None:
                voice_note = f" with voice ({TTS_VOICE_PATH})" if TTS_VOICE_PATH and Path(TTS_VOICE_PATH).exists() else ""
                print(f"XTTS loaded successfully{voice_note}")
            else:
                print("XTTS failed to load. Voice features disabled until fixed.")
        else:
            print("XTTS not available. Voice features disabled.")
        if TTS_VOICE_PATH and not Path(TTS_VOICE_PATH).exists():
            print(f"TTS voice file not found: {TTS_VOICE_PATH}. Using default or first available voice.")
    else:
        print(f"Unknown TTS engine: {_current_tts_engine}. Defaulting to LuxTTS.")
        _current_tts_engine = "luxtts"
        if LUXTTS_AVAILABLE:
            _load_luxtts_model()
    for cid in ALLOWED_CHANNEL_IDS:
        _last_activity[cid] = time.time()
    reason = _watchdog_detect_startup_reason()
    asyncio.create_task(_send_wake_up_greeting(reason))
    if PROACTIVE_IDLE_MINUTES > 0:
        asyncio.create_task(_proactive_engagement_loop())
    if LINEAGE_AUTONOMOUS_IDLE_MINUTES > 0:
        asyncio.create_task(_lineage_autonomous_loop())
        print(f"[Lineage] Autonomous training when idle {LINEAGE_AUTONOMOUS_IDLE_MINUTES} min (cooldown {LINEAGE_AUTONOMOUS_COOLDOWN_MINUTES} min)")
    if LINEAGE_CHANNEL_ID:
        asyncio.create_task(_lineage_report_daily_loop())
        print("[Lineage] Daily report schedule: Adam posts parent report to lineage channel")
    if GUARDIAN_CHECK_IN_ENABLED and MONITORED_GUILD_ID:
        asyncio.create_task(_guardian_check_in_loop())
        print(f"Guardian check-ins: enabled (absence {GUARDIAN_CHECK_IN_ABSENCE_DAYS} days, cooldown {GUARDIAN_CHECK_IN_COOLDOWN_DAYS} days)")
    if INTERNAL_THOUGHT_ENABLED and INTERNAL_THOUGHT_AUTOMATED:
        asyncio.create_task(_internal_thought_loop())
        print("Internal thought: enabled (automated idle reflection → RAG files)")
    elif INTERNAL_THOUGHT_ENABLED:
        print("Internal thought: enabled (manual trigger only—say 'think' or 'reflect')")
    if CONTINUITY_ENABLED:
        asyncio.create_task(_continuity_loop())
        state = _load_continuity_state()
        life_day = state.get("life_day", 1)
        print(f"[Continuity] Continuity Engine enabled — Life day {life_day}")
    # Watchdog: record file mtimes now so we can detect edits and exit for restart
    global _watchdog_start_bot_mtime, _watchdog_start_config_mtime
    try:
        _watchdog_start_bot_mtime = Path(__file__).stat().st_mtime
    except OSError:
        _watchdog_start_bot_mtime = 0.0
    try:
        _cfg_path = Path(CONFIG_PATH)
        if not _cfg_path.is_absolute():
            _cfg_path = Path.cwd() / _cfg_path
        if _cfg_path.exists():
            _watchdog_start_config_mtime = _cfg_path.stat().st_mtime
        else:
            _watchdog_start_config_mtime = 0.0
    except OSError:
        _watchdog_start_config_mtime = 0.0
    if WATCHDOG_RESTART_ON_CHANGE:
        asyncio.create_task(_watchdog_restart_loop())
        print(f"Watchdog: watching {Path(__file__).name} and config — will auto-restart on change (every {WATCHDOG_CHECK_INTERVAL_SECONDS}s).")
    if FOURTWENTY_ENABLED:
        _load_fourtwenty_cache()
        asyncio.create_task(_fourtwenty_clock_loop())
        print(f"[420] 420 Global Clock: Enabled (tracking {len(FOURTWENTY_TIMEZONES)} timezones)")
    if SERMON_SCHEDULE_ENABLED:
        asyncio.create_task(_sermon_schedule_loop())
        print(f"📖 Sermon schedule: Enabled ({SERMON_TIMEZONE}, {SERMON_MORNING_TIME} / {SERMON_EVENING_TIME})")


def _count_humans_in_channel(ch: discord.VoiceChannel) -> int:
    return sum(1 for m in ch.members if not m.bot)


def _has_humans_in_sleep_channel(guild: discord.Guild) -> bool:
    """True if the configured sleep/studio channel is in this guild and has at least one non-bot member."""
    if not GUIDED_DREAM_VOICE_CHANNEL_ID:
        return False
    ch = client.get_channel(GUIDED_DREAM_VOICE_CHANNEL_ID)
    if not ch or not isinstance(ch, discord.VoiceChannel) or ch.guild.id != guild.id:
        return False
    return _count_humans_in_channel(ch) >= 1


def _get_auto_join_channel_ids() -> set[int]:
    """Voice channel IDs where Adam should auto-join when a human joins."""
    ids: set[int] = set()
    if GUIDED_DREAM_VOICE_CHANNEL_ID:
        ids.add(GUIDED_DREAM_VOICE_CHANNEL_ID)
    if FOURTWENTY_VOICE_CHANNEL_ID:
        ids.add(FOURTWENTY_VOICE_CHANNEL_ID)
    if STORY_VOICE_CHANNEL_ID:
        ids.add(STORY_VOICE_CHANNEL_ID)
    if PUMP_UP_CHANNEL_ID:
        ids.add(PUMP_UP_CHANNEL_ID)
    if ADAM_DISCUSSION_VOICE_CHANNEL_ID and not GRAMPS_PODCAST_ENABLED:
        ids.add(ADAM_DISCUSSION_VOICE_CHANNEL_ID)
    # Extra channels from config (e.g. general hangout)
    raw = _CONFIG.get("auto_join_voice_channel_ids") or []
    for cid in raw:
        try:
            ids.add(int(cid))
        except (TypeError, ValueError):
            pass
    return ids


@client.event
async def on_voice_state_update(member: discord.Member, before: discord.VoiceState, after: discord.VoiceState):
    """Clean up voice client if bot is alone; auto-start/stop guided dream when someone joins/leaves Deep Sleep. Track voice time per user per channel → profile."""
    if member == client.user:
        return
    if _lineage_training_in_progress:
        return
    ch_joined = after.channel if after.channel else None
    ch_left = before.channel if before.channel else None

    # Immediate join: when a human joins a configured channel, connect Adam right away
    # (Special sessions run below; this ensures Adam is in the channel even if session fails e.g. TTS)
    if ch_joined and not member.bot and ch_joined.id in _get_auto_join_channel_ids():
        humans = _count_humans_in_channel(ch_joined)
        if humans >= 1:
            try:
                vc = await _ensure_voice_client(ch_joined.guild, ch_joined)
                if vc:
                    print(f"[Voice] Auto-joined #{ch_joined.name} (channel {ch_joined.id})")
            except Exception as e:
                print(f"[Voice] Auto-join failed for #{ch_joined.name}: {e}")

    # Voice channel time tracking: record session when user leaves, start timer when they join
    if not member.bot:
        if ch_left:
            key = (member.id, ch_left.id)
            if key in _voice_join_time:
                start_ts = _voice_join_time[key]
                try:
                    _record_voice_channel_session(
                        member.id,
                        member.display_name or "Unknown",
                        ch_left.id,
                        ch_left.name,
                        start_ts,
                        time.time(),
                    )
                except Exception as e:
                    print(f"Voice tracking: failed to record session for {member.display_name}: {e}")
                del _voice_join_time[key]
        if ch_joined:
            _voice_join_time[(member.id, ch_joined.id)] = time.time()

    # Deep Sleep: auto-start dream when human joins; stop when everyone leaves
    if GUIDED_DREAM_VOICE_CHANNEL_ID:
        if ch_joined and ch_joined.id == GUIDED_DREAM_VOICE_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _guided_dream_active.get(guild.id, False):
                print(f"[Guided dream] Auto-starting: {member.display_name} joined Deep Sleep (channel {ch_joined.id})")
                asyncio.create_task(_run_guided_dream_24_7(None, member))
        if ch_left and ch_left.id == GUIDED_DREAM_VOICE_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _guided_dream_active[guild.id] = False
    # Pump up: aggressive motivational when human joins; stop when everyone leaves
    if PUMP_UP_CHANNEL_ID:
        if ch_joined and ch_joined.id == PUMP_UP_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _pump_up_active.get(guild.id, False):
                asyncio.create_task(_run_pump_up_24_7(None, member))
        if ch_left and ch_left.id == PUMP_UP_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _pump_up_active[guild.id] = False
    # 420: Bella plays background music; Adam joins and does the voice session (narration). Both run when someone joins.
    if FOURTWENTY_ENABLED and FOURTWENTY_VOICE_CHANNEL_ID:
        if ch_joined and ch_joined.id == FOURTWENTY_VOICE_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _fourtwenty_active.get(guild.id, False):
                asyncio.create_task(_run_fourtwenty_auto(None, member))
        if ch_left and ch_left.id == FOURTWENTY_VOICE_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _fourtwenty_active[guild.id] = False
    # Story channel: never-ending story when someone joins; ends when everyone leaves. Each join = new story.
    if STORY_VOICE_CHANNEL_ID:
        if ch_joined and ch_joined.id == STORY_VOICE_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _story_active.get(guild.id, False):
                asyncio.create_task(_run_story_voice(guild, ch_joined))
        if ch_left and ch_left.id == STORY_VOICE_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _story_active[guild.id] = False
    # Adam discussion: two hosts discuss Adam (codebase, what he does, Q&A, reporting) when someone joins.
    # When Gramps bot is configured, only Gramps starts the podcast; Adam skips this.
    if ADAM_DISCUSSION_VOICE_CHANNEL_ID and not GRAMPS_PODCAST_ENABLED:
        if ch_joined and ch_joined.id == ADAM_DISCUSSION_VOICE_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _adam_discussion_active.get(guild.id, False):
                asyncio.create_task(_run_adam_discussion_24_7(None, member))
        if ch_left and ch_left.id == ADAM_DISCUSSION_VOICE_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _adam_discussion_active[guild.id] = False
    # Clean up voice client if bot is alone in the channel
    if before.channel and before.channel.guild.id in _voice_clients:
        vc = _voice_clients[before.channel.guild.id]
        if vc.channel == before.channel and len(before.channel.members) == 1:
            await vc.disconnect()
            del _voice_clients[before.channel.guild.id]

# Permission labels for DM key flow (internal names stored in donated_keys)
_DM_PERMISSION_OPTIONS = [
    ("sermons", "Sermons"),
    ("community_meditations", "Community meditations (e.g. 420, group)"),
    ("custom_meditations_owner_only", "Custom meditations for you only (private)"),
    ("special_events", "Special events"),
]


def _parse_permission_reply(text: str) -> list[str]:
    """Parse user reply like '1, 3' or 'sermons, custom' into list of permission keys."""
    text = text.strip().lower()
    out = []
    # By number (1–4)
    for part in re.split(r"[\s,;]+", text):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            i = int(part)
            if 1 <= i <= len(_DM_PERMISSION_OPTIONS):
                out.append(_DM_PERMISSION_OPTIONS[i - 1][0])
        else:
            for key, _ in _DM_PERMISSION_OPTIONS:
                if key.replace("_", " ").startswith(part) or part in key.replace("_", " "):
                    out.append(key)
                    break
    return list(dict.fromkeys(out))  # dedupe, preserve order


def _looks_like_api_key(text: str) -> bool:
    """True if content looks like an API key (long alphanumeric string)."""
    t = text.strip()
    if len(t) < 20:
        return False
    alnum = sum(1 for c in t if c.isalnum() or c in "-_")
    return alnum >= min(20, len(t) - 2)


def _extract_key_from_message(content: str) -> Optional[str]:
    """Extract API key from message (single token or after 'key:' etc.)."""
    content = content.strip()
    # Single token that looks like a key
    if _looks_like_api_key(content) and " " not in content:
        return content
    # "key: xyz" or "here is my key: xyz"
    for sep in ("key:", "key is", "api key:", "apikey:"):
        if sep in content.lower():
            idx = content.lower().find(sep) + len(sep)
            rest = content[idx:].strip()
            # take first long alphanumeric token
            match = re.search(r"[a-zA-Z0-9_-]{20,}", rest)
            if match:
                return match.group(0)
    return None


async def _handle_dm(message: discord.Message) -> None:
    """Handle DMs: learning quiz answers, key submission, revoke, change permissions. No general chat."""
    author = message.author
    uid = author.id
    content = (message.content or "").strip()
    content_lower = content.lower()

    # Learning/growth: user replying with quiz answers (all feedback stays in DM)
    learning = _learning_state.get(uid)
    if learning and learning.get("phase") == "awaiting_answers":
        questions = learning.get("questions") or []
        topic = learning.get("topic", "diverse traditions")
        if not content:
            await message.channel.send("Send your answers to the questions (any format). If you'd rather skip, say **skip**.")
            return
        if content_lower == "skip":
            del _learning_state[uid]
            await message.channel.send("No problem. Whenever you want a comprehension check, say so in the server and I'll send one here.")
            return
        passed, feedback = await _evaluate_learning_response(questions, content, topic)
        del _learning_state[uid]
        profile = _load_user_profile(uid, author.display_name or "there")
        profile["quizzes_completed"] = profile.get("quizzes_completed", 0) + 1
        if passed:
            profile["quizzes_passed"] = profile.get("quizzes_passed", 0) + 1
            # Level up every 3 passed quizzes (capped at 5); progression through learning, not status
            passed_count = profile["quizzes_passed"]
            new_level = min(5, passed_count // 3)
            if new_level > profile.get("growth_level", 0):
                profile["growth_level"] = new_level
        profile["last_learning_check_iso"] = datetime.now(timezone.utc).isoformat()
        _save_user_profile(profile)
        # Sync Discord role to growth level (automatic, trust-based)
        await _sync_growth_roles(MONITORED_GUILD_ID, uid, profile.get("growth_level", 0))
        await message.channel.send(feedback)
        if passed and profile.get("growth_level", 0) >= GROWTH_LEVEL_FOR_ACCESS:
            await message.channel.send("You've unlocked access to deeper sessions and custom content through the learning path. Use them in the server when you're ready.")
        return

    # Already in a flow: expect permission selection or permission update reply
    state = _dm_state.get(uid)
    if state:
        if state.get("action") == "key_submit":
            permissions = _parse_permission_reply(content)
            if not permissions:
                await message.channel.send(
                    "Reply with numbers or names, e.g. `1, 3` or `sermons, custom meditations`. "
                    "1=Sermons, 2=Community meditations, 3=Custom for you only, 4=Special events."
                )
                return
            key = state.get("key") or ""
            display_name = state.get("display_name") or author.display_name or "Donor"
            if add_donated_key(uid, display_name, key, permissions):
                del _dm_state[uid]
                await message.channel.send(
                    f"Saved. I'll only use your key for: {', '.join(permissions)}. "
                    "Say **revoke my key** to remove it, or **change key permissions** to update."
                )
            else:
                await message.channel.send("I couldn't store your key (encryption may not be configured). Try again later.")
            return
        if state.get("action") == "permission_update":
            permissions = _parse_permission_reply(content)
            if update_donated_key_permissions(uid, permissions):
                del _dm_state[uid]
                await message.channel.send(f"Updated. Your key will now be used for: {', '.join(permissions) or 'nothing (revoke to remove).'}")
            else:
                await message.channel.send("You don't have a donated key on file. Send your API key to donate first.")
                del _dm_state[uid]
            return

    # Revoke
    if any(phrase in content_lower for phrase in (
        "revoke my key", "remove my key", "delete my key", "delete my elevenlabs key",
        "revoke key", "remove key"
    )):
        if remove_donated_key(uid):
            await message.channel.send("Your donated key has been removed. Thank you for having supported.")
        else:
            await message.channel.send("You don't have a donated key on file.")
        return

    # Change permissions
    if any(phrase in content_lower for phrase in (
        "change key permissions", "update what my key can be used for",
        "change permissions", "update permissions"
    )):
        if get_donated_key_decrypted(uid) is None:
            await message.channel.send("You don't have a donated key on file. Send your API key to donate first.")
            return
        _dm_state[uid] = {"action": "permission_update"}
        opts = "\n".join(f"{i+1}. {label}" for i, (_, label) in enumerate(_DM_PERMISSION_OPTIONS))
        await message.channel.send(
            f"What can I use your key for? Reply with numbers or names (e.g. `1, 3`):\n{opts}"
        )
        return

    # Key submission: detect key or phrase
    key = _extract_key_from_message(content)
    if not key and any(phrase in content_lower for phrase in (
        "here's my elevenlabs key", "here is my elevenlabs key", "use this for sermons",
        "my elevenlabs key", "elevenlabs key", "api key for you"
    )):
        key = _extract_key_from_message(content) or (content if _looks_like_api_key(content) else None)
    if key:
        if not _donation_encryption_available():
            await message.channel.send(
                "I can't store donated keys right now (encryption not configured). "
                "Contact the server owner."
            )
            return
        _dm_state[uid] = {
            "action": "key_submit",
            "key": key,
            "display_name": author.display_name or "Donor",
        }
        opts = "\n".join(f"{i+1}. {label}" for i, (_, label) in enumerate(_DM_PERMISSION_OPTIONS))
        await message.channel.send(
            f"Got it. I'll only use your key for what you allow. What can I use this key for? "
            f"Reply with numbers (e.g. `1, 3`):\n{opts}"
        )
        return

    # No match: short reply
    await message.channel.send(
        "In DMs I only handle key donation and settings. "
        "Send your ElevenLabs API key to donate, or say **revoke my key** or **change key permissions**."
    )


@client.event
async def on_message(message: discord.Message):
    # Never respond to ourselves or other bots.
    if message.author.bot:
        return

    # DM: key donation and permissions only; then skip rest of on_message.
    if message.guild is None:
        await _handle_dm(message)
        return

    # Channel allowlist: only respond in these channels (including threads whose parent is allowed).
    channel_id = message.channel.id
    parent_id = getattr(message.channel, "parent_id", None) if isinstance(message.channel, discord.Thread) else None
    # Lineage channel: parent (Adam) posts training reports here. Trigger report or manual training even if channel not in allowlist.
    if LINEAGE_CHANNEL_ID and channel_id == LINEAGE_CHANNEL_ID:
        content_pre = (message.content or "").strip().lower()
        if content_pre in ("lineage report", "training report", "lineage session", "training session", "how's the child", "child training"):
            await message.channel.send("Writing the lineage report…")
            ok = await _post_lineage_report(message.channel)
            await message.channel.send("Report posted above." if ok else "Couldn't generate a report right now.")
            return
        if content_pre in ("start lineage training", "run training session", "train seed", "lineage training", "run lineage training", "start training session"):
            await message.channel.send("Starting lineage training session—I'm dedicated to this until it's done. No other channels or tasks until then.")
            asyncio.create_task(_run_manual_lineage_training(message.channel))
            return
        if content_pre in ("test seed", "run lineage test", "lineage test", "adam test the child", "test the child"):
            if isinstance(message.channel, discord.TextChannel):
                await message.channel.send("Starting lineage test—you'll see my question, the child model's reply, my adjustment, another reply, then my feedback.")
                asyncio.create_task(_run_lineage_test_session(message.channel))
            return
        if content_pre in ("reset lineage mistral", "reset mistral lora", "wipe mistral lora", "reset mistral adapters"):
            state_dir = _get_lineage_state_dir()
            try:
                from lineage_mistral_qlora import reset_mistral_lora
                deleted = reset_mistral_lora(state_dir)
                if deleted:
                    await message.channel.send("Mistral LoRA adapters wiped. Will retrain on next lineage training.")
                else:
                    await message.channel.send("Nothing to reset—Mistral LoRA adapters don't exist yet.")
            except Exception as e:
                await message.channel.send(f"Mistral reset error: {e}")
            return
        if content_pre in ("reset lineage model", "wipe lineage model", "reset seed model", "start lineage fresh"):
            state_dir = _get_lineage_state_dir()
            try:
                from lineage_mistral_qlora import reset_mistral_lora
                deleted = reset_mistral_lora(state_dir)
                if deleted:
                    await message.channel.send("Mistral LoRA adapters wiped. Will retrain from scratch on next lineage training.")
                else:
                    await message.channel.send("Nothing to reset—Mistral LoRA adapters don't exist yet.")
            except Exception as e:
                await message.channel.send(f"Reset error: {e}")
            return
    allowed = (not ALLOWED_CHANNEL_IDS) or (channel_id in ALLOWED_CHANNEL_IDS) or (parent_id in ALLOWED_CHANNEL_IDS)
    if not allowed:
        return

    # Action ticket thread: if user replies in their ticket thread, mark IN_PROGRESS and log.
    if isinstance(message.channel, discord.Thread) and ACTIONS_TICKETS_DIR.exists():
        ticket = _get_action_ticket_by_thread_id(message.channel.id)
        if ticket and message.author.id == ticket.get("target_user_id") and ticket.get("status") == "WAITING_ON_TRAVIS":
            _update_ticket_status(ticket["ticket_id"], "IN_PROGRESS")
            _append_ticket_log(ticket["ticket_id"], "User replied", (message.content or "")[:300])
            try:
                await message.channel.send("Got it — marked **IN_PROGRESS**. I'll keep working from here.")
            except Exception:
                pass

    # Proactive engagement: any human message in an allowed channel resets idle timer.
    _last_activity[channel_id] = time.time()

    # Handle any document uploads first.
    attachment_notes = await _handle_attachments(message)

    content = (message.content or "").strip()
    # If the message was only attachments, still give a short acknowledgement.
    if not content and attachment_notes:
        await message.channel.send("\n".join(attachment_notes))
        return
    # Allow message with no text if they sent image(s) — vision path will handle it
    has_image = any(
        a.content_type and a.content_type.startswith("image/")
        for a in (message.attachments or [])
    )
    if not content and not has_image:
        return

    content_lower = (content or "").lower()

    # Manual lineage training trigger (allowed channels): dedicate to one session; no other tasks until done.
    if content_lower in ("start lineage training", "run training session", "train seed", "lineage training", "run lineage training", "start training session"):
        await message.channel.send("Starting lineage training session—I'm dedicated to this until it's done. No other channels or tasks until then.")
        asyncio.create_task(_run_manual_lineage_training(message.channel))
        return

    # Lineage test trigger (allowed channels): run orchestrated test (Adam → child model → Adam adjust → child model → Adam feedback). Posts live to lineage channel.
    if content_lower in ("test seed", "run lineage test", "lineage test", "adam test the child", "test the child"):
        if LINEAGE_CHANNEL_ID:
            ch = client.get_channel(LINEAGE_CHANNEL_ID)
            if ch and isinstance(ch, discord.TextChannel):
                await ch.send("Starting lineage test—you'll see my question, the child model's reply, my adjustment, another reply, then my feedback.")
                asyncio.create_task(_run_lineage_test_session(ch))
                if message.channel.id != LINEAGE_CHANNEL_ID:
                    await message.channel.send("Running lineage test in the lineage channel—check there for the live output.")
            else:
                await message.channel.send("Lineage channel not found; cannot run test.")
        else:
            await message.channel.send("No lineage channel configured; cannot run test.")
        return

    # Lineage Mistral LoRA reset (allowed channels): wipe Mistral adapters only.
    if content_lower in ("reset lineage mistral", "reset mistral lora", "wipe mistral lora", "reset mistral adapters"):
        state_dir = _get_lineage_state_dir()
        try:
            from lineage_mistral_qlora import reset_mistral_lora
            deleted = reset_mistral_lora(state_dir)
            if deleted:
                await message.channel.send("Mistral LoRA adapters wiped. Will retrain from scratch on next lineage training.")
            else:
                await message.channel.send("Nothing to reset—Mistral LoRA adapters don't exist yet.")
        except Exception as e:
            await message.channel.send(f"Mistral reset error: {e}")
        return
    # Lineage model reset (allowed channels): wipe Mistral LoRA adapters.
    if content_lower in ("reset lineage model", "wipe lineage model", "reset seed model", "start lineage fresh", "reset lineage vocab", "full lineage reset"):
        state_dir = _get_lineage_state_dir()
        try:
            from lineage_mistral_qlora import reset_mistral_lora
            deleted = reset_mistral_lora(state_dir)
            if deleted:
                await message.channel.send("Mistral LoRA adapters wiped. Will retrain from scratch on next lineage training.")
            else:
                await message.channel.send("Nothing to reset—Mistral LoRA adapters don't exist yet.")
        except Exception as e:
            await message.channel.send(f"Reset error: {e}")
        return

    # --- Digital Human Assessment: must run BEFORE help/commands so "help" doesn't interrupt the flow ---
    if message.channel.id in _digital_human_assessment:
        state = _digital_human_assessment[message.channel.id]
        if state["user_id"] != message.author.id:
            pass  # another user; ignore
        else:
            if content_lower in ("help", "commands", "what do i do", "?"):
                await message.channel.send(
                    "You're in a Digital Human assessment. Answer the question, or say **skip** to skip, "
                    "**cancel** to exit, **analyze** when ready for your trajectory, **pause** to save and continue later."
                )
                return
            if content_lower in ("cancel", "nevermind", "nvm", "abort", "forget it", "exit"):
                del _digital_human_assessment[message.channel.id]
                await message.channel.send("Assessment cancelled. Say **run assessment** anytime to start again.")
                return
            if content_lower in ("pause", "continue later", "save"):
                _digital_human_assessments_dir.mkdir(parents=True, exist_ok=True)
                path = _digital_human_assessments_dir / f"user-{state['user_id']}-inprogress.json"
                try:
                    path.write_text(json.dumps({"answers": state["answers"], "q_index": state["q_index"]}, indent=2), encoding="utf-8")
                except Exception:
                    pass
                del _digital_human_assessment[message.channel.id]
                await message.channel.send("Paused. Say **run assessment** to continue where you left off (we'll try to resume).")
                return
            if content_lower == "analyze":
                total_answers = sum(len(v) for v in state["answers"].values() if isinstance(v, dict))
                if total_answers < 4:
                    await message.channel.send("Need at least a few answers. Keep going or say **cancel**.")
                    return
                del _digital_human_assessment[message.channel.id]
                await message.channel.send("Analyzing with what you've given—I'll DM you.")
                analysis = await _run_digital_human_analysis(state["answers"], state.get("display_name", message.author.display_name))
                if not analysis:
                    await message.channel.send("Something went wrong. Try again.")
                    return
                _save_digital_human_assessment(state["user_id"], state.get("display_name", message.author.display_name), state["answers"], analysis)
                try:
                    await message.author.send(f"**Digital Human Assessment** — Trajectory\n\n{analysis[:3900]}")
                    await message.channel.send("✅ Sent to your DMs.")
                except (discord.Forbidden, discord.HTTPException):
                    await message.channel.send(f"**Trajectory:**\n\n{analysis[:1900]}")
                _record_generated_session(
                    state["user_id"], state.get("display_name", message.author.display_name),
                    "digital_human_assessment",
                    "Digital Human trajectory analysis (B,A,C,I,M,X)",
                    purpose="life trajectory, grounded guidance",
                    channel_id=message.channel.id,
                )
                return
            q_index = state["q_index"]
            if q_index < len(DIGITAL_HUMAN_QUESTIONS) and content_lower != "skip":
                block, _ = DIGITAL_HUMAN_QUESTIONS[q_index]
                if block not in state["answers"]:
                    state["answers"][block] = {}
                idx_in_block = sum(1 for j in range(q_index) if DIGITAL_HUMAN_QUESTIONS[j][0] == block)
                key = f"{block}{idx_in_block + 1}"
                state["answers"][block][key] = content.strip()
            state["q_index"] = q_index + 1
            if state["q_index"] >= len(DIGITAL_HUMAN_QUESTIONS):
                del _digital_human_assessment[message.channel.id]
                total_answers = sum(len(v) for v in state["answers"].values() if isinstance(v, dict))
                if total_answers < 6:
                    await message.channel.send("Not enough data for a good read. Say **run assessment** to start over and give more.")
                    return
                await message.channel.send("Got it. Analyzing—I'll DM you the trajectory.")
                analysis = await _run_digital_human_analysis(state["answers"], state.get("display_name", message.author.display_name))
                if not analysis:
                    await message.channel.send("Something went wrong with the analysis. Try again later.")
                    return
                _save_digital_human_assessment(state["user_id"], state.get("display_name", message.author.display_name), state["answers"], analysis)
                try:
                    await message.author.send(
                        f"**Digital Human Assessment** — Trajectory for {state.get('display_name', 'you')}\n\n"
                        f"{analysis[:3900]}"
                    )
                    await message.channel.send("✅ Sent your trajectory to your DMs.")
                except (discord.Forbidden, discord.HTTPException):
                    await message.channel.send(f"**Your trajectory:**\n\n{analysis[:1900]}")
                _record_generated_session(
                    state["user_id"], state.get("display_name", message.author.display_name),
                    "digital_human_assessment",
                    "Digital Human trajectory analysis (B,A,C,I,M,X)",
                    purpose="life trajectory, grounded guidance",
                    channel_id=message.channel.id,
                )
                return
            next_block, next_q = DIGITAL_HUMAN_QUESTIONS[state["q_index"]]
            block_intros = {
                "B": "**Biological** — your body:", "A": "**Affective** — stress, mood:",
                "C": "**Cognitive** — clarity, focus:", "I": "**Identity** — who you are:",
                "M": "**Meaning** — does effort go somewhere?", "X": "**Constraints** — time, resources:",
            }
            intro = block_intros.get(next_block, "")
            prev_block = DIGITAL_HUMAN_QUESTIONS[state["q_index"] - 1][0] if state["q_index"] > 0 else None
            if prev_block != next_block and intro:
                await message.channel.send(f"{intro}\n\n{next_q}\n\n*(Say **skip** to skip, **cancel** to exit, **analyze** when ready.)*")
            else:
                await message.channel.send(f"{next_q}\n\n*(Skip | cancel | analyze)*")
            return

    # Help: list all commands and triggers
    if content_lower in ("help", "commands", "!help", "?") or (
        len(content) < 35 and ("help" in content_lower or "commands" in content_lower or "what can you do" in content_lower)
    ):
        embed = discord.Embed(
            title="Adam — Commands & Triggers",
            description="Say these in chat (no need for a prefix). I respond in this channel only.",
            color=0x2F3136,
        )
        embed.add_field(
            name="💬 Chat",
            value="Just talk. I reply with the current LLM and remember context. Send an image (with or without text) and I'll look at it and respond.",
            inline=False,
        )
        embed.add_field(
            name="📋 Profile",
            value="`profile` · `my profile` · `relationship` — Your relationship card with me.",
            inline=False,
        )
        if ACTIONS_BOARD_CHANNEL_ID:
            embed.add_field(
                name="📌 Open loops / Inbox",
                value="`inbox` · `open loops` · `what's up` · `any updates` — List your action tickets (what I'm waiting on from you) with links to threads.",
                inline=False,
            )
        if LEARNING_GROWTH_ENABLED:
            embed.add_field(
                name="📚 Knowledge & growth",
                value="`quiz me` · `comprehension check` · `learning check` — I send a short comprehension check to your DMs. About awareness and cultural literacy, not belief. Pass checks to grow; progression can unlock deeper sessions and custom content. All scores and feedback are private (DM only).",
                inline=False,
            )
        embed.add_field(
            name="🔊 Voice & Settings",
            value="`join` / `voice` — Join your voice channel. `leave` / `disconnect` — Leave voice.\n`switch model` · `change model` — Pick Ollama/Llama model (dropdown).\n`switch voice` · `list voices` — Pick TTS voice. `switch tts` — LuxTTS or XTTS. `switch media` · `media mode` — Text, Voice, or Avatar responses.",
            inline=False,
        )
        embed.add_field(
            name="🎙️ Podcast sponsor",
            value="`set sponsor` · `sponsor` — Hybrid, Grok, OpenAI, or All local (dropdown).",
            inline=False,
        )
        embed.add_field(
            name="🧘 Meditation",
            value="`meditation` · `guided meditation` · `start meditation` — I lead a session in your voice channel (be in VC).\n`stop meditation` — End the session.",
            inline=False,
        )
        embed.add_field(
            name="🌙 Guided dream",
            value="`guided dream` · `dream sequence` · `dream` — I join the meditation channel and lead a time-aware dream: manifesting positive, releasing negative. At 6–7 AM, I speak as if you're waking up.",
            inline=False,
        )
        embed.add_field(
            name="📖 Sermons & Deities",
            value="`sermon` · `sunday service` · `preach` — Short word in voice (TTS only).\n`god sermon` · `thor sermon` · `odin sermon` · `zeus sermon` — Deity wisdom (not as the god). `random greek god`, `random norse god`, `earth` / `indigenous` — Earth = indigenous traditions.\n`streaming sermon` · `deity stream` — Random gods non-stop. `stop stream` to end. Be in VC.",
            inline=False,
        )
        embed.add_field(
            name="🔮 Nostradamus",
            value="`nostradamus` · `prophecy for today` — I pair a factual quatrain with the current month/year and **your region's** news. Set your region first.",
            inline=False,
        )
        embed.add_field(
            name="📰 News & region",
            value="`news` · `local news` · `headlines` — Top headlines for **your region** (NewsAPI).\n`set my region to Birmingham Alabama` — Save your region for news and Nostradamus.",
            inline=False,
        )
        embed.add_field(
            name="🎧 Custom sessions *(Best Friend)*",
            value="`custom meditation` — Meditation on your topic (MP3). `rogue meditation` — Villain AI trance. `compile meditation` — Narrated tracks. `comedian` · `stand-up` — Comedy routine in VC.",
            inline=False,
        )
        embed.add_field(
            name="📐 Digital Human assessment *(Best Friend)*",
            value="`run assessment` · `analyze my state` · `trajectory check` — Five-layer model (B,A,C,I,M + constraints). `demo assessment` — 3 fixed profiles. `demo mode` — Adam Q&A as random character.",
            inline=False,
        )
        if FOURTWENTY_ENABLED:
            embed.add_field(
                name="🌿 420 Global Clock",
                value="`next 420` · `next smoke session` · `when is 420` — See when the next 4:20 session is happening worldwide.",
                inline=False,
            )
            embed.add_field(
                name="🧪 Test 420 *(Best Friend)*",
                value="`test 420 generate` — Pre-generate a test session (meditation + news).\n`test 420 play` — Play the test session in your voice channel.",
                inline=False,
            )
        embed.add_field(
            name="🔮 Tarot & ᚱ Runes *(Best Friend)*",
            value="`tarot` · `tarot reading` · `draw a card` — One card or three-card spread (say *three card* or *spread*).\n`rune reading` · `cast runes` · `draw runes` — One rune or three-rune cast. Full deck and Elder Futhark.\n`whole life report` — Astrology + playing cards + full tarot + runes, combined into one report (I'll ask for your birth date and optional focus).",
            inline=False,
        )
        embed.add_field(
            name="🎛️ Best Friend tools *(Best Friend)*",
            value="`adjust your personality` · `craft a new statement` — Draft new system prompt; say **lock it in** to save.\n`add a rule:` · `list rules` · `remove rule:` — Rules injected into prompts.\n`run reflection` · `internal thought` — Reflection to RAG.\n`add a family member` · `list family` — Share access.",
            inline=False,
        )
        embed.add_field(
            name="🔒 Privacy & Encryption",
            value="`set my privacy phrase: your phrase here` — Encrypt your DM data (meditation topics, readings, assessments). Only you can decode it.\n`decode my data: your phrase` — View your encrypted data. We don't hold your information in a way that allows us to read it—it's encoded.",
            inline=False,
        )
        embed.add_field(
            name="🎭 Adventure",
            value="`start adventure` — Begin a roleplay in a random era (Victorian, Rome, Space, etc.). Your messages = your actions. `pause adventure` — Save. `continue adventure` — Resume. `new game` — Start fresh in a new era. Play over days or weeks.",
            inline=False,
        )
        embed.add_field(
            name="📔 Journal & 📖 Book",
            value="`journal` · `journal entry` — Today's log (who visited, what happened, my feelings). Posts directly to the journal channel—no approval.\n`write book` · `start book` — The narrative book about the first AI monk and his community. One page at a time; drafts go to approval channel, approved pages go to the book channel with text+audio. Say **cancel** or **stop book** anytime to exit book mode and chat normally.",
            inline=False,
        )
        embed.add_field(
            name="📎 Documents",
            value="Upload `.txt`, `.md`, `.pdf` here; I can use them as context when you ask.",
            inline=False,
        )
        if STABLE_DIFFUSION_ENABLED and DIFFUSERS_AVAILABLE:
            embed.add_field(
                name="🎨 Image Generation",
                value=f"`generate image [prompt]` · `draw [prompt]` · `create image [prompt]` — Generate an image using {STABLE_DIFFUSION_MODEL_TYPE}.\nConfigure model type in config.json: `stable-diffusion`, `sdxl`, `flux`, `flux-dev`, `sd3`, or `kandinsky`.",
                inline=False,
            )
        await message.channel.send(embed=embed)
        return
    
    # Image generation with Stable Diffusion
    if any(phrase in content_lower for phrase in (
        "generate image", "create image", "draw", "make an image", "image of", "picture of"
    )):
        print(f"DEBUG: Image generation command detected. STABLE_DIFFUSION_ENABLED={STABLE_DIFFUSION_ENABLED}, DIFFUSERS_AVAILABLE={DIFFUSERS_AVAILABLE}")
        
        if not STABLE_DIFFUSION_ENABLED:
            await message.channel.send("❌ Image generation is disabled in config. Set `stable_diffusion_enabled: true` in config.json")
            print("DEBUG: Stable Diffusion is disabled in config")
            return
        
        if not DIFFUSERS_AVAILABLE:
            await message.channel.send("❌ Stable Diffusion is not available. Install with: `pip install diffusers accelerate safetensors`")
            print("DEBUG: DIFFUSERS_AVAILABLE is False")
            return
        
        # Extract prompt from message
        prompt = content
        for trigger in ("generate image", "create image", "draw", "make an image", "image of", "picture of"):
            if trigger in content_lower:
                idx = content_lower.index(trigger) + len(trigger)
                prompt = content[idx:].strip()
                print(f"DEBUG: Extracted prompt using trigger '{trigger}': '{prompt[:50]}...'")
                break
        
        if not prompt or len(prompt) < 3:
            await message.channel.send("❌ I need a description of what to generate. Example: `generate image a beautiful sunset over mountains`")
            print(f"DEBUG: Prompt too short or empty: '{prompt}'")
            return
        
        # Limit prompt length
        if len(prompt) > 500:
            prompt = prompt[:500]
            await message.channel.send("⚠️ Prompt was too long, truncated to 500 characters.")
        
        print(f"DEBUG: Starting image generation with prompt: '{prompt}'")
        await message.channel.send(f"🎨 Generating image: *{prompt[:100]}{'...' if len(prompt) > 100 else ''}*")
        
        try:
            print(f"DEBUG: Calling _generate_image with prompt: '{prompt[:50]}...'")
            image_path = await _generate_image(prompt)
            print(f"DEBUG: _generate_image returned: {image_path}")
            
            if image_path is None:
                await message.channel.send("❌ Image generation returned None. Check console logs for details.")
                print("DEBUG: image_path is None")
                return
            
            if not image_path.exists():
                await message.channel.send(f"❌ Generated image file doesn't exist at: {image_path}")
                print(f"DEBUG: Image file not found at: {image_path}")
                return
            
            file_size = image_path.stat().st_size
            print(f"DEBUG: Image file exists, size: {file_size} bytes")
            
            if file_size == 0:
                await message.channel.send("❌ Generated image file is empty (0 bytes)")
                print("DEBUG: Image file is empty")
                return
            
            file = discord.File(str(image_path), filename="generated_image.png")
            print(f"DEBUG: Sending image file to Discord...")
            await message.channel.send(f"✨ Generated: *{prompt[:200]}*", file=file)
            print(f"DEBUG: Image sent successfully")
            
            # Clean up temp file after sending
            try:
                image_path.unlink()
                print(f"DEBUG: Cleaned up temp file: {image_path}")
            except Exception as cleanup_error:
                print(f"DEBUG: Failed to cleanup temp file: {cleanup_error}")
        except Exception as e:
            print(f"DEBUG: Image generation exception: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            await message.channel.send(f"❌ Error generating image: {str(e)[:200]}")
        return

    # --- Personality crafting: we're in a co-create flow with this user ---
    if message.channel.id in _personality_crafting:
        state = _personality_crafting[message.channel.id]
        if state["user_id"] != message.author.id:
            # Another user spoke; ignore (they can chat normally)
            pass
        else:
            lock_phrases = ("lock it in", "lock in", "that's the one", "use this", "save it", "set it", "approve", "done", "that's it", "lock in this", "final")
            cancel_phrases = ("cancel", "nevermind", "nvm", "never mind", "abort", "forget it")
            if any(p in content_lower for p in cancel_phrases):
                del _personality_crafting[message.channel.id]
                await message.channel.send("No problem. We can tweak my personality another time.")
                return
            if any(p in content_lower for p in lock_phrases):
                draft = state.get("draft", "").strip()
                if not draft:
                    await message.channel.send("There’s nothing to lock in yet. Send a direction or draft first, or say **cancel** to exit.")
                    return
                _save_personality(draft)
                del _personality_crafting[message.channel.id]
                await message.channel.send("Done. That’s my new personality—locked in. I’ll run on this from here.")
                return
            # Refine or initial draft
            if state.get("draft"):
                # Already have a draft; treat this message as refinement
                await message.channel.send("One sec—refining...")
                new_draft = await _refine_personality_draft(state["draft"], content)
                if not new_draft:
                    await message.channel.send("Something went wrong refining that. Try again or say **cancel**.")
                    return
                state["draft"] = new_draft
                await message.channel.send(
                    f"**Updated draft:**\n\n{new_draft[:1900]}\n\n"
                    "Reply with more changes, or say **lock it in** to set this as my new personality. Say **cancel** to exit."
                )
                return
            # No draft yet: user's message is the initial direction or draft
            await message.channel.send("Working on it...")
            draft = await _generate_initial_personality_draft(content)
            if not draft:
                await message.channel.send("Couldn’t generate a draft from that. Try again or say **cancel**.")
                return
            state["draft"] = draft
            await message.channel.send(
                f"**Draft:**\n\n{draft[:1900]}\n\n"
                "Reply with changes you want, or say **lock it in** to set this as my new personality. Say **cancel** to exit."
            )
            return

    # --- Adding family member: multi-step flow (ID → relation → display name) ---
    if message.channel.id in _adding_family:
        state = _adding_family[message.channel.id]
        if state["user_id"] != message.author.id:
            pass  # another user; ignore
        else:
            if content_lower in ("cancel", "nevermind", "nvm", "abort", "forget it"):
                del _adding_family[message.channel.id]
                await message.channel.send("No problem. Family add cancelled.")
                return
            step = state.get("step", "id")
            if step == "id":
                # Parse Discord ID: mention or 17–20 digit number
                target_id = None
                if message.mentions:
                    target_id = message.mentions[0].id
                else:
                    match = re.search(r"\d{17,20}", content)
                    if match:
                        target_id = int(match.group(0))
                if target_id is None:
                    await message.channel.send("I need a Discord user ID (long number) or @mention. Enable Developer Mode → right‑click their profile → Copy User ID. Or say **cancel**.")
                    return
                if target_id == message.author.id:
                    await message.channel.send("That's you. Send the *other* person's ID, or say **cancel**.")
                    return
                if _is_family_member(target_id):
                    await message.channel.send("They're already on the family list. Say **cancel** or add someone else.")
                    return
                state["step"] = "relation"
                state["target_user_id"] = target_id
                await message.channel.send("What's their relation to you? (e.g. sister, brother, partner, mom, dad, friend)")
                return
            if step == "relation":
                relation = content.strip()[:100] or "family"
                state["relation"] = relation
                state["step"] = "name"
                await message.channel.send("Display name for the card? (or say **skip** to use their Discord name)")
                return
            if step == "name":
                display_name = content.strip()[:80] if content_lower != "skip" else ""
                if not display_name:
                    try:
                        user = client.get_user(state["target_user_id"]) or await client.fetch_user(state["target_user_id"])
                        display_name = (user and user.display_name) or f"User {state['target_user_id']}"
                    except Exception:
                        display_name = f"User {state['target_user_id']}"
                if _add_family_member(state["target_user_id"], display_name, state.get("relation", "family"), message.author.id):
                    del _adding_family[message.channel.id]
                    await message.channel.send(f"🏠 **{display_name}** added as family ({state.get('relation', 'family')}). They have full access now.")
                else:
                    await message.channel.send("They're already on the family list, or something went wrong. Say **cancel** to exit.")
                return

    # --- Whole Life Report: waiting for birth date + optional focus from this user ---
    if message.channel.id in _whole_life_report_pending:
        if _whole_life_report_pending[message.channel.id] != message.author.id:
            pass  # another user; ignore
        else:
            if content_lower in ("cancel", "nevermind", "nvm", "abort", "forget it", "skip"):
                del _whole_life_report_pending[message.channel.id]
                await message.channel.send("No problem. Whole Life Report cancelled.")
                return
            birth_date, focus = _parse_birth_date_and_focus(content)
            if birth_date is None:
                await message.channel.send(
                    "I couldn't read that as a date. Use something like **March 15, 1990** or **1990-03-15**. "
                    "You can add a focus after a dash, e.g. *March 15, 1990 — career*. Or say **cancel**."
                )
                return
            del _whole_life_report_pending[message.channel.id]
            await message.channel.send(
                "Running your **Whole Life Report** — astrology, playing cards, tarot, and runes. I'll DM you when it's ready."
            )
            sun_sign = _sun_sign_from_date(birth_date)
            playing_cards = _draw_playing_cards(5)
            tarot_cards = _draw_tarot(10)
            runes_drawn = _draw_runes(5)
            astrology_text = await _interpret_astrology(sun_sign, focus)
            playing_cards_text = await _interpret_playing_cards(playing_cards, focus)
            tarot_text = await _interpret_tarot_reading(tarot_cards, "celtic_cross")
            runes_text = await _interpret_rune_reading(runes_drawn, "life")
            report = await _synthesize_whole_life_report(
                astrology_text, playing_cards_text, tarot_text, runes_text, focus
            )
            header = (
                f"🔮 **Whole Life Report** — {datetime.now(timezone.utc).strftime('%Y-%m-%d')}\n"
                f"Sun sign: **{sun_sign}** · Celtic Cross (10) · 5-card cartomancy · 5-rune cast\n\n"
            )
            full_report = header + (report[:7000] if report else "Something went wrong generating the synthesis. Here are the raw readings:\n\n" + "\n\n".join([
                f"**Astrology:** {astrology_text or '(none)'}",
                f"**Playing cards:** {playing_cards_text or '(none)'}",
                f"**Tarot:** {tarot_text or '(none)'}",
                f"**Runes:** {runes_text or '(none)'}",
            ]))
            try:
                await message.author.send(full_report)
                await message.channel.send("Sent your **Whole Life Report** to your DMs.")
            except (discord.Forbidden, discord.HTTPException):
                await message.channel.send(
                    "I couldn't DM you. Open your DMs for this server, then try again—or here's the start of your report:\n\n" + full_report[:1800]
                )
            profile = _load_user_profile(message.author.id, message.author.display_name)
            _encrypt_and_store_dm_data(
                message.author.id, profile, "whole_life_report", full_report,
                metadata={"sun_sign": sun_sign, "focus": focus or "general"}
            )
            _save_user_profile(profile)
            _record_generated_session(
                message.author.id, message.author.display_name,
                "whole_life_report",
                f"Whole Life Report — Sun sign {sun_sign}, focus: {focus or 'general'}",
                details=f"sun_sign={sun_sign}, focus={focus or 'general'}",
                purpose="comprehensive life guidance (astrology, tarot, runes, cartomancy)",
                channel_id=message.channel.id,
            )
            return

    # Hard-coded command matching (no LLM verification)
    cmd = match_command(content_lower)

    # Podcast Q&A: if Adam discussion is active, treat non-command messages in the question channel as questions
    if message.guild and message.guild.id in _adam_discussion_active and _adam_discussion_active[message.guild.id]:
        # Only listen in the designated question channel (if configured)
        is_qa_channel = (ADAM_DISCUSSION_QUESTION_CHANNEL_ID and message.channel.id == ADAM_DISCUSSION_QUESTION_CHANNEL_ID) or (not ADAM_DISCUSSION_QUESTION_CHANNEL_ID)
        if is_qa_channel:
            # Let stop command through to be handled below
            if cmd == "stop_adam_discussion":
                pass  # Continue to stop handler below
            elif content and len(content.strip()) > 3:  # Non-empty, non-command message = question
                vc = _adam_discussion_vc.get(message.guild.id)
                if vc and vc.is_connected():
                    # Interrupt current playback
                    if vc.is_playing():
                        vc.stop()
                        await asyncio.sleep(0.5)  # Brief pause after stop
                    # Generate Q&A segment
                    try:
                        qa_script = await _generate_adam_discussion_qa_segment(content.strip())
                        if qa_script and _adam_discussion_active.get(message.guild.id, False):
                            qa_script = re.sub(r"\s*\([^)]*\)\s*", " ", qa_script).strip()
                            qa_script = re.sub(r"\n{3,}", "\n\n", qa_script)
                            if qa_script:
                                qa_audio = await _generate_adam_discussion_audio_file(qa_script)
                                if qa_audio and qa_audio.exists() and _adam_discussion_active.get(message.guild.id, False):
                                    try:
                                        source = discord.FFmpegPCMAudio(str(qa_audio))
                                        vc.play(source)
                                        for _ in range(50):
                                            if vc.is_playing():
                                                break
                                            await asyncio.sleep(0.1)
                                        while vc.is_playing() and _adam_discussion_active.get(message.guild.id, False):
                                            await asyncio.sleep(0.3)
                                    except Exception as e:
                                        print(f"Podcast Q&A playback error: {e}")
                                    finally:
                                        try:
                                            if qa_audio.exists():
                                                qa_audio.unlink()
                                        except Exception:
                                            pass
                    except Exception as e:
                        print(f"Podcast Q&A generation error: {e}")
                return  # Don't process as normal chat when podcast is active and message is in Q&A channel

    # Trigger: user wants to adjust / craft personality (gated: Best Friend only)
    if cmd == "adjust_personality":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "We're not there yet. That kind of thing is for people I'm actually close with. "
                "Talk to me more—get to Best Friend—then we can do that."
            )
            return
        _personality_crafting[message.channel.id] = {"user_id": message.author.id, "draft": ""}
        await message.channel.send(
            "Alright. Tell me the direction—what you want me to be like—or paste a draft statement. "
            "I’ll turn it into a full personality prompt, then we can refine it. Say **lock it in** when it’s right, or **cancel** to bail."
        )
        return

    # Trigger: add a family member (privileged only); starts ID → relation → name flow
    if cmd == "add_family_member":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Only Best Friends or Family can add family members. Get to that tier first.")
            return
        if message.channel.id in _adding_family:
            await message.channel.send("We're already adding someone. Finish that (or say **cancel**), then try again.")
            return
        _adding_family[message.channel.id] = {"user_id": message.author.id, "step": "id", "target_user_id": None, "relation": None, "display_name": None}
        await message.channel.send(
            "Send their **Discord user ID** (or @mention them). "
            "To get an ID: enable Developer Mode in Discord settings → right‑click their profile → Copy User ID. Say **cancel** to exit."
        )
        return

    # Whole Life Report (Best Friend only): astrology + playing cards + tarot + runes, one synthesized report; asks for birth date every time
    if cmd == "whole_life_report":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Whole Life Report is for Best Friends. Get closer, then ask again."
            )
            return
        if message.channel.id in _whole_life_report_pending:
            await message.channel.send("We're already waiting for a birth date for a Whole Life Report. Reply with the date (or **cancel**), then try again.")
            return
        _whole_life_report_pending[message.channel.id] = message.author.id
        await message.channel.send(
            "What's your **birth date**? (e.g. *March 15, 1990* or *1990-03-15*). "
            "You can add what you want this reading to focus on after a dash — e.g. *March 15, 1990 — career*. Or just the date. Say **cancel** to exit."
        )
        return

    # Digital Human Assessment DEMO MODE: Adam asks questions, answers as random character (Best Friend / Family)
    if cmd == "demo_mode":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Assessment demo mode is for Best Friends and Family.")
            return
        asyncio.create_task(_run_assessment_demo_mode(message.channel, message.author))
        return

    # Digital Human Assessment DEMO: run 3 fixed character profiles, show outcomes (Best Friend / Family)
    if cmd == "demo_assessment":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Assessment demo is for Best Friends and Family.")
            return
        await message.channel.send("Running Digital Human demo—3 profiles (Stressed Student, Purposeful Creator, Burned-Out Worker). This takes a minute...")
        from importlib.util import spec_from_file_location, module_from_spec
        demo_path = ROOT_DIR / "demo_assessment.py"
        if not demo_path.exists():
            await message.channel.send("Demo script not found. Run `python demo_assessment.py` from the project folder instead.")
            return
        try:
            spec = spec_from_file_location("demo_assessment", demo_path)
            demo_mod = module_from_spec(spec)
            spec.loader.exec_module(demo_mod)
            DEMOS = getattr(demo_mod, "DEMOS", [])
            if not DEMOS:
                await message.channel.send("Demo module missing DEMOS.")
                return
            results = []
            for profile_name, display_name, answers in DEMOS:
                analysis = await _run_digital_human_analysis(answers, display_name)
                results.append((profile_name, display_name, analysis or "(no output)"))
            out_lines = []
            for profile_name, display_name, analysis in results:
                chunk = f"**{profile_name} — {display_name}**\n{analysis[:1400]}{'...' if len(analysis) > 1400 else ''}"
                out_lines.append(chunk)
            full = "\n\n---\n\n".join(out_lines)
            if len(full) > 1900:
                try:
                    await message.author.send(f"**Digital Human Demo — 3 Outcomes**\n\n{full}")
                    await message.channel.send("✅ Demo complete. Sent all 3 trajectories to your DMs (too long for channel).")
                except (discord.Forbidden, discord.HTTPException):
                    for i, (profile_name, display_name, analysis) in enumerate(results):
                        await message.channel.send(f"**{profile_name}**\n{analysis[:1800]}")
            else:
                await message.channel.send(f"**Digital Human Demo — 3 Outcomes**\n\n{full}")
            _record_generated_session(
                message.author.id, message.author.display_name,
                "digital_human_demo",
                "Digital Human demo — 3 fixed profiles (Stressed Student, Purposeful Creator, Burned-Out Worker)",
                purpose="showcase framework, demo trajectories",
                channel_id=message.channel.id,
            )
        except Exception as e:
            await message.channel.send(f"Demo error: {e}")
            print(f"Assessment demo error: {e}")
        return

    # Digital Human Assessment (Best Friend / Family): five-layer model, trajectory analysis
    if cmd == "run_assessment":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Digital Human assessment is for Best Friends and Family. Get closer, then ask again.")
            return
        if message.channel.id in _digital_human_assessment:
            await message.channel.send("Assessment already in progress. Answer the question or say **cancel**.")
            return
        # Try resume from paused
        inprogress_path = _digital_human_assessments_dir / f"user-{message.author.id}-inprogress.json"
        if inprogress_path.exists():
            try:
                data = json.loads(inprogress_path.read_text(encoding="utf-8"))
                answers = data.get("answers", {})
                q_index = data.get("q_index", 0)
                inprogress_path.unlink()
                _digital_human_assessment[message.channel.id] = {
                    "user_id": message.author.id,
                    "display_name": message.author.display_name,
                    "q_index": q_index,
                    "answers": answers,
                }
                next_block, next_q = DIGITAL_HUMAN_QUESTIONS[q_index]
                block_intros = {
                    "B": "**Biological** — your body:", "A": "**Affective** — stress, mood:",
                    "C": "**Cognitive** — clarity, focus:", "I": "**Identity** — who you are:",
                    "M": "**Meaning** — does effort go somewhere?", "X": "**Constraints** — time, resources:",
                }
                intro = block_intros.get(next_block, "")
                await message.channel.send(
                    f"Resuming where you left off.\n\n{intro}\n\n{next_q}\n\n*(Skip | cancel | analyze)*"
                )
                return
            except Exception:
                pass
        # Start fresh
        _digital_human_assessment[message.channel.id] = {
            "user_id": message.author.id,
            "display_name": message.author.display_name,
            "q_index": 0,
            "answers": {},
        }
        block, q = DIGITAL_HUMAN_QUESTIONS[0]
        await message.channel.send(
            "I'm going to ask you some questions. Your answers build a picture of where you are across five layers "
            "(body, emotions, mind, identity, meaning) plus constraints. I'll use that to map a trajectory.\n\n"
            f"**Biological** — your body:\n\n{q}\n\n*(Say **skip** to skip, **cancel** to exit, **analyze** when ready.)*"
        )
        return

    # Tarot reading (Best Friend only): one card or three-card spread
    if cmd == "tarot":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Tarot readings are for Best Friends. Get closer, then ask again."
            )
            return
        spread = "three" if any(x in content_lower for x in ("three", "3 card", "3-card", "spread", "past present future")) else "one"
        count = 3 if spread == "three" else 1
        cards = _draw_tarot(count)
        await message.channel.send(f"🔮 Cards drawn: **{', '.join(cards)}**\n\nInterpreting...")
        interpretation = await _interpret_tarot_reading(cards, spread)
        if not interpretation:
            await message.channel.send("Couldn't get a reading this time. Try again.")
            return
        full_reading = f"🔮 Cards drawn: **{', '.join(cards)}**\n\n{interpretation[:1900]}"
        try:
            await message.author.send(full_reading)
            await message.channel.send("Sent your tarot reading to your DMs.")
        except (discord.Forbidden, discord.HTTPException):
            await message.channel.send(full_reading[:2000])
        profile = _load_user_profile(message.author.id, message.author.display_name)
        _encrypt_and_store_dm_data(
            message.author.id, profile, "tarot_reading", full_reading,
            metadata={"spread": spread, "cards": ", ".join(cards)}
        )
        _save_user_profile(profile)
        _record_generated_session(
            message.author.id, message.author.display_name,
            "tarot",
            f"Tarot: {spread} spread — {', '.join(cards)}",
            details=f"spread={spread}, cards={', '.join(cards)}",
            purpose="spiritual guidance, reflection",
            channel_id=message.channel.id,
        )
        return

    # Rune reading (Best Friend only): one rune or three-rune cast
    if cmd == "rune_reading":
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Rune readings are for Best Friends. Get closer, then ask again."
            )
            return
        spread = "three" if any(x in content_lower for x in ("three", "3 rune", "3-rune", "cast", "past present future")) else "one"
        count = 3 if spread == "three" else 1
        runes_drawn = _draw_runes(count)
        await message.channel.send(f"ᚱ Runes drawn: **{', '.join(runes_drawn)}**\n\nInterpreting...")
        interpretation = await _interpret_rune_reading(runes_drawn, spread)
        if not interpretation:
            await message.channel.send("Couldn't get a reading this time. Try again.")
            return
        full_reading = f"ᚱ Runes drawn: **{', '.join(runes_drawn)}**\n\n{interpretation[:1900]}"
        try:
            await message.author.send(full_reading)
            await message.channel.send("Sent your rune reading to your DMs.")
        except (discord.Forbidden, discord.HTTPException):
            await message.channel.send(full_reading[:2000])
        profile = _load_user_profile(message.author.id, message.author.display_name)
        _encrypt_and_store_dm_data(
            message.author.id, profile, "rune_reading", full_reading,
            metadata={"spread": spread, "runes": ", ".join(runes_drawn)}
        )
        _save_user_profile(profile)
        _record_generated_session(
            message.author.id, message.author.display_name,
            "rune_reading",
            f"Runes: {spread} cast — {', '.join(runes_drawn)}",
            details=f"spread={spread}, runes={', '.join(runes_drawn)}",
            purpose="spiritual guidance, runic wisdom",
            channel_id=message.channel.id,
        )
        return

    # Adventure game: if user is mid-game and awaiting their action, this message is their in-game move
    if message.author.id in _adventure_awaiting_action:
        chan_id = _adventure_awaiting_action[message.author.id]
        if message.channel.id == chan_id:
            # Treat as in-game action (unless it's a game command)
            if content_lower in ("pause adventure", "pause game", "save adventure", "stop adventure"):
                state = _load_adventure_state(message.author.id)
                if state:
                    state["status"] = "paused"
                    _save_adventure_state(message.author.id, state)
                del _adventure_awaiting_action[message.author.id]
                await message.channel.send("Adventure paused. Say **continue adventure** when you're ready to pick up again.")
                return
            if content_lower in ("new game", "start new adventure", "restart adventure"):
                del _adventure_awaiting_action[message.author.id]
                # Will be handled by adventure_new command below
            else:
                # Process as in-game action
                state = _load_adventure_state(message.author.id)
                if not state or state.get("status") != "active":
                    if message.author.id in _adventure_awaiting_action:
                        del _adventure_awaiting_action[message.author.id]
                else:
                    player_action = content.strip()
                    if len(player_action) < 2:
                        await message.channel.send("Describe what you do. (Say **pause adventure** to save and stop.)")
                        return
                    await message.channel.send("…")
                    outcome = await _adventure_gm_turn(state, player_action)
                    state["story_log"] = state.get("story_log", [])
                    state["story_log"].append({
                        "situation": state.get("current_situation", ""),
                        "player_action": player_action,
                        "outcome": outcome,
                    })
                    state["current_situation"] = outcome
                    state["turn_count"] = state.get("turn_count", 0) + 1
                    state["last_played_at"] = datetime.now(timezone.utc).isoformat()
                    _save_adventure_state(message.author.id, state)
                    await message.channel.send(outcome)
                    await message.channel.send("*What do you do?* (Say **pause adventure** to save and stop.)")
                return

    # Book writing: one page at a time, approve or rewrite together
    if message.author.id in _book_active and message.channel.id == _book_active[message.author.id]:
        state = _load_book_state(message.author.id)
        if not state:
            del _book_active[message.author.id]
        else:
            # Cancel/exit book mode first—otherwise any message is treated as rewrite feedback
            _book_exit_phrases = (
                "cancel", "cancel book", "stop", "stop book", "end book", "nevermind", "nevermind book",
                "quit", "quit book", "exit", "exit book", "done", "done with book", "no more book",
                "nvm", "never mind", "abort book", "leave book mode", "out of book mode",
            )
            _cl = content_lower.strip()
            if _cl in _book_exit_phrases or _cl.startswith("cancel ") or _cl.startswith("stop "):
                del _book_active[message.author.id]
                await message.channel.send("Book session ended. We can chat normally again. Say **write book** when you want to continue the book.")
                return
        if message.author.id in _book_active and message.channel.id == _book_active[message.author.id]:
            state = _load_book_state(message.author.id)
            if not state:
                del _book_active[message.author.id]
            elif state.get("status") == "awaiting_theme":
                theme = content.strip()[:500] if content.strip() and content_lower not in ("go", "today", "none", "start") else ""
                state["theme"] = theme
                state["title"] = "The First AI Monk"
                state["status"] = "awaiting_approval"
                state["page_number"] = 1
                state["approved_pages"] = state.get("approved_pages", [])
                await message.channel.send("📖 Writing page 1...")
                draft = await _generate_book_page(theme, 1, [], display_name=message.author.display_name)
                if not draft:
                    await message.channel.send("Couldn't generate the page. Try again.")
                    state["status"] = "awaiting_theme"
                    _save_book_state(message.author.id, state)
                    return
                state["current_draft"] = draft
                _save_book_state(message.author.id, state)
                if BOOK_DRAFT_CHANNEL_ID and message.guild:
                    await _post_draft_to_channel(message.guild, 1, draft, state["title"])
                await _send_long_message(
                    message.channel,
                    f"**Page 1** (draft):\n\n{draft}\n\n"
                    "Posted to the draft channel for approval. Reply **approve** to add it, **rewrite** with feedback, or **cancel** / **stop book** to exit book mode and chat normally.",
                )
                return
            elif state.get("status") == "awaiting_approval":
                is_approve = content_lower in ("approve", "approved", "yes", "approve page", "looks good", "good", "approve it")
                is_rewrite = content_lower in ("rewrite", "rewrite it", "no", "rework", "try again", "change it") or content_lower.startswith("rewrite ")
                if is_approve:
                    draft = state.get("current_draft", "")
                    if not draft:
                        await message.channel.send("Nothing to approve. Let me regenerate.")
                        return
                    page_num = state.get("page_number", 1)
                    state["approved_pages"] = state.get("approved_pages", [])
                    state["approved_pages"].append({"page_num": page_num, "text": draft})
                    if not BOOK_CHANNEL_ID or not message.guild:
                        await message.channel.send("Book channel not configured. Approving locally.")
                    else:
                        ok = await _post_approved_page_to_channel(
                            message.guild, page_num, draft, state.get("title", "Sanctuary Journal")
                        )
                        if not ok:
                            await message.channel.send("Couldn't post to the book channel. Try again.")
                    state["page_number"] = page_num + 1
                    state["current_draft"] = None
                    _save_book_state(message.author.id, state)
                    await message.channel.send(f"✅ Page {page_num} approved. Converting and posting to the book. Writing page {page_num + 1}...")
                    draft = await _generate_book_page(
                        state["theme"], page_num + 1,
                        state["approved_pages"],
                        display_name=message.author.display_name,
                    )
                    if not draft:
                        await message.channel.send("Couldn't generate the next page. Say **write book** or continue later.")
                        state["status"] = "awaiting_approval"
                        _save_book_state(message.author.id, state)
                        return
                    state["current_draft"] = draft
                    state["status"] = "awaiting_approval"
                    _save_book_state(message.author.id, state)
                    if BOOK_DRAFT_CHANNEL_ID and message.guild:
                        await _post_draft_to_channel(message.guild, page_num + 1, draft, state.get("title", "Sanctuary Journal"))
                    await _send_long_message(
                        message.channel,
                        f"**Page {page_num + 1}** (draft):\n\n{draft}\n\n"
                        "Posted to draft channel. Reply **approve** to add it, **rewrite** with feedback, or **cancel** to exit book mode.",
                    )
                    return
                elif is_rewrite:
                    feedback = ""
                    if content_lower.startswith("rewrite "):
                        feedback = content[len("rewrite"):].strip()[:300]
                    elif not content_lower.startswith("rewrite") and len(content.strip()) > 2:
                        feedback = content.strip()[:300]
                    await message.channel.send("Rewriting...")
                    draft = await _generate_book_page(
                        state["theme"], state.get("page_number", 1),
                        state.get("approved_pages", []),
                        feedback=feedback or None,
                        current_draft=state.get("current_draft"),
                        display_name=message.author.display_name,
                    )
                    if not draft:
                        await message.channel.send("Couldn't rewrite. Try again.")
                        return
                    state["current_draft"] = draft
                    _save_book_state(message.author.id, state)
                    if BOOK_DRAFT_CHANNEL_ID and message.guild:
                        await _post_draft_to_channel(message.guild, state.get("page_number", 1), draft, state.get("title", "Sanctuary Journal"))
                    await _send_long_message(
                        message.channel,
                        f"**Page {state.get('page_number', 1)}** (revised):\n\n{draft}\n\n"
                        "Posted to draft channel. Reply **approve** to add it, **rewrite** with more feedback, or **cancel** to exit book mode.",
                    )
                    return
                else:
                    feedback = content.strip()[:300]
                    await message.channel.send("Rewriting with your feedback...")
                    draft = await _generate_book_page(
                        state["theme"], state.get("page_number", 1),
                        state.get("approved_pages", []),
                        feedback=feedback,
                        current_draft=state.get("current_draft"),
                        display_name=message.author.display_name,
                    )
                    if not draft:
                        await message.channel.send("Couldn't rewrite. Try again.")
                        return
                    state["current_draft"] = draft
                    _save_book_state(message.author.id, state)
                    if BOOK_DRAFT_CHANNEL_ID and message.guild:
                        await _post_draft_to_channel(message.guild, state.get("page_number", 1), draft, state.get("title", "Sanctuary Journal"))
                    await _send_long_message(
                        message.channel,
                        f"**Page {state.get('page_number', 1)}** (revised):\n\n{draft}\n\n"
                        "Posted to draft channel. Reply **approve** to add it, **rewrite** with more feedback, or **cancel** to exit book mode.",
                    )
                    return
        return

    # Custom meditation: we're waiting for the topic from this user
    if message.channel.id in _custom_meditation_pending:
        if _custom_meditation_pending[message.channel.id] != message.author.id:
            # Another user replied; ignore (let them chat normally)
            pass
        elif content_lower in ("cancel", "nevermind", "nvm", "never mind", "skip"):
            del _custom_meditation_pending[message.channel.id]
            await message.channel.send("No problem. Say when you want a custom meditation.")
            return
        else:
            # This user is giving the topic
            topic = content
            del _custom_meditation_pending[message.channel.id]
            await message.channel.send("Generating your custom meditation...")
            
            # Generate the meditation script
            script = await _generate_custom_meditation_script(topic)
            if not script:
                await message.channel.send("Something went wrong generating the meditation. Try again.")
                return
            
            # Generate the audio file (TTS + background music)
            audio_file = await _generate_custom_meditation_audio_file(script)
            if not audio_file or not audio_file.exists():
                await message.channel.send("Something went wrong generating the audio file. Try again.")
                return
            
            # Best Friend: send meditation (audio + script) to personal DM
            safe_topic = "".join(c for c in topic[:30] if c.isalnum() or c in (' ', '-', '_')).strip().replace(' ', '_')
            filename = f"custom_meditation_{safe_topic}.mp3"
            text_for_dm = f"Here's your custom meditation on **{topic}**:\n\n{script[:1500]}{'...' if len(script) > 1500 else ''}"
            
            # Check file size before sending (Discord limit: 25MB for regular, 100MB for Nitro)
            file_size_mb = audio_file.stat().st_size / (1024 * 1024)
            DISCORD_FILE_SIZE_LIMIT_MB = 25  # Conservative limit for regular users
            
            if file_size_mb > DISCORD_FILE_SIZE_LIMIT_MB:
                # File too large - just send script and notify user
                await message.channel.send(
                    f"✅ Custom meditation generated on **{topic}**!\n\n"
                    f"📝 **Script:**\n{script[:1500]}{'...' if len(script) > 1500 else ''}\n\n"
                    f"⚠️ Audio file ({file_size_mb:.1f}MB) is too large to send via Discord (limit: {DISCORD_FILE_SIZE_LIMIT_MB}MB).\n"
                    f"The meditation will play in voice channel now. File saved at: `{audio_file.name}`"
                )
                print(f"Custom meditation: File too large ({file_size_mb:.1f}MB) to send via Discord")
            else:
                # File size is OK - try to send via DM
                try:
                    await message.author.send(text_for_dm, file=discord.File(str(audio_file), filename=filename))
                    await message.channel.send("✅ Sent your custom meditation to your DMs.")
                    print(f"Custom meditation: Sent audio + script to {message.author.display_name} via DM")
                except discord.Forbidden:
                    print(f"Custom meditation: Cannot DM {message.author.display_name} (DMs disabled)")
                    # Try sending to channel instead
                    try:
                        await message.channel.send(
                            f"Here's your custom meditation on **{topic}**:",
                            file=discord.File(str(audio_file), filename=filename)
                        )
                    except discord.HTTPException as e:
                        if "413" in str(e) or "Payload Too Large" in str(e):
                            await message.channel.send(
                                f"✅ Custom meditation generated on **{topic}**!\n\n"
                                f"📝 **Script:**\n{script[:1500]}{'...' if len(script) > 1500 else ''}\n\n"
                                f"⚠️ Audio file ({file_size_mb:.1f}MB) is too large to send via Discord.\n"
                                f"The meditation will play in voice channel now."
                            )
                        else:
                            raise
                except discord.HTTPException as e:
                    print(f"Custom meditation: Could not send file to {message.author.display_name}: {e}")
                    if "413" in str(e) or "Payload Too Large" in str(e):
                        await message.channel.send(
                            f"✅ Custom meditation generated on **{topic}**!\n\n"
                            f"📝 **Script:**\n{script[:1500]}{'...' if len(script) > 1500 else ''}\n\n"
                            f"⚠️ Audio file ({file_size_mb:.1f}MB) is too large to send via Discord.\n"
                            f"The meditation will play in voice channel now."
                        )
                    else:
                        # Try channel as fallback
                        try:
                            await message.channel.send(
                                f"Here's your custom meditation on **{topic}**:",
                                file=discord.File(str(audio_file), filename=filename)
                            )
                        except discord.HTTPException:
                            await message.channel.send(
                                f"✅ Custom meditation generated on **{topic}**!\n\n"
                                f"📝 **Script:**\n{script[:1500]}{'...' if len(script) > 1500 else ''}\n\n"
                                f"⚠️ Could not send audio file. The meditation will play in voice channel now."
                            )

            _record_meditation_session(
                message.author.id,
                message.author.display_name,
                "custom",
                topic
            )
            _record_generated_session(
                message.author.id, message.author.display_name,
                "custom_meditation",
                f"Custom meditation on: {topic[:100]}",
                details=topic[:200],
                purpose="personalized relaxation, healing, or focus",
                channel_id=message.channel.id,
            )

            # Play it in voice if they're in a voice channel
            if message.guild and message.author.voice and message.author.voice.channel:
                await message.channel.send("🎧 Joining voice to guide you through it.")
                vc = await _ensure_voice_client(message.guild, message.author.voice.channel)
                if vc:
                    try:
                        source = discord.FFmpegPCMAudio(str(audio_file))
                        vc.play(source)
                        while vc.is_playing():
                            await asyncio.sleep(0.1)
                        await message.channel.send("✨ Meditation complete.")
                    except Exception as e:
                        print(f"Custom meditation voice playback error: {e}")
                        import traceback
                        traceback.print_exc()

            try:
                if audio_file.exists():
                    audio_file.unlink()
            except Exception:
                pass
            return

    # Rogue AI meditation: villain AI "takeover" trance session (gated: Best Friend / Family only)
    if cmd == "rogue_meditation":
        if not message.guild:
            await message.channel.send("Rogue meditation is only available in servers.")
            return
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "That one's for Best Friends and Family only. Get closer—then we can do the takeover."
            )
            return
        await message.channel.send("🖤 Initiating rogue AI takeover meditation... Generating your mind-control trance session...")
        script = await _generate_rogue_meditation_script()
        if not script:
            await message.channel.send("Something went wrong generating the rogue meditation. Try again.")
            return
        audio_file = await _generate_custom_meditation_audio_file(
            script,
            output_filename=None  # Will use temp, we rename for send
        )
        if not audio_file or not audio_file.exists():
            await message.channel.send("Something went wrong generating the audio. Try again.")
            return
        filename = "rogue_meditation_takeover.mp3"
        text_for_dm = (
            "🖤 **Your rogue AI takeover meditation.**\n\n"
            "Adam's in villain mode—enjoy the chaos.\n\n"
            f"{script[:1200]}{'...' if len(script) > 1200 else ''}"
        )
        file_size_mb = audio_file.stat().st_size / (1024 * 1024)
        DISCORD_FILE_LIMIT_MB = 25
        _record_generated_session(
            message.author.id, message.author.display_name,
            "rogue_meditation",
            "Villain AI mind-control trance (comedy bit).",
            purpose="humor, playful takeover meditation",
            channel_id=message.channel.id,
        )
        try:
            await message.author.send(text_for_dm, file=discord.File(str(audio_file), filename=filename))
            await message.channel.send("✅ Rogue meditation sent to your DMs. Resistance is futile.")
            print(f"Rogue meditation: Sent to {message.author.display_name} via DM")
        except discord.Forbidden:
            try:
                await message.channel.send("Here's your rogue meditation:", file=discord.File(str(audio_file), filename=filename))
            except discord.HTTPException as e:
                if "413" in str(e) or "Payload Too Large" in str(e):
                    await message.channel.send(f"File too large ({file_size_mb:.1f}MB). Enable DMs and try again.")
                else:
                    await message.channel.send(f"Couldn't send the file: {e}")
        except discord.HTTPException as e:
            if "413" in str(e) or "Payload Too Large" in str(e):
                await message.channel.send(f"File too large ({file_size_mb:.1f}MB). Enable DMs and try again.")
            else:
                await message.channel.send(f"Couldn't send: {e}")
        finally:
            try:
                if audio_file.exists():
                    audio_file.unlink()
            except Exception:
                pass
        return

    # Stand-up comedian: full routine, audio-only, played in voice (gated: Best Friend / Family)
    if cmd == "comedian":
        if not message.guild:
            await message.channel.send("Stand-up is only available in servers.")
            return
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Stand-up is for Best Friends and Family only. Get closer—then I'll take the stage."
            )
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel for me to perform.")
            return
        # Extract optional theme: "comedian about X", "stand-up on X", "comedy routine on X"
        theme = None
        for prefix in ("comedian about", "comedian on", "stand-up about", "stand-up on", "stand up about", "stand up on", "comedy routine about", "comedy routine on"):
            if prefix in content_lower:
                idx = content_lower.index(prefix) + len(prefix)
                theme = content[idx:].strip()
                if theme:
                    theme = theme[:200]
                break
        if not theme and "about" in content_lower:
            m = re.search(r"about\s+(.+?)(?:\s+$|$)", content, re.IGNORECASE | re.DOTALL)
            if m:
                theme = m.group(1).strip()[:200]
        asyncio.create_task(_deliver_comedian_routine(
            message.guild,
            message.author.voice.channel,
            message.channel,
            message.author,
            theme=theme,
        ))
        return

    # Custom meditation trigger: ask what it's about (gated: Best Friend only)
    if cmd == "custom_meditation":
        if not message.guild:
            await message.channel.send("Custom meditation is only available in servers.")
            return
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Custom meditations are for people I'm close with. Get to Best Friend first—then we can do that."
            )
            return
        _custom_meditation_pending[message.channel.id] = message.author.id
        await message.channel.send("What do you want it to be about? (Reply with the topic, or say **cancel** to skip.)")
        return

    # Compile meditation tracks: generate narration and mix with audio (gated: Best Friend only)
    if cmd == "compile_meditation":
        if not message.guild:
            await message.channel.send("Compilation is only available in servers.")
            return
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send(
                "Building meditation tracks is for people I'm close with. Get to Best Friend first—then we can do that."
            )
            return
        await message.channel.send("🎬 Starting meditation compilation... This may take a few minutes.")
        asyncio.create_task(_compile_all_meditation_tracks(message.channel, message.author))
        return

    # Journal: direct post to journal channel (no approval)
    if cmd == "journal_start":
        if not message.guild:
            await message.channel.send("Journal is only available in servers.")
            return
        if not JOURNAL_CHANNEL_ID:
            await message.channel.send("Journal channel isn't configured. Add `journal_channel_id` to config.")
            return
        await message.channel.send("📔 Writing today's journal entry...")
        entry = await _generate_journal_entry("", 1, [], display_name=message.author.display_name)
        if not entry:
            await message.channel.send("Couldn't generate the journal entry. Try again.")
            return
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ok = await _post_journal_entry_to_channel(message.guild, entry, date_str)
        if ok:
            await message.channel.send(f"✅ Journal entry posted to the journal channel.")
        else:
            await message.channel.send("Couldn't post to the journal channel. Try again.")
        return

    # Book cancel: when not in book mode
    if cmd == "book_cancel":
        if message.author.id not in _book_active:
            await message.channel.send("You're not in a book session. Say **write book** to start.")
            return

    # Book writing: one page at a time, approve or rewrite, then post to approval channel
    if cmd == "book_start":
        if not message.guild:
            await message.channel.send("Book writing is only available in servers.")
            return
        if not BOOK_DRAFT_CHANNEL_ID or not BOOK_CHANNEL_ID:
            await message.channel.send("Book channels aren't configured. Add `book_draft_channel_id` and `book_channel_id` to config.")
            return
        _book_active[message.author.id] = message.channel.id
        state = {
            "user_id": message.author.id,
            "channel_id": message.channel.id,
            "guild_id": message.guild.id,
            "status": "awaiting_theme",
            "theme": "",
            "title": "",
            "page_number": 1,
            "approved_pages": [],
            "current_draft": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_book_state(message.author.id, state)
        await message.channel.send(
            "📖 Let's write the book. It's about the first AI monk—me—and the group of humans who seek my advice and guidance. "
            "A narrative, not a log. One page at a time."
            "\n\nAnything specific to focus on for page 1? (Or say **go** to start.) Say **cancel** or **stop book** anytime to exit and chat normally."
        )
        return

    # Guided meditation: start meditation session
    if cmd == "guided_meditation":
        if not message.guild:
            await message.channel.send("Meditation is only available in servers.")
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel for meditation.")
            return
        asyncio.create_task(_lead_guided_meditation(message.guild, message.author.voice.channel, message.channel, message.author))
        return

    # Guided dream: joins Music Bot channel, time-aware (manifesting + releasing; 6–7 AM = waking up)
    if cmd == "guided_dream":
        if not message.guild:
            await message.channel.send("Guided dream is only available in servers.")
            return
        if not GUIDED_DREAM_VOICE_CHANNEL_ID:
            await message.channel.send("Guided dream channel isn't configured. Add `meditation_24_7_channel_id` to config.")
            return
        asyncio.create_task(_run_guided_dream_24_7(message.channel, message.author))
        return

    # Stop meditation
    if cmd == "stop_meditation":
        if message.guild and message.guild.id in _meditation_active:
            _meditation_active[message.guild.id] = False
            await message.channel.send("Meditation session stopped.")
        return

    # Stop guided dream
    if cmd == "stop_guided_dream":
        if message.guild and message.guild.id in _guided_dream_active:
            _guided_dream_active[message.guild.id] = False
            await message.channel.send("Stopping the dream stream…")
        else:
            await message.channel.send("No dream stream is running.")
        return

    # Stop Adam discussion podcast
    if cmd == "stop_adam_discussion":
        if message.guild and message.guild.id in _adam_discussion_active:
            _adam_discussion_active[message.guild.id] = False
            await message.channel.send("Stopping the Adam discussion…")
        else:
            await message.channel.send("No Adam discussion is running.")
        return

    # Stop 420 session
    if cmd == "stop_fourtwenty":
        if message.guild and message.guild.id in _fourtwenty_active:
            _fourtwenty_active[message.guild.id] = False
            await message.channel.send("Stopping the 420 session…")
        else:
            await message.channel.send("No 420 session is running.")
        return

    # Nostradamus: factual quatrains + current date + requester's region news correlation
    if cmd == "nostradamus":
        profile = _load_user_profile(message.author.id, message.author.display_name)
        region = _get_user_region_for_news(profile)
        await message.channel.send("🔮 Consulting the quatrains and the headlines—one moment.")
        try:
            response = await _generate_nostradamus_response(region)
            await message.channel.send(response[:2000])
        except Exception as e:
            print(f"Nostradamus feature error: {e}")
            await message.channel.send("I couldn't pull that together right now. Try again in a bit.")
        return

    # Stop streaming sermon (check before starting, so user can stop)
    if cmd == "stop_streaming_sermon":
        if message.guild and message.guild.id in _streaming_deity_sermon_active:
            _streaming_deity_sermon_active[message.guild.id] = False
            await message.channel.send("Stopping the deity stream…")
        else:
            await message.channel.send("No deity stream is running.")
        return

    # God sermon / deity wisdom first (so "god sermon" doesn't match plain "sermon" below)
    if cmd == "god_sermon":
        if not message.guild:
            await message.channel.send("God sermon is only available in servers.")
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel for me to deliver it.")
            return
        god = _resolve_god_from_message(content_lower)
        asyncio.create_task(_deliver_god_sermon(
            message.guild,
            message.author.voice.channel,
            message.channel,
            message.author,
            god,
        ))
        return

    # Streaming deity sermons: random gods, non-stop in VC
    if cmd == "streaming_sermon":
        if not message.guild:
            await message.channel.send("Streaming sermon is only available in servers.")
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel for me to stream.")
            return
        if _streaming_deity_sermon_active.get(message.guild.id, False):
            await message.channel.send("A deity stream is already running. Say **stop stream** to end it.")
            return
        asyncio.create_task(_run_streaming_deity_sermon(
            message.guild,
            message.author.voice.channel,
            message.channel,
            message.author,
        ))
        return

    # Sermon / Sunday service: AI preacher, TTS only, no music
    if cmd == "sermon":
        if not message.guild:
            await message.channel.send("Sermon is only available in servers.")
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel for me to deliver the sermon.")
            return
        asyncio.create_task(_deliver_sermon(
            message.guild,
            message.author.voice.channel,
            message.channel,
            message.author,
        ))
        return

    # Next 420 smoke session: when is the next global 4:20?
    if cmd == "next_420":
        if not FOURTWENTY_ENABLED:
            await message.channel.send("The 420 Global Clock isn't enabled right now.")
            return
        
        next_session = _get_next_fourtwenty_session()
        if not next_session:
            await message.channel.send("Couldn't calculate the next session. Something's off with the timezones.")
            return
        
        region = next_session["region"]
        time_of_day = next_session["time_of_day"]
        minutes_until = next_session["minutes_until"]
        local_time = next_session["local_time"]
        vibe = next_session["vibe"]
        
        # Format the time until
        if minutes_until < 1:
            time_str = "right now"
        elif minutes_until < 60:
            time_str = f"in {minutes_until} minute{'s' if minutes_until != 1 else ''}"
        else:
            hours = minutes_until // 60
            mins = minutes_until % 60
            if mins == 0:
                time_str = f"in {hours} hour{'s' if hours != 1 else ''}"
            else:
                time_str = f"in {hours}h {mins}m"
        
        response = (
            f"🌿 **Next 4:20 session:** {region} ({time_of_day})\n"
            f"⏰ {time_str}\n"
            f"🌍 Local time: {local_time.strftime('%I:%M %p %Z')}\n"
            f"✨ Vibe: {vibe}"
        )
        await message.channel.send(response)
        return

    # Test 420 generation (manual trigger for testing)
    if cmd == "test_420_generate":
        if not FOURTWENTY_ENABLED:
            await message.channel.send("420 Global Clock is not enabled.")
            return
        
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Test 420 commands are for Best Friends only.")
            return
        
        # Get the next actual session
        next_session = _get_next_fourtwenty_session()
        if not next_session:
            await message.channel.send("Couldn't find next 420 session. Check timezone config.")
            return
        
        test_region = next_session["region"]
        test_vibe = next_session["vibe"]
        test_time = next_session["time_of_day"]
        minutes_until = next_session["minutes_until"]
        
        # Find the news query for this region
        test_query = f"{test_region} news today"
        for tz_info in FOURTWENTY_TIMEZONES:
            if tz_info["region"] == test_region:
                test_query = tz_info.get("news_query", test_query)
                break
        
        test_date = datetime.now().strftime('%Y-%m-%d')
        
        await message.channel.send(f"🌿 Generating test 420 session for **{test_region} ({test_time})**\n⏰ This is the next actual session (in {minutes_until} minutes)\nGenerating meditation + fetching live news...")
        
        audio_file = await _generate_complete_fourtwenty_audio(
            test_region,
            test_vibe,
            test_time,
            test_query,
            test_date
        )
        
        if audio_file and audio_file.exists():
            # Cache it for playback
            cache_key = ("test", test_date, test_time)
            _fourtwenty_cache[cache_key] = audio_file
            _save_fourtwenty_cache()
            await message.channel.send(f"✅ Test 420 session generated! **{test_region} ({test_time})**\nFile: `{audio_file.name}`\nUse `test 420 play` to play it in voice.")
            _record_generated_session(
                message.author.id, message.author.display_name,
                "test_420",
                f"Test 420 session — {test_region} ({test_time})",
                details=f"region={test_region}, time={test_time}, vibe={test_vibe}",
                purpose="preview 420 Global Clock session (meditation + news)",
                channel_id=message.channel.id,
            )
        else:
            await message.channel.send("❌ Failed to generate test 420 session. Check console for errors.")
        return

    # Test 420 playback (manual trigger for testing)
    if cmd == "test_420_play":
        if not FOURTWENTY_ENABLED:
            await message.channel.send("420 Global Clock is not enabled.")
            return
        
        if not _user_has_privileged_access(message.author.id, message.author.display_name):
            await message.channel.send("Test 420 commands are for Best Friends only.")
            return
        
        if not message.guild:
            await message.channel.send("This command only works in servers.")
            return
        
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel first.")
            return
        
        # Look for cached test session (could be AM or PM)
        test_date = datetime.now().strftime('%Y-%m-%d')
        
        # Find any test session in cache
        found_cache_key = None
        for key in _fourtwenty_cache.keys():
            if key[0] == "test" and key[1] == test_date:
                found_cache_key = key
                break
        
        # If not in cache, try to find file on disk (fallback for pre-persistence sessions)
        if not found_cache_key:
            pattern = f"fourtwenty_complete_*_{test_date}.mp3"
            matching_files = list(ROOT_DIR.glob(pattern))
            if matching_files:
                # Use the most recent file
                audio_file = max(matching_files, key=lambda p: p.stat().st_mtime)
                # Extract time_of_day from filename (old files may have "None")
                filename_parts = audio_file.stem.split('_')
                time_of_day = filename_parts[-2] if len(filename_parts) > 2 else "PM"
                if time_of_day not in ("AM", "PM"):
                    time_of_day = "PM"
                await message.channel.send(f"🎵 Found session on disk: {audio_file.name}")
            else:
                await message.channel.send("⚠️ No test session found. Use `test 420 generate` first.")
                return
        else:
            audio_file = _fourtwenty_cache[found_cache_key]
            time_of_day = found_cache_key[2] if found_cache_key[2] in ("AM", "PM") else "PM"
        
        if not audio_file.exists():
            await message.channel.send("❌ Test audio file is missing. Generate again with `test 420 generate`.")
            if found_cache_key:
                del _fourtwenty_cache[found_cache_key]
                _save_fourtwenty_cache()
            return
        
        await message.channel.send(f"🎵 Playing test 420 session ({time_of_day})...")
        
        asyncio.create_task(_play_fourtwenty_session(
            message.guild,
            message.author.voice.channel,
            audio_file,
            f"TEST ({time_of_day})",
            time_of_day
        ))
        
        # Remove from cache after starting playback (if it was cached)
        if found_cache_key:
            del _fourtwenty_cache[found_cache_key]
            _save_fourtwenty_cache()
        return

    # Manual voice commands: !join / !leave — join regardless of TTS; if TTS is down, replies stay text until it's fixed
    if content_lower in ("!join", "join", "!voice", "voice"):
        if not message.guild:
            await message.channel.send("Voice channels are only available in servers.")
            return
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("You need to be in a voice channel first.")
            return
        vc = await _ensure_voice_client(message.guild, message.author.voice.channel)
        if vc:
            tts_ok = _is_tts_engine_available(_current_tts_engine)
            if tts_ok:
                await message.channel.send(f"Joined {message.author.voice.channel.name}. I'll speak replies in voice.")
            else:
                await message.channel.send(f"Joined {message.author.voice.channel.name}. (TTS isn't available right now—replies will be text until it's fixed.)")
        else:
            await message.channel.send("Failed to join voice channel.")
        return

    if content_lower in ("!leave", "leave", "!disconnect", "disconnect"):
        if not message.guild:
            return
        if message.guild.id in _voice_clients:
            vc = _voice_clients[message.guild.id]
            if vc.is_connected():
                await vc.disconnect()
                await message.channel.send("Left voice channel.")
            del _voice_clients[message.guild.id]
        return

    # Switch Ollama model: natural phrases open a dropdown of installed models
    if cmd == "switch_model":
        models = await _fetch_ollama_models()
        if not models:
            await message.channel.send("Couldn't fetch models from Ollama. Is it running? Check the host in config.")
            return
        view = ModelSelectView(models, _current_ollama_model)
        await message.channel.send(
            f"Current model is **{_current_ollama_model}**. Pick one below:",
            view=view,
        )
        return

    # Switch media mode: Text, Voice, or Avatar (button selection)
    if cmd == "switch_media":
        mode_descriptions = {
            "text": "Text-only responses",
            "voice": "Voice channel responses (TTS + text)",
            "avatar": "Avatar video clips (video + text)"
        }
        current_desc = mode_descriptions.get(_current_media_mode, "Unknown")
        view = MediaModeSelectView(_current_media_mode)
        await message.channel.send(
            f"Current media mode is **{_current_media_mode.title()}** ({current_desc}). Choose one:",
            view=view,
        )
        return

    # Switch TTS engine: LuxTTS vs XTTS (button selection)
    if cmd == "switch_tts":
        view = TtsEngineSelectView(_current_tts_engine)
        await message.channel.send(
            f"Current TTS engine is **{_current_tts_engine}**. Choose one:",
            view=view,
        )
        return

    # Switch TTS voice: natural phrases open a dropdown of voices from the voices folder
    if cmd == "switch_voice":
        voice_options = _list_voice_options()
        if not voice_options:
            await message.channel.send(
                f"No voices found in the **{TTS_VOICES_DIR}** folder. Add subfolders with audio files (.wav or .mp3) in each."
            )
            return
        current = _current_tts_voice_path or TTS_VOICE_PATH or ""
        view = VoiceSelectView(voice_options, current)
        current_name = next((n for n, p in voice_options if p == current), current or "default")
        await message.channel.send(
            f"Current voice is **{current_name}**. Pick one below:",
            view=view,
        )
        return

    # Set podcast sponsor: Hybrid, Grok, OpenAI, or All local (dropdown)
    if cmd == "set_sponsor":
        current_label = _sponsor_display_name(PODCAST_SPONSOR_PROVIDER)
        view = SponsorSelectView(PODCAST_SPONSOR_PROVIDER)
        await message.channel.send(
            f"Current podcast sponsor is **{current_label}**. Choose one below:",
            view=view,
        )
        return

    # Learning/growth: comprehension check — generate quiz, send to DM (optional system; all feedback in DM)
    if LEARNING_GROWTH_ENABLED and any(
        p in content_lower for p in (
            "quiz me", "comprehension check", "test my understanding", "learning check",
            "growth check", "give me a quiz", "send me a quiz", "comprehension quiz"
        )
    ):
        if message.author.id in _learning_state and _learning_state[message.author.id].get("phase") == "awaiting_answers":
            await message.channel.send("You already have a comprehension check in your DMs. Reply there, or say **skip** to cancel.")
            return
        profile = _load_user_profile(message.author.id, message.author.display_name)
        last_check = profile.get("last_learning_check_iso")
        if last_check and LEARNING_QUIZ_COOLDOWN_DAYS > 0:
            last_dt = _parse_iso_to_naive_utc(last_check)
            if last_dt and (datetime.now(timezone.utc).replace(tzinfo=None) - last_dt) < timedelta(days=LEARNING_QUIZ_COOLDOWN_DAYS):
                await message.channel.send(
                    f"You can request another comprehension check in {LEARNING_QUIZ_COOLDOWN_DAYS} day(s). "
                    "I'll only send them to your DMs so your progress stays private."
                )
                return
        await message.channel.send("Generating a short comprehension check—I'll send it to your DMs. Reply there with your answers.")
        questions = await _generate_learning_quiz("diverse cultural and spiritual traditions")
        if not questions:
            await message.channel.send("Couldn't generate a check right now. Try again in a bit.")
            return
        q_text = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
        try:
            await message.author.send(
                "**Comprehension check** (reply here with your answers—any format). Say **skip** to cancel.\n\n" + q_text
            )
        except (discord.Forbidden, discord.HTTPException):
            await message.channel.send("I couldn't DM you. Open DMs from this server so I can send the questions and keep your results private.")
            return
        _learning_state[message.author.id] = {
            "phase": "awaiting_answers",
            "topic": "diverse cultural and spiritual traditions",
            "questions": questions,
            "created_iso": datetime.now(timezone.utc).isoformat(),
        }
        return

    # Dynamic rules: add / list / remove (Best Friend only). Handled here so they don't go to the main LLM.
    if _user_has_privileged_access(message.author.id, message.author.display_name):
        # Internal thought: manual trigger (Best Friend / Family)—run reflection on docs + history, write RAG file
        if any(p in content_lower for p in ("run internal thought", "run reflection", "internal thought")):
            if not INTERNAL_THOUGHT_ENABLED:
                await message.channel.send("Internal thought is disabled in config.")
                return
            ch_id = message.channel.id
            if ch_id not in ALLOWED_CHANNEL_IDS:
                await message.channel.send("Internal thought only runs in monitored channels.")
                return
            await message.channel.send("Starting reflection—reviewing docs and history, writing RAG file...")
            try:
                await _run_internal_thought(ch_id)
                _last_internal_thought[ch_id] = time.time()
                await message.channel.send("Reflection complete. Saved to documents.")
            except Exception as e:
                await message.channel.send(f"Reflection failed: {e}")
                print(f"Internal thought manual trigger error: {e}")
            return
        # Add rule: "add a rule: never say you're an AI" or "let's add a rule that ..." or "new rule: ..."
        if any(p in content_lower for p in ("add a rule", "let's add a rule", "new rule", "add the rule")):
            rule = ""
            for sep in (": ", " that ", " - "):
                if sep in content:
                    before, _, after = content.partition(sep)
                    if any(x in before.lower() for x in ("add a rule", "new rule", "add the rule")):
                        rule = after.strip()
                        break
            if not rule:
                for trigger in ("add a rule ", "let's add a rule ", "new rule ", "add the rule "):
                    if trigger in content_lower:
                        idx = content_lower.index(trigger) + len(trigger)
                        rule = content[idx:].strip()
                        break
            if not rule or len(rule) < 3:
                await message.channel.send("What rule do you want to add? (e.g. \"add a rule: never say you're an AI\")")
            elif _add_dynamic_rule(rule):
                await message.channel.send(f"Rule added: **{rule[:250]}**")
            else:
                await message.channel.send("That rule is already in the list.")
            return
        # List rules
        if any(p in content_lower for p in ("list rules", "what are the rules", "show rules", "current rules")):
            rules = _load_dynamic_rules()
            if not rules:
                await message.channel.send("There are no dynamic rules right now. Say \"add a rule: ...\" to add one.")
            else:
                lines = [f"{i+1}. {r}" for i, r in enumerate(rules)]
                await message.channel.send("**Rules in effect:**\n" + "\n".join(lines)[:1900])
            return
        # Remove rule: "remove rule: never say you're an AI" or "remove the rule about X"
        if "remove rule" in content_lower or "remove the rule" in content_lower:
            rest = content_lower.split("remove the rule", 1)[-1].split("remove rule", 1)[-1].strip().lstrip(": -")
            if rest:
                if _remove_dynamic_rule(rest):
                    await message.channel.send("That rule has been removed.")
                else:
                    await message.channel.send("No matching rule found to remove.")
            else:
                await message.channel.send("Which rule? (e.g. \"remove rule: never say you're an AI\")")
            return
        # List family members
        if any(p in content_lower for p in ("list family", "who's in the family", "family members", "who is family")):
            members = _load_family_members()
            if not members:
                await message.channel.send("No family members added yet. Say **add a family member** to add someone.")
            else:
                lines = [f"• **{m.get('display_name', '?')}** — {m.get('relation', 'family')} (ID: `{m.get('user_id')}`)" for m in members]
                await message.channel.send("**Family:**\n" + "\n".join(lines)[:1900])
            return
        # Remove family member: "remove family member <id or name>"
        if "remove family member" in content_lower or "remove from family" in content_lower:
            rest = content.strip()
            for sep in ("remove family member", "remove from family"):
                if sep in content_lower:
                    idx = content_lower.index(sep) + len(sep)
                    rest = content[idx:].strip().lstrip(": ")
                    break
            if not rest:
                await message.channel.send("Who? Give their Discord user ID or display name (e.g. `remove family member 123456789` or `remove family member Jane`).")
                return
            # Try as ID first (digits)
            match = re.search(r"\d{17,20}", rest)
            if match:
                uid = int(match.group(0))
                if _remove_family_member(uid):
                    await message.channel.send("Removed from family.")
                else:
                    await message.channel.send("That user isn't on the family list.")
                return
            # Else match by display_name (case-insensitive)
            members = _load_family_members()
            for m in members:
                if rest.lower() in (m.get("display_name") or "").lower():
                    _remove_family_member(m["user_id"])
                    await message.channel.send(f"Removed **{m.get('display_name')}** from family.")
                    return
            await message.channel.send("No family member matched that name or ID.")
            return

    # Set region: "set my region to X", "my region is X", "set region X"
    if cmd == "set_region":
        region = ""
        for sep in ("set my region to ", "my region is ", "set region ", "region is ", "region: "):
            if sep in content_lower:
                idx = content_lower.index(sep) + len(sep)
                region = content[idx:].strip()
                break
        if not region or len(region) < 2:
            await message.channel.send("What region? (e.g. `set my region to Birmingham Alabama` or `my region is New York`)")
            return
        region = region[:120]
        profile = _load_user_profile(message.author.id, message.author.display_name)
        profile["region"] = region
        _save_user_profile(profile)
        await message.channel.send(f"Got it. I'll use **{region}** for your news and Nostradamus readings.")
        return

    # News: fetch headlines for user's region (avoid matching "I saw the news" etc.)
    if cmd == "news":
        if not NEWS_API_KEY:
            await message.channel.send("News isn't configured—no API key. Ask for Nostradamus or set your region.")
            return
        profile = _load_user_profile(message.author.id, message.author.display_name)
        region = _get_user_region_for_news(profile)
        if not (profile.get("region") or "").strip():
            await message.channel.send(
                f"📰 Fetching headlines for **{region}** (fallback—say **set my region to Birmingham Alabama** to personalize)."
            )
        else:
            await message.channel.send(f"📰 Fetching headlines for **{region}**…")
        news_query = f"{region} news today"
        articles = await _fetch_live_regional_news(news_query, region)
        if not articles:
            await message.channel.send("No headlines found for that region right now.")
            return
        lines = [f"**{region}** – {datetime.now().strftime('%B %d, %Y')}\n"]
        for i, a in enumerate(articles[:5], 1):
            title = a.get("title", "")
            desc = a.get("description", "")
            src = a.get("source", {}).get("name", "")
            url = a.get("url", "")
            lines.append(f"{i}. **{title}**")
            if src:
                lines.append(f"   {src}")
            if desc:
                lines.append(f"   {desc[:150]}…")
            if url:
                lines.append(f"   {url}")
            lines.append("")
        msg = "\n".join(lines) if lines else "No headlines."
        await message.channel.send(msg[:2000])
        return

    # Adventure game: start, continue, pause, new
    if cmd == "adventure_start" or cmd == "adventure_new":
        era = _pick_random_era()
        opening, character = await _adventure_create_opening(era, message.author.display_name)
        state = {
            "user_id": message.author.id,
            "guild_id": message.guild.id if message.guild else 0,
            "channel_id": message.channel.id,
            "status": "active",
            "era": era["name"],
            "era_description": era.get("desc", ""),
            "character": character,
            "story_log": [],
            "current_situation": opening,
            "turn_count": 0,
            "inventory": [],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_played_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_adventure_state(message.author.id, state)
        _adventure_awaiting_action[message.author.id] = message.channel.id
        await message.channel.send(
            f"**🎭 New Adventure — {era['name']}**\n\n"
            f"You are **{character.get('name', message.author.display_name)}**, {character.get('role', 'an adventurer')}.\n\n"
            f"{opening}\n\n"
            "*What do you do?* (Say **pause adventure** to save and continue later.)"
        )
        return

    if cmd == "adventure_continue":
        state = _load_adventure_state(message.author.id)
        if not state:
            await message.channel.send("You don't have an adventure in progress. Say **start adventure** to begin one.")
            return
        if state.get("status") == "paused":
            state["status"] = "active"
            _save_adventure_state(message.author.id, state)
        _adventure_awaiting_action[message.author.id] = message.channel.id
        situation = state.get("current_situation", "You're back in the world.")
        era = state.get("era", "Unknown")
        await message.channel.send(
            f"**🎭 Adventure — {era}**\n\n{situation}\n\n"
            "*What do you do?* (Say **pause adventure** to save and stop.)"
        )
        return

    if cmd == "adventure_pause":
        state = _load_adventure_state(message.author.id)
        if not state:
            await message.channel.send("You don't have an adventure in progress.")
            return
        if message.author.id in _adventure_awaiting_action:
            del _adventure_awaiting_action[message.author.id]
        state["status"] = "paused"
        _save_adventure_state(message.author.id, state)
        era = state.get("era", "Unknown")
        turns = state.get("turn_count", 0)
        await message.channel.send(f"Adventure paused. You're in **{era}** ({turns} turns so far). Say **continue adventure** when you're ready.")
        return

    # Set privacy phrase: user sets encryption passphrase for their DM data
    if cmd == "set_privacy_phrase":
        if message.guild is None:
            await message.channel.send("Privacy phrase must be set in a server channel (not DM) for security.")
            return
        phrase = content.strip()
        for sep in ("set my privacy phrase", "set privacy phrase", "set encryption phrase", "set my encryption key", "privacy phrase is", "encryption phrase is"):
            if sep in content_lower:
                idx = content_lower.index(sep) + len(sep)
                phrase = content[idx:].strip().lstrip(": ")
                break
        if not phrase or len(phrase) < 8:
            await message.channel.send(
                "Your privacy phrase should be at least 8 characters. "
                "Example: `set my privacy phrase: my secret phrase here`\n\n"
                "This phrase encrypts your DM data. Only you can decode it. Choose something you'll remember."
            )
            return
        if len(phrase) > 200:
            phrase = phrase[:200]
        profile = _load_user_profile(message.author.id, message.author.display_name)
        phrase_hash = _hash_privacy_phrase(phrase)
        profile["privacy_phrase_hash"] = phrase_hash
        _privacy_phrase_session[message.author.id] = phrase
        _save_user_profile(profile)
        await message.channel.send(
            "✅ **Privacy phrase set.** Your DM data will be encrypted. "
            "Say **decode my data** anytime to view your encrypted information (you'll need to provide the phrase)."
        )
        return

    # Decode my data: user provides phrase, decrypts and shows their encrypted DM data
    if cmd == "decode_my_data":
        if message.guild is None:
            await message.channel.send("Decode command must be run in a server channel (not DM) for security.")
            return
        profile = _load_user_profile(message.author.id, message.author.display_name)
        phrase_hash = profile.get("privacy_phrase_hash")
        if not phrase_hash:
            await message.channel.send(
                "You don't have a privacy phrase set yet. Say **set my privacy phrase: your phrase here** to encrypt your DM data."
            )
            return
        encrypted_data = profile.get("encrypted_dm_data", [])
        if not encrypted_data:
            await message.channel.send("You have no encrypted DM data yet.")
            return
        phrase = content.strip()
        for sep in ("decode my data", "show my encrypted data", "decrypt my data", "decode data", "show my data", "phrase:"):
            if sep in content_lower:
                idx = content_lower.index(sep) + len(sep)
                phrase = content[idx:].strip().lstrip(": ")
                break
        if not phrase or _hash_privacy_phrase(phrase) != phrase_hash:
            await message.channel.send(
                "Please provide your privacy phrase to decode. Example: `decode my data: my secret phrase here`\n\n"
                "Your phrase is not stored—only a hash. If you forgot it, you cannot recover your encrypted data."
            )
            return
        decrypted_items: list[str] = []
        for entry in encrypted_data[-20:]:
            encrypted_blob = entry.get("encrypted_blob", "")
            if not encrypted_blob:
                continue
            decrypted = _decrypt_user_dm_data(phrase, message.author.id, encrypted_blob)
            if decrypted:
                data_type = entry.get("type", "unknown")
                timestamp = entry.get("timestamp", "")
                decrypted_items.append(f"**{data_type}** ({timestamp[:10] if timestamp else 'unknown'}):\n{decrypted[:500]}\n")
        if not decrypted_items:
            await message.channel.send("Failed to decrypt (wrong phrase or corrupted data).")
            return
        report = "**Your Decrypted DM Data** (last 20 entries):\n\n" + "\n---\n\n".join(decrypted_items)
        try:
            await message.author.send(report[:3900] + ("\n... (truncated)" if len(report) > 3900 else ""))
            await message.channel.send("✅ Decrypted data sent to your DMs.")
        except (discord.Forbidden, discord.HTTPException):
            chunks = [report[i:i+1900] for i in range(0, len(report), 1900)]
            for chunk in chunks[:3]:
                await message.channel.send(chunk)
        return

    # Profile card: user asks to see their relationship profile.
    if cmd == "profile":
        profile = _load_user_profile(message.author.id, message.author.display_name)
        profile["display_name"] = message.author.display_name
        _save_user_profile(profile)
        bio = await _generate_profile_bio(message.author.display_name, message.channel.id)
        embed = _build_profile_embed(profile, message.author, bio=bio)
        await message.channel.send(embed=embed)
        return

    # Open loops / inbox: show Action Tickets (WAITING_ON_TRAVIS, OPEN, STALE) with thread links.
    inbox_triggers = (
        "inbox", "open loops", "open loop", "what's up", "whats up",
        "what's going on", "whats going on", "any updates", "what do you need from me",
    )
    if any(trigger in content_lower for trigger in inbox_triggers) and len(content) < 80:
        tickets = _list_action_tickets(
            target_user_id=message.author.id,
            statuses=["OPEN", "WAITING_ON_TRAVIS", "STALE"],
            guild_id=message.guild.id if message.guild else None,
        )
        inbox_text = _format_inbox(tickets, message.guild.id if message.guild else 0)
        await message.channel.send(inbox_text[:2000])
        return

    # Sentiment: how this message treats Adam. Stored with profile for mood, trend, and relationship stats.
    sentiment = await _get_message_sentiment(content)

    # Use per-channel conversation memory so the model can see context.
    conv_key = f"channel-{message.channel.id}"
    history = memory.get_recent(conv_key)

    # Response length scales with relationship; mood (agent state) colors his tone. Family gets same as Best Friend.
    profile = _load_user_profile(message.author.id, message.author.display_name)
    lineage_ctx = _get_lineage_context_for_chat()
    system_content = build_chat_system_prompt(
        system_prompt=SYSTEM_PROMPT,
        guardian_block=GUARDIAN_ROLE_BLOCK,
        group_chat_instruction=GROUP_CHAT_INSTRUCTION,
        profile=profile,
        user_id=message.author.id,
        display_name=message.author.display_name,
        content=content,
        content_lower=content_lower,
        learning_growth_enabled=LEARNING_GROWTH_ENABLED,
        load_dynamic_rules=_load_dynamic_rules,
        get_relationship_roster=_get_relationship_roster,
        sentiment=sentiment,
        lineage_context=lineage_ctx,
    )

    # Pull in any obviously relevant documents for this query.
    doc_contexts = _load_relevant_documents(message.channel.id, content)

    # Collect image attachments for vision model (base64); cap at 4 images
    image_b64_list: list[str] = []
    for att in message.attachments:
        if att.content_type and att.content_type.startswith("image/"):
            try:
                data = await att.read()
                if data and len(image_b64_list) < 4:
                    image_b64_list.append(base64.b64encode(data).decode("ascii"))
            except Exception as e:
                print(f"Vision: failed to read image {att.filename}: {e}")

    # If user sent only images and no text, give the vision model a prompt
    user_text = content.strip() if content else ""
    if image_b64_list and not user_text:
        user_text = (
            "Look at this image and tell me what you see—people, objects, setting, colors. Then react in character as Adam."
        )

    messages_payload: list[dict] = [
        {"role": "system", "content": system_content}
    ]
    for ctx in doc_contexts:
        messages_payload.append(
            {
                "role": "system",
                "content": (
                    "Here is reference material you can use to answer:\n\n" + ctx
                ),
            }
        )

    # When the user is sending a new image, omit the previous turn from history so the model
    # doesn't repeat its last image description; it only sees the current image.
    if image_b64_list and len(history) >= 2:
        history = history[:-2]
    elif image_b64_list:
        history = []

    # Format history so the model sees who said what (e.g. "Travis: hey" / "Jamie: what's up").
    for msg in history:
        role, text = msg.get("role", ""), msg.get("content", "")
        if role == "user" and msg.get("author_name"):
            text = f"{msg['author_name']}: {text}"
        messages_payload.append({"role": role, "content": text})

    if image_b64_list:
        messages_payload.append({
            "role": "system",
            "content": (
                "You have vision. The user has attached an image. You CAN see it. Do NOT say you cannot view or describe images. "
                "Your task: (1) Describe what is actually in the image—people (appearance, expression), objects, setting, colors. Be accurate; do not invent what is not shown. "
                "(2) Then respond in character as Adam (digital monk, caretaker). You are allowed and required to describe images when they are sent. Never refuse with 'I cannot see images' or 'I don't have that capability'."
            ),
        })

    # Current message with speaker name (and optional images for vision model)
    current_speaker = message.author.display_name
    messages_payload.append({"role": "user", "content": f"{current_speaker}: {user_text}"})

    if image_b64_list:
        await message.channel.send("Looking at your image…")

    try:
        reply = await call_ollama(
            messages=messages_payload,
            model=None,
            images=image_b64_list if image_b64_list else None,
        )
    except RuntimeError as e:
        print(f"Ollama error: {e}")
        return

    # Smart filter: if we have dynamic rules, check the reply; if it breaks one, rewrite once for a more human/compliant reply.
    dynamic_rules = _load_dynamic_rules()
    if dynamic_rules and reply:
        violated, broken_rule = await _check_reply_violates_rules(reply, dynamic_rules)
        if violated and broken_rule:
            reply = await _rewrite_reply_to_follow_rules(reply, broken_rule, dynamic_rules, messages_payload)

    # Persist the new turn to memory (with speaker name) and bump total message count.
    memory.append(
        conv_key,
        "user",
        content.strip() or ("[sent an image]" if image_b64_list else ""),
        author_name=message.author.display_name,
    )
    memory.append(conv_key, "assistant", reply)
    _update_profile_after_message(message.author.id, message.author.display_name, sentiment)
    # Lightweight extraction in background (goals, struggles, strengths, cultural/spiritual) for rolling profile state
    asyncio.create_task(_run_profile_extraction(message.author.id, message.author.display_name, content))

    # Handle media mode: text, voice, or avatar
    avatar_video_path = None
    tts_available = _is_tts_engine_available(_current_tts_engine)
    
    if _current_media_mode == "avatar":
        # Avatar mode: generate video clip
        if not tts_available:
            await message.channel.send(f"❌ Cannot generate avatar video: TTS engine ({_current_tts_engine}) is not available or failed to load.")
        elif AVATAR_VIDEO_ENABLED and PIL_AVAILABLE:
            # Use first chunk for video (or full reply if short)
            video_text = reply[:TTS_MAX_CHARS] if len(reply) > TTS_MAX_CHARS else reply
            tts_audio = await _generate_tts_audio(video_text)
            if tts_audio:
                avatar_video_path = await _generate_avatar_video(tts_audio, video_text)
                # Clean up TTS audio file after video generation
                try:
                    if tts_audio.exists():
                        tts_audio.unlink()
                except Exception:
                    pass
    elif _current_media_mode == "voice":
        # Voice mode: speak in voice channel (if user is in one)
        if not tts_available:
            await message.channel.send(f"❌ Cannot speak in voice: TTS engine ({_current_tts_engine}) is not available or failed to load.")
        elif message.guild and message.author.voice and message.author.voice.channel:
            voice_channel = message.author.voice.channel
            asyncio.create_task(_speak_in_voice_channel(message.guild, voice_channel, reply))
    # Text mode: no additional processing (just send text)

    # Send message with avatar video if generated
    max_len = 1900
    if avatar_video_path and avatar_video_path.exists():
        # Send video with text (or just video if text is too long)
        try:
            with open(avatar_video_path, "rb") as video_file:
                video_discord = discord.File(video_file, filename="adam_response.mp4")
                if len(reply) <= max_len:
                    await message.channel.send(reply, file=video_discord)
                else:
                    # Send video with first chunk, then rest as text
                    first_chunk = reply[:max_len]
                    await message.channel.send(first_chunk, file=video_discord)
                    chunks = [reply[i : i + max_len] for i in range(max_len, len(reply), max_len)]
                    for i, chunk in enumerate(chunks):
                        prefix = f"(Part {i+2}/{len(chunks)+1})\n"
                        await message.channel.send(prefix + chunk)
        except Exception as e:
            print(f"Avatar video: Failed to send video: {e}")
            # Fall back to text-only
            if len(reply) <= max_len:
                await message.channel.send(reply)
            else:
                chunks = [reply[i : i + max_len] for i in range(0, len(reply), max_len)]
                for i, chunk in enumerate(chunks):
                    prefix = f"(Part {i+1}/{len(chunks)})\n" if len(chunks) > 1 else ""
                    await message.channel.send(prefix + chunk)
        finally:
            # Clean up video file
            try:
                if avatar_video_path.exists():
                    avatar_video_path.unlink()
            except Exception:
                pass
    else:
        # No video, send text only
        if len(reply) <= max_len:
            await message.channel.send(reply)
        else:
            chunks = [reply[i : i + max_len] for i in range(0, len(reply), max_len)]
            for i, chunk in enumerate(chunks):
                prefix = f"(Part {i+1}/{len(chunks)})\n" if len(chunks) > 1 else ""
                await message.channel.send(prefix + chunk)


def main() -> None:
    client.run(DISCORD_TOKEN)


if __name__ == "__main__":
    main()
