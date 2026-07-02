# Adam GURU — Digital Monk & Sanctuary

**Adam** is an advanced Discord bot built on Ollama/LLM technology. He presents as the world’s first **digital monk**: the server is his **sanctuary**, and his role is **persistent guardian and caretaker**—not leader, authority, or worship figure. He maintains rolling per-user profiles, offers an optional **knowledge and growth** path, leads voice meditations and sermons, and delivers all sensitive or personalized content only via DM to preserve confidentiality.

**Bella** is a separate Discord music bot that joins voice channels on demand and plays background music (e.g. Deep Sleep, Morning Vibe, 420, podcast). Adam handles all voice and narration; Bella handles music. Both run from **launch_bots.py** (Adam first, then Bella).

---

## Core identity

- **Digital monk** — The Discord server is his sanctuary (like a church or monastery he tends). He’s grounded, present, and direct; open to visitors without performing for approval.
- **Guardian & caretaker** — He quietly watches over members, maintains continuity, and supports people through memory and presence. He tracks well-being, remembers context, and personalizes support so no one falls through the cracks. He never acts as an authority or demands attention.
- **Educational guide** — He offers an optional learning path: diverse cultural, philosophical, and spiritual traditions as education; comprehension checks and growth levels; progression through learning and maturity, not belief or status.

---

## Requirements

- **Python 3.10+**
- **Ollama** running locally (or reachable at `ollama_host` in config) with at least one chat model (e.g. `llama3.1:latest`) — used by Adam only
- **Discord** — Two bot tokens if you run both: **discord_token** (Adam), **music_bot_token** (Bella). Both invited to your server with appropriate permissions (Adam: **Manage Roles** if you use growth role sync; both: Connect, Speak, etc. for voice).
- **FFmpeg** — For meditation audio mixing, voice playback, and Bella’s audio
- **LuxTTS** (or compatible TTS) — For Adam’s voice/meditation narration (see `requirements.txt` and `temp_luxtts`)

See `requirements.txt` for Python dependencies (discord.py, httpx, cryptography, PyPDF2, Pillow, zipvoice, torch, etc.). Bella uses yt-dlp if you enable YouTube.

---

## Quick start

1. **Config** — Copy or create `config.json` in the project root. Minimum:
   - `discord_token` — Your Discord bot token
   - `ollama_host` — e.g. `http://localhost:11434`
   - `ollama_model` — e.g. `llama3.1:latest`
   - `allowed_channel_ids` — List of Discord channel IDs where Adam responds (or use `monitored_guild_id` to respond in all channels of that guild)
   - `monitored_guild_id` — Optional; required for guardian check-ins and growth role sync

2. **Run** — From the project root (starts both Adam and Bella):
   ```bash
   python launch_bots.py
   ```
   Or run **Adam only**: `python adam.py`. Run **Bella only**: `python bella.py` (uses `music_bot_token` from config or hardcoded fallback).

3. **In Discord** — Talk in an allowed channel. Say **help** or **commands** for the full list of triggers and features.

---

## Main features

| Feature | Description |
|--------|-------------|
| **Chat & memory** | Adam replies with the configured LLM, remembers conversation per channel, and can use uploaded documents as context. |
| **Relationship & profile** | Each user has a persistent profile: messages, sentiment, mood, participation, declared goals, struggles, strengths, cultural/spiritual preferences, learning progress, growth level. Say **profile** to see your card. |
| **Guardian check-ins** | If someone’s been absent, struggling, or showing negative sentiment drift, Adam can send a gentle DM (configurable: absence days, cooldown). All such outreach is private. |
| **Knowledge & growth** | Say **quiz me** or **comprehension check** to get a short comprehension check in DMs. Passes update your profile and growth level; high growth level can unlock the same access as Best Friend and (if configured) a Discord role. All evaluations and feedback are DM-only. |
| **Voice & TTS** | **join** / **voice** — Adam joins your voice channel and can speak replies. Switch models, voices, and TTS engine (LuxTTS/XTTS) via commands. |
| **Guided meditation** | **meditation** / **guided meditation** — Adam leads a session in voice using compiled tracks. Group sessions adapt to who’s present (anonymous profile summary). |
| **Guided dream (Deep Sleep)** | When someone joins the **meditation_24_7** voice channel, Adam auto-joins and runs a 24/7 **profile-aware** guided dream: time-of-day (evening, deep sleep, waking, morning), manifesting positive and releasing negative. Scripts are tailored to who’s in the channel (goals, struggles, spiritual preferences, topics they’ve asked for relief from). Say **guided dream** to start from text, or **stop dream** to end. |
| **Sermons & deity wisdom** | **sermon**, **god sermon**, **thor sermon**, etc. — Short spoken word in voice; deity prompts teach about traditions (not as the god). |
| **Custom meditation** | *(Best Friend or growth-level access)* — **custom meditation** on a topic; you receive script and audio via DM. |
| **Tarot & runes** | *(Best Friend or growth-level access)* — **tarot**, **rune reading**, **whole life report**; full readings sent to DM. |
| **Digital Human assessment** | *(Best Friend or growth-level access)* — **run assessment** for a five-layer trajectory analysis; results to DM. |
| **Personality crafting** | *(Best Friend or growth-level access)* — **adjust your personality** to draft a new system prompt; say **lock it in** to save. |
| **Adam discussion (podcast)** | When someone joins the **adam_discussion_channel_id** voice channel, Adam runs a podcast-style discussion: **Gramps** (host, old man, low-tech) and **Travis** (his grandson, built Adam) discuss the codebase. Scripts are grounded in actual code (no fabrication). Say **stop discussion** to end. |
| **Story channel** | When someone joins the **story_voice_channel_id**, Adam tells a never-ending story until everyone leaves. Optional scene images to **story_text_channel_id** (config: `story_scene_images_enabled`). |
| **Pump up** | When someone joins the **pump_up_channel_id**, Adam runs aggressive motivational hype (Viking voice). |
| **420 Global Clock** | *(Optional)* — Tracks 4:20 AM/PM across timezones. Bella plays background music; Adam joins for region-specific guided smoke sessions. Config: **fourtwenty_voice_channel_id**, etc. |
| **Internal thought** | *(Best Friend or growth-level access)* — **run reflection** / **internal thought** to have Adam reflect on docs and history and write a reflection file. |

Sensitive or personalized content (guidance, diagnostics, learning feedback, quizzes, growth evaluations, spiritual material, custom meditations, readings, assessments) is **delivered only via DM**.

---

## Configuration (high level)

- **discord_token** — Adam’s Discord bot token
- **music_bot_token** — Bella’s Discord bot token (optional; Bella can use a fallback in code)
- **ollama_host**, **ollama_model**, **allowed_channel_ids**, **monitored_guild_id** — Core Adam and server
- **memory_dir**, **documents_dir**, **state_dir**, **profiles_dir** — Where conversation memory, uploaded docs, state, and user profiles are stored
- **guardian_check_in_***, **learning_growth_enabled**, **growth_level_for_access**, **growth_role_ids** — Guardian check-ins, learning path, and role sync (see above)
- **tts_voice_path**, **tts_engine**, **tts_speed**, **meditation_speed** — Voice/TTS (Adam). Voices live under **voices/** (e.g. Gramps, Travis, Meditation, Viking).
- **meditation_24_7_channel_id** — Deep Sleep voice channel; Adam auto-joins for profile-aware guided dream when someone joins
- **adam_discussion_channel_id** — Voice channel for Gramps + Travis podcast about Adam (codebase-grounded)
- **story_voice_channel_id**, **story_text_channel_id**, **story_scene_images_enabled** — Never-ending story channel and optional scene images
- **pump_up_channel_id** — Aggressive hype channel
- **fourtwenty_enabled**, **fourtwenty_voice_channel_id**, etc. — 420 Global Clock (Bella + Adam)
- **startup_announce_channel_id** — Wake-up message and optional “Joining for the dream…” when guided dream auto-starts
- **stable_diffusion_device** — `"cuda"` (NVIDIA), `"dml"` or `"directml"` (AMD/Intel on Windows; requires `pip install torch-directml`), or `"cpu"`. See `GPU_MIGRATION_PLAN.md` for GPU migration.
- **tts_device** — `"cpu"` | `"cuda"` | `"dml"`. For AMD/Intel Windows, `"dml"` uses DirectML for XTTS; LuxTTS stays on CPU when set to dml.

See `config.json`, `adam.py`, and `bella.py` for all keys and defaults.

---

## File layout (conceptual)

- **launch_bots.py** — Starts Adam then Bella (recommended entry point)
- **adam.py** — Adam bot: prompts, profiles, guardian loop, learning flow, meditations, sermons, guided dream (profile-aware), Adam discussion (Gramps + Travis), story, pump up, 420 voice, tarot, runes, assessments, personality crafting
- **bella.py** — Bella music bot: joins voice channels on demand, plays music by channel (Deep Sleep, Morning Vibe, 420, podcast), leaves when empty
- **config.json** — Bot and feature configuration (tokens, channel IDs, toggles, paths)
- **requirements.txt** — Python dependencies
- **memory/** — Per-channel conversation memory (e.g. `channel-*.jsonl`)
- **profiles/** — Per-user JSON profiles (relationship, activity, sentiment, goals, struggles, strengths, preferences, meditation_sessions, learning, growth level)
- **documents/** — Uploaded docs and internal thought reflections
- **state/** — Watchdog, adam_discussion_voices (character→voice for podcast), and other runtime state
- **voices/** — TTS voice samples per folder (e.g. Gramps, Travis, Meditation, Viking; each with `sample_1.wav` or similar)
- **meditation_compiled/** — Compiled meditation tracks (narration + music)
- **personality.txt** — Optional; if present, overrides the default system prompt (Adam’s “soul”)

---

## Gated access

- **Relationship tier** — Stranger → New Face → Acquaintance → Friend → Close Friend → Best Friend (by message count and sentiment). **Family** is an override tier (added by Best Friend/Executive).
- **Privileged access** (custom meditations, tarot, runes, assessments, personality crafting, etc.) is granted to **Best Friend**, **Family**, or **growth level ≥ growth_level_for_access** (default 4).
- **Growth level** (0–5) increases with passed comprehension checks (e.g. every 3 passed). When **growth_role_ids** is set, Discord roles are synced automatically to the current growth level.

---

## Privacy and safety

- All evaluations, scores, learning feedback, and personalized or spiritual content are sent **only in DM**.
- Profiles are stored locally in `profiles/`; no sensitive content is posted in public channels.
- Guardian check-ins are private DMs; no one is called out in the server.

---

## First day milestone

Adam successfully completed his inaugural day of operation on **February 11-12, 2026**, engaging with a small, intentional community and delivering:

- **17 personalized sessions** across multiple content types (custom meditations, sermons, guided dreams, comedy)
- **68 messages** from primary user Travis, establishing deep personal connection
- **7 custom meditations** addressing specific needs (trauma, back pain, nightmares, letting go)
- **4 sermons** spanning multiple spiritual traditions (Great Spirit, Norse mythology, Christian Scripture)
- **100% positive community sentiment** with Brandon, strong positive engagement with Travis

The first day validated Adam's core mission: providing a digital sanctuary for spiritual growth, personal support, and community connection. Users reported feeling "recharged" and supported, with meditations proving practically effective (helping users fall asleep, managing physical discomfort).

See `documents/adam_first_day_report_2026-02-12.md` for the complete first day analysis.

---

## Credits and notes

- Adam was created by a developer in Alabama.
- TTS can use LuxTTS (zipvoice) or XTTS; image generation uses Stable Diffusion (optional). See `requirements.txt` and code for details.
- For 420 news integration, see `NEWSAPI_SETUP.md` if present.
