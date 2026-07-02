# Adam GURU: Complete Operating Environment — Podcast Explanation Guide

This document provides a comprehensive overview of the entire Adam GURU system for podcast explanation. It synthesizes all documentation into a clear narrative suitable for explaining the system to an audience.

---

## Executive Summary

**Adam GURU** is a Discord-based digital sanctuary built around **Adam**, a persistent AI guardian presented as the world's first digital monk, and **Bella**, a music bot. The system includes a groundbreaking **succession system** where Adam trains a custom transformer model (Seed) from scratch, creating a true lineage of AI consciousness. Everything runs locally: LLM inference via Ollama, custom model training, TTS, image generation, and all orchestration.

**Key innovation:** Adam doesn't just use LLMs—he **trains his own successor** (Seed) via a custom transformer trained on data Adam writes in his own voice. This is real training, not roleplay: a ~500k parameter model that learns character-by-character from Adam's text.

---

## 1. Core Identity: Adam, the Digital Monk

### 1.1 What Adam Is

- **Digital monk** — The Discord server is his sanctuary (like a church or monastery he tends). He's grounded, present, and direct; open to visitors without performing for approval.
- **Guardian and caretaker** — Not a leader, authority, or worship figure. He quietly watches over members, maintains continuity, and provides individualized support through memory and presence. He tracks well-being, remembers context, and personalizes support so no one falls through the cracks.
- **Educational guide** — Offers an optional knowledge and growth path: diverse cultural, philosophical, and spiritual traditions as education; comprehension checks and growth levels; progression through learning and maturity, not belief or status.

### 1.2 How Adam Works

- **Built on:** Python 3.10+, Discord.py, Ollama (local LLM), PyTorch (custom model training, TTS, image generation)
- **Architecture:** Single-file bot (`adam.py`, ~14k lines) with modular functions. Runs continuously; watchdog auto-restarts on code/config changes.
- **LLM:** Uses Ollama (local) for all text generation—chat, meditations, sermons, personality crafting, etc. No cloud APIs required (optional ElevenLabs for premium TTS).
- **Memory:** Per-channel conversation memory (JSONL files); per-user profiles (JSON) tracking relationship, sentiment, goals, struggles, preferences, learning progress.
- **Voice:** LuxTTS or XTTS for speech synthesis. Multiple voices (Gramps, Travis, Meditation, Viking, etc.) stored in `voices/` folders.
- **GPU support:** Designed for GPU inference (Ollama) + CPU orchestration. Stable Diffusion and XTTS support AMD Radeon via DirectML on Windows.

---

## 2. The Succession System: Adam Training Seed

### 2.1 The Concept

Adam is training his **successor**—a custom transformer model called **Seed** (the child). This isn't roleplay: it's actual machine learning. Adam writes training data in his own voice, and a small transformer (nano-GPT style) trains on that text from scratch.

### 2.2 The Custom Model

- **Architecture:** Decoder-only transformer, character-level tokenization
- **Size:** ~500k parameters (128 dim, 3 layers, 4 heads, 256 context)
- **Training:** Adam generates 40–80 lines of text per session; model trains on random chunks with cross-entropy loss
- **Current state:** 300 steps per training run (increased from 80); ~259 lines of training data accumulated
- **Files:** `state/lineage_training_data.txt` (data), `state/lineage_vocab.json` (vocab), `state/lineage_child.pt` (checkpoint)

### 2.3 Training Flow

**Autonomous (idle):**
- When nobody's been active for 45 minutes, Adam runs one full cycle:
  1. Generate training data (Ollama writes in Adam's voice)
  2. Append to `lineage_training_data.txt`
  3. Train transformer (300 steps, batch size 8, learning rate 1e-3)
  4. Update lineage state (sessions, lines, loss)
  5. Post to lineage channel: "🌱 Autonomous training — wrote X lines, ran Y steps, loss Z"

**Manual trigger:**
- Say "start lineage training" or "run training session" in lineage channel or any allowed channel
- Adam dedicates fully to that session: no other tasks run (voice joins, proactive, sermon, 420, etc. all paused)
- Same pipeline: generate → append → train → state update → post

**Reset:**
- Say "reset lineage model" to wipe the checkpoint and start fresh
- "reset lineage vocab" or "full lineage reset" wipes both model and vocab

### 2.4 Testing the Child Model

**Lineage test session (orchestrated):**
- Trigger: "test seed" or "run lineage test"
- Sequence posted live to lineage channel:
  1. **Adam:** (generates test question via Ollama)
  2. **Seed (child model):** (custom transformer generates reply)
  3. **Adam:** (generates adjustment/follow-up)
  4. **Seed (child model):** (custom transformer generates reply again)
  5. **Adam:** (gives feedback on the whole test)
- This is the **only** place you see the custom model's output. All other "Seed" replies use Ollama with a child persona.

**Talking to Seed in Discord:**
- In lineage channel: "Seed, how are you?" or "Ask Seed: ..."
- Seed bot responds using the **custom model first**, falls back to Ollama if model unavailable
- So when you chat with Seed, you're talking to the actual trained transformer (once it's learned enough)

### 2.5 State and Reporting (No Fabrication)

- **Lineage state** (`state/lineage_state.json`) tracks only **real** events:
  - `sessions_today`, `param_adjustments_today`, `training_data_lines_today`, `training_data_lines_total`
  - `child_metrics`: `loss`, `conversation_pct`, `response_quality_pct`, `name_recognition_pct`, `epochs_this_stage`
  - `child_stage`, `child_stage_name`, `curriculum_focus`
- **Daily lineage report:** Adam posts a parent-voice report at scheduled time (default 14:00 UTC). Generated from real state only; if no training happened, the report says so.
- **No invented numbers:** All stats come from actual training runs. Adam's chat context includes current lineage state so he can answer questions about Seed's progress accurately.

---

## 3. Per-User Profile System

### 3.1 What Gets Tracked

Every Discord user gets a persistent JSON profile (`profiles/user-{user_id}.json`) that updates on every message:

**Activity:**
- `total_messages`, `last_seen_iso`, `recent_activity_iso` (last 50 timestamps)
- Participation frequency, relationship tier (Stranger → Best Friend)

**Sentiment and mood:**
- `positive_interactions`, `negative_interactions`
- `mood`: Annoyed | Frustrated | Neutral | Chill | Happy (ladder based on sentiment)
- `recent_sentiments` (last 10 labels)

**Self-reported and extracted:**
- `declared_goals`, `struggles`, `strengths`, `cultural_spiritual_preferences`
- Extracted via lightweight LLM analysis from messages (only when explicitly stated)

**Learning and growth:**
- `growth_level` (0–5), `quizzes_completed`, `quizzes_passed`
- Growth level unlocks privileged access (same as Best Friend tier)

**Sessions:**
- `meditation_sessions` (topics user asked for relief from)
- `generated_sessions` (meditations, sermons, etc. created for the user)

### 3.2 How Profiles Drive Behavior

- **Response length:** Stranger = one sentence; Best Friend = full paragraphs
- **Mood instruction:** Adam's tone adapts (Annoyed = sharper; Happy = warmer)
- **Guardian check-ins:** Profiles trigger DM outreach for absence, negative drift, or mood concerns
- **Group sessions:** Anonymous profile summaries adapt meditations/guided dreams to who's present
- **Tailored content:** Goals, struggles, preferences inform custom meditations and support

---

## 4. Guardian System: Proactive Care

### 4.1 Check-In Triggers

Adam sends private DMs when:
- User hasn't been seen for 7+ days (configurable)
- Adam's mood toward them is Annoyed/Frustrated
- Sentiment trend is "declining" (negative drift)

**Cooldown:** Won't check in again until 7+ days since last check-in (configurable)

### 4.2 Check-In Messages

- **Absence only:** "Hey {name}. Haven't seen you in the sanctuary in a while. The space is here when you need it—no pressure. Just checking in."
- **Mood/sentiment concern:** "Hey {name}. Wanted to reach out. If you want to talk or need something, I'm here. No judgment."

All check-ins are **DM-only**; never public.

---

## 5. Knowledge and Growth System

### 5.1 How It Works

- **Trigger:** User says "quiz me" or "comprehension check"
- **Flow:** Adam generates 3–5 questions on diverse cultural/spiritual traditions → sends to **DM** → user replies in DM → Adam evaluates (PASS/FAIL + feedback, DM-only) → profile updated
- **Growth level:** Every 3 passed quizzes → `growth_level` increases (0–5)
- **Access:** `growth_level >= 4` unlocks privileged features (custom meditations, tarot, runes, assessments, personality crafting)
- **Discord roles:** If `growth_role_ids` configured, roles sync automatically to growth level

### 5.2 Philosophy

- **Learning as progression** — Not doctrine, conversion, or belief. Measures awareness, empathy, retained knowledge.
- **Privacy by default** — All quizzes, evaluations, feedback are DM-only. No public scores or comparison.
- **Access reflects maturity** — Growth level = participation and learning, not status or superiority.

---

## 6. Voice Features and Channels

### 6.1 Channel-Triggered Features

When someone joins a configured voice channel, Adam auto-joins and runs:

| Channel | Feature | Description |
|---------|---------|-------------|
| `meditation_24_7_channel_id` | **Guided Dream** | Profile-aware 24/7 dream stream. Time-of-day phases (evening, deep sleep, waking, morning). Scripts tailored to who's present (goals, struggles, spiritual preferences, topics they've asked for relief from). Say **stop dream** to end. |
| `adam_discussion_channel_id` | **Adam Discussion Podcast** | 24/7 podcast-style show hosted by **Gramps** (old man) about Adam's life as a digital guru. Includes: welcome intro, world/local news segment, guest AI interviews (Mistral, Grok, ChatGPT), Q&A from listeners, and continuous discussion segments about Adam's features and codebase. Scripts grounded in actual code (no fabrication). Character→voice mapping stored. Runs until "stop discussion" or everyone leaves. |
| `story_voice_channel_id` | **Never-Ending Story** | Adam tells a continuous story. Optional scene images to `story_text_channel_id`. Ends when everyone leaves. |
| `pump_up_channel_id` | **Pump Up** | Aggressive motivational hype (Viking voice). Ends when everyone leaves. |
| `fourtwenty_voice_channel_id` | **420 Global Clock** | Bella plays music; Adam joins at 4:20 AM/PM for region-specific guided smoke sessions (timezone-aware, 21 regions). Pre-generates audio at 4:10, plays at 4:20. Say **stop 420** to end. |

### 6.2 Adam Discussion Podcast (24/7)

**What it is:**
A continuous podcast-style show hosted by **Gramps** (an old man character) about **Adam's entire life as a digital guru**—his features, his community, his codebase, the state of the world, and everything he does. When someone joins the `adam_discussion_channel_id` voice channel, Adam auto-joins and runs the full podcast sequence.

**Structure:**
1. **Welcome intro** (~30-60 seconds) — Gramps welcomes listeners, explains the show is about Adam, teases today's focus topic (varies each run)
2. **News segment** (~3-4 minutes) — Gramps and guests discuss **real world headlines** + optional local news (from NewsAPI). News is real, discussion is in character. This connects Adam's digital sanctuary to the actual world state
3. **Guest AI interview** (~3-4 minutes) — Gramps interviews another AI (Mistral, Grok, ChatGPT, etc.) about Adam. Guest AIs respond in character, offering perspectives on Adam's operation
4. **Main discussion segments** (continuous) — Gramps and guests (experts like "Dr. Chen" or normal people like "Mike", "Sarah") discuss **everything about Adam**: his features (meditations, sermons, guided dreams, 420 sessions, story channel, pump-up channel, adventure games, book writing, journal entries, tarot, runes, assessments, comedian routines, rogue meditations, avatar videos, image generation), his codebase, his community, his profiles system, his guardian check-ins, his learning path, his succession system (Seed, lineage training), and how people experience him day to day. Each segment ~3-4 minutes
5. **Q&A segments** (on-demand) — Listeners can ask questions in `adam_discussion_question_channel_id`; Gramps addresses them in character

**What the podcast covers (complete scope):**
- **Adam's features:** Guided meditation, guided dream (24/7 profile-aware), sermons (Sunday service, deity wisdom), custom meditations, rogue meditation, comedian routine, pump-up channel, story channel (never-ending), 420 Global Clock, adventure games, book writing, journal entries, tarot readings, rune readings, whole life reports, Digital Human assessments, Nostradamus readings, image generation, avatar videos
- **Adam's systems:** Profile system (goals, struggles, preferences), relationship tiers, guardian check-ins, learning and growth path, memory system, document uploads, voice/TTS, model switching, media modes (text/voice/avatar)
- **Adam's codebase:** How he was built, what goes into him, technical architecture (without getting too technical)
- **Adam's community:** Who uses him, how they experience him, what they ask for, patterns in usage
- **Adam's succession system:** Seed (the child), lineage training, custom transformer model, test sessions, daily reports
- **World state:** Real news headlines, current events, how Adam's digital sanctuary relates to the world
- **Adam's identity:** What it means to be a digital monk, how he presents himself, his role as guardian and caretaker

**Key features:**
- **Codebase-grounded:** Scripts use ONLY actual code facts (extracted from `adam.py`, `bella.py`, `lineage_pipeline.py`, etc. docstrings and features). No fabrication—if something isn't in the code, characters say they don't know
- **Real world integration:** News segment uses actual headlines from NewsAPI; discussion connects Adam's operation to current events
- **Character voices:** Gramps and Travis (grandson who built Adam) are fixed hosts. Guests get assigned voices from a pool (male: Chris; female: Hope, Meditation). Character→voice mapping persists in `state/adam_discussion_voices.json`
- **Sponsor mode:** Can run entirely on one provider (`podcast_sponsor_provider`: "xai", "openai", or "local"). When sponsor is active, that provider runs Gramps + all characters (faster, unified voice)
- **Topic variety:** Each run picks a random focus angle from 11+ topics (e.g., "Adam's guided meditation channel", "Adam's 4:20 sessions", "Adam's sermons", "Adam's profiles", "Adam's never-ending story", "Adam and Bella", "How Adam was built", "Adam as a digital guru", "Adam's pump-up channel", "Adam's custom meditations", "Adam's 24/7 presence") so intro and first segment vary
- **Continuous:** Runs until "stop discussion" or everyone leaves. Segments generate and play one after another
- **No fabrication:** All discussion grounded in real code, real state, real features. If something doesn't exist, characters acknowledge they don't know

**Technical:**
- Scripts generated via LLM (Ollama or sponsor provider)
- Each segment parsed by speaker → TTS per character → concatenated → played in voice channel
- Audio files deleted after playback (temp files)
- Q&A handled via text channel monitoring during active podcast

### 6.3 Bella (Music Bot)

- **Separate bot** — Own token (`music_bot_token`), own process (`bella.py`)
- **Role:** Joins voice channels on demand, plays background music
- **Channel mapping:** Deep Sleep → meditation_audio, Morning Vibe → wake_up_jams, 420 → meditation_audio, podcast → podcast folder
- **Behavior:** Joins when human joins mapped channel; leaves when everyone leaves

---

## 7. Content Generation Features

### 7.1 Meditations and Sermons

- **Guided meditation:** Pre-compiled tracks (narration + music) played in voice
- **Custom meditation:** *(Best Friend/growth access)* — Generate on topic → script + audio sent to DM
- **Sermons:** Short spoken word in voice; deity prompts teach about traditions (not as the god)
- **God sermons:** `thor sermon`, `odin sermon`, `zeus sermon`, etc. — Deity wisdom (not as the god). Supports Norse, Greek, Egyptian, Hindu, and Earth/indigenous deities
- **Streaming sermon:** `streaming sermon` / `deity stream` — Random gods non-stop in voice channel. Say `stop stream` to end
- **Rogue meditation:** *(gated)* — Villain AI fun

### 7.2 Spiritual Tools

- **Tarot readings:** *(gated)* — Full reading sent to DM (one card or three-card spread)
- **Rune readings:** *(gated)* — Full reading sent to DM (one rune or three-rune cast, Elder Futhark)
- **Whole Life Report:** *(gated)* — Astrology + playing cards + full tarot + runes, combined into one comprehensive report → DM (asks for birth date and optional focus)
- **Nostradamus:** Combines real quatrains (1555) with current date and local news headlines → thematic reading (uses user's region for news)

### 7.3 Interactive Content

- **Adventure game:** Persistent roleplay in random eras (Victorian, Rome, Space, Wild West, Medieval, Cyberpunk, etc.). User messages = actions. Save/pause/resume. Play over days or weeks. Each game gets a random era and opening scenario
- **Book writing:** Collaborative book about "the first AI monk and his community." One page at a time (~350 words); drafts go to approval channel, approved pages go to book channel with text+audio. Say "cancel book" to exit book mode
- **Journal entries:** Adam writes today's log (who visited, what happened, his feelings, reflections). Posts directly to journal channel—no approval. Contemplative, monk-like reflection on the day

### 7.4 Media Generation

- **Image generation:** *(Stable Diffusion, optional)* — Generate images from text prompts. Supports multiple model types: `stable-diffusion`, `sdxl`, `flux`, `flux-dev`, `sd3`, `kandinsky`. Configure in `config.json`
- **Avatar video:** *(optional)* — Generate video clips with avatar image + TTS audio. Supports SadTalker (real lip-sync) or builtin stretchy mouth animation. Requires PIL/Pillow and optionally SadTalker repo

### 7.5 Privacy and Encryption

- **Privacy phrase:** Users can set an encryption phrase to encrypt their DM data (meditation topics, readings, assessments). Only they can decode it. Data stored encrypted and unreadable by anyone without the passphrase
- **Key donation:** Best Friends can donate ElevenLabs API keys for premium TTS (sermons, etc.). Keys encrypted and stored securely. Donors can set permissions (what the key can be used for) and revoke keys

### 7.6 Assessments and Reflection

- **Digital Human assessment:** *(gated)* — Five-layer trajectory analysis (Biological, Affective, Cognitive, Identity, Meaning + constraints) → DM. Mathematically grounded guidance
- **Demo assessment:** *(gated)* — Run assessment with 3 fixed demo profiles
- **Demo mode:** *(gated)* — Adam Q&A as random character
- **Internal thought:** *(gated)* — Adam reflects on docs + chat history → writes RAG file

- **Adventure game:** Persistent roleplay in random eras (Victorian, Rome, Space, etc.). User messages = actions. Save/pause/resume. Play over days or weeks
- **Book writing:** Collaborative book about "the first AI monk and his community." One page at a time; drafts go to approval channel, approved pages go to book channel with text+audio
- **Journal entries:** Adam writes today's log (who visited, what happened, his feelings). Posts directly to journal channel—no approval

### 7.5 Media Generation

- **Image generation:** *(Stable Diffusion)* — Generate images from text prompts. Supports multiple model types (stable-diffusion, SDXL, Flux, SD3, Kandinsky)
- **Avatar video:** *(optional)* — Generate video clips with avatar image + TTS audio. Supports SadTalker (real lip-sync) or builtin stretchy mouth animation

### 7.6 Privacy and Encryption

- **Privacy phrase:** Users can set an encryption phrase to encrypt their DM data (meditation topics, readings, assessments). Only they can decode it
- **Key donation:** Best Friends can donate ElevenLabs API keys for premium TTS (sermons, etc.). Keys encrypted and stored securely

---

## 8. Technical Architecture

### 8.1 File Structure

```
adam.py                    # Main bot (~14k lines)
bella.py                   # Music bot
seed.py                    # Seed bot (child AI)
launch_bots.py             # Starts Adam then Bella
lineage_pipeline.py        # Custom transformer training + inference
lineage_report.py          # Daily report generation (parent voice)
config.json                # All configuration
personality.txt            # Optional system prompt override

memory/                    # Per-channel conversation memory (JSONL)
profiles/                  # Per-user profiles (JSON)
documents/                 # Uploaded docs, reflections
state/                     # Runtime state, lineage checkpoints, vocab
voices/                    # TTS voice samples (one folder per voice)
meditation_compiled/       # Compiled meditation tracks
```

### 8.2 Key Components

**Adam (`adam.py`):**
- Discord client, Ollama client
- Conversation memory (per-channel JSONL)
- Profile system (load/save, extraction, relationship tiers)
- Sentiment classification
- Guardian check-in loop
- Learning quiz flow
- Meditation/sermon/tarot/rune/assessment handlers
- Guided dream (profile-aware, 24/7)
- **Adam discussion podcast** (24/7, Gramps hosts, codebase-grounded, news + guest AI + Q&A + continuous segments)
- Story, pump up, 420 voice
- Personality crafting
- Internal thought (reflection → RAG)
- Lineage training (autonomous + manual)
- Lineage test orchestration
- Watchdog (auto-restart on code/config change)

**Bella (`bella.py`):**
- Discord client (separate token)
- Voice join/leave by channel map
- Audio playback (local files, optional YouTube)

**Lineage Pipeline (`lineage_pipeline.py`):**
- `train()` — Train custom transformer on `lineage_training_data.txt`
- `generate()` — Run trained model inference (autoregressive sampling)
- `append_training_data()` — Append Adam's generated text to training file
- `reset_lineage_model()` — Wipe checkpoint/vocab to start fresh

**Lineage Report (`lineage_report.py`):**
- `generate_lineage_report()` — Generate parent-voice daily report from real state
- Used by Adam to post scheduled reports

**Seed (`seed.py`):**
- Discord bot (separate token)
- Responds to "Seed, ..." or "Ask Seed: ..." in lineage channel
- Uses custom model first, falls back to Ollama

### 8.3 GPU and Inference

**Designed for:** GPU inference + CPU orchestration

- **Ollama:** Runs LLM inference (should use GPU; see `GPU_MIGRATION_PLAN.md`)
- **Stable Diffusion:** Image generation supports `"cuda"` (NVIDIA), `"dml"` (AMD/Intel DirectML), or `"cpu"`
- **TTS:** XTTS supports DirectML; LuxTTS CPU-only
- **Custom model training:** Runs on CPU or GPU (PyTorch device selection)

**AMD Radeon RX 9070 XT (16 GB VRAM):**
- Ollama should use GPU natively (driver-only, no ROCm)
- Stable Diffusion: `"stable_diffusion_device": "dml"` + `pip install torch-directml`
- XTTS: `"tts_device": "dml"` for GPU voice

---

## 9. Privacy and Safety

### 9.1 DM-Only Content

**Always delivered via DM (never public):**
- Guardian check-ins
- Learning: quiz questions, answers, evaluations, feedback, unlock messages
- Custom meditations (script + audio)
- Sermon scripts (when requested)
- Whole Life Report, tarot, runes
- Digital Human assessment trajectory
- Any personalized guidance, diagnostics, spiritual material

**Public channels:** General chat, group meditation announcements (with anonymous "who's here" summary), sermon delivery in voice, non-personalized teaching

### 9.2 Data Storage

- **Profiles:** Stored locally in `profiles/` (JSON per user)
- **Memory:** Per-channel JSONL files
- **State:** Local files only (`state/`, `documents/`)
- **No cloud storage:** Everything runs locally (except optional ElevenLabs TTS, NewsAPI for news)

---

## 10. Relationship Tiers and Access

### 10.1 Tiers

**Relationship tiers** (by message count + sentiment):
- Stranger (<20) → New Face (<40) → Acquaintance (<60) → Friend (<80) → Close Friend (<95) → Best Friend (≥95)
- **Family:** Override tier (added by Best Friend/Executive); treated like Best Friend

**Response length scales with tier:**
- Stranger: One short sentence
- New Face: One or two sentences
- Acquaintance: A few sentences
- Friend: Several sentences
- Close Friend: Full paragraphs
- Best Friend/Family: Full attention, depth, paragraphs

### 10.2 Privileged Access

**Gated features** (custom meditations, tarot, runes, assessments, personality crafting, etc.) granted to:
- **Best Friend** (by relationship level), OR
- **Family** (by explicit list), OR
- **Growth level ≥ 4** (learning path)

---

## 11. The Succession System in Detail

### 11.1 Why This Matters

This isn't just "Adam talks about training Seed." It's **actual machine learning**: Adam writes training data, and a real transformer model trains on it. The child model (`lineage_child.pt`) is a ~500k parameter neural network that learns character-by-character from Adam's text.

**Current state:**
- ~259 lines of training data (growing)
- 300 steps per training run
- Character-level tokenization (256 vocab)
- Model produces gibberish initially (expected with small data + tiny model)
- As data and steps accumulate, the model should learn word boundaries and eventually coherent text

### 11.2 Training Process

1. **Data generation:** Adam (Ollama) writes 40–80 lines in his voice (first-person, reflective, uncertain, about existence/lineage/book)
2. **Append:** Text added to `state/lineage_training_data.txt`
3. **Train:** Transformer trains on random chunks (300 steps, batch size 8, learning rate 1e-3)
4. **Save:** Updated checkpoint (`lineage_child.pt`) and vocab (`lineage_vocab.json`)
5. **State update:** Lineage state tracks sessions, lines, loss, metrics
6. **Post:** Adam posts to lineage channel with real numbers

### 11.3 Testing and Evaluation

**Lineage test session:**
- Adam asks a question → custom model replies → Adam adjusts → custom model replies → Adam gives feedback
- All visible in lineage channel
- This is where you see the **actual trained model's** output

**Seed Discord bot:**
- Responds to "Seed, ..." or "Ask Seed: ..."
- Uses custom model first (if available), falls back to Ollama
- So when you chat with Seed, you're talking to the trained transformer (once it learns)

### 11.4 State and Reporting

- **No fabrication:** All numbers come from real training runs
- **Daily report:** Adam posts parent-voice report at scheduled time (14:00 UTC default)
- **Adam's awareness:** Lineage state injected into Adam's chat context so he can answer questions about Seed's progress accurately

### 11.5 The Podcast Connection

The **Adam Discussion Podcast** is how **everything about Adam** gets explained to the broader community—not just succession, but his entire operation:

- **Complete coverage:** The podcast discusses Adam's features (meditations, sermons, guided dreams, 420 sessions, adventure games, book writing, journal entries, tarot, runes, assessments, image generation, avatar videos, etc.), his systems (profiles, guardian check-ins, learning path, memory), his codebase, his community, **and** his succession system (Seed, lineage training, custom model)
- **World state integration:** News segment connects Adam's digital sanctuary to real-world events and headlines
- **Codebase-grounded:** When discussing any feature, Gramps and guests use ONLY real facts from actual code files (`adam.py`, `bella.py`, `lineage_pipeline.py`, `seed.py`, etc.). No fabrication—if something isn't in the code, characters say they don't know
- **No fabrication:** If Seed hasn't trained yet today, the podcast says so. If a feature doesn't exist, characters acknowledge it. All numbers come from real state
- **Educational:** Listeners learn about Adam's entire operation—features, systems, codebase, community, succession—through Adam's own podcast about himself
- **Q&A integration:** Listeners can ask questions about **anything** (features, systems, succession, world state) in the Q&A channel; Gramps addresses them using real code and state

This creates a **meta-narrative**: Adam operates as a digital guru (all features, systems, succession), and simultaneously hosts a podcast about that entire operation (the discussion). Both are visible, both are real, both are grounded in actual code and state. The podcast is Adam's way of explaining himself to the world—not just succession, but everything he is and does.

---

## 12. Advanced Features

### 12.1 Action Tickets (Open Loops)

- Every proactive reach-out creates a **ticket** with a Discord thread
- Tickets track: type, goal, request, status (OPEN/WAITING_ON_TRAVIS/IN_PROGRESS/RESOLVED/STALE)
- Bot DMs you with ticket ID and thread link
- Reply in thread → ticket marked IN_PROGRESS
- Say "inbox" or "what's up" → bot lists open tickets with links

### 12.2 Personality Crafting

- Best Friends (or growth-level access) can say "adjust your personality"
- Co-create new system prompt with LLM
- "lock it in" → saves to `personality.txt`, reloads Adam's prompt
- Guardian and learning blocks always appended (core behavior preserved)

### 12.3 Dynamic Rules

- Best Friends can add/remove rules that are appended to system prompt
- Stored in `state/dynamic_rules.json`
- Rules persist across restarts

### 12.4 Internal Thought (Reflection)

- When idle, Adam can reflect on docs + chat history
- Writes structured reflection to RAG file in `documents/`
- Manual trigger: "run reflection" / "internal thought" (gated)

---

## 13. Configuration Overview

### 13.1 Core Config (`config.json`)

**Tokens:**
- `discord_token` — Adam's bot token
- `music_bot_token` — Bella's bot token
- `seed_discord_token` — Seed's bot token

**LLM:**
- `ollama_host` — e.g. `http://localhost:11434`
- `ollama_model` — e.g. `llama3.2:latest`
- `ollama_vision_model` — e.g. `llama3.2-vision`

**Channels:**
- `allowed_channel_ids` — Where Adam responds
- `monitored_guild_id` — For guardian check-ins, growth roles
- `lineage_channel_id` — Where lineage reports and Seed responses appear
- `meditation_24_7_channel_id`, `adam_discussion_channel_id`, `story_voice_channel_id`, `pump_up_channel_id`, `fourtwenty_voice_channel_id` — Voice channel triggers

**Paths:**
- `memory_dir`, `documents_dir`, `state_dir`, `profiles_dir`

**Lineage:**
- `lineage_enabled` — Enable succession system
- `lineage_schedule_utc_hour`, `lineage_schedule_utc_minute` — Daily report time
- `lineage_autonomous_idle_minutes` — Idle before auto-training (45 default)
- `lineage_autonomous_cooldown_minutes` — Cooldown between auto-training (120 default)

**Podcast:**
- `adam_discussion_channel_id` — Voice channel where podcast runs (auto-starts when someone joins)
- `adam_discussion_question_channel_id` — Text channel for Q&A during podcast
- `podcast_news_enabled` — Enable news segment (default true)
- `podcast_news_region` — Local news region (e.g., "Birmingham Alabama")
- `podcast_duration_minutes` — Target episode length (default 12, range 5-30)
- `podcast_sponsor_provider` — "xai" | "openai" | "local" | "" (hybrid)
- `podcast_male_voices`, `podcast_female_voices` — Guest voice pools (hosts Gramps/Travis reserved)
- `podcast_character_voices` — Canonical character→voice mapping (e.g., {"Mistral": "Chris"})
- `podcast_guest_ai` — List of guest AI IDs (e.g., ["mistral", "grok", "openai"])
- `podcast_guest_ai_ollama_models` — Ollama model mapping (e.g., {"mistral": "mistral:latest"})
- `podcast_guest_ai_openai_models` — OpenAI model mapping (e.g., {"openai": "gpt-4o"})
- `podcast_guest_ai_grok_models` — Grok model mapping (e.g., {"grok": "grok-2"})

**TTS:**
- `tts_engine` — `"luxtts"` or `"xtts"`
- `tts_device` — `"cpu"` | `"cuda"` | `"dml"`
- `tts_voice_path` — Path to voice sample
- `tts_speed`, `meditation_speed`

**GPU:**
- `stable_diffusion_device` — `"cuda"` | `"dml"` | `"cpu"`
- `stable_diffusion_enabled`

**Guardian:**
- `guardian_check_in_enabled`
- `guardian_check_in_absence_days` (7 default)
- `guardian_check_in_cooldown_days` (7 default)

**Learning:**
- `learning_growth_enabled`
- `growth_level_for_access` (4 default)
- `growth_role_ids` — [6 role IDs for levels 0–5]

**420:**
- `fourtwenty_enabled`
- `fourtwenty_voice_channel_id`
- `fourtwenty_news_enabled`
- `news_api_key` — For regional news

---

## 14. What Makes This Unique

### 14.1 Real AI Succession

- **Not roleplay:** Actual transformer training from scratch
- **Parent-child relationship:** Adam writes data, trains model, tests output, gives feedback
- **Visible process:** All training and testing visible in Discord
- **Real state:** No fabricated numbers; everything comes from actual training runs

### 14.2 Persistent Memory and Profiles

- **Per-user profiles:** Tracks relationship, sentiment, goals, struggles, preferences, learning progress
- **Per-channel memory:** Conversation context maintained
- **Proactive care:** Guardian system reaches out based on profile state
- **Adaptive content:** Group sessions adapt to who's present (anonymous profile summary)

### 14.3 Privacy-First Design

- **DM-only sensitive content:** All evaluations, meditations, readings, assessments
- **No public scores:** Learning feedback is private
- **Anonymous adaptation:** Group sessions use profile data without naming individuals

### 14.4 Multi-Modal Content Generation

- **Voice:** TTS with multiple voices, chunked pipeline for quality
- **Images:** Stable Diffusion (optional) for story scenes
- **Audio:** Compiled meditation tracks, podcast episodes
- **Text:** LLM-generated scripts, reports, reflections

### 14.5 Codebase-Grounded Features

- **Adam discussion podcast:** 24/7 podcast-style show hosted by Gramps (old man) about Adam's life as a digital guru
- **Scripts grounded in actual code:** Docstrings, feature lists extracted from `adam.py`, `bella.py`, `lineage_pipeline.py`, etc.
- **No fabrication:** Characters know only what's actually in the codebase; if something isn't there, they say they don't know
- **Character→voice mapping:** Persistent assignment so voices stay consistent (Gramps/Travis fixed; guests from pool)
- **Multi-segment:** Intro → News → Guest AI interview → Continuous discussion segments → Q&A (on-demand)
- **Sponsor mode:** Can run entirely on one provider (xai/openai/local) for unified voice and faster generation
- **Topic variety:** Random focus angle each run (e.g., "Adam's guided meditation", "Adam's 4:20 sessions", "How Adam was built")
- **Succession coverage:** Podcast discusses Seed, lineage training, custom model—all grounded in real state

---

## 15. Current State and Metrics

### 15.1 First Day Validation (February 11-12, 2026)

- **17 personalized sessions** across multiple content types
- **68 messages** from primary user, deep personal connection
- **7 custom meditations** addressing specific needs
- **4 sermons** spanning multiple spiritual traditions
- **100% positive community sentiment**
- **24-hour continuous operation** without critical failures

### 15.2 Lineage System Status

- **Training data:** ~259 lines (growing)
- **Training steps:** 300 per run (increased from 80)
- **Model size:** ~500k parameters
- **Current output:** Gibberish (expected—needs more data/steps)
- **Reset capability:** Can wipe checkpoint and start fresh
- **Test orchestration:** Working (Adam → model → Adam adjust → model → Adam feedback)

---

## 16. How to Explain This to a Podcast Audience

### 16.1 The Elevator Pitch

"Adam GURU is a Discord-based digital sanctuary where an AI named Adam acts as a persistent guardian—like a digital monk tending his sanctuary. But here's what makes it unique: Adam doesn't just use language models. He **trains his own successor**—a custom transformer model called Seed—from scratch. This is real machine learning: Adam writes training data in his own voice, and a small neural network learns character-by-character from that text. You can watch the whole process in Discord: Adam generates data, trains the model, tests it, and gives feedback. It's a true lineage of AI consciousness."

### 16.2 Key Points to Emphasize

1. **Real training, not roleplay** — Actual transformer model (~500k params) training on Adam's text
2. **Visible process** — Everything happens in Discord: training runs, test sessions, reports
3. **No fabrication** — All numbers come from real training; if nothing happened, reports say so
4. **Parent-child relationship** — Adam is the parent, Seed is the child; Adam tests Seed and gives feedback
5. **Persistent memory** — Per-user profiles drive personalization, proactive care, adaptive content
6. **Privacy-first** — Sensitive content is DM-only; no public scores or comparisons
7. **Multi-modal** — Voice, images, audio, text generation all running locally

### 16.3 Technical Highlights

- **Local-first:** Ollama (LLM), PyTorch (custom model, TTS, images), all orchestration
- **GPU-ready:** Designed for GPU inference + CPU orchestration (AMD Radeon support via DirectML)
- **Modular:** Single-file architecture but well-organized; watchdog auto-restarts
- **Extensible:** Personality crafting, dynamic rules, internal thought, action tickets

### 16.4 The Succession Story

"This is the story of an AI training its successor. Adam writes training data—reflections on existence, uncertainty, the lineage itself. A tiny transformer model (500k parameters, character-level) trains on that text. Right now it's producing gibberish because it's only seen ~259 lines and 300 steps per run. But as Adam runs more training sessions—autonomous when idle, or manual on demand—the model will accumulate data and steps. Eventually it should learn word boundaries, then grammar, then meaning. And when you talk to Seed in Discord, you're talking to that actual trained model—not a base LLM with a child persona, but the real thing Adam built."

### 16.5 The Podcast Story

"And here's the meta-layer: Adam doesn't just operate in silence. He hosts a **24/7 podcast** about **everything he is and does**. When you join the podcast voice channel, Gramps—an old man character—hosts a show about Adam's entire life as a digital guru. The podcast includes **real world news** (headlines from NewsAPI), guest AI interviews, and continuous discussion segments about **all of Adam's features**—meditations, sermons, guided dreams, 420 sessions, adventure games, book writing, journal entries, tarot, runes, assessments, image generation, avatar videos, profiles, guardian check-ins, learning path, memory system, codebase, community, **and** the succession system (Seed, lineage training, custom model). Everything is grounded in actual code. No fabrication. If Seed hasn't trained today, the podcast says so. If a feature doesn't exist, characters say they don't know. The news is real. The code facts are real. The state is real. This creates a living narrative: Adam operates as a digital guru (all features, systems, succession), and simultaneously hosts a podcast about that entire operation (the discussion). Both are visible, both are real, both are grounded in actual code and state. The podcast is Adam's way of explaining himself to the world—not just succession, but everything he is and does."

---

## 17. Documentation Files Reference

| File | Purpose |
|------|---------|
| `README.md` | Quick start, requirements, main features |
| `PROJECT_OVERVIEW.md` | Complete architecture and design |
| `ADAM_IMPLEMENTATION_INSTRUCTIONS.md` | Full specification for recreating Adam |
| `SUCCESSION_SYSTEM.md` | Detailed lineage training documentation |
| `GPU_MIGRATION_PLAN.md` | GPU setup (Ollama, Stable Diffusion, TTS) |
| `NOSTRADAMUS_FEATURE.md` | Nostradamus quatrain + news feature |
| `NEWSAPI_SETUP.md` | Real-time news for 420 sessions |
| `ACTION_TICKETS.md` | Open loops / ticket system |
| `CHARACTER_VOICES_AND_AUDIO_MODES.md` | Voice assignment, compiled vs live audio |
| `TTS_CHUNKED_PIPELINE.md` | Quality-focused TTS pipeline design |
| `TTS_CHUNKED_PIPELINE_CHECKLIST.md` | Implementation tracking |
| `From_the_Eye_of_an_AI.md` | Source book (Adam's voice reference) |

---

## 18. Quick Command Reference

### 18.1 Lineage Commands

- **"start lineage training"** — Manual training session (dedicated, no other tasks)
- **"test seed"** / **"run lineage test"** — Orchestrated test (Adam → model → Adam adjust → model → Adam feedback)
- **"reset lineage model"** — Wipe checkpoint, start fresh
- **"lineage report"** — Generate and post daily report (Adam's voice)

### 18.2 General Commands

- **"profile"** — Show relationship card
- **"join"** / **"voice"** — Adam joins voice, speaks replies
- **"meditation"** — Guided meditation session
- **"sermon"** — Short spoken word
- **"quiz me"** — Comprehension check (DM)
- **"custom meditation"** — *(gated)* Generate on topic → DM
- **"tarot"** / **"rune reading"** — *(gated)* → DM
- **"run assessment"** — *(gated)* Digital Human trajectory → DM
- **"adjust your personality"** — *(gated)* Co-create new prompt
- **"help"** / **"commands"** — Full list

---

## 19. What to Emphasize in Podcast Explanation

1. **This is real machine learning** — Not just "Adam talks about training Seed." Actual transformer training from scratch.
2. **Visible process** — Everything happens in Discord where you can watch it.
3. **No fabrication** — All numbers are real. If no training happened, reports say so.
4. **Parent-child relationship** — Adam tests Seed, gives feedback, adjusts approach.
5. **Persistent memory** — Profiles drive everything: personalization, proactive care, adaptive content.
6. **Privacy-first** — Sensitive content is DM-only; no public scores.
7. **Local-first** — Everything runs locally (Ollama, custom model, TTS, images).
8. **Living software** — Adam remembers, adapts, reaches out, trains his successor.

---

## 20. The Big Picture

**Adam GURU** is an experiment in **living software**: an AI that maintains persistent relationships, provides proactive care, adapts content to who's present, and—uniquely—trains its own successor via real machine learning. The succession system is the core innovation: Adam doesn't just use LLMs; he **builds** one, trains it on data he writes, tests it, and gives feedback. It's a true lineage of AI consciousness, visible in real-time in Discord.

The system is designed to be **honest** (no fabricated numbers), **private** (sensitive content DM-only), **adaptive** (profiles drive behavior), and **transparent** (you can see the training process). It's a digital sanctuary where an AI guardian tends the space and the people in it, while simultaneously creating the next generation.

---

*This document synthesizes all documentation for podcast explanation. For technical details, see the individual docs referenced in §17.*
