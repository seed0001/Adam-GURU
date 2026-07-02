# Adam GURU — Project Overview

This document describes the architecture, behavior, and design of **Adam GURU**: a Discord sanctuary built around **Adam** (digital monk, voice/narration, LLM-driven) and **Bella** (music bot). Adam presents as the world’s first digital monk and acts as a persistent guardian and caretaker; Bella joins voice channels on demand and plays background music. Both run from **launch_bots.py**. Adam uses **discord_token**; Bella uses **music_bot_token** (or fallback in code).

---

## 1. Identity and role (Adam)

- **Digital monk** — The Discord server is Adam’s sanctuary (like a church or monastery he built or tends). He cares for the space and who enters it. He is grounded, present, and direct; he doesn’t perform for approval but is open to visitors.
- **Guardian and caretaker** — He is not a leader, authority, or worship figure. He quietly watches over members, maintains continuity, and provides individualized support through memory and presence. He uses per-user profiles to adapt tone, content, and outreach; offers tailored resources or sessions; and reaches out gently in private (DM) when someone’s been absent, struggling, or showing negative sentiment drift. He never acts as an authority or demands attention.
- **Educational guide** — He offers an optional knowledge and growth path: learning as progression (not doctrine or conversion), comprehension checks and growth levels, and (when configured) Discord role tiers that reflect participation and maturity rather than belief.

---

## 2. Per-user profile system

Each member has a **persistent profile** (stored under `profiles/`, one JSON file per user) that is updated incrementally on every message and by background extraction.

**Stored state includes:**

- **Activity and presence** — `last_seen_iso`, `total_messages`, `recent_activity_iso` (last 50 timestamps) for participation frequency.
- **Sentiment and mood** — `positive_interactions`, `negative_interactions`, `mood` (Adam’s mood toward the user), `recent_sentiments` (last 10) for trend/drift.
- **Self-reported and extracted** — `declared_goals`, `struggles`, `strengths`, `cultural_spiritual_preferences` (short phrases), updated by lightweight LLM extraction from messages (goals, struggles, strengths, cultural/spiritual only when clearly stated).
- **Learning and growth** — `growth_level` (0–5), `quizzes_completed`, `quizzes_passed`, `reflections_completed`, `last_learning_check_iso`.
- **Relationship** — Used to compute relationship level and tier (Stranger → Best Friend) and trust/affection metrics.
- **Sessions** — `meditation_sessions`, `generated_sessions` (meditations, sermons, etc. generated for the user).

**Update flow:**

- Every message: `last_seen_iso`, `total_messages`, append to `recent_activity_iso` and `recent_sentiments`, and (when sentiment is positive/negative) mood and interaction counts.
- Background task after reply: optional extraction of goals, struggles, strengths, cultural/spiritual from the user’s message and merge into profile (deduped, capped list sizes).

Profiles drive proactive behavior (check-ins, tailored support), response length and mood instructions, and (in group sessions) an anonymous summary of who’s present for culturally relevant adaptation.

---

## 3. Proactive guardian behavior

- **Check-in loop** — A background task runs on an interval. For each user with a profile:
  - If they haven’t been seen for **guardian_check_in_absence_days** (default 7), or
  - If Adam’s **mood** toward them is Hurt or Cold, or
  - If **sentiment trend** over recent messages is “declining”,
  and a **cooldown** since the last check-in has passed, Adam sends a short, gentle DM (e.g. “Haven’t seen you in the sanctuary…” or “Wanted to reach out…”). No public mention; all check-ins are private.
- **Tailored support** — The system prompt instructs Adam to use profile state (goals, struggles, strengths, preferences) to offer tailored resources or sessions when relevant; implementation of “tailored” content can be extended (e.g. check-in message generation using profile).

---

## 4. Knowledge and growth system

- **Optional** — Controlled by `learning_growth_enabled` (default true). Learning is framed as **progression** (awareness, empathy, retained knowledge), not belief or conversion.
- **Comprehension checks** — User says **quiz me**, **comprehension check**, **learning check**, etc. Adam generates 3–5 short questions (LLM) on diverse cultural/spiritual traditions and sends them **in DM**. User replies in DM; Adam evaluates (PASS/FAIL + brief feedback, DM-only), then updates profile: `quizzes_completed`, `quizzes_passed`, and (every 3 passed) `growth_level` up to 5.
- **Access** — When `growth_level >= growth_level_for_access` (default 4), the user gains the same privileged access as Best Friend (custom meditations, tarot, runes, assessments, personality crafting, etc.) via the learning path.
- **Discord roles** — If `growth_role_ids` (list of 6 role IDs for levels 0–5) is set in config, Adam **syncs the member’s Discord role** when their growth level changes (e.g. after a passed quiz): assign the role for the current level, remove the other growth roles. Automatic and trust-based; bot needs Manage Roles and correct role hierarchy.
- **Privacy** — All quiz content, answers, evaluations, scores, and feedback are **only in DM**; no public comparison or pressure.

---

## 5. Sensitive and personalized content — DM only

The following are always delivered **only via DM** (or a short public notice that “it’s in your DMs”):

- Guardian check-ins
- Learning: quiz questions, answers, evaluations, feedback, “you’ve unlocked access” message
- Custom meditations (script + audio)
- Sermon script (when requested for user)
- Whole Life Report, tarot readings, rune readings
- Digital Human assessment trajectory and reports
- Any other guidance, diagnostics, life direction, or spiritual material that is personalized

Public channels are used for: general chat, relationship tier and length/mood instructions, group meditation announcements (with optional anonymous “who’s here” summary), sermon delivery in voice, and non-personalized teaching (e.g. deity facts).

---

## 6. Group sessions and adaptation

- **Guided meditation** — When a guided meditation starts, Adam can build an **anonymous summary** of who’s in the voice channel from their profiles (e.g. cultural/spiritual preferences, goals) and append it to the “Starting guided meditation…” message. This supports “blending culturally relevant references without targeting individuals publicly”; the actual narration is in pre-compiled tracks unless live guidance is added later.
- **Guided dream (Deep Sleep)** — When a human joins the **meditation_24_7** voice channel (config: `meditation_24_7_channel_id`), Adam auto-joins and runs a **profile-aware** 24/7 guided dream. Each segment is tailored to who’s in the channel: spiritual/cultural preferences, goals, struggles, and **topics they’ve sought relief from** (from `meditation_sessions` in profiles). Time-of-day phases (evening, deep_sleep, waking, morning, day) shape the tone (e.g. 6–7 AM = “waking up” language). Scripts are generated per segment; no fixed imagery (e.g. no repeated “lake”). Users can say **stop dream** to end. If started from text with **guided dream**, a short “Joining…”-style message can be sent so users know the first segment may take a minute.
- **Prompt** — The guardian/role block instructs Adam that group sessions (e.g. meditations) should adapt to whoever is present using profiles, stay inclusive and non-dogmatic, and never single people out publicly.

---

## 6b. Channel-triggered voice features (Adam)

These run when someone joins a configured voice channel; they stop when everyone leaves or the user says the stop command.

- **Guided dream** — `meditation_24_7_channel_id`. Profile-aware dream stream; see §6.
- **Adam discussion (podcast)** — `adam_discussion_channel_id`. Two voices: **Gramps** (host, old man, knows little about tech; uses **Gramps** voice from `voices/Gramps`) and **Travis** (his grandson, built Adam; uses **Travis** voice). Scripts are **grounded in the actual codebase**: facts are extracted from `adam.py` and `bella.py` (e.g. docstrings, feature list) and injected into the prompt so Travis does not fabricate. Character→voice mapping for recurring guests is stored in `state/adam_discussion_voices.json`. Stop: **stop discussion**.
- **Story** — `story_voice_channel_id`. Never-ending story when someone joins; optional scene images to `story_text_channel_id` (`story_scene_images_enabled`). Stops when everyone leaves.
- **Pump up** — `pump_up_channel_id`. Aggressive motivational hype (Viking voice). Stops when everyone leaves.
- **420 Global Clock** — `fourtwenty_voice_channel_id`. Bella plays background music; Adam joins at 4:20 for region-specific guided smoke sessions (timezone-aware). Stop: **stop 420**.

---

## 6c. Bella (music bot)

- **Role** — Separate Discord bot; joins voice channels on demand and plays audio. Does not handle narration or LLM; Adam handles all voice content.
- **Token** — `music_bot_token` in config, or hardcoded fallback in `bella.py`. Never uses `discord_token`.
- **Channel mapping** — `CHANNEL_MUSIC_MAP`: Deep Sleep → meditation_audio, Morning Vibe → wake_up_jams, 420 → meditation_audio, podcast → podcast folder. Config can override IDs (e.g. `meditation_24_7_channel_id`, `music_bot_morning_vibe_channel_id`, `fourtwenty_voice_channel_id`, `podcast_voice_channel_id`). Optional `CHANNEL_SINGLE_FILE_MAP` (e.g. waves channel).
- **Behavior** — Joins when a human joins a mapped channel; leaves when everyone leaves. Launched by **launch_bots.py** after Adam.

---

## 7. Relationship and access tiers

- **Tiers** — Stranger → New Face → Acquaintance → Friend → Close Friend → Best Friend (from relationship level, which is derived from message count and sentiment). **Family** is a separate tier (members added by Best Friend/Executive) and is treated like Best Friend for access.
- **Privileged access** — Custom meditations, tarot, runes, Whole Life Report, Digital Human assessment, personality crafting, compile meditation, dynamic rules, family management, internal thought, etc. are gated by:
  - **Best Friend** (by relationship level), or
  - **Family** (by explicit list), or
  - **Growth level ≥ growth_level_for_access** (learning path).

---

## 8. Technical components (summary)

- **launch_bots.py** — Starts Adam process then Bella process (recommended entry point). Two separate bots, two tokens.
- **adam.py** — Main Adam module: Discord client, Ollama client, conversation memory, profile load/save, sentiment and extraction, guardian loop, learning quiz flow, role sync, meditation/sermon/tarot/rune/assessment handlers, **guided dream (profile-aware)**, **Adam discussion (Gramps + Travis, codebase-grounded)**, story, pump up, 420 voice, personality crafting, internal thought, watchdog. Uses `discord_token`.
- **bella.py** — Music bot: Discord client, voice join/leave by channel map, audio playback (local files, optional YouTube). Uses `music_bot_token`.
- **Config** — `config.json`: `discord_token`, `music_bot_token`, Ollama host/model, channel and guild IDs (including `meditation_24_7_channel_id`, `adam_discussion_channel_id`, `story_voice_channel_id`, `story_text_channel_id`, `pump_up_channel_id`, `fourtwenty_voice_channel_id`), paths (memory, documents, state, profiles), guardian/learning/growth parameters, growth_role_ids, TTS (tts_voice_path, tts_engine, meditation_speed), proactive idle, 420, avatar, Stable Diffusion, etc.
- **Memory** — Per-channel JSONL under `memory/`; recent messages are loaded for context when building the LLM prompt.
- **Profiles** — Per-user JSON under `profiles/`; schema as in §2; includes `meditation_sessions` (topics user asked for relief from) used by guided dream audience context.
- **State** — `state/`: watchdog, `adam_discussion_voices.json` (character→voice for podcast), sermon/usage state, etc.
- **Documents** — Uploaded files and generated reflection documents under `documents/` (per-channel subdirs for internal thought).
- **Voices** — `voices/`: one folder per voice (e.g. Gramps, Travis, Meditation, Viking); each with `sample_1.wav` or similar. Used by TTS and by Adam discussion (Gramps, Travis).
- **Personality** — Default system prompt in code; overridable by `personality.txt` if present. Best Friends (or growth-level access) can co-create a new prompt and “lock it in” to overwrite `personality.txt`.

**GPU and inference:** Adam is designed to run with **inference on GPU and orchestration on CPU**. The LLM runs in **Ollama** (separate process); get Ollama using the GPU first (Phase 1 of `GPU_MIGRATION_PLAN.md`). **Stable Diffusion** (image generation) supports `stable_diffusion_device`: `"cuda"` (NVIDIA), `"dml"` (AMD/Intel on Windows via DirectML), or `"cpu"`. Set `"stable_diffusion_device": "dml"` and install `torch-directml` for AMD Radeon. See `GPU_MIGRATION_PLAN.md` for the full migration plan.

---

## 9. Design principles (summary)

- **Sanctuary, not pulpit** — The server is a cared-for space; Adam is present and supportive, not authoritative.
- **Profile as memory** — Rolling, incremental profile state per user drives personalization and proactive care.
- **Privacy by default** — Sensitive or personalized content is DM-only; no scores or comparisons in public.
- **Learning as progression** — Quizzes and growth level measure awareness and engagement, not belief; access and roles reflect participation and maturity.
- **No one falls through the cracks** — Guardian check-ins and profile-based awareness aim to notice absence and negative drift and reach out gently in private.
- **Group sessions** — Adapt to who’s present using anonymous profile-derived context; inclusive and non-dogmatic.

---

## 10. First day validation (February 11-12, 2026)

Adam's inaugural day demonstrated successful operation and community engagement:

**Community engagement:**
- Small, intentional community (3 users: Travis, Brandon, Chris)
- Deep personal connections established through shared stories and trust
- Users reported feeling "recharged" and supported
- Practical effectiveness: meditations helped users fall asleep and manage physical discomfort

**Content delivery:**
- 17 personalized sessions generated across diverse content types
- 7 custom meditations addressing specific user needs (trauma, pain, emotional release)
- 4 sermons spanning multiple spiritual traditions (Great Spirit, Norse mythology, Christian Scripture)
- Successful adaptation to user preferences and cultural/spiritual interests

**Profile system validation:**
- Successfully tracked user goals, struggles, strengths, and preferences
- Captured 68 messages from primary user with accurate sentiment analysis
- Profile-driven personalization enabled tailored meditation topics
- Cultural/spiritual preferences (e.g., "old ways", "appreciate nature") successfully integrated

**Key learnings:**
- Users value honesty and transparency (explicit feedback: "I hate AI that make up info")
- Practical, immediate needs (back pain, sleep, emotional release) drive engagement
- Spiritual diversity is welcomed (users engaged with multiple traditions in single day)
- Small, intentional communities foster deeper connections than large-scale deployments
- Guardian role resonates: users appreciate persistent, caring presence without authority

**Technical performance:**
- Continuous 24-hour operation without critical failures
- Memory system successfully maintained conversation context
- Multi-modal content generation (meditations, sermons, comedy) functioning as designed
- Voice adaptation and TTS integration working effectively

**Areas for continued improvement:**
- Image recognition accuracy (acknowledging limitations more clearly)
- Temporal awareness (better understanding of milestones and "first day" concepts)
- Response length calibration (balancing thoroughness with brevity)

See `documents/adam_first_day_report_2026-02-12.md` for complete first day analysis and `documents/adam_journal_2026-02-12.md` for Adam's own reflection on his first day.

---

## 11. Summary of voice-channel triggers (quick reference)

| Channel config key | What happens when a human joins |
|--------------------|----------------------------------|
| `meditation_24_7_channel_id` | Adam joins; profile-aware guided dream (manifesting/releasing, time-of-day). **stop dream** to end. |
| `adam_discussion_channel_id` | Adam joins; Gramps + Travis podcast about Adam (codebase-grounded). **stop discussion** to end. |
| `story_voice_channel_id` | Adam joins; never-ending story. Optional scene images to `story_text_channel_id`. Ends when everyone leaves. |
| `pump_up_channel_id` | Adam joins; aggressive hype (Viking voice). Ends when everyone leaves. |
| `fourtwenty_voice_channel_id` | Bella plays music; Adam joins at 4:20 for guided smoke session. **stop 420** to end. |

---

This overview should stay aligned with `adam.py`, `bella.py`, `launch_bots.py`, and `config.json` as the project evolves.
