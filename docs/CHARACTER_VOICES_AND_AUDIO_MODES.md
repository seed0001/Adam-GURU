# Character Voices and Audio Modes

## The problem

Characters in the podcast (Gramps, Travis, guests like Mistral) need **stable, distinct voices**. If the system picks randomly from a pool that includes the host, Gramps’s voice can be reused for a guest, which breaks the illusion of multiple people.

## Character roster (what we did)

- **Host voices are reserved:** Gramps and Travis are fixed. Their voice paths are never used for anyone else.
- **Guest voice pool:** Only guest-appropriate voices (e.g. Chris, Hope, Meditation) are used for guests. Gramps and Travis are excluded from that pool.
- **Canonical mapping:** In `config.json` you can pin a character to a voice:
  ```json
  "podcast_character_voices": { "Mistral": "Chris" }
  ```
  So Mistral always gets Chris, never Gramps or Travis.
- **Male guest pool:** Default is `["Chris"]` (no longer includes Gramps/Travis). Add more male guest voices as needed.
- **Persistence:** First time a guest gets a voice, it’s saved in `state/adam_discussion_voices.json` so returning guests keep the same voice.

---

## Individual bots vs compiled stream

You asked: *What would it look like if they were individual bots taking turns? Could we compile that into an audio stream or would it be like a live response?*

### Option A: Individual bots (live, turn-taking)

**Idea:** Each character is a separate bot (or separate process) in the same voice channel. When it’s “Gramps’s turn,” only the Gramps bot speaks; when it’s “Mistral’s turn,” only the Mistral bot speaks.

**What it looks like:**

- Multiple Discord bots (or one bot with multiple “personas” that each have their own voice connection—which Discord doesn’t really support; so in practice you’d have **multiple bot tokens**, one per character).
- A “director” or script that decides whose turn it is and sends the next line to the right bot.
- Each bot joins the same VC and plays its TTS when prompted.

**Pros:**

- Truly live: no pre-generation. You could even do live LLM calls per turn (Gramps bot calls Ollama for Gramps, Mistral bot calls Ollama for Mistral).
- Feels like a live show: turns can be slightly variable, pauses, etc.

**Cons:**

- Discord only allows **one** bot to be speaking in a channel at a time (one audio stream). So you can’t have two bots playing audio at the same time. They’d have to **take turns**: Bot A plays → finishes → Bot B plays → finishes → etc. So it’s “live” in the sense of *reactive*, but still one speaker at a time.
- You need either multiple bot accounts (one per character) or one bot that **switches voice per segment** (what you’re doing now). If it’s one bot switching voice, that’s exactly “compile a script and play it” — which is Option B.

So “individual bots” in Discord really means: **one bot per character, each playing its line when the director says so**. That’s still a **sequential** audio stream (A then B then A then B…), not overlapping.

**Verdict:** You can implement “individual bots” as multiple bot tokens and a director that sends “say this line” to the right bot. The result is **live, turn-by-turn audio** — same ordering as a compiled stream, but generated and played one turn at a time.

---

### Option B: Compiled audio stream (what you have now)

**Idea:** Generate the full script (Gramps: …, Guest: …). For each line, run TTS with the correct character voice, then concatenate all segments (with optional silence between turns) into **one** audio file. Play that file in VC.

**What it looks like:**

- One bot.
- Script → parse by speaker → TTS per segment with correct voice → FFmpeg concat → single MP3/WAV → play in VC.

**Pros:**

- Single stream, no coordination between bots. No risk of two bots talking over each other.
- You can add silence, crossfades, or music between segments.
- Easy to save the episode as one file (podcast episode).
- One token, one connection, simpler ops.

**Cons:**

- Not “live” in the sense of real-time generation. You wait for the full (or chunked) generation, then play. For a pre-scheduled podcast that’s fine.

**Verdict:** **Compiled stream** = one continuous audio file built from segments. That’s what the current Adam discussion pipeline does. It’s the right model for “podcast episode” or “scheduled segment.”

---

## Can we compile that into an audio stream or would it be like a live response?

- **Compiled stream:** Yes. You already do this: script → segments → TTS per character → concat → one file → play. That *is* a compiled audio stream.
- **Live response:** That would be “one turn at a time”: generate Gramps line → play → generate Mistral line → play. Same order, but no single pre-built file. You can do that with one bot (generate + play per segment) or with multiple bots (each bot plays when it’s their turn).

So:

- **Compiled** = one big (or chunked) file, built in advance or in one run, then played. ✅ You have this.
- **Live** = generate and play turn-by-turn; no single file until you optionally record it. ✅ Possible with the same character roster and voice assignment; only the control flow changes (per-turn generation + play instead of generate-all-then-concat-then-play).

If you want to move to a “live” feel, the next step is: keep the same character → voice roster, but instead of building one MP3 and playing it, you’d **for each segment** generate TTS for that speaker, play it in VC, then generate the next segment and play it. Same voices, same script format, different scheduling (turn-by-turn play).
