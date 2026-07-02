# Chunked TTS Pipeline — Design Doc

**Goal:** Make local TTS sound stable and reliable without premium APIs. **Save voices:** avoid episodes (and voice quality) being killed by stutters, prosody glitches, chipmunk drift, or outright synthesis failure.

---

## Why chunk-by-chunk with a quality gate?

Most TTS engines can synthesize a whole block in one shot, but long chunks increase the chance of:

- Stutters and repeated syllables  
- Weird prosody or runaway pauses  
- “Chipmunk” drift or pitch instability  
- Outright failure (no audio or crash)

**Smaller chunks** let you:

- Detect and **retry only what’s broken**  
- Keep good chunks and replace bad ones  
- Use cheap signal-based QA (no ASR required for MVP)

Pipeline: **render → validate → keep/retry → concatenate.**

---

## High-level pipeline

1. **Take the script** (per speaker, or full script parsed by speaker).
2. **Split into units** — sentence / clause / ~8–20 words.
3. **For each unit:**
   - Sanitize text (remove markdown, weird punctuation).
   - Synthesize audio for that unit.
   - Run a quick QA scan.
   - **If pass** → append to episode audio.
   - **If fail** → retry (altered text, different speed, or fallback voice).
4. **Stitch** all units with micro-crossfades so seams aren’t audible.

---

## Components

### 1. Chunker

- **Input:** Raw text (one speaker’s line).
- **Output:** List of chunks (sentence or clause, hard cap ~8–20 words).
- **Rules:**
  - Prefer sentence boundaries (`. ` `! ` `? `).
  - Then clause boundaries (`,` `;` `—`).
  - Hard cap: max words per chunk (e.g. 20) to avoid oversized units.
  - Optional: min chunk size so we don’t over-fragment (e.g. ~2 sentences per chunk if the voice sounds too start-stop).

**Sweet spot:** Phrases (comma-separated) or ~2 sentences per chunk.

### 2. Sanitizer

- Strip markdown (`*bold*`, `_italic_`, `` `code` ``).
- Normalize punctuation (e.g. `…` → `...`, smart quotes → straight).
- Remove or replace characters that break the engine.
- Optional: acronym expansion, pronunciation hints (engine-specific).

**Runs before** each chunk is sent to TTS.

### 3. Renderer

- Existing local TTS (LuxTTS / XTTS) per chunk.
- Same voice for the whole speaker turn; fallback voice only on retries if configured.

### 4. QA scan (MVP: signal-only)

Fast checks (no ASR):

| Check            | What to do |
|------------------|------------|
| **Silence**      | If silent gap > X s (e.g. 1.2 s) inside the chunk → fail. |
| **Duration**     | Expected duration from word count; if way too short or too long → fail. |
| **Clipping**     | Amplitude hits max too often → distorted → fail. |
| **Energy profile**| Odd ramp up/down (e.g. engine loop artifact) → fail. |

**Stronger (later):** ASR round-trip — run speech-to-text on the chunk, compare to input text; if similarity below threshold → fail and re-render.

### 5. Retry strategy (staged)

When a chunk fails QA:

1. **Same voice, same params** — retry once.
2. **Same voice, slower speed** (e.g. 0.9×) — retry.
3. **Rewrite** — simplify (drop parentheticals, shorten), then retry.
4. **Fallback voice** — more stable voice if configured.
5. **Give up** — mark “needs human review” or skip chunk (log and continue).

### 6. Stitch

- **Input:** List of WAV paths (per speaker segment, or global).
- **Process:** Concatenate with a short crossfade (e.g. 10–30 ms, default 20 ms) between chunks.
- **Optional:** Add very quiet room tone under the whole thing for continuity.

**Without crossfade:** Raw WAV concatenation can produce clicks or unnatural breaks. Crossfade removes seams.

---

## Where this runs in Adam GURU

| Use case                    | Current behavior                         | With chunked pipeline                    |
|----------------------------|------------------------------------------|------------------------------------------|
| **Adam discussion podcast**| One big script → parse by speaker → TTS per segment (already chunked by `_split_text_for_tts`) → concat. | Same parse by speaker; **per-segment** use chunker → sanitize → render → QA → retry → stitch with crossfade. |
| **Story voice**            | Short segments (2–4 sentences).          | Optional: run same sanitize → QA → retry on each segment. |
| **Sermons / meditation**   | Long text, chunked by char limit.        | Optional: sentence/clause chunking + QA + crossfade. |

**First target:** Adam discussion podcast (`_generate_adam_discussion_audio_file`). Enable via config (e.g. `tts_chunked_pipeline_enabled`) so we can A/B test.

---

## Config (proposed)

```json
"tts_chunked_pipeline_enabled": true,
"tts_chunked_max_words": 20,
"tts_chunked_crossfade_ms": 20,
"tts_chunked_qa_max_silence_sec": 1.2,
"tts_chunked_qa_min_duration_ratio": 0.3,
"tts_chunked_qa_max_duration_ratio": 3.0
```

- **tts_chunked_pipeline_enabled:** Use chunked pipeline for podcast (and optionally other long-form) TTS.
- **tts_chunked_max_words:** Hard cap words per chunk.
- **tts_chunked_crossfade_ms:** Crossfade between chunks (ms).
- **tts_chunked_qa_***:** QA thresholds (silence, duration bounds).

---

## MVP scope (minimal “save voices” version)

1. **Chunker** — Sentence splitter + max words per chunk.  
2. **Sanitizer** — Strip markdown, normalize punctuation.  
3. **Renderer** — Existing local TTS per chunk.  
4. **QA** — Silence check + duration bounds only.  
5. **Stitch** — Concatenate with 20 ms crossfade (e.g. via ffmpeg).

No ASR, no energy profile yet. Staged retries: same voice retry once, then slower speed once, then keep or skip and log.

---

## Out of scope (for later)

- ASR round-trip clarity check.  
- Energy-profile QA.  
- Room tone.  
- Machine “text preprocessor” model (acronyms, pronunciation hints).  
- Per-chunk fallback voice selection (beyond one optional fallback).

---

## File / code layout

- **Chunker:** Reuse/enhance `_split_text_for_tts` or add `_chunk_text_for_tts_sentences(text, max_words)`.
- **Sanitizer:** New `_sanitize_text_for_tts(text)`.
- **QA:** New `_qa_tts_chunk(wav_path, word_count, sample_rate, ...)` → bool.
- **Stitch:** New `_concat_wavs_with_crossfade(paths, crossfade_ms, out_path)` (ffmpeg or numpy).
- **Pipeline:** New `_generate_tts_chunked(text, voice_path, ...)` used when `tts_chunked_pipeline_enabled`; called from `_generate_adam_discussion_audio_file` per segment.

---

## Success criteria (“save voices”)

- Fewer full-episode failures: bad chunks are retried or skipped instead of killing the whole file.  
- Fewer audible glitches: silence and duration QA catch obvious failures.  
- No new seams: crossfade makes chunk boundaries inaudible.  
- Same voice character: one voice per speaker; retries use same voice (or one fallback) so the show still sounds consistent.
