# Chunked TTS Pipeline — Implementation Checklist

Use this to track progress. Goal: **save voices** — stable local TTS, no episode-killing glitches.

---

## Design & config

- [x] Design doc: `docs/TTS_CHUNKED_PIPELINE.md`
- [ ] Config keys in `config.json`: `tts_chunked_pipeline_enabled`, `tts_chunked_max_words`, `tts_chunked_crossfade_ms`, `tts_chunked_qa_max_silence_sec`, `tts_chunked_qa_min_duration_ratio`, `tts_chunked_qa_max_duration_ratio`
- [ ] Load config in `adam.py` and wire defaults

---

## Chunker

- [ ] Sentence/clause splitter (prefer `.` `!` `?` then `,` `;` `—`)
- [ ] Hard cap: max words per chunk (e.g. 20)
- [ ] Function: `_chunk_text_for_tts_sentences(text, max_words)` or extend `_split_text_for_tts` with word-bound option

---

## Sanitizer

- [ ] Strip markdown: `*` `_` `` ` `` (bold, italic, code)
- [ ] Normalize punctuation: `…` → `...`, smart quotes → straight
- [ ] Function: `_sanitize_text_for_tts(text)` used before every TTS call in pipeline

---

## QA (signal checks)

- [ ] Silence check: detect gap > `tts_chunked_qa_max_silence_sec` inside chunk → fail
- [ ] Duration bounds: expected duration from word count; if actual < min_ratio or > max_ratio → fail
- [ ] Function: `_qa_tts_chunk(wav_path, word_count, sample_rate, opts)` → pass/fail
- [ ] (Later) Clipping check
- [ ] (Later) Energy profile / ASR round-trip

---

## Retry strategy

- [ ] Retry 1: same voice, same params
- [ ] Retry 2: same voice, slower speed (e.g. 0.9×)
- [ ] Retry 3: simplify text (drop parentheticals), retry
- [ ] (Optional) Fallback voice
- [ ] After max retries: skip chunk and log (or mark “needs review”)

---

## Stitch

- [ ] Concatenate WAVs with crossfade (e.g. ffmpeg `acrossfade` or custom)
- [ ] Function: `_concat_wavs_with_crossfade(paths, crossfade_ms, out_path)` → single WAV
- [ ] Use `tts_chunked_crossfade_ms` (default 20 ms)

---

## Integration

- [ ] New internal: `_generate_tts_chunked(text, voice_path, speed_override, speaker_label)` → single WAV path or None
- [ ] In `_generate_adam_discussion_audio_file`: when `tts_chunked_pipeline_enabled`, use chunked pipeline per segment instead of `_split_text_for_tts` + raw concat
- [ ] Keep existing path when flag off (no behavior change by default)
- [ ] Cleanup: delete temp chunk WAVs after stitch

---

## Testing & rollout

- [ ] Run one full podcast with pipeline on; compare to pipeline off (no crashes, no obvious seams)
- [ ] Confirm QA fails bad chunks and retries/skips as expected
- [ ] Document in README or config comment how to enable and tune

---

## Later (not MVP)

- [ ] ASR round-trip for failed/sampled chunks
- [ ] Clipping and energy-profile QA
- [ ] Room tone
- [ ] Story voice / sermons using same pipeline
