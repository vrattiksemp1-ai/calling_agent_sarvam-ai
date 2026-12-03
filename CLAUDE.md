# CLAUDE.md

Guidance for Claude Code working in this repo. README.md covers setup, API and architecture; this file records what is not obvious from the code.

## Commands

- Run: `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8021` (or `.\scripts\run_dev.ps1`), then http://localhost:8021
- Tests: `python -m pytest -q` (needs Python 3.12, same as the Dockerfile; 3.10 fails importing `backend.main`)
- Docker: `docker compose up --build`

## Speech providers

Speech (STT/TTS) is chosen per call/upload: `sarvam` (paid) or `bhashini` (free, proof-of-concept use only per Bhashini). The user prefers Bhashini; do not route work to Sarvam or an LLM to fix Bhashini output.

### Bhashini credentials (Udyat portal)

- The Udyat page shows two keys. **INFERENCE** -> `BHASHINI_INFERENCE_API_KEY`. **UDYAT KEY** is an account key, not a service ID; the old ULCA config endpoint rejects it ("Error in fetching ulcaApiKey").
- So use direct mode: inference key + `BHASHINI_ASR_SERVICE_ID` + `BHASHINI_TTS_SERVICE_ID` (config call skipped).
- `BHASHINI_ASR_SERVICE_ID=bhashini/bodhan/asr-transcribe-core`: most accurate on Gujarati calls (compared Dec 2026 with ai4bharat conformer multilingual, bodhan flex, IITM wav2vec). One service ID serves every language; it also handles `hi` (native Devanagari). Not yet tested on English phone calls.
- `BHASHINI_TTS_SERVICE_ID=Bhashini/IITM/TTS` (verified for gu).
- Gujarati ASR model list: POST `https://meity-auth.ulcacontrib.org/ulca/apis/v0/model/search` with `{"task":"asr","sourceLanguage":"gu",...}` (gives names, not service IDs; probe IDs against the inference URL, invalid ones return "Invalid Service Id").

## File transcription (Transcription page, Bhashini path)

Pipeline in `backend/transcription/bhashini_diarized.py`:

1. ffmpeg -> 16 kHz mono WAV.
2. Diarization in 2-minute windows (Bhashini fails above ~2 min), stitched across windows. Speaker labels are unreliable on files longer than 2 minutes.
3. `fill_gaps`: diarization leaves clear speech assigned to nobody (lost "હા"); `audio_prep.loud_regions` finds loud stretches and each uncovered one becomes its own span for the nearest speaker. Do not merge gaps into neighbour spans (that lost the word again).
4. ASR per span in one file language (chosen on upload, or auto-detected once). Never detect per segment with an English fallback: that sent Gujarati clips to the English model (the original "wrong words" bug).
5. Per-segment switch gu<->hi only when segment >= 4 s and detection >= 0.99 (2 s clips were misdetected, e.g. Assamese 0.47).
6. `script_fix.py`: ASR writes English words in Gujarati/Devanagari script. Order: glossary `corrections` (names/recurring mistakes) -> echo-word removal ("ઇમેજ વિમેજ" -> "ઇમેજ") -> English words in English (glossary `english`, else Bhashini transliteration + `pyspellchecker` frequency >= 5e-7 + round-trip back to the same Gujarati word; glossary `keep` blocks common Gujarati words like હવે/તમે/દિવસ).

Rules from the user:

- **Never remove lines.** Every detected span is transcribed; no junk/overlap filters. Short lines may contain the other speaker's words because recordings are mono; the real fix is dual-channel recording.
- English words in English, Gujarati in Gujarati, Hindi in Devanagari.
- No padding on ASR slices (0.2 s pulled the other speaker's "ઓકે" into turns).

Fix recurring mistakes in `config/transcript_glossary.json` (`corrections`, `english`, `keep`), not in code.

Speaker names: `POST /api/transcriptions/{id}/speakers {"names": {"1": "Meet"}}` re-renders the text and rewrites the .txt. Jobs are in memory only, so renaming fails after a restart.

### Long files

Measured on a synthetic 2-hour WAV: `loud_regions` streams frames (6.5 MB, ~47 s); keep it streaming, Render instances are small. A real 2-hour Bhashini run is untested (~80 diarization windows + thousands of ASR/detection calls; free-tier rate limits unknown).

## Testing without the full suite

When only Python 3.10 is available, run individual tests by loading the module directly; `tests/test_script_fix.py` and the pure helpers in `bhashini_diarized.py` / `audio_prep.py` import without `backend.main`.

## Do not commit

`.env`, client call recordings (`*.mp4` etc. in the repo root), `storage/`.
