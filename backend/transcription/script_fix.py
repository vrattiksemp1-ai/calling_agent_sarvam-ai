"""Write English words in English in Bhashini transcripts (free services only).

Bhashini ASR writes every word in the script of the ASR language, English ones
included ("ગોલ્ડ રેટ", "ફોર્ટીન કેટીમાં"). Each Gujarati/Devanagari word is
decided once per file:

  1. glossary ``english`` map  -> that English spelling (domain terms);
  2. glossary ``keep`` list    -> stays as it is (common Gujarati/Hindi words);
  3. otherwise automatic: Bhashini transliteration gives Latin candidates; a
     candidate is used only if it is a real English word (offline dictionary)
     AND transliterating it back gives the same word ("gold" -> "ગોલ્ડ").
     That round trip rejects Gujarati words that merely look like English
     ("હવે" -> "have" -> "હેવ").

ASR glues Gujarati/Hindi postpositions onto English words ("રેટને",
"કેટીમાં"), so the word is also tried without them: "rate ને", "KT માં".
Tested Dec 2026 on a Gujarati jewellery call; words not decided stay as ASR
wrote them, so this step never removes speech.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from backend.transcription.models import Segment, language_of_text
from backend.utils.logging import get_logger

logger = get_logger(__name__)

GU_TO_DEVA = 0x0A80 - 0x0900
SCRIPTS = {"gu": re.compile(r"[઀-૿]+"), "hi": re.compile(r"[ऀ-ॿ]+")}
SUFFIXES = {
    "gu": ("માં", "નું", "નો", "ની", "ના", "ને", "થી", "વાળા"),
    "hi": ("में", "का", "की", "के", "को", "से", "वाला"),
}
# pyspellchecker word_usage_frequency. Measured Dec 2026: real English in calls
# >= 8.7e-7 (saturday, calculation); Gujarati "દિવસ" -> "divas" was 1.4e-7.
MIN_ENGLISH_FREQUENCY = 5e-7


def _gu_to_deva(word: str) -> str:
    return "".join(chr(ord(c) - GU_TO_DEVA) if 0x0A80 <= ord(c) <= 0x0AFF else c for c in word)


def _norm(word: str) -> str:
    """Spelling variants ASR and transliteration disagree on (long/short vowels, nasal)."""
    table = str.maketrans({"ી": "િ", "ૂ": "ુ", "ં": "", "ૉ": "ો", "ई": "इ", "ी": "ि", "ू": "ु", "ं": "", "ँ": ""})
    return word.translate(table)


@lru_cache(maxsize=4)
def load_glossary(path: str) -> tuple[dict[str, str], frozenset[str], dict[str, str]]:
    """(english map, keep words, corrections) with Devanagari twins of Gujarati keys."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("transcript glossary not readable: %s", path)
        return {}, frozenset(), {}
    english = dict(data.get("english") or {})
    english.update({_gu_to_deva(k): v for k, v in english.items()})
    keep = set(data.get("keep") or [])
    keep.update(_gu_to_deva(w) for w in list(keep))
    corrections = dict(data.get("corrections") or {})
    return english, frozenset(keep), corrections


_MARKS = re.compile(r"[ઁ-ઃ઼-્ऀ-ःऺ-ॏ]")
_ECHO_START = {"વ", "બ", "व", "ब"}  # Gujarati and Devanagari va, ba
_WORD = re.compile(r"[઀-૿ऀ-ॿ]+")


def _tail(word: str) -> str:
    """Word without its first akshara (letter + its vowel signs)."""
    i = 1
    while i < len(word) and _MARKS.match(word[i]):
        i += 1
    return word[i:]


def drop_echo_words(text: str) -> str:
    """Remove echo reduplication: "ઇમેજ વિમેજ" -> "ઇમેજ", "चाय वाय" -> "चाय"."""
    words = text.split()
    out: list[str] = []
    for w in words:
        prev = out[-1] if out else ""
        if (
            prev
            and w != prev
            and w[:1] in _ECHO_START
            and _WORD.fullmatch(w)
            and _WORD.fullmatch(prev)
            and len(_tail(w)) >= 2
            and _tail(w) == _tail(prev)
        ):
            continue
        out.append(w)
    return " ".join(out)


@lru_cache(maxsize=1)
def _dictionary():
    from spellchecker import SpellChecker

    return SpellChecker()


def is_english_word(word: str) -> bool:
    spell = _dictionary()
    return word.isascii() and word.isalpha() and word in spell and spell.word_usage_frequency(word) > MIN_ENGLISH_FREQUENCY


class ScriptFixer:
    def __init__(self, client, glossary_path: str):
        self._client = client  # BhashiniClient (transliterate)
        self._glossary_path = glossary_path

    async def _auto(self, words: list[str], lang: str) -> dict[str, str]:
        """Automatic English detection for words not in the glossary."""
        if not words:
            return {}
        forward = await self._client.transliterate(words, lang, "en", 5)
        candidates = {w: [c.lower() for c in forward.get(w, []) if is_english_word(c.lower())] for w in words}
        pool = sorted({c for cs in candidates.values() for c in cs})
        back = await self._client.transliterate(pool, "en", lang, 3) if pool else {}
        found = {}
        spell = _dictionary()
        for w, cs in candidates.items():
            passing = [c for c in cs if any(_norm(b) == _norm(w) for b in back.get(c, []))]
            if passing:  # most common English word wins: "gram" over "grams"
                found[w] = max(passing, key=spell.word_usage_frequency)
        return found

    async def english_map(self, words: set[str], lang: str) -> dict[str, str]:
        """word as ASR wrote it -> replacement text ("રેટને" -> "rate ને")."""
        english, keep, _ = load_glossary(self._glossary_path)

        def options(w: str) -> list[tuple[str, str]]:
            return [(w, "")] + [(w[: -len(x)], x) for x in SUFFIXES[lang] if w.endswith(x) and len(w) > len(x) + 1]

        result: dict[str, str] = {}
        pending: list[str] = []
        for w in words:
            opts = options(w)
            hit = next(((b, x) for b, x in opts if b in english), None)
            if hit:
                result[w] = f"{english[hit[0]]} {hit[1]}".strip()
            elif not any(b in keep for b, _ in opts):
                pending.append(w)
        auto = await self._auto(sorted({b for w in pending for b, _ in options(w)}), lang)
        for w in pending:
            hit = next(((b, x) for b, x in options(w) if b in auto), None)
            if hit:
                result[w] = f"{auto[hit[0]]} {hit[1]}".strip()
        return result

    async def fix(self, segments: list[Segment]) -> list[Segment]:
        _, _, corrections = load_glossary(self._glossary_path)
        for seg in segments:
            seg.text = drop_echo_words(" ".join(corrections.get(w, w) for w in seg.text.split()))
        for lang, pattern in SCRIPTS.items():
            words = {w for s in segments for w in pattern.findall(s.text)}
            if not words:
                continue
            try:
                mapping = await self.english_map(words, lang)
            except Exception:  # noqa: BLE001 - best effort; keep ASR text
                logger.warning("script_fix failed for %s", lang, exc_info=True)
                continue
            logger.info("script_fix lang=%s words=%s english=%s", lang, len(words), len(mapping))
            for seg in segments:
                seg.text = pattern.sub(lambda m: mapping.get(m.group(0), m.group(0)), seg.text)
        for seg in segments:
            seg.language = language_of_text(seg.text)  # "okay sure" is now English
        return segments
