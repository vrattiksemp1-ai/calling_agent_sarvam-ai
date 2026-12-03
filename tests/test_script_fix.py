"""English words in English for Bhashini transcripts (glossary + transliteration)."""

from __future__ import annotations

import asyncio
import json

from backend.transcription.models import Segment
from backend.transcription.script_fix import ScriptFixer


class _Xlit:
    """Fake Bhashini transliteration: Gujarati -> Latin and back."""

    FORWARD = {"હવે": ["havey", "have"], "ટીમ": ["team"], "કેટેગરી": ["category"], "ડેટાબેઝ": ["database"]}
    BACK = {"have": ["હેવ"], "team": ["ટીમ"], "category": ["કેટેગરી"], "database": ["ડેટાબેઝ"]}

    async def transliterate(self, words, source, target, suggestions=5):
        table = self.FORWARD if target == "en" else self.BACK
        return {w: table.get(w, []) for w in words}


def _fixer(tmp_path, english=None, keep=None):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"english": english or {}, "keep": keep or []}, ensure_ascii=False), encoding="utf-8")
    return ScriptFixer(_Xlit(), str(path))


def _fix(fixer, *texts):
    segs = [Segment(i, i + 1, "a", t, "gu") for i, t in enumerate(texts)]
    return asyncio.run(fixer.fix(segs))


def test_glossary_and_suffix_split(tmp_path):
    fixer = _fixer(tmp_path, english={"રેટ": "rate", "કેટી": "KT", "ઓકે": "okay"}, keep=["આ", "ને"])
    segs = _fix(fixer, "આ રેટને કેટીમાં", "ઓકે")
    assert segs[0].text == "આ rate ને KT માં"
    assert (segs[1].text, segs[1].language) == ("okay", "en")


def test_auto_needs_dictionary_word_and_round_trip(tmp_path):
    # "હવે" -> "have" is an English word but "have" -> "હેવ" != "હવે": stays Gujarati.
    segs = _fix(_fixer(tmp_path), "હવે ટીમ કેટેગરીમાં")
    assert segs[0].text == "હવે team category માં"


def test_keep_list_wins_and_hindi_uses_same_glossary(tmp_path):
    fixer = _fixer(tmp_path, english={"રેટ": "rate"}, keep=["ટીમ"])
    segs = _fix(fixer, "ટીમ", "गोल्ड रेट क्या है")
    assert segs[0].text == "ટીમ"
    assert segs[1].text.endswith("rate क्या है")  # Devanagari matched via the Gujarati glossary key


def test_echo_words_and_corrections(tmp_path):
    from backend.transcription.script_fix import drop_echo_words

    assert drop_echo_words("આ ઇમેજ વિમેજ બધું") == "આ ઇમેજ બધું"
    assert drop_echo_words("पानी वानी पी लो") == "पानी पी लो"
    assert drop_echo_words("વાત વાત માં બરાબર") == "વાત વાત માં બરાબર"  # repetition is not an echo
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"corrections": {"ઉમિતભાઈ": "મીતભાઈ"}}, ensure_ascii=False), encoding="utf-8")
    segs = _fix(ScriptFixer(_Xlit(), str(path)), "યસ ઉમિતભાઈ")
    assert "મીતભાઈ" in segs[0].text and "ઉમિતભાઈ" not in segs[0].text

