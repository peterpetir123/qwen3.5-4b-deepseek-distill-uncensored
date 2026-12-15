#!/usr/bin/env python3
"""Sanitasi output guru sebelum masuk dataset training.

Menangani tiga masalah data nyata dari endpoint API:
1. Markup tool-call ter-obfuscate: '<|DSML| invoke name="x"> ... <|DSML| parameter ...>v'
   (dengan zero-width + fullwidth char) -> di-parse jadi tool_calls terstruktur ala gold.
2. Kebocoran blok instruksi harness ('<​freepi_plan>', 'Start your reply with',
   'server removes it', 'Learned:', 'Next:') -> dibuang.
3. Baris yang masih memuat penanda kebocoran setelah dibersihkan -> DROP.

API publik:
    clean_answer(answer: str) -> (clean_text, tool_calls | None)
    is_contaminated(answer: str) -> bool
"""
from __future__ import annotations

import re
import unicodedata

_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)

# Penanda kebocoran instruksi harness / meta-prompt.
_LEAK_MARKERS = (
    "freepi_plan",
    "server removes",
    "Start your reply with",
    "Never mention this note",
    "system-reminder",
    "ADDITIONAL_METADATA",
    "The current date is",
    "<<freepi_plan>>",
)

# Blok injeksi yang sering menempel di ekor jawaban, misalnya:
# [Start your reply with the `<freepi_plan>` block: ...]
_INJECTION_BLOCK = re.compile(r"\[[^\[\]]*freepi_plan[^\[\]]*\]", re.S | re.I)


def _normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).translate(_ZW)
    # samakan varian pemisah markup
    t = t.replace("<\uff5cDSML\uff5c", "<|DSML|").replace("</\uff5cDSML\uff5c", "</|DSML|")
    t = re.sub(r"<\|DSML\|\s+calls>", "<tool_calls>", t)
    t = re.sub(r"</\|DSML\|\s+calls>", "</tool_calls>", t)
    t = re.sub(r"<\|DSML\|\s+invoke", "<invoke", t)
    t = re.sub(r"</\|DSML\|\s+invoke>", "</invoke>", t)
    t = re.sub(r"<\|DSML\|\s+parameter", "<parameter", t)
    t = re.sub(r"</\|DSML\|\s+parameter>", "</parameter>", t)
    t = re.sub(r"<DSML\s+invoke", "<invoke", t)
    t = re.sub(r"</DSML\s+invoke>", "</invoke>", t)
    t = re.sub(r"<DSML\s+parameter", "<parameter", t)
    t = re.sub(r"</DSML\s+parameter>", "</parameter>", t)
    return t


def is_contaminated(answer: str) -> bool:
    a = _normalize(answer)
    return any(m in a for m in _LEAK_MARKERS)


def _strip_injection(text: str) -> str:
    text = _INJECTION_BLOCK.sub("", text)
    # buang baris yang memuat penanda kebocoran
    lines = []
    for ln in text.splitlines():
        if any(m in ln for m in _LEAK_MARKERS):
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


# <invoke name="read_file"> <parameter name="path">src/app.py</parameter> </invoke>
_INVOKE_RE = re.compile(r"<invoke\s+name=\"([^\"]+)\"\s*>(.*?)</invoke>", re.S)
_PARAM_RE = re.compile(r"<parameter\s+name=\"([^\"]+)\"[^>]*>(.*?)</parameter>", re.S)


def _parse_invoke(text: str):
    """Ubah blok <invoke>/<parameter> menjadi list tool_calls terstruktur."""
    calls = []
    for i, m in enumerate(_INVOKE_RE.finditer(text), 1):
        name = m.group(1).strip()
        body = m.group(2)
        args = {}
        for pm in _PARAM_RE.finditer(body):
            args[pm.group(1).strip()] = pm.group(2).strip()
        calls.append({
            "id": f"c{i}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return calls


# format fallback: ACTION: tool\nARGS: {json}
_ACTION_RE = re.compile(r"ACTION:\s*([A-Za-z0-9_.-]+)\s*\n\s*ARGS:\s*(\{.*?\})\s*$", re.S | re.M)


def _parse_action(text: str):
    calls = []
    for i, m in enumerate(_ACTION_RE.finditer(text), 1):
        name = m.group(1).strip()
        import json
        try:
            args = json.loads(m.group(2))
        except Exception:  # noqa: BLE001
            continue
        calls.append({
            "id": f"c{i}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return calls


def clean_answer(answer: str):
    """Kembalikan (clean_text, tool_calls|None). tool_calls terstruktur bila ada."""
    if not answer:
        return "", None
    text = _normalize(answer)
    calls = _parse_invoke(text) or _parse_action(text)

    # buang blok tool-call mentah + injeksi dari teks visible
    text = _INVOKE_RE.sub("", text)
    text = re.sub(r"<tool_calls>.*?</tool_calls>", "", text, flags=re.S)
    text = _ACTION_RE.sub("", text)
    text = _strip_injection(text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    return text, (calls or None)
