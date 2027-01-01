"""Inline control tags.

Supported (they really change the output):
    [pause] [short pause] [long pause] [pause=0.8]   -> inserted silence (seconds)
    [slow] [fast] [pace=1.2]                         -> speaking-rate multiplier for the
                                                        following text (>1 = slower)
Any other [tag] is removed from the text and reported in `ignored`; the model is
trained on a single neutral reader (LJSpeech) and cannot whisper, shout or emote.
"""

import re
from dataclasses import dataclass, field
from typing import List, Union

_TAG = re.compile(r"\[([^\[\]]{1,40})\]")
_PAUSES = {"pause": 0.35, "short pause": 0.15, "long pause": 0.8}
_PACES = {"slow": 1.25, "fast": 0.8, "normal": 1.0}


@dataclass
class Segment:
    text: str
    pace: float = 1.0


@dataclass
class Pause:
    seconds: float


@dataclass
class ParsedText:
    items: List[Union[Segment, Pause]] = field(default_factory=list)
    ignored: List[str] = field(default_factory=list)


def _number(value: str, lo: float, hi: float) -> Union[float, None]:
    try:
        return min(max(float(value), lo), hi)
    except ValueError:
        return None


def parse_tags(text: str) -> ParsedText:
    out = ParsedText()
    pace, pos, buf = 1.0, 0, []

    def flush():
        chunk = " ".join("".join(buf).split())
        buf.clear()
        if chunk:
            out.items.append(Segment(chunk, pace))

    for m in _TAG.finditer(text):
        buf.append(text[pos:m.start()])
        pos = m.end()
        tag = " ".join(m[1].lower().replace(":", "=").split())
        key, _, val = (s.strip() for s in tag.partition("="))
        if tag in _PAUSES or (key == "pause" and _number(val, 0.0, 5.0) is not None):
            flush()
            out.items.append(Pause(_PAUSES[tag] if tag in _PAUSES else _number(val, 0.0, 5.0)))
        elif tag in _PACES or (key == "pace" and _number(val, 0.5, 2.0) is not None):
            flush()
            pace = _PACES[tag] if tag in _PACES else _number(val, 0.5, 2.0)
        else:  # unsupported tag: drop it without splitting the sentence
            out.ignored.append(m[0])
    buf.append(text[pos:])
    flush()
    return out
