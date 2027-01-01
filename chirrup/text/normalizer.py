"""English text normalisation: numbers, abbreviations, symbols -> speakable words."""

import re

_ABBREVIATIONS = [
    (re.compile(rf"\b{a}\.", re.IGNORECASE), w)
    for a, w in [
        ("mrs", "missus"), ("mr", "mister"), ("dr", "doctor"), ("st", "saint"), ("co", "company"),
        ("corp", "corporation"), ("jr", "junior"), ("sr", "senior"), ("vs", "versus"), ("etc", "etcetera"),
        ("e\\.g", "for example"), ("i\\.e", "that is"), ("no", "number"), ("ft", "fort"), ("gen", "general"),
        ("lt", "lieutenant"), ("capt", "captain"), ("prof", "professor"),
    ]
]
_ONES = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = ["", " thousand", " million", " billion", " trillion"]
_ORDINAL_FIX = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                "nine": "ninth", "twelve": "twelfth"}
_SYMBOLS = {"%": " percent", "&": " and ", "+": " plus ", "@": " at ", "=": " equals "}


def _below_thousand(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    rest = n % 100
    return _ONES[n // 100] + " hundred" + (" and " + _below_thousand(rest) if rest else "")


def number_to_words(n: int) -> str:
    if n == 0:
        return "zero"
    if n < 0:
        return "minus " + number_to_words(-n)
    if 1100 <= n <= 1999 or (2010 <= n <= 2099):  # read like a year: "nineteen ninety-nine"
        hi, lo = divmod(n, 100)
        if lo == 0:
            return _below_thousand(hi) + " hundred"
        return _below_thousand(hi) + (" oh " if lo < 10 else " ") + _below_thousand(lo)
    parts, i = [], 0
    while n > 0 and i < len(_SCALES):
        n, chunk = divmod(n, 1000)
        if chunk:
            parts.append(_below_thousand(chunk) + _SCALES[i])
        i += 1
    return " ".join(reversed(parts))


def _ordinal(n: int) -> str:
    words = number_to_words(n)
    head, sep, last = words.rpartition(" ") if " " in words else ("", "", words)
    pre, dash, tail = last.rpartition("-") if "-" in last else ("", "", last)
    if tail in _ORDINAL_FIX:
        tail = _ORDINAL_FIX[tail]
    elif tail.endswith("y"):
        tail = tail[:-1] + "ieth"
    else:
        tail += "th"
    return head + sep + pre + dash + tail


def expand_numbers(text: str) -> str:
    text = re.sub(r"(\d),(\d{3})", r"\1\2", text)  # 1,000 -> 1000
    text = re.sub(r"\$(\d+)\.(\d\d)\b", lambda m: f"{number_to_words(int(m[1]))} dollars and "
                  f"{number_to_words(int(m[2]))} cents", text)
    text = re.sub(r"\$(\d+)", lambda m: f"{number_to_words(int(m[1]))} dollars", text)
    text = re.sub(r"£(\d+)", lambda m: f"{number_to_words(int(m[1]))} pounds", text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(int(m[1])), text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)\.(\d+)\b", lambda m: number_to_words(int(m[1])) + " point "
                  + " ".join(number_to_words(int(d)) for d in m[2]), text)
    return re.sub(r"\d+", lambda m: number_to_words(int(m[0])), text)


def clean_text(text: str) -> str:
    """Normalise raw English text into words g2p can pronounce."""
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = text.replace("—", ", ").replace("–", ", ").replace("…", "...")
    for pattern, word in _ABBREVIATIONS:
        text = pattern.sub(word, text)
    for sym, word in _SYMBOLS.items():
        text = text.replace(sym, word)
    text = expand_numbers(text)
    text = re.sub(r"[;:]", ",", text)
    text = re.sub(r"[\"()\[\]{}<>*_#~^|\\/]", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()
