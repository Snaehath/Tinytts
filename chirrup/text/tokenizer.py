"""ARPAbet phoneme tokenizer (g2p_en) with blank interspersing.

The vocabulary is fixed in code so a checkpoint never depends on files under data/.
"""

from typing import List

PAD, BOS, EOS, UNK, BLANK = "<pad>", "<bos>", "<eos>", "<unk>", "<blank>"
_SPECIALS = [PAD, BOS, EOS, UNK, BLANK, "<pause>"]  # <pause> kept only to preserve ids; unused
_PUNCT = [" ", "!", "'", ",", "-", ".", "..", "?"]
_PHONEMES = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2", "AW0", "AW1", "AW2",
    "AY0", "AY1", "AY2", "B", "CH", "D", "DH", "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2",
    "F", "G", "HH", "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG", "OW0", "OW1",
    "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH", "UH0", "UH1", "UH2", "UW0", "UW1", "UW2",
    "V", "W", "Y", "Z", "ZH",
]
VOCAB: List[str] = _SPECIALS + _PUNCT + _PHONEMES
SYMBOL_TO_ID = {s: i for i, s in enumerate(VOCAB)}
PAD_ID, BOS_ID, EOS_ID, UNK_ID, BLANK_ID = (SYMBOL_TO_ID[s] for s in (PAD, BOS, EOS, UNK, BLANK))


# Words g2p_en gets wrong
_PRONUNCIATIONS = {"chirrup": ["CH", "IH1", "R", "AH0", "P"]}


class PhonemeTokenizer:
    """text -> phonemes (g2p_en) -> ids: <bos> _ p1 _ p2 _ ... _ <eos>."""

    def __init__(self):
        self._g2p = None

    def phonemize(self, text: str) -> List[str]:
        if self._g2p is None:
            from g2p_en import G2p

            self._g2p = G2p()
            self._g2p.cmu.update({word: [phonemes] for word, phonemes in _PRONUNCIATIONS.items()})
        return [p for p in self._g2p(text) if p.strip() or p == " "]

    @staticmethod
    def phonemes_to_ids(phonemes: List[str]) -> List[int]:
        ids = [SYMBOL_TO_ID.get(p, UNK_ID) for p in phonemes]
        # collapse repeated word separators that punctuation handling can produce
        ids = [t for i, t in enumerate(ids) if not (t == SYMBOL_TO_ID[" "] and i and ids[i - 1] == t)]
        seq = [BLANK_ID] * (2 * len(ids) + 1)
        seq[1::2] = ids
        return [BOS_ID] + seq + [EOS_ID]

    def encode(self, text: str) -> List[int]:
        return self.phonemes_to_ids(self.phonemize(text))

    @staticmethod
    def decode(ids: List[int]) -> str:
        return " ".join(VOCAB[i] for i in ids if i not in (PAD_ID, BOS_ID, EOS_ID, BLANK_ID))
