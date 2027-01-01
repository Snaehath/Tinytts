from chirrup.text import Pause, PhonemeTokenizer, Segment, clean_text, parse_tags
from chirrup.text.normalizer import number_to_words
from chirrup.text.tokenizer import BLANK_ID, BOS_ID, EOS_ID, VOCAB


def test_numbers():
    assert number_to_words(0) == "zero"
    assert number_to_words(42) == "forty-two"
    assert number_to_words(1999) == "nineteen ninety-nine"
    assert number_to_words(1905) == "nineteen oh five"
    assert number_to_words(2000) == "two thousand"
    assert number_to_words(1_000_001) == "one million one"


def test_clean_text():
    assert clean_text("Dr. Smith paid $5 on the 3rd.") == "doctor Smith paid five dollars on the third."
    assert clean_text("It's 3.5% — maybe.") == "It's three point five percent, maybe."
    assert clean_text("the 21st and 100th") == "the twenty-first and one hundredth"


def test_tags():
    p = parse_tags("Hello. [pause] [slow] Bye now. [whisper] ok [pace=0.9] end")
    assert [type(i).__name__ for i in p.items] == ["Segment", "Pause", "Segment", "Segment"]
    assert p.items[0] == Segment("Hello.", 1.0)
    assert isinstance(p.items[1], Pause) and p.items[1].seconds > 0
    assert p.items[2] == Segment("Bye now. ok", 1.25)
    assert p.items[3] == Segment("end", 0.9)
    assert p.ignored == ["[whisper]"]
    p = parse_tags("Keep [whisper] this sentence whole. [pace=0.9] Faster.")
    assert p.items == [Segment("Keep this sentence whole.", 1.0), Segment("Faster.", 0.9)]


def test_tokenizer_layout():
    ids = PhonemeTokenizer.phonemes_to_ids(["HH", "AH0", " ", " ", "L", "OW1", "."])
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID
    body = ids[1:-1]
    assert body[0::2] == [BLANK_ID] * (len(body) // 2 + 1)
    assert [VOCAB[i] for i in body[1::2]] == ["HH", "AH0", " ", "L", "OW1", "."]  # double space collapsed


def test_g2p_roundtrip():
    tok = PhonemeTokenizer()
    ids = tok.encode(clean_text("Hello world."))
    assert "HH" in tok.decode(ids) and all(0 <= i < len(VOCAB) for i in ids)


def test_model_vocab_matches_tokenizer():
    from chirrup.config import ModelConfig

    assert ModelConfig().vocab_size == len(VOCAB)


def test_says_its_own_name():
    assert PhonemeTokenizer().phonemize("Chirrup") == ["CH", "IH1", "R", "AH0", "P"]
