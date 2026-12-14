from voice_assist.llm.hearing_check import (
    parse_hearing_review,
    parse_sentence_suggestion,
    parse_transcript_correction,
    sentences_close,
)


def test_parse_hearing_review_keeps_a_meaningless_word():
    raw = """```json
{"unclear":[
  {"word":"اتوخیر","suggestions":["اوکی خیر","نه خیر","اتاق خیر","اتاق خیر"]},
  {"word":"نیست","suggestions":["هست","بود"]}
]}
```"""
    found = parse_hearing_review(raw, "می‌خوام برای اتوخیر رزرو کنم")
    assert len(found) == 1
    assert found[0].word == "اتوخیر"
    assert found[0].suggestions == [
        "می‌خوام برای اوکی خیر رزرو کنم",
        "می‌خوام برای نه خیر رزرو کنم",
        "می‌خوام برای اتاق خیر رزرو کنم",
    ]


def test_parse_hearing_review_keeps_a_full_sentence_from_the_model():
    raw = """{"unclear":[{"word":"اتوخیر","suggestions":[
      "می‌خوام برای اوکی خیر رزرو کنم",
      "می‌خوام نه خیر رزرو کنم"
    ]}]}"""
    found = parse_hearing_review(raw, "می‌خوام برای اتوخیر رزرو کنم")
    assert found[0].suggestions[0] == "می‌خوام برای اوکی خیر رزرو کنم"
    assert found[0].suggestions[1] == "می‌خوام نه خیر رزرو کنم"


def test_parse_hearing_review_ignores_a_clear_sentence():
    assert parse_hearing_review('{"unclear":[]}', "فردا ساعت پنج رزرو کن") == []


def test_parse_transcript_correction_keeps_the_best_sentence_and_other_readings():
    raw = """{"corrected":"می‌خوام برای اوکی خیر رزرو کنم","alternatives":[
      "می‌خوام برای اوکی خیر رزرو کنم",
      "می‌خوام برای اتاق خیر رزرو کنم"
    ]}"""
    found = parse_transcript_correction(raw, "می‌خوام برای اتوخیر رزرو کنم")
    assert found.corrected == "می‌خوام برای اوکی خیر رزرو کنم"
    assert found.alternatives == ["می‌خوام برای اتاق خیر رزرو کنم"]


def test_sentences_close_keeps_a_one_word_fix_and_rejects_a_rewrite():
    heard = "می‌خوام برای اتوخیر رزرو کنم"
    assert sentences_close(heard, "می‌خوام برای اتاق رزرو کنم")
    assert not sentences_close(heard, "لطفاً برای فردا ساعت پنج یک میز در رستوران رزرو کنید")


def test_parse_transcript_correction_uses_the_heard_sentence_when_json_is_empty():
    found = parse_transcript_correction("{}", "فردا ساعت پنج")
    assert found.corrected == "فردا ساعت پنج"
    assert found.alternatives == []


def test_sentence_suggestion_offers_a_word_and_a_full_sentence():
    raw = """{"word":"وقت","instead":"اتاق","sentence":"سلام من میخوام یک اتاق رزرو کنم","alternatives":[
      "می‌خواهم یک اتاق رزرو کنم"
    ]}"""
    found = parse_sentence_suggestion(raw, "می‌خواهم یک وقت رزرو کنم")
    assert found.word == "وقت"
    assert found.instead == "اتاق"
    assert found.sentence == "سلام من میخوام یک اتاق رزرو کنم"
    assert found.alternatives == ["می‌خواهم یک اتاق رزرو کنم"]


def test_sentence_suggestion_drops_a_chat_reply():
    raw = '{"word":"","instead":"","sentence":"سلام! روزتون بخیر. چطور می‌توانم کمکتان کنم؟","alternatives":[]}'
    heard = "سلام من میخوام یک اتاق رزرو کنم"
    found = parse_sentence_suggestion(raw, heard)
    assert found.sentence == heard


def test_parse_hearing_review_drops_words_missing_from_the_transcript():
    raw = '{"unclear":[{"word":"اتوخیر","suggestions":["اوکی خیر","نه خیر"]}]}'
    assert parse_hearing_review(raw, "فردا ساعت پنج") == []
