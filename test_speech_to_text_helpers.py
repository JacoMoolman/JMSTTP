from types import SimpleNamespace

from speech_to_text import extract_transcription_text


def test_extract_transcription_text_from_nemo_hypothesis_list():
    result = [SimpleNamespace(text=" hello world ")]

    assert extract_transcription_text(result) == "hello world"


def test_extract_transcription_text_from_dict_list():
    result = [{"text": " dictated text "}]

    assert extract_transcription_text(result) == "dictated text"


def test_extract_transcription_text_from_plain_string():
    assert extract_transcription_text(" plain text ") == "plain text"
