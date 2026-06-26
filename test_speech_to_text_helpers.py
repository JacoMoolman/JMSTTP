from types import SimpleNamespace

from speech_to_text import SpeechToTextTranscriber, extract_transcription_text


def test_extract_transcription_text_from_nemo_hypothesis_list():
    result = [SimpleNamespace(text=" hello world ")]

    assert extract_transcription_text(result) == "hello world"


def test_extract_transcription_text_from_dict_list():
    result = [{"text": " dictated text "}]

    assert extract_transcription_text(result) == "dictated text"


def test_extract_transcription_text_from_plain_string():
    assert extract_transcription_text(" plain text ") == "plain text"


def test_transcriber_does_not_load_model_until_transcription():
    class ASRModel:
        @staticmethod
        def from_pretrained(model_name):
            raise AssertionError("model loaded during startup")

    runtime = {
        "ASRModel": ASRModel,
        "np": SimpleNamespace(float32="float32"),
        "sd": SimpleNamespace(),
        "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
        "wavfile": SimpleNamespace(),
    }

    transcriber = SpeechToTextTranscriber(runtime)

    assert transcriber.model is None
