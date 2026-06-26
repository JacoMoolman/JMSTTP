import importlib.util
import gc
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread


MODEL_NAME = os.environ.get("PARAKEET_MODEL_NAME", "nvidia/parakeet-tdt-1.1b")
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_ROOT = Path(os.environ.get("PARAKEET_MODEL_ROOT", r"J:\models"))
DEFAULT_HF_HOME = DEFAULT_MODEL_ROOT / "huggingface"
DEFAULT_NEMO_CACHE = DEFAULT_MODEL_ROOT / "nemo"


def configure_model_caches():
    os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(DEFAULT_HF_HOME / "hub"))
    os.environ.setdefault("NEMO_CACHE_DIR", str(DEFAULT_NEMO_CACHE))


def install_package(package_name, import_name=None):
    if import_name is None:
        import_name = package_name

    if importlib.util.find_spec(import_name) is not None:
        return True

    print(f"Installing {package_name}...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"Successfully installed {package_name}")
        return True
    except subprocess.CalledProcessError as exc:
        print(f"Failed to install {package_name}: {exc}")
        return False


def ensure_dependencies():
    dependencies = [
        ("keyboard", "keyboard"),
        ("sounddevice", "sounddevice"),
        ("numpy", "numpy"),
        ("pyperclip", "pyperclip"),
        ("wavio", "wavio"),
        ("scipy", "scipy"),
        ("pygame", "pygame"),
        ("torch", "torch"),
        ("nemo_toolkit[asr]", "nemo"),
    ]

    failed_installs = []
    for package_name, import_name in dependencies:
        if not install_package(package_name, import_name):
            failed_installs.append(package_name)

    if failed_installs:
        print(f"Failed to install the following packages: {', '.join(failed_installs)}")
        print("Please install them manually using: pip install " + " ".join(failed_installs))
        return False

    return True


def extract_transcription_text(result):
    if result is None:
        return ""

    candidate = result
    if isinstance(candidate, (list, tuple)):
        if not candidate:
            return ""
        candidate = candidate[0]

    if isinstance(candidate, dict):
        for key in ("text", "pred_text"):
            value = candidate.get(key)
            if value:
                return str(value).strip()
        return ""

    for attr in ("text", "pred_text"):
        value = getattr(candidate, attr, None)
        if value:
            return str(value).strip()

    return str(candidate).strip()


def load_runtime_modules():
    configure_model_caches()

    if not ensure_dependencies():
        sys.exit(1)

    try:
        import keyboard
        import numpy as np
        import pygame
        import pyperclip
        import sounddevice as sd
        import torch
        import wavio
        from nemo.collections.asr.models import ASRModel
        from scipy.io import wavfile
    except ImportError as exc:
        print(f"Import error: {exc}")
        print("Make sure the Parakeet venv is installed and run_speech_to_text.bat uses it.")
        sys.exit(1)

    return {
        "ASRModel": ASRModel,
        "keyboard": keyboard,
        "np": np,
        "pygame": pygame,
        "pyperclip": pyperclip,
        "sd": sd,
        "torch": torch,
        "wavio": wavio,
        "wavfile": wavfile,
    }


def play_mp3(mp3_file, pygame):
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()

        mp3_path = SCRIPT_DIR / mp3_file
        if not mp3_path.exists():
            print(f"Warning: Sound file not found: {mp3_path}")
            return

        sound = pygame.mixer.Sound(str(mp3_path))
        sound.play()
    except Exception as exc:
        print(f"Sound notification failed: {exc}")


class SpeechToTextTranscriber:
    def __init__(self, runtime):
        self.runtime = runtime
        self.np = runtime["np"]
        self.sd = runtime["sd"]
        self.torch = runtime["torch"]
        self.wavfile = runtime["wavfile"]

        self.device = "cuda" if self.torch.cuda.is_available() else "cpu"
        self.model = None

        self.recording = False
        self.audio_data = []
        self.sample_rate = 16000
        self.wav_filename = SCRIPT_DIR / "latest_recording.wav"

        print("Parakeet model will load only when transcribing a recorded WAV.")
        print(f"Target model: {MODEL_NAME}")
        print(f"Target device: {self.device}")
        print(f"HF_HOME: {os.environ.get('HF_HOME')}")
        print(f"NEMO_CACHE_DIR: {os.environ.get('NEMO_CACHE_DIR')}")

    def load_model(self):
        print(f"Loading Parakeet model: {MODEL_NAME}")
        model = self.runtime["ASRModel"].from_pretrained(MODEL_NAME)
        model = model.to(self.device)
        model.eval()
        print(f"Model loaded successfully on {self.device}.")
        return model

    def release_model(self, model):
        try:
            if model is not None:
                model.to("cpu")
        except Exception as exc:
            print(f"Warning: model CPU release failed: {exc}")

        del model
        self.model = None
        gc.collect()

        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
            print("Released Parakeet model and cleared CUDA cache.")

    def record_audio(self):
        self.recording = True
        self.audio_data = []

        def callback(indata, frames, callback_time, status):
            if status:
                print(f"Error: {status}")
            if self.recording:
                self.audio_data.extend(indata[:, 0])

        try:
            with self.sd.InputStream(
                callback=callback,
                channels=1,
                samplerate=self.sample_rate,
                dtype=self.np.float32,
            ):
                print("Recording... Press Ctrl+\" again to stop.")
                while self.recording:
                    time.sleep(0.1)
        except Exception as exc:
            print(f"Error during recording: {exc}")

    def stop_recording(self):
        self.recording = False

    def transcribe_audio(self):
        if not self.audio_data:
            print("No audio data recorded")
            return ""

        try:
            audio_data = self.np.array(self.audio_data, dtype=self.np.float32)

            print(f"Audio data shape: {audio_data.shape}")
            print(f"Audio data range: {self.np.min(audio_data)} to {self.np.max(audio_data)}")

            audio_data = audio_data - self.np.mean(audio_data)
            if self.np.abs(audio_data).max() > 0:
                audio_data = audio_data / self.np.abs(audio_data).max()

            if self.wav_filename.exists():
                self.wav_filename.unlink()

            self.wavfile.write(str(self.wav_filename), self.sample_rate, audio_data)
            print(f"Saved audio to {self.wav_filename}")

            self.model = self.load_model()
            with self.torch.inference_mode():
                result = self.model.transcribe([str(self.wav_filename)], batch_size=1)

            return extract_transcription_text(result)
        except Exception as exc:
            print(f"Error during transcription: {exc}")
            return ""
        finally:
            if self.model is not None:
                self.release_model(self.model)


def main():
    print("Initializing Parakeet Speech-to-Text Transcriber...")
    runtime = load_runtime_modules()

    try:
        transcriber = SpeechToTextTranscriber(runtime)
    except Exception as exc:
        print(f"Failed to initialize transcriber: {exc}")
        print("Make sure the model is downloaded and the NVIDIA/NeMo runtime is working.")
        return

    recording_thread = None

    def on_hotkey():
        nonlocal recording_thread

        if not transcriber.recording:
            print("\nStarting new recording...")
            play_mp3("menu-button-88360.mp3", runtime["pygame"])
            recording_thread = Thread(target=transcriber.record_audio)
            recording_thread.start()
            return

        print("\nStopping recording...")
        transcriber.stop_recording()
        recording_thread.join()

        play_mp3("ui_sci-fi-sound-36061.mp3", runtime["pygame"])

        print("Transcribing audio...")
        text = transcriber.transcribe_audio()
        if text:
            print(f"Transcribed text: {text}")
            runtime["pyperclip"].copy(text)
            time.sleep(0.1)
            runtime["keyboard"].write(text)
            print("Text has been pasted!")
        else:
            print("No text was transcribed")

    runtime["keyboard"].add_hotkey('ctrl+"', on_hotkey)
    print("\n" + "=" * 50)
    print("Parakeet Speech-to-Text is running!")
    print("Press Ctrl+\" to start/stop recording.")
    print("Press Ctrl+C or close this window to quit.")
    print("=" * 50)

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
    finally:
        print("Cleaning up...")
        if transcriber.recording:
            transcriber.stop_recording()
        if recording_thread and recording_thread.is_alive():
            recording_thread.join()


if __name__ == "__main__":
    main()
