# Standard library imports
import importlib.util
import os
import subprocess
import sys
import time
from threading import Thread

# Third-party imports (imported after dependency check)
keyboard = None
sd = None
np = None
pyperclip = None
wavfile = None
pygame = None

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WHISPER_CLI = os.path.join(SCRIPT_DIR, "build", "bin", "whisper-cli.exe")
MODEL_PATH = os.path.join(SCRIPT_DIR, "models", "ggml-medium.bin")
WAV_FILENAME = os.path.join(SCRIPT_DIR, "latest_recording.wav")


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
    except subprocess.CalledProcessError as e:
        print(f"Failed to install {package_name}: {e}")
        return False


def ensure_dependencies():
    dependencies = [
        ("keyboard", "keyboard"),
        ("sounddevice", "sounddevice"),
        ("numpy", "numpy"),
        ("pyperclip", "pyperclip"),
        ("scipy", "scipy"),
        ("pygame", "pygame"),
    ]
    failed = []
    for pkg, imp in dependencies:
        if not install_package(pkg, imp):
            failed.append(pkg)
    if failed:
        print(f"Failed to install: {', '.join(failed)}")
        print("Please install manually: pip install " + " ".join(failed))
        return False
    return True


def check_whisper_cli():
    if not os.path.exists(WHISPER_CLI):
        print(f"ERROR: whisper-cli.exe not found at: {WHISPER_CLI}")
        print("Build it first: cmake -B build && cmake --build build --config Release")
        return False
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at: {MODEL_PATH}")
        print("Download it: models/download-ggml-model.cmd medium")
        return False
    return True


if not ensure_dependencies():
    sys.exit(1)

try:
    import keyboard
    import sounddevice as sd
    import numpy as np
    import pyperclip
    from scipy.io import wavfile
    import pygame
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)


def play_mp3(mp3_file):
    try:
        if not pygame.mixer.get_init():
            pygame.mixer.init()
        mp3_path = os.path.join(SCRIPT_DIR, mp3_file)
        if not os.path.exists(mp3_path):
            print(f"Warning: Sound file not found: {mp3_path}")
            return
        sound = pygame.mixer.Sound(mp3_path)
        sound.play()
    except Exception as e:
        print(f"Sound notification failed: {e}")


class SpeechToTextTranscriber:
    def __init__(self):
        self.recording = False
        self.audio_data = []
        self.sample_rate = 16000  # whisper-cli expects 16kHz

    def record_audio(self):
        self.recording = True
        self.audio_data = []

        def callback(indata, frames, time_info, status):
            if status:
                print(f"Error: {status}")
            if self.recording:
                self.audio_data.extend(indata[:, 0])

        try:
            with sd.InputStream(
                callback=callback,
                channels=1,
                samplerate=self.sample_rate,
                dtype=np.float32,
            ):
                print('Recording... Press Ctrl+" again to stop.')
                while self.recording:
                    time.sleep(0.1)
        except Exception as e:
            print(f"Error during recording: {e}")

    def stop_recording(self):
        self.recording = False

    def transcribe_audio(self):
        if not self.audio_data:
            print("No audio data recorded.")
            return ""

        try:
            audio_data = np.array(self.audio_data, dtype=np.float32)
            print(f"Audio shape: {audio_data.shape}, range: {np.min(audio_data):.3f} to {np.max(audio_data):.3f}")

            audio_data = audio_data - np.mean(audio_data)
            if np.abs(audio_data).max() > 0:
                audio_data = audio_data / np.abs(audio_data).max()

            if os.path.exists(WAV_FILENAME):
                os.remove(WAV_FILENAME)

            wavfile.write(WAV_FILENAME, self.sample_rate, audio_data)
            print(f"Saved audio to {WAV_FILENAME}")

            result = subprocess.run(
                [
                    WHISPER_CLI,
                    "-m", MODEL_PATH,
                    "-f", WAV_FILENAME,
                    "--no-timestamps",
                    "-l", "auto",
                ],
                capture_output=True,
                text=True,
            )

            if result.returncode != 0:
                print(f"whisper-cli error:\n{result.stderr}")
                return ""

            text = result.stdout.strip()
            return text

        except Exception as e:
            print(f"Error during transcription: {e}")
            return ""


def main():
    if not check_whisper_cli():
        sys.exit(1)

    print("Initializing Speech-to-Text (whisper.cpp backend)...")
    transcriber = SpeechToTextTranscriber()
    recording_thread = None

    def on_hotkey():
        nonlocal recording_thread

        if not transcriber.recording:
            print("\nStarting new recording...")
            play_mp3("menu-button-88360.mp3")
            recording_thread = Thread(target=transcriber.record_audio)
            recording_thread.start()
        else:
            print("\nStopping recording...")
            transcriber.stop_recording()
            recording_thread.join()

            play_mp3("ui_sci-fi-sound-36061.mp3")
            print("Transcribing audio...")
            text = transcriber.transcribe_audio()

            if text:
                print(f"Transcribed text: {text}")
                pyperclip.copy(text)
                time.sleep(0.1)
                keyboard.write(text)
                print("Text has been pasted!")
            else:
                print("No text was transcribed.")

    keyboard.add_hotkey('ctrl+"', on_hotkey)

    print("\n" + "=" * 50)
    print("Speech-to-Text (whisper.cpp) is running!")
    print('Press Ctrl+" to start/stop recording.')
    print("Use CTRL+C in the terminal to quit.")
    print("=" * 50)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nKeyboard interrupt received. Exiting gracefully...")
    finally:
        print("Cleaning up...")
        if transcriber.recording:
            transcriber.stop_recording()
        if recording_thread and recording_thread.is_alive():
            recording_thread.join()


if __name__ == "__main__":
    main()
