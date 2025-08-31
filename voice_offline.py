import sounddevice as sd
import queue
import json
from vosk import Model, KaldiRecognizer
import wave
import pyttsx3
from rag_pipeline import ask  # your existing RAG function
from pydub import AudioSegment
import os

q = queue.Queue()

# ---------------------------
# Callback for live recording
# ---------------------------
def callback(indata, frames, time, status):
    if status:
        print(status)
    q.put(bytes(indata))

# ---------------------------
# Live Microphone Input (STT)
# ---------------------------
def get_voice_input_offline():
    print("🎙️ Listening (offline)... Speak now.")
    model = Model("C:/Users/david/OneDrive/Desktop/agrogemma_rag/vosk-model-small-en-us-0.15")
    recognizer = KaldiRecognizer(model, 16000)

    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=callback):
        results = []

        while True:
            data = q.get()
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                results.append(result.get("text", ""))

                text = json.loads(recognizer.Result()).get("text", "")
                if not text:
                    print("⚠️ No speech detected, please try again.")
                    continue
                print(f"🗣️ You said: {text}")
                return text

# ---------------------------
# File-based STT (for API) with MP3 support
# ---------------------------
def transcribe_audio(audio_path: str) -> str:
    # Convert MP3 to WAV PCM 16kHz
    if audio_path.lower().endswith(".mp3"):
        sound = AudioSegment.from_mp3(audio_path)
        audio_path_wav = "temp.wav"
        sound = sound.set_channels(1).set_frame_rate(16000)
        sound.export(audio_path_wav, format="wav")
        audio_path_to_use = audio_path_wav
    else:
        audio_path_to_use = audio_path

    model = Model("C:/Users/david/OneDrive/Desktop/agrogemma_rag/vosk-model-small-en-us-0.15")
    wf = wave.open(audio_path_to_use, "rb")

    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
        raise ValueError("Audio file must be WAV mono PCM 16kHz")

    recognizer = KaldiRecognizer(model, wf.getframerate())
    results = []

    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if recognizer.AcceptWaveform(data):
            result = json.loads(recognizer.Result())
            results.append(result.get("text", ""))

    results.append(json.loads(recognizer.FinalResult()).get("text", ""))
    
    # Clean up temp file if used
    if audio_path.lower().endswith(".mp3"):
        os.remove(audio_path_wav)

    return " ".join(results).strip()

# ---------------------------
# Text-to-Speech (WAV or MP3)
# ---------------------------
def synthesize_speech(text: str, output_path: str = "output.mp3") -> str:
    temp_wav = "temp_output.wav"
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.save_to_file(text, temp_wav)
    engine.runAndWait()

    # Convert WAV → MP3
    sound = AudioSegment.from_wav(temp_wav)
    sound.export(output_path, format="mp3")
    os.remove(temp_wav)
    return output_path

# ---------------------------
# Voice → AgroGemma → Voice
# ---------------------------
def ask_by_voice_offline():
    question = get_voice_input_offline()
    if question:
        answer = ask(question)
        print(f"🤖 AgroGemma: {answer}")
        synthesize_speech(answer)

if __name__ == "__main__":
    ask_by_voice_offline()
