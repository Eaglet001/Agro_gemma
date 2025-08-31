import sounddevice as sd
import queue
import json
import pyttsx3
from vosk import Model, KaldiRecognizer

# --- 📦 RAG Imports ---
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.llms import LlamaCpp

# --- 🔉 Setup for Speech Recognition ---
q = queue.Queue()

def callback(indata, frames, time, status):
    if status:
        print("⚠️", status)
    q.put(bytes(indata))

def get_voice_input_offline():
    print("🎙️ Listening... Speak now.")
    model = Model("vosk-model")  # Make sure model is extracted in this folder
    recognizer = KaldiRecognizer(model, 16000)

    with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                           channels=1, callback=callback):
        while True:
            data = q.get()
            if recognizer.AcceptWaveform(data):
                result = recognizer.Result()
                text = json.loads(result).get("text", "")
                if text:
                    print(f"🗣️ You said: {text}")
                    return text

# --- 🗣️ Setup for Text to Speech ---
def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.say(text)
    engine.runAndWait()

# --- 🧠 Load Gemma 3n + FAISS Retrieval RAG ---
print("🚀 Loading AgroGemma RAG system...")

MODEL_PATH = "C:\\Users\\dav+id\\OneDrive\\Desktop\\agrogemma_rag\\md\\gemma-3n-E2B-it-IQ4_NL.gguf"  # Path to your downloaded GGUF model

llm = LlamaCpp(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    n_gpu_layers=35,
    temperature=0.7,
    max_tokens=512,
    verbose=False
)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

db = FAISS.load_local("index/Agro_index.faiss", embeddings=embedding_model, allow_dangerous_deserialization=True)
retriever = db.as_retriever()

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=False
)

# --- 🧠 RAG Inference ---
def rag_pipeline(user_query):
    print("🤖 AgroGemma is thinking...")
    result = rag_chain.run(user_query)
    return result

# --- 🔁 Main Voice Loop ---
def run_agrogemma_voice_assistant():
    while True:
        user_input = get_voice_input_offline()

        if user_input.lower() in ["exit", "quit", "stop"]:
            speak("Okay, shutting down. Goodbye.")
            break

        response = rag_pipeline(user_input)
        print(f"🤖 AgroGemma: {response}")
        speak(response)

# --- 🚀 Start the Assistant ---
if __name__ == "__main__":
    run_agrogemma_voice_assistant()
# This script combines voice input, RAG retrieval, and text-to-speech output