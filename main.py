from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import uvicorn
from pydub import AudioSegment
import io
import os
from fastapi import HTTPException

# Import your AgroGemma modules
from rag_pipeline import ask as get_rag_response  # your text RAG function
from voice_offline import transcribe_audio, synthesize_speech  # STT + TTS
from gemma_engine import gemma_generate  # direct text gen
from image_disease_detector import predict_image  # plant image classifier

app = FastAPI(title="AgroGemma API", description="AgroGemma Offline AI Assistant API")

# ---------- TEXT ENDPOINT ----------
class TextQuery(BaseModel):
    query: str

@app.post("/text")
async def text_endpoint(data: TextQuery):
    """Handles text queries using RAG pipeline"""
    response = get_rag_response(data.query)
    return {"query": data.query, "response": response}


# ---------- VOICE ENDPOINT ----------
from fastapi.responses import FileResponse
@app.post("/voice")
async def voice_endpoint(file: UploadFile = File(...)):
    temp_mp3_path = None   # ✅ always defined
    try:
        # Only allow MP3
        if file.content_type != "audio/mpeg":
            raise HTTPException(status_code=400, detail="Only MP3 files are allowed.")

        # Save uploaded MP3 temporarily
        temp_mp3_path = "temp_upload.mp3"
        contents = await file.read()
        with open(temp_mp3_path, "wb") as f:
            f.write(contents)

        # Step 1: Transcribe audio
        text_query = transcribe_audio(temp_mp3_path)
        if not text_query:
            return {"error": "Transcription failed. No text detected."}
        print("🎤 Transcribed:", text_query)

        # Step 2: Get AI response
        response = get_rag_response(text_query)
        if not response:
            return {"error": "AI response generation failed."}
        print("🤖 AI Response:", response)

        # Step 3: Generate TTS response (MP3)
        audio_response_path = "response.mp3"
        synthesize_speech(response, output_path=audio_response_path)

        return {
            "transcription": text_query,
            "response": response,
            "audio_file": audio_response_path
        }

    finally:
        if temp_mp3_path and os.path.exists(temp_mp3_path):
            os.remove(temp_mp3_path)


@app.get("/voice/audio")
async def get_audio_file():
    """
    Endpoint to download or play last generated response.mp3
    """
    audio_path = "response.mp3"
    if not os.path.exists(audio_path):
      raise HTTPException(status_code=404, detail="Audio file not found.")
    return FileResponse(audio_path, media_type="audio/mpeg", filename="response.mp3")

# ---------- IMAGE ENDPOINT ----------
@app.post("/image")
async def image_endpoint(file: UploadFile = File(...)):
    """Handles image-based crop disease queries"""

    # Step 1: Run image classifier to get disease label
    disease_label = predict_image(file.file)

    # Step 2: Generate explanation from Gemma
    from image_disease_detector import explain_disease_with_gemma
    explanation = explain_disease_with_gemma(disease_label)

    # Step 3: Return both
    return {
        "disease": disease_label,
        "explanation": explanation
    }


# ---------- ROOT ----------
@app.get("/")
def root():
    return {"message": "Welcome to AgroGemma API 🚜🌱"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
