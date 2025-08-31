# gemma_engine.py
from llama_cpp import Llama

class GemmaEngine:
    def __init__(self, model_path="C:/Users/david/OneDrive/Desktop/agrogemma_rag/md/gemma-3n-E2B-it-IQ4_NL.gguf", 
                 n_ctx=2048, n_threads=4):
        print("🔄 Loading Gemma 3n model...")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            chat_format="chatml",
        )
        print("✅ Gemma 3n loaded successfully!")

    def chat(self, user_message: str, system_message: str = "", max_tokens: int = 300) -> str:
        """Send a chat prompt to Gemma and return the response text."""
        try:
            response = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message}
                ],
                max_tokens=max_tokens,
                temperature=0.7,
                stop=["</s>"],
            )

            result = response.get("choices", [{}])[0].get("message", {}).get("content", "")
            return result.strip() if result else "Sorry, I didn't get a clear answer."
        except Exception as e:
            return f"Error: {e}"

# Create a single instance for reuse
gemma_engine = GemmaEngine()

# Simple wrapper function so main.py can import it
_engine = GemmaEngine()

def gemma_generate(prompt: str, system_message: str = "You are AgroGemma, a helpful assistant for African farmers."):
    return _engine.chat(
        user_message=prompt,
        system_message=system_message,
        max_tokens=500
    )
