import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import json
from gemma_engine import GemmaEngine   # ✅ Import GemmaEngine
# ------------------------------
# 1. Load Model and Class Names
# ------------------------------
MODEL_PATH = "fine_tuned_mobilenet_full.pth"
CLASS_NAMES_PATH = "class_names.json"

# Load trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = torch.load(MODEL_PATH, map_location=device, weights_only=False)
model.eval()

# Load class names
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

# ------------------------------
# 2. Define Image Transform
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ------------------------------
# 3. Prediction Function
# ------------------------------
def predict_image(image_path):
    image = Image.open(image_path).convert('RGB')
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        predicted_class = class_names[predicted.item()]

    return predicted_class

def explain_disease_with_gemma(predicted_class):
    # Initialize Gemma
    gemma = GemmaEngine(
        model_path="C:/Users/david/OneDrive/Desktop/agrogemma_rag/md/gemma-3n-E2B-it-IQ4_NL.gguf",
        n_ctx=2048,
        n_threads=4
    )
    
    prompt = f"""
    You are an agricultural expert. Explain the following plant disease in simple terms for a farmer:
    Disease: {predicted_class}
    Provide:
    - Key symptoms
    - Causes
    - Best treatment or preventive measures
    Keep the response under 5 sentences.
    """
    response = gemma.chat(prompt)
    return response

# ------------------------------
# 4. Test the model
# ------------------------------
if __name__ == "__main__":
    test_image = "test_leaf3.jpg"  # change to your image path
    result = predict_image(test_image)
    print(f"✅ Predicted Disease: {result}")

# Get explanation from Gemma
    explanation = explain_disease_with_gemma(result)
    print("💡 Explanation:", explanation)
