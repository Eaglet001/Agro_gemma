from sentence_transformers import SentenceTransformer

# Download the model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Save it to disk
model.save("all-MiniLM-L6-v2-local")
