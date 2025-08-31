from huggingface_hub import hf_hub_download

repo_id = "muranAI/gemma-3n-E4B-it-GGUF"
filename = "gemma-3n-e4b-it-f16.gguf"

model_path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    local_dir="model",
    local_dir_use_symlinks=False
)

print("✅ Model downloaded to:", model_path)
    