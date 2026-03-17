from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# 1. AUTHENTICATION (Paste your token here)
HF_TOKEN = "Enter your hugging face token""
login(token=HF_TOKEN)

base_model_id = "google/gemma-2-2b"
adapter_path = "./" # Assumes files like adapter_model.safetensors are in this folder

print("1. Downloading/Loading Original Gemma 2B (Base)...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="cpu",
)
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

print("2. Applying your Dolphin Uncensored training...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("3. Merging weights into one file...")
merged_model = model.merge_and_unload()

print("4. Saving the FINAL local model folder...")
merged_model.save_pretrained("./gemma-dolphin-final")
tokenizer.save_pretrained("./gemma-dolphin-final")

print("\n✅ SUCCESS! Folder 'gemma-dolphin-final' created.")
