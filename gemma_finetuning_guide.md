# Complete Guide: Fine-Tuning Gemma 3:4B with Dolphin Dataset 🚀

## What You're About To Do
You'll train Gemma 3:4B (a small but powerful local LLM) on the **ehartford/dolphin** dataset - an uncensored dataset that removes refusals and makes the model more helpful and direct. This is perfect for learning and creating a truly unrestricted assistant!

---

## 📋 Prerequisites & Setup

### 1. System Requirements
- **GPU**: NVIDIA GPU with at least 12GB VRAM (RTX 3060 12GB or better)
- **RAM**: 16GB+ system RAM
- **Storage**: 50GB free space
- **OS**: Windows 11 (your setup)

### 2. Install Required Software

#### A. Install Python 3.10+
```bash
# Check if you have Python
python --version

# If not installed, download from python.org
```

#### B. Install CUDA Toolkit (for GPU acceleration)
```bash
# Download from: https://developer.nvidia.com/cuda-downloads
# Version 11.8 or 12.1 recommended
```

#### C. Create Virtual Environment
```bash
cd C:\Users\SKYNEON\Desktop\TestModal

# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\activate

# You should see (venv) in your terminal now
```

---

## 🛠️ Step 1: Install Required Libraries

```bash
# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install transformers and training tools
pip install transformers
pip install datasets
pip install accelerate
pip install bitsandbytes
pip install peft
pip install trl
pip install huggingface_hub

# For monitoring
pip install wandb tensorboard
```

**Verify GPU is detected:**
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
```

---

## 📦 Step 2: Download the Dolphin Dataset

Run the provided script:

```bash
python download_dataset.py
```

This will download the entire Dolphin dataset (~few GB) to your TestModal folder.

---

## 🔧 Step 3: Prepare Your Data

Format the dataset for Gemma:

```bash
python format_dataset.py
```

This converts the Dolphin conversation format to Gemma's expected format.

---

## 🚀 Step 4: Fine-Tune the Model

Run the main training script:

```bash
python train_gemma.py
```

**Expected time:** 
- 1000 examples (test mode): ~30 minutes
- Full dataset (~200k examples): 12-24 hours

**To use test mode:** Edit `train_gemma.py` and set:
```python
USE_SUBSET = True
SUBSET_SIZE = 1000
```

---

## 🧪 Step 5: Test Your Fine-Tuned Model

```bash
python test_model.py
```

This runs test prompts and lets you chat interactively with your model!

---

## 📊 Step 6: Compare Before & After

```bash
python compare_models.py
```

See side-by-side comparison of base vs fine-tuned model responses.

---

## 📈 Monitor Training (Optional)

### Option A: TensorBoard (Local)
```bash
# In a new terminal
tensorboard --logdir ./gemma_dolphin_finetuned/runs
# Open http://localhost:6006
```

### Option B: Weights & Biases (Cloud)
```python
# In train_gemma.py, add:
import wandb
wandb.login()

# Change in TrainingArguments:
report_to="wandb"
```

---

## 🎯 Understanding the Process

### What is Fine-Tuning?
Think of it like teaching a smart student (Gemma) a specific style of answering. The base model knows a lot, but fine-tuning makes it answer like the Dolphin dataset - more direct, less censored.

### What is LoRA?
Instead of retraining all 4 billion parameters (expensive!), LoRA only trains small "adapter" layers. This is:
- **Fast**: 10-100x faster
- **Cheap**: Uses way less VRAM
- **Reversible**: You can swap adapters or remove them

### Why Dolphin?
The Dolphin dataset by Eric Hartford removes refusal responses ("I can't help with that") and teaches the model to be helpful without unnecessary restrictions.

---

## 🐛 Troubleshooting

### "CUDA out of memory"
```python
# In train_gemma.py, reduce batch size:
per_device_train_batch_size=1  # Already at minimum
gradient_accumulation_steps=16  # Increase this

# Or reduce max_length:
max_length=1024  # Instead of 2048
```

### "Model not learning"
- Check learning rate (try 1e-4 or 5e-5)
- Increase epochs to 5-10
- Verify dataset is formatted correctly

### "Training too slow"
- Use smaller subset for testing first
- Reduce max_length to 1024
- Use gradient checkpointing

---

## 📊 Next Steps After Training

1. **Compare Before/After**: Test the base model vs fine-tuned on same prompts
2. **Merge LoRA**: Convert adapter to full model for faster inference
3. **Quantize for Speed**: Convert to GGUF for faster CPU/GPU inference
4. **Share Your Model**: Upload to Hugging Face Hub

---

## 🎓 Key Concepts Explained

| Term | What It Means |
|------|---------------|
| **LoRA** | Efficient fine-tuning by training small adapters |
| **Quantization** | Reducing precision (16-bit → 4-bit) to save memory |
| **Gradient Accumulation** | Simulating larger batches with limited VRAM |
| **Epochs** | Full passes through the dataset |
| **Learning Rate** | How big of steps the model takes while learning |

---

## ✅ Quick Start Checklist

- [ ] Install Python 3.10+
- [ ] Install CUDA Toolkit
- [ ] Create virtual environment
- [ ] Install all pip packages
- [ ] Download Dolphin dataset
- [ ] Format dataset
- [ ] Run training script
- [ ] Test fine-tuned model
- [ ] Compare results

---

## 🚀 Ready to Start?

Run these commands in order:

```bash
# 1. Setup
cd C:\Users\SKYNEON\Desktop\TestModal
python -m venv venv
.\venv\Scripts\activate

# 2. Install dependencies
python setup.py

# 3. Download and prepare
python download_dataset.py
python format_dataset.py

# 4. Train!
python train_gemma.py

# 5. Test
python test_model.py

# 6. Compare
python compare_models.py
```

---

**Need help?** You've got all the tools you need! Just run the scripts step by step. You've got this! 💪
