# Gemma 3:4B Fine-Tuning with Dolphin Dataset 🚀

Quick-start guide for fine-tuning Gemma 3:4B with the uncensored Dolphin dataset.

## 📁 Your Files

- **gemma_finetuning_guide.md** - Complete detailed guide (read this!)
- **setup.py** - Automated setup script
- **requirements.txt** - All dependencies
- **download_dataset.py** - Downloads Dolphin dataset
- **format_dataset.py** - Formats data for Gemma
- **train_gemma.py** - Main training script
- **test_model.py** - Test your fine-tuned model
- **compare_models.py** - Compare base vs fine-tuned

## 🚀 Quick Start (5 Steps)

### 1️⃣ Create Virtual Environment
```bash
cd C:\Users\SKYNEON\Desktop\TestModal
python -m venv venv
.\venv\Scripts\activate
```

### 2️⃣ Install Dependencies
```bash
python setup.py
```
This will install PyTorch with CUDA and all other requirements.

### 3️⃣ Download & Prepare Dataset
```bash
python download_dataset.py
python format_dataset.py
```
Downloads the complete Dolphin dataset (~200k examples) and formats it for Gemma.

### 4️⃣ Train Your Model
```bash
python train_gemma.py
```
⏰ **Time estimate:**
- Test run (1000 examples): ~30 minutes
- Full dataset: 12-24 hours

Monitor progress: `tensorboard --logdir ./gemma_dolphin_finetuned/runs`

### 5️⃣ Test It!
```bash
python test_model.py
```
Runs test prompts and lets you chat with your model.

## 🔍 Compare Before & After
```bash
python compare_models.py
```
See side-by-side comparison of base vs fine-tuned model.

## 💡 What You're Building

A **locally-running, uncensored AI assistant** trained on:
- ✅ Direct, helpful responses
- ✅ No unnecessary refusals
- ✅ Coding, security, technical topics
- ✅ Honest, straightforward answers

## 📊 System Requirements

- **GPU**: NVIDIA with 12GB+ VRAM (RTX 3060 12GB or better)
- **RAM**: 16GB+ 
- **Storage**: 50GB free
- **Python**: 3.10+
- **CUDA**: 11.8 or 12.1

## 🛠️ Customization Options

### Use Less Data (Quick Test)
In `train_gemma.py`, set:
```python
USE_SUBSET = True
SUBSET_SIZE = 1000  # Instead of full 200k
```

### Train Longer
In `train_gemma.py`:
```python
num_train_epochs=5  # Instead of 3
```

### Reduce Memory Usage
In `train_gemma.py`:
```python
max_length=1024  # Instead of 2048
```

## 📚 Documentation

For detailed explanations, troubleshooting, and advanced options:
👉 **Read gemma_finetuning_guide.md**

## 🎯 Expected Results

After training, your model should:
- ✅ Provide direct coding help without refusals
- ✅ Give straightforward security/hacking explanations
- ✅ Write scripts and tools when asked
- ✅ Be more conversational and less "corporate"
- ✅ Still maintain helpful, non-harmful responses

## 🐛 Common Issues

**"CUDA out of memory"**
- Reduce `max_length` to 1024
- Increase `gradient_accumulation_steps` to 16

**"Dataset not found"**
- Run `download_dataset.py` first
- Check internet connection

**"Slow training"**
- Verify GPU is detected: `python -c "import torch; print(torch.cuda.is_available())"`
- Use smaller subset for testing

## 📝 Training Progress

Track your training:
1. Open new terminal
2. Run: `tensorboard --logdir ./gemma_dolphin_finetuned/runs`
3. Open: http://localhost:6006

## 🎓 Learning Resources

- **LoRA**: Efficient fine-tuning technique (only trains small adapters)
- **Quantization**: Reduces model size (4-bit = fits in 12GB VRAM)
- **Dolphin**: Uncensored dataset by Eric Hartford
- **Gradient Accumulation**: Simulates larger batches with limited VRAM

## 🚦 Workflow Summary

```
1. Setup → 2. Download → 3. Format → 4. Train → 5. Test → 6. Compare
   ↓           ↓            ↓          ↓         ↓         ↓
setup.py   download_   format_    train_    test_     compare_
           dataset.py  dataset.py  gemma.py  model.py  models.py
```

## 💪 You've Got This!

This is a complete, production-ready fine-tuning setup. Take it one step at a time, and you'll have your own uncensored AI assistant running locally!

Need help? Just ask! 🙋‍♂️

---

**Created with ❤️ for learning and experimentation**
