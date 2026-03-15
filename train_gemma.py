"""
Fine-tune Gemma 3:4B with the Dolphin dataset using LoRA
Optimized for 12GB VRAM GPUs
"""
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
import os

def main():
    print("="*70)
    print("FINE-TUNING GEMMA 3:4B WITH DOLPHIN DATASET")
    print("="*70)
    
    # Check if dataset exists
    if not os.path.exists("./dolphin_formatted"):
        print("\n❌ Error: dolphin_formatted folder not found!")
        print("Please run format_dataset.py first")
        return
    
    # === 1. Load Dataset ===
    print("\n📂 Loading formatted dataset...")
    dataset = load_from_disk("./dolphin_formatted")
    
    total_examples = len(dataset['train'])
    print(f"✅ Loaded {total_examples} training examples")
    
    # Optional: Use subset for quick testing (comment out to use full dataset)
    USE_SUBSET = False  # Set to True for quick testing
    SUBSET_SIZE = 1000
    
    if USE_SUBSET:
        print(f"\n⚠️  Using subset of {SUBSET_SIZE} examples for testing")
        dataset['train'] = dataset['train'].select(range(SUBSET_SIZE))
    
    # === 2. Load Model & Tokenizer ===
    model_name = "google/gemma-2-4b-it"
    print(f"\n🤖 Loading model: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    # Configure 4-bit quantization for memory efficiency
    print("⚙️  Configuring 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    print("📥 Loading model (this may take a few minutes)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    print("🔧 Preparing model for k-bit training...")
    model = prepare_model_for_kbit_training(model)
    
    # === 3. Configure LoRA ===
    print("\n🎯 Configuring LoRA (Low-Rank Adaptation)...")
    lora_config = LoraConfig(
        r=16,                    # Rank of update matrices
        lora_alpha=32,           # Scaling factor
        target_modules=[         # Which layers to adapt
            "q_proj", 
            "k_proj", 
            "v_proj", 
            "o_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    print("✨ Applying LoRA to model...")
    model = get_peft_model(model, lora_config)
    
    # Show trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n📊 Trainable parameters: {trainable_params:,} / {total_params:,}")
    print(f"   Percentage: {100 * trainable_params / total_params:.2f}%")
    
    # === 4. Tokenize Dataset ===
    print("\n🔤 Tokenizing dataset...")
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=2048,        # Adjust if running out of memory
            padding="max_length",
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing"
    )
    
    print(f"✅ Tokenized {len(tokenized_dataset['train'])} examples")
    
    # === 5. Training Configuration ===
    print("\n⚙️  Setting up training configuration...")
    
    training_args = TrainingArguments(
        output_dir="./gemma_dolphin_finetuned",
        num_train_epochs=3,                      # Number of training epochs
        per_device_train_batch_size=1,           # Batch size per GPU
        gradient_accumulation_steps=8,           # Accumulate gradients (effective batch = 8)
        learning_rate=2e-4,                      # Learning rate
        fp16=True,                               # Mixed precision training
        logging_steps=10,                        # Log every 10 steps
        save_steps=500,                          # Save checkpoint every 500 steps
        save_total_limit=3,                      # Keep only 3 checkpoints
        warmup_steps=100,                        # Warmup steps
        optim="paged_adamw_8bit",               # Memory-efficient optimizer
        report_to="tensorboard",                 # Use tensorboard for logging
        gradient_checkpointing=True,             # Save memory
        max_grad_norm=0.3,                       # Gradient clipping
    )
    
    # === 6. Data Collator ===
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    # === 7. Create Trainer ===
    print("👨‍🏫 Creating trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        data_collator=data_collator,
    )
    
    # === 8. Calculate training info ===
    effective_batch_size = (
        training_args.per_device_train_batch_size * 
        training_args.gradient_accumulation_steps
    )
    steps_per_epoch = len(tokenized_dataset['train']) // effective_batch_size
    total_steps = steps_per_epoch * training_args.num_train_epochs
    
    print("\n" + "="*70)
    print("TRAINING CONFIGURATION")
    print("="*70)
    print(f"📊 Training examples: {len(tokenized_dataset['train']):,}")
    print(f"🔄 Epochs: {training_args.num_train_epochs}")
    print(f"📦 Batch size (per device): {training_args.per_device_train_batch_size}")
    print(f"📈 Gradient accumulation steps: {training_args.gradient_accumulation_steps}")
    print(f"🎯 Effective batch size: {effective_batch_size}")
    print(f"📉 Learning rate: {training_args.learning_rate}")
    print(f"⏱️  Steps per epoch: {steps_per_epoch}")
    print(f"🎯 Total training steps: {total_steps}")
    print(f"💾 Save every: {training_args.save_steps} steps")
    print("="*70)
    
    # === 9. Train! ===
    print("\n🚀 Starting training...")
    print("💡 Tip: Open another terminal and run 'tensorboard --logdir ./gemma_dolphin_finetuned/runs'")
    print("   to monitor training progress at http://localhost:6006")
    print("\n" + "-"*70)
    
    try:
        trainer.train()
        
        print("\n" + "="*70)
        print("✅ TRAINING COMPLETE!")
        print("="*70)
        
        # === 10. Save the Model ===
        print("\n💾 Saving fine-tuned model...")
        model.save_pretrained("./gemma_dolphin_final")
        tokenizer.save_pretrained("./gemma_dolphin_final")
        
        print("\n✅ Model saved to ./gemma_dolphin_final")
        print("\n" + "="*70)
        print("Next step: Run test_model.py to test your fine-tuned model!")
        print("="*70)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("💾 Saving current progress...")
        model.save_pretrained("./gemma_dolphin_interrupted")
        tokenizer.save_pretrained("./gemma_dolphin_interrupted")
        print("✅ Progress saved to ./gemma_dolphin_interrupted")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        print("\nTroubleshooting:")
        print("1. Check CUDA/GPU availability: python -c 'import torch; print(torch.cuda.is_available())'")
        print("2. Reduce batch size or max_length if out of memory")
        print("3. Make sure all dependencies are installed correctly")
        raise

if __name__ == "__main__":
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("\n⚠️  WARNING: CUDA not available! Training will be very slow on CPU.")
        print("Make sure you have:")
        print("1. NVIDIA GPU")
        print("2. CUDA Toolkit installed")
        print("3. PyTorch with CUDA support: pip install torch --index-url https://download.pytorch.org/whl/cu118")
        
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            exit()
    
    main()
