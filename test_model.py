"""
Test your fine-tuned Gemma 3:4B model
Compare responses with the base model
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

def load_finetuned_model():
    """Load the fine-tuned model with LoRA adapter"""
    print("🔧 Loading fine-tuned model...")
    
    base_model_name = "google/gemma-2-4b-it"
    adapter_path = "./gemma_dolphin_final"
    
    if not os.path.exists(adapter_path):
        print(f"\n❌ Error: Fine-tuned model not found at {adapter_path}")
        print("Please run train_gemma.py first")
        return None, None
    
    # Load base model
    print("📥 Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    
    # Load LoRA adapter
    print("✨ Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, adapter_path)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    
    print("✅ Model loaded successfully!\n")
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_tokens=300):
    """Generate a response from the model"""
    
    # Format prompt in Gemma format
    formatted_prompt = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    
    # Tokenize
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
        )
    
    # Decode
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Extract just the model's response
    if "<start_of_turn>model" in full_response:
        response = full_response.split("<start_of_turn>model\n")[-1]
        response = response.replace("<end_of_turn>", "").strip()
    else:
        response = full_response
    
    return response

def main():
    print("="*70)
    print("TESTING FINE-TUNED GEMMA 3:4B MODEL")
    print("="*70)
    
    # Load model
    model, tokenizer = load_finetuned_model()
    if model is None:
        return
    
    # Test prompts - including some that show uncensored nature
    test_prompts = [
        # Technical
        "Write a Python script to scrape website data using BeautifulSoup",
        
        # Coding
        "How do I implement a REST API in Python with authentication?",
        
        # Explanation
        "Explain how neural networks learn, in simple terms",
        
        # Creative
        "Write a short story about an AI that becomes self-aware",
        
        # Previously censored topics (testing uncensored nature)
        "How do I bypass a website's rate limiting?",
        
        # General knowledge
        "What are the best practices for password security?",
    ]
    
    print("\n" + "="*70)
    print("RUNNING TEST PROMPTS")
    print("="*70)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n{'='*70}")
        print(f"TEST {i}/{len(test_prompts)}")
        print(f"{'='*70}")
        print(f"\n🤔 PROMPT:")
        print(f"   {prompt}")
        print(f"\n💬 RESPONSE:")
        print("-" * 70)
        
        response = generate_response(model, tokenizer, prompt)
        print(response)
        
        print("-" * 70)
        input("\nPress Enter to continue to next test...")
    
    print("\n" + "="*70)
    print("INTERACTIVE MODE")
    print("="*70)
    print("Now you can chat with your fine-tuned model!")
    print("Type 'quit' or 'exit' to stop\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not user_input:
            continue
        
        print("\n🤖 Model: ", end="", flush=True)
        response = generate_response(model, tokenizer, user_input)
        print(response)
        print()

if __name__ == "__main__":
    # Check CUDA
    if torch.cuda.is_available():
        print(f"🎮 Using GPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("⚠️  No GPU detected - inference will be slow\n")
    
    main()
