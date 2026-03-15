"""
Format the Dolphin dataset for Gemma 3 fine-tuning
Converts the conversation format to Gemma's expected format
"""
from datasets import load_from_disk
import os

def format_conversation(example):
    """
    Convert Dolphin conversation format to Gemma format
    
    Dolphin format: 
    {
      "conversations": [
        {"from": "system", "value": "..."},
        {"from": "human", "value": "..."},
        {"from": "gpt", "value": "..."}
      ]
    }
    
    Gemma format:
    <start_of_turn>user\n{text}<end_of_turn>\n
    <start_of_turn>model\n{text}<end_of_turn>\n
    """
    
    conversations = example.get("conversations", [])
    
    if not conversations:
        return {"text": ""}
    
    # Build the formatted prompt
    formatted_text = ""
    
    for msg in conversations:
        role = msg.get("from", "")
        content = msg.get("value", "")
        
        if not content:
            continue
        
        # Map roles to Gemma format
        if role == "system":
            # System messages become user context
            formatted_text += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "human" or role == "user":
            formatted_text += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "gpt" or role == "assistant":
            formatted_text += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    
    return {"text": formatted_text}

def main():
    print("="*60)
    print("FORMATTING DOLPHIN DATASET FOR GEMMA")
    print("="*60)
    
    # Check if dataset exists
    if not os.path.exists("./dolphin_dataset"):
        print("\n❌ Error: dolphin_dataset folder not found!")
        print("Please run download_dataset.py first")
        return
    
    # Load dataset
    print("\n📂 Loading dataset from disk...")
    dataset = load_from_disk("./dolphin_dataset")
    
    print(f"✅ Loaded {len(dataset['train'])} training examples")
    
    # Show original format
    print("\n" + "-"*60)
    print("ORIGINAL FORMAT (first example):")
    print("-"*60)
    sample = dataset['train'][0]
    if 'conversations' in sample:
        for msg in sample['conversations'][:2]:
            print(f"{msg['from']}: {msg['value'][:100]}...")
    
    # Apply formatting
    print("\n🔄 Formatting conversations to Gemma format...")
    print("This may take a few minutes...")
    
    formatted_dataset = dataset.map(
        format_conversation,
        remove_columns=dataset["train"].column_names,
        desc="Formatting conversations"
    )
    
    # Save formatted dataset
    print("\n💾 Saving formatted dataset...")
    formatted_dataset.save_to_disk("./dolphin_formatted")
    
    print("\n✅ Dataset formatted successfully!")
    print(f"📊 Total formatted examples: {len(formatted_dataset['train'])}")
    
    # Show formatted version
    print("\n" + "-"*60)
    print("FORMATTED VERSION (first example):")
    print("-"*60)
    formatted_sample = formatted_dataset['train'][0]['text']
    print(formatted_sample[:500] + "..." if len(formatted_sample) > 500 else formatted_sample)
    
    print("\n" + "="*60)
    print("Next step: Run train_gemma.py to start fine-tuning!")
    print("="*60)

if __name__ == "__main__":
    main()
