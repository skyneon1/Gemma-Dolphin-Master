"""
Download the Dolphin uncensored dataset from Hugging Face
"""
from datasets import load_dataset
from huggingface_hub import login

def main():
    print("="*60)
    print("DOWNLOADING DOLPHIN DATASET")
    print("="*60)
    
    # Optional: Login to Hugging Face (uncomment if needed)
    # print("\n📝 Logging in to Hugging Face...")
    # login()
    
    # Download the Dolphin dataset
    print("\n📦 Downloading ehartford/dolphin dataset...")
    print("This may take a few minutes depending on your internet speed...")
    
    try:
        dataset = load_dataset("ehartford/dolphin")
        
        # Save it locally
        print("\n💾 Saving dataset to disk...")
        dataset.save_to_disk("./dolphin_dataset")
        
        print("\n✅ Dataset downloaded successfully!")
        print(f"📊 Total training examples: {len(dataset['train'])}")
        
        # Show a sample
        print("\n" + "="*60)
        print("SAMPLE CONVERSATION FROM DATASET:")
        print("="*60)
        sample = dataset['train'][0]
        
        if 'conversations' in sample:
            for msg in sample['conversations'][:3]:  # Show first 3 messages
                role = msg.get('from', 'unknown')
                content = msg.get('value', '')
                print(f"\n[{role.upper()}]")
                print(content[:300] + "..." if len(content) > 300 else content)
        else:
            print(sample)
        
        print("\n" + "="*60)
        print("Next step: Run format_dataset.py to prepare for training")
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Make sure you have enough disk space (~10GB)")
        print("3. Try running: pip install --upgrade datasets")

if __name__ == "__main__":
    main()
