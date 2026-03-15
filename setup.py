"""
Setup script for Gemma 3:4B fine-tuning project
Checks dependencies and guides through setup
"""
import subprocess
import sys
import os

def check_python_version():
    """Check if Python version is 3.10+"""
    version = sys.version_info
    print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("❌ Python 3.10 or higher required")
        return False
    
    print("✅ Python version OK")
    return True

def check_cuda():
    """Check if CUDA is available"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
            return True
        else:
            print("⚠️  CUDA not available - will use CPU (very slow)")
            return False
    except ImportError:
        print("⚠️  PyTorch not installed yet")
        return False

def install_pytorch():
    """Install PyTorch with CUDA support"""
    print("\n📦 Installing PyTorch with CUDA support...")
    print("This may take a few minutes...\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install",
            "torch", "torchvision", "torchaudio",
            "--index-url", "https://download.pytorch.org/whl/cu118"
        ], check=True)
        print("✅ PyTorch installed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install PyTorch")
        return False

def install_requirements():
    """Install other required packages"""
    print("\n📦 Installing other dependencies...")
    print("This may take several minutes...\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "pip", "install",
            "-r", "requirements.txt"
        ], check=True)
        print("✅ All dependencies installed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install dependencies")
        return False

def create_directories():
    """Create necessary directories"""
    print("\n📁 Creating project directories...")
    
    directories = [
        "dolphin_dataset",
        "dolphin_formatted", 
        "gemma_dolphin_finetuned",
        "gemma_dolphin_final"
    ]
    
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
    
    print("✅ Directories created")

def main():
    print("="*70)
    print("GEMMA 3:4B FINE-TUNING SETUP")
    print("="*70)
    
    # Check Python version
    if not check_python_version():
        print("\n❌ Please upgrade Python to 3.10 or higher")
        return
    
    # Check if we're in a virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    
    if not in_venv:
        print("\n⚠️  Not in a virtual environment!")
        print("It's recommended to create one:")
        print("  python -m venv venv")
        print("  .\\venv\\Scripts\\activate  (Windows)")
        print("  source venv/bin/activate  (Linux/Mac)")
        
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    else:
        print("✅ Virtual environment detected")
    
    # Install PyTorch
    cuda_available = check_cuda()
    if not cuda_available:
        print("\n📦 Installing PyTorch...")
        if not install_pytorch():
            return
        
        # Check CUDA again after installation
        check_cuda()
    
    # Install other requirements
    if not install_requirements():
        return
    
    # Create directories
    create_directories()
    
    # Final summary
    print("\n" + "="*70)
    print("SETUP COMPLETE! 🎉")
    print("="*70)
    print("\nNext steps:")
    print("1. Run: python download_dataset.py")
    print("2. Run: python format_dataset.py")
    print("3. Run: python train_gemma.py")
    print("4. Run: python test_model.py")
    print("\n💡 See gemma_finetuning_guide.md for detailed instructions")
    print("="*70)

if __name__ == "__main__":
    main()
