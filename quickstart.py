#!/usr/bin/env python3
"""
QUICK START GUIDE

This script helps you get started with the emotion detection system.
"""

import sys
import os
from pathlib import Path


def print_welcome():
    """Print welcome message."""
    print("\n" + "="*80)
    print(" "*15 + "🎯 Multi-Modal Emotion Detection System")
    print(" "*20 + "Quick Start Guide")
    print("="*80 + "\n")


def check_requirements():
    """Check if Python and dependencies are available."""
    print("📋 Checking requirements...\n")
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required. You have:", sys.version)
        sys.exit(1)
    
    print(f"✓ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Check key packages
    required_packages = {
        'librosa': 'Audio processing',
        'whisper': 'Speech-to-Text',
        'transformers': 'Text emotion detection',
        'torch': 'Deep learning framework',
        'numpy': 'Numerical computing',
    }
    
    missing = []
    for package, purpose in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {package:15} ({purpose})")
        except ImportError:
            print(f"❌ {package:15} ({purpose}) - MISSING")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\nRun: pip install -r requirements.txt\n")
        return False
    
    print("\n✓ All dependencies installed!\n")
    return True


def show_usage_examples():
    """Show usage examples."""
    print("\n" + "="*80)
    print("📚 Usage Examples")
    print("="*80 + "\n")
    
    examples = [
        ("Basic Usage", "python main.py data/sample_audio.wav"),
        ("Quiet Mode", "python main.py audio.wav --quiet"),
        ("Demo Tests", "python test_system.py"),
        ("Full Test", "python test_system.py data/audio.wav"),
    ]
    
    for title, command in examples:
        print(f"  {title}:")
        print(f"    $ {command}\n")


def show_features():
    """Show key features."""
    print("\n" + "="*80)
    print("✨ Key Features")
    print("="*80 + "\n")
    
    features = [
        "Multi-modal emotion detection (text + voice)",
        "Intelligent conflict detection",
        "Acoustic feature analysis",
        "Empathetic response generation",
        "Offline operation (no APIs)",
        "Production-ready code",
        "Comprehensive documentation",
        "Testing framework included",
    ]
    
    for i, feature in enumerate(features, 1):
        print(f"  {i}. {feature}")
    
    print()


def show_emotions():
    """Show supported emotions."""
    print("\n" + "="*80)
    print("😊 Supported Emotions")
    print("="*80 + "\n")
    
    emotions = {
        "😊 Happy": "High pitch, high energy, fast speech",
        "😢 Sad": "Low pitch, low energy, slow speech",
        "😠 Angry": "High variation, high energy, fast speech",
        "😨 Fear": "Very high pitch, high tension",
        "😐 Neutral": "Normal range, moderate energy",
        "🤩 Excited": "High pitch, high energy, fast",
        "👍 Positive": "Upbeat tone, good energy",
        "😲 Surprised": "Sudden pitch change, elevated",
    }
    
    for emotion, description in emotions.items():
        print(f"  {emotion:15} - {description}")
    
    print()


def show_next_steps():
    """Show next steps."""
    print("\n" + "="*80)
    print("🚀 Next Steps")
    print("="*80 + "\n")
    
    steps = [
        ("1. Try it out", "python main.py data/sample_audio.wav"),
        ("2. View full docs", "cat README.md"),
        ("3. Run tests", "python test_system.py"),
        ("4. See advanced usage", "cat ADVANCED_USAGE.md"),
        ("5. Integrate", "See ADVANCED_USAGE.md for examples"),
    ]
    
    for step, action in steps:
        print(f"  {step}")
        print(f"    → {action}\n")


def show_help():
    """Show detailed help."""
    print("\n" + "="*80)
    print("💡 Need Help?")
    print("="*80 + "\n")
    
    help_items = [
        ("Installation Issues", "See README.md - Troubleshooting section"),
        ("Model Download Slow", "Whisper downloads ~1.5GB on first run"),
        ("Out of Memory", "Use smaller model: stt_model='tiny'"),
        ("No Audio File", "Create test audio or use provided sample"),
        ("Want More Details", "Check README.md (1500+ lines of docs)"),
        ("Advanced Usage", "See ADVANCED_USAGE.md (15+ examples)"),
    ]
    
    for issue, solution in help_items:
        print(f"  Q: {issue}")
        print(f"  A: {solution}\n")


def main():
    """Main quick start flow."""
    print_welcome()
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Please install missing packages and try again.\n")
        return 1
    
    # Show features
    show_features()
    
    # Show emotions
    show_emotions()
    
    # Show usage
    show_usage_examples()
    
    # Show next steps
    show_next_steps()
    
    # Show help
    show_help()
    
    # Final message
    print("\n" + "="*80)
    print("✅ You're ready to go!")
    print("="*80)
    print("\nTry: python main.py data/sample_audio.wav\n")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
