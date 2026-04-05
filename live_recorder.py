#!/usr/bin/env python3
"""
Quick Live Recorder Script

Simple interface to record audio and detect emotions in real-time.
Just run: python live_recorder.py

No command-line arguments needed!
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from services.microphone_recorder import InteractiveRecorder
from main import MultiModalEmotionSystem


def main():
    """Main entry point for live recorder."""
    
    print("\n" + "="*80)
    print("🎤 EMOTIONAL ANALYSIS - LIVE MICROPHONE RECORDER")
    print("="*80)
    
    try:
        # List available devices
        print("\n📍 Checking available audio devices...\n")
        
        recorder = InteractiveRecorder(sample_rate=16000)
        recorder.recorder.list_input_devices()
        
        # Ask user if they want to use default device
        print("Using default audio device.")
        print("\nIf you want to use a different device, use:")
        print("  python main.py --list-devices  (to see device IDs)")
        print("  python main.py --live --device <ID>  (to use specific device)")
        
        input("\nPress ENTER to continue with default device...")
        
        # Record from microphone
        print("\n🎤 Starting recording from microphone...\n")
        audio_path = recorder.run_interactive(device_index=None)
        
        if not audio_path:
            print("❌ No audio recorded. Exiting.\n")
            return
        
        # Process the recorded audio
        print("\n" + "="*80)
        print("📊 ANALYZING EMOTION...")
        print("="*80 + "\n")
        
        system = MultiModalEmotionSystem(stt_model='base')
        
        # Print system info
        system_info = system.get_system_info()
        print(f"System Configuration:")
        print(f"  - STT Model: {system_info['stt_model']}")
        print(f"  - Text Emotion Model: {system_info['text_emotion_model']}")
        print(f"  - Voice Emotion Model: {system_info['voice_emotion_model']}\n")
        
        # Process audio
        results = system.process_audio(audio_path, verbose=True)
        
        print("✅ Emotion analysis complete!\n")
        print(f"📁 Recording saved to: {audio_path}\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user.\n")
        sys.exit(130)
    except Exception as e:
        print(f"\n❌ Error: {str(e)}\n")
        import logging
        logging.exception("Error")
        sys.exit(1)


if __name__ == '__main__':
    main()
