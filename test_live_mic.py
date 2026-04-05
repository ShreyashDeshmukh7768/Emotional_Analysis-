"""
Simple script to test live microphone functionality without loading AI models.
"""
import sys
import logging
from services.microphone_recorder import InteractiveRecorder

logging.basicConfig(level=logging.INFO)

def main():
    print("Testing Live Microphone...")
    recorder = InteractiveRecorder(sample_rate=16000)
    audio_path = recorder.run_interactive()
    
    if audio_path:
        print(f"\n✅ Success! Audio recorded to: {audio_path}")
    else:
        print("\n❌ Failed to record audio.")
        sys.exit(1)

if __name__ == "__main__":
    main()
