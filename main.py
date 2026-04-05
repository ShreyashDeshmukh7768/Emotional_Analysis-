"""
Multi-Modal Emotion Detection & Empathetic Response System

Main entry point for the emotion detection system.

This system detects user emotions using both text content and voice tone,
resolves conflicts between them, and generates empathetic, contextual responses.

Usage:
    python main.py <audio_file_path>
    
Example:
    python main.py data/sample_audio.wav
"""

import sys
import logging
from pathlib import Path
from typing import Dict, Optional

# Import all service modules
from services.stt import SpeechToTextConverter
from services.text_emotion import TextEmotionDetector
from services.voice_emotion import VoiceEmotionDetector
from services.emotion_fusion import EmotionFusionEngine
from services.response_generator import EmpathyResponseGenerator
from services.microphone_recorder import InteractiveRecorder

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MultiModalEmotionSystem:
    """
    Main orchestrator for the emotion detection system.
    
    Coordinates speech-to-text, emotion detection (text and voice),
    emotion fusion, and empathetic response generation.
    """
    
    def __init__(self, stt_model: str = 'base'):
        """
        Initialize the emotion detection system.
        
        Args:
            stt_model: Whisper model size (tiny, base, small, medium, large)
        """
        logger.info("Initializing MultiModalEmotionSystem...")
        
        try:
            # Initialize all components
            self.stt_converter = SpeechToTextConverter(model_name=stt_model)
            self.text_detector = TextEmotionDetector()
            self.voice_detector = VoiceEmotionDetector()
            self.fusion_engine = EmotionFusionEngine()
            self.response_generator = EmpathyResponseGenerator()
            
            logger.info("✓ All system components initialized successfully")
        
        except Exception as e:
            logger.error(f"Failed to initialize system: {str(e)}")
            raise
    
    def process_audio(self, audio_path: str, verbose: bool = True) -> Dict:
        """
        Complete pipeline: Process audio and return emotion analysis + response.
        
        Args:
            audio_path: Path to audio file
            verbose: If True, show brief output only
        
        Returns:
            Dictionary containing full analysis results
        """
        results = {}
        
        try:
            # Step 1: Speech-to-Text
            transcription = self.stt_converter.transcribe(audio_path)
            results['transcribed_text'] = transcription['text']
            results['language'] = transcription['language']
            results['transcription_confidence'] = transcription['confidence']
            
            # Step 2: Text-Based Emotion Detection
            text_emotion = self.text_detector.detect_emotion(transcription['text'])
            results['text_emotion_result'] = text_emotion
            
            # Step 3: Voice-Based Emotion Detection
            voice_emotion = self.voice_detector.detect_emotion(audio_path)
            results['voice_emotion_result'] = voice_emotion
            
            # Step 4: Emotion Fusion with Dynamic Weighting
            fusion_result = self.fusion_engine.fuse_emotions(
                text_emotion, 
                voice_emotion
            )
            results['fusion_result'] = fusion_result
            
            # Step 4.5: Comprehensive Emotional State Analysis
            comprehensive_analysis = self.fusion_engine.analyze_emotional_state(
                text_emotion,
                voice_emotion
            )
            results['comprehensive_analysis'] = comprehensive_analysis
            
            # Step 5: Generate Empathetic Response
            response = self.response_generator.generate_response(
                fusion_result,
                transcription['text'],
                intensity_emotion=comprehensive_analysis['intensity_emotion']
            )
            results['response'] = response
            
            # Display only required details
            if verbose:
                self._print_required_details(results)
            
            return results
        
        except FileNotFoundError as e:
            logger.error(f"Audio file not found: {str(e)}")
            raise
        
        except Exception as e:
            logger.error(f"Error processing audio: {str(e)}")
            raise
    
    def _print_required_details(self, results: Dict) -> None:
        """Print only required details without verbose output."""
        comp_analysis = results['comprehensive_analysis']
        fusion = results['fusion_result']
        voice_result = results['voice_emotion_result']
        text_result = results['text_emotion_result']
        response = results['response']
        
        print("\n" + "="*80)
        print("EMOTION DETECTION RESULTS")
        print("="*80)
        
        print(f"\n📝 Transcription: {results['transcribed_text']}")
        
        print(f"\n💬 Text Emotion: {text_result['emotion'].upper()} ({text_result['confidence']:.0%})")
        intensity_str = voice_result.get('intensity') or 'unknown'
        print(f"🎙️  Voice Emotion: {voice_result['emotion'].upper()} ({voice_result['confidence']:.0%}) - Intensity: {intensity_str.upper()}")
        
        print(f"\n🔀 Final Analysis:")
        print(f"   Emotion: {fusion['final_emotion'].upper()}")
        print(f"   Intensity: {comp_analysis['intensity_emotion'].upper()}")
        print(f"   Confidence: {fusion['final_confidence']:.0%}")
        
        if fusion['conflict_detected']:
            print(f"   Conflict: {fusion['conflict_type'].upper()} (Severity: {fusion['conflict_severity']:.0%})")
        
        print(f"\n💭 Response: {response['response']}")
        print("\n" + "="*80 + "\n")
    
    def get_system_info(self) -> Dict:
        """Get information about system components."""
        return {
            'stt_model': self.stt_converter.model_name,
            'text_emotion_model': self.text_detector.model_name,
            'voice_emotion_model': 'Custom acoustic feature extraction',
            'fusion_weights': self.fusion_engine.get_fusion_weights()
        }


def main():
    """Main entry point."""
    
    if len(sys.argv) < 2:
        print("\n🎯 Multi-Modal Emotion Detection & Empathetic Response System")
        print("="*80)
        print("\nUsage:")
        print("  python main.py --live [--device DEVICE_ID]    Record from microphone")
        print("  python main.py --list-devices                 Show available input devices")
        print("  python main.py <audio_file_path> [--quiet]    Process existing audio file")
        print("\nArguments:")
        print("  --live                : Record from live microphone")
        print("  --list-devices        : List available audio input devices")
        print("  --device DEVICE_ID    : Use specific audio device (use with --live)")
        print("  --quiet               : Suppress detailed output (optional)")
        print("\nExamples:")
        print("  python main.py --live")
        print("  python main.py --live --device 1")
        print("  python main.py --list-devices")
        print("  python main.py data/sample_audio.wav")
        print("  python main.py data/sample_audio.wav --quiet")
        print("\nSupported Audio Formats: WAV, MP3, OGG, FLAC")
        print("="*80 + "\n")
        
        sys.exit(1)
    
    # Parse command line arguments
    args = sys.argv[1:]
    
    # Handle list-devices flag
    if '--list-devices' in args:
        try:
            recorder = InteractiveRecorder()
            recorder.recorder.list_input_devices()
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")
            logger.exception("Device listing error")
            sys.exit(1)
        sys.exit(0)
    
    # Handle live recording mode
    if '--live' in args:
        try:
            # Check for device index
            device_id = None
            if '--device' in args:
                try:
                    device_idx = args.index('--device')
                    device_id = int(args[device_idx + 1])
                except (ValueError, IndexError):
                    print("\n❌ Error: Invalid device ID\n")
                    sys.exit(1)
            
            print("\n🚀 Starting Live Microphone Recording...\n")
            
            # Record from microphone
            recorder = InteractiveRecorder(sample_rate=16000)
            audio_path = recorder.run_interactive(device_index=device_id)
            
            if not audio_path:
                print("❌ No audio recorded\n")
                sys.exit(1)
            
            # Process the recorded audio
            print("🚀 Starting Multi-Modal Emotion Detection System...\n")
            system = MultiModalEmotionSystem(stt_model='base')
            
            # Print system info
            system_info = system.get_system_info()
            print(f"System Configuration:")
            print(f"  - STT Model: {system_info['stt_model']}")
            print(f"  - Text Emotion Model: {system_info['text_emotion_model']}")
            print(f"  - Voice Emotion Model: {system_info['voice_emotion_model']}")
            print(f"  - Fusion Mode: Dynamic weighting based on confidence")
            print(f"  - Default Weights: Text={system_info['fusion_weights']['default_text_weight']:.1%}, "
                  f"Voice={system_info['fusion_weights']['default_voice_weight']:.1%}")
            print(f"  - Features: Conflict detection, Intensity levels, Audio quality assessment\n")
            
            # Process audio
            results = system.process_audio(audio_path, verbose=True)
            
            # Return success
            print("✅ Analysis complete!\n")
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Processing interrupted by user.\n")
            sys.exit(130)
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")
            logger.exception("Fatal error")
            sys.exit(1)
    
    else:
        # File-based mode
        audio_path = args[0]
        verbose = '--quiet' not in args
        
        # Check if file exists
        if not Path(audio_path).exists():
            print(f"\n❌ Error: Audio file not found: {audio_path}\n")
            sys.exit(1)
        
        try:
            # Initialize system
            print("\n🚀 Starting Multi-Modal Emotion Detection System...\n")
            system = MultiModalEmotionSystem(stt_model='base')
            
            # Print system info
            system_info = system.get_system_info()
            print(f"System Configuration:")
            print(f"  - STT Model: {system_info['stt_model']}")
            print(f"  - Text Emotion Model: {system_info['text_emotion_model']}")
            print(f"  - Voice Emotion Model: {system_info['voice_emotion_model']}")
            print(f"  - Fusion Mode: Dynamic weighting based on confidence")
            print(f"  - Default Weights: Text={system_info['fusion_weights']['default_text_weight']:.1%}, "
                  f"Voice={system_info['fusion_weights']['default_voice_weight']:.1%}")
            print(f"  - Features: Conflict detection, Intensity levels, Audio quality assessment\n")
            
            # Process audio
            results = system.process_audio(audio_path, verbose=verbose)
            
            # Return success
            print("✅ Analysis complete!\n")
            
        except KeyboardInterrupt:
            print("\n\n⚠️  Processing interrupted by user.\n")
            sys.exit(130)
        
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")
            logger.exception("Fatal error")
            sys.exit(1)


if __name__ == '__main__':
    main()
