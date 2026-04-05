"""
Testing & Demo Script

Provides various test scenarios and a testing interface for the emotion detection system.
"""

import logging
from pathlib import Path
from main import MultiModalEmotionSystem
from services.emotion_fusion import EmotionFusionEngine

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


class EmotionSystemTester:
    """Test suite for emotion detection system."""
    
    def __init__(self):
        """Initialize tester."""
        self.test_results = []
    
    def demo_text_emotion_detection(self):
        """Demo: Text emotion detection only."""
        from services.text_emotion import TextEmotionDetector
        
        print("\n" + "="*80)
        print("DEMO 1: Text Emotion Detection")
        print("="*80)
        
        detector = TextEmotionDetector()
        
        test_texts = [
            "I'm so happy about this wonderful news!",
            "I feel so sad and lonely right now.",
            "This is making me really angry!",
            "I'm nervous about the upcoming presentation.",
            "Everything is going well.",
        ]
        
        for text in test_texts:
            result = detector.detect_emotion(text)
            print(f"\nText: {text}")
            print(f"→ Emotion: {result['emotion']} "
                  f"(confidence: {result['confidence']:.2%})")
    
    def demo_voice_emotion_detection(self, audio_file):
        """Demo: Voice emotion detection only."""
        from services.voice_emotion import VoiceEmotionDetector
        
        print("\n" + "="*80)
        print("DEMO 2: Voice Emotion Detection")
        print("="*80)
        
        if not Path(audio_file).exists():
            print(f"Audio file not found: {audio_file}")
            return
        
        detector = VoiceEmotionDetector()
        result = detector.detect_emotion(audio_file)
        
        print(f"\nAudio file: {audio_file}")
        print(f"Emotion: {result['emotion']} "
              f"(confidence: {result['confidence']:.2%})")
        
        print("\nExtracted Audio Features:")
        features = result['features']
        for key, value in features.items():
            if not isinstance(value, list):
                print(f"  {key}: {value:.3f}") if isinstance(value, float) else print(f"  {key}: {value}")
    
    def demo_speech_to_text(self, audio_file):
        """Demo: Speech-to-text conversion."""
        from services.stt import SpeechToTextConverter
        
        print("\n" + "="*80)
        print("DEMO 3: Speech-to-Text Conversion")
        print("="*80)
        
        if not Path(audio_file).exists():
            print(f"Audio file not found: {audio_file}")
            return
        
        converter = SpeechToTextConverter(model_name='base')
        result = converter.transcribe(audio_file)
        
        print(f"\nAudio file: {audio_file}")
        print(f"Language: {result['language']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nTranscribed Text:")
        print(f"{result['text']}")
    
    def demo_emotion_fusion(self):
        """Demo: Emotion fusion with various scenarios."""
        print("\n" + "="*80)
        print("DEMO 4: Emotion Fusion Scenarios")
        print("="*80)
        
        engine = EmotionFusionEngine()
        
        # Scenario 1: Perfect agreement
        print("\nScenario 1: Perfect Agreement")
        print("-" * 40)
        text_result = {'emotion': 'happy', 'confidence': 0.9}
        voice_result = {'emotion': 'happy', 'confidence': 0.85}
        
        fusion = engine.fuse_emotions(text_result, voice_result)
        print(f"Text: {text_result['emotion']} ({text_result['confidence']:.0%})")
        print(f"Voice: {voice_result['emotion']} ({voice_result['confidence']:.0%})")
        print(f"→ Final: {fusion['final_emotion']} ({fusion['final_confidence']:.0%})")
        print(f"→ Conflict: {fusion['conflict_detected']}")
        
        # Scenario 2: Conflict - text happy, voice sad
        print("\nScenario 2: Conflict - Words Happy, Voice Sad")
        print("-" * 40)
        text_result = {'emotion': 'happy', 'confidence': 0.8}
        voice_result = {'emotion': 'sad', 'confidence': 0.75}
        
        fusion = engine.fuse_emotions(text_result, voice_result)
        print(f"Text: {text_result['emotion']} ({text_result['confidence']:.0%})")
        print(f"Voice: {voice_result['emotion']} ({voice_result['confidence']:.0%})")
        print(f"→ Final: {fusion['final_emotion']} ({fusion['final_confidence']:.0%})")
        print(f"→ Conflict: {fusion['conflict_detected']} "
              f"(intensity: {fusion['conflict_intensity']:.2f})")
        
        # Scenario 3: Conflict - text sad, voice happy
        print("\nScenario 3: Conflict - Words Sad, Voice Happy")
        print("-" * 40)
        text_result = {'emotion': 'sad', 'confidence': 0.7}
        voice_result = {'emotion': 'excited', 'confidence': 0.8}
        
        fusion = engine.fuse_emotions(text_result, voice_result)
        print(f"Text: {text_result['emotion']} ({text_result['confidence']:.0%})")
        print(f"Voice: {voice_result['emotion']} ({voice_result['confidence']:.0%})")
        print(f"→ Final: {fusion['final_emotion']} ({fusion['final_confidence']:.0%})")
        print(f"→ Conflict: {fusion['conflict_detected']} "
              f"(intensity: {fusion['conflict_intensity']:.2f})")
        
        # Scenario 4: Low confidence
        print("\nScenario 4: Low Confidence Detection")
        print("-" * 40)
        text_result = {'emotion': 'neutral', 'confidence': 0.45}
        voice_result = {'emotion': 'sad', 'confidence': 0.40}
        
        fusion = engine.fuse_emotions(text_result, voice_result)
        print(f"Text: {text_result['emotion']} ({text_result['confidence']:.0%})")
        print(f"Voice: {voice_result['emotion']} ({voice_result['confidence']:.0%})")
        print(f"→ Final: {fusion['final_emotion']} ({fusion['final_confidence']:.0%})")
        print(f"→ Conflict: {fusion['conflict_detected']} "
              f"(Low confidence triggers conflict flag)")
    
    def demo_response_generation(self):
        """Demo: Response generation for different scenarios."""
        from services.response_generator import EmpathyResponseGenerator
        
        print("\n" + "="*80)
        print("DEMO 5: Empathetic Response Generation")
        print("="*80)
        
        generator = EmpathyResponseGenerator()
        
        # Scenario 1: Happy emotion, no conflict
        print("\nScenario 1: Happy Emotion (No Conflict)")
        print("-" * 40)
        fusion_result = {
            'final_emotion': 'happy',
            'final_confidence': 0.9,
            'text_emotion': 'happy',
            'voice_emotion': 'happy',
            'conflict_detected': False,
            'conflict_intensity': 0.0
        }
        response = generator.generate_response(fusion_result)
        print(f"Response: {response['response']}")
        
        # Scenario 2: Conflict detected
        print("\nScenario 2: Conflict Detection")
        print("-" * 40)
        fusion_result = {
            'final_emotion': 'sad',
            'final_confidence': 0.75,
            'text_emotion': 'happy',
            'voice_emotion': 'sad',
            'conflict_detected': True,
            'conflict_intensity': 0.7,
            'fusion_details': {}
        }
        response = generator.generate_response(fusion_result)
        print(f"Response: {response['response']}")
        
        # Scenario 3: Low confidence
        print("\nScenario 3: Low Confidence Detection")
        print("-" * 40)
        fusion_result = {
            'final_emotion': 'neutral',
            'final_confidence': 0.4,
            'text_emotion': 'neutral',
            'voice_emotion': 'neutral',
            'conflict_detected': False,
            'conflict_intensity': 0.0
        }
        response = generator.generate_response(fusion_result)
        print(f"Response: {response['response']}")
    
    def full_system_test(self, audio_file):
        """Run complete system pipeline."""
        print("\n" + "="*80)
        print("FULL SYSTEM TEST")
        print("="*80)
        
        if not Path(audio_file).exists():
            print(f"Audio file not found: {audio_file}")
            return
        
        system = MultiModalEmotionSystem(stt_model='base')
        results = system.process_audio(audio_file, verbose=True)
        
        self.test_results.append(results)
        return results
    
    def run_all_demos(self, audio_file=None):
        """Run all demonstrations."""
        print("\n\n")
        print("╔" + "="*78 + "╗")
        print("║" + " "*20 + "EMOTION DETECTION SYSTEM - DEMO SUITE" + " "*22 + "║")
        print("╚" + "="*78 + "╝")
        
        # Demo 1: Text Emotion
        self.demo_text_emotion_detection()
        
        # Demo 2: Emotion Fusion
        self.demo_emotion_fusion()
        
        # Demo 3: Response Generation
        self.demo_response_generation()
        
        # Demo 4: Speech-to-Text (if audio available)
        if audio_file and Path(audio_file).exists():
            self.demo_speech_to_text(audio_file)
            self.demo_voice_emotion_detection(audio_file)
            self.full_system_test(audio_file)
        else:
            print("\n" + "="*80)
            print("DEMO: Speech-to-Text & Voice Analysis")
            print("="*80)
            print("Note: Provide an audio file path to run voice-based demos.")
            print("Usage: python test_system.py <audio_file_path>")
        
        print("\n\n" + "="*80)
        print("✓ Demo Suite Complete!")
        print("="*80 + "\n")


def main():
    """Main test runner."""
    import sys
    
    tester = EmotionSystemTester()
    
    if len(sys.argv) > 1:
        # Run demos with audio file
        audio_file = sys.argv[1]
        tester.run_all_demos(audio_file)
    else:
        # Run demos without audio (limited)
        tester.run_all_demos()


if __name__ == '__main__':
    main()
