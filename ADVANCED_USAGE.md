"""
Advanced Usage Guide

Comprehensive guide for advanced usage scenarios and customization.
"""

# ============================================================================
# 1. PROGRAMMATIC USAGE - Integration into Other Projects
# ============================================================================

"""
Example 1: Basic Integration
"""
from main import MultiModalEmotionSystem

# Initialize system
system = MultiModalEmotionSystem(stt_model='base')

# Process single audio file
results = system.process_audio('user_audio.wav', verbose=False)

# Extract results
final_emotion = results['fusion_result']['final_emotion']
confidence = results['fusion_result']['final_confidence']
response = results['response']['response']

print(f"Detected emotion: {final_emotion}")
print(f"System response: {response}")


# ============================================================================
# 2. BATCH PROCESSING - Multiple Audio Files
# ============================================================================

"""
Example 2: Process Multiple Audio Files
"""
import glob
from pathlib import Path

system = MultiModalEmotionSystem()
audio_files = glob.glob('data/*.wav')
results = []

for audio_file in audio_files:
    result = system.process_audio(audio_file, verbose=False)
    results.append({
        'file': audio_file,
        'emotion': result['fusion_result']['final_emotion'],
        'confidence': result['fusion_result']['final_confidence']
    })

# Analyze trends
positive_count = sum(1 for r in results if r['emotion'] in ['happy', 'excited', 'positive'])
print(f"Positive emotions: {positive_count}/{len(results)}")


# ============================================================================
# 3. MODULE-LEVEL ACCESS - Using Individual Components
# ============================================================================

"""
Example 3: Direct Component Usage
"""
from services.stt import SpeechToTextConverter
from services.text_emotion import TextEmotionDetector
from services.voice_emotion import VoiceEmotionDetector
from services.emotion_fusion import EmotionFusionEngine
from services.response_generator import EmpathyResponseGenerator

# Initialize each component separately
stt = SpeechToTextConverter(model_name='tiny')  # Faster variant
text_detector = TextEmotionDetector()
voice_detector = VoiceEmotionDetector()
fusion_engine = EmotionFusionEngine(text_weight=0.3, voice_weight=0.7)
response_gen = EmpathyResponseGenerator()

# Manual pipeline
transcription = stt.transcribe('audio.wav')
text_emotion = text_detector.detect_emotion(transcription['text'])
voice_emotion = voice_detector.detect_emotion('audio.wav')
fusion = fusion_engine.fuse_emotions(text_emotion, voice_emotion)
response = response_gen.generate_response(fusion)


# ============================================================================
# 4. CUSTOM WEIGHTS - Priority Adjustments
# ============================================================================

"""
Example 4: Adjusting Fusion Weights

Different scenarios may benefit from different weights:
- For suspicious detection: voice_weight > text_weight (detect deception)
- For accessibility: text_weight > voice_weight (might have voice issues)
- Balanced: Equal weights
"""

from services.emotion_fusion import EmotionFusionEngine

# Scenario: Detect potential deception (trust voice more)
deception_detector = EmotionFusionEngine(text_weight=0.2, voice_weight=0.8)

# Scenario: Balanced detection
balanced_engine = EmotionFusionEngine(text_weight=0.5, voice_weight=0.5)

# Scenario: Trust written words more
text_priority_engine = EmotionFusionEngine(text_weight=0.7, voice_weight=0.3)


# ============================================================================
# 5. TEXT-ONLY PROCESSING - Without Audio
# ============================================================================

"""
Example 5: Text-Only Emotion Detection

Useful for chat applications or when audio isn't available
"""
from services.text_emotion import TextEmotionDetector

detector = TextEmotionDetector()

texts = [
    "I love this!",
    "This is terrible.",
    "I'm not sure about this...",
    "THAT'S AMAZING!!!",
    "meh, it's okay I guess"
]

for text in texts:
    result = detector.detect_emotion(text)
    print(f"{text:30} → {result['emotion']:10} ({result['confidence']:.2%})")


# ============================================================================
# 6. VOICE-ONLY PROCESSING - Without Text
# ============================================================================

"""
Example 6: Voice-Only Emotion Detection

Useful for understanding emotional tone without transcription
"""
from services.voice_emotion import VoiceEmotionDetector

detector = VoiceEmotionDetector()

audio_files = ['happy.wav', 'sad.wav', 'angry.wav']

for audio_file in audio_files:
    result = detector.detect_emotion(audio_file)
    print(f"{audio_file:15} → {result['emotion']:10} ({result['confidence']:.2%})")
    
    # Access detailed features
    features = result['features']
    print(f"  Pitch: {features['mean_pitch']:.2f} Hz")
    print(f"  Energy: {features['mean_energy']:.3f}")
    print(f"  Speech Rate: {features['speech_rate']:.3f}")


# ============================================================================
# 7. WORKING WITH AUDIO ARRAYS - Not Just Files
# ============================================================================

"""
Example 7: Process Audio from Arrays (NumPy)

Useful when audio is generated/loaded programmatically
"""
import numpy as np
from services.voice_emotion import VoiceEmotionDetector

detector = VoiceEmotionDetector()

# Create or load audio as numpy array
audio = np.random.randn(22050 * 5)  # 5 seconds at 22050 Hz
sr = 22050

# Process directly
result = detector.detect_emotion_from_array(audio, sr)
print(f"Detected emotion: {result['emotion']}")


# ============================================================================
# 8. CONFLICT ANALYSIS - Deep Dive into Mismatches
# ============================================================================

"""
Example 8: Analyzing Conflicts in Detail

Understand why conflicts occur and their patterns
"""
from services.emotion_fusion import EmotionFusionEngine

fusion = EmotionFusionEngine()

# Simulate multiple interactions to find patterns
interactions = [
    {'text': 'happy', 'voice': 'sad'},      # Type 1: Happy words, sad tone
    {'text': 'sad', 'voice': 'excited'},    # Type 2: Sad words, excited tone
    {'text': 'neutral', 'voice': 'angry'},  # Type 3: Neutral words, angry tone
    {'text': 'angry', 'voice': 'neutral'},  # Type 4: Angry words, neutral tone
]

print("Conflict Patterns Analysis:")
print("-" * 60)

for i, interaction in enumerate(interactions, 1):
    text_result = {'emotion': interaction['text'], 'confidence': 0.8}
    voice_result = {'emotion': interaction['voice'], 'confidence': 0.75}
    
    fusion_result = fusion.fuse_emotions(text_result, voice_result)
    
    print(f"\nPattern {i}:")
    print(f"  Words: {interaction['text']:10} | Voice: {interaction['voice']:10}")
    print(f"  Similarity: {fusion_result['emotion_similarity']:.2f}")
    print(f"  Conflict Detected: {fusion_result['conflict_detected']}")
    print(f"  Conflict Intensity: {fusion_result['conflict_intensity']:.2f}")


# ============================================================================
# 9. RESPONSE CUSTOMIZATION - Custom Templates
# ============================================================================

"""
Example 9: Adding Custom Response Templates

Extend the response generator with domain-specific responses
"""
from services.response_generator import EmpathyResponseGenerator

class CustomResponseGenerator(EmpathyResponseGenerator):
    """Extended response generator with custom templates."""
    
    def __init__(self):
        super().__init__()
        
        # Add custom templates
        self.RESPONSE_TEMPLATES['professional_happy'] = [
            "Excellent work! Your enthusiasm is impressive.",
            "Your positive attitude is driving great results.",
            "Keep up this amazing momentum!",
        ]
        
        self.RESPONSE_TEMPLATES['professional_sad'] = [
            "I understand you're having a challenging time. Let's work through this.",
            "Your concerns are valid. How can I support you?",
            "This is a temporary setback. Let's find a path forward.",
        ]

# Use custom generator
custom_gen = CustomResponseGenerator()


# ============================================================================
# 10. LOGGING & DEBUGGING - Understanding System Behavior
# ============================================================================

"""
Example 10: Advanced Logging for Debugging
"""
import logging

# Set detailed logging
logging.basicConfig(
    level=logging.DEBUG,  # More verbose
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('emotion_system.log'),  # Save to file
        logging.StreamHandler()  # Also print to console
    ]
)

# Now system will log detailed information
from main import MultiModalEmotionSystem

system = MultiModalEmotionSystem()
results = system.process_audio('audio.wav', verbose=False)

# Check the log file for detailed debugging information


# ============================================================================
# 11. CACHING & PERFORMANCE - Optimize Speed
# ============================================================================

"""
Example 11: Model Caching Strategy

Models are cached after first load. Subsequent calls are faster.
"""
from services.text_emotion import TextEmotionDetector
import time

# First call - models load
start = time.time()
detector1 = TextEmotionDetector()
result1 = detector1.detect_emotion("I'm happy!")
first_time = time.time() - start

# Second call - uses cached models
start = time.time()
detector2 = TextEmotionDetector()
result2 = detector2.detect_emotion("I'm sad!")
second_time = time.time() - start

print(f"First init + inference: {first_time:.2f}s")
print(f"Second init + inference: {second_time:.2f}s (models cached)")


# ============================================================================
# 12. ERROR HANDLING - Robust Integration
# ============================================================================

"""
Example 12: Production-Ready Error Handling
"""
from pathlib import Path
from main import MultiModalEmotionSystem

def safe_emotion_detection(audio_path: str) -> dict:
    """
    Production-ready emotion detection with error handling.
    """
    try:
        # Validate input
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Initialize system
        system = MultiModalEmotionSystem()
        
        # Process audio
        results = system.process_audio(audio_path, verbose=False)
        
        return {
            'status': 'success',
            'emotion': results['fusion_result']['final_emotion'],
            'confidence': results['fusion_result']['final_confidence'],
            'response': results['response']['response']
        }
    
    except FileNotFoundError as e:
        return {'status': 'error', 'error_type': 'file_not_found', 'message': str(e)}
    
    except Exception as e:
        return {'status': 'error', 'error_type': 'processing_error', 'message': str(e)}


# Usage
result = safe_emotion_detection('audio.wav')
if result['status'] == 'success':
    print(f"Emotion: {result['emotion']}")
else:
    print(f"Error: {result['message']}")


# ============================================================================
# 13. API-STYLE WRAPPER - For Web Services
# ============================================================================

"""
Example 13: REST API Wrapper (for Flask/FastAPI)

Use this to integrate with web frameworks
"""
from main import MultiModalEmotionSystem
from pathlib import Path
import json

class EmotionDetectionAPI:
    """API-style wrapper for emotion detection."""
    
    def __init__(self):
        self.system = MultiModalEmotionSystem()
    
    def analyze(self, audio_path: str) -> dict:
        """Analyze emotion and return JSON-serializable result."""
        try:
            results = self.system.process_audio(audio_path, verbose=False)
            
            return {
                'success': True,
                'data': {
                    'text': results['transcribed_text'],
                    'text_emotion': results['text_emotion_result']['emotion'],
                    'voice_emotion': results['voice_emotion_result']['emotion'],
                    'final_emotion': results['fusion_result']['final_emotion'],
                    'confidence': float(results['fusion_result']['final_confidence']),
                    'conflict_detected': results['fusion_result']['conflict_detected'],
                    'response': results['response']['response']
                }
            }
        
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


# ============================================================================
# 14. DATABASE STORAGE - Emotion History
# ============================================================================

"""
Example 14: Storing Results in Database (Pseudo-code)

Track emotional patterns over time
"""

class EmotionHistory:
    """Store emotion detection results for analysis."""
    
    def __init__(self, db_path='emotion_history.db'):
        self.db_path = db_path
        self.history = []
    
    def log_analysis(self, results: dict, user_id: str, timestamp: str):
        """Log emotion analysis results."""
        record = {
            'user_id': user_id,
            'timestamp': timestamp,
            'text_emotion': results['text_emotion_result']['emotion'],
            'voice_emotion': results['voice_emotion_result']['emotion'],
            'final_emotion': results['fusion_result']['final_emotion'],
            'confidence': results['fusion_result']['final_confidence'],
            'conflict': results['fusion_result']['conflict_detected'],
            'text': results['transcribed_text']
        }
        self.history.append(record)
        # In real implementation: save to database
    
    def get_emotion_trends(self, user_id: str):
        """Get emotional trends for a user."""
        user_records = [r for r in self.history if r['user_id'] == user_id]
        
        emotion_counts = {}
        for record in user_records:
            emotion = record['final_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        return emotion_counts


# ============================================================================
# 15. PERFORMANCE METRICS - Measure Accuracy
# ============================================================================

"""
Example 15: Measure System Performance

Compare predictions against ground truth
"""

def calculate_metrics(predictions: list, ground_truth: list):
    """Calculate precision, recall, F1 for emotion classification."""
    
    correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
    accuracy = correct / len(predictions) if predictions else 0
    
    # Per-emotion metrics
    emotions = set(ground_truth)
    metrics = {}
    
    for emotion in emotions:
        tp = sum(1 for p, g in zip(predictions, ground_truth) 
                if p == emotion and g == emotion)
        fp = sum(1 for p, g in zip(predictions, ground_truth) 
                if p == emotion and g != emotion)
        fn = sum(1 for p, g in zip(predictions, ground_truth) 
                if p != emotion and g == emotion)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics[emotion] = {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    return {
        'accuracy': accuracy,
        'per_emotion_metrics': metrics
    }

# Usage
predictions = ['happy', 'sad', 'happy', 'angry']
ground_truth = ['happy', 'sad', 'excited', 'angry']
metrics = calculate_metrics(predictions, ground_truth)


print("="*80)
print("Advanced Usage Guide - Complete Examples")
print("="*80)
print("\nRefer to this guide for:")
print("  • Batch processing")
print("  • Custom weights and configurations")
print("  • Database integration")
print("  • Web service deployment")
print("  • Performance monitoring")
print("  • Error handling strategies")
print("\nFor more examples and advanced topics, visit the README.md file")
print("="*80)
