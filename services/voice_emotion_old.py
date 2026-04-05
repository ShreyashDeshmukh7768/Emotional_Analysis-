"""
Voice-Based Emotion Detection Module (IMPROVED)

Detects emotions from voice characteristics using improved acoustic analysis.
Uses robust feature extraction with confidence scoring.
"""

import numpy as np
from typing import Dict, Tuple, Optional
import logging
from utils.audio_processing import AudioProcessor

logger = logging.getLogger(__name__)


class VoiceEmotionDetector:
    """
    Detects emotions from voice characteristics with improved accuracy.
    
    Uses acoustic features (pitch, energy, speech rate, spectral features)
    with adaptive scoring and confidence measurement.
    """
    
    BASIC_EMOTIONS = ['happy', 'sad', 'anger', 'neutral', 'fear']
    
    # Improved emotion characteristic ranges (realistic and flexible)
    EMOTION_CHARACTERISTICS = {
        'happy': {
            'pitch_hz': (100, 300),           # Higher pitch range
            'pitch_std': (10, 150),           # High variation
            'energy': (0.3, 1.0),             # High to very high energy
            'speech_rate': (0.3, 1.0),        # Variable speech rate
            'spectral_centroid': (0.3, 1.0),  # Mid to high frequencies
            'mfcc_variance': (0.2, 1.0)       # Good variation
        },
        'sad': {
            'pitch_hz': (60, 200),            # Lower to mid pitch
            'pitch_std': (0, 80),             # Low to moderate variation
            'energy': (0.0, 0.6),             # Low to moderate energy
            'speech_rate': (0.0, 0.6),        # Slow to moderate speech
            'spectral_centroid': (0.0, 0.7),  # Low to mid frequencies
            'mfcc_variance': (0.0, 0.6)       # Low to moderate variation
        },
        'anger': {
            'pitch_hz': (80, 350),            # Higher pitch variation
            'pitch_std': (20, 150),           # High variation
            'energy': (0.4, 1.0),             # High to very high energy
            'speech_rate': (0.4, 1.0),        # Fast speech
            'spectral_centroid': (0.2, 1.0),  # Broad frequencies
            'mfcc_variance': (0.2, 1.0)       # Good to high variation
        },
        'fear': {
            'pitch_hz': (100, 400),           # High to very high pitch
            'pitch_std': (30, 150),           # High variation (trembling)
            'energy': (0.3, 1.0),             # High tension
            'speech_rate': (0.2, 0.8),        # Variable speed
            'spectral_centroid': (0.3, 1.0),  # Mid to high frequencies
            'mfcc_variance': (0.3, 1.0)       # Good to high variation
        },
        'neutral': {
            'pitch_hz': (70, 250),            # Normal pitch range
            'pitch_std': (5, 100),            # Moderate variation
            'energy': (0.2, 0.8),             # Moderate energy
            'speech_rate': (0.2, 0.8),        # Normal speed
            'spectral_centroid': (0.2, 0.8),  # Mid frequencies
            'mfcc_variance': (0.1, 0.8)       # Moderate variation
        }
    }
    
    def __init__(self, sample_rate: int = 22050):
        """Initialize the voice emotion detector."""
        self.sample_rate = sample_rate
        self.audio_processor = AudioProcessor(sample_rate=sample_rate)
        logger.info("Voice emotion detector initialized (improved version)")
    
    def detect_emotion(self, audio_path: str) -> Dict:
        """
        Detect emotion from audio file using improved acoustic features.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary containing:
                - 'emotion': Detected emotion label
                - 'confidence': Confidence score (0-1)
                - 'intensity': Emotion intensity ('low', 'medium', 'high')
                - 'features': Extracted audio features
                - 'scores': Scores for each emotion class
                - 'audio_quality': Quality assessment
        """
        try:
            logger.info(f"Analyzing voice emotion from: {audio_path}")
            
            # Load and preprocess audio
            audio, sr = self.audio_processor.load_audio(audio_path)
            
            # Extract comprehensive features
            features = self.audio_processor.extract_comprehensive_features(audio, sr)
            
            # Check audio quality
            if not features['is_voice'] or features['audio_quality'] in ['silent', 'noise', 'error']:
                logger.warning(f"Poor audio quality: {features['audio_quality']}")
                return {
                    'emotion': 'neutral',
                    'confidence': 0.3,
                    'intensity': 'low',
                    'features': features,
                    'scores': {e: 0.2 for e in self.BASIC_EMOTIONS},
                    'audio_quality': features['audio_quality'],
                    'reason': 'Audio quality too poor for analysis'
                }
            
            # Classify emotion with new improved scoring
            emotion, confidence, intensity, scores = self._classify_emotion_improved(features)
            
            result = {
                'emotion': emotion,
                'confidence': confidence,
                'intensity': intensity,
                'features': features,
                'scores': scores,
                'audio_quality': features['audio_quality']
            }
            
            logger.info(f"Voice emotion detected: {emotion} "
                       f"(confidence: {confidence:.3f}, intensity: {intensity})")
            
            return result
        
        except Exception as e:
            logger.error(f"Error detecting voice emotion: {str(e)}")
            raise RuntimeError(f"Voice emotion detection failed: {str(e)}")
    
    def detect_emotion_from_array(self, audio: np.ndarray, sr: int) -> Dict:
        """Detect emotion from audio array."""
        try:
            features = self.audio_processor.extract_comprehensive_features(audio, sr)
            emotion, confidence, intensity, scores = self._classify_emotion_improved(features)
            
            return {
                'emotion': emotion,
                'confidence': confidence,
                'intensity': intensity,
                'features': features,
                'scores': scores,
                'audio_quality': features['audio_quality']
            }
        except Exception as e:
            logger.error(f"Error: {str(e)}")
            raise RuntimeError(f"Voice emotion detection failed: {str(e)}")
    
    def _classify_emotion_improved(self, features: Dict) -> Tuple[str, float, str, Dict]:
        """
        Improved emotion classification with intensity levels.
        
        Returns:
            Tuple of (emotion, confidence, intensity, scores)
        """
        emotion_scores = {}
        
        # Calculate score for each emotion
        for emotion, characteristics in self.EMOTION_CHARACTERISTICS.items():
            score = self._calculate_emotion_score_v2(features, characteristics)
            emotion_scores[emotion] = score
        
        # Get best emotion
        best_emotion = max(emotion_scores, key=emotion_scores.get)
        best_score = emotion_scores[best_emotion]
        
        # Ensure we have reasonable confidence - apply sigmoid to normalize better
        # This converts scores closer to 0.5 baseline to actually distinct values
        confidence = self._sigmoid_confidence(best_score)
        
        # Debug logging
        logger.debug(f"Emotion scores: {emotion_scores}, Best: {best_emotion}({best_score:.3f}), "
                    f"Confidence: {confidence:.3f}")
        
        # Determine intensity based on feature values
        intensity = self._calculate_intensity(features, best_emotion)
        
        return best_emotion, confidence, intensity, emotion_scores
    
    @staticmethod
    def _sigmoid_confidence(score: float) -> float:
        """
        Convert raw score to better confidence scale using sigmoid function.
        This helps distinguish between close scores.
        """
        # Boost mid-range scores and compress extremes
        # Emphasize differences in the 0.4-0.8 range
        boosted_score = (score - 0.5) * 2.0 + 0.5  # Stretch around 0.5
        # Clamp to valid range
        boosted_score = np.clip(boosted_score, 0, 1)
        return float(boosted_score)
    
    def _calculate_emotion_score_v2(self, features: Dict, characteristics: Dict) -> float:
        """
        Calculate emotion score using weighted feature comparison.
        
        Args:
            features: Extracted audio features
            characteristics: Target emotion characteristics
        
        Returns:
            Score 0-1 indicating how well features match emotion
        """
        scores = []
        weights = []
        
        # Feature weights - pitch and energy most important for emotion
        feature_weights = {
            'energy': 0.30,          # Energy is crucial
            'pitch_hz': 0.25,        # Pitch indicates emotion
            'pitch_std': 0.15,       # Pitch variation shows expression
            'speech_rate': 0.15,     # Speech rate shows emotional state
            'spectral_centroid': 0.10,
            'mfcc_variance': 0.05
        }
        
        for feature_name, weight in feature_weights.items():
            if feature_name not in features or feature_name not in characteristics:
                continue
            
            current_value = features[feature_name]
            target_range = characteristics[feature_name]
            
            # Calculate how well current value matches target range
            match_score = self._calculate_range_match_v2(current_value, target_range)
            scores.append(match_score)
            weights.append(weight)
        
        if not scores:
            return 0.5
        
        # Normalize weights
        total_weight = sum(weights)
        weights = [w / total_weight for w in weights]
        
        # Weighted average
        weighted_score = sum(s * w for s, w in zip(scores, weights))
        return float(weighted_score)
    
    @staticmethod
    def _calculate_range_match_v2(value: float, range_tuple: Tuple[float, float]) -> float:
        """
        Calculate how well a value matches a target range (improved version).
        More lenient scoring to better distinguish emotions.
        
        Returns:
            Score 0-1
        """
        min_val, max_val = range_tuple
        range_size = max_val - min_val
        
        # Clamp range to avoid division issues
        if range_size <= 0:
            range_size = 0.1
        
        # If value within range - score based on how centered it is
        if min_val <= value <= max_val:
            center = (min_val + max_val) / 2
            distance_from_center = abs(value - center)
            # Higher score when closer to center, but still acceptable outside center
            return float(0.8 + 0.2 * (1.0 - (distance_from_center / (range_size / 2 + 1e-6))))
        
        # If value outside range - softer penalty
        if value < min_val:
            distance = min_val - value
        else:
            distance = value - max_val
        
        # Lenient penalty: score decays gradually, never goes to zero
        # Allows some flexibility for edge cases
        penalty_factor = distance / (range_size * 3)  # More lenient divisor
        score = max(0.2, 1.0 - penalty_factor)  # Never go below 0.2
        
        return float(score)
    
    def _calculate_intensity(self, features: Dict, emotion: str) -> str:
        """
        Calculate emotion intensity (low/medium/high) based on feature magnitudes.
        
        Args:
            features: Audio features
            emotion: Detected emotion
        
        Returns:
            Intensity level: 'low', 'medium', or 'high'
        """
        # Get intensity indicators
        energy = features.get('energy', 0.0)
        pitch_std = features.get('pitch_std', 0.0)
        speech_rate = features.get('speech_rate', 0.0)
        mfcc_var = features.get('mfcc_variance', 0.0)
        
        # Emotion-specific intensity calculation
        if emotion == 'happy':
            intensity_score = (energy * 0.4 + pitch_std / 100 * 0.3 + 
                             speech_rate * 0.2 + mfcc_var * 0.1)
        elif emotion == 'sad':
            intensity_score = (1.0 - energy) * 0.4 + (1.0 - pitch_std / 50) * 0.3 + \
                            (1.0 - speech_rate) * 0.2 + (1.0 - mfcc_var) * 0.1
        elif emotion == 'anger':
            intensity_score = (energy * 0.4 + (pitch_std / 100) * 0.3 + 
                             speech_rate * 0.2 + mfcc_var * 0.1)
        elif emotion == 'fear':
            pitch_hz = features.get('pitch_hz', 0.0)
            intensity_score = ((pitch_hz / 300) * 0.3 + energy * 0.3 + 
                             pitch_std / 100 * 0.2 + mfcc_var * 0.2)
        else:  # neutral
            intensity_score = 0.5
        
        intensity_score = np.clip(intensity_score, 0, 1)
        
        if intensity_score < 0.33:
            return 'low'
        elif intensity_score < 0.66:
            return 'medium'
        else:
            return 'high'
    
    def get_supported_emotions(self) -> list:
        """Get list of supported emotions."""
        return self.BASIC_EMOTIONS


# Convenience function
def detect_voice_emotion(audio_path: str) -> Dict:
    """
    Convenience function to detect emotion from voice in one call.
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        Emotion detection result
    """
    detector = VoiceEmotionDetector()
    return detector.detect_emotion(audio_path)
