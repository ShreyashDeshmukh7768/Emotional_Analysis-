"""
Emotion Fusion Logic Module

Combines text-based and voice-based emotion detection results,
resolves conflicts between them, and produces a final emotion classification.
"""

from typing import Dict, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)


class EmotionFusionEngine:
    """
    Fuses multiple emotion detection results into a final emotion classification.
    
    Uses weighted scoring with voice having slightly higher priority than text,
    and detects conflicts when emotions diverge significantly.
    """
    
    # Basic emotion set
    BASIC_EMOTIONS = ['happy', 'sad', 'anger', 'fear', 'neutral', 'excited', 'positive', 'surprised']
    
    # Semantic similarity between emotions (for conflict detection)
    # Higher value = more similar
    EMOTION_SIMILARITY = {
        'happy': {'happy': 1.0, 'excited': 0.9, 'positive': 0.8, 'neutral': 0.2},
        'sad': {'sad': 1.0, 'neutral': 0.3, 'fear': 0.6, 'anger': 0.2},
        'anger': {'anger': 1.0, 'excited': 0.5, 'fear': 0.4, 'neutral': 0.1},
        'fear': {'fear': 1.0, 'neutral': 0.2, 'sad': 0.6, 'anger': 0.4},
        'neutral': {'neutral': 1.0, 'happy': 0.2, 'sad': 0.3, 'anger': 0.1},
        'excited': {'excited': 1.0, 'happy': 0.9, 'anger': 0.5, 'neutral': 0.2},
        'positive': {'positive': 1.0, 'happy': 0.8, 'excited': 0.7, 'neutral': 0.3},
        'surprised': {'surprised': 1.0, 'excited': 0.7, 'fear': 0.6, 'neutral': 0.3}
    }
    
    # Conflict thresholds
    CONFLICT_THRESHOLD = 0.5  # Similarity below this triggers conflict detection
    CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence to trust a detection
    
    # Intensity level mappings
    INTENSITY_LEVELS = {'low': 0.3, 'medium': 0.6, 'high': 0.9}  # Intensity scores
    
    # Map basic emotions to valence (positive/negative/neutral)
    EMOTION_VALENCE = {
        'happy': 'positive',
        'excited': 'positive',
        'positive': 'positive',
        'sad': 'negative',
        'fear': 'negative',
        'anger': 'negative',
        'neutral': 'neutral',
        'surprised': 'neutral'
    }
    
    # Intensity-qualified emotions
    INTENSITY_EMOTIONS = {
        'positive': ['low_positive', 'medium_positive', 'high_positive'],
        'negative': ['low_negative', 'medium_negative', 'high_negative'],
        'neutral': ['neutral']
    }
    
    def __init__(self, text_weight: float = 0.4, voice_weight: float = 0.6, 
                 use_dynamic_weighting: bool = True):
        """
        Initialize the emotion fusion engine with optional dynamic weighting.
        
        Args:
            text_weight: Default text emotion weight (used if dynamic weighting disabled)
            voice_weight: Default voice emotion weight (used if dynamic weighting disabled)
            use_dynamic_weighting: If True, weights are calculated from confidence scores
        """
        # Store defaults for fallback
        total = text_weight + voice_weight
        self.default_text_weight = text_weight / total
        self.default_voice_weight = voice_weight / total
        
        self.text_weight = self.default_text_weight
        self.voice_weight = self.default_voice_weight
        self.use_dynamic_weighting = use_dynamic_weighting
        
        logger.info(f"Emotion fusion engine initialized. "
                   f"Dynamic weighting: {use_dynamic_weighting}. "
                   f"Default weights - Text: {self.text_weight:.2f}, "
                   f"Voice: {self.voice_weight:.2f}")
    
    def fuse_emotions(self, text_emotion_result: Dict, voice_emotion_result: Dict) -> Dict:
        """
        Fuse text and voice emotion detection results with dynamic weighting.
        
        Args:
            text_emotion_result: Result from TextEmotionDetector
                Required keys: 'emotion', 'confidence'
            voice_emotion_result: Result from VoiceEmotionDetector
                Required keys: 'emotion', 'confidence', 'audio_quality' (optional)
        
        Returns:
            Dictionary containing:
                - 'final_emotion': Final fused emotion label
                - 'final_confidence': Confidence in final emotion
                - 'text_emotion': Original text emotion
                - 'text_confidence': Original text confidence
                - 'voice_emotion': Original voice emotion
                - 'voice_confidence': Original voice confidence
                - 'voice_intensity': Emotion intensity (low/medium/high)
                - 'conflict_detected': Boolean indicating conflict
                - 'conflict_intensity': Measure of conflict (0-1)
                - 'fusion_weights': Applied weights for text and voice
                - 'fusion_details': Additional details about fusion
        """
        text_emotion = text_emotion_result.get('emotion', 'neutral').lower()
        text_confidence = text_emotion_result.get('confidence', 0.5)
        
        voice_emotion = voice_emotion_result.get('emotion', 'neutral').lower()
        voice_confidence = voice_emotion_result.get('confidence', 0.5)
        voice_intensity = voice_emotion_result.get('intensity', 'medium')
        voice_audio_quality = voice_emotion_result.get('audio_quality', 'good')
        
        # Handle uncertain voice emotion
        if voice_emotion == 'uncertain':
            logger.info(f"Voice emotion is uncertain - relying on text emotion only")
            voice_emotion = text_emotion  # Use text emotion
            voice_confidence = 0.3  # Low confidence for fallback
            voice_audio_quality = 'uncertain'
        
        logger.info(f"Fusing emotions: Text='{text_emotion}'({text_confidence:.2f}), "
                   f"Voice='{voice_emotion}'({voice_confidence:.2f}, intensity={voice_intensity})")
        
        # Calculate dynamic weights if enabled
        if self.use_dynamic_weighting:
            self.text_weight, self.voice_weight = self._calculate_dynamic_weights(
                text_confidence, voice_confidence, voice_audio_quality
            )
        else:
            # Use default weights
            self.text_weight = self.default_text_weight
            self.voice_weight = self.default_voice_weight
        
        # Enhanced conflict detection with intensity consideration
        conflict_detected, conflict_severity, conflict_type = self._calculate_enhanced_conflict(
            text_emotion, text_confidence,
            voice_emotion, voice_confidence,
            voice_intensity
        )
        
        # Calculate emotion similarity
        similarity = self._calculate_similarity(text_emotion, voice_emotion)
        
        # Normalize confidences to handle edge cases
        text_confidence = max(0, min(1, text_confidence))
        voice_confidence = max(0, min(1, voice_confidence))
        
        # Determine final emotion
        if text_emotion == voice_emotion:
            # Perfect match - use weighted average of confidences
            final_emotion = text_emotion
            final_confidence = (self.text_weight * text_confidence + 
                              self.voice_weight * voice_confidence)
            conflict_detected = False
            conflict_severity = 0.0
            conflict_type = 'none'
        
        elif not conflict_detected or similarity > 0.7:
            # Emotions are similar enough - use weighted scoring
            final_emotion, final_confidence = self._weighted_emotion_blend(
                text_emotion, text_confidence,
                voice_emotion, voice_confidence
            )
        
        else:
            # Significant conflict - use weighted scoring with dynamic weights
            final_emotion, final_confidence = self._weighted_emotion_blend(
                text_emotion, text_confidence,
                voice_emotion, voice_confidence
            )
        
        result = {
            'final_emotion': final_emotion,
            'final_confidence': final_confidence,
            'text_emotion': text_emotion,
            'text_confidence': text_confidence,
            'voice_emotion': voice_emotion,
            'voice_confidence': voice_confidence,
            'voice_intensity': voice_intensity,
            'conflict_detected': conflict_detected,
            'conflict_severity': conflict_severity,
            'conflict_type': conflict_type,
            'emotion_similarity': similarity,
            'fusion_weights': {
                'text_weight': self.text_weight,
                'voice_weight': self.voice_weight
            },
            'voice_audio_quality': voice_audio_quality,
            'fusion_details': {
                'dynamic_weighting_enabled': self.use_dynamic_weighting,
                'reason': self._get_fusion_reason(text_emotion, voice_emotion, 
                                                 similarity, conflict_detected,
                                                 conflict_type)
            }
        }
        
        logger.info(f"Fusion result: Final emotion = '{final_emotion}' "
                   f"(confidence: {final_confidence:.2f}, "
                   f"conflict: {conflict_detected} ({conflict_type}), "
                   f"severity: {conflict_severity:.2f})")
        
        return result
    
    def _calculate_dynamic_weights(self, text_confidence: float, 
                                   voice_confidence: float,
                                   voice_audio_quality: str = 'good') -> Tuple[float, float]:
        """
        Calculate weights dynamically based on confidence scores.
        
        Args:
            text_confidence: Confidence in text emotion detection (0-1)
            voice_confidence: Confidence in voice emotion detection (0-1)
            voice_audio_quality: Audio quality assessment ('good', 'noisy', 'silent', etc.)
        
        Returns:
            Tuple of (text_weight, voice_weight) normalized to sum=1
        """
        # Start with confidence-based weights
        if text_confidence + voice_confidence == 0:
            return self.default_text_weight, self.default_voice_weight
        
        # Dynamic weighting formula: weight = confidence / sum(confidences)
        dyn_text_weight = text_confidence / (text_confidence + voice_confidence + 1e-6)
        dyn_voice_weight = voice_confidence / (text_confidence + voice_confidence + 1e-6)
        
        # Adjust voice weight based on audio quality
        if voice_audio_quality in ['silent', 'error', 'noise']:
            # Poor quality audio - reduce voice weight
            dyn_voice_weight *= 0.3
            dyn_text_weight = 1.0 - dyn_voice_weight
        elif voice_audio_quality == 'quiet':
            # Somewhat poor quality - slightly reduce voice weight
            dyn_voice_weight *= 0.7
            dyn_text_weight = 1.0 - dyn_voice_weight
        elif voice_audio_quality == 'clipped':
            # Distorted audio - reduce voice weight
            dyn_voice_weight *= 0.5
            dyn_text_weight = 1.0 - dyn_voice_weight
        
        # If voice confidence is very high (>0.75), prioritize voice even more
        if voice_confidence > 0.75:
            dyn_voice_weight = min(dyn_voice_weight * 1.2, 1.0)
            dyn_text_weight = 1.0 - dyn_voice_weight
        
        # If text confidence is very high (>0.85), give more weight to text
        if text_confidence > 0.85:
            dyn_text_weight = min(dyn_text_weight * 1.15, 1.0)
            dyn_voice_weight = 1.0 - dyn_text_weight
        
        # Normalize to ensure sum = 1.0
        total = dyn_text_weight + dyn_voice_weight
        dyn_text_weight = dyn_text_weight / (total + 1e-6)
        dyn_voice_weight = dyn_voice_weight / (total + 1e-6)
        
        logger.debug(f"Dynamic weights calculated: Text={dyn_text_weight:.3f}, "
                    f"Voice={dyn_voice_weight:.3f} "
                    f"(text_conf={text_confidence:.3f}, voice_conf={voice_confidence:.3f}, "
                    f"audio_quality={voice_audio_quality})")
        
        return dyn_text_weight, dyn_voice_weight
    
    def _calculate_enhanced_conflict(self, text_emotion: str, text_confidence: float,
                                     voice_emotion: str, voice_confidence: float,
                                     voice_intensity: str) -> Tuple[bool, float, str]:
        """
        Enhanced conflict detection using emotion similarity, confidences, and intensity.
        
        Args:
            text_emotion: Text emotion label
            text_confidence: Text emotion confidence (0-1)
            voice_emotion: Voice emotion label
            voice_confidence: Voice emotion confidence (0-1)
            voice_intensity: Voice emotion intensity ('low', 'medium', 'high')
        
        Returns:
            Tuple of (conflict_detected, conflict_severity, conflict_type)
        """
        # Calculate base similarity
        similarity = self._calculate_similarity(text_emotion, voice_emotion)
        
        # Initialize conflict indicators
        similarity_conflict = similarity < self.CONFLICT_THRESHOLD
        confidence_conflict = (text_confidence < 0.5 or voice_confidence < 0.5)
        intensity_mismatch = False
        
        # Check for intensity-based mismatch
        # If voice has high intensity but text has low confidence, or vice versa
        voice_intensity_score = self.INTENSITY_LEVELS.get(voice_intensity, 0.6)
        if voice_intensity_score > 0.7 and text_confidence < 0.4:
            intensity_mismatch = True
        elif voice_intensity_score < 0.4 and text_confidence > 0.8:
            intensity_mismatch = True
        
        # Calculate overall conflict severity
        conflict_factors = []
        if similarity_conflict:
            conflict_factors.append(1.0 - similarity)
        if confidence_conflict:
            conflict_factors.append(max(0.5 - text_confidence, 0.5 - voice_confidence))
        if intensity_mismatch:
            conflict_factors.append(0.4)
        
        if conflict_factors:
            conflict_severity = np.mean(conflict_factors)
        else:
            conflict_severity = 0.0
        
        # Determine conflict type
        if not conflict_factors:
            conflict_type = 'none'
        elif similarity_conflict and confidence_conflict:
            conflict_type = 'major_conflict'
        elif similarity_conflict:
            conflict_type = 'emotional_mismatch'
        elif confidence_conflict:
            conflict_type = 'low_confidence'
        elif intensity_mismatch:
            conflict_type = 'intensity_mismatch'
        else:
            conflict_type = 'minor_conflict'
        
        conflict_detected = conflict_severity > 0.3
        
        logger.debug(f"Enhanced conflict analysis: "
                    f"similarity={similarity:.2f}, "
                    f"confidence_conflict={confidence_conflict}, "
                    f"intensity_mismatch={intensity_mismatch}, "
                    f"type={conflict_type}, "
                    f"severity={conflict_severity:.2f}")
        
        return conflict_detected, conflict_severity, conflict_type
    
    def _calculate_similarity(self, emotion1: str, emotion2: str) -> float:
        """
        Calculate semantic similarity between two emotions.
        
        Args:
            emotion1: First emotion label
            emotion2: Second emotion label
        
        Returns:
            Similarity score (0-1)
        """
        emotion1 = emotion1.lower()
        emotion2 = emotion2.lower()
        
        # Exact match
        if emotion1 == emotion2:
            return 1.0
        
        # Use similarity matrix
        similarity_map = self.EMOTION_SIMILARITY.get(emotion1, {})
        similarity = similarity_map.get(emotion2, 0.1)
        
        return similarity
    
    def _weighted_emotion_blend(self, text_emotion: str, text_conf: float,
                               voice_emotion: str, voice_conf: float) -> Tuple[str, float]:
        """
        Blend two emotions when they're similar but not identical.
        
        Args:
            text_emotion: Text emotion label
            text_conf: Text emotion confidence
            voice_emotion: Voice emotion label
            voice_conf: Voice emotion confidence
        
        Returns:
            Tuple of (blended_emotion, confidence)
        """
        # Weighted scoring
        text_score = text_conf * self.text_weight
        voice_score = voice_conf * self.voice_weight
        
        # Choose emotion with higher weighted score
        if text_score > voice_score:
            return text_emotion, text_score / (self.text_weight + 1e-6)
        else:
            return voice_emotion, voice_score / (self.voice_weight + 1e-6)
    
    def _get_fusion_reason(self, text_emotion: str, voice_emotion: str,
                          similarity: float, conflict_detected: bool,
                          conflict_type: str = 'unknown') -> str:
        """
        Generate explanation for the fusion decision.
        
        Args:
            text_emotion: Text emotion
            voice_emotion: Voice emotion
            similarity: Emotion similarity score
            conflict_detected: Whether conflict was detected
            conflict_type: Type of conflict (if any)
        
        Returns:
            Human-readable reason string
        """
        if text_emotion == voice_emotion:
            return (f"Perfect agreement: both detected '{text_emotion}' "
                   f"(weights: text={self.text_weight:.2f}, voice={self.voice_weight:.2f})")
        
        elif conflict_detected:
            reason = (f"Conflict detected ({conflict_type}): Text suggests '{text_emotion}', "
                     f"but voice suggests '{voice_emotion}' "
                     f"(similarity: {similarity:.2f}). ")
            reason += (f"Applied dynamic weights: text={self.text_weight:.2f}, "
                      f"voice={self.voice_weight:.2f}")
            return reason
        
        else:
            return (f"Slight mismatch: Text and voice partially align. "
                   f"Similarity: {similarity:.2f}. "
                   f"Applied dynamic weights: text={self.text_weight:.2f}, voice={self.voice_weight:.2f}")
    
    def get_fusion_weights(self) -> Dict:
        """
        Get current fusion weights (default or dynamic).
        
        Returns:
            Dictionary with text_weight, voice_weight, and weighting_mode
        """
        return {
            'text_weight': self.text_weight,
            'voice_weight': self.voice_weight,
            'default_text_weight': self.default_text_weight,
            'default_voice_weight': self.default_voice_weight,
            'weighting_mode': 'dynamic' if self.use_dynamic_weighting else 'static'
        }
    
    def set_fusion_weights(self, text_weight: float, voice_weight: float) -> None:
        """
        Update default fusion weights.
        
        Args:
            text_weight: New default text emotion weight
            voice_weight: New default voice emotion weight
        """
        total = text_weight + voice_weight
        self.default_text_weight = text_weight / total
        self.default_voice_weight = voice_weight / total
        
        # Update current weights if not using dynamic weighting
        if not self.use_dynamic_weighting:
            self.text_weight = self.default_text_weight
            self.voice_weight = self.default_voice_weight
        
        logger.info(f"Default fusion weights updated. "
                   f"Text: {self.default_text_weight:.2f}, Voice: {self.default_voice_weight:.2f}")
    
    def enable_dynamic_weighting(self, enable: bool = True) -> None:
        """Enable or disable dynamic weighting."""
        self.use_dynamic_weighting = enable
        logger.info(f"Dynamic weighting {'enabled' if enable else 'disabled'}")
    
    def get_intensity_emotion(self, emotion: str, intensity: str) -> str:
        """
        Convert basic emotion to intensity-qualified emotion label.
        
        Args:
            emotion: Basic emotion label (happy, sad, anger, etc.)
            intensity: Intensity level ('low', 'medium', 'high') or None
        
        Returns:
            Intensity-qualified emotion label (e.g., 'high_positive', 'low_negative')
        """
        emotion = emotion.lower()
        
        # Handle None intensity (from uncertain voice emotion)
        if intensity is None:
            intensity = 'medium'  # Default to medium
        
        intensity = intensity.lower()
        
        # Get valence for the emotion
        valence = self.EMOTION_VALENCE.get(emotion, 'neutral')
        
        # Map intensity to qualified emotion
        if valence == 'neutral':
            return 'neutral'
        
        intensity_emotions = self.INTENSITY_EMOTIONS[valence]
        
        if intensity == 'low':
            return intensity_emotions[0]
        elif intensity == 'high':
            return intensity_emotions[2]
        else:  # medium
            return intensity_emotions[1]
    
    def analyze_emotional_state(self, text_result: Dict, voice_result: Dict) -> Dict:
        """
        Comprehensive emotional state analysis combining all improvements.
        
        Args:
            text_result: Text emotion detection result
            voice_result: Voice emotion detection result
        
        Returns:
            Comprehensive emotional analysis with:
                - final_emotion: Basic emotion label
                - intensity_emotion: Intensity-qualified emotion (e.g., high_positive)
                - intensity_level: low/medium/high
                - conflict_details: Conflict information with type
                - overall_confidence: Combined confidence score
        """
        # Fuse emotions with dynamic weighting
        fusion_result = self.fuse_emotions(text_result, voice_result)
        
        # Determine intensity level
        voice_intensity = voice_result.get('intensity', 'medium')
        final_confidence = fusion_result['final_confidence']
        
        # Confidence-based intensity adjustment
        if final_confidence < 0.4:
            adjusted_intensity = 'low'
        elif final_confidence > 0.8 and voice_intensity == 'high':
            adjusted_intensity = 'high'
        else:
            adjusted_intensity = voice_intensity
        
        # Get intensity-qualified emotion
        intensity_emotion = self.get_intensity_emotion(
            fusion_result['final_emotion'],
            adjusted_intensity
        )
        
        comprehensive_analysis = {
            'final_emotion': fusion_result['final_emotion'],
            'intensity_emotion': intensity_emotion,
            'intensity_level': adjusted_intensity,
            'final_confidence': final_confidence,
            'conflict_detected': fusion_result['conflict_detected'],
            'conflict_type': fusion_result['conflict_type'],
            'conflict_severity': fusion_result['conflict_severity'],
            'text_emotion': fusion_result['text_emotion'],
            'text_confidence': fusion_result['text_confidence'],
            'voice_emotion': fusion_result['voice_emotion'],
            'voice_confidence': fusion_result['voice_confidence'],
            'voice_intensity': voice_intensity,
            'fusion_weights': fusion_result['fusion_weights'],
            'audio_quality': fusion_result.get('voice_audio_quality', 'unknown'),
            'emotion_similarity': fusion_result['emotion_similarity'],
            'fusion_reason': fusion_result['fusion_details']['reason']
        }
        
        logger.info(f"Comprehensive analysis: {intensity_emotion} "
                   f"(confidence: {final_confidence:.2f}, "
                   f"conflict: {fusion_result['conflict_detected']} "
                   f"({fusion_result['conflict_type']}))")
        
        return comprehensive_analysis


# Convenience function
def fuse_emotions(text_result: Dict, voice_result: Dict) -> Dict:
    """
    Convenience function to fuse emotions in one call.
    
    Args:
        text_result: Text emotion detection result
        voice_result: Voice emotion detection result
    
    Returns:
        Fused emotion result
    """
    engine = EmotionFusionEngine()
    return engine.fuse_emotions(text_result, voice_result)
