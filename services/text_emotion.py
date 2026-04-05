"""
Text-Based Emotion Detection Module

Detects emotions from text using a transformer-based model (GoEmotions).
Provides emotion classification with confidence scores.
"""

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class TextEmotionDetector:
    """
    Detects emotions from text using transformer models.
    
    Uses the GoEmotions model which classifies text into 28 different emotions
    and can be aggregated to basic emotions.
    """
    
    # Emotion categories supported by GoEmotions
    EMOTIONS = [
        'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'approval',
        'caring', 'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
        'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
        'joy', 'love', 'nervousness', 'neutral', 'optimism', 'pride', 'realization',
        'relief', 'remorse', 'sadness', 'surprise'
    ]
    
    # Mapping of granular emotions to basic emotions
    EMOTION_MAPPING = {
        'admiration': 'positive',
        'amusement': 'happy',
        'anger': 'anger',
        'annoyance': 'anger',
        'approval': 'positive',
        'caring': 'positive',
        'confusion': 'neutral',
        'curiosity': 'neutral',
        'desire': 'excited',
        'disappointment': 'sad',
        'disapproval': 'anger',
        'disgust': 'anger',
        'embarrassment': 'sad',
        'excitement': 'excited',
        'fear': 'fear',
        'gratitude': 'positive',
        'grief': 'sad',
        'joy': 'happy',
        'love': 'positive',
        'nervousness': 'fear',
        'neutral': 'neutral',
        'optimism': 'excited',
        'pride': 'positive',
        'realization': 'neutral',
        'relief': 'positive',
        'remorse': 'sad',
        'sadness': 'sad',
        'surprise': 'surprised'
    }
    
    # Basic emotions for simplified output
    BASIC_EMOTIONS = ['happy', 'sad', 'anger', 'fear', 'neutral', 'excited', 'positive', 'surprised']
    
    def __init__(self, model_name: str = 'j-hartmann/emotion-english-distilroberta-base'):
        """
        Initialize the text emotion detector.
        
        Args:
            model_name: HuggingFace model identifier
                       Default: distilroberta-based emotion model (faster than GoEmotions)
        """
        self.model_name = model_name
        
        try:
            logger.info(f"Loading text emotion detection model: {model_name}")
            
            # Load the emotion detection pipeline
            self.classifier = pipeline(
                "text-classification",
                model=model_name,
                device=-1  # Use CPU; set to 0 for GPU if available
            )
            
            logger.info("Text emotion detector loaded successfully")
        
        except Exception as e:
            raise RuntimeError(f"Failed to load emotion model: {str(e)}")
    
    def detect_emotion(self, text: str, aggregate: bool = True) -> Dict:
        """
        Detect emotion from input text.
        
        Args:
            text: Input text to analyze
            aggregate: If True, map to basic emotion categories
        
        Returns:
            Dictionary containing:
                - 'emotion': Detected emotion label
                - 'confidence': Confidence score (0-1)
                - 'detailed_emotions': List of all emotion scores (if available)
                - 'raw_emotion': The raw emotion from model
        
        Raises:
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        
        text = text.strip()
        
        try:
            logger.info(f"Analyzing text: '{text[:100]}{'...' if len(text) > 100 else ''}'")
            
            # Classify the text
            result = self.classifier(text, top_k=None)  # Get all predictions
            
            # Sort by score and take top emotion
            if isinstance(result, list):
                # If it returns a list of results, take the first one
                top_result = result[0]
            else:
                top_result = result
            
            raw_emotion = top_result['label'].lower()
            confidence = top_result['score']
            
            # Map to basic emotion if requested
            final_emotion = self.EMOTION_MAPPING.get(raw_emotion, 'neutral') if aggregate else raw_emotion
            
            emotion_result = {
                'emotion': final_emotion,
                'confidence': confidence,
                'raw_emotion': raw_emotion,
                'all_scores': result if isinstance(result, list) else [result]
            }
            
            logger.info(f"Emotion detected: {final_emotion} "
                       f"(confidence: {confidence:.3f})")
            
            return emotion_result
        
        except Exception as e:
            logger.error(f"Error detecting emotion: {str(e)}")
            raise RuntimeError(f"Emotion detection failed: {str(e)}")
    
    def detect_emotions_batch(self, texts: List[str], aggregate: bool = True) -> List[Dict]:
        """
        Detect emotions from multiple texts.
        
        Args:
            texts: List of text strings
            aggregate: If True, map to basic emotions
        
        Returns:
            List of emotion detection results
        """
        results = []
        for text in texts:
            try:
                result = self.detect_emotion(text, aggregate=aggregate)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to detect emotion for text: {str(e)}")
                results.append({
                    'emotion': 'neutral',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        return results
    
    def get_supported_emotions(self) -> List[str]:
        """
        Get list of supported basic emotions.
        
        Returns:
            List of basic emotion labels
        """
        return self.BASIC_EMOTIONS
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'supported_emotions': self.BASIC_EMOTIONS,
            'total_granular_emotions': len(self.EMOTIONS)
        }


# Convenience function
def detect_text_emotion(text: str, aggregate: bool = True) -> Dict:
    """
    Convenience function to detect emotion from text in one call.
    
    Args:
        text: Input text
        aggregate: If True, map to basic emotions
    
    Returns:
        Emotion detection result
    """
    detector = TextEmotionDetector()
    return detector.detect_emotion(text, aggregate=aggregate)
