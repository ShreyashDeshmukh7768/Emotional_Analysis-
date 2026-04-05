"""
Speech-to-Text (STT) Module

Converts audio input to text using OpenAI's Whisper model.
Operates offline using a local model.
"""

import whisper
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)


class SpeechToTextConverter:
    """
    Handles speech-to-text conversion using Whisper model.
    
    Attributes:
        model_name: Whisper model size (tiny, base, small, medium, large)
        device: Compute device (cuda, cpu, or mps for Apple Silicon)
    """
    
    # Available Whisper models - smaller models are faster but less accurate
    AVAILABLE_MODELS = ['tiny', 'base', 'small', 'medium', 'large']
    
    def __init__(self, model_name: str = 'base', device: str = 'cpu'):
        """
        Initialize the Speech-to-Text converter.
        
        Args:
            model_name: Whisper model size (default: base)
            device: Compute device - 'cuda', 'cpu', or 'mps' (Apple Silicon)
        
        Raises:
            ValueError: If model_name is not available
        """
        if model_name not in self.AVAILABLE_MODELS:
            raise ValueError(f"Model must be one of {self.AVAILABLE_MODELS}, "
                           f"got {model_name}")
        
        self.model_name = model_name
        self.device = device
        
        logger.info(f"Loading Whisper model: {model_name} on device: {device}")
        
        try:
            # Load the Whisper model
            # The model will be downloaded on first run and cached locally
            self.model = whisper.load_model(model_name, device=device)
            logger.info(f"Successfully loaded Whisper {model_name} model")
        except Exception as e:
            raise RuntimeError(f"Failed to load Whisper model: {str(e)}")
    
    def transcribe(self, audio_path: str, language: Optional[str] = None) -> Dict:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file (WAV, MP3, etc.)
            language: Language code (e.g., 'en', 'es'). 
                     If None, auto-detects language.
        
        Returns:
            Dictionary containing:
                - 'text': Full transcribed text
                - 'language': Detected/specified language
                - 'segments': List of text segments with timestamps
                - 'confidence': Average confidence of transcription
        
        Raises:
            FileNotFoundError: If audio file doesn't exist
            RuntimeError: If transcription fails
        """
        path = Path(audio_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        try:
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Transcribe the audio
            result = self.model.transcribe(
                audio=str(audio_path),
                language=language,
                verbose=False
            )
            
            # Extract and prepare results
            transcription = {
                'text': result['text'].strip(),
                'language': result.get('language', 'unknown'),
                'segments': result.get('segments', []),
                'confidence': self._calculate_confidence(result)
            }
            
            logger.info(f"Transcription complete. Text length: {len(transcription['text'])} chars")
            logger.info(f"Detected language: {transcription['language']}")
            
            return transcription
        
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {str(e)}")
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> Dict:
        """
        Transcribe audio from bytes instead of file.
        
        Args:
            audio_bytes: Raw audio bytes
            language: Language code for transcription
        
        Returns:
            Transcription result dictionary
        """
        try:
            # Use whisper's internal audio loading
            import io
            import librosa
            
            # Load audio from bytes
            audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)
            
            result = self.model.transcribe(
                audio=audio,
                language=language,
                verbose=False
            )
            
            return {
                'text': result['text'].strip(),
                'language': result.get('language', 'unknown'),
                'segments': result.get('segments', []),
                'confidence': self._calculate_confidence(result)
            }
        
        except Exception as e:
            raise RuntimeError(f"Transcription from bytes failed: {str(e)}")
    
    @staticmethod
    def _calculate_confidence(result: Dict) -> float:
        """
        Calculate average confidence from whisper result segments.
        
        Args:
            result: Whisper transcription result
        
        Returns:
            Average confidence score (0-1)
        """
        segments = result.get('segments', [])
        
        if not segments:
            return 0.5  # Default confidence if no segments
        
        # Whisper doesn't provide per-segment confidence directly
        # We use a simple heuristic based on no_speech_prob if available
        confidences = []
        for segment in segments:
            if 'no_speech_prob' in segment:
                # Convert to confidence (invert the no_speech probability)
                confidence = 1.0 - segment['no_speech_prob']
                confidences.append(confidence)
        
        if confidences:
            return np.mean(confidences)
        return 0.5  # Default if no confidence metrics available
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'device': self.device,
            'device_type': type(self.device).__name__
        }


# Convenience function
def transcribe_audio(audio_path: str, model_name: str = 'base', 
                    language: Optional[str] = None) -> Dict:
    """
    Convenience function to transcribe audio in one call.
    
    Args:
        audio_path: Path to audio file
        model_name: Whisper model size
        language: Optional language code
    
    Returns:
        Transcription result
    """
    converter = SpeechToTextConverter(model_name=model_name)
    return converter.transcribe(audio_path, language=language)
