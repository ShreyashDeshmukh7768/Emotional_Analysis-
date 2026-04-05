"""
Audio Processing Utilities

Handles audio loading, preprocessing, and feature extraction from audio files.
Supports WAV and MP3 formats for flexibility.
"""

import librosa
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Handles all audio processing operations.
    
    Attributes:
        sample_rate: Default sample rate for audio processing (22050 Hz)
        n_mels: Number of mel-frequency bins for feature extraction
    """
    
    def __init__(self, sample_rate: int = 22050, n_mels: int = 128):
        """
        Initialize the AudioProcessor.
        
        Args:
            sample_rate: Sample rate for audio processing (default: 22050 Hz)
            n_mels: Number of mel-frequency bins (default: 128)
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
    
    def load_audio(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file from disk.
        
        Args:
            file_path: Path to audio file (WAV or MP3)
        
        Returns:
            Tuple of (audio_array, sample_rate)
        
        Raises:
            FileNotFoundError: If audio file doesn't exist
            ValueError: If file format is not supported
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        supported_formats = {'.wav', '.mp3', '.ogg', '.flac'}
        if path.suffix.lower() not in supported_formats:
            raise ValueError(f"Unsupported audio format: {path.suffix}. "
                           f"Supported formats: {supported_formats}")
        
        try:
            # Load audio with librosa
            y, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
            logger.info(f"Successfully loaded audio: {file_path} "
                       f"(Duration: {librosa.get_duration(y=y, sr=sr):.2f}s)")
            return y, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file: {str(e)}")
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract mel-spectrogram from audio.
        
        Args:
            audio: Audio time series array
        
        Returns:
            Mel-spectrogram matrix (n_mels x time_steps)
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels
        )
        return librosa.power_to_db(mel_spec, ref=np.max)
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """
        Extract Mel-Frequency Cepstral Coefficients (MFCC).
        
        Args:
            audio: Audio time series array
            n_mfcc: Number of MFCCs to extract (default: 13)
        
        Returns:
            MFCC matrix (n_mfcc x time_steps)
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc
        )
        return mfcc
    
    def extract_pitch_and_energy(self, audio: np.ndarray) -> Tuple[float, float, float]:
        """
        Extract fundamental frequency (pitch) and energy from audio with improved accuracy.
        
        Args:
            audio: Audio time series array
        
        Returns:
            Tuple of (mean_pitch_hz, pitch_std, mean_energy)
        """
        try:
            # Check for silent audio
            if np.max(np.abs(audio)) < 1e-5:
                logger.warning("Audio appears to be silent or very quiet")
                return 0.0, 0.0, 0.0
            
            # 1. Extract pitch using librosa.pyin (more accurate than autocorrelation)
            # pyin is more robust to noise and polyphonic signals
            f0, voiced_flag, voiced_probs = librosa.pyin(
                audio,
                fmin=librosa.note_to_hz('C2'),  # ~65 Hz (lowest human speech)
                fmax=librosa.note_to_hz('C7'),  # ~2093 Hz (highest human speech)
                sr=self.sample_rate,
                frame_length=512,
                hop_length=128
            )
            
            # Handle NaN values (unvoiced frames)
            voiced_f0 = f0[~np.isnan(f0)]
            
            if len(voiced_f0) > 0:
                mean_pitch = float(np.mean(voiced_f0))
                pitch_std = float(np.std(voiced_f0))
            else:
                # Fallback if no voiced frames detected
                mean_pitch = 0.0
                pitch_std = 0.0
                logger.debug("No clear pitch detected - possibly unvoiced audio")
            
            # 2. Extract energy (RMS) more accurately
            S = librosa.feature.melspectrogram(y=audio, sr=self.sample_rate)
            energy_contour = np.sqrt(np.mean(S**2, axis=0))
            mean_energy = float(np.mean(energy_contour))
            
            # Normalize energy to [0, 1]
            max_energy = np.max(energy_contour)
            if max_energy > 0:
                normalized_energy = mean_energy / max_energy
            else:
                normalized_energy = 0.0
            
            logger.debug(f"Extracted: pitch={mean_pitch:.1f}Hz, "
                        f"pitch_std={pitch_std:.1f}, energy={normalized_energy:.3f}")
            
            return mean_pitch, pitch_std, normalized_energy
        
        except Exception as e:
            logger.error(f"Error extracting pitch/energy: {str(e)}")
            return 0.0, 0.0, 0.0
    
    def get_audio_duration(self, audio: np.ndarray, sr: int) -> float:
        """
        Get duration of audio in seconds.
        
        Args:
            audio: Audio time series array
            sr: Sample rate
        
        Returns:
            Duration in seconds
        """
        return librosa.get_duration(y=audio, sr=sr)
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range.
        
        Args:
            audio: Audio time series array
        
        Returns:
            Normalized audio array
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def apply_preprocessing(self, file_path: str) -> Tuple[np.ndarray, int]:
        """
        Complete preprocessing pipeline: load, normalize, and prepare audio.
        
        Args:
            file_path: Path to audio file
        
        Returns:
            Tuple of (preprocessed_audio, sample_rate)
        """
        # Load audio
        audio, sr = self.load_audio(file_path)
        
        # Normalize
        audio = self.normalize_audio(audio)
        
        logger.info(f"Preprocessing complete. Audio shape: {audio.shape}, "
                   f"Sample rate: {sr}")
        return audio, sr
    
    def extract_comprehensive_features(self, audio: np.ndarray, sr: int) -> dict:
        """
        Extract comprehensive audio features for emotion analysis.
        Handles edge cases and returns normalized, structured features.
        
        Args:
            audio: Audio time series array
            sr: Sample rate
        
        Returns:
            Dictionary of audio features with robust handling:
            {
                'pitch_hz': float,           # Mean pitch in Hz (0 if silent)
                'pitch_std': float,          # Pitch variation
                'pitch_range': float,        # Estimated pitch range
                'energy': float,             # Normalized energy [0, 1]
                'energy_std': float,         # Energy variation
                'speech_rate': float,        # Normalized speech rate [0, 1]
                'spectral_centroid': float,  # Frequency distribution center
                'spectral_flatness': float,  # Frequency distribution flatness
                'mfcc_variance': float,      # MFCC feature variance
                'zero_crossing_rate': float, # ZCR (voice quality)
                'audio_quality': str,        # 'good', 'noisy', or 'silent'
                'is_voice': bool            # Whether audio contains voice
            }
        """
        features = {}
        
        try:
            # Check audio quality
            rms_energy = float(np.sqrt(np.mean(audio**2)))
            
            if rms_energy < 0.001:
                logger.warning("Audio quality: SILENT")
                return {
                    'pitch_hz': 0.0,
                    'pitch_std': 0.0,
                    'pitch_range': 0.0,
                    'energy': 0.0,
                    'energy_std': 0.0,
                    'speech_rate': 0.0,
                    'spectral_centroid': 0.0,
                    'spectral_flatness': 0.0,
                    'mfcc_variance': 0.0,
                    'zero_crossing_rate': 0.0,
                    'audio_quality': 'silent',
                    'is_voice': False
                }
            
            # 1. PITCH FEATURES (using improved pyin)
            mean_pitch, pitch_std, normalized_energy = self.extract_pitch_and_energy(audio)
            features['pitch_hz'] = mean_pitch
            features['pitch_std'] = pitch_std
            features['pitch_range'] = pitch_std * 2 if pitch_std > 0 else 0.0
            features['energy'] = normalized_energy
            
            # 2. ENERGY FEATURES
            S = librosa.feature.melspectrogram(y=audio, sr=sr)
            energy_contour = np.sqrt(np.mean(S**2, axis=0))
            features['energy_std'] = float(np.clip(np.std(energy_contour), 0, 1))
            
            # 3. SPEECH RATE FEATURES (via zero crossing rate variation)
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features['speech_rate'] = float(np.clip(np.std(zcr) / (np.mean(zcr) + 1e-6), 0, 1))
            features['zero_crossing_rate'] = float(np.mean(zcr))
            
            # 4. SPECTRAL FEATURES
            D = librosa.stft(audio)
            S_mag = np.abs(D)
            freqs = librosa.fft_frequencies(sr=sr)
            
            # Spectral centroid
            spec_centroid = np.sum(freqs[:, np.newaxis] * S_mag) / np.sum(S_mag)
            features['spectral_centroid'] = float(np.mean(spec_centroid) / (sr / 2))  # Normalize
            
            # Spectral flatness
            geometric_mean = np.exp(np.mean(np.log(S_mag + 1e-10)))
            arithmetic_mean = np.mean(S_mag)
            spectral_flatness = geometric_mean / (arithmetic_mean + 1e-10)
            features['spectral_flatness'] = float(np.clip(spectral_flatness, 0, 1))
            
            # 5. MFCC FEATURES
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            features['mfcc_variance'] = float(np.clip(np.var(mfcc), 0, 1))
            
            # 6. AUDIO QUALITY ASSESSMENT
            if rms_energy < 0.01:
                features['audio_quality'] = 'quiet'
                features['is_voice'] = False
            elif rms_energy > 0.5:
                features['audio_quality'] = 'clipped'
                features['is_voice'] = False
            else:
                # Check if audio seems to contain voice (human speech characteristics)
                has_pitch = features['pitch_hz'] > 50  # Human speech typically > 50 Hz
                has_energy = features['energy'] > 0.1
                has_variation = features['pitch_std'] > 5  # Some pitch variation
                
                features['is_voice'] = has_pitch and (has_energy or has_variation)
                
                if features['is_voice']:
                    features['audio_quality'] = 'good'
                else:
                    features['audio_quality'] = 'noisy'
            
            logger.debug(f"Audio features extracted. Quality: {features['audio_quality']}")
            return features
        
        except Exception as e:
            logger.error(f"Error in comprehensive feature extraction: {str(e)}")
            # Return safe defaults on error
            return {
                'pitch_hz': 0.0,
                'pitch_std': 0.0,
                'pitch_range': 0.0,
                'energy': 0.0,
                'energy_std': 0.0,
                'speech_rate': 0.0,
                'spectral_centroid': 0.0,
                'spectral_flatness': 0.0,
                'mfcc_variance': 0.0,
                'zero_crossing_rate': 0.0,
                'audio_quality': 'error',
                'is_voice': False
            }


# Convenience functions
def load_and_preprocess_audio(file_path: str) -> Tuple[np.ndarray, int]:
    """
    Convenience function to load and preprocess audio in one call.
    
    Args:
        file_path: Path to audio file
    
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    processor = AudioProcessor()
    return processor.apply_preprocessing(file_path)


def extract_audio_features(audio: np.ndarray, sr: int) -> dict:
    """
    Convenience function to extract comprehensive audio features.
    
    Args:
        audio: Audio time series array
        sr: Sample rate
    
    Returns:
        Dictionary of audio features
    """
    processor = AudioProcessor(sample_rate=sr)
    return processor.extract_comprehensive_features(audio, sr)
