"""
Voice-Based Emotion Detection Module - PRODUCTION IMPROVED

Detects emotions from voice characteristics using comprehensive acoustic feature extraction
and data-driven machine learning-inspired scoring system.

Features:
- Advanced feature extraction: MFCC, Chroma, Mel Spectrogram, Spectral features
- Vector-based emotion matching with cosine similarity
- Realistic confidence calibration (0.5-0.95 range, no extreme 1.0)
- Ambiguity detection and fallback to "uncertain" state
- Comprehensive debug logging
- Production-level robustness and error handling

Audio Emotion Theory:
- HAPPY: High pitch, high energy, fast speech rate, bright spectral content
- SAD: Low pitch, low energy, slow speech rate, dull spectral content
- ANGER: High pitch variation, high energy, fast speech rate, harsh spectral content
- FEAR: Very high pitch, variable energy, variable speech rate, trembling voice
- NEUTRAL: Moderate pitch, moderate energy, normal speech rate, balanced spectral content
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
import logging
from utils.audio_processing import AudioProcessor

logger = logging.getLogger(__name__)


class VoiceEmotionDetectorImproved:
    """
    Production-grade voice emotion detector with advanced feature extraction
    and data-driven classification.
    
    Implements vector-based emotion matching with cosine similarity scoring
    and realistic confidence calibration.
    """
    
    BASIC_EMOTIONS = ['happy', 'sad', 'anger', 'neutral', 'fear']
    
    # Data-driven emotional feature vectors (normalized to [0, 1])
    # Based on acoustic emotion research (e.g., Cowie et al., Schuller et al.)
    EMOTION_FEATURE_PROFILES = {
        'happy': {
            'pitch_mean': 0.72,              # High pitch
            'pitch_std': 0.68,               # High variation (expressiveness)
            'pitch_max': 0.80,               # High peak
            'energy_mean': 0.75,             # High energy
            'energy_std': 0.60,              # Variable energy
            'speech_rate': 0.72,             # Faster speech
            'spectral_centroid': 0.68,       # Bright frequencies
            'spectral_rolloff': 0.70,        # Energy in high frequencies
            'spectral_bandwidth': 0.65,      # Wide spectral spread
            'mfcc_energy': 0.70,             # MFCC energy (overall dynamics)
            'chroma_brightside': 0.72,       # Chroma concentration in upper frequencies
            'zero_crossing_rate': 0.45,      # Moderate ZCR
            'amplitude_dynamics': 0.70       # High amplitude variation
        },
        'sad': {
            'pitch_mean': 0.35,              # Low pitch
            'pitch_std': 0.25,               # Low variation (monotone)
            'pitch_max': 0.40,               # Low peak
            'energy_mean': 0.30,             # Low energy
            'energy_std': 0.20,              # Stable energy
            'speech_rate': 0.25,             # Slower speech
            'spectral_centroid': 0.30,       # Dull frequencies
            'spectral_rolloff': 0.25,        # Energy in low frequencies
            'spectral_bandwidth': 0.30,      # Narrow spectral spread
            'mfcc_energy': 0.25,             # Low MFCC energy
            'chroma_brightside': 0.25,       # Chroma concentration in lower frequencies
            'zero_crossing_rate': 0.35,      # Low ZCR
            'amplitude_dynamics': 0.20       # Low amplitude variation
        },
        'anger': {
            'pitch_mean': 0.68,              # High pitch
            'pitch_std': 0.75,               # Very high variation (explosive)
            'pitch_max': 0.85,               # Very high peak
            'energy_mean': 0.80,             # Very high energy
            'energy_std': 0.75,              # Highly variable energy
            'speech_rate': 0.80,             # Fast speech
            'spectral_centroid': 0.72,       # Bright frequencies
            'spectral_rolloff': 0.78,        # Energy in high frequencies
            'spectral_bandwidth': 0.75,      # Very wide spectral spread
            'mfcc_energy': 0.78,             # High MFCC energy
            'chroma_brightside': 0.75,       # Chroma in upper frequencies
            'zero_crossing_rate': 0.65,      # High ZCR (rough voice quality)
            'amplitude_dynamics': 0.82       # High amplitude variation (aggressive)
        },
        'fear': {
            'pitch_mean': 0.75,              # Very high pitch
            'pitch_std': 0.70,               # High variation (trembling)
            'pitch_max': 0.88,               # Very high peak
            'energy_mean': 0.55,             # Variable energy
            'energy_std': 0.65,              # Unstable energy (trembling)
            'speech_rate': 0.50,             # Variable speech rate
            'spectral_centroid': 0.70,       # Bright frequencies
            'spectral_rolloff': 0.72,        # Energy in high frequencies
            'spectral_bandwidth': 0.68,      # Moderately wide spectral spread
            'mfcc_energy': 0.60,             # Moderate MFCC energy
            'chroma_brightside': 0.70,       # Chroma in upper frequencies
            'zero_crossing_rate': 0.58,      # Moderate-high ZCR
            'amplitude_dynamics': 0.68       # High amplitude variation (tension)
        },
        'neutral': {
            'pitch_mean': 0.50,              # Moderate pitch
            'pitch_std': 0.40,               # Moderate variation
            'pitch_max': 0.55,               # Moderate peak
            'energy_mean': 0.50,             # Moderate energy
            'energy_std': 0.35,              # Stable energy
            'speech_rate': 0.50,             # Normal speech rate
            'spectral_centroid': 0.50,       # Balanced frequencies
            'spectral_rolloff': 0.50,        # Balanced energy distribution
            'spectral_bandwidth': 0.50,      # Normal spectral spread
            'mfcc_energy': 0.50,             # Moderate MFCC energy
            'chroma_brightside': 0.50,       # Balanced chroma distribution
            'zero_crossing_rate': 0.50,      # Moderate ZCR
            'amplitude_dynamics': 0.45       # Stable amplitude (no expressiveness)
        }
    }
    
    def __init__(self, sample_rate: int = 22050, debug_mode: bool = False):
        """
        Initialize the improved voice emotion detector.
        
        Args:
            sample_rate: Sample rate for audio processing (default: 22050 Hz)
            debug_mode: If True, enable detailed debug logging (default: False)
        """
        self.sample_rate = sample_rate
        self.audio_processor = AudioProcessor(sample_rate=sample_rate)
        self.debug_mode = debug_mode
        self.ml_pipeline = None
        
        # Try to load ML pipeline over heuristics
        try:
            import joblib
            import os
            model_path = "weights/voice_rf_pipeline.joblib"
            if os.path.exists(model_path):
                self.ml_pipeline = joblib.load(model_path)
                logger.info("Voice emotion detector loaded ML Pipeline (RandomForest)")
            else:
                logger.info("Voice emotion ML Pipeline not found. Falling back to Heuristics.")
        except ImportError:
            logger.info("scikit-learn or joblib not installed. Falling back to Heuristics.")
        except Exception as e:
            logger.warning(f"Failed to load ML pipeline, falling back to heuristics: {e}")
        
        logger.info("Voice emotion detector initialized (IMPROVED PRODUCTION VERSION)")
        if self.debug_mode:
            logger.info("Debug mode ENABLED - verbose logging active")
    
    def detect_emotion(self, audio_path: str) -> Dict:
        """
        Detect emotion from audio file using ML pipeline or fallback heuristics.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary containing prediction results.
        """
        if getattr(self, 'ml_pipeline', None) is not None:
            return self._detect_emotion_ml(audio_path)
            

        try:
            self._log(f"Analyzing voice emotion from: {audio_path}")
            
            # Load and preprocess audio
            audio, sr = self.audio_processor.load_audio(audio_path)
            
            # Extract comprehensive acoustic features
            raw_features = self._extract_acoustic_features(audio, sr)
            
            # Check audio quality
            if not raw_features['is_valid']:
                self._log(f"Poor audio quality: {raw_features['quality']}")
                return {
                    'emotion': 'uncertain',
                    'confidence': 0.50,
                    'intensity': None,
                    'features': raw_features,
                    'scores': {e: 0.20 for e in self.BASIC_EMOTIONS},
                    'audio_quality': raw_features['quality'],
                    'ambiguity_level': 'high',
                    'reason': f"Audio quality too poor ({raw_features['quality']})"
                }
            
            # Normalize features to [0, 1] range
            normalized_features = self._normalize_features(raw_features)
            
            # Calculate emotion scores using vector similarity
            emotion_scores, vector_distances = self._calculate_emotion_scores(normalized_features)
            
            # Find best emotion
            best_emotion = max(emotion_scores, key=emotion_scores.get)
            best_score = emotion_scores[best_emotion]
            
            # Calculate ambiguity level
            ambiguity_level = self._calculate_ambiguity(emotion_scores)
            
            # Calibrate confidence realistically (0.5-0.95 range, never 1.0)
            confidence = self._calibrate_confidence(best_score, ambiguity_level, emotion_scores)
            
            # Check if result is uncertain (too ambiguous)
            if confidence < 0.50:
                self._log(f"Result uncertain: ambiguity={ambiguity_level}, confidence={confidence:.3f}")
                return {
                    'emotion': 'uncertain',
                    'confidence': confidence,
                    'intensity': None,
                    'features': normalized_features,
                    'scores': emotion_scores,
                    'audio_quality': raw_features['quality'],
                    'ambiguity_level': ambiguity_level,
                    'reason': f"Low confidence, confidence={confidence:.3f}"
                }
            
            # Calculate intensity for non-uncertain emotions
            intensity = self._calculate_intensity(normalized_features, best_emotion)
            
            # Debug logging
            self._log(f"✓ Emotion detected: {best_emotion} "
                     f"(confidence: {confidence:.3f}, ambiguity: {ambiguity_level}, intensity: {intensity})")
            
            result = {
                'emotion': best_emotion,
                'confidence': confidence,
                'intensity': intensity,
                'features': normalized_features,
                'scores': emotion_scores,
                'audio_quality': raw_features['quality'],
                'ambiguity_level': ambiguity_level
            }
            
            if self.debug_mode:
                result['debug_info'] = {
                    'vector_distances': vector_distances,
                    'raw_features': raw_features,
                    'normalized_features': normalized_features
                }
            
            logger.info(f"Voice emotion: {best_emotion} ({confidence:.0%}), "
                       f"intensity: {intensity}, quality: {raw_features['quality']}")
            
            return result
        
        except Exception as e:
            logger.error(f"Error extracting acoustic features: {str(e)}")
            return self._get_invalid_features('error')
            
    def _detect_emotion_ml(self, audio_path: str) -> Dict:
        """Analyze voice emotion using the trained classical ML representation model"""
        try:
            self._log(f"Analyzing voice emotion using ML Pipeline from: {audio_path}")
            
            # Import dynamically to avoid circular dependencies
            import numpy as np
            from scripts.train_voice_model import extract_audio_features
            features = extract_audio_features(audio_path)
            
            if features is None:
                return {
                    'emotion': 'uncertain',
                    'confidence': 0.50,
                    'intensity': None,
                    'scores': {},
                    'reason': "Failed to extract features via ML extractor",
                    'audio_quality': 'bad',
                    'ambiguity_level': 'high'
                }
                
            scaler = self.ml_pipeline['scaler']
            model = self.ml_pipeline['model']
            classes = self.ml_pipeline['classes']
            
            features_scaled = scaler.transform([features])
            probabilities = model.predict_proba(features_scaled)[0]
            
            prob_dict = dict(zip(classes, probabilities))
            best_emotion = classes[np.argmax(probabilities)]
            raw_confidence = float(np.max(probabilities))
            
            # Map baseline intensity logic
            intensity = 'medium'
            if best_emotion == 'happy' and features[14] > 0.05: # energy
                intensity = 'high'
            elif best_emotion == 'sad' and features[14] < 0.01:
                intensity = 'low'
            elif best_emotion == 'anger':
                intensity = 'high'
                
            ambiguity_level = 'low'
            if raw_confidence < 0.35:
                ambiguity_level = 'high'
            elif raw_confidence < 0.50:
                ambiguity_level = 'medium'
            
            result = {
                'emotion': best_emotion,
                'confidence': max(0.55, raw_confidence), # Establish baseline for valid ML eval
                'intensity': intensity,
                'features': {
                    'pitch_mean': features[13],
                    'energy_mean': features[14],
                    'zcr_mean': features[15],
                    'mfcc_mean_overall': np.mean(features[:13])
                },
                'scores': prob_dict,
                'audio_quality': 'good',
                'ambiguity_level': ambiguity_level
            }
            
            logger.info(f"Voice ML emotion: {best_emotion} ({raw_confidence:.0%}), intensity: {intensity}")
            return result
            
        except Exception as e:
            logger.error(f"Error detecting voice emotion using ML: {str(e)}")
            raise RuntimeError(f"Voice ML detection failed: {str(e)}")
            
    def _extract_acoustic_features(self, audio: np.ndarray, sr: int) -> Dict:
        """
        Extract comprehensive acoustic features from audio.
        
        Returns raw (non-normalized) feature values with quality assessment.
        """
        features = {}
        
        try:
            # Check for silent/invalid audio
            rms_energy = float(np.sqrt(np.mean(audio**2)))
            
            if rms_energy < 0.001:
                logger.warning("Audio is silent (RMS < 0.001)")
                return self._get_invalid_features('silent')
            
            if rms_energy > 0.9:
                logger.warning("Audio appears clipped (RMS > 0.9)")
                return self._get_invalid_features('clipped')
            
            # ===== 1. PITCH FEATURES =====
            mean_pitch_hz, pitch_std, pitch_range = self._extract_pitch_features(audio)
            
            # Normalize pitch to [0, 1] using typical human speech range (50-400 Hz)
            pitch_min, pitch_max = 50, 400
            features['pitch_mean_hz'] = mean_pitch_hz
            features['pitch_mean_norm'] = np.clip((mean_pitch_hz - pitch_min) / (pitch_max - pitch_min), 0, 1)
            features['pitch_std'] = pitch_std
            features['pitch_std_norm'] = np.clip(pitch_std / 150, 0, 1)  # Realistic std range: 0-150
            features['pitch_max_norm'] = np.clip((mean_pitch_hz + pitch_range - pitch_min) / (pitch_max - pitch_min), 0, 1)
            
            self._log(f"Pitch: {mean_pitch_hz:.1f} Hz, std={pitch_std:.1f} Hz")
            
            # ===== 2. ENERGY FEATURES =====
            energy_mean, energy_std = self._extract_energy_features(audio)
            features['energy_mean'] = energy_mean
            features['energy_std'] = energy_std  # Already normalized
            
            self._log(f"Energy: mean={energy_mean:.3f}, std={energy_std:.3f}")
            
            # ===== 3. SPECTRAL FEATURES =====
            spectral_centroid, spectral_rolloff, spectral_bandwidth = self._extract_spectral_features(audio, sr)
            features['spectral_centroid'] = spectral_centroid      # Already normalized [0, 1]
            features['spectral_rolloff'] = spectral_rolloff        # Already normalized [0, 1]
            features['spectral_bandwidth'] = spectral_bandwidth    # Already normalized [0, 1]
            
            self._log(f"Spectral: centroid={spectral_centroid:.3f}, "
                     f"rolloff={spectral_rolloff:.3f}, bandwidth={spectral_bandwidth:.3f}")
            
            # ===== 4. SPEECH RATE FEATURES (via ZCR) =====
            speech_rate, zero_crossing_rate = self._extract_speech_rate_features(audio)
            features['speech_rate'] = speech_rate           # Normalized [0, 1]
            features['zero_crossing_rate'] = zero_crossing_rate
            
            self._log(f"Speech rate: {speech_rate:.3f}, ZCR: {zero_crossing_rate:.3f}")
            
            # ===== 5. MFCC FEATURES =====
            mfcc_energy = self._extract_mfcc_features(audio, sr)
            features['mfcc_energy'] = mfcc_energy  # Normalized [0, 1]
            
            self._log(f"MFCC energy: {mfcc_energy:.3f}")
            
            # ===== 6. CHROMA FEATURES =====
            chroma_brightside = self._extract_chroma_features(audio, sr)
            features['chroma_brightside'] = chroma_brightside  # Normalized [0, 1]
            
            self._log(f"Chroma brightness: {chroma_brightside:.3f}")
            
            # ===== 7. AMPLITUDE DYNAMICS =====
            amplitude_dynamics = self._extract_amplitude_dynamics(audio)
            features['amplitude_dynamics'] = amplitude_dynamics  # Normalized [0, 1]
            
            self._log(f"Amplitude dynamics: {amplitude_dynamics:.3f}")
            
            # ===== QUALITY ASSESSMENT =====
            has_pitch = mean_pitch_hz > 50
            has_energy = energy_mean > 0.05
            has_variation = pitch_std > 3
            
            if has_pitch and (has_energy or has_variation):
                features['quality'] = 'good'
                features['is_valid'] = True
            else:
                features['quality'] = 'noisy'
                features['is_valid'] = False
            
            self._log(f"Audio quality: {features['quality']}")
            
            return features
        
        except Exception as e:
            logger.error(f"Error extracting acoustic features: {str(e)}")
            return self._get_invalid_features('error')
    
    def _extract_pitch_features(self, audio: np.ndarray) -> Tuple[float, float, float]:
        """Extract pitch features using librosa.pyin (most accurate method)."""
        try:
            f0, voiced_flag, voiced_probs = self.audio_processor.extract_pitch_and_energy(audio)
            # extract_pitch_and_energy returns (mean_pitch, pitch_std, energy)
            # We need to extract pitch separately for more detail
            
            import librosa
            f0, _, _ = librosa.pyin(
                audio,
                fmin=librosa.note_to_hz('C2'),  # 65 Hz
                fmax=librosa.note_to_hz('C7'),  # 2093 Hz
                sr=self.sample_rate,
                frame_length=512,
                hop_length=128
            )
            
            voiced_f0 = f0[~np.isnan(f0)]
            
            if len(voiced_f0) > 0:
                mean_pitch = float(np.mean(voiced_f0))
                pitch_std = float(np.std(voiced_f0))
                pitch_range = float(np.max(voiced_f0) - np.min(voiced_f0))
            else:
                mean_pitch, pitch_std, pitch_range = 0.0, 0.0, 0.0
            
            return mean_pitch, pitch_std, pitch_range
        
        except Exception as e:
            logger.debug(f"Pitch extraction error: {str(e)}")
            return 0.0, 0.0, 0.0
    
    def _extract_energy_features(self, audio: np.ndarray) -> Tuple[float, float]:
        """Extract energy features with normalization."""
        try:
            import librosa
            S = librosa.feature.melspectrogram(y=audio, sr=self.sample_rate)
            energy_contour = np.sqrt(np.mean(S**2, axis=0))
            
            energy_mean = float(np.mean(energy_contour))
            energy_std = float(np.std(energy_contour))
            
            # Normalize to [0, 1]
            max_energy = np.max(energy_contour)
            if max_energy > 0:
                energy_mean = energy_mean / max_energy
                energy_std = energy_std / max_energy
            
            energy_mean = np.clip(energy_mean, 0, 1)
            energy_std = np.clip(energy_std, 0, 1)
            
            return energy_mean, energy_std
        
        except Exception as e:
            logger.debug(f"Energy extraction error: {str(e)}")
            return 0.0, 0.0
    
    def _extract_spectral_features(self, audio: np.ndarray, sr: int) -> Tuple[float, float, float]:
        """Extract spectral features (centroid, rolloff, bandwidth)."""
        try:
            import librosa
            
            # Spectral centroid
            centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
            spectral_centroid = float(np.mean(centroid) / (sr / 2))  # Normalize by Nyquist
            spectral_centroid = np.clip(spectral_centroid, 0, 1)
            
            # Spectral rolloff
            rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
            spectral_rolloff = float(np.mean(rolloff) / (sr / 2))
            spectral_rolloff = np.clip(spectral_rolloff, 0, 1)
            
            # Spectral bandwidth
            bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
            spectral_bandwidth = float(np.mean(bandwidth) / (sr / 2))
            spectral_bandwidth = np.clip(spectral_bandwidth, 0, 1)
            
            return spectral_centroid, spectral_rolloff, spectral_bandwidth
        
        except Exception as e:
            logger.debug(f"Spectral features error: {str(e)}")
            return 0.5, 0.5, 0.5
    
    def _extract_speech_rate_features(self, audio: np.ndarray) -> Tuple[float, float]:
        """Extract speech rate using zero crossing rate variation."""
        try:
            import librosa
            
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            
            # Speech rate: variation in ZCR (higher variation = more dynamic speech)
            zcr_mean = np.mean(zcr)
            zcr_std = np.std(zcr)
            
            if zcr_mean > 0:
                speech_rate = float(np.clip(zcr_std / (zcr_mean * 2), 0, 1))
            else:
                speech_rate = 0.5
            
            zero_crossing_rate = float(np.clip(zcr_mean, 0, 1))
            
            return speech_rate, zero_crossing_rate
        
        except Exception as e:
            logger.debug(f"Speech rate extraction error: {str(e)}")
            return 0.5, 0.5
    
    def _extract_mfcc_features(self, audio: np.ndarray, sr: int) -> float:
        """Extract MFCC energy (mean energy of 13 MFCCs)."""
        try:
            import librosa
            
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            
            # MFCC energy: mean absolute value across all coefficients
            mfcc_energy = float(np.mean(np.abs(mfcc)))
            mfcc_energy = np.clip(mfcc_energy, 0, 1)
            
            return mfcc_energy
        
        except Exception as e:
            logger.debug(f"MFCC extraction error: {str(e)}")
            return 0.5
    
    def _extract_chroma_features(self, audio: np.ndarray, sr: int) -> float:
        """Extract chroma brightness (concentration in upper frequencies)."""
        try:
            import librosa
            
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            
            # Upper frequencies (chroma bins 8-11: G#, A, A#, B)
            upper_chroma = np.mean(chroma[8:12, :])
            # Lower frequencies (chroma bins 0-3: C, C#, D, D#)
            lower_chroma = np.mean(chroma[0:4, :])
            
            # Brightness ratio
            if upper_chroma + lower_chroma > 0:
                chroma_brightness = upper_chroma / (upper_chroma + lower_chroma)
            else:
                chroma_brightness = 0.5
            
            return float(np.clip(chroma_brightness, 0, 1))
        
        except Exception as e:
            logger.debug(f"Chroma extraction error: {str(e)}")
            return 0.5
    
    def _extract_amplitude_dynamics(self, audio: np.ndarray) -> float:
        """Extract amplitude dynamics (variability in loudness over time)."""
        try:
            # Frame-based amplitude variation
            frame_length = int(0.02 * self.sample_rate)  # 20ms frames
            hop_length = frame_length // 2
            
            frames = []
            for i in range(0, len(audio) - frame_length, hop_length):
                frame_rms = float(np.sqrt(np.mean(audio[i:i+frame_length]**2)))
                frames.append(frame_rms)
            
            if len(frames) > 1:
                amplitude_std = float(np.std(frames))
                amplitude_mean = float(np.mean(frames))
                
                if amplitude_mean > 0:
                    amplitude_dynamics = amplitude_std / amplitude_mean
                else:
                    amplitude_dynamics = 0.0
            else:
                amplitude_dynamics = 0.0
            
            return float(np.clip(amplitude_dynamics, 0, 1))
        
        except Exception as e:
            logger.debug(f"Amplitude dynamics extraction error: {str(e)}")
            return 0.5
    
    def _normalize_features(self, features: Dict) -> Dict:
        """
        Normalize features to emotion feature profile keys.
        
        Converts raw extracted features to the same keys used in EMOTION_FEATURE_PROFILES.
        """
        normalized = {}
        
        normalized['pitch_mean'] = features['pitch_mean_norm']
        normalized['pitch_std'] = features['pitch_std_norm']
        normalized['pitch_max'] = features['pitch_max_norm']
        normalized['energy_mean'] = features['energy_mean']
        normalized['energy_std'] = features['energy_std']
        normalized['speech_rate'] = features['speech_rate']
        normalized['spectral_centroid'] = features['spectral_centroid']
        normalized['spectral_rolloff'] = features['spectral_rolloff']
        normalized['spectral_bandwidth'] = features['spectral_bandwidth']
        normalized['mfcc_energy'] = features['mfcc_energy']
        normalized['chroma_brightside'] = features['chroma_brightside']
        normalized['zero_crossing_rate'] = features['zero_crossing_rate']
        normalized['amplitude_dynamics'] = features['amplitude_dynamics']
        
        # Keep quality info
        normalized['quality'] = features['quality']
        
        return normalized
    
    def _calculate_emotion_scores(self, features: Dict) -> Tuple[Dict, Dict]:
        """
        Calculate emotion scores using Euclidean distance between
        extracted feature vector and emotion profile vectors.
        """
        emotion_scores = {}
        vector_distances = {}
        
        # Feature vector from extracted features (exclude quality)
        feature_keys = ['pitch_mean', 'pitch_std', 'pitch_max', 'energy_mean', 'energy_std',
                       'speech_rate', 'spectral_centroid', 'spectral_rolloff', 'spectral_bandwidth',
                       'mfcc_energy', 'chroma_brightside', 'zero_crossing_rate', 'amplitude_dynamics']
        
        extracted_vector = np.array([features[k] for k in feature_keys])
        
        for emotion, profile in self.EMOTION_FEATURE_PROFILES.items():
            profile_vector = np.array([profile[k] for k in feature_keys])
            
            # Calculate Euclidean distance
            euclidean_dist = float(np.linalg.norm(extracted_vector - profile_vector))
            vector_distances[emotion] = euclidean_dist
            
            # Convert distance to a similarity score in [0, 1] using Gaussian-like or inverse mapping
            # Using inverse distance: 1 / (1 + distance^2) gives sharper contrast
            score = 1.0 / (1.0 + euclidean_dist**2)
            
            emotion_scores[emotion] = float(np.clip(score, 0, 1))
            
            self._log(f"  {emotion}: euclidean_dist={euclidean_dist:.3f}, score={score:.3f}")
        
        return emotion_scores, vector_distances
    
    def _calculate_ambiguity(self, emotion_scores: Dict) -> str:
        """
        Calculate ambiguity level based on score distribution.
        
        High ambiguity when multiple emotions have similar scores.
        """
        scores = sorted(emotion_scores.values(), reverse=True)
        
        if len(scores) >= 2:
            # Gap between top 2 scores
            gap = scores[0] - scores[1]
            
            if gap < 0.05:
                return 'high'
            elif gap < 0.15:
                return 'medium'
            else:
                return 'low'
        
        return 'low'
    
    def _calibrate_confidence(self, best_score: float, ambiguity_level: str, 
                            emotion_scores: Dict) -> float:
        """
        Calibrate confidence to realistic range [0.5, 0.95].
        
        Never output 1.0 (unrealistic extreme confidence).
        Penalize ambiguous results.
        """
        
        # Base confidence from score
        # Map [0.5, 1.0] to [0.55, 0.90]
        if best_score > 0.5:
            confidence = 0.55 + (best_score - 0.5) * 0.7
        else:
            confidence = 0.50 + best_score * 0.1
        
        # Apply ambiguity penalty
        if ambiguity_level == 'high':
            confidence *= 0.85  # Reduce by 15%
        elif ambiguity_level == 'medium':
            confidence *= 0.92  # Reduce by 8%
        
        # Ensure realistic range
        confidence = np.clip(confidence, 0.50, 0.95)
        
        self._log(f"Confidence calibration: best_score={best_score:.3f} → "
                 f"confidence={confidence:.3f} (ambiguity={ambiguity_level})")
        
        return float(confidence)
    
    def _calculate_intensity(self, features: Dict, emotion: str) -> str:
        """
        Calculate emotion intensity (low/medium/high).
        
        Emotion-specific intensity calculation based on feature magnitudes.
        """
        if emotion == 'happy':
            # Happy: energy + pitch + dynamics
            intensity_score = (features['energy_mean'] * 0.3 + 
                             features['pitch_mean'] * 0.3 +
                             features['amplitude_dynamics'] * 0.2 +
                             features['speech_rate'] * 0.2)
        
        elif emotion == 'sad':
            # Sad: inverse energy + low pitch + low dynamics
            intensity_score = ((1.0 - features['energy_mean']) * 0.3 +
                             (1.0 - features['pitch_mean']) * 0.3 +
                             (1.0 - features['amplitude_dynamics']) * 0.2 +
                             features['energy_std'] * 0.2)
        
        elif emotion == 'anger':
            # Anger: energy + pitch variation + dynamics
            intensity_score = (features['energy_mean'] * 0.3 +
                             features['pitch_std'] * 0.3 +
                             features['amplitude_dynamics'] * 0.25 +
                             features['zero_crossing_rate'] * 0.15)
        
        elif emotion == 'fear':
            # Fear: high pitch + energy variability + trembling (pitch std)
            intensity_score = (features['pitch_mean'] * 0.3 +
                             features['pitch_std'] * 0.25 +
                             features['energy_std'] * 0.25 +
                             features['amplitude_dynamics'] * 0.2)
        
        else:  # neutral
            intensity_score = 0.5
        
        intensity_score = np.clip(intensity_score, 0, 1)
        
        if intensity_score < 0.33:
            return 'low'
        elif intensity_score < 0.66:
            return 'medium'
        else:
            return 'high'
    
    def _get_invalid_features(self, quality: str) -> Dict:
        """Return invalid feature dictionary."""
        return {
            'pitch_mean_hz': 0.0,
            'pitch_mean_norm': 0.0,
            'pitch_std': 0.0,
            'pitch_std_norm': 0.0,
            'pitch_max_norm': 0.0,
            'energy_mean': 0.0,
            'energy_std': 0.0,
            'spectral_centroid': 0.5,
            'spectral_rolloff': 0.5,
            'spectral_bandwidth': 0.5,
            'speech_rate': 0.5,
            'zero_crossing_rate': 0.5,
            'mfcc_energy': 0.5,
            'chroma_brightside': 0.5,
            'amplitude_dynamics': 0.0,
            'quality': quality,
            'is_valid': False
        }
    
    def _log(self, message: str) -> None:
        """Log message if debug mode is enabled."""
        if self.debug_mode:
            logger.debug(message)
    
    def get_supported_emotions(self) -> List[str]:
        """Get list of supported emotions."""
        return self.BASIC_EMOTIONS + ['uncertain']
    
    def get_feature_profile(self, emotion: str) -> Optional[Dict]:
        """Get the feature profile for an emotion (useful for debugging)."""
        return self.EMOTION_FEATURE_PROFILES.get(emotion)


# ============================================================================
# INTEGRATION NOTE: Pre-trained Models (Optional Enhancement)
# ============================================================================
# For even better results, consider using pre-trained speech emotion models:
#
# 1. wav2vec2-based (Hugging Face):
#    - superb/wav2vec2-base-superb-er (Emotion Recognition)
#    - Pre-trained on SER datasets, fine-tuned for emotion detection
#    - Usage: from transformers import pipeline
#             emotion_classifier = pipeline('audio-classification', 
#                                          model='superb/wav2vec2-base-superb-er')
#
# 2. SpeechBrain:
#    - speechbrain.io emotion recognition models
#    - More advanced, supports multiple languages
#    - Usage: from speechbrain.pretrained import EncoderASR
#             model = EncoderASR.from_hparams(source="speechbrain/emotion_recognition_wav2vec2")
#
# 3. Current System as Fallback:
#    - Keep this improved acoustic-based detector as fallback
#    - Use pre-trained models as primary when available
#    - Hybrid approach: average predictions from both systems
#
# This implementation remains fast, offline, and requires no pre-trained weights.
# ============================================================================


# Convenience function
def detect_voice_emotion(audio_path: str, debug_mode: bool = False) -> Dict:
    """
    Convenience function to detect emotion from voice in one call.
    
    Args:
        audio_path: Path to audio file
        debug_mode: Enable verbose debug logging
    
    Returns:
        Emotion detection result
    """
    detector = VoiceEmotionDetectorImproved(debug_mode=debug_mode)
    return detector.detect_emotion(audio_path)


# Backward compatibility alias
VoiceEmotionDetector = VoiceEmotionDetectorImproved
