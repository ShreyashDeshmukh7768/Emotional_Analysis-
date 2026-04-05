"""
Configuration File

Adjust settings for the emotion detection system.
"""

# STT Configuration
STT_CONFIG = {
    'model_name': 'base',           # tiny, base, small, medium, large
    'device': 'cpu',                # cpu, cuda, mps (Apple Silicon)
    'language': None,               # None for auto-detection, or language code
}

# Text Emotion Detection Configuration
TEXT_EMOTION_CONFIG = {
    'model_name': 'j-hartmann/emotion-english-distilroberta-base',
    'aggregate': True,              # Map to basic emotions
}

# Voice Emotion Detection Configuration
VOICE_EMOTION_CONFIG = {
    'sample_rate': 22050,           # Audio sample rate (Hz)
    'n_mels': 128,                  # Mel frequency bins
    'n_mfcc': 13,                   # MFCC coefficients
}

# Emotion Fusion Configuration
FUSION_CONFIG = {
    'text_weight': 0.4,             # Text emotion weight
    'voice_weight': 0.6,            # Voice emotion weight (higher priority)
    'conflict_threshold': 0.5,      # Similarity threshold for conflict detection
    'confidence_threshold': 0.6,    # Minimum confidence to trust detection
}

# Response Generation Configuration
RESPONSE_CONFIG = {
    'enable_conflict_responses': True,
    'enable_confidence_modifiers': True,
    'response_variety': True,       # Use random selection from templates
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',                # DEBUG, INFO, WARNING, ERROR, CRITICAL
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
}

# Processing Configuration
PROCESSING_CONFIG = {
    'verbose': True,                # Print detailed output
    'save_results': False,          # Save results to JSON
    'results_dir': './results',     # Directory for saving results
}

# Model Cache Configuration
MODEL_CACHE = {
    'cache_dir': '~/.cache/emotion_system',
    'auto_download': True,          # Auto-download missing models
}
