import os
import argparse
import numpy as np
import librosa
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import warnings

# Suppress librosa pyin warnings
warnings.filterwarnings('ignore', category=UserWarning)

def extract_audio_features(filepath):
    """
    Extract MFCC (13), Pitch (mean), Energy (RMS mean), and ZCR (mean).
    Returns a 16-dimensional numpy array.
    """
    try:
        # Load audio using librosa
        y, sr = librosa.load(filepath, sr=22050)
        
        # 1. MFCC (13 coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfccs, axis=1) # 13 features
        
        # 2. Energy (RMS)
        rms = librosa.feature.rms(y=y)
        energy_mean = np.mean(rms) # 1 feature
        
        # 3. Pitch (fundamental frequency using librosa.pyin)
        # We specify reasonable fmin and fmax to avoid warnings
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'), 
            fmax=librosa.note_to_hz('C7'),
            sr=sr,
            frame_length=512,
            hop_length=128
        )
        voiced_f0 = f0[~np.isnan(f0)]
        pitch_mean = np.mean(voiced_f0) if len(voiced_f0) > 0 else 0.0 # 1 feature
        
        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y=y)
        zcr_mean = np.mean(zcr) # 1 feature
        
        # Combine into a single feature vector of length 16
        feature_vector = np.concatenate((mfcc_mean, [pitch_mean, energy_mean, zcr_mean]))
        return feature_vector
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Train RandomForest Voice Emotion Model")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to the audio dataset directory organized by emotion class")
    parser.add_argument("--model_path", type=str, default="weights/voice_rf_pipeline.joblib", help="Where to save the trained model")
    args = parser.parse_args()

    dataset_path = args.dataset_dir
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset directory {dataset_path} does not exist.")
        return

    # Basic emotions we support
    emotions = ['happy', 'sad', 'anger', 'neutral']
    
    X = []
    y = []

    print(f"Scanning dataset directory: {dataset_path}")
    
    # Process audio files in subdirectories
    for emotion in emotions:
        emotion_dir = os.path.join(dataset_path, emotion)
        if not os.path.exists(emotion_dir):
            print(f"Warning: Directory {emotion_dir} missing. Skipping.")
            continue
            
        files = [f for f in os.listdir(emotion_dir) if f.endswith('.wav')]
        print(f"[{emotion}] Found {len(files)} files...")
        
        for file in files:
            filepath = os.path.join(emotion_dir, file)
            features = extract_audio_features(filepath)
            if features is not None:
                X.append(features)
                y.append(emotion)
                
    if len(X) == 0:
        print("Error: No valid audio files processed. Cannot train model.")
        return

    X = np.array(X)
    y = np.array(y)
    
    print(f"\nFeature extraction complete. Matrix size: {X.shape}")
    print(f"Training robust ML pipeline with StandardScaler and RandomForest...")
    
    # 2. Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Train RandomForest (handles class imbalance and non-linear patterns)
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    clf.fit(X_scaled, y)
    
    # Self-evaluate
    y_pred = clf.predict(X_scaled)
    acc = accuracy_score(y, y_pred)
    print("\n--- Training Set Evaluation ---")
    print(f"Accuracy: {acc:.2f}")
    print(classification_report(y, y_pred))
    
    # Save the pipeline
    os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
    pipeline = {
        'scaler': scaler,
        'model': clf,
        'classes': clf.classes_
    }
    joblib.dump(pipeline, args.model_path)
    print(f"Model and scaler saved to {args.model_path}")

if __name__ == "__main__":
    main()
