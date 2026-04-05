import sys
import argparse
import joblib
import numpy as np
from scripts.train_voice_model import extract_audio_features

def test_audio(audio_path, model_path="weights/voice_rf_pipeline.joblib"):
    print(f"Loading model from {model_path}...")
    try:
        pipeline = joblib.load(model_path)
        scaler = pipeline['scaler']
        model = pipeline['model']
        classes = pipeline['classes']
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Please train the model first running:")
        print("  python scripts/train_voice_model.py --dataset_dir <path>")
        return

    print(f"Extracting features from {audio_path}...")
    features = extract_audio_features(audio_path)
    if features is None:
        return
        
    # Unpack for debug printing
    mfccs = features[:13]
    pitch = features[13]
    energy = features[14]
    zcr = features[15]

    print("\n--- Feature Summary ---")
    print(f"Pitch (Mean): {pitch:.2f} Hz")
    print(f"Energy (RMS Mean): {energy:.4f}")
    print(f"ZCR (Mean): {zcr:.4f}")
    print(f"MFCCs (Mean of 13 coef): {np.mean(mfccs):.4f}")

    # Scale the extracted feature exactly like in training
    scaled_features = scaler.transform([features])
    
    print("\n--- Model Predictions ---")
    probabilities = model.predict_proba(scaled_features)[0]
    
    # Match probs to their emotion classes
    prob_dict = dict(zip(classes, probabilities))
    for emotion, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
        print(f"{emotion.capitalize()}: {prob*100:.1f}%")
        
    best_emotion = classes[np.argmax(probabilities)]
    confidence = np.max(probabilities)
    print(f"\n=> Predicted Emotion: {best_emotion.upper()} ({confidence*100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Voice Emotion ML Model")
    parser.add_argument("audio_path", type=str, help="Path to the test audio file")
    parser.add_argument("--model_path", type=str, default="weights/voice_rf_pipeline.joblib", help="Path to trained model")
    args = parser.parse_args()
    
    test_audio(args.audio_path, args.model_path)
