import argparse
import sys
from pathlib import Path

import joblib

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocess import clean_text


def load_artifacts(models_dir: Path):
    model_path = models_dir / "best_model.joblib"
    vectorizer_path = models_dir / "vectorizer.joblib"
    label_encoder_path = models_dir / "label_encoder.joblib"
    missing = [str(path) for path in [model_path, vectorizer_path, label_encoder_path] if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts. Run training first with: python src/train.py --data data/sample_issues.csv\n"
            + "\n".join(missing)
        )
    return joblib.load(model_path), joblib.load(vectorizer_path), joblib.load(label_encoder_path)


def predict_label(title: str, body: str, models_dir: Path = ROOT_DIR / "models"):
    model, vectorizer, label_encoder = load_artifacts(models_dir)
    text = clean_text(f"{title or ''} {body or ''}")
    features = vectorizer.transform([text])
    pred = model.predict(features)
    label = label_encoder.inverse_transform(pred)[0]
    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = dict(zip(label_encoder.classes_, model.predict_proba(features)[0]))
    return label, probabilities


def parse_args():
    parser = argparse.ArgumentParser(description="Predict the label of a GitHub Issue.")
    parser.add_argument("--title", required=True, help="Issue title.")
    parser.add_argument("--body", default="", help="Issue body.")
    parser.add_argument("--models-dir", default=str(ROOT_DIR / "models"), help="Directory containing saved artifacts.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    label, probabilities = predict_label(args.title, args.body, Path(args.models_dir))
    print(f"Predicted label: {label}")
    if probabilities:
        print("Class probabilities:")
        for class_name, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
            print(f"  {class_name}: {probability:.4f}")
