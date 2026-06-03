import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import load_issue_data, split_dataset
from src.evaluate import evaluate_model
from src.preprocess import preprocess_texts
from src.utils import ensure_dirs, plot_confusion_matrix, plot_metric_bar


def build_models(random_state: int):
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            class_weight="balanced",
        ),
    }


def train(args):
    ensure_dirs(args.models_dir, args.results_dir)

    df = load_issue_data(args.data)
    x_train_raw, x_test_raw, y_train_raw, y_test_raw = split_dataset(
        df,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    x_train_clean = preprocess_texts(x_train_raw, remove_stopwords=args.remove_stopwords)
    x_test_clean = preprocess_texts(x_test_raw, remove_stopwords=args.remove_stopwords)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    label_names = label_encoder.classes_

    vectorizer = TfidfVectorizer(
        max_features=args.max_features,
        ngram_range=(args.ngram_min, args.ngram_max),
    )
    x_train = vectorizer.fit_transform(x_train_clean)
    x_test = vectorizer.transform(x_test_clean)

    rows = []
    reports = {}
    evaluations = {}

    for model_name, model in build_models(args.random_state).items():
        model.fit(x_train, y_train)
        metrics = evaluate_model(model, x_test, y_test, label_names)
        evaluations[model_name] = {"model": model, "metrics": metrics}
        reports[model_name] = metrics["classification_report"]
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "macro_f1": metrics["macro_f1"],
            }
        )

    results_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    results_path = Path(args.results_dir) / "results.csv"
    results_df.to_csv(results_path, index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = evaluations[best_model_name]["model"]
    best_metrics = evaluations[best_model_name]["metrics"]

    joblib.dump(best_model, Path(args.models_dir) / "best_model.joblib")
    joblib.dump(vectorizer, Path(args.models_dir) / "vectorizer.joblib")
    joblib.dump(label_encoder, Path(args.models_dir) / "label_encoder.joblib")

    plot_metric_bar(
        results_df,
        "accuracy",
        "Model Accuracy Comparison",
        str(Path(args.results_dir) / "accuracy_comparison.png"),
    )
    plot_metric_bar(
        results_df,
        "macro_f1",
        "Model Macro-F1 Comparison",
        str(Path(args.results_dir) / "macro_f1_comparison.png"),
    )
    plot_confusion_matrix(
        best_metrics["confusion_matrix"],
        label_names,
        str(Path(args.results_dir) / "confusion_matrix.png"),
    )

    report_path = Path(args.results_dir) / "classification_reports.txt"
    with report_path.open("w", encoding="utf-8") as f:
        for model_name, report in reports.items():
            f.write(f"===== {model_name} =====\n")
            f.write(report)
            f.write("\n\n")

    metadata = {
        "best_model": best_model_name,
        "labels": label_names.tolist(),
        "max_features": args.max_features,
        "ngram_range": [args.ngram_min, args.ngram_max],
        "remove_stopwords": args.remove_stopwords,
    }
    with (Path(args.models_dir) / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Training complete. Best model: {best_model_name}")
    print(results_df.to_string(index=False))
    return best_model_name, results_df


def parse_args():
    parser = argparse.ArgumentParser(description="Train GitHub Issue classification models.")
    parser.add_argument("--data", default=str(ROOT_DIR / "data" / "sample_issues.csv"), help="CSV dataset path.")
    parser.add_argument("--max-features", type=int, default=5000, help="Maximum TF-IDF features.")
    parser.add_argument("--ngram-min", type=int, default=1, help="Minimum n-gram size.")
    parser.add_argument("--ngram-max", type=int, default=2, help="Maximum n-gram size.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument("--remove-stopwords", action="store_true", help="Remove English stop words.")
    parser.add_argument("--models-dir", default=str(ROOT_DIR / "models"), help="Directory for saved models.")
    parser.add_argument("--results-dir", default=str(ROOT_DIR / "results"), help="Directory for results.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
