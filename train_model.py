from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_headlines.csv"
MODEL_DIR = BASE_DIR / "models"

def train_and_save():
    df = pd.read_csv(DATA_PATH).dropna(subset=["headline"])
    X = df["headline"].astype(str)
    MODEL_DIR.mkdir(exist_ok=True)
    metrics = {"dataset_size": len(df)}
    for target, filename in [("is_misleading","misleading_model.joblib"),("is_clickbait","clickbait_model.joblib")]:
        y = df[target].astype(int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), lowercase=True, strip_accents="unicode",
                                      sublinear_tf=True, max_features=12000)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ])
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics[target.replace("is_","")] = {
            "accuracy": accuracy_score(y_test,preds),
            "precision": precision_score(y_test,preds,zero_division=0),
            "recall": recall_score(y_test,preds,zero_division=0),
            "f1": f1_score(y_test,preds,zero_division=0),
            "confusion_matrix": confusion_matrix(y_test,preds,labels=[0,1]).tolist()
        }
        joblib.dump(model, MODEL_DIR/filename)
    joblib.dump(metrics, MODEL_DIR/"metrics.joblib")
    return metrics

if __name__ == "__main__":
    result = train_and_save()
    print("Models trained and saved.")
    print(result)
