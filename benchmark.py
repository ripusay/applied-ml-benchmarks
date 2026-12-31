from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def run_benchmarks():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=42,
        stratify=data.target,
    )

    models = {
        "LogisticRegression (scaled)": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        ),
    }

    print(f"{'Model':<30} {'Accuracy':<10} {'F1-Score':<10}")
    print("-" * 52)
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        print(f"{name:<30} {acc:<10.4f} {f1:<10.4f}")

if __name__ == "__main__":
    run_benchmarks()
