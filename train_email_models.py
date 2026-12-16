
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create folders
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Load cleaned dataset
print("Loading cleaned email dataset...")

data = pd.read_csv("dataset/cleaned_emails.csv")

X = data["email_text"]
y = data["Spam/Ham"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

# Define models
models = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced"
    )
}

results = []

best_model = None
best_f1 = -1
best_model_name = ""

# Train and evaluate
for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=50000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="spam"
    )
    recall = recall_score(
        y_test, predictions, pos_label="spam"
    )
    f1 = f1_score(
        y_test, predictions, pos_label="spam"
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    # Save best model based on spam F1-score
    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name
        best_predictions = predictions

# Save model comparison
results_df = pd.DataFrame(results)
results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# Save best model
joblib.dump(best_model, "models/spam_classifier.pkl")

# Save confusion matrix and report
report = classification_report(
    y_test,
    best_predictions
)

with open("reports/classification_report.txt", "w") as file:
    file.write(report)

matrix = confusion_matrix(
    y_test,
    best_predictions,
    labels=["ham", "spam"]
)

pd.DataFrame(
    matrix,
    index=["Actual Ham", "Actual Spam"],
    columns=["Predicted Ham", "Predicted Spam"]
).to_csv("reports/confusion_matrix.csv")

print("\n========== FINAL MODEL ==========")
print("Best model:", best_model_name)
print("Best Spam F1-score:", round(best_f1, 4))
print("\nModel comparison:")
print(results_df.to_string(index=False))

print("\nBest model saved successfully!")
print("Reports saved in reports/ folder.")
