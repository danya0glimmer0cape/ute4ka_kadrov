import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import shap

def load_data(path="synthetic_employee_data.csv"):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = pd.get_dummies(df, columns=["department"], drop_first=True)
    X = df.drop(columns=["employee_id"], errors="ignore")
    y = df["left"]
    return X, y

def train(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    return rf, lr

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    print("Classification report:")
    print(classification_report(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_proba))

def explain_model_rf(rf, X_train):
    explainer = shap.TreeExplainer(rf)
    explanation = explainer(X_train)
    return explainer, explanation

def main():
    df = load_data()
    X, y = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    rf, lr = train(X_train, y_train)

    print("=== Random Forest ===")
    evaluate(rf, X_test, y_test)
    print("\n=== Logistic Regression ===")
    evaluate(lr, X_test, y_test)

    explainer, explanation = explain_model_rf(rf, X_train)

    joblib.dump(rf, "rf_model.pkl")
    joblib.dump(lr, "lr_model.pkl")
    joblib.dump(explainer, "shap_explainer.pkl")
    joblib.dump(explanation, "shap_explanation.pkl")

    print("Модель и explainer сохранены.")

if __name__ == "__main__":
    main()
