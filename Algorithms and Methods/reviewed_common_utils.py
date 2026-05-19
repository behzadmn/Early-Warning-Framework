from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).resolve().parent / 'bank_ews_dataset.xlsx'
RESULTS_DIR = Path(__file__).resolve().parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

FEATURES = ['CAR', 'NPL', 'LIQ', 'ROA', 'ROE', 'LEV', 'LG', 'FA', 'OD', 'M2G', 'IR', 'EX', 'INF', 'GDPG']
TARGET = 'imbalance'


def load_data():
    df = pd.read_excel(DATA_FILE, sheet_name='data')
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return df, X, y


def split_data(X, y, random_state=42):
    return train_test_split(X, y, test_size=0.25, random_state=random_state, stratify=y)


def scale_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, scaler


def evaluate_model(model, X_test, y_test, model_name='model'):
    y_pred = model.predict(X_test)
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        scores = model.decision_function(X_test)
        # min-max transform to 0..1 for reporting only
        min_s, max_s = scores.min(), scores.max()
        y_proba = (scores - min_s) / (max_s - min_s + 1e-9)
    else:
        y_proba = y_pred

    metrics = {
        'model': model_name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_proba)),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)
    return metrics, cm, report


def save_metrics(metrics, cm, report, filename_prefix):
    metrics_df = pd.DataFrame([metrics])
    metrics_path = RESULTS_DIR / f'{filename_prefix}_metrics.csv'
    cm_path = RESULTS_DIR / f'{filename_prefix}_confusion_matrix.csv'
    report_path = RESULTS_DIR / f'{filename_prefix}_classification_report.txt'

    metrics_df.to_csv(metrics_path, index=False)
    pd.DataFrame(cm).to_csv(cm_path, index=False)
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    return metrics_path, cm_path, report_path
