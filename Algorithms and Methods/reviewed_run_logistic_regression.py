from sklearn.linear_model import LogisticRegression
from common_utils import load_data, split_data, scale_data, evaluate_model, save_metrics


def main():
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_s, X_test_s, scaler = scale_data(X_train, X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)

    metrics, cm, report = evaluate_model(model, X_test_s, y_test, 'LogisticRegression')
    save_metrics(metrics, cm, report, 'logistic_regression')
    print('Logistic Regression completed successfully.')
    print(metrics)


if __name__ == '__main__':
    main()
