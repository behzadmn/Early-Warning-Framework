from sklearn.ensemble import GradientBoostingClassifier
from common_utils import load_data, split_data, evaluate_model, save_metrics


def main():
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train, y_train)

    metrics, cm, report = evaluate_model(model, X_test, y_test, 'GradientBoosting')
    save_metrics(metrics, cm, report, 'gradient_boosting')
    print('Gradient Boosting completed successfully.')
    print(metrics)


if __name__ == '__main__':
    main()
