from sklearn.ensemble import RandomForestClassifier
from common_utils import load_data, split_data, evaluate_model, save_metrics


def main():
    df, X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(X_train, y_train)

    metrics, cm, report = evaluate_model(model, X_test, y_test, 'RandomForest')
    save_metrics(metrics, cm, report, 'random_forest')
    print('Random Forest completed successfully.')
    print(metrics)


if __name__ == '__main__':
    main()
