import pandas as pd
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / 'results'


def main():
    files = sorted(RESULTS_DIR.glob('*_metrics.csv'))
    if not files:
        print('No metrics files found. Run model scripts first.')
        return
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(by='roc_auc', ascending=False)
    out_file = RESULTS_DIR / 'model_comparison.csv'
    df.to_csv(out_file, index=False)
    print('Model comparison saved to:', out_file)
    print(df)


if __name__ == '__main__':
    main()
