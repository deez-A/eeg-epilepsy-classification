"""Recording-level EEG classification; research use only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, detrend, welch
from scipy.integrate import trapezoid
from scipy.stats import entropy
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, RocCurveDisplay, PrecisionRecallDisplay,
                             ConfusionMatrixDisplay)

FS = 512
LENGTH = 20 * FS
WINDOW = 4 * FS
STEP = WINDOW // 2
EPS = 1e-8
BANDS = [(0.5, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
CLASSES = {'Healthy Individuals': 0, 'Epileptic Patients': 1}


def preprocess(x):
    """Zero-phase Butterworth bandpass; offline processing only."""
    return sosfiltfilt(butter(4, [0.5, 40], fs=FS, btype='bandpass', output='sos'), detrend(x))


def windows(x):
    return [x[i:i + WINDOW] for i in range(0, len(x) - WINDOW + 1, STEP)]


def features(x):
    f, p = welch(x, fs=FS, nperseg=len(x))
    powers = np.array([trapezoid(p[(f >= a) & (f <= b)], f[(f >= a) & (f <= b)]) for a, b in BANDS])
    d1, d2 = np.diff(x), np.diff(x, n=2)
    v, v1, v2 = np.var(x), np.var(d1), np.var(d2)
    mobility = np.sqrt(v1 / (v + EPS))
    complexity = np.sqrt(v2 / (v1 + EPS)) / (mobility + EPS)
    return np.r_[np.log(powers / (powers.sum() + EPS) + EPS),
                 np.abs(d1).sum(), np.sqrt(np.mean(x*x)), v, mobility, complexity,
                 entropy(p) if p.sum() > 0 else 0.0]


def load(root):
    X, y, groups, skipped = [], [], [], []
    for folder, label in CLASSES.items():
        paths = sorted((root / folder).glob('*.csv'))
        if not paths:
            raise ValueError(f'No CSV recordings in {root / folder}')
        for path in paths:
            frame = pd.read_csv(path, header=None)
            if frame.shape[1] != 1:
                skipped.append(f'{folder}/{path.name}')
                continue
            x = pd.to_numeric(frame.iloc[:, 0], errors='coerce').to_numpy(float)
            if len(x) < LENGTH or not np.isfinite(x[:LENGTH]).all():
                skipped.append(f'{folder}/{path.name}')
                continue
            for w in windows(preprocess(x[:LENGTH])):
                X.append(features(w)); y.append(label); groups.append(f'{folder}/{path.name}')
    return np.array(X), np.array(y), np.array(groups), skipped


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), sensitivity=recall_score(y, pred),
                specificity=float(tn/(tn+fp)), macro_f1=f1_score(y, pred, average='macro'),
                roc_auc=roc_auc_score(y, score), average_precision=average_precision_score(y, score),
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def evaluate(X, y, groups, cv):
    # Uncalibrated decision scores avoid SVC's internal non-group-aware probability calibration.
    model = make_pipeline(StandardScaler(), SVC(C=1, gamma='scale', kernel='rbf', class_weight='balanced'))
    for train, test in cv.split(X, y, groups):
        assert not set(groups[train]) & set(groups[test])
    scores = cross_val_predict(model, X, y, groups=groups, cv=cv, method='decision_function')
    return metrics(y, (scores >= 0).astype(int), scores), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    X, y, groups, skipped = load(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'recordings': len(set(groups)), 'windows': len(y), 'features': X.shape[1],
              'excluded_recordings': len(skipped), 'class_counts': np.bincount(y).tolist(),
              'majority_baseline': metrics(y, np.zeros_like(y), np.zeros_like(y, dtype=float))}
    for name, cv in [('loro', LeaveOneGroupOut()), ('group_kfold', GroupKFold(5))]:
        result[name], scores = evaluate(X, y, groups, cv)
        if name == 'loro':
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            for label, display in [('roc', RocCurveDisplay.from_predictions(y, scores)),
                                   ('precision_recall', PrecisionRecallDisplay.from_predictions(y, scores)),
                                   ('confusion_matrix', ConfusionMatrixDisplay.from_predictions(y, scores >= 0, display_labels=['Healthy', 'Epilepsy']))]:
                display.ax_.set_title(f'LORO: {label.replace("_", " ")}')
                display.figure_.tight_layout()
                display.figure_.savefig(args.output / f'{label}.png', dpi=150)
                plt.close(display.figure_)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
