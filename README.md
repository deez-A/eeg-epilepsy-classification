# Single-Channel EEG Classification for Epilepsy

An academic project exploring classification of EEG recordings from healthy individuals and people with epilepsy during activities of daily living (ADL). This is not seizure-event detection or a clinically validated diagnostic tool.

## Pipeline

512 Hz, FP1 recordings → detrending → zero-phase Butterworth bandpass (0.5–40 Hz, order 4) → 4-second windows with 50% overlap → 11 handcrafted features → StandardScaler → class-balanced RBF SVM → recording-grouped cross-validation.

Features: five log relative band powers, line length, RMS, variance, Hjorth mobility and complexity, and spectral entropy. Welch uses one segment per window, preserving the original feature definition. Scaling is fitted only on training folds.

## Dataset

The supplied archive matches the published description of **Activities of Daily Livings Using a Portable EEG Headset** (IEEE DataPort, 2021): 90 single-column recordings (60 healthy, 30 epilepsy), nominally 20 seconds at 512 Hz, recorded at FP1 with a NeuroSky MindWave 2.0 headset.

**Citation:** Shafaq Zia and Ali Nawaz Khan, “Activities of Daily livings using a Portable EEG Headset,” IEEE DataPort, May 10, 2021. [doi:10.21227/mtwx-p951](https://doi.org/10.21227/mtwx-p951).

[Official dataset page](https://ieee-dataport.org/open-access/activities-daily-livings-using-portable-eeg-headset). Download requires an IEEE account. Metadata match is verified; archive identity has not been independently checksum-verified. Raw data are not redistributed. Follow the provider's usage terms.

## Results

89 valid recordings, 801 windows (531 healthy, 270 epilepsy), 11 features. One malformed/short recording excluded. Metrics are pooled out-of-fold **window-level** results, not patient-level outcomes.

| Metric | Majority baseline | Leave-one-recording-out | GroupKFold (5) |
|---|---:|---:|---:|
| Accuracy | 66.29% | 67.04% | 67.29% |
| Balanced accuracy | 50.00% | 66.68% | 67.68% |
| Sensitivity | 0.00% | 65.56% | 68.89% |
| Specificity | 100.00% | 67.80% | 66.48% |
| Macro F1 | 0.399 | 0.652 | 0.658 |
| ROC-AUC | 0.500 | 0.749 | 0.750 |
| Average precision | 0.337 | 0.583 | 0.596 |

![ROC curve](results/roc.png)
![Confusion matrix](results/confusion_matrix.png)
![Precision-recall curve](results/precision_recall.png)

## Reproduce

Use Python 3.13 (tested with Python 3.13.5; dependencies are pinned). Obtain the dataset separately with appropriate permission and extract it locally (see [data instructions](data/README.md)).

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python eeg.py --data "data/Activity Daily Living" --output results
```

## Methodological corrections

The original academic experiment reported 72.4% accuracy and 0.743 ROC-AUC with a 0.5 probability threshold, but grouped by bare filenames (83 groups for 89 recordings). This revision uses class-qualified recording IDs, stable second-order-section filtering, and uncalibrated SVM decision scores at the default zero threshold, avoiding internal non-group-aware probability calibration. The new scores are not a direct replication of the historical experiment. Thresholds are not optimized on held-out results. The original exploratory logistic regression branch is omitted because it invented subject IDs from filenames and relied on stale predictions.

## Limitations

- Subject identifiers are unavailable: recording separation does not establish subject independence; do not call this LOSO.
- Activities differ between classes and motion/ocular artifacts can confound classification.
- Recording labels are inherited by windows; no seizure onset annotations are available.
- Overlapping windows are correlated; pooled metrics are descriptive, not independent patient estimates.
- Single frontal channel, small dataset, no external clinical validation; zero-phase filtering is offline, not real-time.
- Raw EEG, the original notebook and academic report are intentionally excluded. Dataset redistribution terms have not been verified.

## Acknowledgments

Originally developed as a collaborative Biomedical Engineering academic project at Telkom University with academic guidance. This repository contains a refactored research implementation.

## License

No open-source license has been granted at this time. Public visibility does not grant permission to reuse, modify or redistribute the code. An explicit license may be added after the rights holders agree to its terms. The dataset is governed separately by its provider's terms.
