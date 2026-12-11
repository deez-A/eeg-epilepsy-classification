# Local dataset

The supplied dataset is described as Activities of Daily Living using a Portable EEG Headset (NeuroSky MindWave 2.0, FP1, 512 Hz). The published metadata match the supplied archive description. Obtain the dataset from [IEEE DataPort](https://doi.org/10.21227/mtwx-p951) (Shafaq Zia and Ali Nawaz Khan, 2021). An IEEE account is required. The archive checksum and redistribution license have not been verified; follow the provider’s terms and do not redistribute without permission.

Expected local layout:

```
data/Activity Daily Living/
    Healthy Individuals/*.csv
    Epileptic Patients/*.csv
```

Each CSV should contain one numeric column without a header and at least 10,240 finite samples. Longer recordings are truncated; malformed or short recordings are excluded. No patient or subject ID mapping is supplied. No raw data is committed.
