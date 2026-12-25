# Respiratory Sound Classification with a Time-Series Transformer

A small Transformer encoder, trained from scratch, that classifies breathing cycles from the ICBHI 2017 Respiratory Sound Database into four classes: **normal, wheeze, crackle** and **both**.

This is the code of our B.Sc. thesis at the Electronics and Communication Engineering Discipline, Khulna University, Bangladesh.

![Pipeline](figures/pipeline.png)

## Main points

- **Small model:** about 71 thousand learnable parameters, no pretraining.
- **Patient-wise evaluation:** no patient appears in more than one of the training, validation and test sets.
- **Controlled comparison:** two patch lengths (25 ms and 125 ms) and two inputs (raw waveform and log-mel), with everything else kept the same.

## Method

1. Read each recording, convert it to mono, scale it by its peak and resample it to 4 kHz.
2. Cut it into breathing cycles using the annotation files.
3. Remove very long cycles and apply z-score normalization to each cycle. This leaves 6654 of 6898 cycles.
4. Split by patient into 60:20:20 (4346 / 1092 / 1216 cycles).
5. Divide each cycle into patches and describe each patch by its raw samples or by 64 log-mel values.
6. Classify the patch sequence with a 2-layer, 4-head Transformer encoder (d = 64) and masked mean pooling.

Training uses Adam, class-weighted cross-entropy and early stopping on the validation macro F1.

<img src="figures/architecture.png" alt="Model architecture" width="380">

## Results

All four settings were trained with three random seeds. Mean ± standard deviation on the test set (1216 cycles from 26 unseen patients):

| Patch | Input | Accuracy (%) | Macro F1 | Sensitivity | Specificity | ICBHI score |
|---|---|---|---|---|---|---|
| 125 ms | raw | 40.7 ± 1.9 | 0.248 ± 0.019 | 0.151 ± 0.067 | 0.665 ± 0.077 | 0.408 ± 0.019 |
| 25 ms | raw | 45.6 ± 1.1 | 0.286 ± 0.022 | 0.243 ± 0.041 | 0.670 ± 0.020 | 0.457 ± 0.011 |
| 125 ms | log-mel | 45.6 ± 2.7 | 0.305 ± 0.015 | 0.308 ± 0.045 | 0.606 ± 0.099 | 0.457 ± 0.027 |
| **25 ms** | **log-mel** | **48.1 ± 7.3** | **0.325 ± 0.031** | **0.355 ± 0.044** | 0.609 ± 0.190 | **0.482 ± 0.073** |

- Log-mel input gave higher sensitivity than raw input in all six seed-by-seed comparisons, and higher macro F1 in five of the six.
- 25 ms log-mel had the best average, but its scores also varied the most between seeds.

The single-run results reported in the thesis (seed 2, trained on CPU) are 45.8 / 47.1 / 48.1 / 50.7% accuracy and 0.243 / 0.300 / 0.330 / 0.376 macro F1, in the same order as the table. The confusion matrix below is from the 25 ms log-mel run of that set.

<img src="figures/confusion_matrix.png" alt="Confusion matrix of the 25 ms log-mel model" width="420">

### Limitations

- This is a research project, not a diagnostic tool. Wheeze cycles in particular are rarely detected correctly.
- Results change between seeds, and also between CPU and GPU runs with the same seed, so a new run will not give exactly the numbers above.
- The scores come from our own patient-wise split and are not directly comparable with papers that use a different split.

## How to run

```bash
pip install -r requirements.txt
```

Download the [ICBHI 2017 database](https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge) and unzip it. The dataset is not included in this repository. Then:

```bash
# cut the recordings into 4 kHz breathing cycles
python prepare_data.py --icbhi-dir path/to/ICBHI_final_database

# train and test the best setting
python train.py --patch-ms 25 --features logmel

# the other settings
python train.py --patch-ms 125 --features raw
```

Each run saves the model weights and a `metrics.json` file in `runs/`. A GPU is not required.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Reads the recordings and cuts them into cycles |
| `dataset.py` | Length filter, patient-wise split, patches and log-mel features |
| `model.py` | The RespiratoryTST model |
| `train.py` | Training, early stopping and evaluation |
| `notebooks/respiratory_tst_experiments.ipynb` | Colab notebook of the experiments, with outputs. It reads the preprocessed cycles from Google Drive |

## Authors

Hisam Uddin and Alok Sah  
Supervisor: Dr. Md. Nazmul Hasan, Associate Professor, ECE Discipline, Khulna University

## Dataset reference

B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," *Physiological Measurement*, vol. 40, no. 3, 035001, 2019.
