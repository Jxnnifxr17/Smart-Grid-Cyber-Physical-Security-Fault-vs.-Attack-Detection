# Project Report: Detecting Faults and Cyber Attacks in Smart-Grid Telemetry

## 1. Problem

Modern substations are cyber-physical systems: a protection relay can trip because of a real electrical fault *or* because an attacker injected a command or falsified a measurement. Operators need to answer three questions quickly:

1. Is something abnormal?
2. Is it an equipment **fault** or a cyber **attack**? (The response differs: dispatch a crew vs. isolate and investigate.)
3. Which specific event is it?

This project builds and evaluates ML models for all three, and tests how they behave on attack types they have never seen.

## 2. Data

10,000 rows, 12 numeric/binary telemetry features, no missing values or duplicates. Each row has four label columns at different granularities; the 7-class `Event_Label` is the primary target.

| Group | Classes (≈1,428 samples each) |
|---|---|
| Normal | Normal_Operation |
| Faults | Overload_Fault, Line_to_Ground_Fault, Short_Circuit_Fault |
| Attacks | Data_Injection_Attack, Relay_Settings_Change_Attack, Tripping_Command_Attack |

**Observations from EDA**
- Classes are balanced, so accuracy and macro-F1 are both meaningful.
- The probability that the next row has the same label is 0.138, essentially the 1/7 ≈ 0.143 expected by chance. Rows are independent snapshots, not a time series, so `Time(s)` was dropped and random stratified splits are valid.
- Short-circuits show high current and power with low frequency; line-to-ground faults show voltage sag; attacks sit between normal and fault levels in current/power with elevated voltage and harmonic distortion.
- Breaker/relay status separates several classes cleanly: Relay Settings Change has relay off with breaker on; Tripping Command has breaker off with relay on.

## 3. Methods

**Features.** The 11 raw signals (after dropping `Time(s)`) plus four physics-based features: apparent power `S = V·I`, the residual `P − S·PF`, the residual `√(P²+Q²) − S`, and the ratio `Q/P`. The residuals measure how physically consistent a reading is, which is relevant to spoofed measurements.

**Split and validation.** 80/20 stratified train/test split (8,000 / 2,000), with 5-fold stratified cross-validation on the training set.

**Supervised models.** Logistic Regression, Random Forest (300 trees), Histogram Gradient Boosting, and an MLP (128-64-32), all evaluated on macro-F1.

**Unsupervised models.** Trained only on the Normal_Operation training rows (70% to fit, 30% to calibrate the threshold at the 95th percentile of normal scores):
- Isolation Forest (400 trees)
- Autoencoder (MLP regressor, 16-6-16 bottleneck) scored by reconstruction error

## 4. Results

### 4.1 Supervised classification

| Model | CV macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Logistic Regression | 1.000 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 |
| Gradient Boosting | 1.000 | 1.000 | 1.000 |
| Neural Net (MLP) | ~1.000 | 1.000 | 1.000 |

The 3-class Normal / Fault / Attack task is also 100% accurate.

**Interpretation.** A linear model matching a neural net means the classes are almost linearly separable. This strongly suggests simulated data where each event type was generated from its own distinct signal ranges. These scores should be read as "the pipeline works," not as evidence of real-world performance.

### 4.2 Ablation: reliance on breaker/relay status

| Feature set | Test macro-F1 |
|---|---|
| All features | 1.000 |
| No engineered features | 1.000 |
| No breaker/relay status | 0.9935 |
| Analog only (no status, no engineered) | 0.9925 |

If an attacker can spoof status flags, the analog signals alone still separate nearly everything, with a small residual error appearing once status is removed. The engineered physics features did not measurably help here because the raw signals are already sufficient.

### 4.3 Explainability

Permutation importance ranks voltage, frequency, relay status, breaker status, and active power highest. Current, reactive power, and temperature score near zero. This does **not** mean they are uninformative: they are redundant with other features (power is derived from voltage and current), and permutation importance underestimates correlated features because the model can recover the information from the others.

### 4.4 Unsupervised anomaly detection

| Detector | ROC-AUC | Anomaly recall | False-alarm rate |
|---|---|---|---|
| Isolation Forest | ≈ 1.000 | 1.000 | 0.049 |
| Autoencoder | ≈ 1.000 | 1.000 | 0.021 |

Trained with no attack labels at all, both detectors flag every fault and attack class in the test set while keeping false alarms near the 5% calibration target.

### 4.5 Unseen-attack stress test

Each attack class was removed from training in turn.

| Held-out attack | Supervised: missed as Normal | Supervised: most common guess | Autoencoder: flagged |
|---|---|---|---|
| Data Injection | 12.2% | Relay Settings Change | 100% |
| Relay Settings Change | 0% | Data Injection | 100% |
| Tripping Command | 0% | Data Injection | 100% |

The supervised model cannot name a class it never saw, so it assigns the nearest known attack label, and for Data Injection it even calls some samples Normal. The autoencoder flags all of them because it only needs to know what normal looks like.

## 5. Discussion

The practical takeaway is a **layered design**: a supervised classifier gives precise labels for known events, while an unsupervised anomaly detector acts as a safety net for novel ones. A known-class classifier alone can silently misroute a new attack as a different known attack or as normal.

## 6. Limitations

- **Synthetic-looking data.** Near-perfect separability means the benchmark cannot distinguish model quality, and results will not transfer directly to real grid data.
- **Independent snapshots.** No temporal dynamics, multi-step attack campaigns, or sensor drift.
- **Non-adaptive threat model.** Attacks are not crafted to evade the detector.
- **Anomaly detection is easy here.** Every anomaly class is far from normal, so detection rates of 100% reflect the dataset more than the method.
- **Threshold calibration** used a small held-out normal slice (~340 samples), so false-alarm estimates are approximate.

## 7. Future work

1. Add increasing Gaussian noise and sensor drift, and plot F1 versus noise level for each model.
2. Evaluate against an adversary who perturbs analog signals to imitate normal operation.
3. Validate on a real or higher-fidelity power-system attack dataset.
4. Add a sequence model (LSTM / 1D-CNN) if time-series data is available.
5. Report calibrated probabilities and an alert-prioritization score for operator use.

## 8. Reproducibility

Everything is in `smart_grid_security_ml_ai_project.ipynb`. A fixed random seed (42) is used throughout. Install dependencies from `requirements.txt` and update the dataset path in the first code cell.
