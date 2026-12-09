# Smart Grid Cyber-Physical Security: Fault vs. Attack Detection

Machine learning and deep learning pipeline that detects and classifies faults and cyber attacks in smart-grid substation telemetry, including attacks the model was never trained on.

Heads up: every supervised model reaches ~100% accuracy on this dataset (even logistic regression), which indicates the data is simulated with highly separable classes. The most informative parts of this project are the ablation study and the unseen-attack stress test, not the headline accuracy. See REPORT.md for the full discussion.

## Overview
- Data	10,000 samples, 12 telemetry signals, 7 event classes (no missing values or duplicates). 
- Signals	Voltage, current, active/reactive power, power factor, frequency, harmonic distortion, temperature, breaker status, relay status, tap position. 
- Classes	Normal; Faults: Overload, Line-to-Ground, Short-Circuit; Attacks: Data Injection, Relay Settings Change, Tripping Command. 
- Tasks	7-class event classification, 3-class Normal/Fault/Attack, unsupervised anomaly detection. 

## What's in the notebook
- EDA: class balance, per-class signal distributions, and a check that labels are independent across rows (no temporal structure, so random stratified splits are valid).
- Feature engineering: physics-consistency features (apparent power, P = S·PF residual, P² + Q² = S² residual, Q/P ratio).
- Supervised models: Logistic Regression, Random Forest, Gradient Boosting, Neural Net (MLP), compared with 5-fold CV and a held-out test set.
- Ablation: performance with and without breaker/relay status and engineered features (robustness if status flags are spoofed).
- Hierarchical view: Normal vs. Fault vs. Attack.
- Explainability: permutation importance.
- Unsupervised anomaly detection: Isolation Forest and a neural autoencoder trained only on normal data, with the threshold calibrated on held-out normal samples.
- Unseen-attack test: leave one attack class out of training and compare the supervised model against the autoencoder.

## Key results
| Experiment / Setup | Result |
| :--- | :--- |
| 7-class classification (all 4 models) | ~100% test accuracy / macro-F1 |
| 3-class (Normal / Fault / Attack) | 100% |
| Ablation (no breaker/relay status, no engineered features) | Macro-F1 drops to ~0.993 |
| Isolation Forest (normal-only training) | ROC-AUC ≈ 1.0, 100% anomaly recall, ~4.9% false alarms |
| Autoencoder (normal-only training) | ROC-AUC ≈ 1.0, 100% anomaly recall, ~2.1% false alarms |
| Unseen attack (supervised model) | Mislabels held-out attack as a different attack; missed 12% of Data Injection samples as Normal |
| Unseen attack (autoencoder) | Flagged 100% of held-out attacks as anomalous |

| File / Folder | Description |
| :--- | :--- |
| `smart_grid_security_ml_ai_project.ipynb` | Full analysis with outputs |
| `smart_grid_security_dataset.csv` | Dataset (add it here) |
| `REPORT.md` | Detailed write-up |
| `requirements.txt` | Project dependencies |
| `README.md` | Project overview and setup |


Getting started
bash
git clone <your-repo-url>
cd <your-repo>
pip install -r requirements.txt
jupyter notebook smart_grid_security_ml_ai_project.ipynb

Place smart_grid_security_dataset.csv in the repo folder and update the file path in the first code cell:

python  
df = pd.read_csv("smart_grid_security_dataset.csv")  
requirements.txt  
numpy  
pandas  
matplotlib  
seaborn  
scikit-learn  
jupyter  

## Limitations  
- The data appears synthetic and consists of independent snapshots, so there are no multi-step attacks, temporal dynamics, or adversaries adapting to the detector.  
- Near-perfect scores mean this benchmark cannot rank the models; results should not be expected to transfer to real SCADA/PMU data.  

## Future work
- Add noise injection and sensor drift to see which models degrade gracefully.
- Evaluate against an adaptive attacker who perturbs analog signals to mimic normal operation.
- Validate on a real or higher-fidelity power-system attack dataset, and add a sequence model (LSTM / 1D-CNN) if time-series data is available.

## Tech stack
Python, pandas, NumPy, scikit-learn (including MLP classifier and autoencoder), Matplotlib, Seaborn, Jupyter.
