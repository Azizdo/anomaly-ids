# Collaborative and Privacy-Aware Anomaly-Based IDS using Isolation Forest

## Overview

This repository implements a machine learning-based network intrusion detection system (IDS) using Isolation Forest for anomaly-based attack detection. Unlike supervised classifiers, this system trains exclusively on benign traffic and detects attacks as deviations from learned normal behavior — enabling detection of unknown and zero-day threats.

**Course:** INF6422E - Advanced Concepts in Computer Security  
**Institution:** École Polytechnique de Montréal  
**Academic Term:** Winter 2026

## Authors

- Mehdi Ougadi
- Aziz Doghri


## Project Description

This laboratory work studies trustworthy and privacy-aware intrusion detection in collaborative environments. The system explores three increasingly complex deployment scenarios: a single centralized detector, a distributed three-node collaborative system with majority voting fusion, and a privacy-constrained variant that limits the features shared between nodes.

### Key Objectives

1. Implement anomaly-based IDS using benign-only training with Isolation Forest
2. Evaluate centralized detection performance using security-focused metrics (FPR, FNR, Recall)
3. Simulate a distributed IDS with three independent sensor nodes
4. Apply majority voting fusion to combine multi-node decisions
5. Quantify the privacy–detection trade-off under reduced feature sharing

## Dataset

The project uses the **CICIDS2017** network intrusion detection dataset.

**Dataset Configuration:**

- **Training data (Monday):** 502,650 benign network flows — used to learn normal behavior
- **Test data (Tuesday):** 421,626 flows containing both benign traffic and attacks
  - Benign flows: 412,476
  - SSH brute-force attacks: 5,897
  - FTP brute-force attacks: 7,938
  - Total attacks: 9,150
- **Features:** 78 network flow statistics per sample (packet sizes, inter-arrival times, flow rates, flags, etc.)

**Dataset Source:** [CICIDS2017 - University of New Brunswick](https://www.unb.ca/cic/datasets/ids-2017.html)

## Project Structure

```
lab3-anomaly-ids/
│
├── data/
│   ├── Monday-WorkingHours.pcap_ISCX.csv     # Training data (benign only)
│   └── Tuesday-WorkingHours.pcap_ISCX.csv    # Test data (benign + attacks)
│
├── src/
│   ├── data_preprocessing.py        # Data loading, cleaning, normalization
│   ├── isolation_forest_model.py    # Section 1: Centralized anomaly IDS
│   ├── collaborative_ids.py         # Section 2: 3-node collaborative system
│   └── privacy_aware_ids.py         # Section 3: Feature restriction analysis
│
├── results/
│   ├── section1_results.txt         # Centralized IDS metrics and analysis
│   ├── section2_results.txt         # Node-by-node and collaborative results
│   └── section3_results.txt         # Privacy mode trade-off comparison
│
├── main.py                          # Entry point — orchestrates all sections
├── requirements.txt                 # Python dependencies
└── README.md                        # Project documentation
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:

```bash
git clone https://github.com/your-username/lab3-anomaly-ids.git
cd lab3-anomaly-ids
```

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Place the CICIDS2017 CSV files in the `data/` directory:
   - `Monday-WorkingHours.pcap_ISCX.csv`
   - `Tuesday-WorkingHours.pcap_ISCX.csv`

## Usage

### Running the Complete Pipeline

```bash
python main.py
```

This will:

1. Load and clean Monday (benign) and Tuesday (mixed) data
2. Normalize all features with StandardScaler
3. Tune the contamination parameter via benign validation split
4. Train and evaluate the centralized Isolation Forest IDS (Section 1)
5. Split benign data into 3 nodes, train independently, apply majority voting (Section 2)
6. Compare full vs. reduced feature sets for privacy analysis (Section 3)
7. Save detailed results to the `results/` directory

**Runtime:** ~120 seconds

### Running Individual Modules

```python
from src.data_preprocessing import load_lab3_data, prepare_lab3_splits, split_data_into_nodes
from src.isolation_forest_model import train_and_evaluate_isolation_forest
from src.collaborative_ids import train_and_evaluate_collaborative_ids
from src.privacy_aware_ids import evaluate_privacy_detection_tradeoff

# Load and prepare data
monday, tuesday = load_lab3_data()
X_benign, X_test, y_benign, y_test, feature_names, _, scaler = prepare_lab3_splits(monday, tuesday)

# Section 1: Centralized IDS
centralized_ids, metrics = train_and_evaluate_isolation_forest(X_benign, X_test, y_test, contamination=0.3)

# Section 2: Collaborative IDS (3 nodes, majority voting)
X_splits = split_data_into_nodes(X_benign, n_nodes=3)
collab_ids, node_results, collab_metrics = train_and_evaluate_collaborative_ids(
    X_splits, X_test, y_test, fusion_method='majority_voting', contamination=0.3
)

# Section 3: Privacy trade-off analysis
privacy_results, ids_a, ids_b = evaluate_privacy_detection_tradeoff(
    X_splits, X_test, y_test, feature_names=feature_names,
    fusion_method='majority_voting', k_features=15, contamination=0.3
)
```

## Implementation Details

### Algorithm: Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm that isolates samples by randomly partitioning the feature space. Anomalous samples (attacks) are isolated in fewer splits than normal ones, producing lower anomaly scores.

**Output mapping:**
- `+1` (normal) → benign (label = 1)
- `-1` (anomaly) → attack (label = 0)

**Key parameter — `contamination`:**
- Controls the decision threshold by setting the expected proportion of anomalies
- Selected via validation loop on a held-out benign split (10% of Monday data)
- Values tested: `[0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]`
- Final value: **0.30** — balances strong attack recall with acceptable false positive rate

### Data Preprocessing

- Drop NaN, duplicate, and infinite-value rows
- Binary label encoding: `BENIGN = 1`, all attacks `= 0`
- Feature normalization with `StandardScaler` (fit on training data only, applied to test)

### Section 1: Centralized IDS

Single Isolation Forest model trained on all 502,650 benign Monday flows, evaluated on the full Tuesday test set.

### Section 2: Collaborative IDS

Monday benign data is split into 3 equal non-overlapping subsets (167,550 samples each). One Isolation Forest model is trained per node. Decisions are fused via **majority voting**: a sample is flagged as an attack only if at least 2 of 3 nodes agree.

### Section 3: Privacy-Aware IDS

Two modes compared:
- **Mode A (Full):** All 78 features shared — reference scenario
- **Mode B (Reduced):** Top-15 features by variance — privacy-constrained scenario

Selected features for Mode B: `Bwd Packet Length Min/Mean`, `Flow IAT Mean/Std/Max`, `Fwd IAT Max`, `Bwd IAT Std/Min`, `Fwd Header Length`, `Bwd Packets/s`, `Packet Length Mean`, `ECE Flag Count`, `Avg Bwd Segment Size`, `Active Mean/Max`

## Results Summary

### Section 1: Centralized IDS

| Metric | Value |
|--------|-------|
| Attack Detection Rate (Recall) | **75.42%** |
| False Positive Rate (FPR) | 28.69% |
| False Negative Rate (FNR) | 24.58% |
| Precision | 5.51% |
| F1-Score | 0.1027 |
| Attacks detected | 6,901 / 9,150 |

### Section 2: Collaborative IDS — Node Comparison

| System | Recall | FPR | F1-Score |
|--------|--------|-----|----------|
| Centralized | 75.42% | 28.69% | 0.1027 |
| Node A | 32.19% | 22.49% | 0.0562 |
| Node B | 32.20% | 24.37% | 0.0523 |
| Node C | **97.83%** | 60.10% | 0.0673 |
| Collaborative (Majority Vote) | 32.20% | 24.64% | 0.0518 |

**Key finding:** Majority voting suppressed Node C's strong detection (97.83% recall) because Nodes A and B consistently outvoted it. This demonstrates a critical limitation of majority voting when nodes have unequal detection capabilities — the strongest sensor gets overruled by two weaker ones.

### Section 3: Privacy–Detection Trade-off

| Metric | Mode A (78 features) | Mode B (15 features) | Degradation |
|--------|----------------------|----------------------|-------------|
| Recall | 32.20% | 0.81% | −31.39 pp (−97.5% relative) |
| FPR | 24.64% | 26.95% | +2.30 pp |
| F1-Score | 0.0518 | 0.0012 | −0.0506 |

**Key finding:** Variance-based feature selection caused near-total detection failure. High-variance features capture statistical volatility in benign traffic — not attack discriminability. This reveals that unsupervised feature selection methods are insufficient for privacy-aware IDS; domain knowledge or supervised importance scores are required.

## Key Findings

- **Anomaly detection works without attack labels:** The centralized model achieves 75.42% recall trained entirely on benign data, with no attack examples seen during training
- **Majority voting can backfire:** When node capabilities are heterogeneous, consensus fusion suppresses the best-performing sensor rather than leveraging it
- **Variance ≠ discriminative power:** Features with high statistical variance in benign traffic do not necessarily separate attacks from normal behavior — a fundamental limitation of unsupervised feature selection for security applications
- **Privacy has a steep cost:** Reducing from 78 to 15 features cut detection capability by 97.5% in this configuration

## Metrics Explained

| Metric | Definition | Why It Matters |
|--------|-----------|----------------|
| **Recall** | % of real attacks detected | Most critical — missed attacks bypass the IDS entirely |
| **FNR** | % of attacks missed | Directly measures security exposure |
| **FPR** | % of benign flows falsely flagged | Operational burden — too high causes alert fatigue |
| **Precision** | % of flagged items that are real attacks | Low on imbalanced data (97.8% benign) — expected |
| **F1-Score** | Harmonic mean of precision and recall | Summary metric accounting for class imbalance |

> **Note on low precision (5.51%):** This is expected and correct for anomaly detection on heavily imbalanced data. The system prioritizes catching attacks (high recall) over minimizing false alarms (high precision). In production, secondary filtering rules would reduce false alarm volume.

## Reproducibility

All stochastic operations use fixed random seeds:

- Isolation Forest: `random_state=42`
- Data splits: `np.array_split` (deterministic given fixed input order)

## Logging

All modules produce structured logs:

- `isolation_forest.log` — centralized model training and evaluation
- `collaborative_ids.log` — node training and fusion decisions
- `privacy_aware_ids.log` — feature selection and mode comparison

## Dependencies

- `scikit-learn` — Isolation Forest, metrics, preprocessing
- `pandas` — dataset loading and manipulation
- `numpy` — numerical operations and array handling

See `requirements.txt` for specific versions.

## Limitations

1. **Single-network training:** Model is calibrated to Monday's traffic patterns; different networks require retraining
2. **Static threshold:** Contamination parameter is fixed after tuning — does not adapt to network drift over time
3. **No attack classification:** Anomaly detection flags deviations but cannot identify attack type
4. **Variance-based feature selection:** Shown to be insufficient for privacy-constrained IDS; supervised alternatives needed
5. **Majority voting assumes homogeneous nodes:** Performs poorly when node capabilities differ significantly

## Future Improvements

1. **Weighted voting fusion** — assign higher weight to nodes with historically better detection rates
2. **Supervised feature selection** — use permutation importance or information gain from labeled data to select privacy-safe but attack-discriminative features
3. **Online learning** — retrain periodically as normal network behavior evolves
4. **OR-fusion strategy** — flag as attack if any node detects it, improving recall at the cost of FPR
5. **Anomaly score calibration** — use held-out benign validation data to set thresholds (mean − 2×std) rather than fixed contamination values

## References

1. Ripan, R. C., Islam, M. M., Alqahtani, H., & Sarker, I. H. (2022). Effectively predicting cyber-attacks through isolation forest learning-based outlier detection. *Security and Privacy*, 5(3), e212. https://doi.org/10.1002/spy2.212

2. AbuAlghanam, O., Alazzam, H., Alhenawi, E. A., Qatawneh, M., & Adwan, O. (2023). Fusion-based anomaly detection system using modified isolation forest for internet of things. *Journal of Ambient Intelligence and Humanized Computing*, 14(1), 131–145. https://doi.org/10.1007/s12652-022-04393-9

3. Lifandali, O., Abghour, N., & Chiba, Z. (2023). Feature selection using a combination of ant colony optimization and random forest algorithms applied to isolation forest based intrusion detection system. *Procedia Computer Science*, 220, 796–805. https://doi.org/10.1016/j.procs.2023.03.106

4. scikit-learn: Isolation Forest — https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html

## License

This project is for academic purposes as part of the INF6422E course at École Polytechnique de Montréal.

## Acknowledgments

- Professor Tanzeel Sultan Rana for course instruction and guidance
- University of New Brunswick Canadian Institute for Cybersecurity for the CICIDS2017 dataset
- École Polytechnique de Montréal

---

*Last Updated: February 27, 2026*
