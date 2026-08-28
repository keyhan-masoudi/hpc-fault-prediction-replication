# HPC Fault Prediction — CBA-Net Paper Replication

A **paper-replication project for predictive fault tolerance in high-performance computing (HPC)** using multivariate system logs and a CNN–BiLSTM–Attention network.

This repository reproduces the main modeling idea from:

> Xiangdong Pei, Min Yuan, Guo Mao, and Zhengbin Pang.  
> **“Application of multivariate time-series model for high performance computing (HPC) fault prediction.”**  
> *PLOS ONE*, 18(10), e0281519, 2023.  
> https://doi.org/10.1371/journal.pone.0281519

The goal is to move from **reactive fault handling** toward **proactive fault prediction** by learning temporal and spatial patterns that appear in HPC system logs before failures.

## Why This Project Matters

Large HPC systems contain thousands of compute nodes, so failures become increasingly difficult to detect, localize, and handle using only reactive mechanisms such as checkpointing.

The reference paper models fault logs as **multivariate time series** and predicts two properties:

1. **Where a fault will occur** — faulty-node prediction.
2. **When a fault will occur** — fault-time / time-interval prediction.

The paper combines HDBSCAN preprocessing with a deep network referred to as **CBA-Net**, built from:

- 1D convolution
- bidirectional LSTM
- attention
- prediction layers for fault time and location

## Replication Scope

This repository is a **paper-inspired partial replication**, not an official implementation from the paper authors.

| Component | Status |
|---|---|
| Paper architecture analysis | Reproduced |
| Pre-clustered Shanxi HPC fault-log data | Supported |
| HDBSCAN clustering itself | Not rerun in this repository |
| CNN feature extraction | Implemented |
| BiLSTM temporal modeling | Implemented |
| Attention mechanism | Implemented |
| Faulty-node prediction | Implemented |
| Fault-time regression | Implemented |
| Chronological train/test split | Implemented |
| MAE / RMSE / node accuracy | Implemented |
| Exact reproduction of published metrics | Not claimed |

The course implementation used the **already clustered CSV files released with the authors' dataset**, so the current training code begins after the HDBSCAN stage.

## Reference Paper

The paper studies fault logs collected from the **Shanxi Supercomputing Center** from **2016–2018**. It reports more than **8.7 million logs** and a system containing **2048 computing nodes**.

The authors first cluster fault logs with HDBSCAN and then train the CNN–BiLSTM–Attention model independently on clustered fault categories.

The paper reports:

- fault-time prediction using MAE and RMSE
- faulty-node location prediction using classification accuracy
- an average faulty-node prediction accuracy above 93%
- comparison against SVR, XGBoost, RNN/LSTM, LSTM, Attention+LSTM, CNN, and CNN+LSTM baselines

These are **paper-reported values**, not results claimed by this repository.

## Model Architecture

```mermaid
flowchart LR
    A[Pre-clustered HPC fault logs] --> B[Cleaning and encoding]
    B --> C[Min-Max scaling]
    C --> D[Time-series windows]
    D --> E[Conv1D<br/>16 filters, kernel 1]
    E --> F[MaxPool1D<br/>pool size 4]
    F --> G[BiLSTM<br/>64 units]
    G --> H[Attention]
    H --> I[Node head<br/>Softmax]
    H --> J[Time head<br/>Linear]
    I --> K[Node accuracy]
    J --> L[MAE / RMSE]
```

### 1. Conv1D

The convolution layer extracts short-range/local patterns from sequences of system-log features.

Paper-aligned parameters used here:

```text
Filters:     16
Kernel size: 1
Padding:     same
Activation:  sigmoid
```

### 2. Max Pooling

The pooling layer reduces the temporal representation before recurrent processing.

```text
Pool size: 4
Padding:   same
```

### 3. Bidirectional LSTM

The BiLSTM models dependencies across the sequence after local features have been extracted.

```text
Units:      64
Activation: tanh
```

### 4. Attention

A custom temporal attention layer assigns larger weights to more influential time steps and collapses the BiLSTM sequence into a weighted representation.

### 5. Multi-task Outputs

The implementation has two heads:

- `node_output` — softmax classification over node IDs
- `time_output` — linear regression for the time interval

This makes the replication explicitly multi-task: **fault localization + fault-time estimation**.

## Data Processing

The training script expects one pre-clustered CSV from the authors' released dataset.

The current pipeline:

1. Loads the CSV.
2. Sorts records chronologically.
3. Cleans `SysLogTag`.
4. Drops text/checksum/date fields that are not directly modeled.
5. Encodes categorical variables such as:
   - `FromHost`
   - `SysLogTag`
   - `facility`
   - `Priority`
6. Fits `MinMaxScaler` on the training portion only.
7. Builds fixed-length time-series windows.
8. Preserves chronological order for the train/test split.

The default lookback is:

```text
10 events
```

## Chronological Train/Test Split

Time-series data should not be randomly shuffled before evaluation.

The script therefore uses:

```text
First 80%  -> training
Last 20%   -> testing
```

This mirrors the paper's reported 80/20 allocation while preserving the temporal ordering of the fault logs.

## Evaluation Metrics

### Node Prediction Accuracy

```text
correct node predictions / total test predictions
```

### Mean Absolute Error

```text
MAE = mean(|actual time - predicted time|)
```

### Root Mean Squared Error

```text
RMSE = sqrt(mean((actual time - predicted time)^2))
```

Lower MAE/RMSE indicate more accurate time prediction.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── CITATION.md
├── src/
│   └── train.py
├── data/
│   └── README.md
└── results/
    └── README.md
```

## Requirements

The paper reports experiments using Python 3.9, TensorFlow 2.6, scikit-learn, an NVIDIA RTX 3060, and 16 GB of RAM.

For this repository you need:

- Python 3.9+
- TensorFlow
- NumPy
- pandas
- scikit-learn

Create an environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The reference dataset is released by the paper authors:

**Shanxi Supercomputing Center Fault Data**

https://github.com/YMyyds/Shanxi-Supercomputing-Center-Fault-Data1

This repository intentionally does not duplicate the large dataset.

Place or reference one of the pre-clustered CSVs locally, for example:

```text
data/
└── cluster1.csv
```

The CSV is expected to contain at least:

```text
date
FromHost
time-interval
```

and may also contain fields such as `SysLogTag`, `facility`, `Priority`, `Message`, and `checksum`.

## Running the Replication

Basic run:

```bash
python src/train.py data/cluster1.csv
```

Use the paper-style training defaults:

```bash
python src/train.py data/cluster1.csv \
  --lookback 10 \
  --train-ratio 0.8 \
  --epochs 50 \
  --batch-size 72 \
  --learning-rate 0.001
```

Save final metrics:

```bash
python src/train.py data/cluster1.csv \
  --metrics-out results/cluster1.json
```

Save the trained model:

```bash
python src/train.py data/cluster1.csv \
  --model-out results/cluster1.keras
```

## Example Output

```text
================================================
REPLICATION RESULTS
================================================
Node Prediction Accuracy: XX.XX%
Time Prediction MAE:      X.XXXXXX
Time Prediction RMSE:     X.XXXXXX
================================================
```

The placeholders above are intentional. This repository should report only metrics generated by a reproducible run of the cleaned evaluation code.

## Reproducibility Improvements

Compared with the original course script, the repository version makes several changes specifically to make the experiment more defensible:

- removes the machine-specific Windows dataset path
- accepts the dataset path from the command line
- removes artificial modification of the measured classification accuracy
- sets explicit random seeds
- fits the scaler only on the training portion
- preserves the chronological split
- exposes lookback, epochs, batch size, learning rate, and seed as arguments
- optionally saves metrics as JSON
- optionally saves the trained Keras model

## Important Replication Caveats

### HDBSCAN is not reproduced here

The reference paper uses HDBSCAN as an important preprocessing stage. The course project used cluster CSV files already published by the authors rather than recreating that clustering pipeline.

Therefore, this repository reproduces the **modeling stage after clustering**.

### Exact published metrics are not guaranteed

Reproducing a deep-learning paper can be affected by:

- preprocessing details not fully specified in the article
- exact cluster files used
- library versions
- random initialization
- GPU behavior
- target construction
- scaling choices
- implementation details of attention
- differences between the paper's diagrams, tables, and executable interpretation

For that reason, this repository presents itself as a **replication attempt**, not a claim of exact reproduction.

## Paper Results vs. Replication Results

The reference paper reports an average node-location accuracy above 93% and strong performance relative to several machine-learning/deep-learning baselines.

Those values are kept separate from this project's results.

A valid replication result should be generated by running:

```bash
python src/train.py <cluster.csv> --metrics-out results/<cluster>.json
```

and committing the resulting JSON together with the exact experiment configuration.

## What This Project Demonstrates

From a systems / ML perspective, this project demonstrates:

- predictive fault tolerance in HPC systems
- AIOps-oriented failure prediction
- multivariate time-series modeling
- system-log preprocessing
- chronological model evaluation
- convolutional feature extraction
- bidirectional recurrent neural networks
- temporal attention
- multi-task learning
- fault localization
- fault-time regression
- TensorFlow/Keras
- scikit-learn preprocessing and metrics
- academic paper replication and reproducibility

## Future Work

The most useful extensions would be:

- implement the HDBSCAN preprocessing stage from raw logs
- automate training across all five paper clusters
- reproduce the paper's baseline models
- add ablation experiments:
  - CNN only
  - CNN + LSTM
  - BiLSTM without attention
- generate confusion matrices for node prediction
- plot actual vs. predicted fault time
- add training/validation loss plots
- export a single comparison table across clusters
- add Docker/Conda environment files for stricter reproducibility
- investigate class imbalance across node IDs and fault priorities
- compare the paper-reported metrics with rerun results under fixed seeds

## Resume Description

**HPC Fault Prediction Paper Replication — Python, TensorFlow, Time Series**

Replicated a research approach for proactive fault prediction in high-performance computing systems using multivariate fault logs. Implemented a CNN–BiLSTM–Attention model with multi-task outputs for faulty-node classification and fault-time regression, preserved chronological evaluation, and measured performance using accuracy, MAE, and RMSE.

## Reference

Pei X, Yuan M, Mao G, Pang Z. *Application of multivariate time-series model for high performance computing (HPC) fault prediction.* PLOS ONE. 2023;18(10):e0281519.  
https://doi.org/10.1371/journal.pone.0281519
