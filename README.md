
# Movement Trajectory Modeling and State-Space Representation from Time-Series Sensor Data

This project presents a full pipeline for processing time-series behavioral sensor data, transforming them into daily language-like sequences, performing unsupervised representation learning using LLM-style encoders, modeling state transitions via graph-based algorithms (e.g., PageRank), and using the derived **state-space representations** as features for downstream clinical prediction tasks.

## 🌟 Project Highlights

- 🕒 Handles high-resolution **time-series location and sleep data**
- 🔀 Converts behavior sequences into **daily text-like strings**
- 🧠 Unsupervised fine-tuning of encoder models (e.g., sentence-transformers) on patient behavior data
- 📉 Projects high-dimensional features into discrete state clusters using **TSNE + KMeans**
- 🔁 Models state transitions with **PageRank-style entropy analysis**
- 📊 Combines derived **state vectors** with baseline features and clinical variables for regression-based outcome prediction (MMSE, ADAS-Cog)

---

## 📂 Repository Structure

```
.
├── data_processing.py               # Data loading and preprocessing functions
├── encoder_model_pretrain.ipynb    # LLM-style unsupervised encoder fine-tuning on daily behavior sequences
├── page_rank_model_regressor_timeperiod_final.py # Main analysis: clustering, PageRank, state modeling, regression
└── README.md
```

---

## 🏁 Step-by-Step Pipeline

### 1. ⏱️ Time-Series Data Preprocessing

Implemented in `data_processing.py`:
- Loads raw `.parquet` sensor data (location, sleep).
- Merges sleep and activity streams into a unified format.
- Maps fine-grained location labels to coarse semantic zones.
- Aggregates data at configurable time intervals (e.g., every 20 mins).
- Converts sequences into **daily movement strings** (`process_day_str_from_locations`).

> Example:
```
"Wake, Kitchen, Lounge, Sleep, Sleep, Bedroom, Bathroom, Wake, Lounge, ... "
```

### 2. 🧠 Sentence Encoder Training

Implemented in `encoder_model_pretrain.ipynb`:
- Treats each daily string as a sentence.
- Fine-tunes a sentence embedding model (e.g., `sentence-transformers`, BGE) in an unsupervised way.
- Embeds each day into a vector in high-dimensional space.

---

### 3. 🧩 State-Space Modeling

Implemented in `page_rank_model_regressor_timeperiod_final.py`:

- Reduces embeddings using **TSNE** to preserve local structure.
- Clusters vectors into discrete states using **KMeans**.
- For each patient:
  - Computes a **state transition matrix**.
  - Applies **PageRank** to derive stationary probabilities over latent states.
- Constructs a 5D **state vector** per patient.

---

### 4. 📊 Downstream Prediction

- Combines derived `state1 ~ state5` features with:
  - **Demographics** (e.g., age, diagnosis, gender)
  - **Clinical variables** (MMSE, ADAS-Cog, HADS scores)
  - **Baseline location stats** (mean/var of time in each room)
- Trains regression models to predict cognitive score changes (MMSE/ADAS-Cog difference).
- Models:
  - LightGBM
  - XGBoost
  - SVM (MultiOutputRegressor)
- Uses **Leave-One-Out Cross Validation + Bootstrap CI** to evaluate robustness.

---

## 📈 Example Output

- State-based representations improve regression performance over pure demographics or raw location features.
- Tables include:
  - MAE/RMSE with 95% confidence intervals
  - Stratified by “Live Alone” status

---

## 🧪 Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- sentence-transformers (for embedding)
- matplotlib, seaborn (for plotting)
- torch (for fine-tuning encoders)

---

## 🚀 Getting Started

```bash
# 1. Clone repo
git clone https://github.com/yourname/trajectory-state-encoder.git
cd trajectory-state-encoder

# 2. Set your data paths in args.py (or pass via CLI)

# 3. Preprocess raw .parquet files
python data_processing.py

# 4. Run the main modeling pipeline
python page_rank_model_regressor_timeperiod_final.py
```

---


