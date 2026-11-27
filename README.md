# Intelligent Asset Health Monitoring & Predictive Maintenance using Deep Learning

**Sensor Data → Deep Learning → Remaining Useful Life (RUL) → Maintenance Insights**

An end-to-end predictive maintenance system that estimates the remaining useful life of turbofan engines using sensor data from NASA's C-MAPSS dataset.

The project compares a classical Machine Learning baseline (Random Forest) with LSTM, GRU, and 1D-CNN deep learning models on unseen engines. It also includes an interactive Streamlit dashboard for RUL prediction, sensor monitoring, and maintenance-risk assessment.

![Dashboard Screenshot](assets/dashboard.png)

## Architecture

```mermaid
flowchart LR
    A[NASA C-MAPSS Sensor Data] --> B[Preprocessing and Scaling]
    B --> C[RUL Target Generation]
    C --> D[Sliding Window Generation]
    D --> E1[Random Forest]
    D --> E2[LSTM]
    D --> E3[GRU]
    D --> E4[1D-CNN]
    E1 & E2 & E3 & E4 --> F[Model Evaluation]
    F --> G[Streamlit Dashboard]
```

## Dataset

**NASA C-MAPSS Turbofan Engine Degradation Dataset**

Dataset source: [Kaggle – NASA Turbofan Engine Degradation Simulation](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation/data)

The dataset contains simulated run-to-failure sensor data from turbofan engines. Each engine has three operating settings and 21 sensor measurements recorded over multiple operational cycles.

- Training engines are run until failure.
- Test engines are stopped before failure.
- True Remaining Useful Life (RUL) values are provided for the test engines.

This project uses the **FD001 subset**:

- 100 training engines
- 100 test engines
- 1 operating condition
- 1 fault mode
- 21 sensor measurements per cycle

## Methodology

1. **Exploratory Data Analysis:** Analyzed engine lifetimes, sensor trends, and relationships between sensor measurements and RUL.

2. **Sensor Selection:** Removed 7 near-constant sensors based on within-operating-condition standard deviation, retaining 14 useful sensors.

3. **RUL Target Generation:** Calculated RUL as the difference between the engine's last operating cycle and the current cycle. Applied a cap of 125 cycles using a piecewise-linear RUL target.

4. **Data Splitting:** Split training engines into 80% training and 20% validation sets, ensuring engine-wise separation to prevent data leakage. The scaler was fitted using training data only.

5. **Sliding Window Generation:** Generated sequences of 30 consecutive cycles with 14 sensor features. Each sequence uses the RUL of its final cycle as the prediction target.

6. **Model Development:** Implemented and compared:
   - Random Forest (Machine Learning baseline)
   - LSTM
   - GRU
   - 1D-CNN

7. **Model Evaluation:** Evaluated predictions on 100 unseen test engines using RMSE, MAE, R², and the asymmetric NASA scoring function.

## Model Performance

**FD001 – Evaluation on 100 unseen test engines**

| Model | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ | NASA Score ↓ | Validation RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| Random Forest | **12.28** | **9.03** | **0.906** | **234** | 12.08 |
| LSTM | 14.21 | 10.96 | 0.874 | 286 | 14.02 |
| GRU | 13.42 | 9.92 | 0.888 | 293 | 12.13 |
| 1D-CNN | 13.54 | 9.81 | 0.886 | 298 | **11.91** |

*RUL values are capped at 125 cycles for training and evaluation. Validation results are calculated using 20 held-out training engines.*

### Key Observations

- Random Forest achieved the best test performance, demonstrating that feature-engineered traditional ML models can be strong baselines for predictive maintenance.
- 1D-CNN achieved the best validation RMSE and is therefore selected as the default dashboard model.
- Deep learning models captured temporal patterns in sensor sequences, although they did not outperform Random Forest on the unseen test engines.
- The NASA scoring function penalizes late RUL predictions more heavily because overestimating remaining useful life can lead to delayed maintenance.

## Interactive Streamlit Dashboard

The project includes an interactive dashboard for monitoring engine health and exploring model predictions.

### Dashboard Features

- **RUL Prediction:** Displays predicted remaining operating cycles for the selected engine.
- **Model Selection:** Switch between 1D-CNN and Random Forest.
- **Maintenance Risk Assessment:** Categorizes engines into High, Medium, and Low risk based on adjustable RUL thresholds.
- **Sensor Trends:** Visualizes selected sensor measurements over engine operating cycles, with raw and scaled values.
- **Historical Replay:** Explore sensor readings as additional operating cycles are observed.
- **RUL Over Time:** Visualizes how predicted RUL changes as more engine history becomes available, alongside true RUL.
- **Fleet Overview:** Ranks all 100 test engines by maintenance urgency and displays their risk distribution.

**Maintenance-risk thresholds:**
- High Risk: Predicted RUL below 30 cycles.
- Medium Risk: Predicted RUL below 70 cycles.
- Low Risk: Predicted RUL at or above 70 cycles.

*These thresholds are configurable planning assumptions, not predefined values from the NASA dataset.*

## Repository Structure

```text
PredictiveMaintenance/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── CMAPSS_RUL_Prediction.ipynb
│
├── data/
│   ├── test_FD001.csv
│   └── RUL_FD001.csv
│
├── models/
│   └── Trained model and preprocessing artifacts
│
└── assets/
    └── dashboard.png
```

The notebook uses the original training and test datasets for preprocessing and model development. The dashboard uses the processed test CSV files and trained model artifacts.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Abhigyan1132/AI-Predictive-Maintenance-CMAPSS.git
cd PredictiveMaintenance
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

### 5. Retrain the models (Optional)

Open `notebooks/CMAPSS_RUL_Prediction.ipynb` in Jupyter Notebook or VS Code and execute the cells to reproduce the preprocessing, training, and evaluation pipeline.

Ensure the required original NASA C-MAPSS dataset files are available in the expected data directory before running the notebook.

## Limitations and Future Improvements

- The reported model benchmarks are based on FD001 only.
- Deep learning models were trained using a single training run; multiple random seeds and model ensembling could improve result stability.
- Maintenance-risk thresholds are fixed rules and would need calibration using actual maintenance costs and operational requirements.
- Predictions for the first 30 operating cycles use padded input sequences and may be less reliable.
- Further evaluation on FD002–FD004 would help assess model performance across different operating conditions and fault modes.
- Real-world deployment would require validation using actual equipment sensor data.

## Technology Stack

- **Programming:** Python
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn
- **Deep Learning:** TensorFlow / Keras
- **Dashboard:** Streamlit

---

**Project Focus:** Deep Learning · Time Series Forecasting · Predictive Maintenance · Remaining Useful Life Estimation · Industrial AI
