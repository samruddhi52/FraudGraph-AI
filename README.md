# FraudGraph-AI: Graph-Based Financial Fraud Detection System

An AI/ML-powered financial fraud detection system that combines **XGBoost machine learning, graph analytics, and fraud network investigation** to identify suspicious financial transactions and potentially fraudulent account relationships.

## Project Overview

FraudGraph-AI is designed to detect fraudulent financial transactions and investigate suspicious account networks using machine learning and graph-based techniques.

Traditional fraud detection systems primarily analyze individual transactions. This project extends that approach by analyzing relationships between sender and receiver accounts to identify potentially suspicious transaction networks.

The system combines transaction-level prediction with account-level graph features and network analysis, providing an interactive dashboard for exploring fraud patterns.

## Key Features

- **Machine Learning Fraud Detection:** Uses XGBoost to classify transactions as fraudulent or legitimate.
- **Temporal Evaluation:** Evaluates model performance using a time-based train-test approach.
- **Graph Feature Engineering:** Extracts account-level transaction statistics and network connectivity features.
- **Graph-Enhanced Fraud Detection:** Combines transaction features with graph-derived features.
- **Fraud Ring Investigation:** Identifies suspicious connected account groups for further investigation.
- **Network Analysis:** Examines account relationships, connectivity, and centrality.
- **Interactive Dashboard:** Provides visualizations, prediction analysis, and downloadable reports through Streamlit.
- **Model Performance Monitoring:** Displays precision, recall, F1-score, PR-AUC, and ROC-AUC.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | XGBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Graph Analytics | NetworkX |
| Visualization | Plotly, Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Model Storage | JSON |
| Data Storage | CSV |

## Dataset

This project uses the **PaySim synthetic mobile money transaction dataset**.

The dataset contains financial transaction information, including:

- Transaction type
- Transaction amount
- Sender account
- Receiver account
- Sender balance before and after transaction
- Receiver balance before and after transaction
- Fraud indicator

The dataset is used for transaction-level fraud detection and account relationship analysis.

## Project Architecture

The project is organized into the following development phases:

### Phase 1 – Data Preparation
- Load the transaction dataset.
- Inspect the dataset and understand its features.
- Handle missing values and prepare data for analysis.

### Phase 2 – Exploratory Data Analysis
- Analyze transaction distributions.
- Examine fraudulent and legitimate transactions.
- Identify patterns in transaction types and amounts.

### Phase 3 – Data Preprocessing
- Prepare model input features.
- Encode categorical variables.
- Split data using a temporal evaluation approach.

### Phase 4 – Baseline Machine Learning Model
- Train an XGBoost classification model.
- Evaluate fraud detection performance.
- Analyze precision, recall, F1-score, PR-AUC, and ROC-AUC.

### Phase 5 – Graph Feature Engineering
- Represent financial accounts as graph nodes.
- Represent transactions as directed edges.
- Calculate account-level transaction statistics.
- Extract graph connectivity features.

### Phase 6 – Graph-Enhanced XGBoost
- Combine transaction-level and graph-derived features.
- Train an enhanced XGBoost model.
- Evaluate the model using classification metrics.

### Phase 7 – Fraud Ring Detection
- Analyze connected account groups.
- Identify fraud-associated accounts.
- Generate suspicious group and account reports.
- Investigate circular transaction patterns.

### Phase 8 – Streamlit Dashboard
- Build an interactive fraud detection dashboard.
- Display model performance and prediction results.
- Visualize graph analytics and account networks.
- Provide downloadable investigation reports.

### Phase 9 – Dashboard Testing
- Validate dashboard functionality.
- Check report loading and visualizations.
- Test navigation across all dashboard sections.

## Model Performance

The following results were obtained during the project's experimental evaluation.

### Temporal XGBoost Baseline

| Metric | Score |
|---|---:|
| Precision | 51.54% |
| Recall | 97.25% |
| F1-Score | 67.37% |
| PR-AUC | 93.65% |
| ROC-AUC | 99.82% |

### Graph-Enhanced XGBoost

| Metric | Score |
|---|---:|
| Precision | 87.71% |
| Recall | 90.21% |
| F1-Score | 88.94% |
| PR-AUC | 95.12% |
| ROC-AUC | 99.79% |

**Graph-Enhanced Model Confusion Matrix**

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 121,717 | 209 |
| Actual Fraud | 162 | 1,492 |

The graph-enhanced model achieved a higher precision and F1-score in the recorded evaluation, while maintaining strong fraud detection recall.

*Note: These are experimental results on a synthetic dataset. They do not guarantee equivalent performance on real-world financial transactions.*

## Graph Analytics

The graph analysis produced the following network statistics:

| Metric | Result |
|---|---:|
| Total Graph Nodes | 65,305 |
| Total Graph Edges | 58,778 |
| Connected Groups | 6,527 |
| Fraud-Associated Accounts | 13,086 |
| Potential Suspicious Groups | 6,527 |
| Circular Transaction Patterns Detected | 0 |

These statistics describe the analyzed graph and investigation outputs. Suspicious groups and fraud-associated accounts are candidates for investigation, not independently confirmed fraud rings. The circular-pattern analysis was limited to the selected network subset.

## Streamlit Dashboard

The interactive dashboard provides six main sections:

1. **Overview** – Displays project statistics and model performance.
2. **Fraud Predictions** – Explores fraud probabilities and prediction results.
3. **Graph Analytics** – Displays account-level and edge-level graph features.
4. **Fraud Ring Investigation** – Explores suspicious account groups and reports.
5. **Network Analysis** – Visualizes account relationships and network centrality.
6. **Reports** – Previews and downloads generated CSV reports.

### Dashboard Screenshots

Add your actual dashboard screenshots in the `screenshots` folder and update the image paths below.

```markdown
![Dashboard Overview](screenshots/dashboard_overview.png)

![Fraud Predictions](screenshots/fraud_predictions.png)

![Graph Analytics](screenshots/graph_analytics.png)

![Fraud Ring Investigation](screenshots/fraud_ring_investigation.png)

![Network Analysis](screenshots/network_analysis.png)
```

## Project Structure

```text
FraudGraph-AI/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── train_graph_features.csv
│       ├── test_graph_features.csv
│       ├── account_graph_features.csv
│       └── edge_graph_features.csv
│
├── notebooks/
│   ├── 05_graph_feature_engineering.ipynb
│   ├── 06_graph_enhanced_xgboost.ipynb
│   └── 07_fraud_ring_detection.ipynb
│
├── models/
│   └── graph_enhanced_xgboost.json
│
├── reports/
│   ├── graph_enhanced_metrics.json
│   ├── graph_enhanced_predictions.csv
│   ├── graph_enhanced_feature_importance.csv
│   ├── fraud_ring_account_report.csv
│   ├── fraud_ring_component_report.csv
│   ├── suspicious_fraud_groups.csv
│   ├── circular_transaction_patterns.csv
│   └── account_network_centrality.csv
│
├── screenshots/
│
├── app.py
├── requirements.txt
└── README.md
```

*The structure above highlights the main project artifacts. Include your other notebooks and files in the repository as applicable.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/FraudGraph-AI.git
```

```bash
cd FraudGraph-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

If you do not have a requirements file yet, create one containing the packages used by the project, such as:

```text
streamlit
pandas
numpy
plotly
networkx
scikit-learn
xgboost
```

### 5. Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser, typically at:

```text
http://localhost:8501
```

**Important:** Make sure the required processed datasets, trained model, and report files are available in their expected folders before running the dashboard.

## Generated Reports

The project generates several reports for fraud investigation:

| Report | Description |
|---|---|
| `graph_enhanced_metrics.json` | Graph-enhanced model evaluation metrics |
| `graph_enhanced_predictions.csv` | Actual labels, predicted labels, and fraud probabilities |
| `graph_enhanced_feature_importance.csv` | Feature importance results |
| `fraud_ring_account_report.csv` | Account-level fraud investigation results |
| `fraud_ring_component_report.csv` | Connected component analysis |
| `suspicious_fraud_groups.csv` | Potential suspicious account groups |
| `circular_transaction_patterns.csv` | Detected circular transaction patterns |
| `account_network_centrality.csv` | Network centrality analysis |

## Limitations

- PaySim is a synthetic dataset and may not represent every real-world fraud scenario.
- Graph features and account relationships depend on the transactions included in the analyzed data.
- Some graph investigation outputs use historical fraud labels and are intended for retrospective analysis, not direct real-time prediction.
- The circular transaction analysis covers a selected network subset and cannot establish that no cycles exist in the entire network.
- Model performance may change when applied to new datasets or real financial environments.

## Future Improvements

- Implement time-aware graph feature generation to prevent future transaction information from influencing earlier predictions.
- Explore Graph Neural Networks (GNNs) for advanced account relationship modeling.
- Develop real-time transaction monitoring.
- Add explainable AI using SHAP.
- Improve fraud ring detection with additional graph algorithms.
- Add model monitoring and automated retraining.
- Deploy the dashboard to a cloud platform.

## Author

**Samruddhi Ghodekar**

Artificial Intelligence and Data Science Student

Interested in Artificial Intelligence, Machine Learning, and Data Science.

---

⭐ If you find this project interesting, feel free to explore the repository and its implementation.