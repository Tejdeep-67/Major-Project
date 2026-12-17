# Evaluating Data Quality Remediation for Machine Learning on Tabular Data

## Project Overview

This platform is a comprehensive, research-oriented full-stack web application designed to systematically evaluate how tabular data quality defects affect machine learning performance, and how effective targeted remediation strategies are at recovering that performance.

It supports **two complementary workflows**:

1. **Controlled Benchmark Mode (Paper Methodology — Clean → Corrupted → Remediated)**:
   - **Profile Data**: Upload tabular CSV datasets and automatically inspect schemas, missingness, duplicates, IQR outliers, and class balance.
   - **Inject Controlled Corruption**: Synthetically inject **Missing Values**, **Numerical Outliers**, **Duplicate Records**, **Mislabeled Data (Label Noise)**, or **Class Imbalance** across **Low (10%)**, **Medium (30%)**, and **High (50%)** severity tiers (or custom continuous rates).
   - **Apply Remediation**: Run targeted strategies across each defect:
     - *Missing Values*: Mean, Median, KNN Imputation
     - *Outliers*: IQR Clipping, Z-Score Capping, Isolation Forest Filtering
     - *Duplicate Records*: Exact Deduplication, Feature Consensus Deduplication
     - *Mislabeled Data*: Confident Noise Filtering, KNN Consensus Relabeling
     - *Class Imbalance*: Random Oversampling, Random Undersampling, SMOTE
   - **Evaluate Five Classifiers**: Train and evaluate **Logistic Regression**, **Decision Tree**, **Random Forest**, **Support Vector Machine (SVM)**, and **XGBoost** using a leakage-free 80:20 stratified pipeline.
   - **Statistical & XAI Analysis**: Perform paired **McNemar's statistical significance tests ($\alpha = 0.05$)** (including pairwise Strategy 1 vs. Strategy 2 tests) and **3-stream SHAP feature-importance explanations** (`Baseline` → `Corrupted` → `Remediated`).

2. **Direct Remediation Mode (Already-Corrupted Real-World Datasets)**:
   - Upload an already-corrupted dataset without injecting synthetic errors.
   - Apply **Auto-Remediate** (sequential deduplication, KNN/median imputation, IQR clipping, and imbalance handling) or any targeted remediation strategy.
   - Compare **Raw (As-Uploaded) → Remediated** performance, inspect McNemar's significance + SHAP shifts, and **download the cleaned CSV dataset**.

## System Architecture & Workflow

```mermaid
graph TD
    %% User Inputs
    User([Researcher]) -->|Uploads CSV| UI[React Frontend]
    UI -->|API Request| Profiler[Data Profiler]
    
    %% Setup
    Profiler -->|Returns Schema| Config[Experiment Configuration]
    Config -->|Selects DQ Problem, Severity, Remediation, Model| Orchestrator[Research Orchestrator]
    
    %% Core Research Loop
    subgraph Core ML Pipeline
        Orchestrator --> Baseline[1. Baseline Pipeline<br/>Train/Test on Original Data]
        
        Orchestrator --> Corrupter[Data Corrupter]
        Corrupter -->|Injects Errors| Corrupted[2. Corrupted Pipeline<br/>Train/Test on Broken Data]
        
        Corrupter --> Remediator[Data Remediator]
        Remediator -->|Applies Fix| Remediated[3. Remediated Pipeline<br/>Train/Test on Fixed Data]
    end
    
    %% Evaluation
    Baseline --> Evaluator[ML Evaluator]
    Corrupted --> Evaluator
    Remediated --> Evaluator
    
    %% Analysis
    Evaluator --> Stats[Statistical Analysis<br/>McNemar's Test]
    Evaluator --> Shap[SHAP Explainability]
    
    %% Output
    Stats --> Output[Grouped Results Payload]
    Shap --> Output
    Output --> Database[(SQLite History DB)]
    Output --> UI
```

## Technology Stack

- **Frontend:** React 19, TypeScript, Vite, Tailwind CSS, Recharts, Axios
- **Backend:** Python, FastAPI, Scikit-Learn, XGBoost, Imbalanced-Learn, Pandas, SciPy, SHAP
- **Storage:** SQLite + SQLAlchemy (experiment & grouped research run persistence)

## Running the Platform

**1. Start the Backend:**
```bash
cd platform_core
uvicorn api:app --reload --port 8000
```

**2. Start the Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Navigate to `http://localhost:5173/` in your browser.
