import os
import uuid
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from typing import Dict, Any

from schemas import ExperimentRequest, StrategyCompareRequest, UploadResponse, OptionsResponse
from dataset_profiler import DatasetProfiler
from experiment_runner import ExperimentRunner
from database import DatabaseManager
from research_run import ResearchRunner
from statistics import compare_correctness_vectors

app = FastAPI(
    title="Data Quality Remediation API",
    description="API for running tabular machine learning data quality experiments.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize database
db_manager = DatabaseManager("sqlite:///experiments.db")

@app.post("/upload", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")
        
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.csv")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    return UploadResponse(file_id=file_id, filename=file.filename)

@app.get("/profile/{file_id}")
def profile_dataset(file_id: str, target_col: str = None):
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    try:
        df = DatasetProfiler.load_csv(file_path)
        profile = DatasetProfiler.profile(df, target_col=target_col)
        return profile
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/corruptions", response_model=OptionsResponse)
def get_corruptions():
    return OptionsResponse(options=[
        "None",
        "MissingValues",
        "Outliers",
        "DuplicateRecords",
        "MislabeledData",
        "ClassImbalance"
    ])

@app.get("/remediations", response_model=OptionsResponse)
def get_remediations():
    return OptionsResponse(options=[
        "None",
        "auto_remediate",
        "mean",
        "median",
        "knn",
        "iqr",
        "z-score",
        "isolation_forest",
        "exact_deduplication",
        "feature_deduplication",
        "noise_filtering",
        "knn_relabeling",
        "random_oversampling",
        "random_undersampling",
        "smote"
    ])

@app.get("/models", response_model=OptionsResponse)
def get_models():
    return OptionsResponse(options=[
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "svm",
        "xgboost"
    ])

@app.post("/experiment")
def run_experiment(req: ExperimentRequest):
    file_path = os.path.join(UPLOAD_DIR, f"{req.file_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    try:
        df = DatasetProfiler.load_csv(file_path)
        
        runner = ResearchRunner()
        result = runner.run_grouped(
            df=df,
            target_col=req.target_column,
            corruption_type=req.corruption_type,
            corruption_severity=req.corruption_severity,
            remediation_strategy=req.remediation_strategy,
            model_name=req.model_name,
            random_seed=req.random_seed,
            dataset_name=req.dataset_name,
            run_mode=req.run_mode,
            export_dir=UPLOAD_DIR
        )
        
        # Save to DB
        exp_id = db_manager.save_research_run(result)
        result["research_run_id"] = exp_id
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare/strategies")
def compare_strategies(req: StrategyCompareRequest):
    run1 = db_manager.get_research_run(req.run_id_1)
    run2 = db_manager.get_research_run(req.run_id_2)
    if not run1 or not run2:
        raise HTTPException(status_code=404, detail="One or both research runs were not found.")

    corr1 = run1.get("y_correct_remediated")
    corr2 = run2.get("y_correct_remediated")
    if not corr1 or not corr2:
        return {
            "status": "UNAVAILABLE",
            "error_message": "Paired prediction vectors are unavailable for one or both runs."
        }

    if (
        run1.get("dataset_name") != run2.get("dataset_name")
        or run1.get("target_column") != run2.get("target_column")
        or run1.get("random_seed") != run2.get("random_seed")
        or len(corr1) != len(corr2)
    ):
        return {
            "status": "UNAVAILABLE",
            "error_message": "Runs do not share an identical dataset, target, random seed, and test split."
        }

    res = compare_correctness_vectors(
        corr1,
        corr2,
        name1=run1.get("remediation_strategy", "Strategy 1"),
        name2=run2.get("remediation_strategy", "Strategy 2"),
    )
    m1 = (run1.get("remediated") or {}).get("evaluation_metrics") or {}
    m2 = (run2.get("remediated") or {}).get("evaluation_metrics") or {}
    res["strategy_1"] = run1.get("remediation_strategy")
    res["strategy_2"] = run2.get("remediation_strategy")
    res["f1_1"] = m1.get("f1_score")
    res["f1_2"] = m2.get("f1_score")
    res["acc_1"] = m1.get("accuracy")
    res["acc_2"] = m2.get("accuracy")
    return res

@app.get("/experiments")
def list_experiments():
    return db_manager.get_all_research_runs()

@app.get("/experiments/{exp_id}")
def get_experiment(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        # Fallback to single experiment for backward compatibility if needed
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record

@app.get("/experiments/{exp_id}/download")
def download_remediated_dataset(exp_id: str):
    file_path = os.path.join(UPLOAD_DIR, f"remediated_{exp_id}.csv")
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Remediated CSV not available for this run.")
    return FileResponse(
        path=file_path,
        media_type="text/csv",
        filename=f"remediated_{exp_id}.csv"
    )

@app.get("/experiments/{exp_id}/stats")
def get_experiment_stats(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record.get("statistical_analysis_results", {})

@app.get("/experiments/{exp_id}/shap")
def get_experiment_shap(exp_id: str):
    record = db_manager.get_research_run(exp_id)
    if not record:
        record = db_manager.get_experiment(exp_id)
        if not record:
            raise HTTPException(status_code=404, detail="Experiment not found.")
    return record.get("shap_results", {})
