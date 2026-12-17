from pydantic import BaseModel
from typing import Optional, Dict, Any, List


class ExperimentRequest(BaseModel):
    file_id: str
    dataset_name: str
    target_column: str
    corruption_type: str = "None"
    corruption_severity: float = 0.1
    remediation_strategy: str = "None"
    model_name: str
    random_seed: int = 42
    run_mode: str = "controlled"


class StrategyCompareRequest(BaseModel):
    run_id_1: str
    run_id_2: str


class UploadResponse(BaseModel):
    file_id: str
    filename: str


class OptionsResponse(BaseModel):
    options: List[str]
