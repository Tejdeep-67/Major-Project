import os
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_api():
    print("--- Testing API Layer ---")
    
    # 1. Test Options Endpoints
    resp_corr = client.get("/corruptions")
    assert resp_corr.status_code == 200
    assert "MissingValues" in resp_corr.json()["options"]
    assert "DuplicateRecords" in resp_corr.json()["options"]
    assert "MislabeledData" in resp_corr.json()["options"]
    
    resp_rem = client.get("/remediations")
    assert resp_rem.status_code == 200
    assert "mean" in resp_rem.json()["options"]
    assert "auto_remediate" in resp_rem.json()["options"]
    assert "knn_relabeling" in resp_rem.json()["options"]
    
    resp_mod = client.get("/models")
    assert resp_mod.status_code == 200
    assert "random_forest" in resp_mod.json()["options"]
    assert "svm" in resp_mod.json()["options"]
    assert "xgboost" in resp_mod.json()["options"]
    
    print("Options endpoints passed.")
    
    # 2. Test File Upload
    # Create a dummy CSV
    csv_content = b"feature1,feature2,target\n1.0,2.0,0\n3.0,4.0,1\n1.0,3.0,0\n3.0,5.0,1\n1.0,2.0,0\n3.0,4.0,1\n1.0,3.0,0\n3.0,5.0,1\n1.0,2.0,0\n3.0,4.0,1\n1.0,3.0,0\n3.0,5.0,1\n1.2,2.1,0\n3.2,4.1,1\n1.1,2.9,0\n3.1,4.9,1"
    with open("dummy.csv", "wb") as f:
        f.write(csv_content)
        
    with open("dummy.csv", "rb") as f:
        resp_upload = client.post("/upload", files={"file": ("dummy.csv", f, "text/csv")})
    
    assert resp_upload.status_code == 200
    file_id = resp_upload.json()["file_id"]
    print("Upload endpoint passed.")
    
    # 3. Test Profiling
    resp_profile = client.get(f"/profile/{file_id}?target_col=target")
    assert resp_profile.status_code == 200
    assert resp_profile.json()["shape"]["columns"] == 3
    print("Profile endpoint passed.")
    
    # 4. Run Experiment (Controlled Mode + Strategy 1 & Strategy 2)
    req_payload = {
        "file_id": file_id,
        "dataset_name": "dummy.csv",
        "target_column": "target",
        "corruption_type": "MissingValues",
        "corruption_severity": 0.1,
        "remediation_strategy": "mean",
        "model_name": "xgboost",
        "random_seed": 42,
        "run_mode": "controlled"
    }
    
    resp_exp = client.post("/experiment", json=req_payload)
    assert resp_exp.status_code == 200
    exp_id = resp_exp.json()["research_run_id"]
    assert resp_exp.json()["experiment_status"] == "SUCCESS"

    req_payload_2 = {**req_payload, "remediation_strategy": "knn"}
    resp_exp_2 = client.post("/experiment", json=req_payload_2)
    assert resp_exp_2.status_code == 200
    exp_id_2 = resp_exp_2.json()["research_run_id"]

    # Strategy 1 vs Strategy 2 comparison endpoint
    resp_cmp = client.post("/compare/strategies", json={"run_id_1": exp_id, "run_id_2": exp_id_2})
    assert resp_cmp.status_code == 200
    assert resp_cmp.json()["status"] == "SUCCESS"
    assert "p_value" in resp_cmp.json()
    print("Run Experiment + Strategy Compare endpoints passed.")

    # 4b. Direct Remediation Mode + Download CSV
    direct_payload = {
        "file_id": file_id,
        "dataset_name": "dummy.csv",
        "target_column": "target",
        "corruption_type": "Existing",
        "corruption_severity": 0.0,
        "remediation_strategy": "auto_remediate",
        "model_name": "svm",
        "random_seed": 42,
        "run_mode": "direct"
    }
    resp_direct = client.post("/experiment", json=direct_payload)
    assert resp_direct.status_code == 200
    direct_id = resp_direct.json()["research_run_id"]
    assert resp_direct.json()["experiment_status"] == "SUCCESS"
    assert resp_direct.json()["remediated_download_available"] is True

    resp_dl = client.get(f"/experiments/{direct_id}/download")
    assert resp_dl.status_code == 200
    assert "feature1,feature2,target" in resp_dl.text
    print("Direct Remediation + CSV Download endpoints passed.")
    
    # 5. List Experiments
    resp_list = client.get("/experiments")
    assert resp_list.status_code == 200
    assert len(resp_list.json()) > 0
    print("List Experiments endpoint passed.")
    
    # 6. Get Experiment by ID
    resp_get = client.get(f"/experiments/{exp_id}")
    assert resp_get.status_code == 200
    assert resp_get.json()["research_run_id"] == exp_id
    print("Get Experiment endpoint passed.")
    
    # 7. Get Stats and SHAP
    resp_stats = client.get(f"/experiments/{exp_id}/stats")
    assert resp_stats.status_code == 200
    
    resp_shap = client.get(f"/experiments/{exp_id}/shap")
    assert resp_shap.status_code == 200
    print("Stats and SHAP endpoints passed.")
    
    # Cleanup
    os.remove("dummy.csv")
    
    print("\nAll API tests passed successfully!")

if __name__ == "__main__":
    test_api()
