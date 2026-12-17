import pandas as pd
import numpy as np
from ml_pipeline import MLEvaluator
from experiment_runner import ExperimentRunner
from corruption import MissingValueCorruptor
from research_run import ResearchRunner
from statistics import compare_models
from shap_explainability import compute_shap_importance

def generate_mock_dataset(n_samples=200):
    np.random.seed(42)
    return pd.DataFrame({
        'feature1': np.random.normal(0, 1, n_samples),
        'feature2': np.random.normal(5, 2, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], size=n_samples),
        'target': np.random.choice([0, 1], size=n_samples) # Binary target
    })

def test_ml_pipeline():
    print("--- Testing ML Pipeline ---")
    df = generate_mock_dataset()
    
    models = ['logistic_regression', 'decision_tree', 'random_forest', 'svm', 'xgboost']
    
    for model in models:
        evaluator = MLEvaluator(model_name=model)
        result, clf, X_test, y_test, y_pred = evaluator.evaluate(df, target_col='target')
        
        assert result['model_name'] == model
        assert 'accuracy' in result['metrics']
        assert 'roc_auc' in result['metrics']
        assert result['train_size'] + result['test_size'] == len(df)
        shap_res = compute_shap_importance(clf, X_test)
        assert shap_res['status'] == 'SUCCESS', f"SHAP failed for {model}: {shap_res}"
        print(f"{model} Evaluation + SHAP Passed! Accuracy: {result['metrics']['accuracy']:.4f}")
    
    print("ML Pipeline tests complete!\n")

def test_experiment_runner():
    print("--- Testing End-to-End Experiment Runner ---")
    df = generate_mock_dataset()
    
    # 1. Corrupt
    corruptor = MissingValueCorruptor(severity=0.1)
    df_corrupted, corr_meta = corruptor.corrupt(df, target_col='target')
    
    # 2. Run Experiment (Remediation -> ML)
    runner = ExperimentRunner()
    result = runner.run(
        df=df_corrupted,
        target_col='target',
        corruption_type='MissingValues',
        corruption_severity=0.1,
        remediation_strategy='mean',
        model_name='random_forest',
        random_seed=42
    )
    
    # Assert structured format
    assert result['experiment_status'] == "SUCCESS"
    assert result['corruption_metadata']['corruption_type'] == "MissingValues"
    assert result['remediation_metadata']['strategy'] == "mean"
    assert result['ml_evaluation']['model_name'] == "random_forest"
    
    print("End-to-End Experiment Passed!")
    print(f"Final Accuracy: {result['ml_evaluation']['metrics']['accuracy']:.4f}")
    print("\nExperiment Runner tests complete!")
    
def test_statistics():
    print("--- Testing Statistical Analysis ---")
    y_test = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    y_pred1 = [0, 1, 0, 0, 0, 1, 0, 1, 0, 1] # 1 wrong
    y_pred2 = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] # all wrong
    
    res = compare_models(y_test, y_pred1, y_pred2)
    assert res["status"] == "SUCCESS"
    assert "p_value" in res
    assert res["significant"] == True
    print("Statistical Analysis tests passed!")
    
def test_research_run():
    print("--- Testing Grouped Research Run ---")
    df = generate_mock_dataset()
    
    runner = ResearchRunner()
    result = runner.run_grouped(
        df=df,
        target_col='target',
        corruption_type='MissingValues',
        corruption_severity=0.1,
        remediation_strategy='mean',
        model_name='random_forest',
        random_seed=42
    )
    
    assert result["experiment_status"] == "SUCCESS"
    assert "baseline" in result
    assert "corrupted" in result
    assert "remediated" in result
    assert "statistical_analysis_results" in result
    assert "shap_results" in result
    
    # Ensure stats are populated
    assert "baseline_vs_corrupted" in result["statistical_analysis_results"]
    assert "corrupted_vs_remediated" in result["statistical_analysis_results"]
    
    # Ensure SHAP is populated
    assert "baseline" in result["shap_results"]
    assert "feature_importance" in result["shap_results"]["baseline"]
    
    # Ensure row-modifying runs remain paired for McNemar's test
    for corr, rem in [
        ("DuplicateRecords", "exact_deduplication"),
        ("MislabeledData", "knn_relabeling"),
        ("ClassImbalance", "random_oversampling"),
        ("Outliers", "isolation_forest"),
    ]:
        res_pair = runner.run_grouped(
            df=df, target_col='target',
            corruption_type=corr, corruption_severity=0.2,
            remediation_strategy=rem, model_name='xgboost',
            random_seed=42
        )
        assert res_pair["experiment_status"] == "SUCCESS", f"{corr}/{rem} failed: {res_pair}"
        assert res_pair["statistical_analysis_results"]["baseline_vs_corrupted"]["status"] == "SUCCESS"
        assert res_pair["statistical_analysis_results"]["corrupted_vs_remediated"]["status"] == "SUCCESS"

    # Test Direct Remediation Mode (already-corrupted dataset)
    df_dirty = df.copy()
    df_dirty.loc[0:5, 'feature1'] = np.nan
    df_dirty = pd.concat([df_dirty, df_dirty.iloc[:5]], ignore_index=True)
    res_direct = runner.run_grouped(
        df=df_dirty, target_col='target',
        corruption_type='Existing', corruption_severity=0.0,
        remediation_strategy='auto_remediate', model_name='random_forest',
        random_seed=42, run_mode='direct'
    )
    assert res_direct["experiment_status"] == "SUCCESS"
    assert res_direct["run_mode"] == "direct"
    assert res_direct["baseline"] is None
    assert res_direct["statistical_analysis_results"]["corrupted_vs_remediated"]["status"] == "SUCCESS"

    print("Research Run tests passed!")

if __name__ == '__main__':
    test_ml_pipeline()
    test_experiment_runner()
    test_statistics()
    test_research_run()
    print("All tests passed successfully!")
