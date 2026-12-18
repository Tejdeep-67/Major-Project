import shap
import numpy as np


def compute_shap_importance(pipeline, X_test, max_samples=40, random_state=42):
    try:
        preprocessor = pipeline.named_steps['preprocessor']
        model = pipeline.named_steps['classifier']

        if hasattr(preprocessor, 'feature_names_in_'):
            cols = [c for c in preprocessor.feature_names_in_ if c in X_test.columns]
            X_input = X_test[cols]
        else:
            X_input = X_test

        X_test_transformed = preprocessor.transform(X_input)

        feature_names = []
        if hasattr(preprocessor, 'get_feature_names_out'):
            try:
                feature_names = preprocessor.get_feature_names_out().tolist()
            except Exception:
                pass

        if not feature_names:
            feature_names = [f"Feature_{i}" for i in range(X_test_transformed.shape[1])]

        clean_feature_names = []
        for name in feature_names:
            if name.startswith('num__'):
                clean_feature_names.append(name[5:])
            elif name.startswith('cat__'):
                clean_feature_names.append(name[5:])
            else:
                clean_feature_names.append(name)

        rng = np.random.default_rng(random_state)
        if X_test_transformed.shape[0] > max_samples:
            idx = rng.choice(X_test_transformed.shape[0], max_samples, replace=False)
            X_sample = X_test_transformed[idx]
        else:
            X_sample = X_test_transformed

        # Convert to dense ONLY after downsampling to max_samples to keep RAM usage minimal on constrained servers
        if hasattr(X_sample, 'toarray'):
            X_sample = X_sample.toarray()
        elif hasattr(X_sample, 'todense'):
            X_sample = np.asarray(X_sample.todense())

        model_cls_name = type(model).__name__
        if model_cls_name == 'XGBClassifier':
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample, check_additivity=False)
            except Exception:
                import xgboost as xgb
                booster = model.get_booster()
                contribs = booster.predict(xgb.DMatrix(X_sample), pred_contribs=True)
                if len(np.shape(contribs)) == 3:
                    # (samples, classes, features + 1 bias) -> drop bias and average across classes
                    shap_values = np.abs(contribs[:, :, :-1]).mean(axis=1)
                else:
                    shap_values = contribs[:, :-1]
        elif model_cls_name in ['RandomForestClassifier', 'DecisionTreeClassifier']:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample, check_additivity=False)
        elif model_cls_name == 'SVC':
            bg_size = min(8, X_sample.shape[0])
            eval_size = min(12, X_sample.shape[0])
            background = X_sample[:bg_size]
            eval_sample = X_sample[:eval_size]
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(eval_sample, nsamples=25, silent=True)
        else:
            explainer = shap.LinearExplainer(model, X_sample)
            shap_values = explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        if len(np.shape(shap_values)) == 3:
            shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]

        mean_abs_shap = np.abs(shap_values).mean(axis=0)

        importance_dict = {
            str(name): float(val) for name, val in zip(clean_feature_names, mean_abs_shap)
        }

        importance_dict = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

        return {
            "feature_importance": importance_dict,
            "explainer_used": model_cls_name,
            "status": "SUCCESS"
        }
    except Exception as e:
        return {
            "status": "FAILED",
            "error_message": str(e)
        }
