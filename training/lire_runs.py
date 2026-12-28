import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["air-quality"],
                          order_by=["metrics.r2_test DESC"])
print(runs[["tags.mlflow.runName", "metrics.mae_test",
            "metrics.rmse_test", "metrics.r2_test"]].to_string(index=False))