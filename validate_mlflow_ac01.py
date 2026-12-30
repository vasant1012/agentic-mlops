import mlflow

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "ac01_live_validation"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

runs = [
    ("run_a", 0.91, 0.12),
    ("run_b", 0.94, 0.08),
    ("run_c", 0.87, 0.16),
    ("run_d", 0.89, 0.14),
    ("run_e", 0.85, 0.20),
]

for name, accuracy, log_loss in runs:
    with mlflow.start_run(run_name=name):
        mlflow.log_param("validation_case", name)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("log_loss", log_loss)

print("Validation experiment created successfully.")