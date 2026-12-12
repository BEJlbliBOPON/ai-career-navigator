import json
import joblib
from threadpoolctl import threadpool_limits
from .audit import audit
from .core import F, ROOT
from .model import BoundaryModel
from .predict import submit

def train():
    rows, _, _, _ = audit()
    with threadpool_limits(1):
        model = BoundaryModel().fit(rows[F], rows.job_at_risk)
    joblib.dump(model, ROOT / "artifacts/model.joblib", compress=3)
    (ROOT / "artifacts/model_config.json").write_text(json.dumps({"threshold": 0.5}))
    submit()

if __name__ == "__main__":
    train()
