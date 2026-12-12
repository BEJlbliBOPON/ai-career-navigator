import json
import joblib
import numpy as np
import pandas as pd
from .core import DATA, F, ROOT, validate


def predict(frame):
    x = validate(frame)
    model = joblib.load(ROOT / "artifacts/model.joblib")
    cutoff = json.loads(
        (ROOT / "artifacts/model_config.json").read_text(encoding="utf-8")
    )["threshold"]
    p = model.predict_proba(x)[:, 1]
    return p, (p >= cutoff).astype(int)


def submit():
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    p, cls = predict(test[F])
    internal = pd.DataFrame(dict(id=test.id, probability=p, job_at_risk=cls))
    out = sample[["id"]].merge(
        internal[["id", "job_at_risk"]], on="id", validate="one_to_one", how="left"
    )
    assert len(out) == 175 and out.id.equals(sample.id) and out.id.is_unique
    assert list(out) == ["id", "job_at_risk"] and out.job_at_risk.isin([0, 1]).all()
    assert (
        np.issubdtype(out.job_at_risk.dtype, np.integer) and not out.isna().any().any()
    )
    internal.to_csv(ROOT / "reports/test_probabilities.csv", index=False)
    out.to_csv(ROOT / "submission.csv", index=False)


if __name__ == "__main__":
    submit()
