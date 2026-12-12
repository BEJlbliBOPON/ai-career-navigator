import json
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from src.audit import audit
from src.core import DATA, ROOT, F, validate
from src.predict import predict, submit


def test_prediction():
    x = pd.read_csv(DATA / "test.csv")[F].iloc[:4].copy()
    x.iloc[0, :20] = np.nan
    p, cls = predict(x)
    threshold = json.loads(
        (ROOT / "artifacts/model_config.json").read_text(encoding="utf-8")
    )["threshold"]
    assert np.all((0 <= p) & (p <= 1))
    np.testing.assert_array_equal(cls, p >= threshold)
    np.testing.assert_allclose(p, predict(x[F[::-1]])[0])


@pytest.mark.parametrize(
    "key,value", [("f01", 101), ("f49", 2.5), ("f02", "ошибка"), ("f40", 0)]
)
def test_invalid(key, value):
    x = pd.read_csv(DATA / "test.csv")[F].iloc[:1].astype(object)
    x[key] = value
    with pytest.raises(ValueError):
        validate(x)


def test_submission():
    tr, te, _, _ = audit()
    submit()
    out = pd.read_csv(ROOT / "submission.csv")
    assert out.id.equals(pd.read_csv(DATA / "sample_submission.csv").id)
    assert np.array_equal(out.job_at_risk, predict(te[F])[1])


def test_demo():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception
    assert any("Вероятность класса" in m.value for m in app.markdown)
    app.radio[0].set_value("Свои характеристики").run()
    app.button[0].click().run()
    assert app.warning
    app.number_input[0].set_value(50.0).run()
    app.button[0].click().run()
    assert not app.exception and any(
        "Вероятность класса" in m.value for m in app.markdown
    )
