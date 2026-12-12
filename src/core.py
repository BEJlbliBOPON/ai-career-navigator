from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
F = [f"f{i:02}" for i in range(1, 51)]
CATEGORIES = [
    "Не указан",
    "Практический",
    "Исследовательский",
    "Творческий",
    "Социальный",
    "Предпринимательский",
    "Данные и процедуры",
]
GROUPS = {
    "Опыт и образование": [1, 22, 37, 42, 45, 46, 50],
    "Навыки": [3, 7, 16, 20, 28, 35, 36, 39, 43, 47],
    "Цифровые инструменты": [18, 25, 48],
    "Коммуникации": [2, 5, 13, 15, 17, 21, 32, 40, 44],
    "Физические характеристики": [6, 9, 10, 23, 27, 38],
    "Условия работы": [4, 8, 11, 12, 14, 19, 24, 26, 29, 30, 31, 33, 34, 41],
    "Профессиональные интересы": [49],
}


def schema():
    descriptions = re.findall(
        r"^\| `(f\d\d)` \| (.*?) \|",
        (DATA / "README.md").read_text(encoding="utf-8-sig"),
        re.M,
    )
    result = {}
    for key, desc in descriptions:
        scale = re.search(r"\((\d)–(\d)\)", desc)
        low, high = (
            map(int, scale.groups()) if scale else (0, 6 if key == "f49" else 100)
        )
        result[key] = dict(description=desc, low=low, high=high)
    assert list(result) == F
    return result


def validate(frame):
    if set(frame.columns) != set(F) or len(frame.columns) != 50:
        raise ValueError("Нужны все 50 полей f01–f50.")
    x = frame[F].apply(pd.to_numeric, errors="raise")
    for key, spec in schema().items():
        v = x[key].dropna()
        if not v.between(spec["low"], spec["high"]).all() or (
            key == "f49" and not v.isin(range(7)).all()
        ):
            raise ValueError(f"{key}: значение вне шкалы.")
    return x


class Features(TransformerMixin, BaseEstimator):
    def __init__(self, mode="raw", native=False):
        self.mode = mode
        self.native = native

    def fit(self, X, y=None):
        self.medians_ = X.groupby("f49").median()
        if self.mode == "decorrelated":
            corr = X.drop(columns="f49").corr().abs()
            self.drop_ = [
                k for i, k in enumerate(corr) if (corr[k].iloc[:i] > 0.85).any()
            ]
        if self.mode == "standardized":
            self.center_ = X.mean()
            self.scale_ = X.std().replace(0, 1)
        return self

    def transform(self, X):
        x = X[F].copy()
        if self.mode == "group":
            for k in F:
                if k != "f49":
                    x[k] = x[k].fillna(x.f49.map(self.medians_[k]))
        if self.mode in ("missing", "indices"):
            x["missing_count"] = x.isna().sum(axis=1)
            percentages = [k for k, s in schema().items() if s["high"] == 100]
            x["no_percent"] = x[percentages].isna().all(axis=1).astype(int)
        if self.mode == "indices":
            for name, keys, high in [
                ("information", ["f05", "f36", "f43"], 5),
                ("digital", ["f25", "f48"], 5),
                ("equipment", ["f09", "f38"], 5),
                ("communication", ["f02", "f13", "f32"], 7),
            ]:
                x[name] = x[keys].mean(axis=1) / high
            for i in range(1, 7):
                for key in ["f48", "f09"]:
                    x[f"{key}_type{i}"] = x[key] * (x.f49 == i)
        if self.mode == "standardized":
            z = (x - self.center_) / self.scale_
            for name, keys in {
                "digital": ["f25", "f48"],
                "physical": ["f09", "f27", "f38"],
                "information": ["f02", "f05", "f13"],
                "autonomy": ["f15", "f35", "f47"],
                "experience": ["f01", "f46"],
                "indoors": ["f14", "f34"],
            }.items():
                x[name] = z[keys].mean(axis=1)
        if self.mode == "decorrelated":
            x = x.drop(columns=self.drop_)
        if self.native:
            x["f49"] = x.f49.fillna(-1).astype(int).astype(str)
        else:
            codes = x.pop("f49").fillna(-1)
            for i in range(-1, 7):
                x[f"type{i}"] = (codes == i).astype(float)
        return x


class PermutationSelector(TransformerMixin, BaseEstimator):
    """Rank transformed columns using a small split of the training fold."""

    def fit(self, X, y):
        from sklearn.inspection import permutation_importance
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split

        a, b, ya, yb = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        proxy = LogisticRegression(C=0.25, max_iter=1000).fit(a, ya)
        scores = permutation_importance(
            proxy, b, yb, n_repeats=3, random_state=42, scoring="neg_log_loss"
        )
        self.columns_ = np.sort(np.argsort(-scores.importances_mean)[:30])
        return self

    def transform(self, X):
        return X[:, self.columns_]
