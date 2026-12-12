import pandas as pd
from .core import DATA, F, validate


def audit():
    tr, te, sample = [
        pd.read_csv(DATA / name)
        for name in ["train.csv", "test.csv", "sample_submission.csv"]
    ]
    names = pd.read_csv(DATA / "Occupation ID Mapping.csv")
    assert tr.shape == (699, 52) and te.shape == (175, 51) and sample.shape == (175, 2)
    assert set(tr.id).isdisjoint(te.id) and te.id.is_unique and tr.id.is_unique
    assert (
        te.id.equals(sample.id) and names.id.is_unique and set(names.id) == set(tr.id)
    )
    assert tr.job_at_risk.isin([0, 1]).all()
    for data in [tr, te]:
        validate(data[F])
        assert all(pd.api.types.is_numeric_dtype(data[k]) for k in F)
    matrices = [d[F] for d in (tr, te)]
    structure = pd.DataFrame(
        [
            dict(
                rows=len(m),
                features=m.shape[1],
                duplicates=m.duplicated().sum(),
                constant=(m.nunique() <= 1).sum(),
                near_constant=sum(
                    m[k].value_counts(normalize=True).max() > 0.95 for k in F
                ),
            )
            for m in matrices
        ],
        index=["train", "test"],
    )
    missing = (
        pd.concat(
            [m.isna().sum(axis=1).value_counts() for m in matrices],
            axis=1,
            keys=["train", "test"],
        )
        .fillna(0)
        .astype(int)
        .sort_index()
    )
    return tr, te, structure, missing
