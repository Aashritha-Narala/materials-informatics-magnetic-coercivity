"""Synthetic educational example. No actual lab or published coercivity data."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

def make_synthetic_data(seed=723):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(16), 8)
    n = len(groups)
    family = rng.choice(["A", "B", "C"], n)
    pressure = rng.uniform(1.0, 8.0, n)
    rotations = rng.uniform(0, 15, n)
    family_effect = pd.Series(family).map({"A": 30.0, "B": 90.0, "C": 150.0}).to_numpy()
    target = (family_effect + 5 * pressure + 12 * np.log1p(rotations)
              + rng.normal(0, 20, 16)[groups] + rng.normal(0, 15, n))
    return pd.DataFrame({
        "source_group": groups, "material_family": family,
        "pressure": pressure, "rotations": rotations,
        "synthetic_target_arbitrary_units": target
    })

def pipeline(model):
    features = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["material_family"]),
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), ["pressure", "rotations"])
    ])
    return Pipeline([("features", features), ("model", model)])

def main():
    data = make_synthetic_data()
    train_i, valid_i = next(GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=723
    ).split(data, groups=data["source_group"]))
    train, valid = data.iloc[train_i], data.iloc[valid_i]
    assert set(train.source_group).isdisjoint(set(valid.source_group))
    target = "synthetic_target_arbitrary_units"
    baseline = np.full(len(valid), train[target].mean())
    print("SYNTHETIC EXAMPLE ONLY — no real magnetic measurements")
    print("Mean baseline MAE:", round(mean_absolute_error(valid[target], baseline), 2))
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=723),
        "Support Vector Regression": SVR(C=100, epsilon=10)
    }
    for label, regressor in models.items():
        fitted = pipeline(regressor).fit(train, train[target])
        predicted = fitted.predict(valid)
        print(label,
              "MAE:", round(mean_absolute_error(valid[target], predicted), 2),
              "R2:", round(r2_score(valid[target], predicted), 3))

if __name__ == "__main__":
    main()
