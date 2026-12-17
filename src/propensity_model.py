import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = [
    "part_category",
    "vehicle_age_yrs",
    "salvage_stock_available",
    "salvage_distance_miles",
    "part_grade",
    "repair_sla_days",
    "site_type",
]
TARGET = "recycled_part_adopted"


def train_propensity_model(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cat_cols = ["part_category", "part_grade", "site_type"]
    num_cols = ["vehicle_age_yrs", "salvage_stock_available", "salvage_distance_miles", "repair_sla_days"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": round(roc_auc_score(y_test, probs), 3),
        "report": classification_report(y_test, preds, output_dict=True),
    }

    ohe_names = pipeline.named_steps["preprocessor"].named_transformers_["cat"].get_feature_names_out(cat_cols)
    all_feature_names = num_cols + list(ohe_names)
    importances = pd.Series(
        pipeline.named_steps["classifier"].feature_importances_, index=all_feature_names
    ).sort_values(ascending=False)

    return pipeline, metrics, importances
