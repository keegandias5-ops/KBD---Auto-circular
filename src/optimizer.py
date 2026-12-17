import pandas as pd


def summarize_opportunity_gaps(df: pd.DataFrame, model):
    df = df.copy()
    features = [
        "part_category",
        "vehicle_age_yrs",
        "salvage_stock_available",
        "salvage_distance_miles",
        "part_grade",
        "repair_sla_days",
        "site_type",
    ]
    df["adoption_propensity"] = model.predict_proba(df[features])[:, 1]

    missed = df[(df["salvage_stock_available"] == 1) & (df["recycled_part_adopted"] == 0)]

    summary = (
        df.groupby("part_category")
        .agg(
            total_claims=("claim_id", "count"),
            current_adoption_rate=("recycled_part_adopted", "mean"),
            avg_cost_saving_gbp=("potential_cost_saving_gbp", "mean"),
            avg_co2_saving_kg=("potential_co2_saving_kg", "mean"),
            unrealized_co2_tonnes=("potential_co2_saving_kg", lambda s: s[df.loc[s.index, "recycled_part_adopted"] == 0].sum() / 1000.0),
            unrealized_cost_gbp=("potential_cost_saving_gbp", lambda s: s[df.loc[s.index, "recycled_part_adopted"] == 0].sum()),
        )
        .reset_index()
        .sort_values(by="unrealized_co2_tonnes", ascending=False)
    )
    return summary, missed
