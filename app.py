import streamlit as st
import pandas as pd
from data.generate_synthetic_claims import generate_dataset
from src.propensity_model import train_propensity_model
from src.optimizer import summarize_opportunity_gaps

st.set_page_config(page_title="CircularAuto | KTP Decision Support", layout="wide")
st.title("CircularAuto: Recycled Parts Propensity & Carbon Impact Engine")
st.caption("Prototype Decision-Support Tool for Motor Repair Circularity (UoB x Aviva / Solus KTP)")

@st.cache_resource
def load_and_train():
    df = generate_dataset(n_samples=2500)
    model, metrics, importances = train_propensity_model(df)
    summary, missed = summarize_opportunity_gaps(df, model)
    return df, model, metrics, importances, summary, missed

df, model, metrics, importances, summary, missed = load_and_train()

# KPI Row
col1, col2, col3, col4 = st.columns(4)
adopted_df = df[df["recycled_part_adopted"] == 1]
col1.metric("Baseline Green-Part Adoption", f"{df['recycled_part_adopted'].mean():.1%}")
col2.metric("Realized Carbon Abatement", f"{adopted_df['potential_co2_saving_kg'].sum() / 1000:.1f} tCO2e")
col3.metric("Realized Claims Cost Saving", f"£{adopted_df['potential_cost_saving_gbp'].sum():,.0f}")
col4.metric("Propensity Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

st.divider()

# Strategic Opportunity Table
st.subheader("High-Impact Part Categories (Unrealized Carbon & Commercial Value)")
st.dataframe(
    summary.style.format({
        "current_adoption_rate": "{:.1%}",
        "avg_cost_saving_gbp": "£{:.0f}",
        "avg_co2_saving_kg": "{:.1f} kg",
        "unrealized_co2_tonnes": "{:.2f} t",
        "unrealized_cost_gbp": "£{:,.0f}",
    }),
    use_container_width=True,
)

st.divider()

# Interactive Claim Simulator
st.subheader("Live Claim Repairability & Carbon Simulator")
c1, c2, c3 = st.columns(3)
part = c1.selectbox("Part Category", df["part_category"].unique())
age = c2.slider("Vehicle Age (Years)", 1, 12, 5, key="age_slider")
distance = c3.slider("Salvage Yard Distance (Miles)", 5, 150, 35, key="dist_slider")

c4, c5, c6 = st.columns(3)
grade = c4.selectbox("Salvage Part Grade", ["A", "B", "C"])
sla = c5.slider("Target Repair SLA (Days)", 3, 14, 7, key="sla_slider")
site = c6.selectbox("Repairer Network", ["Solus_Owned", "Approved_Network"])

sample_input = pd.DataFrame([{
    "part_category": part,
    "vehicle_age_yrs": age,
    "salvage_stock_available": 1,
    "salvage_distance_miles": distance,
    "part_grade": grade,
    "repair_sla_days": sla,
    "site_type": site,
}])

pred_prob = model.predict_proba(sample_input)[0, 1]
part_row = df[df["part_category"] == part].iloc[0]

# Use actual baseline transport-adjusted recycled CO2e for the selected part
base_recycled_co2 = part_row["recycled_co2e_kg"] - (part_row["weight_kg"] / 1000.0 * part_row["salvage_distance_miles"] * 0.25)
transport_co2 = (part_row["weight_kg"] / 1000.0) * distance * 0.25
net_co2 = part_row["oem_co2e_kg"] - (base_recycled_co2 + transport_co2)

r1, r2, r3 = st.columns(3)
r1.metric("Predicted Adoption Propensity", f"{pred_prob:.1%}")
r2.metric("Estimated Net Carbon Saving", f"{net_co2:.1f} kg CO2e")
r3.metric("Estimated Parts Margin Saving", f"£{part_row['potential_cost_saving_gbp']:.0f}")

st.caption(f"Active inputs → Age: {age} yrs | Distance: {distance} mi | Grade: {grade} | SLA: {sla} days | Site: {site}")
