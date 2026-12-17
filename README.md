# CircularAuto: Recycled Parts Propensity & Carbon Impact Engine

An interactive decision-support prototype exploring automotive repair circularity—built for the **Research Fellow (KTP Associate in Automotive Repair Sustainability)** context (University of Birmingham × Aviva / Solus).

CircularAuto simulates UK motor repair claims and salvage inventory, predicts the likelihood of adopting a recycled ("green") part using machine learning, and quantifies both **net CO₂e abatement** and **claims cost savings** via a simplified Lifecycle Assessment (LCA) model.

---

## Key Highlights (Baseline Simulation)

Running on a synthetic dataset of **2,500 UK motor repair claims** across `Solus_Owned` and `Approved_Network` sites:

| Metric | Value |
| :--- | :--- |
| **Baseline Green-Part Adoption** | 75.2% |
| **Realized Carbon Abatement** | 135.9 tCO₂e |
| **Realized Claims Cost Saving** | £633,805 |
| **Propensity Model ROC-AUC** | 0.826 |

---

## Features

- **Synthetic UK Motor Claims Generator (`data/generate_synthetic_claims.py`)**  
  Generates realistic claim records covering key collision parts (LED Headlamps, Front Bumpers, Rear Doors, Front Wings/Fenders, 18" Alloy Wheels, Tailgates) with OEM vs. recycled pricing, embodied carbon factors, delivery distances, part grades (A/B/C), and repair SLAs.
- **ML Propensity Pipeline (`src/propensity_model.py`)**  
  Uses `scikit-learn` (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, and `RandomForestClassifier`) to predict whether a repair will be fulfilled with a recycled part and surfaces feature importances to identify operational friction.
- **Opportunity Gap Analyzer (`src/optimizer.py`)**  
  Ranks part categories by **unrealized carbon abatement (tonnes CO₂e)** and **unrealized claims margin (£)** where salvage stock is available but not adopted.
- **Interactive Decision-Support Dashboard (`app.py`)**  
  A Streamlit web app featuring KPI summaries, a strategic opportunity table, and a **Live Claim Repairability & Carbon Simulator**.  
  *Example simulation:* A 5-year-old vehicle requiring a Grade A **Front Wing / Fender** at a **117-mile** salvage distance with a **9-day SLA** (`Approved_Network`) yields an **82.0% predicted adoption propensity**, **48.8 kg CO₂e** net carbon saving, and **£175** margin saving.

---

## Project Structure

```text
circular-auto-ktp/
├── data/
│   ├── generate_synthetic_claims.py   # Synthetic UK motor claims & salvage data generator
│   └── motor_claims_sample.csv        # Generated dataset (2,500 records)
├── src/
│   ├── propensity_model.py            # Scikit-learn classification pipeline & metrics
│   └── optimizer.py                   # Opportunity gap & unrealized value aggregator
├── app.py                             # Interactive Streamlit decision-support dashboard
├── requirements.txt                   # Python dependencies
└── README.md                          # Project documentation
