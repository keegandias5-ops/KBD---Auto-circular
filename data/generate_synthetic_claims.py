import numpy as np
import pandas as pd


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    parts_catalog = {
        "LED Headlamp Assembly": {"oem_cost": 850, "recycled_cost": 340, "oem_co2": 48.0, "recycled_co2": 6.5, "weight_kg": 4.5},
        "Front Bumper Cover":    {"oem_cost": 420, "recycled_cost": 165, "oem_co2": 62.0, "recycled_co2": 8.0, "weight_kg": 7.2},
        "Rear Door Shell":       {"oem_cost": 680, "recycled_cost": 260, "oem_co2": 145.0, "recycled_co2": 15.0, "weight_kg": 24.0},
        "Front Wing / Fender":   {"oem_cost": 290, "recycled_cost": 115, "oem_co2": 55.0, "recycled_co2": 6.0, "weight_kg": 6.8},
        "Alloy Wheel (18-inch)": {"oem_cost": 380, "recycled_cost": 150, "oem_co2": 95.0, "recycled_co2": 11.0, "weight_kg": 11.5},
        "Tailgate / Boot Lid":   {"oem_cost": 740, "recycled_cost": 295, "oem_co2": 160.0, "recycled_co2": 17.5, "weight_kg": 26.5},
    }

    part_names = list(parts_catalog.keys())
    chosen_parts = rng.choice(part_names, size=n_samples, p=[0.22, 0.25, 0.15, 0.18, 0.12, 0.08])

    vehicle_age_yrs = rng.integers(1, 13, size=n_samples)
    salvage_distance_miles = rng.gamma(shape=2.5, scale=28.0, size=n_samples).round(1)
    salvage_stock_available = rng.choice([0, 1], size=n_samples, p=[0.22, 0.78])
    part_grade = rng.choice(["A", "B", "C"], size=n_samples, p=[0.55, 0.35, 0.10])
    repair_sla_days = rng.integers(3, 15, size=n_samples)
    site_type = rng.choice(["Solus_Owned", "Approved_Network"], size=n_samples, p=[0.45, 0.55])

    records = []
    for i in range(n_samples):
        p = parts_catalog[chosen_parts[i]]
        transport_co2 = (p["weight_kg"] / 1000.0) * salvage_distance_miles[i] * 0.25
        total_recycled_co2 = round(p["recycled_co2"] + transport_co2, 2)

        logit = (
            -1.2
            + 2.8 * salvage_stock_available[i]
            + 0.18 * vehicle_age_yrs[i]
            - 0.015 * salvage_distance_miles[i]
            + (0.7 if part_grade[i] == "A" else 0.1 if part_grade[i] == "B" else -1.1)
            + (0.45 if site_type[i] == "Solus_Owned" else -0.15)
            + 0.08 * (repair_sla_days[i] - 7)
        )
        prob = 1 / (1 + np.exp(-logit))
        adopted = int(rng.random() < prob)

        records.append({
            "claim_id": f"CLM-{100000 + i}",
            "part_category": chosen_parts[i],
            "vehicle_age_yrs": vehicle_age_yrs[i],
            "salvage_stock_available": salvage_stock_available[i],
            "salvage_distance_miles": salvage_distance_miles[i],
            "part_grade": part_grade[i],
            "repair_sla_days": repair_sla_days[i],
            "site_type": site_type[i],
            "oem_cost_gbp": p["oem_cost"],
            "recycled_cost_gbp": p["recycled_cost"],
            "oem_co2e_kg": p["oem_co2"],
            "recycled_co2e_kg": total_recycled_co2,
            "weight_kg": p["weight_kg"],
            "recycled_part_adopted": adopted,
        })

    df = pd.DataFrame(records)
    df["potential_cost_saving_gbp"] = df["oem_cost_gbp"] - df["recycled_cost_gbp"]
    df["potential_co2_saving_kg"] = (df["oem_co2e_kg"] - df["recycled_co2e_kg"]).round(2)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("data/motor_claims_sample.csv", index=False)
    print(f"Saved {len(df)} records. Overall green-part adoption rate: {df['recycled_part_adopted'].mean():.1%}")
