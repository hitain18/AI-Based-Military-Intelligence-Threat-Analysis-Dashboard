"""
generate_dataset.py
--------------------
Generates a realistic SYNTHETIC military/security incident dataset for the
AI-Based Military Intelligence and Threat Analysis Dashboard.

IMPORTANT: This dataset is entirely synthetic. No classified, confidential,
or restricted military data is used or represented. All values are produced
using randomized, statistically-plausible generation logic for academic
demonstration purposes only.

Run:
    python generate_dataset.py
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

N_RECORDS = 20000

# ----------------------------------------------------------------------
# Reference lookup pools
# ----------------------------------------------------------------------
COUNTRIES = {
    "Afghanistan": "South Asia", "Iraq": "Middle East", "Syria": "Middle East",
    "Yemen": "Middle East", "Somalia": "East Africa", "Nigeria": "West Africa",
    "Pakistan": "South Asia", "India": "South Asia", "Mali": "West Africa",
    "Libya": "North Africa", "Ukraine": "Eastern Europe", "Sudan": "East Africa",
    "Myanmar": "Southeast Asia", "Philippines": "Southeast Asia",
    "Colombia": "South America", "Mexico": "North America",
    "DR Congo": "Central Africa", "Ethiopia": "East Africa",
    "Israel": "Middle East", "Lebanon": "Middle East",
    "Egypt": "North Africa", "Turkey": "Middle East",
    "Kenya": "East Africa", "Niger": "West Africa",
    "Burkina Faso": "West Africa", "Chad": "Central Africa",
    "South Sudan": "East Africa", "Cameroon": "Central Africa",
    "Bangladesh": "South Asia", "Sri Lanka": "South Asia",
}

ATTACK_TYPES = [
    "Armed Assault", "Bombing/Explosion", "Ambush", "Sniper Attack",
    "IED Attack", "Kidnapping", "Assassination", "Cyber Attack",
    "Artillery Strike", "Airstrike", "Naval Skirmish", "Sabotage",
    "Hostage Taking", "Suicide Attack", "Drone Strike",
]

TARGET_TYPES = [
    "Military Base", "Civilian Population", "Government Facility",
    "Police Force", "Infrastructure", "Border Checkpoint",
    "Transportation Hub", "Diplomatic Mission", "Educational Institution",
    "Religious Site", "Energy Facility", "Communication Network",
]

WEAPON_TYPES = [
    "Firearms", "Explosives", "Artillery", "Improvised Explosive Device",
    "Chemical Agent (Simulated)", "Drone/UAV", "Cyber Tools",
    "Melee Weapons", "Vehicle-Borne Device", "Rocket-Propelled Grenade",
    "Landmine", "Incendiary Device",
]

THREAT_SOURCES = [
    "Insurgent Group", "State Actor", "Non-State Militia", "Lone Actor",
    "Organized Crime Network", "Unknown", "Separatist Movement",
    "Extremist Cell", "Foreign-Backed Force",
]

WEATHER_CONDITIONS = ["Clear", "Rain", "Fog", "Storm", "Snow", "Extreme Heat", "Overcast"]

INTEL_RELIABILITY = ["A - Confirmed", "B - Probably True", "C - Possibly True",
                      "D - Doubtful", "E - Unreliable", "F - Cannot Be Judged"]

# ----------------------------------------------------------------------
# Helper generators
# ----------------------------------------------------------------------

def random_date(start_year=2015, end_year=2025):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = end - start
    random_days = random.randint(0, delta.days)
    return start + timedelta(days=random_days)


def country_coordinates():
    """Rough bounding-box lat/lon sampling per region for map plausibility."""
    region_bounds = {
        "South Asia": (5, 38, 60, 95),
        "Middle East": (12, 42, 25, 63),
        "East Africa": (-12, 18, 22, 51),
        "West Africa": (4, 25, -17, 15),
        "North Africa": (14, 37, -17, 36),
        "Eastern Europe": (44, 52, 22, 40),
        "Southeast Asia": (-10, 21, 92, 141),
        "South America": (-33, 12, -81, -34),
        "North America": (14, 33, -118, -86),
        "Central Africa": (-13, 15, 8, 31),
    }
    return region_bounds


REGION_BOUNDS = country_coordinates()


def sample_lat_lon(region):
    lat_min, lat_max, lon_min, lon_max = REGION_BOUNDS[region]
    lat = round(np.random.uniform(lat_min, lat_max), 4)
    lon = round(np.random.uniform(lon_min, lon_max), 4)
    return lat, lon


def compute_threat_level(row):
    """
    Deterministic-ish scoring function that blends multiple risk factors
    into a threat score, then buckets it into Low / Medium / High.
    This creates a learnable signal for the ML models rather than pure noise.
    """
    score = 0.0

    score += row["Casualties"] * 1.8
    score += row["Civilian_Casualties"] * 1.2
    score += row["Military_Casualties"] * 1.5
    score += row["Infrastructure_Damage"] * 0.35
    score += row["Previous_Attacks"] * 0.9
    score += row["Border_Activity"] * 4.0
    score += row["Cyber_Involvement"] * 3.0
    score += (100 - row["Response_Time"]) * 0.15
    score += row["Strategic_Value"] * 0.4
    score += row["Economic_Importance"] * 0.25
    score += row["Population_Density"] * 0.0008

    reliability_weight = {
        "A - Confirmed": 8, "B - Probably True": 6, "C - Possibly True": 3,
        "D - Doubtful": 0, "E - Unreliable": -3, "F - Cannot Be Judged": -1,
    }
    score += reliability_weight[row["Intel_Reliability"]]

    high_risk_attacks = {"Suicide Attack", "IED Attack", "Bombing/Explosion",
                          "Airstrike", "Drone Strike", "Sniper Attack"}
    if row["Attack_Type"] in high_risk_attacks:
        score += 12

    high_risk_weapons = {"Chemical Agent (Simulated)", "Artillery",
                          "Vehicle-Borne Device", "Explosives"}
    if row["Weapon_Type"] in high_risk_weapons:
        score += 10

    # add noise for realism
    score += np.random.normal(0, 6)

    return max(score, 0)


# ----------------------------------------------------------------------
# Main generation loop
# ----------------------------------------------------------------------
records = []
country_list = list(COUNTRIES.keys())

for i in range(1, N_RECORDS + 1):
    country = random.choice(country_list)
    region = COUNTRIES[country]
    lat, lon = sample_lat_lon(region)
    date = random_date()

    attack_type = random.choice(ATTACK_TYPES)
    target_type = random.choice(TARGET_TYPES)
    weapon_type = random.choice(WEAPON_TYPES)
    threat_source = random.choice(THREAT_SOURCES)
    weather = random.choice(WEATHER_CONDITIONS)
    intel_reliability = random.choice(INTEL_RELIABILITY)

    casualties = int(np.random.exponential(scale=6))
    civilian_casualties = int(min(casualties, np.random.exponential(scale=3)))
    military_casualties = max(0, casualties - civilian_casualties)

    infrastructure_damage = int(np.clip(np.random.exponential(scale=25), 0, 100))
    previous_attacks = int(np.random.poisson(lam=3))
    border_activity = np.random.choice([0, 1], p=[0.7, 0.3])
    cyber_involvement = np.random.choice([0, 1], p=[0.85, 0.15])
    response_time = round(np.random.uniform(2, 120), 1)  # minutes
    population_density = int(np.random.uniform(50, 15000))
    economic_importance = int(np.random.uniform(1, 100))
    strategic_value = int(np.random.uniform(1, 100))

    row = {
        "Incident_ID": f"INC-{i:06d}",
        "Country": country,
        "Region": region,
        "Latitude": lat,
        "Longitude": lon,
        "Date": date.strftime("%Y-%m-%d"),
        "Attack_Type": attack_type,
        "Target_Type": target_type,
        "Weapon_Type": weapon_type,
        "Casualties": casualties,
        "Civilian_Casualties": civilian_casualties,
        "Military_Casualties": military_casualties,
        "Infrastructure_Damage": infrastructure_damage,
        "Intel_Reliability": intel_reliability,
        "Previous_Attacks": previous_attacks,
        "Border_Activity": border_activity,
        "Cyber_Involvement": cyber_involvement,
        "Threat_Source": threat_source,
        "Response_Time": response_time,
        "Weather": weather,
        "Population_Density": population_density,
        "Economic_Importance": economic_importance,
        "Strategic_Value": strategic_value,
    }

    row["Threat_Score_Raw"] = compute_threat_level(row)
    records.append(row)

df = pd.DataFrame(records)

# ----------------------------------------------------------------------
# Bucket raw scores into Low / Medium / High using quantiles
# so the classes are reasonably balanced.
# ----------------------------------------------------------------------
q1 = df["Threat_Score_Raw"].quantile(0.40)
q2 = df["Threat_Score_Raw"].quantile(0.75)


def bucket(score):
    if score <= q1:
        return "Low"
    elif score <= q2:
        return "Medium"
    else:
        return "High"


df["Threat_Level"] = df["Threat_Score_Raw"].apply(bucket)
df.drop(columns=["Threat_Score_Raw"], inplace=True)

# ----------------------------------------------------------------------
# Inject a small amount of missing data for realism (to be handled by
# the preprocessing pipeline).
# ----------------------------------------------------------------------
for col in ["Weather", "Intel_Reliability", "Response_Time", "Population_Density"]:
    mask = np.random.rand(len(df)) < 0.02
    df.loc[mask, col] = np.nan

# Shuffle rows
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

df.to_csv("dataset/incidents.csv", index=False)

print(f"Synthetic dataset generated: {len(df)} records")
print(df["Threat_Level"].value_counts())
print("Saved to dataset/incidents.csv")
