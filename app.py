"""
app.py
-------
AI-Based Military Intelligence and Threat Analysis Dashboard.

A Streamlit application for exploring synthetic security-incident data,
visualizing patterns, and predicting the threat level of new incidents
using a trained machine learning model.

Run:
    streamlit run app.py

NOTE: This project uses only synthetic / publicly-derived data for
academic demonstration. No classified or restricted information is
represented anywhere in this application.
"""

import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    THREAT_COLORS,
    THREAT_ORDER,
    artifacts_ready,
    compute_anomalies,
    country_risk_ranking,
    fmt_number,
    get_recommendation,
    load_data,
    load_metrics,
    predict_incident,
    threat_badge,
)

# ======================================================================
# PAGE CONFIG & GLOBAL STYLE
# ======================================================================
st.set_page_config(
    page_title="AI Military Intelligence Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
:root {
    --bg-primary: #0a0e14;
    --bg-secondary: #111823;
    --bg-card: #151d29;
    --accent-gold: #c9a227;
    --accent-green: #2ECC71;
    --accent-amber: #F5B041;
    --accent-red: #E74C3C;
    --text-primary: #E8EDF2;
    --text-muted: #8B98A9;
    --border-col: #223044;
}

.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

section[data-testid="stSidebar"] {
    background-color: var(--bg-secondary);
    border-right: 1px solid var(--border-col);
}

h1, h2, h3, h4 {
    color: var(--text-primary) !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
    letter-spacing: 0.3px;
}

.app-header {
    padding: 1.2rem 1.6rem;
    background: linear-gradient(135deg, #111823 0%, #1a2433 100%);
    border: 1px solid var(--border-col);
    border-left: 4px solid var(--accent-gold);
    border-radius: 6px;
    margin-bottom: 1.4rem;
}
.app-header h1 {
    margin: 0;
    font-size: 1.55rem;
}
.app-header p {
    margin: 0.2rem 0 0 0;
    color: var(--text-muted);
    font-size: 0.9rem;
}

.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-col);
    border-radius: 8px;
    padding: 1rem 1.2rem;
    text-align: left;
}
.metric-card .label {
    color: var(--text-muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}
.metric-card .value {
    font-size: 1.7rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 0.15rem;
}
.metric-card .delta {
    font-size: 0.78rem;
    margin-top: 0.2rem;
}

.section-title {
    border-left: 3px solid var(--accent-gold);
    padding-left: 0.6rem;
    margin: 1.4rem 0 0.8rem 0;
    font-weight: 600;
    color: var(--text-primary);
}

.intel-box {
    background: var(--bg-card);
    border: 1px solid var(--border-col);
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    line-height: 1.65;
}

div[data-testid="stMetricValue"] {
    color: var(--text-primary);
}

.stButton>button {
    background-color: var(--accent-gold);
    color: #0a0e14;
    font-weight: 600;
    border: none;
    border-radius: 6px;
}
.stButton>button:hover {
    background-color: #e0b830;
    color: #0a0e14;
}

.badge-row { display: flex; gap: 0.4rem; flex-wrap: wrap; }

footer {visibility: hidden;}
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(0,0,0,0)"


def style_fig(fig, height=420):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=CHART_BG,
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        font=dict(color="#E8EDF2"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# ======================================================================
# GUARD: ensure data/model artifacts exist
# ======================================================================
if not artifacts_ready():
    st.markdown(
        """
        <div class="app-header">
            <h1>🛰️ AI Military Intelligence Dashboard</h1>
            <p>Setup required</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(
        "Required data/model files were not found. Please run the following "
        "commands from the project root before launching the dashboard:"
    )
    st.code("python generate_dataset.py\npython train_model.py", language="bash")
    st.stop()

df = load_data()
metrics = load_metrics()

# ======================================================================
# SIDEBAR NAVIGATION
# ======================================================================
with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 0.6rem 0 1.2rem 0;'>
            <div style='font-size:2.2rem;'>🛰️</div>
            <div style='font-weight:700; font-size:1.05rem; color:#E8EDF2;'>
                INTEL COMMAND
            </div>
            <div style='color:#8B98A9; font-size:0.75rem; letter-spacing:1px;'>
                THREAT ANALYSIS SYSTEM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "📊 Dashboard",
            "🔎 Data Explorer",
            "📈 Visual Analytics",
            "🎯 Threat Prediction",
            "📄 Intelligence Report",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption(f"Records loaded: **{fmt_number(len(df))}**")
    if metrics:
        st.caption(f"Active model: **{metrics.get('best_model', 'N/A')}**")
    st.caption(f"System date: {datetime.date.today().strftime('%d %b %Y')}")
    st.markdown("---")
    st.caption(
        "⚠️ Academic demo only. All data is synthetic. "
        "No classified information is used."
    )


# ======================================================================
# PAGE 1: DASHBOARD
# ======================================================================
def page_dashboard():
    st.markdown(
        """
        <div class="app-header">
            <h1>🛰️ AI Military Intelligence &amp; Threat Analysis Dashboard</h1>
            <p>Real-time synthetic incident monitoring and predictive threat assessment</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_incidents = len(df)
    avg_casualties = df["Casualties"].mean()
    high_threat_pct = (df["Threat_Level"] == "High").mean() * 100
    countries_covered = df["Country"].nunique()

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, delta in zip(
        [c1, c2, c3, c4],
        ["Total Incidents", "Avg. Casualties / Incident", "High Threat Rate", "Countries Monitored"],
        [fmt_number(total_incidents), f"{avg_casualties:.1f}", f"{high_threat_pct:.1f}%", fmt_number(countries_covered)],
        ["+ live feed", "rolling avg.", "of all incidents", "active regions"],
    ):
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
                <div class="delta" style="color:#8B98A9;">{delta}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div class='section-title'>Threat Level Distribution</div>", unsafe_allow_html=True)
    col_a, col_b = st.columns([1.1, 1.4])

    with col_a:
        threat_counts = df["Threat_Level"].value_counts().reindex(THREAT_ORDER)
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=threat_counts.index,
                    values=threat_counts.values,
                    hole=0.55,
                    marker=dict(colors=[THREAT_COLORS[t] for t in threat_counts.index]),
                    textinfo="label+percent",
                )
            ]
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)

    with col_b:
        top_countries = df["Country"].value_counts().head(10).sort_values()
        fig2 = px.bar(
            x=top_countries.values,
            y=top_countries.index,
            orientation="h",
            labels={"x": "Incidents", "y": ""},
            color=top_countries.values,
            color_continuous_scale="Oranges",
        )
        fig2.update_layout(coloraxis_showscale=False, title="Top 10 Countries by Incident Count")
        st.plotly_chart(style_fig(fig2, 340), use_container_width=True)

    st.markdown("<div class='section-title'>Recent Incidents</div>", unsafe_allow_html=True)
    recent = df.sort_values("Date", ascending=False).head(8)[
        ["Incident_ID", "Date", "Country", "Attack_Type", "Casualties", "Threat_Level"]
    ].copy()
    recent["Threat_Level"] = recent["Threat_Level"].apply(threat_badge)
    st.write(
        recent.to_html(escape=False, index=False),
        unsafe_allow_html=True,
    )


# ======================================================================
# PAGE 2: DATA EXPLORER
# ======================================================================
def page_explorer():
    st.markdown("## 🔎 Data Explorer")
    st.caption("Search, filter, and export the full incident dataset.")

    with st.expander("Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        countries = f1.multiselect("Country", sorted(df["Country"].unique()))
        attack_types = f2.multiselect("Attack Type", sorted(df["Attack_Type"].unique()))
        threat_levels = f3.multiselect("Threat Level", THREAT_ORDER)
        search_term = f4.text_input("Search (any field)")

        d1, d2 = st.columns(2)
        min_date = df["Date"].min().date()
        max_date = df["Date"].max().date()
        date_range = d1.date_input("Date range", (min_date, max_date), min_value=min_date, max_value=max_date)
        sort_col = d2.selectbox("Sort by", ["Date", "Casualties", "Threat_Level", "Country"])

    filtered = df.copy()
    if countries:
        filtered = filtered[filtered["Country"].isin(countries)]
    if attack_types:
        filtered = filtered[filtered["Attack_Type"].isin(attack_types)]
    if threat_levels:
        filtered = filtered[filtered["Threat_Level"].isin(threat_levels)]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        filtered = filtered[
            (filtered["Date"].dt.date >= start) & (filtered["Date"].dt.date <= end)
        ]
    if search_term:
        mask = filtered.astype(str).apply(
            lambda row: row.str.contains(search_term, case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    filtered = filtered.sort_values(sort_col, ascending=(sort_col == "Country"))

    st.markdown(f"**{fmt_number(len(filtered))}** records match your filters")
    st.dataframe(filtered, use_container_width=True, height=460)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download filtered results as CSV",
        data=csv_bytes,
        file_name="filtered_incidents.csv",
        mime="text/csv",
    )


# ======================================================================
# PAGE 3: VISUAL ANALYTICS
# ======================================================================
def page_analytics():
    st.markdown("## 📈 Visual Analytics")
    st.caption("Deep-dive charts across attack types, weapons, geography, and time.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Attacks & Weapons", "Geography", "Trends Over Time", "Correlations"]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            counts = df["Attack_Type"].value_counts()
            fig = px.bar(x=counts.values, y=counts.index, orientation="h",
                         labels={"x": "Count", "y": ""}, color=counts.values,
                         color_continuous_scale="Reds", title="Attack Type Frequency")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig), use_container_width=True)
        with c2:
            counts = df["Weapon_Type"].value_counts()
            fig = px.pie(values=counts.values, names=counts.index, hole=0.4,
                         title="Weapon Type Share")
            st.plotly_chart(style_fig(fig), use_container_width=True)

        fig = px.treemap(
            df, path=["Region", "Country", "Attack_Type"], values="Casualties",
            color="Casualties", color_continuous_scale="Oranges",
            title="Casualties by Region → Country → Attack Type",
        )
        st.plotly_chart(style_fig(fig, 520), use_container_width=True)

    with tab2:
        c1, c2 = st.columns([1.3, 1])
        with c1:
            map_df = df.sample(min(3000, len(df)), random_state=1)
            fig = px.scatter_geo(
                map_df, lat="Latitude", lon="Longitude", color="Threat_Level",
                color_discrete_map=THREAT_COLORS, hover_name="Country",
                hover_data=["Attack_Type", "Casualties"], opacity=0.7,
                category_orders={"Threat_Level": THREAT_ORDER},
                title="Global Incident Map",
            )
            fig.update_geos(bgcolor="rgba(0,0,0,0)", showcountries=True,
                             countrycolor="#223044", landcolor="#151d29",
                             oceancolor="#0a0e14", showocean=True)
            st.plotly_chart(style_fig(fig, 520), use_container_width=True)
        with c2:
            ranking = country_risk_ranking(df).head(12)
            fig = px.bar(
                ranking, x="Risk_Index", y="Country", orientation="h",
                color="Risk_Index", color_continuous_scale="Reds",
                title="Top 12 Countries by Risk Index",
            )
            fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig, 520), use_container_width=True)

    with tab3:
        ts = df.copy()
        ts["YearMonth"] = ts["Date"].dt.to_period("M").dt.to_timestamp()
        monthly = ts.groupby(["YearMonth", "Threat_Level"]).size().reset_index(name="Count")
        fig = px.area(
            monthly, x="YearMonth", y="Count", color="Threat_Level",
            color_discrete_map=THREAT_COLORS,
            category_orders={"Threat_Level": THREAT_ORDER},
            title="Incident Volume Over Time by Threat Level",
        )
        st.plotly_chart(style_fig(fig, 460), use_container_width=True)

        monthly_cas = ts.groupby("YearMonth")["Casualties"].sum().reset_index()
        fig2 = px.line(monthly_cas, x="YearMonth", y="Casualties", markers=True,
                       title="Total Casualties Trend")
        fig2.update_traces(line_color="#E74C3C")
        st.plotly_chart(style_fig(fig2, 380), use_container_width=True)

    with tab4:
        numeric_cols = [
            "Casualties", "Civilian_Casualties", "Military_Casualties",
            "Infrastructure_Damage", "Previous_Attacks", "Response_Time",
            "Population_Density", "Economic_Importance", "Strategic_Value",
        ]
        corr = df[numeric_cols].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="Correlation Matrix — Numeric Features",
        )
        st.plotly_chart(style_fig(fig, 560), use_container_width=True)

        fig2 = px.scatter(
            df.sample(min(2500, len(df)), random_state=1),
            x="Response_Time", y="Casualties", color="Threat_Level",
            color_discrete_map=THREAT_COLORS,
            category_orders={"Threat_Level": THREAT_ORDER},
            opacity=0.6, title="Response Time vs. Casualties",
        )
        st.plotly_chart(style_fig(fig2, 420), use_container_width=True)


# ======================================================================
# PAGE 4: THREAT PREDICTION
# ======================================================================
def page_prediction():
    st.markdown("## 🎯 Threat Prediction")
    st.caption("Enter incident parameters to generate a live AI threat assessment.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            country = st.selectbox("Country", sorted(df["Country"].unique()))
            region = df.loc[df["Country"] == country, "Region"].iloc[0]
            st.text_input("Region (auto)", value=region, disabled=True)
            attack_type = st.selectbox("Attack Type", sorted(df["Attack_Type"].unique()))
            target_type = st.selectbox("Target Type", sorted(df["Target_Type"].unique()))
            weapon_type = st.selectbox("Weapon Type", sorted(df["Weapon_Type"].unique()))

        with c2:
            threat_source = st.selectbox("Threat Source", sorted(df["Threat_Source"].unique()))
            intel_reliability = st.selectbox("Intel Reliability", sorted(df["Intel_Reliability"].unique()))
            weather = st.selectbox("Weather", sorted(df["Weather"].unique()))
            casualties = st.number_input("Casualties", 0, 500, 3)
            civilian_casualties = st.number_input("Civilian Casualties", 0, 500, 1)
            military_casualties = st.number_input("Military Casualties", 0, 500, 1)

        with c3:
            infrastructure_damage = st.slider("Infrastructure Damage (0-100)", 0, 100, 20)
            previous_attacks = st.number_input("Previous Attacks (area history)", 0, 100, 2)
            response_time = st.slider("Response Time (minutes)", 2, 120, 30)
            population_density = st.number_input("Population Density (per km²)", 0, 20000, 2000)
            economic_importance = st.slider("Economic Importance (0-100)", 0, 100, 40)
            strategic_value = st.slider("Strategic Value (0-100)", 0, 100, 50)

        c4, c5 = st.columns(2)
        border_activity = c4.checkbox("Border Activity Detected")
        cyber_involvement = c5.checkbox("Cyber Involvement Detected")

        incident_date = st.date_input("Incident Date", datetime.date.today())

        submitted = st.form_submit_button("🎯 Run Threat Assessment", use_container_width=True)

    if submitted:
        lat = df.loc[df["Country"] == country, "Latitude"].mean()
        lon = df.loc[df["Country"] == country, "Longitude"].mean()

        input_dict = {
            "Country": country,
            "Region": region,
            "Latitude": lat,
            "Longitude": lon,
            "Date": incident_date.strftime("%Y-%m-%d"),
            "Attack_Type": attack_type,
            "Target_Type": target_type,
            "Weapon_Type": weapon_type,
            "Casualties": casualties,
            "Civilian_Casualties": civilian_casualties,
            "Military_Casualties": military_casualties,
            "Infrastructure_Damage": infrastructure_damage,
            "Intel_Reliability": intel_reliability,
            "Previous_Attacks": previous_attacks,
            "Border_Activity": int(border_activity),
            "Cyber_Involvement": int(cyber_involvement),
            "Threat_Source": threat_source,
            "Response_Time": response_time,
            "Weather": weather,
            "Population_Density": population_density,
            "Economic_Importance": economic_importance,
            "Strategic_Value": strategic_value,
        }

        result = predict_incident(input_dict)
        predicted_label = result["predicted_label"]
        confidence = result["confidence"]
        risk_score = result["risk_score"]
        probs = result["probabilities"]

        st.markdown("---")
        r1, r2, r3 = st.columns([1, 1, 1.4])

        with r1:
            st.markdown("<div class='section-title'>Predicted Threat Level</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:2.4rem; font-weight:800; color:{THREAT_COLORS[predicted_label]};'>"
                f"{predicted_label}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"Confidence: **{confidence:.1f}%**")

        with r2:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=risk_score,
                    title={"text": "Risk Score / 100"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": THREAT_COLORS[predicted_label]},
                        "steps": [
                            {"range": [0, 40], "color": "#1c2b1c"},
                            {"range": [40, 70], "color": "#332a14"},
                            {"range": [70, 100], "color": "#331616"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_fig(fig, 260), use_container_width=True)

        with r3:
            prob_df = pd.DataFrame(
                {"Threat_Level": list(probs.keys()), "Probability": list(probs.values())}
            )
            prob_df["Threat_Level"] = pd.Categorical(prob_df["Threat_Level"], THREAT_ORDER)
            prob_df = prob_df.sort_values("Threat_Level")
            fig2 = px.bar(
                prob_df, x="Threat_Level", y="Probability", color="Threat_Level",
                color_discrete_map=THREAT_COLORS, text_auto=".1f",
                title="Class Probabilities (%)",
            )
            fig2.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig2, 260), use_container_width=True)

        st.markdown("<div class='section-title'>Suggested Security Recommendations</div>", unsafe_allow_html=True)
        recs = get_recommendation(predicted_label, risk_score, input_dict)
        rec_html = "".join([f"<li style='margin-bottom:0.4rem;'>{r}</li>" for r in recs])
        st.markdown(f"<div class='intel-box'><ul>{rec_html}</ul></div>", unsafe_allow_html=True)


# ======================================================================
# PAGE 5: INTELLIGENCE REPORT
# ======================================================================
def page_report():
    st.markdown("## 📄 Intelligence Report")
    st.caption("Auto-generated summary based on the current dataset.")

    total = len(df)
    high = (df["Threat_Level"] == "High").sum()
    medium = (df["Threat_Level"] == "Medium").sum()
    low = (df["Threat_Level"] == "Low").sum()
    top_country = df["Country"].value_counts().idxmax()
    top_attack = df["Attack_Type"].value_counts().idxmax()
    top_weapon = df["Weapon_Type"].value_counts().idxmax()
    total_casualties = int(df["Casualties"].sum())
    avg_response = df["Response_Time"].mean()
    anomalies = compute_anomalies(df)
    ranking = country_risk_ranking(df)

    report_date = datetime.date.today().strftime("%d %B %Y")

    report_text = f"""
**CLASSIFICATION: UNCLASSIFIED — ACADEMIC SIMULATION**

**Date of Report:** {report_date}
**Prepared by:** AI Military Intelligence Dashboard (Automated)

---

**1. Executive Summary**

Analysis of {fmt_number(total)} recorded incidents across {df['Country'].nunique()} countries indicates
that **{high} incidents ({high/total*100:.1f}%)** were classified as **High** threat level,
**{medium} ({medium/total*100:.1f}%)** as **Medium**, and **{low} ({low/total*100:.1f}%)** as **Low**.
Total recorded casualties across the dataset stand at **{fmt_number(total_casualties)}**,
with an average emergency response time of **{avg_response:.1f} minutes**.

**2. Key Observations**

- The country with the highest incident volume is **{top_country}**.
- The most frequently observed attack methodology is **{top_attack}**.
- The most commonly employed weapon category is **{top_weapon}**.
- **{len(anomalies)}** incidents were flagged as statistical casualty anomalies (Z-score ≥ 2.5),
  warranting individual review.
- The top-ranked country by composite Risk Index is **{ranking.iloc[0]['Country']}**
  (Risk Index: {ranking.iloc[0]['Risk_Index']}).

**3. Threat Assessment Model Performance**
"""
    st.markdown(report_text)

    if metrics:
        best_model = metrics.get("best_model", "N/A")
        comp = metrics.get("model_comparison", {})
        best_acc = comp.get(best_model, {}).get("accuracy")
        best_f1 = comp.get(best_model, {}).get("f1_weighted")
        acc_txt = f"{best_acc*100:.2f}%" if best_acc else "N/A"
        f1_txt = f"{best_f1:.3f}" if best_f1 else "N/A"
        st.markdown(
            f"""
The active predictive model is **{best_model}**, achieving a test-set accuracy of
**{acc_txt}** and a weighted F1-score of **{f1_txt}**. This model was automatically
selected from a comparison of Random Forest, Gradient Boosting, Decision Tree,
Logistic Regression{"" if not metrics.get("xgboost_available") else ", and XGBoost"} classifiers.
"""
        )

        comp_df = pd.DataFrame(comp).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(comp_df, use_container_width=True)

    st.markdown("**4. Country Risk Ranking (Top 10)**")
    st.dataframe(ranking.head(10), use_container_width=True)

    st.markdown("**5. Anomalous Incidents Requiring Review**")
    if len(anomalies):
        st.dataframe(
            anomalies[["Incident_ID", "Country", "Date", "Attack_Type", "Casualties", "Threat_Level"]].head(15),
            use_container_width=True,
        )
    else:
        st.info("No statistically anomalous incidents detected in the current dataset.")

    st.markdown("---")
    full_report = report_text
    if metrics:
        full_report += (
            f"\n\nActive model: {metrics.get('best_model')}, "
            f"accuracy: {acc_txt}, F1: {f1_txt}\n\n"
        )
    full_report += "\n**Top 10 Country Risk Ranking**\n" + ranking.head(10).to_string()

    st.download_button(
        "⬇ Export Full Report (TXT)",
        data=full_report,
        file_name=f"intelligence_report_{datetime.date.today().isoformat()}.txt",
        mime="text/plain",
    )


# ======================================================================
# ROUTER
# ======================================================================
PAGES = {
    "📊 Dashboard": page_dashboard,
    "🔎 Data Explorer": page_explorer,
    "📈 Visual Analytics": page_analytics,
    "🎯 Threat Prediction": page_prediction,
    "📄 Intelligence Report": page_report,
}

PAGES[page]()
