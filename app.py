import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="EstateIQ | House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f3f6fc;
}

.main .block-container {
    max-width: 1400px;
    padding: 2rem 2.5rem 3rem 2.5rem;
}

/* HERO */

.hero-box {
    background: linear-gradient(120deg, #101c35, #173c70, #2765a8);
    max-width: 1050px;
    margin: 0 auto 25px auto;
    padding: 26px 35px;
    border-radius: 18px;
    color: white;
    box-shadow: 0 8px 22px rgba(16,39,76,0.18);
}
.hero-tag {
    color: #f4c76b;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero-title {
    color: white !important;
    font-size: 40px;
    font-weight: 800;
    margin: 15px 0;
}

.hero-text {
    color: #e5edff !important;
    font-size: 16px;
}

/* HEADINGS */

.section-heading {
    font-size: 23px;
    font-weight: 800;
    color: #142c4d;
    margin-top: 28px;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #718096;
    font-size: 13px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

.metric-card {
    background: #ffffff;
    border: 1px solid #dce6f5;
    border-radius: 18px;
    padding: 23px;
    min-height: 150px;
    box-shadow: 0 6px 18px rgba(25,55,100,0.07);
}

.metric-icon {
    font-size: 29px;
}

.metric-label {
    color: #64748b !important;
    font-size: 12px;
    font-weight: 700;
    margin-top: 12px;
    letter-spacing: 1px;
}

.metric-value {
    color: #173c70 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-description {
    color: #159b76 !important;
    font-size: 12px;
    font-weight: 600;
    margin-top: 5px;
}

/* INPUT LABELS */

label {
    color: #29415f !important;
    font-weight: 600 !important;
}

/* BUTTON */

div.stButton > button {
    background: linear-gradient(100deg, #173c70, #2874bd);
    color: white !important;
    border: none;
    border-radius: 13px;
    height: 58px;
    font-size: 17px;
    font-weight: 800;
    box-shadow: 0 7px 18px rgba(30,80,140,0.20);
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #102c55, #1d5c9c);
    color: white !important;
}

/* RESULT CARD */

.result-card {
    background: linear-gradient(120deg, #056747, #07966d);
    border: 2px solid #a7f3d0;
    max-width: 1050px;
    margin: 25px auto;
    padding: 25px 20px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 8px 22px rgba(5,103,71,0.18);
}

.result-label {
    color: #d1fae5 !important;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.result-price {
    color: #ffffff !important;
    font-size: 36px;
    font-weight: 800;
    margin: 10px 0;
    line-height: 1.3;
}

.result-note {
    color: #ecfdf5 !important;
    font-size: 13px;
}

/* SUMMARY CARDS */

.summary-card {
    background: #ffffff;
    border: 1px solid #dbe5f2;
    border-left: 5px solid #2874bd;
    border-radius: 15px;
    padding: 20px;
    min-height: 112px;
    margin-bottom: 15px;
    box-shadow: 0 5px 16px rgba(20,40,75,0.06);
}

.summary-label {
    color: #64748b !important;
    font-size: 13px;
    font-weight: 600;
    margin-bottom: 12px;
}

.summary-value {
    color: #173c70 !important;
    font-size: 25px;
    font-weight: 800;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #10243f;
}

section[data-testid="stSidebar"] * {
    color: white;
}

section[data-testid="stSidebar"] .stMetric {
    background: #1a365a;
    border-radius: 12px;
    padding: 12px;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 30px 10px;
    color: #718096;
    font-size: 13px;
    border-top: 1px solid #dce4ef;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("house_price_prediction_bundle.pkl")


try:
    bundle = load_model()

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    defaults = bundle["defaults"]
    feature_names = bundle["feature_names"]
    neighborhood_values = bundle["neighborhood_values"]

except Exception as e:
    st.error("Unable to load Model Bundle.")
    st.exception(e)
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# 🏡 EstateIQ")
    st.caption("SMART REAL ESTATE ANALYTICS")

    st.markdown("---")

    st.markdown("### 🤖 Model Information")
    st.success("Gradient Boosting Regressor")

    st.markdown("### 📊 Model Performance")

    st.metric("R² Score", "89.07%")
    st.metric("RMSE", "$28,952")

    st.markdown("---")

    st.markdown("### 📌 Project Details")

    st.write("**Domain:** Real Estate")
    st.write("**Dataset:** Ames Housing")
    st.write("**Total Records:** 1460")
    st.write("**Input Features:** 79")

    st.markdown("---")

    st.caption("Machine Learning Powered")
    st.caption("Developed with Python & Streamlit")


# =====================================================
# HERO HEADER
# =====================================================

st.html("""
<div class="hero-box">
    <div class="hero-tag">PREMIUM REAL ESTATE ANALYTICS</div>
    <h1>🏡 Find Your Dream Home</h1>
    <p>
        Discover the estimated market value of your property
        with intelligent Machine Learning technology.
    </p>
    <p>
        🏡 Smart Insights &nbsp; | &nbsp;
        📊 Data Driven &nbsp; | &nbsp;
        🤖 AI Powered
    </p>
</div>
""")

# =====================================================
# DASHBOARD METRICS
# =====================================================

st.markdown("""
<div class="section-heading">📊 Project Overview</div>
<div class="section-subtitle">
Key statistics and machine learning model performance.
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">🏘️</div>
        <div class="metric-label">DATASET SIZE</div>
        <div class="metric-value">1,460</div>
        <div class="metric-description">House Records</div>
    </div>
    """, unsafe_allow_html=True)

with m2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">🎯</div>
        <div class="metric-label">MODEL R² SCORE</div>
        <div class="metric-value">89.07%</div>
        <div class="metric-description">Model Performance</div>
    </div>
    """, unsafe_allow_html=True)

with m3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-icon">🤖</div>
        <div class="metric-label">ML ALGORITHM</div>
        <div class="metric-value" style="font-size:23px;">
            Gradient Boosting
        </div>
        <div class="metric-description">Selected Model</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# PROPERTY INFORMATION
# =====================================================

st.markdown("""
<div class="section-heading">🏠 Property Information</div>
<div class="section-subtitle">
Enter the basic details of the property you want to evaluate.
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    overall_quality = st.slider(
        "⭐ Overall House Quality",
        1, 10, 7
    )

with c2:
    living_area = st.number_input(
        "📐 Living Area (sq ft)",
        300, 6000, 1500, 50
    )

with c3:
    lot_area = st.number_input(
        "🌳 Lot Area (sq ft)",
        500, 100000, 8000, 100
    )


# =====================================================
# ROOMS AND FACILITIES
# =====================================================

st.markdown("""
<div class="section-heading">🛏️ Rooms & Facilities</div>
<div class="section-subtitle">
Configure the rooms and facilities available in your property.
</div>
""", unsafe_allow_html=True)

c4, c5, c6 = st.columns(3)

with c4:
    bedrooms = st.number_input(
        "🛏️ Bedrooms",
        0, 10, 3
    )

with c5:
    bathrooms = st.number_input(
        "🚿 Full Bathrooms",
        0, 6, 2
    )

with c6:
    garage_cars = st.number_input(
        "🚗 Garage Capacity",
        0, 5, 2
    )


# =====================================================
# LOCATION AND CONSTRUCTION
# =====================================================

st.markdown("""
<div class="section-heading">📍 Location & Construction</div>
<div class="section-subtitle">
Provide the construction and neighborhood information.
</div>
""", unsafe_allow_html=True)

c7, c8, c9 = st.columns(3)

with c7:
    basement_area = st.number_input(
        "🏠 Basement Area (sq ft)",
        0, 4000, 800, 50
    )

with c8:
    year_built = st.number_input(
        "📅 Year Built",
        1872, 2010, 2000
    )

with c9:
    neighborhood = st.selectbox(
        "📍 Neighborhood",
        neighborhood_values
    )


# =====================================================
# PREDICTION BUTTON
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

predict_button = st.button(
    "✨  ESTIMATE PROPERTY VALUE",
    use_container_width=True
)


# =====================================================
# PREDICTION RESULT
# =====================================================

if predict_button:

    try:

        input_data = defaults.copy()

        input_data["OverallQual"] = overall_quality
        input_data["GrLivArea"] = living_area
        input_data["LotArea"] = lot_area
        input_data["BedroomAbvGr"] = bedrooms
        input_data["FullBath"] = bathrooms
        input_data["GarageCars"] = garage_cars
        input_data["TotalBsmtSF"] = basement_area
        input_data["YearBuilt"] = year_built
        input_data["Neighborhood"] = neighborhood

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_names
        )

        processed_input = preprocessor.transform(input_df)

        predicted_price = float(
            model.predict(processed_input)[0]
        )

        # RESULT CARD AND PRICE IN ONE HTML BLOCK

        st.html(f"""
        <div class="result-card">
            <div class="result-label">
                ✨ YOUR ESTIMATED PROPERTY VALUE
            </div>

            <div class="result-price">
                ${predicted_price:,.2f}
            </div>

            <div class="result-note">
                Your property valuation has been generated successfully.
            </div>
        </div>
        """)

        # =================================================
        # PROPERTY SUMMARY
        # =================================================

        st.markdown("""
        <div class="section-heading">📋 Property Summary</div>
        <div class="section-subtitle">
        Review the details used for your property prediction.
        </div>
        """, unsafe_allow_html=True)

        # First Row

        r1, r2, r3 = st.columns(3)

        with r1:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">⭐ House Quality</div>
                <div class="summary-value">{overall_quality}/10</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">📐 Living Area</div>
                <div class="summary-value">{living_area:,} sq ft</div>
            </div>
            """, unsafe_allow_html=True)

        with r3:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">🌳 Lot Area</div>
                <div class="summary-value">{lot_area:,} sq ft</div>
            </div>
            """, unsafe_allow_html=True)

        # Second Row

        r4, r5, r6 = st.columns(3)

        with r4:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">🛏️ Bedrooms</div>
                <div class="summary-value">{bedrooms}</div>
            </div>
            """, unsafe_allow_html=True)

        with r5:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">🚿 Bathrooms</div>
                <div class="summary-value">{bathrooms}</div>
            </div>
            """, unsafe_allow_html=True)

        with r6:
            st.markdown(f"""
            <div class="summary-card">
                <div class="summary-label">🚗 Garage Capacity</div>
                <div class="summary-value">{garage_cars} Cars</div>
            </div>
            """, unsafe_allow_html=True)


        # Additional Details

        st.markdown(f"""
        <div class="summary-card">
            <div class="summary-label">📍 Neighborhood</div>
            <div class="summary-value">{neighborhood}</div>
        </div>
        """, unsafe_allow_html=True)

        st.info(
            "Note: This prediction is an estimated value based on "
            "the Ames Housing dataset. Actual market prices may vary."
        )

    except Exception as e:

        st.error("Prediction Error")
        st.exception(e)


# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.markdown("""
<div class="section-heading">📊 Key House Price Factors</div>
<div class="section-subtitle">
Explore the features that contribute most to the model's predictions.
</div>
""", unsafe_allow_html=True)

if hasattr(model, "feature_importances_"):

    try:

        transformed_features = preprocessor.get_feature_names_out()

        importance_df = pd.DataFrame({
            "Feature": transformed_features,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        ).head(10)

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=importance_df,
            x="Importance",
            y="Feature",
            ax=ax
        )

        ax.set_title(
            "Top 10 Important House Features",
            fontsize=15,
            fontweight="bold"
        )

        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Features")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:

        st.warning(f"Feature chart unavailable: {e}")


# =====================================================
# FOOTER
# =====================================================

st.html("""
<div class="footer">
    <h3 style="color:#18385e;">🏡 EstateIQ</h3>
    <p>House Price Prediction | Machine Learning Project</p>
    <p>Built with Python • Pandas • Scikit-learn • Streamlit</p>
    <p>Smart Real Estate Analytics | Better Property Decisions</p>
</div>
""")