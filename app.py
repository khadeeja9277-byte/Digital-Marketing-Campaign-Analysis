import streamlit as st
import pandas as pd
import joblib

# -----------------------------------
# Load final model and feature list
# -----------------------------------
model = joblib.load("final_xgboost_model.pkl")
features = joblib.load("features.pkl")

# -----------------------------------
# Page configuration
# -----------------------------------
st.set_page_config(
    page_title="Marketing Campaign Conversion Prediction",
    layout="wide"
)

st.title("📊 Marketing Campaign Conversion Prediction")
st.write(
    "This application predicts customer conversion probability using a "
    "tuned XGBoost model based on behavioral, engagement, demographic, "
    "and campaign-related features."
)

# -----------------------------------
# Sidebar Inputs
# -----------------------------------
st.sidebar.header("Customer & Campaign Inputs")

# Behavioral
website_visits = st.sidebar.slider("Website Visits", 0, 50, 5)
pages_per_visit = st.sidebar.slider("Pages Per Visit", 1.0, 10.0, 3.0)
time_on_site = st.sidebar.slider("Time on Site (minutes)", 0.5, 20.0, 5.0)

# Engagement
email_clicks = st.sidebar.slider("Email Clicks", 0, 10, 1)
social_shares = st.sidebar.slider("Social Shares", 0, 10, 2)
ctr = st.sidebar.slider("Click Through Rate (CTR)", 0.0, 1.0, 0.10, 0.01)

# Loyalty / history
previous_purchases = st.sidebar.slider("Previous Purchases", 0, 20, 2)
loyalty_points = st.sidebar.slider("Loyalty Points", 0, 5000, 500)

# Campaign spend
ad_spend = st.sidebar.number_input(
    "Ad Spend",
    min_value=0.0,
    value=1000.0,
    step=100.0
)

# Demographics
age = st.sidebar.slider("Age", 18, 70, 30)
income = st.sidebar.number_input(
    "Annual Income",
    min_value=0,
    value=50000,
    step=5000
)

# Campaign details
campaign_channel = st.sidebar.selectbox(
    "Campaign Channel",
    ["Email", "Social Media", "Search", "Display"]
)

campaign_type = st.sidebar.selectbox(
    "Campaign Type",
    ["Awareness", "Consideration", "Conversion", "Retention"]
)

# -----------------------------------
# Threshold control (IMPORTANT)
# -----------------------------------
st.sidebar.markdown("---")
threshold = st.sidebar.slider(
    "Decision Threshold",
    0.20, 0.60, 0.35, 0.05,
    help="Lower threshold increases sensitivity to potential converters"
)

# -----------------------------------
# Predict Button
# -----------------------------------
if st.sidebar.button("Predict Conversion"):

    # -------------------------------
    # Input DataFrame
    # -------------------------------
    input_df = pd.DataFrame({
        "WebsiteVisits": [website_visits],
        "PagesPerVisit": [pages_per_visit],
        "TimeOnSite": [time_on_site],
        "EmailClicks": [email_clicks],
        "SocialShares": [social_shares],
        "CTR": [ctr],
        "PreviousPurchases": [previous_purchases],
        "LoyaltyPoints": [loyalty_points],
        "AdSpend": [ad_spend],
        "Age": [age],
        "Income": [income],
        "CampaignChannel": [campaign_channel],
        "CampaignType": [campaign_type]
    })

    # -------------------------------
    # Feature Engineering
    # -------------------------------
    input_df["engagement_score"] = (
        input_df["WebsiteVisits"] * 0.4 +
        input_df["PagesPerVisit"] * 0.3 +
        input_df["TimeOnSite"] * 0.3
    )

    # -------------------------------
    # Encoding & feature alignment
    # -------------------------------
    input_encoded = pd.get_dummies(input_df)
    input_encoded = input_encoded.reindex(
        columns=features,
        fill_value=0
    )

    # -------------------------------
    # Prediction
    # -------------------------------
    prob = model.predict_proba(input_encoded)[0][1]
    prediction = int(prob >= threshold)

    # -------------------------------
    # Display Results
    # -------------------------------
    st.subheader("📌 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Conversion Probability", f"{prob:.2%}")
        st.caption(f"Decision Threshold: {threshold}")

    with col2:
        if prediction == 1:
            st.success("✅ Predicted Outcome: Converted Customer")
        else:
            st.error("❌ Predicted Outcome: Not Converted")

    # -------------------------------
    # Converted Customer Profile
    # -------------------------------
    if prediction == 1:
        st.subheader("📈 Converted Customer Profile")

        col3, col4 = st.columns(2)

        with col3:
            st.write("**Engagement & Behavior**")
            st.write(f"- Website Visits: {website_visits}")
            st.write(f"- Pages per Visit: {pages_per_visit}")
            st.write(f"- Time on Site: {time_on_site} minutes")
            st.write(f"- CTR: {ctr:.2f}")
            st.write(f"- Engagement Score: {input_df['engagement_score'][0]:.2f}")

        with col4:
            st.write("**Customer & Campaign Details**")
            st.write(f"- Previous Purchases: {previous_purchases}")
            st.write(f"- Loyalty Points: {loyalty_points}")
            st.write(f"- Campaign Channel: {campaign_channel}")
            st.write(f"- Campaign Type: {campaign_type}")
            st.write(f"- Ad Spend: ${ad_spend:,.0f}")
            st.write(f"- Age: {age}")
            st.write(f"- Income: ${income:,.0f}")

        st.info(
            "🔍 **Why this customer converted:**\n\n"
            "- Strong engagement signals (pages per visit, time on site, CTR)\n"
            "- Prior purchase history and loyalty strength\n"
            "- Adequate campaign investment\n"
            "- Campaign type aligned with customer intent"
        )

    else:
        st.info(
            "💡 **Improvement Suggestions:**\n\n"
            "- Increase engagement through personalized content\n"
            "- Improve click-through performance\n"
            "- Retarget loyal or repeat customers\n"
            "- Optimize campaign channel and spend"
        )

