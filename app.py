
import streamlit as st
import pandas as pd
import joblib
import sklearn

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Titanic | Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# -----------------------------------------
# PROFESSIONAL CUSTOM CSS
# -----------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

.stApp {
    background: linear-gradient(135deg, #071526 0%, #102B46 55%, #071526 100%);
    color: #F1F5F9;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    font-family: 'Inter', sans-serif;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.5rem, 5vw, 4.2rem);
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.15;
    margin-bottom: 12px;
}

.hero-subtitle {
    color: #A9C5DF;
    font-size: 1.05rem;
    line-height: 1.8;
}

.eyebrow {
    color: #55C6E8;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 12px;
}

.section-heading {
    font-size: 1.45rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 8px;
}

.section-description {
    color: #A9BDD1;
    font-size: 0.9rem;
    margin-bottom: 20px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(151,190,220,0.22);
    border-radius: 18px;
    padding: 22px;
}

div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stRadio"] label {
    color: #DCEAF7 !important;
    font-weight: 600;
}

div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #193650;
    border-color: #496782;
    color: white;
}

div[data-testid="stRadio"] label p {
    color: #E5EFF8 !important;
}

div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"] {
    color: #B7C9D9;
}

.stButton > button {
    background: linear-gradient(90deg, #087CA7, #16B5CF);
    color: white;
    border: none;
    border-radius: 12px;
    height: 3.4rem;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    transition: 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #0799C9, #32D0E5);
    color: white;
    border: none;
    transform: translateY(-2px);
}

.result-card {
    background: linear-gradient(135deg, #123D55, #14546A);
    border: 1px solid #278CA7;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin-top: 20px;
}

.result-label {
    color: #B9DDEB;
    font-size: 0.95rem;
    font-weight: 600;
}

.result-number {
    color: #FFFFFF;
    font-size: 3.4rem;
    font-weight: 800;
    margin: 10px 0;
}

.result-status {
    color: #65E6C0;
    font-size: 1.15rem;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #829BB2;
    font-size: 0.82rem;
    padding-top: 25px;
    border-top: 1px solid rgba(255,255,255,0.13);
    margin-top: 35px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------------
# LOAD MACHINE LEARNING MODEL
# -----------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


FEATURES = ["pclass", "sex", "age", "fare"]


# -----------------------------------------
# HERO SECTION
# -----------------------------------------

st.markdown(
    '<div class="eyebrow">MACHINE LEARNING • DATA SCIENCE PROJECT</div>',
    unsafe_allow_html=True
)

hero_left, hero_right = st.columns([1.2, 1], gap="large")

with hero_left:

    st.markdown(
        '<div class="hero-title">TITANIC<br>SURVIVAL<br>PREDICTOR</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero-subtitle">
        Discover the power of Machine Learning.
        Explore passenger details and predict survival
        probabilities using an intelligent Decision Tree model.
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.caption("⚓ Explore the past through the power of AI")

with hero_right:

    st.image(
        "https://commons.wikimedia.org/wiki/Special:FilePath/Titanic_Sn1912.jpg",
        caption="RMS Titanic at Southampton, 1912",
        use_container_width=True
    )


st.divider()


# -----------------------------------------
# PASSENGER INPUT SECTION
# -----------------------------------------

st.markdown(
    '<div class="section-heading">Passenger Information</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Enter the passenger details to generate a survival prediction.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("### 🎫 Travel Details")

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3],
            index=2,
            format_func=lambda x: {
                1: "1st Class",
                2: "2nd Class",
                3: "3rd Class"
            }[x]
        )

        fare = st.slider(
            "Ticket Fare (£)",
            min_value=0.0,
            max_value=500.0,
            value=30.0,
            step=1.0
        )

    with col2:

        st.markdown("### 👤 Personal Details")

        sex = st.radio(
            "Gender",
            ["Female", "Male"],
            horizontal=True
        )

        age = st.slider(
            "Passenger Age",
            min_value=1,
            max_value=80,
            value=30,
            step=1
        )


st.write("")


# -----------------------------------------
# PREDICTION BUTTON
# -----------------------------------------

predict_col, info_col = st.columns([1.2, 1])

with predict_col:

    predict_clicked = st.button(
        "🚀  PREDICT SURVIVAL",
        use_container_width=True
    )

with info_col:

    st.markdown(
        '<p style="color:#A9C5DF;padding-top:12px;">'
        'AI-powered survival prediction'
        '</p>',
        unsafe_allow_html=True
    )


# -----------------------------------------
# PREDICTION RESULT
# -----------------------------------------

if predict_clicked:

    try:

        # Load saved model
        model = load_model()

        # Convert gender into numerical format.
        # IMPORTANT: This encoding must match model training.
        sex_value = 1 if sex == "Female" else 0

        # Prepare input data
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Generate prediction
        prediction = model.predict(input_data)[0]

        # Get survival probability for class 1
        if not hasattr(model, "predict_proba"):
            st.error(
                "This model does not support probability prediction."
            )
            st.stop()

        probabilities = model.predict_proba(input_data)[0]

        classes = list(model.classes_)

        if 1 not in classes:
            st.error(
                "The loaded model does not contain survival class 1."
            )
            st.stop()

        survival_index = classes.index(1)

        probability = float(probabilities[survival_index])

        # Display results
        st.divider()

        st.markdown(
            '<div class="section-heading">Prediction Analysis</div>',
            unsafe_allow_html=True
        )

        result_col, detail_col = st.columns([1.2, 1])

        with result_col:

            status = (
                "✓ Likely to Survive"
                if prediction == 1
                else "✕ Unlikely to Survive"
            )

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">
                    ESTIMATED SURVIVAL PROBABILITY
                </div>
                <div class="result-number">
                    {probability:.1%}
                </div>
                <div class="result-status">
                    {status}
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.progress(probability)

        with detail_col:

            with st.container(border=True):

                st.markdown("### 📋 Passenger Summary")

                st.write(f"**Passenger Class:** {pclass}")
                st.write(f"**Gender:** {sex}")
                st.write(f"**Age:** {age} years")
                st.write(f"**Ticket Fare:** £{fare:.2f}")

                st.write("")

                if prediction == 1:
                    st.success("Model Prediction: Survived")
                else:
                    st.warning("Model Prediction: Not Survived")

        st.caption(
            "Note: This is an educational prediction based on a "
            "historical dataset. The probability is a model estimate, "
            "not a guarantee of actual survival."
        )

    except FileNotFoundError:

        st.error(
            "model.joblib was not found. "
            "Please check that the model file exists in your project folder."
        )

    except Exception as e:

        st.error("Unable to generate prediction.")

        st.code(str(e))

        st.info(
            "If the error mentions cinit(), DecisionTree, or model loading, "
            "check whether the saved model and installed Scikit-learn "
            "versions are compatible."
        )


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.markdown("""
<div class="footer">
    <p>🚢 TITANIC SURVIVAL PREDICTOR</p>
    <p>Developed using Python • Streamlit • Scikit-Learn</p>
    <p>InternCircle | Project 05 | Interactive ML Web App</p>
</div>
""", unsafe_allow_html=True)
