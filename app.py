import streamlit as st
import backend

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#071512,#101b1b,#17251d);
    color: white;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1,h2,h3,p,label {
    color: white !important;
}

.header {
    text-align:center;
    font-size:38px;
    font-weight:800;
    color:#75ed78;
    margin-bottom:8px;
}

.subtitle {
    text-align:center;
    color:#b7c9bd;
    font-size:15px;
    margin-bottom:30px;
}

.section-title {
    font-size:25px;
    font-weight:700;
    color:#75ed78;
    margin-top:15px;
    margin-bottom:20px;
}

div[data-testid="stNumberInput"] input {
    background:#202c2d;
    color:white;
    border:1px solid #52685a;
    border-radius:9px;
}

div[data-testid="stNumberInput"] button {
    background:#263d30;
    color:#75ed78;
}

div.stButton > button {
    background:linear-gradient(90deg,#08a85b,#65df38);
    color:white;
    font-size:18px;
    font-weight:bold;
    border-radius:10px;
    border:none;
    height:48px;
}

div.stButton > button:hover {
    background:#35c96a;
    color:white;
}

.result {
    background:#172c22;
    border:1px solid #65df68;
    border-radius:12px;
    padding:25px;
    text-align:center;
}

hr {
    border-color:#34523c;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD BACKEND ----------------

@st.cache_resource
def load():
    return backend.train()

bundle = load()


# ---------------- HEADER ----------------

st.markdown("""
<div class="header">
🌱 Crop Recommendation System
</div>

<div class="subtitle">
Smart Farming • Machine Learning • Better Agriculture
<br>
Find the most suitable crop using soil and climate conditions.
</div>
""", unsafe_allow_html=True)


# ---------------- SOIL NUTRIENTS ----------------

st.markdown(
    '<div class="section-title">🌿 Soil Nutrients</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    nitrogen = st.number_input(
        "Nitrogen (kg/ha)",
        min_value=20.0,
        max_value=140.0,
        value=90.0,
        step=1.0
    )

with c2:
    phosphorus = st.number_input(
        "Phosphorus (kg/ha)",
        min_value=20.0,
        max_value=140.0,
        value=50.0,
        step=1.0
    )

with c3:
    potassium = st.number_input(
        "Potassium (kg/ha)",
        min_value=20.0,
        max_value=140.0,
        value=45.0,
        step=1.0
    )


st.divider()


# ---------------- CLIMATE CONDITIONS ----------------

st.markdown(
    '<div class="section-title">🌤️ Climate & Soil Conditions</div>',
    unsafe_allow_html=True
)

c4, c5, c6 = st.columns(3)

with c4:
    temperature = st.number_input(
        "Temperature (°C)",
        min_value=10.0,
        max_value=40.0,
        value=27.0,
        step=0.5
    )

with c5:
    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=30.0,
        max_value=300.0,
        value=150.0,
        step=1.0
    )

with c6:
    soil_ph = st.number_input(
        "Soil pH",
        min_value=5.0,
        max_value=8.5,
        value=6.5,
        step=0.1
    )


st.divider()


# ---------------- RECOMMENDATION ----------------

st.markdown(
    '<div class="section-title">🌱 Crop Prediction</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your field values and click below to get a crop recommendation."
)

if st.button("🌱 Recommend Crop", use_container_width=True):

    values = {
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "temperature_c": temperature,
        "rainfall_mm": rainfall,
        "soil_ph": soil_ph
    }

    try:
        crop, count, near = backend.recommend(bundle, values)

        st.markdown("---")

        st.markdown(
            f"""
            <div class="result">
                <h2 style="color:#75ed78 !important;">
                    🌾 Recommended Crop
                </h2>
                <h1 style="color:#75ed78 !important;">
                    {str(crop).upper()}
                </h1>
                <p>Crop recommendation generated successfully.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.write(f"**Similar fields found:** {count}")

        st.subheader("Similar Crop Records")
        st.dataframe(near, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# ---------------- MODEL METRICS ----------------

with st.expander("📊 Model Metrics"):

    st.write(f"Number of clusters / K: {bundle['k']}")

    for name, info in bundle["metrics"].items():

        st.subheader(name)

        st.write(
            f"Accuracy: {info['accuracy']:.2%}"
        )

        st.write("Confusion Matrix")

        st.dataframe(
            info["confusion"],
            use_container_width=True
        )

        st.write("Recall")

        st.write(info["recall"])


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<center>
🌱 Data Driven &nbsp; | &nbsp;
⚡ Machine Learning &nbsp; | &nbsp;
🛡️ Smart Farming

<br><br>

<i>Grow Smarter, Farm Better.</i>
</center>
""", unsafe_allow_html=True)
