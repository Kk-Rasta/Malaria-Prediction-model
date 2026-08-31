# %%writefile model.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Malaria Prediction Dashboard",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Montserrat', sans-serif; }
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,#f5faf9 0%,#edf6f7 50%,#f8fbf4 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#063b3f 0%,#087f73 65%,#0e9f76 100%);
}
[data-testid="stSidebar"] * { color:#fff !important; }

.hero {
    background: linear-gradient(135deg,#053b40,#087f73 60%,#17a673);
    border-radius:26px; padding:30px 34px; color:white;
    box-shadow:0 15px 35px rgba(5,59,64,.18); margin-bottom:22px;
}
.hero h1 {margin:0;font-size:34px;font-weight:800;}
.hero p {margin:8px 0 0;font-size:14px;opacity:.92;}

.section {font-size:21px;font-weight:800;color:#073b3f;margin:8px 0 14px;}
.card {
    background:rgba(7,59,63,1); border:1px solid #deeceb;
    border-radius:20px; padding:22px;
    box-shadow:0 8px 25px rgba(5,59,64,.07);
}
.kpi {
    background:#fff; border-radius:18px; padding:19px;
    box-shadow:0 8px 22px rgba(5,59,64,.08);
    border-top:5px solid #0b8f7b;
}
.kpi .label {font-size:11px;text-transform:uppercase;letter-spacing:.8px;color:#718686;font-weight:800;}
.kpi .value {font-size:27px;color:#073b3f;font-weight:800;margin-top:5px;}
.kpi .sub {font-size:11px;color:#829494;margin-top:4px;}

.pred {
    background:linear-gradient(135deg,#fff9d9,#fff0a5);
    border:1px solid #eed36c;border-radius:20px;padding:24px;text-align:center;
    box-shadow:0 8px 22px rgba(160,125,15,.10);
}
.pred .label {font-size:12px;color:#806c1b;font-weight:800;text-transform:uppercase;}
.pred .value {font-size:43px;color:#6b5200;font-weight:800;margin-top:3px;}
.pred .sub {font-size:11px;color:#8a741c;}

div.stButton > button {
    width:100%;border:0;border-radius:13px;padding:13px 20px;
    background:linear-gradient(90deg,#087f73,#11a879);color:white;font-weight:800;
}
div.stButton > button:hover {color:white;background:linear-gradient(90deg,#066b62,#0c8e68);}
.footer{text-align:center;color:#788989;font-size:11px;padding:25px 0 10px;}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path("malaria_model.keras")
DATA_PATH = Path("Total malaria cases.csv")

@st.cache_resource
def load_prediction_model():
    
    from tensorflow.keras.models import load_model
    return load_model(MODEL_PATH)

@st.cache_data
def load_history():
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={"YEAR (DISPLAY)": "Year", "Numeric": "Cases"})
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Cases"] = pd.to_numeric(df["Cases"], errors="coerce")
    return df.dropna().sort_values("Year")


with st.sidebar:
    st.markdown("##  Malaria Analytics")
    st.markdown("---")
    page = st.radio("Navigation", ["Prediction Dashboard", "Historical Trends", "About"], label_visibility="collapsed")
    st.markdown("---")
    
    st.markdown("### Model")
    st.caption("LSTM neural network • 3 previous case values → next case")
    st.markdown("---")
    st.caption("Malaria Trend Analysis and Predictions Using Integrated Data Analytics Tools")

st.markdown("""
<div class="hero">
  <h1>Malaria Trend Analysis & Prediction</h1>
  <p>Interactive machine-learning dashboard </p>
</div>
""", unsafe_allow_html=True)

# Prediction
if page == "Prediction Dashboard":
    st.markdown('<div class="section"> Predict the Next Malaria Case Count</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
    Enter three consecutive malaria case values. These are passed directly to the
    trained LSTM model in the same 3-step sequence format used during training.
    </div>
    """, unsafe_allow_html=True)
    st.write("")

    a,b,c = st.columns(3)
    with a:
        case1 = st.number_input("Previous Case 1", min_value=0.0, value=0.0, step=1000.0)
    with b:
        case2 = st.number_input("Previous Case 2", min_value=0.0, value=0.0, step=1000.0)
    with c:
        case3 = st.number_input("Previous Case 3", min_value=0.0, value=0.0, step=1000.0)

    st.write("")
    predict = st.button(" PREDICT NEXT MALARIA CASES")

    if "prediction" not in st.session_state:
        st.session_state.prediction = None

    if predict:
        try:
            model = load_prediction_model()
            
            x = np.array([case1, case2, case3], dtype=np.float32).reshape(1,3,1)
            pred = float(np.asarray(model.predict(x, verbose=0)).reshape(-1)[0])
            st.session_state.prediction = max(0.0, pred)
        except Exception as e:
            st.error("The model could not be loaded or used. Check that TensorFlow is installed and that malaria_model.keras is beside model.py.")
            st.exception(e)

    prediction = st.session_state.prediction

    if prediction is not None:
        latest = case3
        change = prediction - latest
        pct = (change/latest*100) if latest else 0
        direction = "↑" if change > 0 else ("↓" if change < 0 else "→")
        label = "Expected increase" if change > 0 else ("Expected decrease" if change < 0 else "Expected stability")

        st.write("")
        q1,q2,q3,q4 = st.columns(4)
        with q1:
            st.markdown(f'<div class="pred"><div class="label">Predicted Next Cases</div><div class="value">{prediction:,.0f}</div><div class="sub">LSTM model output</div></div>', unsafe_allow_html=True)
        with q2:
            st.markdown(f'<div class="kpi"><div class="label">Latest Input</div><div class="value">{latest:,.0f}</div><div class="sub">Third recent case value</div></div>', unsafe_allow_html=True)
        with q3:
            st.markdown(f'<div class="kpi"><div class="label">Change</div><div class="value">{direction} {abs(change):,.0f}</div><div class="sub">{label}</div></div>', unsafe_allow_html=True)
        with q4:
            st.markdown(f'<div class="kpi"><div class="label">Percentage Change</div><div class="value">{pct:+.1f}%</div><div class="sub">Compared with latest input</div></div>', unsafe_allow_html=True)

        st.write("")
        st.markdown('<div class="section">📈 Recent Cases + Model Prediction</div>', unsafe_allow_html=True)

        fig = go.Figure()
        labels = ["Previous 1","Previous 2","Previous 3","Predicted"]
        vals = [case1,case2,case3,prediction]
        fig.add_trace(go.Scatter(
            x=labels[:3], y=vals[:3], mode="lines+markers",
            name="Input Cases", line=dict(color="#087f73",width=4),
            marker=dict(color="#087f73",size=11)
        ))
        fig.add_trace(go.Scatter(
            x=["Previous 3","Predicted"], y=[case3,prediction],
            mode="lines+markers", name="Prediction",
            line=dict(color="#e4b900",width=4,dash="dash"),
            marker=dict(color="#e4b900",size=12)
        ))
        fig.update_layout(
            height=430, margin=dict(l=20,r=20,t=25,b=20),
            paper_bgcolor="rgba(7,59,63,1)", plot_bgcolor="white",
            hovermode="x unified", legend=dict(orientation="h",y=1.08),
            xaxis=dict(showgrid=False),
            yaxis=dict(title="Number of Malaria Cases",gridcolor="#e5eeee")
        )
        st.plotly_chart(fig,use_container_width=True)

        summary = pd.DataFrame({
            "Sequence": ["Previous 1","Previous 2","Previous 3","Next"],
            "Cases": [case1,case2,case3,prediction],
            "Status": ["Historical input","Historical input","Latest input","Model prediction"]
        })
        st.dataframe(summary.style.format({"Cases":"{:,.0f}"}),use_container_width=True,hide_index=True)

        st.warning("This dashboard output is a statistical model prediction, not a clinical diagnosis or medical advice.")

# Historical trends
elif page == "Historical Trends":
    st.markdown('<div class="section"> Historical Malaria Cases</div>', unsafe_allow_html=True)
    try:
        history = load_history()
        st.markdown(f'<div class="card">Historical total malaria case data supplied with your model ({int(history["Year"].min())}–{int(history["Year"].max())}).</div>', unsafe_allow_html=True)
        st.write("")

        m1,m2,m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="kpi"><div class="label">Years</div><div class="value">{len(history)}</div><div class="sub">Historical observations</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="kpi"><div class="label">Highest Cases</div><div class="value">{history["Cases"].max():,.0f}</div><div class="sub">Maximum recorded value</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="kpi"><div class="label">Average Cases</div><div class="value">{history["Cases"].mean():,.0f}</div><div class="sub">Across supplied data</div></div>', unsafe_allow_html=True)

        fig=go.Figure()
        fig.add_trace(go.Scatter(x=history["Year"],y=history["Cases"],mode="lines+markers",
                                 name="Total malaria cases",line=dict(color="#087f73",width=4),
                                 marker=dict(color="#087f73",size=8)))
        fig.update_layout(height=480,paper_bgcolor="rgba(7,59,63,1)",plot_bgcolor="white",
                          margin=dict(l=20,r=20,t=25,b=20),xaxis=dict(showgrid=False),
                          yaxis=dict(title="Number of Cases",gridcolor="#e5eeee"))
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(history.style.format({"Cases":"{:,.0f}"}),use_container_width=True,hide_index=True)
    except Exception as e:
        st.error("Historical CSV could not be loaded.")
        st.exception(e)

# About
else:
    st.markdown('<div class="section"> About the Project</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
    <h3>Malaria Trend Analysis and Prediction Using Integrated Data Analytics Tools</h3>
    <p>
    This interface connects the supplied LSTM malaria forecasting model to an
    interactive Streamlit dashboard. The model was trained using a three-value
    sliding window, where three consecutive malaria case observations are used
    to predict the following observation.
    </p>
    <p>
    The supplied model uses an input tensor shaped <b>(1, 3, 1)</b>, so the
    dashboard preserves that exact input structure.
    </p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    x,y,z=st.columns(3)
    for col,title,value,sub in [
        (x,"Model","LSTM","Neural-network forecasting"),
        (y,"Input","3 cases","Three consecutive observations"),
        (z,"Output","Next case","Predicted case count")
    ]:
        with col:
            st.markdown(f'<div class="kpi"><div class="label">{title}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)

st.markdown('<div class="footer">Malaria Trend Analysis & Prediction <br>Streamlit + TensorFlow/Keras + Plotly</div>', unsafe_allow_html=True)
