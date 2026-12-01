
import streamlit as st
import pandas as pd
import joblib


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("machine_failure_xgboost_tuned.pkl")


model = load_model()


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("Industrial Machine Failure Prediction")

st.write(
    "Predict potential machine failures using machine "
    "operational measurements and a trained XGBoost model."
)

st.divider()


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader("Enter Machine Measurements")

col1, col2 = st.columns(2)

with col1:

    air_temperature = st.number_input(
        "Air Temperature (K)",
        min_value=295.3,
        max_value=304.5,
        value=300.0,
        step=0.1
    )

    process_temperature = st.number_input(
        "Process Temperature (K)",
        min_value=305.7,
        max_value=313.8,
        value=310.0,
        step=0.1
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1168,
        max_value=2886,
        value=1500,
        step=1
    )


with col2:

    torque = st.number_input(
        "Torque (Nm)",
        min_value=3.8,
        max_value=76.6,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (minutes)",
        min_value=0,
        max_value=253,
        value=100,
        step=1
    )


# --------------------------------------------------
# PREPARE INPUT DATA
# --------------------------------------------------

input_data = pd.DataFrame(
    [[
        air_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear
    ]],
    columns=[
        "Air_temperature",
        "Process_temperature",
        "Rotational_speed",
        "Torque",
        "Tool_wear"
    ]
)



# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("Predict Machine Failure", type="primary"):

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    failure_index = list(model.classes_).index(1)

    failure_score = probabilities[failure_index]

    st.divider()

    st.subheader("Prediction Results")

    if prediction == 1:

        st.error("Prediction: Machine Failure")

        st.write(
            "The model classified these measurements "
            "as belonging to the failure class."
        )

    else:

        st.success("Prediction: No Machine Failure")

        st.write(
            "The model classified these measurements "
            "as belonging to the no-failure class."
        )

    # FAILURE SCORE

    st.metric(
        label="Model-Estimated Failure Score",
        value=f"{failure_score:.1%}"
    )

    st.progress(float(failure_score))

    # INPUT SUMMARY

    with st.expander("View Entered Measurements"):

        st.dataframe(
            input_data,
            use_container_width=True
        )

    st.caption(
        "This prediction is an estimate from a machine "
        "learning model, not a confirmed diagnosis of "
        "equipment condition."
    )
