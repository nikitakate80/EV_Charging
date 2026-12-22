"""Streamlit application for charging usage, session prediction and forecasting."""

from datetime import datetime, time

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import MODELS, PROCESSED, REPORTS
from src.data import make_features

st.set_page_config(
    page_title="EV Charging Demand | Nikita Kate", page_icon="🔌", layout="wide"
)
PALETTE = ["#16866d", "#456a8b", "#e7a04a", "#906fae", "#83a99c"]

st.markdown(
    """<style>
    [data-testid="stMetric"] {background:#fff;border:1px solid #dfe8e3;border-radius:12px;padding:16px;}
    [data-testid="stSidebar"] {border-right:1px solid #dfe8e3;}
    h1,h2,h3 {letter-spacing:-0.025em;}
    .block-container {padding-top:2rem;max-width:1400px;}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(
        PROCESSED,
        dtype={"ChargerID": str, "ChargerType": str, "ChargerCompany": str},
        parse_dates=["StartDatetime", "EndDatetime", "Date"],
    )


@st.cache_resource
def load_models():
    return joblib.load(MODELS / "charging_models.joblib")


@st.cache_data
def report(name, **kwargs):
    return pd.read_csv(REPORTS / name, **kwargs)


def display_chart(fig):
    fig.update_layout(
        template="plotly_white",
        colorway=PALETTE,
        margin=dict(l=10, r=10, t=40, b=10),
        legend_title_text="",
        font=dict(color="#172d38"),
        height=370,
    )
    st.plotly_chart(fig, width="stretch")


def display_table(frame):
    st.dataframe(frame.round(4), hide_index=True, width="stretch")


def overview(data, metadata):
    st.header("Charging usage overview")
    st.caption("Explore demand and charging activity across the recorded sessions.")
    cols = st.columns(4)
    locations = sorted(data["Location"].unique())
    types = sorted(data["ChargerType"].unique())
    companies = sorted(data["ChargerCompany"].unique())
    selected_location = cols[0].multiselect("Location", locations, default=locations)
    selected_type = cols[1].multiselect("Charger type code", types, default=types)
    selected_company = cols[2].multiselect("Company code", companies, default=companies)
    dates = cols[3].date_input(
        "Session dates",
        value=(data["Date"].min().date(), data["Date"].max().date()),
        min_value=data["Date"].min().date(),
        max_value=data["Date"].max().date(),
    )
    if len(dates) != 2:
        st.info("Select a start and end date.")
        return
    filtered = data[
        data["Location"].isin(selected_location)
        & data["ChargerType"].isin(selected_type)
        & data["ChargerCompany"].isin(selected_company)
        & data["Date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
    ]
    if filtered.empty:
        st.info("No sessions match the selected filters.")
        return
    cards = st.columns(4)
    cards[0].metric("Charging sessions", f"{len(filtered):,}")
    cards[1].metric("Total demand", f"{filtered.Demand.sum():,.1f}")
    cards[2].metric("Mean session demand", f"{filtered.Demand.mean():.2f}")
    cards[3].metric(
        "High-demand sessions", f"{(filtered.DemandClass == 'High Demand').mean():.1%}"
    )
    st.caption(
        f"Demand uses the dataset’s source units. High demand is at least {metadata['threshold']:.2f}."
    )
    daily = filtered.groupby("Date", as_index=False).agg(
        Demand=("Demand", "sum"), Sessions=("Demand", "size")
    )
    display_chart(
        px.line(
            daily,
            x="Date",
            y="Demand",
            title="Daily total demand",
            labels={"Demand": "Total demand"},
        )
    )
    left, right = st.columns(2)
    with left:
        grouped = (
            filtered.groupby("Location", as_index=False)
            .agg(Demand=("Demand", "sum"), Sessions=("Demand", "size"))
            .sort_values("Demand")
        )
        display_chart(
            px.bar(
                grouped,
                x="Demand",
                y="Location",
                orientation="h",
                hover_data=["Sessions"],
                title="Total demand by location",
            )
        )
    with right:
        hourly = filtered.groupby("Hour", as_index=False).agg(
            MeanDemand=("Demand", "mean"), Sessions=("Demand", "size")
        )
        display_chart(
            px.line(
                hourly,
                x="Hour",
                y="MeanDemand",
                markers=True,
                hover_data=["Sessions"],
                title="Mean session demand by start hour",
            )
        )
    left, right = st.columns(2)
    with left:
        grouped = filtered.groupby(
            ["ChargerType", "ChargerCompany"], as_index=False
        ).agg(Demand=("Demand", "sum"), Sessions=("Demand", "size"))
        display_chart(
            px.bar(
                grouped,
                x="ChargerType",
                y="Demand",
                color="ChargerCompany",
                barmode="group",
                hover_data=["Sessions"],
                title="Demand by charger type and company",
            )
        )
    with right:
        display_chart(
            px.histogram(
                filtered, x="Demand", nbins=45, title="Session demand distribution"
            )
        )
    heat = filtered.pivot_table(
        index="DayOfWeek", columns="Hour", values="Demand", aggfunc="mean"
    ).reindex(range(7))
    heat.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    display_chart(
        px.imshow(
            heat,
            aspect="auto",
            color_continuous_scale="Teal",
            labels={"color": "Mean demand"},
            title="Mean demand by weekday and hour",
        )
    )
    with st.expander("Data quality and filtered records"):
        display_table(
            pd.DataFrame(metadata["quality"].items(), columns=["Check", "Value"])
        )
        st.dataframe(
            filtered[
                [
                    "StartDatetime",
                    "Location",
                    "ChargerType",
                    "ChargerCompany",
                    "Duration",
                    "Demand",
                    "DemandClass",
                ]
            ].head(500),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download filtered data (CSV)",
            filtered.to_csv(index=False),
            "filtered_charging_sessions.csv",
            "text/csv",
        )


def prediction_page(bundle):
    meta = bundle["metadata"]
    st.header("Session demand prediction")
    st.caption(
        "Estimate demand and the probability of a high-demand session using information available at charging start."
    )
    stations = bundle["stations"].set_index("ChargerID")
    charger_ids = sorted(stations.index, key=lambda value: (len(value), value))
    charger = st.selectbox(
        "Charger ID", ["New / unknown charger"] + charger_ids, index=1
    )
    known = charger in stations.index
    station = stations.loc[charger] if known else None
    if known:
        st.write(
            f"Location **{station.Location}** · Type **{station.ChargerType}** · Company **{station.ChargerCompany}**"
        )
    with st.form("session_prediction"):
        if not known:
            a, b, c = st.columns(3)
            location = a.selectbox("Location", sorted(stations.Location.unique()))
            charger_type = b.selectbox(
                "Charger type code", sorted(stations.ChargerType.unique())
            )
            company = c.selectbox(
                "Company code", sorted(stations.ChargerCompany.unique())
            )
        else:
            location, charger_type, company = (
                station.Location,
                station.ChargerType,
                station.ChargerCompany,
            )
        a, b = st.columns(2)
        date = a.date_input(
            "Charging date",
            value=pd.Timestamp(meta["date_max"]).date() + pd.Timedelta(days=1),
        )
        start_time = b.time_input("Charging start time", value=time(18, 0))
        submitted = st.form_submit_button("Predict charging demand", type="primary")
    if submitted:
        session = pd.DataFrame(
            [
                {
                    "ChargerID": charger if known else "__unseen__",
                    "Location": location,
                    "ChargerType": charger_type,
                    "ChargerCompany": company,
                    "StartDatetime": datetime.combine(date, start_time),
                }
            ]
        )
        x = make_features(session, bundle["history"])
        estimated = max(0.0, float(bundle["regression"].predict(x)[0]))
        label = int(bundle["classification"].predict(x)[0])
        probability = float(bundle["classification"].predict_proba(x)[0, 1])
        st.session_state["prediction"] = {
            "frame": x,
            "estimated": estimated,
            "label": label,
            "probability": probability,
            "session": session,
        }
    saved = st.session_state.get("prediction")
    if saved:
        st.divider()
        st.caption(
            f"Session submitted: {saved['session'].iloc[0].StartDatetime} · {saved['session'].iloc[0].Location}"
        )
        a, b, c = st.columns(3)
        a.metric("Predicted demand", f"{saved['estimated']:.2f}")
        b.metric(
            "Predicted category", "High Demand" if saved["label"] else "Normal Demand"
        )
        c.metric("High-demand probability", f"{saved['probability']:.1%}")
        st.write(
            f"Regression model **{meta['regression_model']}** · Classification model **{meta['classification_model']}**"
        )
        st.caption(
            f"High-demand target threshold: {meta['threshold']:.2f}. Predictions are estimates based on historical records."
        )
        with st.expander("Features used for this prediction"):
            display_table(saved["frame"])
        task = st.radio(
            "Explain prediction", ["regression", "classification"], horizontal=True
        )
        if st.button("Calculate local SHAP and LIME"):
            from src.explain import local_explanations

            with st.spinner("Calculating feature contributions..."):
                local, _, lime = local_explanations(
                    bundle[task], task, bundle["background"], saved["frame"]
                )
            st.subheader("SHAP contributions")
            display_chart(
                px.bar(
                    local.head(12).sort_values("SHAP contribution"),
                    x="SHAP contribution",
                    y="Feature",
                    orientation="h",
                )
            )
            st.subheader("LIME local surrogate weights")
            display_table(lime)
            st.caption(
                "Positive weights support higher demand or the high-demand class. SHAP and LIME operate on encoded and scaled features."
            )


def evaluation_page(meta):
    st.header("Model evaluation")
    st.caption(
        "Models are selected using validation performance. Test metrics use a later chronological holdout."
    )
    cols = st.columns(3)
    for col, (name, count) in zip(cols, meta["split_rows"].items()):
        col.metric(f"{name.title()} sessions", f"{count:,}")
    regression_tab, classification_tab = st.tabs(["Regression", "Classification"])
    with regression_tab:
        reg = report("regression_metrics.csv")
        st.success(f"Selected model: {meta['regression_model']}")
        display_table(reg)
        display_chart(
            px.bar(
                reg.sort_values("Test RMSE"),
                x="Test RMSE",
                y="Model",
                orientation="h",
                title="Test RMSE (lower is better)",
            )
        )
        predictions = report("test_predictions.csv")
        plot = predictions.sample(min(2500, len(predictions)), random_state=42)
        fig = px.scatter(
            plot,
            x="ActualDemand",
            y="PredictedDemand",
            opacity=0.55,
            title="Actual versus predicted demand (test sample)",
        )
        upper = max(plot.ActualDemand.max(), plot.PredictedDemand.max())
        fig.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=upper,
            y1=upper,
            line=dict(dash="dash", color="#456a8b"),
        )
        display_chart(fig)
    with classification_tab:
        cls = report("classification_metrics.csv")
        st.success(f"Selected model: {meta['classification_model']}")
        display_table(cls)
        st.write(
            f"Training minority-class share is {meta['minority_share']:.1%}. Random oversampling applied: {'Yes' if meta['oversampling_applied'] else 'No (classes are balanced)'}."
        )
        display_chart(
            px.bar(
                cls.sort_values("Test F1", ascending=False),
                x="Model",
                y=["Test F1", "Test ROC_AUC"],
                barmode="group",
                title="Test classification metrics",
            )
        )
        left, right = st.columns(2)
        with left:
            matrix = report("confusion_matrix.csv", index_col=0)
            display_chart(
                px.imshow(
                    matrix,
                    text_auto=True,
                    color_continuous_scale="Teal",
                    labels={"x": "Predicted", "y": "Actual"},
                    title="Confusion matrix",
                )
            )
        with right:
            roc = report("roc_curve.csv")
            fig = px.line(
                roc, x="FPR", y="TPR", title="Receiver operating characteristic"
            )
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
            display_chart(fig)
    with st.expander("Split dates and classification counts"):
        st.json(
            {"date ranges": meta["split_dates"], "class counts": meta["class_counts"]}
        )


def forecast_page(meta):
    st.header("Daily demand forecast")
    st.caption(
        "30-day forecast following the final complete observed date. Forecasts are in aggregate source units."
    )
    metrics = report("forecast_metrics.csv")
    st.success(f"Selected forecast model: {meta['forecast_model']}")
    display_table(metrics)
    holdout = report("forecast_holdout.csv")
    display_chart(
        px.line(
            holdout,
            x="Date",
            y=["Actual", "Seasonal naive", "Ridge lag regression"],
            title="28-day recursive holdout forecast",
        )
    )
    future = report("future_forecast.csv")
    display_chart(
        px.line(
            future,
            x="Date",
            y="PredictedDemand",
            markers=True,
            title="30-day daily demand projection",
        )
    )
    display_table(future)
    st.download_button(
        "Download forecast",
        future.to_csv(index=False),
        "daily_forecast.csv",
        "text/csv",
    )


def explainability_page(meta):
    st.header("Model explainability")
    st.caption(
        "Permutation importance measures held-out performance changes. SHAP and LIME show model attributions."
    )
    task = st.radio("Model task", ["regression", "classification"], horizontal=True)
    st.write(f"Selected model **{meta[task + '_model']}**")
    importance = report(f"{task}_importance.csv")
    display_chart(
        px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Permutation feature importance",
        )
    )
    values = report(f"{task}_global_shap.csv").head(15)
    display_chart(
        px.bar(
            values.sort_values("Mean absolute SHAP"),
            x="Mean absolute SHAP",
            y="Feature",
            orientation="h",
            title="Global SHAP (40 held-out sessions)",
        )
    )
    with st.expander("Example held-out session and local explanations", expanded=True):
        display_table(report("explanation_session.csv"))
        local = report(f"{task}_local_shap.csv").head(12)
        display_chart(
            px.bar(
                local.sort_values("SHAP contribution"),
                x="SHAP contribution",
                y="Feature",
                orientation="h",
                title="Local SHAP contributions",
            )
        )
        display_table(report(f"{task}_lime.csv"))
        st.caption(
            "LIME is a local approximation. Encoded and scaled feature values describe the model input space."
        )


st.sidebar.title("EV Charging Demand")
st.sidebar.caption("Student: Nikita Kate")
page = st.sidebar.radio(
    "Navigation",
    [
        "Usage overview",
        "Session prediction",
        "Model evaluation",
        "Daily forecast",
        "Explainability",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Charging Record dataset · 2021–2022")
if not PROCESSED.exists() or not (MODELS / "charging_models.joblib").exists():
    st.error(
        "Model artifacts are missing. Run `python -m src.train` from the project folder, then refresh."
    )
    st.stop()

bundle = load_models()
meta = bundle["metadata"]
if page == "Usage overview":
    overview(load_data(), meta)
elif page == "Session prediction":
    prediction_page(bundle)
elif page == "Model evaluation":
    evaluation_page(meta)
elif page == "Daily forecast":
    forecast_page(meta)
else:
    explainability_page(meta)
