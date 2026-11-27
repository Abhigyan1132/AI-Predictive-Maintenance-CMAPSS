"""
AI Predictive Maintenance Dashboard — NASA C-MAPSS turbofan engines
Sensor data -> model -> Remaining Useful Life (RUL) -> maintenance risk

Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# --------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
MODEL_DIRS = [ROOT / "models", ROOT / "notebooks" / "models", ROOT]
DATA_DIRS = [ROOT / "data", ROOT / "notebooks", ROOT]
MODEL_NAMES = ["Random Forest", "LSTM", "GRU", "1D-CNN"]

SENSOR_LABELS = {
    "sensor_1": "T2 · fan inlet temperature", "sensor_2": "T24 · LPC outlet temperature",
    "sensor_3": "T30 · HPC outlet temperature", "sensor_4": "T50 · LPT outlet temperature",
    "sensor_5": "P2 · fan inlet pressure", "sensor_6": "P15 · bypass-duct pressure",
    "sensor_7": "P30 · HPC outlet pressure", "sensor_8": "Nf · physical fan speed",
    "sensor_9": "Nc · physical core speed", "sensor_10": "epr · engine pressure ratio",
    "sensor_11": "Ps30 · HPC outlet static pressure", "sensor_12": "phi · fuel flow / Ps30",
    "sensor_13": "NRf · corrected fan speed", "sensor_14": "NRc · corrected core speed",
    "sensor_15": "BPR · bypass ratio", "sensor_16": "farB · burner fuel-air ratio",
    "sensor_17": "htBleed · bleed enthalpy", "sensor_18": "Nf_dmd · demanded fan speed",
    "sensor_19": "PCNfR_dmd · demanded corrected fan speed", "sensor_20": "W31 · HPT coolant bleed",
    "sensor_21": "W32 · LPT coolant bleed",
}
RISK_COLORS = {"High": "#d64545", "Medium": "#e8a33d", "Low": "#3d9970"}
RISK_ORDER = ["High", "Medium", "Low"]


def sensor_label(s):
    return f"{s} — {SENSOR_LABELS.get(s, s)}"


# --------------------------------------------------------------------------- file helpers
def find_file(dirs, name):
    for d in dirs:
        p = d / name
        if p.exists():
            return p
    return None


def model_filename(name, fd):
    ext = "joblib" if name == "Random Forest" else "keras"
    return f"{name.replace(' ', '_')}_{fd}.{ext}"


def available_subsets():
    found = set()
    for d in MODEL_DIRS:
        for p in d.glob("preprocessing_FD*.joblib"):
            found.add(p.stem.split("_")[-1])
    return sorted(found)


def available_models(fd):
    return [n for n in MODEL_NAMES if find_file(MODEL_DIRS, model_filename(n, fd)) is not None]


@st.cache_resource(show_spinner="Loading preprocessing…")
def load_preprocessing(fd):
    return joblib.load(find_file(MODEL_DIRS, f"preprocessing_{fd}.joblib"))


@st.cache_resource(show_spinner="Loading model…")
def load_model(fd, name):
    path = find_file(MODEL_DIRS, model_filename(name, fd))
    if name == "Random Forest":
        return joblib.load(path)
    from tensorflow import keras  # imported lazily so the Random Forest works without TensorFlow
    return keras.models.load_model(path)


@st.cache_data(show_spinner="Loading engine data…")
def load_test_data(fd):
    p = find_file(DATA_DIRS, f"test_{fd}.csv")
    if p is None:
        return None, None
    df = pd.read_csv(p).sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)
    r = find_file(DATA_DIRS, f"RUL_{fd}.csv")
    rul = pd.read_csv(r)["true_rul"].values if r is not None else None
    return df, rul


# --------------------------------------------------------------------------- core logic
# These mirror the preprocessing used in the training notebook.
def add_condition(df, pre):
    df = df.copy()
    if pre["multi_condition"]:
        settings = [c for c in df.columns if c.startswith("setting_")]
        df["cond"] = pre["kmeans"].predict(df[settings])
    else:
        df["cond"] = 0
    return df


def scale(df, pre):
    out = df.copy()
    feats = pre["features"]
    out[feats] = out[feats].astype("float64")
    for c, sc in pre["scalers"].items():
        m = out["cond"] == c
        if m.any():
            out.loc[m, feats] = sc.transform(df.loc[m, feats])
    return out


def summarize_windows(X):
    last = X[:, -1, :]
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    t = np.arange(X.shape[1], dtype="float32")
    t -= t.mean()
    slope = ((X - mean[:, None, :]) * t[None, :, None]).sum(axis=1) / (t ** 2).sum()
    return np.hstack([last, mean, std, slope])


def all_cycle_windows(arr, window):
    """One window ending at every cycle; the start of the history is padded with the first row."""
    padded = np.vstack([np.repeat(arr[:1], window - 1, axis=0), arr])
    return np.lib.stride_tricks.sliding_window_view(padded, window, axis=0).transpose(0, 2, 1)


def predict_rul(model, name, X, rul_cap):
    if name == "Random Forest":
        p = model.predict(summarize_windows(X))
    else:
        p = model.predict(X, batch_size=1024, verbose=0).ravel() * rul_cap
    return np.clip(p, 0, rul_cap)


def risk_category(rul, high_below, medium_below):
    if rul < high_below:
        return "High"
    if rul < medium_below:
        return "Medium"
    return "Low"


@st.cache_data(show_spinner=False)
def engine_trajectory(fd, name, unit):
    """Predicted RUL after every observed cycle of one engine."""
    pre = load_preprocessing(fd)
    model = load_model(fd, name)
    df, _ = load_test_data(fd)
    eng = scale(add_condition(df[df["unit_number"] == unit], pre), pre)
    X = all_cycle_windows(eng[pre["features"]].values.astype("float32"), pre["window"])
    return predict_rul(model, name, X, pre["rul_cap"])


@st.cache_data(show_spinner="Scoring all engines…")
def fleet_predictions(fd, name):
    """Predicted RUL at the last observed cycle of every test engine."""
    pre = load_preprocessing(fd)
    model = load_model(fd, name)
    df, rul = load_test_data(fd)
    feats, window, cap = pre["features"], pre["window"], pre["rul_cap"]
    scaled = scale(add_condition(df, pre), pre)
    units, X = [], []
    for unit, g in scaled.groupby("unit_number"):
        arr = g[feats].values.astype("float32")
        if len(arr) < window:
            arr = np.vstack([np.repeat(arr[:1], window - len(arr), axis=0), arr])
        X.append(arr[-window:])
        units.append(int(unit))
    pred = predict_rul(model, name, np.stack(X), cap)
    out = pd.DataFrame({
        "unit_number": units,
        "cycles_observed": df.groupby("unit_number")["time_cycles"].max().values,
        "predicted_RUL": pred.round(1),
    })
    if rul is not None:
        out["true_RUL"] = np.minimum(rul, cap)
    return out


# --------------------------------------------------------------------------- UI
def main():
    st.set_page_config(page_title="Turbofan Predictive Maintenance", page_icon="✈️", layout="wide")
    st.title("Intelligent Asset Health Monitoring & Predictive Maintenance using Deep Learning")
    st.caption("NASA C-MAPSS · sensor data → model → remaining useful life (RUL) → maintenance risk")

    subsets = available_subsets()
    if not subsets:
        st.error("No trained artifacts found. Run the notebook first so that `models/preprocessing_FD001.joblib` "
                 "and the model files exist, then put the `models/` folder next to `app.py`.")
        st.stop()

    # ---- sidebar
    sb = st.sidebar
    sb.header("Controls")
    fd = sb.selectbox("Dataset", subsets) if len(subsets) > 1 else subsets[0]
    pre = load_preprocessing(fd)
    cap = pre["rul_cap"]

    models_avail = available_models(fd)
    if not models_avail:
        st.error(f"No model files found for {fd} in `models/`.")
        st.stop()
    default_idx = models_avail.index(pre["best_model"]) if pre["best_model"] in models_avail else 0
    model_name = sb.selectbox("Model", models_avail, index=default_idx,
                              help="Defaults to the model with the best validation RMSE in the notebook.")

    df, rul_true = load_test_data(fd)
    if df is None:
        st.error(f"`test_{fd}.csv` not found. Put it in a `data/` folder next to `app.py`.")
        st.stop()
    units = [int(u) for u in sorted(df["unit_number"].unique())]
    unit = sb.selectbox("Engine (unseen test engine)", units)

    sb.subheader("Maintenance-risk thresholds")
    high_below = sb.slider("High risk if predicted RUL is below (cycles)", 5, 60, 30)
    medium_below = sb.slider("Medium risk if predicted RUL is below (cycles)", 20, cap, min(70, cap))
    if medium_below <= high_below:
        sb.warning("Medium threshold must be above the High threshold; adjusted automatically.")
        medium_below = high_below + 1

    # ---- selected engine
    eng = df[df["unit_number"] == unit].reset_index(drop=True)
    n_cycles = len(eng)
    traj = engine_trajectory(fd, model_name, unit)
    cycle = sb.slider("Replay: cycles observed so far", 1, n_cycles, n_cycles) if n_cycles > 1 else 1

    pred_now = float(traj[cycle - 1])
    risk = risk_category(pred_now, high_below, medium_below)
    true_now = None
    if rul_true is not None:
        true_now = min(float(rul_true[units.index(unit)]) + (n_cycles - cycle), cap)

    # ---- headline numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cycles observed", cycle)
    c2.metric("Predicted remaining cycles", f"{'≥ ' if pred_now >= cap - 0.5 else ''}{pred_now:.0f}")
    c3.markdown(
        f"<div style='font-size:0.85rem;color:gray'>Maintenance risk</div>"
        f"<div style='display:inline-block;margin-top:4px;padding:6px 18px;border-radius:8px;"
        f"background:{RISK_COLORS[risk]};color:white;font-weight:700;font-size:1.4rem'>{risk}</div>",
        unsafe_allow_html=True,
    )
    if true_now is not None:
        c4.metric("True RUL (NASA test label)", f"{true_now:.0f}",
                  delta=f"{pred_now - true_now:+.0f} prediction error", delta_color="off")
    else:
        c4.metric("True RUL (NASA test label)", "n/a")

    advice = {
        "High": f"Plan maintenance at the next opportunity — the model expects failure within about {pred_now:.0f} cycles.",
        "Medium": "Schedule maintenance within the next planning window and monitor the sensor trends closely.",
        "Low": "No action needed now. Continue routine monitoring.",
    }[risk]
    {"High": st.error, "Medium": st.warning, "Low": st.success}[risk](advice)

    tab_sensors, tab_rul, tab_fleet = st.tabs(["Sensor trends", "RUL over time", "Fleet overview"])

    # ---- tab 1: sensor trends
    with tab_sensors:
        feats = pre["features"]
        defaults = [s for s in ["sensor_2", "sensor_4", "sensor_11", "sensor_12"] if s in feats] or feats[:4]
        chosen = st.multiselect("Sensors to show", feats, default=defaults, format_func=sensor_label)
        view = st.radio("Values", ["Raw", "Scaled (0–1, per operating condition)"], horizontal=True)
        if chosen:
            if view == "Raw":
                data = eng
            else:
                data = scale(add_condition(eng, pre), pre)
            data = data.iloc[:cycle]
            fig = make_subplots(rows=len(chosen), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                                subplot_titles=[sensor_label(s) for s in chosen])
            for i, s in enumerate(chosen, start=1):
                fig.add_trace(go.Scatter(x=data["time_cycles"], y=data[s], mode="lines", name=s,
                                         line=dict(width=1.6), showlegend=False), row=i, col=1)
            fig.update_xaxes(title_text="cycle", row=len(chosen), col=1)
            fig.update_layout(height=max(280, 210 * len(chosen)), margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig)
        else:
            st.info("Pick at least one sensor.")
        if pre["multi_condition"]:
            st.caption("This subset mixes six operating conditions, so raw sensor values jump with the condition. "
                       "The scaled view normalises each sensor within its condition.")

    # ---- tab 2: RUL over time
    with tab_rul:
        cycles = np.arange(1, cycle + 1)
        fig = go.Figure()
        fig.add_hrect(y0=0, y1=high_below, fillcolor=RISK_COLORS["High"], opacity=0.13, line_width=0)
        fig.add_hrect(y0=high_below, y1=medium_below, fillcolor=RISK_COLORS["Medium"], opacity=0.13, line_width=0)
        fig.add_hrect(y0=medium_below, y1=cap + 5, fillcolor=RISK_COLORS["Low"], opacity=0.10, line_width=0)
        fig.add_trace(go.Scatter(x=cycles, y=traj[:cycle], mode="lines", name=f"Predicted RUL ({model_name})",
                                 line=dict(width=2.5, color="#1f4e79")))
        if rul_true is not None:
            true_curve = np.minimum(float(rul_true[units.index(unit)]) + (n_cycles - cycles), cap)
            fig.add_trace(go.Scatter(x=cycles, y=true_curve, mode="lines", name="True RUL (capped)",
                                     line=dict(width=2, dash="dash", color="black")))
        fig.update_layout(xaxis_title="cycle", yaxis_title="remaining useful life (cycles)",
                          yaxis=dict(range=[0, cap + 5]), height=430, margin=dict(l=10, r=10, t=20, b=10),
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig)
        st.caption(f"Background colours show the risk bands. Predictions are capped at {cap} cycles (the model was "
                   f"trained on a capped RUL). Predictions for the first {pre['window']} cycles use a padded window "
                   f"and are less reliable.")

    # ---- tab 3: fleet overview
    with tab_fleet:
        fl = fleet_predictions(fd, model_name).copy()
        fl["risk"] = fl["predicted_RUL"].apply(lambda r: risk_category(r, high_below, medium_below))
        counts = fl["risk"].value_counts().reindex(RISK_ORDER).fillna(0).astype(int)
        left, right = st.columns([1, 2])
        with left:
            fig = go.Figure(go.Bar(x=counts.index, y=counts.values,
                                   marker_color=[RISK_COLORS[r] for r in counts.index], text=counts.values,
                                   textposition="outside"))
            fig.update_layout(title="Engines per risk category", height=340, margin=dict(l=10, r=10, t=50, b=10),
                              yaxis=dict(range=[0, max(1, counts.max()) * 1.2]))
            st.plotly_chart(fig)
        with right:
            st.markdown("**Engines ranked by urgency** (lowest predicted RUL first)")
            st.dataframe(fl.sort_values("predicted_RUL").reset_index(drop=True), hide_index=True, height=300)
        if "true_RUL" in fl:
            err = fl["predicted_RUL"] - fl["true_RUL"]
            st.caption(f"{model_name} on all {len(fl)} unseen {fd} test engines: "
                       f"RMSE {np.sqrt((err ** 2).mean()):.2f} cycles, MAE {err.abs().mean():.2f} cycles.")

    st.divider()
    st.caption("Risk thresholds are adjustable planning assumptions, not part of the NASA dataset. "
               "Built on NASA C-MAPSS turbofan degradation data.")


if __name__ == "__main__":
    main()
