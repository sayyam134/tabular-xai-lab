"""Interactive companion to the recorded benchmark."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tabular_xai.artifacts import startup
from tabular_xai.attribution import background, explain
from tabular_xai.data import FEATURES, make_data
from tabular_xai.evaluation import evaluate
from tabular_xai.models import Config, predictors
from tabular_xai.report import findings
from tabular_xai.sensitivity import explain_row

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "study"
COLORS = ["#116A75", "#B04F20", "#514597"]
PAGES = [
    "Overview",
    "Dataset Explorer",
    "Model Performance",
    "Global Explainability",
    "Local Explainability",
    "Explanation Stability",
    "Research Findings",
]
st.set_page_config(page_title="Tabular XAI Lab", layout="wide")


@st.cache_resource
def fitted():
    return startup(ROOT / "artifacts/default")


@st.cache_data
def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / f"{name}.csv")


def chart(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=75, r=25, t=50, b=55),
        colorway=COLORS,
        legend=dict(orientation="h", y=-0.25, title_text=""),
    )
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def bars(df, x, y, title):
    chart(
        px.bar(
            df,
            x=x,
            y=y,
            color="model",
            barmode="group",
            title=title,
            color_discrete_sequence=COLORS,
        )
    )


def overview():
    st.subheader("Do accurate models rely on the same features?")
    st.write(
        "A noisy copy of a genuine signal lets us test whether an input looks dispensable when a second feature carries much of the same information."
    )
    scores = read("metrics").query("design=='resampled'")
    for col, (name, frame) in zip(st.columns(3), scores.groupby("model"), strict=True):
        col.metric(
            name.replace("_", " ").title(),
            f"{frame.roc_auc.mean():.3f}",
            help="Mean held-out ROC-AUC across five regenerated datasets",
        )
    st.caption("Mean ROC-AUC  ·  5 seeds  /  3,600 observations per seed  /  900 held out")
    a, b = st.columns([3, 2])
    with a:
        df = (
            read("grouped")
            .query("design=='resampled'")
            .groupby(["model", "group"], as_index=False)
            .mean(numeric_only=True)
        )
        bars(
            df[df.group.isin(["signal_a", "proxy_a", "signal_a+proxy_a"])],
            "group",
            "mean_auc_drop",
            "ROC-AUC lost after shuffling",
        )
    with b:
        st.markdown("#### Reading the experiment")
        st.write(
            "The forest averages decision trees. The neural network learns nonlinear combinations. Logistic regression provides an additive baseline on the log-odds scale."
        )
        st.write(
            "Compare the joint drop with the signal alone. A larger joint drop suggests the fitted model can use information shared by the pair."
        )
        st.caption("Synthetic binary classification · No causal or clinical inference")


def dataset():
    x, y = make_data(3600, 42)
    df = pd.DataFrame(x, columns=FEATURES)
    st.latex(r"Y=\mathbf{1}[1.4a+1.7bc+0.65(c^2-1)+\epsilon>0]")
    st.write(
        "Independent standard normal signals and controls. The proxy adds Gaussian noise (SD 0.2) to a. Target noise has SD 0.65."
    )
    f = st.selectbox("Distribution", FEATURES)
    left, right = st.columns(2)
    with left:
        chart(px.histogram(df, x=f, nbins=40, title="Feature distribution"))
        chart(
            px.scatter(
                df,
                x="signal_a",
                y="proxy_a",
                opacity=0.25,
                title="Shared signal",
                render_mode="svg",
            )
        )
    with right:
        chart(
            px.bar(
                x=["Negative", "Positive"],
                y=np.bincount(y),
                title="Target counts",
                labels={"x": "Class", "y": "Rows"},
            )
        )
        chart(
            px.imshow(
                df.corr(),
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Pearson correlation",
            ),
            400,
        )


def performance():
    _, x, _, y = Config().split()
    scores, curves = evaluate(fitted(), x, y)
    st.caption("Live models · Seed 42 · Decision threshold 0.50")
    st.dataframe(scores.iloc[:, :7].style.format("{:.4f}"))
    for col, title, xlab, ylab in zip(
        st.columns(3),
        ["ROC", "Precision–recall", "Calibration"],
        ["False positive rate", "Recall", "Predicted probability"],
        ["True positive rate", "Precision", "Observed rate"],
        strict=True,
    ):
        with col:
            fig = go.Figure()
            for name, data in curves.items():
                a, b = data[title]
                fig.add_scatter(x=a, y=b, name=name, mode="lines")
            if title != "Precision–recall":
                fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dot"))
            chart(fig.update_layout(title=title, xaxis_title=xlab, yaxis_title=ylab), 420)
    for col, (name, r) in zip(st.columns(3), scores.iterrows(), strict=True):
        with col:
            chart(
                px.imshow(
                    r.iloc[-4:].to_numpy(int).reshape(2, 2),
                    text_auto=True,
                    title=name,
                    labels=dict(x="Predicted", y="Actual"),
                    color_continuous_scale="Blues",
                    x=["0", "1"],
                    y=["0", "1"],
                )
            )


def global_page():
    st.caption("Seed 42 · SHAP uses 100 test observations. Permutations use all 900.")
    df = read("importance").query("design=='resampled' and seed==42")
    for col, (method, frame) in zip(st.columns(2), df.groupby("method"), strict=True):
        with col:
            bars(
                frame,
                "feature",
                "value",
                "Mean |SHAP| in probability units" if method == "SHAP" else "Mean ROC-AUC decrease",
            )
    bars(
        read("grouped").query("design=='resampled' and seed==42"),
        "group",
        "mean_auc_drop",
        "Matched shuffles and paired difference",
    )
    st.write("Rank agreement · Spearman and top-three overlap")
    st.dataframe(
        read("agreement").query("design=='resampled' and seed==42").iloc[:, :6], hide_index=True
    )


def local():
    sample = json.loads((ROOT / "sample.json").read_text())
    x = Config().split()[0]
    med = np.median(x, axis=0)

    def reset():
        for tag in ["A", "B"]:
            for j, f in enumerate(FEATURES):
                st.session_state[tag + f] = sample[f] if tag == "A" else float(round(med[j], 2))

    if "Asignal_a" not in st.session_state:
        reset()
    st.button("Reset A to API example and B to rounded medians", on_click=reset)
    models = fitted()
    name = st.selectbox("Explain both inputs with", list(models))
    pred = predictors(models)
    for tag, col, widget in zip(
        ["A", "B"], st.columns(2), [st.slider, st.number_input], strict=True
    ):
        with col:
            st.markdown(f"#### Input {tag}")
            row = np.array(
                [
                    widget(
                        f,
                        -10.0,
                        10.0,
                        step=0.01,
                        key=tag + f,
                        help="Raw feature value. Extreme combinations may be outside the training distribution.",
                    )
                    for f in FEATURES
                ]
            )
            st.dataframe(
                pd.DataFrame(
                    {"P(positive)": {k: float(fn(row[None])[0]) for k, fn in pred.items()}}
                ).style.format("{:.5f}")
            )
            masks = pd.DataFrame(explain_row({name: pred[name]}, row, med))
            chart(
                px.bar(
                    masks,
                    x="feature",
                    y="probability_change",
                    title=f"{tag} · Masked minus original",
                    hover_data=["replacement", "masked_probability"],
                )
            )
            exp = explain(name, models[name], row[None], background(x))
            fig = go.Figure(
                go.Waterfall(
                    x=["Base", *FEATURES, "Prediction"],
                    measure=["absolute"] + ["relative"] * 6 + ["total"],
                    y=[exp.base_values[0], *exp.values[0], 0],
                    increasing_marker_color=COLORS[0],
                    decreasing_marker_color=COLORS[1],
                )
            )
            chart(fig.update_layout(title=f"{tag} · SHAP contributions to P(positive)"), 410)


def stability():
    design = st.radio(
        "Vary",
        ["resampled", "training"],
        horizontal=True,
        help="Training holds the dataset, split, background and perturbations fixed.",
    )

    def select(key):
        df = read(key)
        return df[df.design == design]

    chart(
        px.line(
            select("metrics").sort_values("seed"),
            x="seed",
            y="roc_auc",
            color="model",
            markers=True,
            title="Performance across seeds",
        )
    )
    method = st.radio("Rank by", ["SHAP", "Permutation"], horizontal=True)
    df = select("importance")
    chart(
        px.box(
            df[df.method == method],
            x="feature",
            y="rank",
            color="model",
            points="all",
            title="Feature ranks · 1 is highest",
        )
    )
    bars(
        select("noise").groupby(["feature", "model"], as_index=False).fraction_ge_005.mean(),
        "feature",
        "fraction_ge_005",
        "Fraction with |SHAP| ≥ 0.05",
    )
    chart(
        px.scatter(
            select("robustness"),
            x="delta_p",
            y="attribution_mae",
            color="model",
            hover_data=["seed", "row", "spearman", "overlap"],
            title="Absolute prediction change vs mean absolute SHAP change",
        )
    )


def research():
    st.markdown(findings({k: read(k) for k in ["metrics", "grouped"]}))
    st.write(
        "Every model uses the same stratified split within each run. Twelve paired shuffles measure reliance. SHAP averages over 32 training rows. Small Gaussian perturbations have SD 5% of each training feature’s SD."
    )
    st.warning(
        "Five synthetic samples give descriptive variability. Mixing correlated columns can create unlikely rows. Attributions describe a fitted model and cannot establish causation."
    )
    key = st.selectbox("Export table", sorted(p.stem for p in OUT.glob("*.csv")))
    st.dataframe(read(key), hide_index=True)
    st.download_button("Download CSV", (OUT / f"{key}.csv").read_bytes(), f"{key}.csv", "text/csv")


st.sidebar.markdown("### Research notebook")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.caption("CPU benchmark · Synthetic data only")
st.title("Tabular XAI Lab")
st.caption("Comparative Analysis of Machine Learning Models and Explainable AI Methods")
if page != PAGES[0]:
    st.header(page)
[overview, dataset, performance, global_page, local, stability, research][PAGES.index(page)]()
