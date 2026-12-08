import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

from scipy.stats import t
from io import BytesIO
from datetime import datetime, timezone
from xml.sax.saxutils import escape
from urllib.request import Request, urlopen
from time import time_ns

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
from matplotlib.figure import Figure

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Weyland-Yutani Mining Dashboard",
    page_icon="⛏️",
    layout="wide"
)

st.title("⛏️ Weyland-Yutani | Mining Analytics Dashboard")
st.caption("Mining Production Analytics & Anomaly Detection")


# ==========================================
# 2. GOOGLE SHEETS DATA SOURCE
# ==========================================

CSV_URL = (
    "https://docs.google.com/spreadsheets/d/e/"
    "2PACX-1vRZtu1KO0ctCgnXzrTZHUFQqx9MnGLYDI83FvoqU0ZFFMZTOh2T_REmiMfnruF2sTbwJb5qVdk-N9i-/"
    "pub?gid=343526742&single=true&output=csv"
)

# The same Final_Data tab through the normal spreadsheet export URL.
# Used only when the published CSV cannot be loaded or validated.
DIRECT_CSV_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1IUZmwIkuj8L2STGQUX6NU71RTa9_pq6ijiamnMPwP_c/"
    "export?format=csv&gid=343526742"
)


class SourceDataError(ValueError):
    pass


def parse_sheet_dates(values):
    """Parse date strings and Google Sheets serial dates without losing rows."""
    raw = values.astype("string").str.strip()

    # Google Sheets may return dates as serial day numbers instead of text.
    # A five- or six-digit number is not an ISO date or a four-digit year.
    serial_mask = raw.str.fullmatch(r"[0-9]{5,6}(?:\.0+)?", na=False)

    # Parse text dates individually, including mixed ISO and locale formats.
    parsed = pd.to_datetime(
        raw.mask(serial_mask),
        format="mixed",
        errors="coerce",
        utc=True
    ).dt.tz_convert(None).dt.normalize().copy()

    if serial_mask.any():
        serial = pd.to_numeric(raw[serial_mask], errors="coerce")
        parsed.loc[serial_mask] = pd.to_datetime(
            serial.astype(float),
            unit="D",
            origin="1899-12-30",
            errors="coerce"
        )

    return raw, parsed


def validate_source(frame):
    frame = frame.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed:")]

    # Empty trailing rows from a published spreadsheet are not observations.
    frame = frame.replace(r"^\s*$", np.nan, regex=True).dropna(how="all")

    if frame.empty or "Date" not in frame.columns:
        raise SourceDataError("Dataset is empty or Date column is missing.")

    raw_dates, parsed_dates = parse_sheet_dates(frame["Date"])
    invalid = parsed_dates.isna()

    if invalid.any():
        examples = [
            f"sheet row {int(idx) + 2}: {value!r}"
            for idx, value in raw_dates[invalid].head(8).items()
        ]
        raise SourceDataError(
            f"Invalid dates: {int(invalid.sum())} of {len(frame)} rows. "
            + "; ".join(examples)
        )

    frame["Date"] = parsed_dates

    if frame["Date"].duplicated().any():
        raise SourceDataError("Duplicate dates found in the dataset.")

    mine_names = [c for c in frame.columns if c not in ["Date", "Total Output"]]
    if not mine_names:
        raise SourceDataError("No mines found in the dataset.")

    # Convert nullable string columns to regular numeric columns for NumPy.
    frame[mine_names] = frame[mine_names].apply(
        lambda column: pd.to_numeric(column, errors="coerce").astype(float)
    ).replace([np.inf, -np.inf], np.nan)

    return frame.sort_values("Date").reset_index(drop=True)


def load_mining_source():
    errors = []

    for label, url in [
        ("Published CSV", CSV_URL),
        ("Direct CSV export", DIRECT_CSV_URL),
    ]:
        try:
            # Avoid reusing a cached response during a manual refresh.
            request = Request(
                f"{url}&_refresh={time_ns()}",
                headers={
                    "Cache-Control": "no-cache",
                    "Pragma": "no-cache",
                    "User-Agent": "Mozilla/5.0"
                }
            )
            with urlopen(request, timeout=15) as response:
                content = response.read()
            if content.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                raise SourceDataError("Google returned HTML instead of CSV.")

            frame = pd.read_csv(BytesIO(content), dtype="string", encoding="utf-8-sig")
            return validate_source(frame), label

        except Exception as exc:
            errors.append(f"{label}: {exc}")

    raise SourceDataError(" | ".join(errors))


refresh_data = st.button("🔄 Refresh data from Google Sheets")

# Only store validated snapshots. A failed refresh must not destroy good data.
if refresh_data or "validated_mining_source" not in st.session_state:
    try:
        loaded_frame, source_label = load_mining_source()
        st.session_state["validated_mining_source"] = loaded_frame
        st.session_state["source_label"] = source_label
        st.session_state.pop("source_refresh_error", None)
        st.session_state["source_version"] = st.session_state.get("source_version", 0) + 1
        st.session_state.pop("pdf_report", None)
        st.session_state["loaded_at"] = datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    except Exception as exc:
        if "validated_mining_source" not in st.session_state:
            st.error("Could not load valid mining data. Check Final_Data and refresh again.")
            st.write(str(exc))
            st.caption(f"Pandas version: {pd.__version__}")
            st.stop()
        else:
            st.session_state["source_refresh_error"] = str(exc)

if "source_refresh_error" in st.session_state:
    st.warning("Refresh failed. Showing the last successfully validated dataset.")
    with st.expander("Refresh error details"):
        st.write(st.session_state["source_refresh_error"])
        st.caption(f"Pandas version: {pd.__version__}")

st.caption(
    f"Last successful data refresh: {st.session_state.get('loaded_at', 'Unknown')}"
    f" | {st.session_state.get('source_label', 'Google Sheets')}"
)


# ==========================================
# 3. DATA VALIDATION AND CLEANING
# ==========================================

# Data has already been validated before being saved in session state.
df = st.session_state["validated_mining_source"].copy()
mines = [col for col in df.columns if col not in ["Date", "Total Output"]]

if df[mines].isna().any().any():

    st.warning("Some production values are missing or invalid. Total production excludes days with incomplete mine data.")

    missing_values = df[mines].isna().sum()

    st.write(
        missing_values[missing_values > 0]
    )

    st.dataframe(
        df[df[mines].isna().any(axis=1)]
    )

df = df.sort_values("Date").reset_index(drop=True)

if (df["Date"].diff().dropna() != pd.Timedelta(days=1)).any():

    st.warning(
        "The dataset contains date gaps. "
        "Moving averages use previous observations."
    )

df["Total Output"] = df[mines].sum(
    axis=1,
    min_count=len(mines)
)

analysis_columns = mines + ["Total Output"]


# ==========================================
# 4. SIDEBAR ANALYSIS PARAMETERS
# ==========================================

st.sidebar.header("Analysis Settings")

iqr_multiplier = st.sidebar.slider(
    "IQR Multiplier",
    min_value=0.5,
    max_value=3.0,
    value=1.5,
    step=0.1
)

z_threshold = st.sidebar.slider(
    "Z-score Threshold",
    min_value=1.0,
    max_value=4.0,
    value=3.0,
    step=0.1
)

ma_window = st.sidebar.slider(
    "Moving Average Window",
    min_value=2,
    max_value=30,
    value=7,
    step=1
)

ma_threshold = st.sidebar.slider(
    "Moving Average Deviation (%)",
    min_value=5,
    max_value=100,
    value=30,
    step=5
)

grubbs_alpha = st.sidebar.slider(
    "Grubbs Significance Level",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.01
)

st.sidebar.divider()

st.sidebar.header("Chart Settings")

chart_type = st.sidebar.selectbox(
    "Chart Type",
    ["Line", "Bar", "Stacked"]
)

trend_degree = st.sidebar.selectbox(
    "Polynomial Trendline Degree",
    [1, 2, 3, 4]
)

show_trendlines = st.sidebar.checkbox(
    "Show Polynomial Trendlines",
    value=True
)

show_anomalies = st.sidebar.checkbox(
    "Highlight Anomalies",
    value=True
)

analysis_scope = st.sidebar.selectbox(
    "Analysis Scope",
    ["Individual Mines", "Total Output"]
)

if analysis_scope == "Total Output":

    selected_mines = ["Total Output"]

else:

    selected_mines = st.sidebar.multiselect(
        "Select Mines",
        options=mines,
        default=mines
    )

methods = [
    "IQR",
    "Z-score",
    "Moving Average",
    "Grubbs"
]

selected_methods = st.sidebar.multiselect(
    "Anomaly Detection Methods",
    options=methods,
    default=methods
)


# ==========================================
# 5. DESCRIPTIVE STATISTICS
# ==========================================

stats_df = pd.DataFrame({

    "Mean": df[analysis_columns].mean(),

    "Std Dev": df[analysis_columns].std(),

    "Median": df[analysis_columns].median(),

    "IQR": (
        df[analysis_columns].quantile(0.75)
        - df[analysis_columns].quantile(0.25)
    )

})

stats_df.index.name = "Mine"


# ==========================================
# 6. ANOMALY DETECTION FUNCTIONS
# ==========================================

ANOMALY_COLUMNS = [
    "Date",
    "Mine",
    "Output",
    "Method",
    "Anomaly Type",
    "Reference",
    "Statistic",
    "Threshold",
    "Details"
]


def anomaly_record(
    idx,
    mine,
    method,
    anomaly_type,
    reference,
    statistic,
    threshold,
    details
):

    return {
        "Date": df.loc[idx, "Date"],
        "Mine": mine,
        "Output": float(df.loc[idx, mine]),
        "Method": method,
        "Anomaly Type": anomaly_type,
        "Reference": reference,
        "Statistic": statistic,
        "Threshold": threshold,
        "Details": details
    }


# ==========================================
# 7. IQR ANOMALY DETECTION
# ==========================================

def detect_iqr():

    results = []

    for mine in analysis_columns:

        values = df[mine]

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - iqr_multiplier * iqr
        upper_bound = q3 + iqr_multiplier * iqr

        mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        for idx in values[mask].index:

            output = values.loc[idx]

            anomaly_type = (
                "Spike" if output > upper_bound else "Drop"
            )

            threshold = (
                upper_bound
                if anomaly_type == "Spike"
                else lower_bound
            )

            results.append(
                anomaly_record(
                    idx=idx,
                    mine=mine,
                    method="IQR",
                    anomaly_type=anomaly_type,
                    reference=values.median(),
                    statistic=output,
                    threshold=threshold,
                    details=(
                        f"Lower bound: {lower_bound:.2f}; "
                        f"Upper bound: {upper_bound:.2f}"
                    )
                )
            )

    return pd.DataFrame(
        results,
        columns=ANOMALY_COLUMNS
    )


# ==========================================
# 8. Z-SCORE ANOMALY DETECTION
# ==========================================

def detect_zscore():

    results = []

    for mine in analysis_columns:

        values = df[mine]

        mean = values.mean()
        std = values.std(ddof=1)

        if pd.isna(std) or std == 0:

            continue

        z_scores = (values - mean) / std

        mask = z_scores.abs() > z_threshold

        for idx in z_scores[mask].index:

            score = z_scores.loc[idx]

            results.append(
                anomaly_record(
                    idx=idx,
                    mine=mine,
                    method="Z-score",
                    anomaly_type=(
                        "Spike" if score > 0 else "Drop"
                    ),
                    reference=mean,
                    statistic=score,
                    threshold=z_threshold,
                    details=(
                        f"Mean: {mean:.2f}; "
                        f"Std Dev: {std:.2f}; "
                        f"Z-score: {score:.2f}"
                    )
                )
            )

    return pd.DataFrame(
        results,
        columns=ANOMALY_COLUMNS
    )


# ==========================================
# 9. MOVING AVERAGE ANOMALY DETECTION
# ==========================================

def detect_moving_average():

    results = []

    for mine in analysis_columns:

        values = df[mine]

        moving_avg = values.shift(1).rolling(
            window=ma_window
        ).mean()

        deviation_pct = (
            (values - moving_avg)
            / moving_avg.abs().where(moving_avg != 0)
        ) * 100

        mask = deviation_pct.abs() > ma_threshold

        for idx in deviation_pct[mask].index:

            deviation = deviation_pct.loc[idx]

            results.append(
                anomaly_record(
                    idx=idx,
                    mine=mine,
                    method="Moving Average",
                    anomaly_type=(
                        "Spike" if deviation > 0 else "Drop"
                    ),
                    reference=moving_avg.loc[idx],
                    statistic=deviation,
                    threshold=ma_threshold,
                    details=(
                        f"Moving average: "
                        f"{moving_avg.loc[idx]:.2f}; "
                        f"Deviation: {deviation:.2f}%"
                    )
                )
            )

    return pd.DataFrame(
        results,
        columns=ANOMALY_COLUMNS
    )


# ==========================================
# 10. GRUBBS' TEST
# ==========================================

def detect_grubbs():

    results = []

    for mine in analysis_columns:

        values = df[mine].dropna()

        n = len(values)

        if n < 3:

            continue

        mean = values.mean()

        std = values.std(ddof=1)

        if pd.isna(std) or std == 0:

            continue

        deviations = (values - mean).abs()

        extreme_idx = deviations.idxmax()

        extreme_value = values.loc[extreme_idx]

        g_stat = deviations.loc[extreme_idx] / std

        t_critical = t.ppf(
            1 - grubbs_alpha / (2 * n),
            df=n - 2
        )

        g_critical = (
            (n - 1) / np.sqrt(n)
        ) * np.sqrt(
            t_critical ** 2 /
            (n - 2 + t_critical ** 2)
        )

        if g_stat > g_critical:

            results.append(
                anomaly_record(
                    idx=extreme_idx,
                    mine=mine,
                    method="Grubbs",
                    anomaly_type=(
                        "Spike"
                        if extreme_value > mean
                        else "Drop"
                    ),
                    reference=mean,
                    statistic=g_stat,
                    threshold=g_critical,
                    details=(
                        f"G statistic: {g_stat:.2f}; "
                        f"G critical: {g_critical:.2f}; "
                        f"Alpha: {grubbs_alpha:.2f}"
                    )
                )
            )

    return pd.DataFrame(
        results,
        columns=ANOMALY_COLUMNS
    )


# ==========================================
# 11. RUN ALL ANOMALY DETECTION METHODS
# ==========================================

iqr_anomalies = detect_iqr()

z_anomalies = detect_zscore()

ma_anomalies = detect_moving_average()

grubbs_anomalies = detect_grubbs()

anomaly_frames = {
    "IQR": iqr_anomalies,
    "Z-score": z_anomalies,
    "Moving Average": ma_anomalies,
    "Grubbs": grubbs_anomalies
}

nonempty_frames = [
    frame for frame in anomaly_frames.values()
    if not frame.empty
]

if nonempty_frames:

    all_anomalies = pd.concat(
        nonempty_frames,
        ignore_index=True
    ).sort_values(["Date", "Mine"])

else:

    all_anomalies = pd.DataFrame(
        columns=ANOMALY_COLUMNS
    )

filtered_anomalies = all_anomalies[
    all_anomalies["Method"].isin(selected_methods)
]


# ==========================================
# 12. COMBINED ANOMALY SUMMARY
# ==========================================

def summarize_anomalies(data):

    if data.empty:

        return pd.DataFrame(
            columns=[
                "Date",
                "Mine",
                "Output",
                "Method",
                "Anomaly Type"
            ]
        )

    return (
        data.groupby(
            ["Date", "Mine", "Output"],
            as_index=False
        )
        .agg({
            "Method": lambda x: ", ".join(sorted(set(x))),
            "Anomaly Type": lambda x: ", ".join(sorted(set(x)))
        })
        .sort_values(["Date", "Mine"])
    )


anomaly_summary = summarize_anomalies(all_anomalies)

selected_summary = summarize_anomalies(
    filtered_anomalies[
        filtered_anomalies["Mine"].isin(selected_mines)
    ]
)


# ==========================================
# 13. KPI METRICS
# ==========================================

total_production = df["Total Output"].sum(min_count=1)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Mines",
    len(mines)
)

col2.metric(
    "Total Days",
    len(df)
)

col3.metric(
    "Total Production",
    f"{total_production:,.2f}"
    if pd.notna(total_production)
    else "N/A"
)

col4.metric(
    "Unique Anomalies",
    len(anomaly_summary)
)

st.divider()


# ==========================================
# 14. POLYNOMIAL TRENDLINE FUNCTION
# ==========================================

x_numeric = (
    df["Date"] - df["Date"].min()
).dt.total_seconds().to_numpy() / 86400


def calculate_trend(series):

    y = series.to_numpy(dtype=float)

    valid_mask = (
        np.isfinite(x_numeric)
        & np.isfinite(y)
    )

    if np.unique(x_numeric[valid_mask]).size <= trend_degree:

        return None

    model = np.polynomial.Polynomial.fit(
        x_numeric[valid_mask],
        y[valid_mask],
        deg=trend_degree
    )

    return model(x_numeric)


# ==========================================
# 15. CHART COLOR PALETTE
# ==========================================

PALETTE = [
    "#2563eb",
    "#f59e0b",
    "#10b981",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
    "#64748b",
    "#14b8a6",
    "#6366f1"
]

mine_colors = {
    mine: PALETTE[i % len(PALETTE)]
    for i, mine in enumerate(analysis_columns)
}


# ==========================================
# 16. INTERACTIVE PLOTLY CHART
# ==========================================

def build_plotly_chart(series_names):

    fig = go.Figure()

    for mine in series_names:

        color = mine_colors[mine]

        mine_anomalies = filtered_anomalies[
            filtered_anomalies["Mine"] == mine
        ]

        anomaly_labels = (
            mine_anomalies
            .groupby("Date")["Method"]
            .agg(lambda x: ", ".join(sorted(set(x))))
        )

        labels = df["Date"].map(
            anomaly_labels
        ).fillna("None")

        mask = df["Date"].isin(
            mine_anomalies["Date"]
        )

        if chart_type == "Line":

            fig.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=df[mine],
                    mode="lines",
                    name=mine,
                    line=dict(
                        color=color,
                        width=2
                    ),
                    customdata=labels,
                    hovertemplate=(
                        "%{x|%Y-%m-%d}<br>"
                        "Output: %{y:.2f}<br>"
                        "Methods: %{customdata}"
                    )
                )
            )

            if show_anomalies and mask.any():

                fig.add_trace(
                    go.Scatter(
                        x=df.loc[mask, "Date"],
                        y=df.loc[mask, mine],
                        mode="markers",
                        name=f"{mine} Anomalies",
                        marker=dict(
                            color="#ef4444",
                            size=10,
                            symbol="diamond",
                            line=dict(
                                color="white",
                                width=1
                            )
                        ),
                        customdata=labels.loc[mask],
                        hovertemplate=(
                            "%{x|%Y-%m-%d}<br>"
                            "Output: %{y:.2f}<br>"
                            "Methods: %{customdata}"
                        )
                    )
                )

        else:

            marker = dict(color=color)

            if show_anomalies:

                marker["line"] = dict(

                    color=[
                        "#ef4444" if flag else color
                        for flag in mask
                    ],

                    width=[
                        2.5 if flag else 0
                        for flag in mask
                    ]

                )

            fig.add_trace(
                go.Bar(
                    x=df["Date"],
                    y=df[mine],
                    name=mine,
                    marker=marker,
                    customdata=labels,
                    hovertemplate=(
                        "%{x|%Y-%m-%d}<br>"
                        "Output: %{y:.2f}<br>"
                        "Methods: %{customdata}"
                    )
                )
            )

    # Polynomial trendlines

    if show_trendlines and series_names:

        if chart_type == "Stacked" and len(series_names) > 1:

            trend_series = {

                "Combined Output": df[series_names].sum(
                    axis=1,
                    min_count=len(series_names)
                )

            }

        else:

            trend_series = {
                mine: df[mine]
                for mine in series_names
            }

        for name, series in trend_series.items():

            trend = calculate_trend(series)

            if trend is None:

                continue

            fig.add_trace(
                go.Scatter(
                    x=df["Date"],
                    y=trend,
                    mode="lines",
                    name=f"{name} Trend (Degree {trend_degree})",
                    line=dict(
                        color=mine_colors.get(name, "#94a3b8"),
                        dash="dash",
                        width=2
                    )
                )
            )

    if chart_type == "Stacked":

        fig.update_layout(barmode="relative")

    elif chart_type == "Bar":

        fig.update_layout(barmode="group")

    fig.update_layout(
        title="Mining Production, Trends and Anomalies",
        xaxis_title="Date",
        yaxis_title="Production Output",
        legend_title="Production Series",
        hovermode="closest",
        height=600,
        margin=dict(
            l=30,
            r=30,
            t=60,
            b=30
        )
    )

    fig.update_xaxes(
        rangeslider_visible=True
    )

    return fig


# ==========================================
# 17. DISPLAY INTERACTIVE CHART
# ==========================================

st.subheader("Interactive Production Analysis")

if selected_mines:

    fig = build_plotly_chart(selected_mines)

    st.plotly_chart(
        fig,
        width="stretch"
    )

    if show_anomalies:

        st.caption(
            "Red diamonds and red bar outlines represent "
            "anomalies detected by the selected methods."
        )

else:

    st.warning("Please select at least one mine.")


# ==========================================
# 18. DISPLAY DESCRIPTIVE STATISTICS
# ==========================================

st.subheader("Descriptive Statistics")

st.dataframe(
    stats_df.round(2),
    width="stretch"
)


# ==========================================
# 19. DISPLAY ANOMALY DETECTION RESULTS
# ==========================================

st.subheader("Anomaly Detection")

if len(df) <= ma_window:

    st.warning(
        "Not enough observations for the selected "
        "moving average window."
    )

tabs = st.tabs(methods)

for tab, method in zip(tabs, methods):

    with tab:

        result = anomaly_frames[method]

        spikes = int(
            (result["Anomaly Type"] == "Spike").sum()
        )

        drops = int(
            (result["Anomaly Type"] == "Drop").sum()
        )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Detected Anomalies",
            len(result)
        )

        metric2.metric(
            "Detected Spikes",
            spikes
        )

        metric3.metric(
            "Detected Drops",
            drops
        )

        if result.empty:

            st.info(
                f"No {method} anomalies detected."
            )

        else:

            st.dataframe(
                result.round(2),
                width="stretch",
                hide_index=True
            )

        if method == "Grubbs":

            st.caption(
                "Grubbs' test assumes approximately normal, "
                "independent observations and detects at most "
                "one outlier per series. Trend, seasonality and "
                "autocorrelation may affect the results."
            )

        if method == "Moving Average":

            st.caption(
                "Percentage deviation is calculated using "
                "the average of previous observations, "
                "excluding the current observation."
            )


# ==========================================
# 20. DISPLAY COMBINED SUMMARY
# ==========================================

st.subheader("Combined Anomaly Summary")

summary_col1, summary_col2 = st.columns(2)

summary_col1.metric(
    "Unique Anomalous Observations",
    len(selected_summary)
)

summary_col2.metric(
    "Total Method Detections",
    len(
        filtered_anomalies[
            filtered_anomalies["Mine"].isin(selected_mines)
        ]
    )
)

if selected_summary.empty:

    st.info("No anomalies detected for the selected filters.")

else:

    st.dataframe(
        selected_summary.round(2),
        width="stretch",
        hide_index=True
    )


# ==========================================
# 21. PDF CHART GENERATOR
# ==========================================

def create_pdf_chart(series_names, title):

    figure = Figure(
        figsize=(10, 4.8),
        facecolor="white"
    )

    ax = figure.add_subplot(111)

    dates = mdates.date2num(
        df["Date"].dt.to_pydatetime()
    )

    positive_bottom = np.zeros(len(df))

    negative_bottom = np.zeros(len(df))

    bar_width = 0.8 / max(len(series_names), 1)

    for i, mine in enumerate(series_names):

        values = df[mine].to_numpy(dtype=float)

        color = mine_colors[mine]

        mine_anomalies = all_anomalies[
            all_anomalies["Mine"] == mine
        ]

        mask = (
            df["Date"]
            .isin(mine_anomalies["Date"])
            .to_numpy()
        )

        if chart_type == "Line":

            ax.plot(
                dates,
                values,
                label=mine,
                color=color,
                linewidth=1.5
            )

            if show_anomalies:

                ax.scatter(
                    dates[mask],
                    values[mask],
                    color="#dc2626",
                    marker="D",
                    s=25,
                    zorder=5
                )

        elif chart_type == "Bar":

            offset = (
                i - (len(series_names) - 1) / 2
            ) * bar_width

            ax.bar(
                dates + offset,
                values,
                width=bar_width,
                label=mine,
                color=color,
                edgecolor=[
                    "#dc2626"
                    if flag and show_anomalies
                    else color
                    for flag in mask
                ],
                linewidth=[
                    1.5
                    if flag and show_anomalies
                    else 0
                    for flag in mask
                ]
            )

        else:

            safe_values = np.nan_to_num(values, nan=0.0)

            bottom = np.where(
                safe_values >= 0,
                positive_bottom,
                negative_bottom
            )

            ax.bar(
                dates,
                values,
                bottom=bottom,
                width=0.8,
                label=mine,
                color=color,
                edgecolor=[
                    "#dc2626"
                    if flag and show_anomalies
                    else color
                    for flag in mask
                ],
                linewidth=[
                    1.5
                    if flag and show_anomalies
                    else 0
                    for flag in mask
                ]
            )

            positive_bottom += np.maximum(
                safe_values,
                0
            )

            negative_bottom += np.minimum(
                safe_values,
                0
            )

    # Add polynomial trendlines

    if show_trendlines:

        if chart_type == "Stacked" and len(series_names) > 1:

            trend_series = {

                "Combined Output": df[series_names].sum(
                    axis=1,
                    min_count=len(series_names)
                )

            }

        else:

            trend_series = {
                mine: df[mine]
                for mine in series_names
            }

        for name, series in trend_series.items():

            trend = calculate_trend(series)

            if trend is not None:

                ax.plot(
                    dates,
                    trend,
                    color=mine_colors.get(name, "#334155"),
                    linestyle="--",
                    linewidth=1.6,
                    label=f"{name} Trend"
                )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Production Output")

    ax.grid(
        alpha=0.2,
        axis="y"
    )

    ax.xaxis_date()

    locator = mdates.AutoDateLocator()

    ax.xaxis.set_major_locator(locator)

    ax.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(locator)
    )

    ax.legend(
        fontsize=7,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3
    )

    figure.tight_layout()

    buffer = BytesIO()

    figure.savefig(
        buffer,
        format="png",
        dpi=160,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer


# ==========================================
# 22. PDF REPORT GENERATOR
# ==========================================

def build_pdf_report():

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=55,
        bottomMargin=45,
        title="Weyland-Yutani Mining Analytics Report",
        author="Weyland-Yutani Corporation"
    )

    styles = getSampleStyleSheet()

    styles["Title"].textColor = colors.HexColor(
        "#0f172a"
    )

    styles["Heading1"].textColor = colors.HexColor(
        "#1e3a5f"
    )

    styles["Heading2"].textColor = colors.HexColor(
        "#2563eb"
    )

    styles["BodyText"].leading = 15

    styles["BodyText"].spaceAfter = 6

    styles["Normal"].fontSize = 9

    story = []

    def paragraph(text, style="BodyText"):

        return Paragraph(
            escape(str(text)),
            styles[style]
        )

    def format_value(value):

        if pd.isna(value):

            return "N/A"

        if isinstance(value, pd.Timestamp):

            return value.strftime("%Y-%m-%d")

        if isinstance(
            value,
            (float, np.floating)
        ):

            return f"{value:,.2f}"

        return str(value)

    def add_table(headers, rows):

        table_data = [

            [
                paragraph(header, "Normal")
                for header in headers
            ]

        ]

        for row in rows:

            table_data.append(
                [
                    paragraph(format_value(value), "Normal")
                    for value in row
                ]
            )

        table = Table(
            table_data,
            repeatRows=1,
            colWidths=[
                doc.width / len(headers)
            ] * len(headers)
        )

        table.setStyle(
            TableStyle([

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#dbeafe")
                ),

                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                ),

                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#f1f5f9")
                    ]
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.25,
                    colors.HexColor("#cbd5e1")
                ),

                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                ),

                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    7
                )

            ])
        )

        story.append(table)

        story.append(Spacer(1, 14))

    def add_chart(series_names, title):

        chart_buffer = create_pdf_chart(
            series_names,
            title
        )

        image = Image(chart_buffer)

        scale = min(
            doc.width / image.imageWidth,
            320 / image.imageHeight
        )

        image.drawWidth = image.imageWidth * scale

        image.drawHeight = image.imageHeight * scale

        story.append(image)

        story.append(Spacer(1, 12))

    def page_footer(canvas, document):

        canvas.saveState()

        page_width, page_height = A4

        canvas.setStrokeColor(
            colors.HexColor("#cbd5e1")
        )

        canvas.line(
            40,
            page_height - 35,
            page_width - 40,
            page_height - 35
        )

        canvas.setFont(
            "Helvetica-Bold",
            8
        )

        canvas.setFillColor(
            colors.HexColor("#334155")
        )

        canvas.drawString(
            40,
            page_height - 27,
            "WEYLAND-YUTANI CORPORATION"
        )

        canvas.setFont(
            "Helvetica",
            8
        )

        canvas.drawString(
            40,
            25,
            "Mining Operations | Analytics Report"
        )

        canvas.drawRightString(
            page_width - 40,
            25,
            f"Page {document.page}"
        )

        canvas.restoreState()

    # ======================================
    # PDF SECTION 1. EXECUTIVE SUMMARY
    # ======================================

    story.append(
        paragraph(
            "WEYLAND-YUTANI",
            "Title"
        )
    )

    story.append(
        paragraph(
            "Mining Operations Analytics Report",
            "Heading1"
        )
    )

    generated_at = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    story.append(
        paragraph(
            f"Generated: {generated_at}"
        )
    )

    story.append(
        paragraph(
            "Data source: Google Sheets Mining Ops Simulator"
        )
    )

    story.append(
        paragraph(
            f"Source refreshed: "
            f"{st.session_state.get('loaded_at', 'Unknown')}"
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        paragraph(
            "1. Executive Summary",
            "Heading1"
        )
    )

    add_table(
        ["Metric", "Value"],
        [
            ["Total Mines", len(mines)],
            ["Total Days", len(df)],
            ["Start Date", df["Date"].min()],
            ["End Date", df["Date"].max()],
            ["Total Production", total_production],
            ["Unique Anomalous Observations", len(anomaly_summary)],
            ["Total Method Detections", len(all_anomalies)]
        ]
    )

    story.append(
        paragraph(
            "This report evaluates daily mining production, "
            "descriptive statistics, production trends and "
            "statistical anomalies across all mines and total output."
        )
    )

    story.append(
        paragraph(
            "The PDF includes all mines and all detection methods, "
            "regardless of the dashboard selection filters."
        )
    )

    # ======================================
    # PDF SECTION 2. ANALYSIS PARAMETERS
    # ======================================

    story.append(
        paragraph(
            "2. Analysis Parameters",
            "Heading1"
        )
    )

    add_table(
        ["Parameter", "Selected Value"],
        [
            ["IQR Multiplier", iqr_multiplier],
            ["Z-score Threshold", z_threshold],
            ["Moving Average Window", ma_window],
            ["Moving Average Threshold (%)", ma_threshold],
            ["Grubbs Alpha", grubbs_alpha],
            ["Chart Type", chart_type],
            ["Polynomial Degree", trend_degree],
            ["Show Trendlines", show_trendlines],
            ["Highlight Anomalies", show_anomalies]
        ]
    )

    # ======================================
    # PDF SECTION 3. DESCRIPTIVE STATISTICS
    # ======================================

    story.append(PageBreak())

    story.append(
        paragraph(
            "3. Descriptive Statistics",
            "Heading1"
        )
    )

    stats_rows = []

    for mine, row in stats_df.iterrows():

        stats_rows.append([
            mine,
            row["Mean"],
            row["Std Dev"],
            row["Median"],
            row["IQR"]
        ])

    add_table(
        [
            "Mine",
            "Mean",
            "Std Dev",
            "Median",
            "IQR"
        ],
        stats_rows
    )

    story.append(
        paragraph(
            "Mean represents average daily production. "
            "Standard deviation measures variability. "
            "Median is the middle observation, and IQR is "
            "the difference between the 75th and 25th percentiles."
        )
    )

    # ======================================
    # PDF SECTION 4. ANOMALY SUMMARY
    # ======================================

    story.append(
        paragraph(
            "4. Anomaly Detection Summary",
            "Heading1"
        )
    )

    summary_rows = []

    for method, result in anomaly_frames.items():

        spikes = int(
            (result["Anomaly Type"] == "Spike").sum()
        )

        drops = int(
            (result["Anomaly Type"] == "Drop").sum()
        )

        summary_rows.append([
            method,
            len(result),
            spikes,
            drops
        ])

    add_table(
        ["Method", "Detections", "Spikes", "Drops"],
        summary_rows
    )

    per_mine_rows = []

    for mine in analysis_columns:

        row = [mine]

        for method in methods:

            count = len(
                all_anomalies[
                    (all_anomalies["Mine"] == mine)
                    & (all_anomalies["Method"] == method)
                ]
            )

            row.append(count)

        per_mine_rows.append(row)

    add_table(
        ["Mine", "IQR", "Z-score", "Moving Avg", "Grubbs"],
        per_mine_rows
    )

    story.append(
        paragraph(
            "One observation may be detected by several methods. "
            "Therefore, the number of method detections may exceed "
            "the number of unique anomalous observations."
        )
    )

    # ======================================
    # PDF SECTION 5. PRODUCTION CHARTS
    # ======================================

    story.append(PageBreak())

    story.append(
        paragraph(
            "5. Production Charts",
            "Heading1"
        )
    )

    story.append(
        paragraph(
            "Production Overview - All Mines",
            "Heading2"
        )
    )

    add_chart(
        mines,
        "Daily Production by Mine"
    )

    story.append(
        paragraph(
            "Total Daily Production",
            "Heading2"
        )
    )

    add_chart(
        ["Total Output"],
        "Total Mining Production"
    )

    for mine in mines:

        story.append(PageBreak())

        story.append(
            paragraph(
                f"Production Analysis: {mine}",
                "Heading2"
            )
        )

        add_chart(
            [mine],
            f"{mine} - Production and Trends"
        )

        mine_stats = stats_df.loc[mine]

        add_table(
            ["Metric", "Value"],
            [
                ["Mean", mine_stats["Mean"]],
                ["Standard Deviation", mine_stats["Std Dev"]],
                ["Median", mine_stats["Median"]],
                ["Interquartile Range", mine_stats["IQR"]],
                [
                    "Unique Anomalies",
                    len(
                        anomaly_summary[
                            anomaly_summary["Mine"] == mine
                        ]
                    )
                ]
            ]
        )

    # ======================================
    # PDF SECTION 6. DETAILED TEST RESULTS
    # ======================================

    story.append(PageBreak())

    story.append(
        paragraph(
            "6. Detailed Anomaly Detection Results",
            "Heading1"
        )
    )

    for method, result in anomaly_frames.items():

        story.append(
            paragraph(
                method,
                "Heading2"
            )
        )

        if result.empty:

            story.append(
                paragraph(
                    "No anomalies detected by this method."
                )
            )

            continue

        result = result.sort_values(
            ["Date", "Mine"]
        )

        result_rows = []

        for _, row in result.iterrows():

            result_rows.append([
                row["Date"],
                row["Mine"],
                row["Output"],
                row["Anomaly Type"],
                row["Statistic"],
                row["Threshold"]
            ])

        add_table(
            [
                "Date",
                "Mine",
                "Output",
                "Type",
                "Statistic",
                "Threshold"
            ],
            result_rows
        )

    # ======================================
    # PDF SECTION 7. INDIVIDUAL ANOMALIES
    # ======================================

    story.append(PageBreak())

    story.append(
        paragraph(
            "7. Individual Anomaly Analysis",
            "Heading1"
        )
    )

    if anomaly_summary.empty:

        story.append(
            paragraph(
                "No anomalies were detected using the "
                "current analysis parameters."
            )
        )

    else:

        for number, (_, anomaly) in enumerate(
            anomaly_summary.iterrows(),
            start=1
        ):

            mine = anomaly["Mine"]

            date = anomaly["Date"]

            output = anomaly["Output"]

            anomaly_type = anomaly["Anomaly Type"]

            detections = all_anomalies[
                (all_anomalies["Mine"] == mine)
                & (all_anomalies["Date"] == date)
            ]

            section = []

            section.append(
                paragraph(
                    f"Anomaly #{number}: {anomaly_type} - {mine}",
                    "Heading2"
                )
            )

            section.append(
                paragraph(
                    f"Date: {date.strftime('%Y-%m-%d')} | "
                    f"Production: {output:.2f}"
                )
            )

            section.append(
                paragraph(
                    f"Detected by: {anomaly['Method']}"
                )
            )

            for _, detection in detections.iterrows():

                section.append(
                    paragraph(
                        f"{detection['Method']}: "
                        f"{detection['Details']}"
                    )
                )

            section.append(
                paragraph(
                    "Interpretation: production was statistically "
                    "unusual relative to the selected method. "
                    "Review operational events, periodic patterns "
                    "and production conditions."
                )
            )

            section.append(Spacer(1, 8))

            story.append(
                KeepTogether(section)
            )

    # ======================================
    # PDF SECTION 8. METHODOLOGY
    # ======================================

    story.append(
        paragraph(
            "8. Methodology and Limitations",
            "Heading1"
        )
    )

    methodology = [

        (
            "IQR: detects observations outside "
            "Q1 - k x IQR and Q3 + k x IQR."
        ),

        (
            "Z-score: measures the distance of an observation "
            "from the mean in standard deviations."
        ),

        (
            "Moving Average: detects percentage deviations "
            "from the average of previous observations. "
            "Zero reference averages and incomplete windows "
            "are excluded."
        ),

        (
            "Grubbs: a two-sided statistical test that identifies "
            "at most one extreme observation per series. "
            "It assumes approximately normal and independent data."
        ),

        (
            "Polynomial trendlines describe the overall shape "
            "of observed production. They are not forecasts."
        ),

        (
            "Seasonality, trend and autocorrelation may lead to "
            "statistical anomaly detections that do not represent "
            "actual operational failures."
        )

    ]

    for item in methodology:

        story.append(
            paragraph(item)
        )

    doc.build(
        story,
        onFirstPage=page_footer,
        onLaterPages=page_footer
    )

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================
# 23. PDF REPORT DOWNLOAD
# ==========================================

st.divider()

st.subheader("📄 PDF Analytics Report")

st.caption(
    "Generate a comprehensive report containing statistics, "
    "all four anomaly detection methods, production charts "
    "and individual anomaly descriptions."
)

report_signature = (

    st.session_state.get("source_version", 0),

    iqr_multiplier,

    z_threshold,

    ma_window,

    ma_threshold,

    grubbs_alpha,

    chart_type,

    trend_degree,

    show_trendlines,

    show_anomalies

)

if st.session_state.get("report_signature") != report_signature:

    st.session_state.pop("pdf_report", None)

if st.button(
    "Generate PDF Report",
    type="primary"
):

    try:

        with st.spinner("Generating detailed PDF report..."):

            st.session_state["pdf_report"] = build_pdf_report()

            st.session_state["report_signature"] = report_signature

        st.success("PDF report generated successfully.")

    except Exception as e:

        st.error(f"PDF generation failed: {e}")

if "pdf_report" in st.session_state:

    st.download_button(

        label="⬇️ Download PDF Report",

        data=st.session_state["pdf_report"],

        file_name="Weyland_Yutani_Mining_Report.pdf",

        mime="application/pdf"

    )


# ==========================================
# 24. RAW MINING DATA
# ==========================================

st.divider()

with st.expander("Raw Mining Data"):

    st.dataframe(
        df.round(4),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="Download Raw Data CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="mining_production.csv",
        mime="text/csv"
    )


# ==========================================
# 25. FOOTER
# ==========================================

st.divider()

st.caption(
    "Weyland-Yutani Corporation | Mining Operations Analytics "
    "| Data Engineering Project"
)
