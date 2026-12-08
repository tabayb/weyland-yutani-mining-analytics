# Weyland-Yutani Mining Analytics

An interactive mining production analytics platform developed
as part of the Itransition Data Engineering program (Task 5).

## Project Overview

The project simulates daily resource extraction across multiple
mines and provides statistical analysis, anomaly detection,
interactive visualization, and automated PDF reporting.

## Architecture

Google Sheets → Python → Statistical Analysis → Streamlit Dashboard → PDF Report

## Features

### Data Generator
- Dynamic number and names of mines
- Configurable date range
- Normal and uniform distributions
- Correlation and smoothing
- Daily production growth
- Weekly seasonality
- Configurable events with probability, duration and magnitude

### Analytics Dashboard
- Dynamic data loading from Google Sheets
- Mean, standard deviation, median and IQR
- Four anomaly detection methods:
  - IQR rule
  - Z-score
  - Moving Average
  - Grubbs' test
- Interactive line, bar and stacked charts
- Polynomial trendlines (degrees 1–4)
- Highlighted production anomalies
- Detailed PDF reports
- CSV data export

## Technology Stack

- Python
- Google Sheets
- Pandas
- NumPy
- SciPy
- Streamlit
- Plotly
- Matplotlib
- ReportLab

## Installation

```bash
git clone https://github.com/tabayb/weyland-yutani-mining-analytics.git
cd weyland-yutani-mining-analytics
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Data Source

[Google Sheets Mining Ops Simulator](https://docs.google.com/spreadsheets/d/1IUZmwIkuj8L2STGQUX6NU71RTa9_pq6ijiamnMPwP_c/edit?usp=sharing)

## Author

Abay Turar

Itransition Data Engineering Program — 2026
