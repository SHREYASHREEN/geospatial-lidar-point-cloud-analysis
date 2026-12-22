"""Streamlit entry point for the Geospatial LiDAR Point Cloud Analysis System."""
from pathlib import Path
import io
import json
import tempfile

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.lidar_processor import (
    analyze_las,
    export_feature_csv,
    export_report_json,
    read_las_file,
)

st.set_page_config(page_title="LiDAR Point Cloud Analyzer", page_icon="🗺️", layout="wide")
st.title("Geospatial LiDAR Point Cloud Analysis")
st.caption("Academic project | LAS point-cloud inspection and rule-based feature extraction")

st.info(
    "Ground / non-ground labels are estimated using a simple per-grid-cell low-elevation "
    "threshold. This is an educational heuristic, not a survey-grade classification."
)

uploaded = st.file_uploader("Upload a LAS file", type=["las"])
with st.expander("Analysis settings", expanded=True):
    grid_size = st.slider("Grid cell size (coordinate units)", 1.0, 50.0, 10.0, 1.0)
    ground_tolerance = st.slider("Ground tolerance above cell minimum (Z units)", 0.05, 3.0, 0.30, 0.05)
    max_points = st.number_input("Maximum points to display in plots", min_value=100, max_value=100000, value=10000, step=100)

if uploaded is None:
    st.write("Upload a `.las` file to begin. To create a small demonstration file locally, run:")
    st.code("python scripts/create_sample_las.py")
    st.stop()

try:
    with tempfile.NamedTemporaryFile(suffix=".las", delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        temp_path = Path(tmp.name)
    try:
        cloud = read_las_file(temp_path)
        result = analyze_las(cloud, grid_size=float(grid_size), ground_tolerance=float(ground_tolerance))
    finally:
        temp_path.unlink(missing_ok=True)
except Exception as exc:
    st.error(f"Could not process this file: {exc}")
    st.stop()

st.subheader("File summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total points", f"{result['summary']['point_count']:,}")
c2.metric("Ground (estimated)", f"{result['summary']['ground_count']:,}")
c3.metric("Non-ground (estimated)", f"{result['summary']['non_ground_count']:,}")
c4.metric("XY area", f"{result['summary']['xy_area']:.2f}")

st.subheader("Extracted features")
st.dataframe(pd.DataFrame([result["features"]]), use_container_width=True)

plot_df = result["points"]
if len(plot_df) > int(max_points):
    plot_df = plot_df.sample(int(max_points), random_state=42)
left, right = st.columns(2)
with left:
    st.markdown("**XY point distribution (estimated class)**")
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = plot_df["class_label"].map({"Ground": "tab:green", "Non-ground": "tab:orange"})
    ax.scatter(plot_df["x"], plot_df["y"], c=colors, s=3, alpha=0.65)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Point distribution")
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.markdown("**Elevation distribution**")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(plot_df["z"], bins=30)
    ax.set_xlabel("Z")
    ax.set_ylabel("Point count")
    ax.set_title("Z elevation histogram")
    st.pyplot(fig)
    plt.close(fig)

csv_bytes = export_feature_csv(result)
json_bytes = export_report_json(result, source_name=uploaded.name)
st.download_button("Download extracted point features (CSV)", csv_bytes, "lidar_point_features.csv", "text/csv")
st.download_button("Download analysis report (JSON)", json_bytes, "lidar_analysis_report.json", "application/json")
st.success("Analysis completed. Review the heuristic classification before using results for any real-world decision.")
