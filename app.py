import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score


# --------------------------------------------------
# PAGE SETUP
# --------------------------------------------------
st.set_page_config(
    page_title="NYC Shooting Cluster Analysis",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #ffffff;
        padding: 14px;
        border: 1px solid #e6eaf0;
        border-radius: 10px;
    }
    h1 {color: #17365d;}
    h2, h3 {color: #24527a;}
</style>
""", unsafe_allow_html=True)

st.title("📊 NYC Shooting Incident Cluster Analysis")
st.write(
    "Explore broad spatial and temporal patterns in NYC shooting incident "
    "records using DBSCAN and K-Means clustering."
)
st.caption(
    "This dashboard is for aggregate research only. It is not designed for "
    "individual profiling, prediction, or operational targeting."
)
st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.header("Project Settings")
uploaded_file = st.sidebar.file_uploader(
    "Upload NYC shooting dataset",
    type=["csv", "xlsx"]
)

st.sidebar.subheader("DBSCAN Settings")
eps = st.sidebar.slider("Epsilon (eps)", 0.1, 3.0, 0.5, 0.1)
min_samples = st.sidebar.slider("Minimum samples", 2, 30, 5)

st.sidebar.info(
    "DBSCAN groups records that are close together in the selected feature "
    "space. Records outside dense groups are labelled as noise."
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------
def find_column(columns, candidates):
    lookup = {str(col).strip().lower(): col for col in columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    for col in columns:
        name = str(col).strip().lower()
        for candidate in candidates:
            if candidate.lower() in name:
                return col
    return None


def safe_silhouette(X, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask]

    if len(np.unique(labels_valid)) < 2:
        return None

    sample_size = min(5000, len(labels_valid))
    return silhouette_score(
        X_valid,
        labels_valid,
        sample_size=sample_size,
        random_state=42
    )


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------
if uploaded_file is None:
    st.info("Upload your dataset using the sidebar to begin.")

    st.subheader("Project Modules")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 🧹 Data Preprocessing")
    c1.caption("Clean and prepare incident records.")
    c2.markdown("### 🤖 Clustering")
    c2.caption("Apply DBSCAN and compare with K-Means.")
    c3.markdown("### 📍 Aggregate Maps")
    c3.caption("View broad geographic patterns.")

    st.warning(
        "Keep the supplied project dataset private. Do not upload it to "
        "GitHub or another public platform."
    )
    st.stop()


try:
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
except Exception as error:
    st.error(f"Could not read the file: {error}")
    st.stop()

df = df.drop_duplicates().copy()

# Detect common NYC dataset column names
date_col = find_column(
    df.columns,
    ["occur_date", "occurrence_date", "incident_date", "date"]
)
time_col = find_column(
    df.columns,
    ["occur_time", "occurrence_time", "incident_time", "time"]
)
lat_col = find_column(df.columns, ["latitude", "lat"])
lon_col = find_column(df.columns, ["longitude", "lon", "lng"])
borough_col = find_column(df.columns, ["boro", "borough"])


# --------------------------------------------------
# 1. DATASET OVERVIEW
# --------------------------------------------------
st.header("1. Dataset Overview")

m1, m2, m3 = st.columns(3)
m1.metric("Total Records", f"{len(df):,}")
m2.metric("Total Features", len(df.columns))
m3.metric("Missing Values", f"{df.isna().sum().sum():,}")

with st.expander("Preview dataset"):
    st.dataframe(df.head(100), use_container_width=True)

with st.expander("Data quality report"):
    quality = pd.DataFrame({
        "Missing Values": df.isna().sum(),
        "Missing Percentage": (df.isna().mean() * 100).round(2),
        "Unique Values": df.nunique()
    })
    st.dataframe(quality, use_container_width=True)


# --------------------------------------------------
# 2. PREPROCESSING
# --------------------------------------------------
st.header("2. Data Preprocessing")

data = df.copy()

if date_col:
    date_values = pd.to_datetime(data[date_col], errors="coerce")
else:
    date_values = pd.Series(pd.NaT, index=data.index)

if time_col:
    time_values = data[time_col].astype("string").str.strip()
    if date_col:
        combined = (
            data[date_col].astype("string").str.strip()
            + " " + time_values
        )
    else:
        combined = time_values
    parsed_datetime = pd.to_datetime(combined, errors="coerce")
    data["incident_datetime"] = parsed_datetime.fillna(date_values)
else:
    data["incident_datetime"] = date_values

data["latitude"] = (
    pd.to_numeric(data[lat_col], errors="coerce")
    if lat_col else np.nan
)
data["longitude"] = (
    pd.to_numeric(data[lon_col], errors="coerce")
    if lon_col else np.nan
)

# Broad NYC coordinate validation
valid_geo = (
    data["latitude"].between(40.4, 41.0)
    & data["longitude"].between(-74.3, -73.6)
)
invalid_coordinates = (
    data["latitude"].notna()
    & data["longitude"].notna()
    & ~valid_geo
)
data.loc[invalid_coordinates, ["latitude", "longitude"]] = np.nan

data["hour"] = data["incident_datetime"].dt.hour
data["day_of_week"] = data["incident_datetime"].dt.dayofweek
data["month"] = data["incident_datetime"].dt.month

# Coarse grid only; precise coordinates are not displayed on the map
data["lat_grid"] = data["latitude"].round(2)
data["lon_grid"] = data["longitude"].round(2)

st.success("Preprocessing completed.")
st.write("Cleaned dataset shape:", data.shape)

if not date_col:
    st.warning("A date column was not detected. Time-based features may be unavailable.")
if not lat_col or not lon_col:
    st.warning("Latitude/longitude columns were not detected. Geographic analysis will be unavailable.")


# --------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# --------------------------------------------------
st.header("3. Exploratory Data Analysis")

left, right = st.columns(2)

with left:
    if data["hour"].notna().any():
        hourly = (
            data["hour"].value_counts().sort_index()
            .rename_axis("Hour").reset_index(name="Records")
        )
        fig = px.bar(
            hourly, x="Hour", y="Records",
            title="Incidents by Hour",
            color="Records", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No usable time information was found.")

with right:
    if borough_col:
        borough = (
            data[borough_col].fillna("Unknown")
            .value_counts().rename_axis("Borough")
            .reset_index(name="Records")
        )
        fig = px.bar(
            borough, x="Borough", y="Records",
            title="Records by Borough",
            color="Records", color_continuous_scale="Teal"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No borough column was detected.")


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------
st.header("4. Feature Engineering")

feature_options = ["hour", "day_of_week", "month", "lat_grid", "lon_grid"]
available_features = [
    col for col in feature_options if data[col].notna().any()
]

if len(available_features) < 2:
    st.error(
        "At least two usable features are required. Check that your dataset "
        "contains date/time or geographic columns."
    )
    st.stop()

selected_features = st.multiselect(
    "Select features for clustering",
    options=available_features,
    default=available_features
)

if len(selected_features) < 2:
    st.warning("Select at least two features.")
    st.stop()

model_data = (
    data[selected_features]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

if len(model_data) < 10:
    st.error("There are not enough complete records for clustering.")
    st.stop()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(model_data)

st.success(f"{len(model_data):,} records are ready for clustering.")
st.caption(
    "Demographic fields are not used as clustering features. "
    "The analysis focuses on broad time and location patterns."
)


# --------------------------------------------------
# 5. DBSCAN
# --------------------------------------------------
st.header("5. DBSCAN Clustering")
st.write(
    "DBSCAN (Density-Based Spatial Clustering of Applications with Noise) "
    "groups observations in dense regions and labels isolated observations as noise."
)

if st.button("🚀 Run DBSCAN", type="primary"):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)

    result_data = data.copy()
    result_data["DBSCAN_Cluster"] = np.nan
    result_data.loc[model_data.index, "DBSCAN_Cluster"] = labels

    st.session_state["dbscan_labels"] = labels
    st.session_state["dbscan_data"] = result_data
    st.session_state["dbscan_features"] = selected_features

if (
    "dbscan_labels" not in st.session_state
    or st.session_state.get("dbscan_features") != selected_features
):
    st.info("Click **Run DBSCAN** to generate cluster results for the selected features.")
    st.stop()

db_labels = st.session_state["dbscan_labels"]
data = st.session_state["dbscan_data"]

n_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
noise_count = int(np.sum(db_labels == -1))
noise_percentage = noise_count / len(db_labels) * 100
sil = safe_silhouette(X_scaled, db_labels)

r1, r2, r3, r4 = st.columns(4)
r1.metric("Clusters Found", n_clusters)
r2.metric("Noise Records", f"{noise_count:,}")
r3.metric("Noise Percentage", f"{noise_percentage:.2f}%")
r4.metric("Silhouette Score", f"{sil:.3f}" if sil is not None else "N/A")

cluster_counts = (
    pd.Series(db_labels).value_counts().sort_index()
    .rename_axis("Cluster").reset_index(name="Records")
)
cluster_counts["Cluster"] = cluster_counts["Cluster"].astype(str)

fig = px.bar(
    cluster_counts, x="Cluster", y="Records",
    title="DBSCAN Cluster Distribution", color="Cluster"
)
st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# 6. K-MEANS COMPARISON
# --------------------------------------------------
st.header("6. K-Means Model Comparison")

max_k = min(10, len(model_data) - 1)
k_value = st.slider("Number of K-Means clusters", 2, max_k, min(3, max_k))

if st.button("Run K-Means"):
    km = KMeans(n_clusters=k_value, random_state=42, n_init=10)
    km_labels = km.fit_predict(X_scaled)
    st.session_state["kmeans_labels"] = km_labels
    st.session_state["kmeans_k"] = k_value

if "kmeans_labels" in st.session_state:
    km_labels = st.session_state["kmeans_labels"]
    km_sil = safe_silhouette(X_scaled, km_labels)
    km_dbi = davies_bouldin_score(X_scaled, km_labels)

    comparison = pd.DataFrame({
        "Algorithm": ["DBSCAN", "K-Means"],
        "Clusters": [n_clusters, len(np.unique(km_labels))],
        "Silhouette Score": [
            sil if sil is not None else np.nan,
            km_sil if km_sil is not None else np.nan
        ]
    })
    st.dataframe(comparison, use_container_width=True)
    st.caption(
        "Silhouette score is a cluster-separation measure, not model accuracy. "
        "DBSCAN noise points are excluded from its silhouette calculation."
    )


# --------------------------------------------------
# 7. CLUSTER PROFILE
# --------------------------------------------------
st.header("7. Cluster Analysis")

clustered_data = model_data.copy()
clustered_data["Cluster"] = db_labels

profile = (
    clustered_data.groupby("Cluster")[selected_features]
    .mean().round(2)
)
st.subheader("Average Feature Values by Cluster")
st.dataframe(profile, use_container_width=True)


# --------------------------------------------------
# 8. AGGREGATE GEOGRAPHIC ANALYSIS
# --------------------------------------------------
st.header("8. Aggregate Geographic Analysis")
st.caption(
    "The map shows coarse grid-cell summaries, not individual incident locations. "
    "Cells with fewer than 10 records are hidden."
)

geo_data = data.dropna(
    subset=["lat_grid", "lon_grid", "DBSCAN_Cluster"]
).copy()

if len(geo_data):
    geo_data["DBSCAN_Cluster"] = geo_data["DBSCAN_Cluster"].astype(int)

    geo_agg = (
        geo_data.groupby(["lat_grid", "lon_grid"])
        .agg(
            Record_Count=("DBSCAN_Cluster", "size"),
            Dominant_Cluster=(
                "DBSCAN_Cluster",
                lambda values: values.mode().iloc[0]
            )
        )
        .reset_index()
    )

    geo_agg = geo_agg[geo_agg["Record_Count"] >= 10].copy()

    if len(geo_agg):
        # Use Plotly Geo instead of Mapbox/CARTO tiles.
        # This avoids the API-key-required watermark.
        fig = px.scatter_geo(
            geo_agg,
            lat="lat_grid",
            lon="lon_grid",
            size="Record_Count",
            color="Dominant_Cluster",
            hover_data={
                "lat_grid": False,
                "lon_grid": False,
                "Record_Count": True,
                "Dominant_Cluster": True
            },
            projection="mercator",
            title="Coarse Aggregate Cluster Distribution",
            height=520,
            color_continuous_scale="Blues"
        )

        fig.update_geos(
            lonaxis_range=[-74.3, -73.6],
            lataxis_range=[40.4, 41.0],
            showland=True,
            landcolor="#f1f5f9",
            showocean=True,
            oceancolor="#eaf4fb",
            showcountries=True,
            countrycolor="#cbd5e1",
            showsubunits=True,
            subunitcolor="#d5dce5",
            showlakes=True,
            lakecolor="#eaf4fb",
            bgcolor="white"
        )
        fig.update_layout(
            margin=dict(l=5, r=5, t=55, b=5),
            paper_bgcolor="white",
            legend_title_text="Dominant cluster"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "The map uses Plotly's built-in geographic rendering and does not "
            "need a Mapbox or CARTO API key."
        )

        st.download_button(
            "Download Aggregate Geographic Results",
            data=geo_agg.to_csv(index=False).encode("utf-8"),
            file_name="aggregate_geographic_results.csv",
            mime="text/csv"
        )
    else:
        st.info("No geographic grid cells meet the minimum count of 10.")
else:
    st.info("Geographic coordinates or cluster labels are unavailable.")


# --------------------------------------------------
# 9. RESULTS AND RESPONSIBLE USE
# --------------------------------------------------
st.header("9. Project Results")

st.markdown("""
**Key observations**
- DBSCAN identifies dense groups based on the selected features.
- Noise records are observations not assigned to a dense cluster.
- K-Means provides a comparison using a selected number of clusters.
- Geographic results are shown only as coarse aggregated cells.

**Responsible use**
- Demographic attributes are not used for clustering.
- Individual incident locations are not displayed.
- Clusters are descriptive and do not establish causes or predict future incidents.
- Results should not be used to label people or communities as dangerous.
""")

st.header("10. Download Results")
cluster_download = pd.DataFrame({"Cluster": db_labels})

st.download_button(
    "Download Cluster Labels CSV",
    data=cluster_download.to_csv(index=False).encode("utf-8"),
    file_name="dbscan_cluster_labels.csv",
    mime="text/csv"
)

st.success("Analysis completed.")
