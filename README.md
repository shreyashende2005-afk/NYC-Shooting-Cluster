# 🚨 NYC Shooting Cluster Analysis

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit) ![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)

## 📌 Project Overview

NYC Shooting Cluster Analysis is a data analysis and machine learning project that identifies geographical patterns and concentration areas of shooting incidents in New York City using historical shooting incident data.

The project uses Exploratory Data Analysis (EDA), geographic data analysis, and DBSCAN clustering to identify groups of shooting incidents based on their geographical locations and visualize historical shooting patterns through an interactive Streamlit dashboard.

## 🎯 Objectives

- Analyze historical shooting incident patterns in New York City.
- Identify geographical concentration areas of shooting incidents.
- Study shooting trends based on time, location, and other available attributes.
- Apply DBSCAN clustering to geographical shooting data.
- Identify dense clusters and isolated incidents.
- Visualize geographical patterns through an interactive dashboard.

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- DBSCAN Clustering
- Streamlit
- Data Visualization

## 📊 Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Selection
5. Geographic Data Analysis
6. DBSCAN Clustering
7. Identification of Shooting Clusters
8. Noise and Outlier Detection
9. Data Visualization
10. Streamlit Dashboard Development

## 🤖 Machine Learning Algorithm

**DBSCAN (Density-Based Spatial Clustering of Applications with Noise):**

DBSCAN is an unsupervised machine learning algorithm used to identify dense groups of geographical shooting incidents.

It groups nearby data points into clusters based on density and identifies isolated data points as noise.

**Important Parameters:**

- **Epsilon (eps):** Defines the maximum neighborhood distance between points.
- **Min Samples:** Defines the minimum number of points required to form a dense cluster.

## 🚀 Application Preview

### Dashboard Overview

<img width="1348" height="652" alt="image" src="https://github.com/user-attachments/assets/6ee7d160-9605-426c-a9f9-5eeb32ad49fb" />


### Shooting Cluster Visualization

<img width="1344" height="641" alt="image" src="https://github.com/user-attachments/assets/20ef1622-5fe7-472a-8b66-6594fd61d641" />


## ✨ Dashboard Features

- Total shooting incident statistics.
- Geographical shooting incident analysis.
- DBSCAN-based cluster identification.
- Identification of high-density geographical areas.
- Noise and outlier detection.
- Interactive data visualizations.
- Historical shooting pattern analysis.

## 📂 Project Structure

```text
NYC_Shootings_Cluster_Analysis/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│
├── notebooks/
│
└── other project files
```

## ⚙️ Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/shreyashende2005-afk/NYC-Shooting-Cluster.git
```

**2. Navigate to the project directory**

```bash
cd NYC-Shooting-Cluster
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

**5. Explore the Dashboard**

Open the local URL displayed in the terminal to access the interactive dashboard.

## 📁 Dataset Information

The project uses historical New York City shooting incident data for geographical and statistical analysis.

The dataset contains shooting incident records and available attributes such as incident date, location, and geographical coordinates.

Note: Dataset availability depends on the files included in the repository or supplied separately through the application.

## ⚠️ Limitations

- Analysis is based on historical shooting incident records.
- Identified clusters represent geographical concentrations in the available dataset.
- Results depend on dataset quality and completeness.
- DBSCAN clustering does not predict future shooting incidents.
- Geographic clusters should not be interpreted as evidence about individuals or communities.

## 🔮 Future Enhancements

- Integrate updated NYC shooting incident datasets.
- Improve geographical cluster visualization.
- Add year-wise and time-based shooting analysis.
- Enhance interactive maps and dashboard features.
- Explore additional clustering techniques for comparison.

## 👩‍💻 Author

**Shreya Shende**

GitHub: [shreyashende2005-afk](https://github.com/shreyashende2005-afk)

---

⭐ Thank you for visiting this project!
