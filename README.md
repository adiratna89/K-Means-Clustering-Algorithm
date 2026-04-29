# K-Means Clustering Algorithm

A beginner-friendly implementation of the **K-Means clustering algorithm** on a 2D synthetic dataset using Python, Jupyter Notebook, and scikit-learn.  
This project is part of my ongoing journey to practice and document machine learning concepts on GitHub.

---

## 🎆 Visual Preview

<p align="center">
  <!-- Replace these with your own GIFs/images -->
  <img src="Output_Images/Scatterplot Of Data Before Clustering.png" alt="Data Before Clustering" width="32%">
  <img src="Output_Images/K-Means Clustering Results (k=3).png" alt="K-Means Clustering Results (k=3)" width="32%">
  <img src="Output_Images/K-Means Clustering Results (k=3) with scaled data.png" alt="K-Means with Scaled Data" width="32%">
</p>

<p align="center">
  <i>From raw data ➜ clustered groups ➜ effect of scaling.</i>
</p>

---

## 🏷️ Project Badges

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/scikit--learn-FF9F1C?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-4E9FB0?style=for-the-badge" alt="Seaborn">
  <img src="https://img.shields.io/badge/Unsupervised-Learning-6A1B9A?style=for-the-badge" alt="Unsupervised Learning">
  <img src="https://img.shields.io/badge/Project-Completed-success?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/github/last-commit/adiratna89/K-Means-Clustering-Algorithm?style=for-the-badge" alt="Last Commit">
  <img src="https://img.shields.io/github/languages/top/adiratna89/K-Means-Clustering-Algorithm?style=for-the-badge" alt="Top Language">
</p>

---

## 📌 Project Overview

K-Means is an **unsupervised machine learning algorithm** that groups data into a fixed number of clusters based on distance from cluster centroids.  
In this project, I apply K-Means to a **2D synthetic dataset** with features `x` and `y`, explore the data, choose the optimal number of clusters, and visualize the results before and after feature scaling.

**Key highlights:**

- End-to-end K-Means workflow in a single Jupyter notebook  
- Elbow Method and Silhouette Score to select the best `k`  
- Cluster visualization with and without scaling  
- Beginner-friendly code and plots focused on learning

---

## 📂 Repository Structure

```bash
K-Means-Clustering-Algorithm/
│
├── Data/
│   └── dataset.csv                    # 2D synthetic clustering dataset
│
├── Output_Images/
│   ├── Elbow-Plot.jpg                 # Inertia vs number of clusters (Elbow Method)
│   ├── Silhouette-Score-vs-Number-of-Clusters.jpg
│   ├── Scatterplot-Of-Data-Before-Clustering.jpg
│   ├── K-Means-Clustering-Results-k-3.jpg
│   └── K-Means-Clustering-Results-k-3-with-scaled-data.jpg
│
├── K-Means Clustering Algorithm.ipynb # Main notebook
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignore virtual env, cache, etc.
└── README.md                          # Project documentation
```

---

## 🧪 Dataset Information

- **Type:** 2D synthetic clustering dataset  
- **Rows:** 150  
- **Features:** 2 (`x`, `y`)  
- **Source:** Kaggle (downloaded locally and stored in `Data/dataset.csv`)  

This dataset is ideal for learning clustering because the points form visually separable groups, making it easier to understand how K-Means behaves in practice.

---

## ⚙️ How K-Means Works (Quick Intuition)

The K-Means algorithm aims to partition data into `k` clusters such that points in the same cluster are as close as possible to each other and as far as possible from other clusters.

**Algorithm steps:**

1. Choose the number of clusters `k`.  
2. Randomly initialize `k` centroids.  
3. Assign each point to the nearest centroid (based on distance).  
4. Recompute centroids as the mean of all points in each cluster.  
5. Repeat steps 3–4 until centroids stop changing significantly (convergence).

The objective is to **minimize inertia** (sum of squared distances between each point and its assigned centroid).

---

## 🧵 Project Workflow

This notebook follows a simple ML workflow:

1. **Import libraries**  
   - NumPy, Pandas, Matplotlib, Seaborn, scikit-learn  

2. **Load and explore data**  
   - Read `Data/dataset.csv`  
   - Basic inspection (shape, head, descriptive statistics)  
   - Scatterplot to see natural groupings  

3. **Choose the number of clusters (`k`)**  
   - Use **Elbow Method** (inertia vs k)  
   - Use **Silhouette Score** to validate cluster separation  

4. **Train K-Means model**  
   - Fit model with selected `k = 3`  
   - View cluster labels and centroid positions  

5. **Visualize clustering results**  
   - Plot clusters and centroids on original data  
   - Apply feature scaling and compare clustering on scaled data  

6. **Summarize insights**  
   - Comment on optimal `k`, cluster separation, and impact of scaling  

---

## 📊 Output Visualizations

You can find all plots inside the `Output_Images` folder, but here is a quick look:

<p align="center">
  <img src="Output_Images/Elbow Plot.png" alt="Elbow Method Plot" width="45%">
  <img src="Output_Images/Silhouette Score vs Number of Clusters.pg" alt="Silhouette Score Plot" width="45%">
</p>

- **Scatterplot Before Clustering** – Original distribution of the dataset (`x` vs `y`).  
- **Elbow Method Plot** – Number of clusters vs inertia to identify the “elbow point”.  
- **Silhouette Score Plot** – Silhouette scores for different values of `k`.  
- **K-Means Clustering Result (k = 3)** – Data points colored by cluster with centroids.  
- **K-Means with Scaled Data** – Visual comparison before and after feature scaling.  

---

## 🚀 Getting Started

### 1️⃣ Clone the repository

```bash
git clone https://github.com/adiratna89/K-Means-Clustering-Algorithm.git
cd K-Means-Clustering-Algorithm
```

### 2️⃣ Create and activate a virtual environment (optional but recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the notebook

```bash
jupyter notebook
```

Then open:

```text
K-Means Clustering Algorithm.ipynb
```

---

## 🧠 Key Learning Outcomes

From this project, I reinforced my understanding of:

- Unsupervised learning and clustering  
- K-Means algorithm (intuition and implementation)  
- Using **Elbow Method** and **Silhouette Score**  
- Data visualization for clustering  
- Effect of feature scaling on distance-based algorithms  
- Structuring and documenting ML projects for GitHub  

This repository is also part of my effort to **continuously improve my README quality**, use badges, and maintain cleaner project structures over time.

---

## 🔮 Future Improvements

Planned enhancements for this repository:

- Convert the notebook workflow into a reusable Python script or module  
- Add more cluster evaluation metrics (e.g., Davies–Bouldin index)  
- Compare K-Means with **DBSCAN** and **Hierarchical Clustering**  
- Apply K-Means to a real-world dataset (e.g., customer segmentation)  
- Improve documentation with more examples and explanations  

---

## 👤 Author

**Adiratna Kamble** – Mumbai, Maharashtra, India  

- GitHub: [github.com/adiratna89](https://github.com/adiratna89)  
- LinkedIn: [www.linkedin.com/in/adiratna-kamble](https://www.linkedin.com/in/adiratna-kamble)  
- Email: `adi8976839010@gmail.com`  

This project is part of my ongoing practice in **Python, Machine Learning, and Data Science**, and I am steadily improving how I document and present my work on GitHub.

---

## 📄 License

This project is licensed under the **MIT License**.  
You are free to use or refer to this repository for learning purposes.
