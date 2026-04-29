# K-Means Clustering Algorithm

A beginner-friendly implementation of the **K-Means clustering algorithm** on a 2D synthetic dataset using Python, Jupyter Notebook, and scikit-learn.  
This project is part of my ongoing journey to practice and document machine learning concepts on GitHub.

---

## 🎆 Visual Story of the Project

<p align="center">
  <img src="Output_Images/Scatterplot Of Data Before Clustering.png" alt="Data Before Clustering" width="30%">
  <img src="Output_Images/K-Means Clustering Results (k=3).png" alt="K-Means Clustering Results (k=3)" width="30%">
  <img src="Output_Images/K-Means Clustering Results (k=3) with scaled data.png" alt="K-Means with Scaled Data" width="30%">
</p>

<p align="center">
  <b>From raw data ➜ well-separated clusters ➜ effect of feature scaling.</b>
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
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Unsupervised-Learning-6A1B9A?style=for-the-badge" alt="Unsupervised Learning">
  <img src="https://img.shields.io/badge/Project-Complete-success?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/github/last-commit/adiratna89/K-Means-Clustering-Algorithm?style=for-the-badge" alt="Last Commit">
  <img src="https://img.shields.io/github/languages/top/adiratna89/K-Means-Clustering-Algorithm?style=for-the-badge" alt="Top Language">
</p>

---

## 📌 What This Project Demonstrates

K-Means is an **unsupervised machine learning algorithm** that groups data into a fixed number of clusters based on distance from cluster centroids.  
In this project, I use a **2D synthetic dataset** (`x`, `y`) to show how K-Means can discover natural groupings, how to choose the number of clusters, and how feature scaling affects distance-based models.

**You will see:**

- A complete K-Means workflow in a single Jupyter notebook  
- Elbow Method and Silhouette Score to decide the best `k`  
- Visual comparison of clustering **before and after scaling**  
- Clean project structure similar to real-world ML repositories  

---

## 📂 Repository Structure

```bash
K-Means-Clustering-Algorithm/
│
├── Data/
│   └── dataset.csv                    # 2D synthetic clustering dataset (x, y)
│
├── Output_Images/
│   ├── Scatterplot-Of-Data-Before-Clustering.jpg
│   ├── Elbow-Plot.jpg                 # Inertia vs number of clusters (Elbow Method)
│   ├── Silhouette-Score-vs-Number-of-Clusters.jpg
│   ├── K-Means-Clustering-Results-k-3.jpg
│   └── K-Means-Clustering-Results-k-3-with-scaled-data.jpg
│
├── K-Means Clustering Algorithm.ipynb # Main notebook
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Ignore virtual env, cache, etc.
└── README.md                          # Project documentation
```

---

## 🧪 Dataset at a Glance

- **Type:** 2D synthetic clustering dataset  
- **Rows:** 150  
- **Features:** 2 (`x`, `y`)  
- **Source:** Kaggle (stored locally as `Data/dataset.csv`)  

The dataset is intentionally simple and visually separable so that the behavior of K-Means and the effect of `k` and scaling are easy to understand.

---

## ⚙️ K-Means in One Minute

The K-Means algorithm tries to partition the data into `k` clusters such that points in the same cluster are close together and far from other clusters.

**Core steps:**

1. Choose the number of clusters `k`.  
2. Randomly initialize `k` centroids.  
3. Assign each point to the nearest centroid.  
4. Recompute centroids as the mean of all assigned points.  
5. Repeat steps 3–4 until centroids stabilize.

The goal is to **minimize inertia**: the sum of squared distances between data points and their assigned centroids.

---

## 🧵 Notebook Workflow

The notebook `K-Means Clustering Algorithm.ipynb` follows a clear, educational flow:

1. **Import libraries**  
   - NumPy, Pandas, Matplotlib, Seaborn, scikit-learn  

2. **Load and explore data**  
   - Load `Data/dataset.csv`  
   - Inspect shape and basic statistics  
   - Visualize the raw data (`x` vs `y`) with a scatter plot  

3. **Determine the number of clusters (`k`)**  
   - Compute **inertia** for different `k` values and plot the **Elbow Curve**  
   - Compute **Silhouette Score** for the same `k` values to validate cluster separation  

4. **Fit K-Means model**  
   - Train K-Means with the selected `k = 3`  
   - Retrieve cluster labels and centroid positions  

5. **Visualize clustering results**  
   - Plot clusters and centroids on the original feature space  
   - Apply feature scaling and compare clustering on scaled features  

6. **Summarize observations**  
   - Discuss why `k = 3` is appropriate for this dataset  
   - Comment on cluster separation and the influence of scaling  

---

## 📊 Key Visualizations

You can preview the most important plots directly from this repository:

<p align="center">
  <img src="Output_Images/Elbow Plot.png" alt="Elbow Method Plot" width="45%">
  <img src="Output_Images/Silhouette Score vs Number of Clusters.png" alt="Silhouette Score Plot" width="45%">
</p>

- **Scatterplot Before Clustering** – Shows the raw data distribution (`x` vs `y`).  
- **Elbow Method Plot** – Helps estimate the best `k` by looking at the inertia “elbow”.  
- **Silhouette Score Plot** – Measures cluster quality across different `k`.  
- **K-Means Clustering Result (k = 3)** – Color-coded clusters with centroid markers.  
- **K-Means with Scaled Data** – Highlights how scaling can change cluster shapes and boundaries.  

---

## 🚀 Getting Started

### 1️⃣ Clone the repository

```bash
git clone https://github.com/adiratna89/K-Means-Clustering-Algorithm.git
cd K-Means-Clustering-Algorithm
```

### 2️⃣ (Optional) Create and activate a virtual environment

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

## 🧠 What I Practiced in This Project

Working on this repository helped me strengthen:

- Understanding of **unsupervised learning** and clustering  
- Intuition and implementation of the **K-Means algorithm**  
- Using **Elbow Method** and **Silhouette Score** to evaluate clusters  
- Data visualization skills with Matplotlib and Seaborn  
- Feature scaling and its impact on distance-based algorithms  
- Organizing and documenting ML projects for GitHub in a professional way  

This repository is also part of my effort to **continuously improve my README quality**, use badges, and structure projects more clearly over time.

---

## 🔮 Possible Future Extensions

Ideas I may add later:

- Turn the notebook workflow into a reusable Python script or CLI  
- Add more cluster evaluation metrics (e.g., Davies–Bouldin index)  
- Compare K-Means with **DBSCAN** and **Hierarchical Clustering**  
- Apply K-Means to a real-world dataset (for example, customer segmentation)  
- Extend visualizations with decision boundaries or interactive plots  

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
You are welcome to use or refer to this repository for learning purposes.
