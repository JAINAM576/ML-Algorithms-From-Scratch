# Machine Learning Algorithms from Scratch

This project contains custom implementations of various supervised and unsupervised machine learning algorithms. Each algorithm is implemented followings standard patterns (e.g., `fit` and `predict` methods) to provide a deep understanding of their inner workings.

## 📂 Project Structure

```text
ML_ALGORITHMS/
├── Supervised/
│   ├── DecisionTree/          # Classifier and Regressor
│   ├── KNN/                   # K-Nearest Neighbors
│   ├── LinearRegression/      # Ordinary Least Squares
│   ├── LogisticRegression/    # Binary Classification
│   ├── NaiveBayes/            # Multinomial implementation
│   ├── RandomForest/          # Bagging Ensemble of Trees
│   ├── SVM/                   # Support Vector Machines (SVC/SVR)
│   ├── ensemble/              # Stacking and Voting methods
│   ├── metrics/               # Custom Accuracy, MSE, F1-Score, etc.
│   └── core/                  # Base classes (BaseEstimator, etc.)
└── Unsupervised/
    ├── DBSCAN/                # Density-Based Clustering
    ├── HierarchicalClustering/# Agglomerative and Divisive
    ├── KMeans/                # Centroid-based clustering
    ├── PCA/                   # Principal Component Analysis
    ├── metrics/               # Silhouette Score, etc.
    └── core/                  # Base clusterer classes
```

---

## 🧠 Supervised Algorithms

### 1. Linear Regression
*   **Parameters:** `fit_intercept` (default: `True`).
*   **Methods:** `fit(X, y)`, `predict(X)`.
*   **Complexity:** 
    *   Time: Training $O(n \cdot p^2 + p^3)$ (Normal Equation), Prediction $O(p)$.
    *   Space: $O(p^2)$ to store the covariance/inverse matrix.

### 2. Logistic Regression (Multi-class Softmax)
*   **Parameters:** `lr` (default: `0.01`), `n_iters` (default: `100`).
*   **Methods:** `fit(X, y)`, `predict(X)`, `_softmax(z)`.
*   **Complexity:**
    *   Time: Training $O(i \cdot n \cdot p \cdot c)$, Prediction $O(p \cdot c)$.
    *   Space: $O(p \cdot c)$ for weight vectors ($c$ is number of classes).

### 3. Decision Tree
*   **Classifier Parameters:** `criterion` (default: `"gini"`), `min_sample_split` (default: `2`), `max_depth` (default: `10`), `n_features` (for random subspace).
*   **Regressor Parameters:** `min_sample_split` (default: `2`), `max_depth` (default: `10`), `n_features`.
*   **Methods:** `fit(X, y)`, `predict(X)`, `_grow_tree(X, y, depth=0)`.
*   **Complexity:**
    *   Time: Training average $O(n \cdot p \cdot \log n)$, worst case $O(n^2 \cdot p)$; Prediction $O(\text{depth})$.
    *   Space: $O(\text{nodes})$ for tree structure storage.

### 4. K-Nearest Neighbors (KNN)
*   **Parameters:** `n_neighbors` (default: `5`), `metric` (default: `'euclidean'`), `p` (default: `2`).
*   **Methods:** `fit(X, y)`, `predict(X)`.
*   **Complexity:**
    *   Time: Training $O(1)$, Prediction $O(n \cdot p)$ (Brute force search).
    *   Space: $O(n \cdot p)$ to store the training dataset.

### 5. Naive Bayes (Multinomial)
*   **Parameters:** `alpha` (default: `1.0`).
*   **Methods:** `fit(X, y)`, `predict(X)`.
*   **Complexity:**
    *   Time: Training $O(n \cdot p)$, Prediction $O(n \cdot c \cdot p)$.
    *   Space: $O(c \cdot p)$ for feature probabilities per class.

### 6. Random Forest
*   **Parameters:** `n_trees` (default: `10`), `max_depth` (default: `10`), `min_sample_split` (default: `2`), `n_features` (None).
*   **Methods:** `fit(X, y)`, `predict(X)`.
*   **Complexity:**
    *   Time: Training $O(t \cdot \text{Tree Training})$, Prediction $O(t \cdot \text{Tree Prediction})$.
    *   Space: $O(t \cdot \text{nodes})$.

### 7. Support Vector Machine (Pegasos SGD)
*   **SVC Parameters:** `learning_rate` (0.01), `lambda_params` (0.01), `n_iters` (100).
*   **SVR Parameters:** `learning_rate` (0.01), `lambda_param` (0.01), `n_iters` (1000), `epsilon` (0.1).
*   **Methods:** `fit(X, y)`, `predict(X)`.
*   **Complexity:**
    *   Time: Training $O(i \cdot n \cdot p)$, Prediction $O(p)$.
    *   Space: $O(p)$ for weight vector.

---

## 🧩 Unsupervised Algorithms

### 1. K-Means
*   **Parameters:** `K` (default: `5`), `max_iters` (default: `100`), `tol` (default: `1e-6`), `init` (default: `"random"`).
*   **Methods:** `fit(X)`, `predict(X)`, `_init_kmeans_plus_plus(X)`.
*   **Complexity:**
    *   Time: Training $O(i \cdot k \cdot n \cdot p)$, Prediction $O(k \cdot p)$.
    *   Space: $O(k \cdot p + n)$.

### 2. DBSCAN
*   **Parameters:** `eps` (default: `0.5`), `minpts` (default: `5`).
*   **Methods:** `fit(X)`, `predict()`, `fit_predict(X)`.
*   **Complexity:**
    *   Time: Training $O(n^2)$ (Brute force neighbor search).
    *   Space: $O(n)$ for storing point states.

### 3. Hierarchical Clustering (Agglomerative)
*   **Parameters:** `n_clusters` (default: `2`), `linkage` (default: `"average"`).
*   **Methods:** `fit(X)`, `_pairwise_distances(X)`, `_update_distances()`.
*   **Complexity:**
    *   Time: Training $O(n^3)$.
    *   Space: $O(n^2)$ for the distance matrix.

### 4. Principal Component Analysis (PCA)
*   **Parameters:** `n_components` (default: `None`).
*   **Methods:** `fit(X)`, `transform(X)`, `fit_transform(X)`.
*   **Complexity:**
    *   Time: Training $O(n \cdot p^2 + p^3)$ (Covariance + Eigen-Decomposition).
    *   Space: $O(p^2)$.

---

## 🚀 Running the Notebooks (.ipynb)

All algorithm directories contain a `Project.ipynb` file demonstrating the implementation on real datasets.

1.  **Environment Setup:** Ensure you have Python installed (3.8+ recommended).
2.  **Install Requirements:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Launch Jupyter:**
    ```bash
    jupyter notebook
    ```
4.  **Execute:** Open any `.ipynb` file in the `Supervised` or `Unsupervised` folders and run the cells sequentially (Shift + Enter).

*Note: Some notebooks may require `kagglehub` if they download datasets directly from Kaggle.*
