# Task 6 – K-Nearest Neighbors (KNN) Classification

##  Objective
Implement the **K-Nearest Neighbors (KNN)** algorithm for a classification problem using the Iris dataset.  
Understand how KNN works, the role of normalization, and how the choice of *K* impacts performance.

---

## Tools & Libraries
- **Python** (Pandas, NumPy, Matplotlib, Seaborn)
- **Scikit-learn** (StandardScaler, KNeighborsClassifier, Metrics)

---

##  Dataset
**Iris Dataset** – 150 samples, 4 numeric features, 3 classes:
- *Iris-setosa*
- *Iris-versicolor*
- *Iris-virginica*

---

##  Steps Performed
1. **Data Loading & Cleaning**
   - Loaded `Iris.csv`
   - Dropped unnecessary `Id` column
   - Checked class distribution & summary statistics

2. **Feature & Target Separation**
   - X = Features (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`)
   - y = Target (`Species`)

3. **Feature Normalization**
   - Applied `StandardScaler` to ensure all features have equal weight in distance calculations

4. **Train-Test Split**
   - 80% training, 20% testing, with stratified sampling

5. **K Value Experimentation**
   - Tested K = 1 to 10
   - Plotted Accuracy vs K to find best value

6. **Model Training & Evaluation**
   - Trained final model with best K
   - Evaluated using **accuracy score**, **confusion matrix**, and **classification report**
   - Visualized confusion matrix with heatmap

7. **Decision Boundary Visualization**
   - Used first two features to plot decision boundaries for better understanding

---

##  Results
- **Best K Value:** (Varies depending on random state, ~K=3 or 5 typically best)
- **Accuracy:** ~97% (may vary slightly)
- Confusion matrix shows correct classification for most test samples

---

##  Visualizations
- Accuracy vs K plot
- Confusion matrix heatmap
- Decision boundary (2D visualization)

---

##  Key Learnings
- KNN is **instance-based learning** relying on distance metrics.
- **Normalization is crucial** for fair distance measurement.
- Optimal K prevents overfitting (too low) or underfitting (too high).
- KNN handles multi-class naturally.
- Sensitive to noisy data and irrelevant features.

---

## ▶ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python knn_iris.py
