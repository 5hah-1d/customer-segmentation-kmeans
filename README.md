# Customer Segmentation using K-Means

This project applies **K-Means clustering** on the Mall Customers dataset to group customers into distinct segments based on their **Annual Income** and **Spending Score**.

---

## 📊 Dataset
- Source: Mall_Customers.csv  
- Features used:
  - Age
  - Annual Income (k$)
  - Spending Score (1–100)

---

## 🔎 Methodology
1. **Data Preprocessing** – dropped irrelevant columns, handled missing values  
2. **Exploratory Data Analysis (EDA)** – visualized feature distributions  
3. **Elbow Method** – identified optimal number of clusters  
4. **K-Means Clustering** – grouped customers into segments  
5. **Cluster Profiling** – analyzed average Age, Income, Spending per segment  
6. **Visualization** – scatter plots, pairplots, cluster centroids  

---

## 📈 Results
- Optimal clusters chosen: **5**
- Example visualizations:

### Distribution of Features
![Distributions](images/distributions.png)

### Elbow Method
![Elbow Method](images/elbow_method.png)

### Customer Clusters
![Customer Clusters](images/customer_clusters.png)

### Pairplot
![Pairplot](images/pairplot.png)

---

## 💡 Use Case
- Helps businesses **target customer groups** with personalized marketing strategies.  
- Identifies **high-spending customers** vs **budget-conscious groups**.  

---

## ⚙️ How to Run
```bash
# Clone the repository
git clone https://github.com/5hah_1d/customer-segmentation-kmeans.git
cd customer-segmentation-kmeans

# Install dependencies
pip install -r requirements.txt

# Run Jupyter Notebook
jupyter notebook customer_segmentation.ipynb
