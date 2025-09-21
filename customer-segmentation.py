# customer_segmentation.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
import os

# =============== Setup ===================
# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

# =============== Load Dataset ===================
df = pd.read_csv("data/Mall_Customers.csv")

# Drop irrelevant column
df.drop('CustomerID', axis=1, inplace=True)

print("\nDataset Info:")
print(df.info())
print("\nDataset Description:")
print(df.describe())
print("\nMissing Values:\n", df.isnull().sum())

# =============== EDA ===================
plt.figure(figsize=(15, 4))
for i, col in enumerate(["Age", "Annual Income (k$)", "Spending Score (1-100)"]):
    plt.subplot(1, 3, i+1)
    sns.histplot(df[col], kde=True, color='skyblue')
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.savefig("images/distributions.png")
plt.close()

# =============== Feature Selection ===================
X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values

# =============== Elbow Method ===================
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='purple')
plt.title('The Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.grid(True)
plt.savefig("images/elbow_method.png")
plt.close()

# =============== Apply KMeans ===================
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

# Plot clusters
plt.figure(figsize=(8, 6))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
labels = ['Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4', 'Cluster 5']

for i in range(5):
    plt.scatter(X[y_kmeans == i, 0], X[y_kmeans == i, 1],
                s=100, c=colors[i], label=labels[i])

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=300, c='yellow', label='Centroids', marker='X')

plt.title('Customer Segments')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1–100)')
plt.legend()
plt.grid(True)
plt.savefig("images/customer_clusters.png")
plt.close()

# =============== Save Results ===================
df['Cluster'] = y_kmeans
df.to_csv("clustered_customers.csv", index=False)
print("\nClustered data saved to clustered_customers.csv")

# =============== Cluster Profiles ===================
cluster_profiles = df.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\nCluster Profiles:\n", cluster_profiles)

# =============== Pairplot ===================
sns.pairplot(df, hue='Cluster', palette='Set2')
plt.suptitle("Customer Segmentation Clusters", y=1.02)
plt.savefig("images/pairplot.png")
plt.close()
