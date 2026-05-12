import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load sample retail data
np.random.seed(42)
n_customers = 1000
data = {
    'CustomerID': range(1, n_customers+1),
    'Recency': np.random.randint(1, 365, n_customers),
    'Frequency': np.random.randint(1, 50, n_customers),
    'Monetary': np.random.randint(50, 5000, n_customers)
}
df = pd.DataFrame(data)

# RFM Scoring
rfm = df.copy()
rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5])
rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)

# K-Means Clustering
features = rfm[['Recency', 'Frequency', 'Monetary']]
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(scaled)

print("Customer Segments:")
print(rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().round(1))

# Visualization
plt.figure(figsize=(10,6))
sns.scatterplot(data=rfm, x='Frequency', y='Monetary', hue='Cluster', palette='viridis', s=60)
plt.title('Customer Segments by Frequency & Monetary Value')
plt.show()