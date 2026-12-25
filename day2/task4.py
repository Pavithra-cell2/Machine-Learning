import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# REQUIREMENT 1: CREATE 300 DATA POINTS

X, y = make_blobs(
    n_samples=300,
    centers=4,
    random_state=7
)

print("Total Data Points:", len(X))
print("Number of Features:", X.shape[1])


# REQUIREMENT 2: ELBOW METHOD (K = 2 TO 8)

inertias = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=7,
        n_init=10
    )
    model.fit(X)
    inertias.append(model.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(range(2, 9), inertias, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.grid()
plt.savefig("elbow_curve.png")
plt.show()


# REQUIREMENT 3: SILHOUETTE SCORE

silhouette_scores = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=7,
        n_init=10
    )
    labels = model.fit_predict(X)

    score = silhouette_score(X, labels)
    silhouette_scores.append(score)

    print(f"K = {k}, Silhouette Score = {score:.3f}")

best_k = range(2, 9)[np.argmax(silhouette_scores)]

print("\nBest K by Silhouette:", best_k)
print("Best Silhouette Score:",
      round(max(silhouette_scores), 3))


# REQUIREMENT 4: FINAL CLUSTERS WITH CENTROIDS

final_model = KMeans(
    n_clusters=best_k,
    random_state=7,
    n_init=10
)

final_labels = final_model.fit_predict(X)
centroids = final_model.cluster_centers_

plt.figure(figsize=(7, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=final_labels,
    cmap='viridis',
    s=30
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    color='red',
    marker='X',
    s=200,
    label='Centroids'
)

plt.title("Final K-Means Clusters")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.savefig("final_clusters.png")
plt.show()


# REQUIREMENT 5: MALL CUSTOMERS STYLE DATA

np.random.seed(7)

customer_groups = [
    (25, 80),
    (25, 20),
    (55, 50),
    (85, 80),
    (85, 20)
]

mall_data = np.vstack([
    np.random.normal(loc=center, scale=6, size=(40, 2))
    for center in customer_groups
])

mall_data = np.clip(mall_data, 1, 99)

mall_df = pd.DataFrame(
    mall_data,
    columns=['Annual Income', 'Spending Score']
)

mall_model = KMeans(
    n_clusters=5,
    random_state=7,
    n_init=10
)

mall_df['Cluster'] = mall_model.fit_predict(mall_data)

print("\nMALL CUSTOMER CLUSTER CENTERS")
print(mall_model.cluster_centers_.round(2))

print("\nCUSTOMER SEGMENTATION")

for i, center in enumerate(mall_model.cluster_centers_):
    income, spending = center

    if income >= 65 and spending >= 60:
        description = "High income, high spending customers"
    elif income >= 65 and spending < 40:
        description = "High income, low spending customers"
    elif income < 40 and spending >= 60:
        description = "Low income, high spending customers"
    elif income < 40 and spending < 40:
        description = "Low income, low spending customers"
    else:
        description = "Average income, average spending customers"

    print(f"Cluster {i}: {description}")


# MALL CUSTOMER CLUSTER GRAPH

plt.figure(figsize=(7, 5))

plt.scatter(
    mall_data[:, 0],
    mall_data[:, 1],
    c=mall_df['Cluster'],
    cmap='rainbow',
    s=30
)

plt.scatter(
    mall_model.cluster_centers_[:, 0],
    mall_model.cluster_centers_[:, 1],
    color='black',
    marker='X',
    s=200,
    label='Centroids'
)

plt.title("Mall Customer Segmentation")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.legend()
plt.savefig("mall_customer_clusters.png")
plt.show()


print("\nTASK 2 COMPLETED SUCCESSFULLY!")

