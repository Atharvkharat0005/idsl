# Step 1: Import Required Libraries
# These are tools we need to load data, scale it, apply PCA, and draw graphs.

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

iris = load_iris()
X = iris.data
y = iris.target
target_name = iris.target_names
print(target_name)

print(iris.data.shape)


x_pca_2d = PCA(n_components=2).fit_transform(X)
x_pca_3d = PCA(n_components=3).fit_transform(X)



plt.figure(figsize=(12, 5))
for i, species in enumerate(target_name):
    plt.scatter(x_pca_2d[y == i, 0], x_pca_2d[y == i, 1], label=species)

plt.grid(True) 


fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
for i, species in enumerate(target_name):
    ax.scatter(
        x_pca_3d[y == i, 0],
        x_pca_3d[y == i, 1],
        x_pca_3d[y == i, 2],
        label=species,
        alpha=0.7
    )

plt.show()