# Step 1: Import Required Libraries
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np


# Step 2: Load the Dataset
# You can copy the provided data into a CSV file called 'pokemon_data.csv'
df = pd.read_csv('Pokemon.csv')


# Step 3: Preprocess the Data
# Drop categorical columns like 'Name', 'Type 1', 'Type 2', 'Legendary' as they are non-numeric
X = df.drop(['#', 'Name', 'Type 1', 'Type 2', 'Legendary'], axis=1)


# Step 4: Standardize the Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Step 5: Apply PCA
# We will reduce the dataset to 2 principal components
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


# Check how much variance is explained by each principal component
print("Explained variance ratio:", pca.explained_variance_ratio_)


# Step 6: Visualize PCA Result
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=np.arange(len(X_pca)))  # Color by index
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('PCA of Pokémon Dataset')
plt.colorbar(label='Index')
plt.show()
