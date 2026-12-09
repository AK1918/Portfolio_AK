import numpy as np
import matplotlib.pyplot as plt
from minisom import MiniSom
# Manual inputs
X = np.array([
 [0.1, 0.2, 0.3],
 [0.2, 0.1, 0.4],
 [0.8, 0.9, 0.7],
 [0.9, 0.8, 0.8]
])
# Given initial weights directly in shape (1, 4, 3)
weights = np.array([
 [[0.1, 0.1, 0.1], [0.2, 0.3, 0.2], [0.7, 0.8, 0.7], [0.9, 0.9, 0.9]]
], dtype=float)
# Initialize SOM and load weights
som = MiniSom(x=1, y=4, input_len=X.shape[1], sigma=1.0, learning_rate=0.5)
som._weights = weights.copy()
som.train_random(X, 100)
print("Quantization Error:", round(som.quantization_error(X), 4))
print("Winning Neuron for Sample 0:", som.winner(X[0]))
print("Winning Neuron for Sample 2:", som.winner(X[2]))
print("\nUpdated Weights:\n", np.round(som.get_weights().reshape(-1, X.shape[1]), 3))
w0 = som.winner(X[0])
w2 = som.winner(X[2])
print("Quantization Error:", round(som.quantization_error(X), 4))
print("Winning Neuron for Sample 0:", int(w0[0]), int(w0[1]))
print("Winning Neuron for Sample 2:", int(w2[0]), int(w2[1]))
print("\nUpdated Weights:\n", np.round(som.get_weights().reshape(-1, X.shape[1]), 3))
plt.pcolor(som.distance_map().T, cmap="coolwarm")
plt.colorbar(label="Distance")
plt.title("SOM Distance Map (U-Matrix)")
plt.show()