import numpy as np
import matplotlib.pyplot as plt

# Step 1: Define the input vectors
inputs = np.array([
    [1, 1, 0, 0],  # S1
    [0, 0, 0, 1],  # S2
    [1, 0, 0, 0],  # S3
    [0, 0, 1, 1]   # S4
])

# Step 2: Initialize the weight matrix
weights = np.array([
    [0.2, 0.8],
    [0.5, 0.4],
    [0.9, 0.7],
    [0.9, 0.3]
])

# Set learning rate
learning_rate = 0.5

# Function to compute Euclidean distance
def euclidean_distance(input_vector, weight_vector):
    return np.linalg.norm(input_vector - weight_vector)

# Function to update weights
def update_weights(weights, input_vector, learning_rate, bmu_index):
    weights[:, bmu_index] += learning_rate * (input_vector - weights[:, bmu_index])
    return weights

# Step 3: Plot weight vectors at each stage
def plot_weights(inputs, weights, iteration, input_idx):
    plt.figure(figsize=(8, 6))
    for i in range(weights.shape[1]):
        plt.scatter(weights[:, i][0], weights[:, i][1], color='r', s=200, marker='x', label=f'Weight Vector {i+1}')
    plt.scatter(inputs[:, 0], inputs[:, 1], color='b', s=100, label='Input Vectors')

    plt.title(f'Weight Update Visualization at Iteration {iteration+1} (Input {input_idx+1})')
    plt.xlabel('X1 Dimension')
    plt.ylabel('X2 Dimension')
    plt.legend()
    plt.grid(True)
    plt.show()

# Step 4: Apply Self-Organizing Map with visualization
def self_organizing_map(inputs, weights, learning_rate, iterations=10):
    for iteration in range(iterations):
        print(f"Iteration {iteration + 1}")
        for input_idx, input_vector in enumerate(inputs):
            # Step 4.1: Find the neuron with the minimum distance (BMU)
            distances = [euclidean_distance(input_vector, weights[:, i]) for i in range(weights.shape[1])]
            bmu_index = np.argmin(distances)
            print(f"BMU Index for input {input_vector}: {bmu_index}")
            
            # Step 4.2: Update the weights for the BMU
            weights = update_weights(weights, input_vector, learning_rate, bmu_index)
            print(f"Updated weights after input {input_vector}: \n{weights}")
            
            # Plot the weight vectors after each update
            plot_weights(inputs, weights, iteration, input_idx)
    
    return weights

# Step 5: Train the SOM with visualization
final_weights = self_organizing_map(inputs, weights, learning_rate)

# Step 6: Display final weight vectors
print("Final weights: \n", final_weights)
