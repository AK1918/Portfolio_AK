import numpy as np
import matplotlib.pyplot as plt

# Define the fitness function
def fitness_function(x):
    return -1 * (x**2 - 4*x + 4)    # A simple quadratic function

# Genetic Algorithm
def genetic_algorithm(pop_size, num_generations):
    population = np.random.uniform(-10, 10, pop_size)  # Initialize random population
    for _ in range(num_generations):
        fitness_scores = fitness_function(population)
        parents = population[np.argsort(fitness_scores)[-2:]]  # Select top 2 parents

        # Crossover and mutation
        offspring = []
        for _ in range(pop_size):
            child = (parents[0] + parents[1]) / 2 + np.random.uniform(-1, 1)
            offspring.append(child)
        population = np.array(offspring)
    return population

# Run the genetic algorithm
best_solution = genetic_algorithm(pop_size=10, num_generations=100)
print(f'Best Solution: {best_solution}')
