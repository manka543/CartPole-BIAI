import matplotlib
matplotlib.use("Agg")  # non-interactive backend — Windows safe; gym rendering uses its own window

import os
import numpy as np
import gymnasium as gym
import pygad
import matplotlib.pyplot as plt

# CartPole-v1: observation = [cart_pos, cart_vel, pole_angle, pole_vel]
# Controller: action = 1 if (W · obs + bias) > 0 else 0
N_GENES = 5       # 4 weights + 1 bias
MAX_STEPS = 500   # CartPole-v1 theoretical max
SOL_PER_POP = 20
RESULTS_DIR = "main_results"


def run_episode(weights, render=False):
    env = gym.make("CartPole-v1", render_mode="human" if render else None)
    obs, _ = env.reset()
    total_reward = 0.0
    for _ in range(MAX_STEPS):
        score = float(np.dot(weights[:4], obs) + weights[4])
        action = 1 if score > 0 else 0
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    env.close()
    return total_reward


def fitness_func(ga_instance, solution, solution_idx):
    return run_episode(solution)


def on_generation(ga_instance):
    gen = ga_instance.generations_completed
    best = ga_instance.best_solution()[1]
    print(f"Generation {gen:3d} | Best fitness: {best:.1f}")


os.makedirs(RESULTS_DIR, exist_ok=True)

# Build initial population with fixed seed so the "before training" plot
# exactly matches what the GA actually started from.
rng = np.random.default_rng(42)
initial_population = rng.uniform(-2.0, 2.0, size=(SOL_PER_POP, N_GENES))

# Evaluate the initial population headlessly for the "before" histogram
print("Evaluating initial population...")
init_fitness = np.array([run_episode(w) for w in initial_population])

ga_instance = pygad.GA(
    num_generations=100,
    num_parents_mating=10,
    fitness_func=fitness_func,
    initial_population=initial_population,
    parent_selection_type="tournament",
    keep_parents=5,
    crossover_type="single_point",
    mutation_type="random",
    mutation_percent_genes=10,
    mutation_by_replacement=True,
    random_mutation_min_val=-1.0,
    random_mutation_max_val=1.0,
    on_generation=on_generation,
    stop_criteria="reach_500",
)

print("\nRunning genetic algorithm on CartPole-v1...")
print(f"Population: {SOL_PER_POP} | Max generations: {ga_instance.num_generations}\n")
ga_instance.run()

best_solution, best_fitness, _ = ga_instance.best_solution()
print(f"\nBest fitness achieved: {best_fitness:.1f} / {MAX_STEPS}")

fitness_history = ga_instance.best_solutions_fitness

# Plot 1 — convergence curve
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(fitness_history, linewidth=2, color="#4CAF50")
ax.axhline(500, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Target (500)")
ax.set_xlabel("Generation")
ax.set_ylabel("Best Fitness (steps balanced)")
ax.set_title("CartPole GA — Fitness over Generations")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
path1 = os.path.join(RESULTS_DIR, "01_fitness_convergence.png")
plt.savefig(path1, dpi=150, bbox_inches="tight")
plt.close()
print(f"Plot saved → {path1}")

# Plot 2 — initial population histogram (left) vs convergence curve (right)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("CartPole GA — Before vs After Training", fontsize=13, fontweight="bold")

ax1.hist(init_fitness, bins=12, color="#2196F3", edgecolor="white", alpha=0.85)
ax1.axvline(init_fitness.mean(), color="red", linestyle="--", linewidth=1.5,
            label=f"Mean = {init_fitness.mean():.1f}")
ax1.set_xlabel("Fitness (steps balanced)")
ax1.set_ylabel("Count")
ax1.set_title("Initial Population\n(before training, random weights)")
ax1.set_xlim(0, MAX_STEPS + 20)
ax1.legend()
ax1.grid(True, alpha=0.3)

gens = list(range(1, len(fitness_history) + 1))
ax2.plot(gens, fitness_history, color="#4CAF50", linewidth=2)
ax2.fill_between(gens, 0, fitness_history, color="#4CAF50", alpha=0.12)
ax2.axhline(500, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Target (5000)")
ax2.set_xlabel("Generation")
ax2.set_ylabel("Best Fitness (steps balanced)")
ax2.set_title("After Training\n(best individual per generation)")
ax2.set_ylim(0, 530)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
path2 = os.path.join(RESULTS_DIR, "02_initial_vs_final.png")
plt.savefig(path2, dpi=150, bbox_inches="tight")
plt.close()
print(f"Plot saved → {path2}")

print("\nVisualizing best solution...")
final_score = run_episode(best_solution, render=True)
print(f"Final episode score: {final_score:.1f}")
