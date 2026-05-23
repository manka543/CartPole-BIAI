import numpy as np
import gymnasium as gym
import pygad
import matplotlib.pyplot as plt

# CartPole-v1: observation = [cart_pos, cart_vel, pole_angle, pole_vel]
# Controller: action = 1 if (W · obs + bias) > 0 else 0
N_GENES = 5       # 4 weights + 1 bias
MAX_STEPS = 500   # CartPole-v1 theoretical max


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


ga_instance = pygad.GA(
    num_generations=100,
    num_parents_mating=10,
    fitness_func=fitness_func,
    sol_per_pop=20,
    num_genes=N_GENES,
    init_range_low=-2.0,
    init_range_high=2.0,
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

print("Running genetic algorithm on CartPole-v1...")
print(f"Population: {ga_instance.sol_per_pop} | Max generations: {ga_instance.num_generations}\n")
ga_instance.run()

best_solution, best_fitness, _ = ga_instance.best_solution()
print(f"\nBest fitness achieved: {best_fitness:.1f} / {MAX_STEPS}")

plt.figure(figsize=(10, 5))
plt.plot(ga_instance.best_solutions_fitness, linewidth=2)
plt.xlabel("Generation")
plt.ylabel("Fitness (steps balanced)")
plt.title("CartPole GA — Fitness over Generations")
plt.tight_layout()
plt.savefig("fitness_plot.png", dpi=150)
print("Fitness plot saved to fitness_plot.png")
plt.show()

print("\nVisualizing best solution...")
final_score = run_episode(best_solution, render=True)
print(f"Final episode score: {final_score:.1f}")
