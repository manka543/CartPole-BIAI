import matplotlib
matplotlib.use("Agg")  # non-interactive backend — no GUI/tkinter required (Windows safe)

import os
import time
import statistics

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import gymnasium as gym
import pygad

# ── Constants ─────────────────────────────────────────────────────────────────

N_GENES = 5       # 4 weights + 1 bias (matches main.py controller)
MAX_STEPS = 500   # CartPole-v1 theoretical maximum
N_RUNS = 10       # independent runs per configuration
MAX_GENS = 100    # generation budget per run
RESULTS_DIR = "experiment_results"

# ── Experiment configurations ─────────────────────────────────────────────────
#
# Three configs varying along four axes simultaneously:
#   1. Initialisation range  — how spread-out the initial population is
#   2. Mutation range        — how large a single mutation step can be
#   3. Mutation % genes      — fraction of genes changed each generation
#   4. Elitism (keep_parents)— how many elite solutions survive unchanged
#
# These axes all control the exploration–exploitation tradeoff:
#   Low  → exploits narrow search space quickly, risks premature convergence
#   High → explores broadly, maintains diversity, but converges more slowly

CONFIG_LOW = {
    "label": "Low Randomization",
    "color": "#2196F3",
    # Narrow initialisation: population starts in a tight cluster
    "init_range_low": -0.5,
    "init_range_high": 0.5,
    # Population and selection
    "sol_per_pop": 20,
    "num_parents_mating": 14,   # 70% of population selected
    "keep_parents": 8,           # strong elitism — best 8 always survive
    "parent_selection_type": "tournament",
    "K_tournament": 5,           # large tournament = strong selection pressure
    # Crossover
    "crossover_type": "single_point",
    "crossover_probability": 0.9,
    # Weak mutation: few genes changed, small step size
    "mutation_type": "random",
    "mutation_percent_genes": 5,
    "mutation_by_replacement": True,
    "random_mutation_min_val": -0.3,
    "random_mutation_max_val": 0.3,
}

CONFIG_BALANCED = {
    "label": "Balanced Randomization",
    "color": "#4CAF50",
    # Medium initialisation: mirrors the current main.py defaults
    "init_range_low": -2.0,
    "init_range_high": 2.0,
    # Population and selection
    "sol_per_pop": 20,
    "num_parents_mating": 10,   # 50% of population
    "keep_parents": 5,           # moderate elitism
    "parent_selection_type": "tournament",
    "K_tournament": 3,
    # Crossover
    "crossover_type": "single_point",
    "crossover_probability": 0.85,
    # Medium mutation
    "mutation_type": "random",
    "mutation_percent_genes": 10,
    "mutation_by_replacement": True,
    "random_mutation_min_val": -1.0,
    "random_mutation_max_val": 1.0,
}

CONFIG_HIGH = {
    "label": "High Randomization",
    "color": "#F44336",
    # Wide initialisation: population spread across a large region
    "init_range_low": -5.0,
    "init_range_high": 5.0,
    # Population and selection
    "sol_per_pop": 20,
    "num_parents_mating": 6,    # 30% of population
    "keep_parents": 2,           # minimal elitism — almost no individuals protected
    "parent_selection_type": "rank",   # rank selection is less greedy than tournament
    "K_tournament": 2,
    # Crossover
    "crossover_type": "uniform",       # uniform crossover mixes genes more aggressively
    "crossover_probability": 0.7,
    # Strong mutation: many genes changed with large step size
    "mutation_type": "random",
    "mutation_percent_genes": 40,
    "mutation_by_replacement": True,
    "random_mutation_min_val": -3.0,
    "random_mutation_max_val": 3.0,
}

CONFIGS = [CONFIG_LOW, CONFIG_BALANCED, CONFIG_HIGH]

# ── Core GA primitives ────────────────────────────────────────────────────────

def run_episode(weights: np.ndarray) -> float:
    """Run one headless CartPole episode. Returns steps survived (1–500)."""
    env = gym.make("CartPole-v1")  # no render_mode — headless, no SDL/OpenGL needed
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


def compute_diversity(population: np.ndarray) -> float:
    """Mean pairwise Euclidean distance between individuals in the population.

    A high value means the population is spread across gene space (diverse).
    A low value means individuals have converged to a narrow region.
    """
    n = population.shape[0]
    diffs = population[:, np.newaxis, :] - population[np.newaxis, :, :]
    dists = np.sqrt((diffs ** 2).sum(axis=2))
    return float(dists[np.triu_indices(n, k=1)].mean())

# ── Single-run experiment ─────────────────────────────────────────────────────

def run_single(config: dict, run_index: int) -> dict:
    """Build and run one pygad.GA instance from a config dict.

    Captures per-generation fitness and diversity via the on_generation
    callback. Returns a RunResult dict with all metrics.
    """
    fitness_history = []
    diversity_history = []

    def on_generation(ga):
        best_fit = ga.best_solution()[1]
        fitness_history.append(float(best_fit))
        diversity_history.append(compute_diversity(ga.population))

    # Build kwargs: forward only numeric/string PyGAD params (skip label/color)
    ga_kwargs = {k: v for k, v in config.items() if k not in ("label", "color")}

    t0 = time.perf_counter()
    ga = pygad.GA(
        num_generations=MAX_GENS,
        num_genes=N_GENES,
        fitness_func=fitness_func,
        on_generation=on_generation,
        stop_criteria="reach_500",
        **ga_kwargs,
    )
    ga.run()
    elapsed = time.perf_counter() - t0

    final_fitness = float(ga.best_solution()[1])
    converged = final_fitness >= 500.0

    # First generation index (1-based) where best fitness reached 500
    gen_to_500 = next(
        (i + 1 for i, f in enumerate(fitness_history) if f >= 500.0),
        None,
    )

    gens_completed = len(fitness_history)
    print(
        f"  [{config['label']}] run {run_index + 1:2d} | "
        f"gens={gens_completed:3d} | "
        f"fitness={final_fitness:.0f} | "
        f"{'CONVERGED' if converged else 'not converged'} | "
        f"{elapsed:.1f}s"
    )

    return {
        "config_label": config["label"],
        "config_color": config["color"],
        "run_index": run_index,
        "generations_completed": gens_completed,
        "converged": converged,
        "generations_to_500": gen_to_500,
        "final_fitness": final_fitness,
        "fitness_history": fitness_history,
        "diversity_history": diversity_history,
        "wall_time_seconds": elapsed,
    }

# ── Multi-config experiment runner ────────────────────────────────────────────

def run_all_experiments() -> list:
    """Run all configs sequentially. Sequential execution avoids Windows
    multiprocessing issues and keeps output easy to follow.
    """
    all_results = []
    total = len(CONFIGS) * N_RUNS
    completed = 0

    for config in CONFIGS:
        print(f"\n{'=' * 60}")
        print(f"Config: {config['label']}")
        print(f"  init_range=[{config['init_range_low']}, {config['init_range_high']}]  "
              f"mutation_range=[{config['random_mutation_min_val']}, {config['random_mutation_max_val']}]  "
              f"mutation%={config['mutation_percent_genes']}  "
              f"keep_parents={config['keep_parents']}")
        print(f"{'=' * 60}")

        for i in range(N_RUNS):
            result = run_single(config, i)
            all_results.append(result)
            completed += 1
            print(f"  Progress: {completed}/{total} total runs done")

    return all_results

# ── Aggregation ───────────────────────────────────────────────────────────────

def aggregate_results(all_results: list) -> dict:
    """Group RunResults by config_label and compute summary statistics."""
    groups = {}
    for r in all_results:
        label = r["config_label"]
        groups.setdefault(label, []).append(r)

    aggregates = {}
    for label, runs in groups.items():
        converged_runs = [r for r in runs if r["converged"]]
        final_fitnesses = [r["final_fitness"] for r in runs]
        speeds = [r["generations_to_500"] for r in converged_runs if r["generations_to_500"] is not None]
        times = [r["wall_time_seconds"] for r in runs]

        aggregates[label] = {
            "n_runs": len(runs),
            "n_converged": len(converged_runs),
            "success_rate": len(converged_runs) / len(runs),
            "mean_final_fitness": statistics.mean(final_fitnesses),
            "std_final_fitness": statistics.stdev(final_fitnesses) if len(final_fitnesses) > 1 else 0.0,
            "mean_generations_to_500": statistics.mean(speeds) if speeds else None,
            "median_generations_to_500": statistics.median(speeds) if speeds else None,
            "mean_wall_time": statistics.mean(times),
        }
    return aggregates


def save_summary_txt(all_results: list, aggregates: dict) -> None:
    """Write human-readable experiment summary to results/experiment_summary.txt."""
    path = os.path.join(RESULTS_DIR, "experiment_summary.txt")

    # Determine winners
    labels = list(aggregates.keys())
    best_success = max(labels, key=lambda l: aggregates[l]["success_rate"])
    best_fitness = max(labels, key=lambda l: aggregates[l]["mean_final_fitness"])
    speeds = {l: aggregates[l]["mean_generations_to_500"] for l in labels
              if aggregates[l]["mean_generations_to_500"] is not None}
    fastest = min(speeds, key=speeds.get) if speeds else "N/A"
    most_consistent = min(labels, key=lambda l: aggregates[l]["std_final_fitness"])

    with open(path, "w", encoding="utf-8") as f:
        f.write("CartPole GA — Randomization Experiment Summary\n")
        f.write("=" * 52 + "\n")
        f.write(f"Runs per configuration : {N_RUNS}\n")
        f.write(f"Max generations        : {MAX_GENS}\n")
        f.write(f"Total runs             : {N_RUNS * len(CONFIGS)}\n\n")

        for label, agg in aggregates.items():
            f.write(f"CONFIG: {label}\n")
            f.write(f"  Success rate            : {agg['n_converged']}/{agg['n_runs']} "
                    f"({agg['success_rate'] * 100:.0f}%)\n")
            if agg["mean_generations_to_500"] is not None:
                f.write(f"  Mean gens to 500        : {agg['mean_generations_to_500']:.1f}\n")
                f.write(f"  Median gens to 500      : {agg['median_generations_to_500']:.1f}\n")
            else:
                f.write(f"  Mean gens to 500        : N/A (no converged runs)\n")
            f.write(f"  Mean final fitness      : {agg['mean_final_fitness']:.1f}\n")
            f.write(f"  Std  final fitness      : {agg['std_final_fitness']:.1f}\n")
            f.write(f"  Mean wall time / run    : {agg['mean_wall_time']:.1f}s\n\n")

        f.write("CONCLUSIONS\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Highest success rate    : {best_success}\n")
        f.write(f"  Fastest convergence     : {fastest}"
                f" (mean {speeds[fastest]:.1f} gens)\n" if fastest != "N/A" else "\n")
        f.write(f"  Highest mean fitness    : {best_fitness}\n")
        f.write(f"  Most consistent (low σ) : {most_consistent}\n")

    print(f"Summary saved → {path}")

# ── Visualizations ────────────────────────────────────────────────────────────

def _config_color(all_results: list, label: str) -> str:
    for r in all_results:
        if r["config_label"] == label:
            return r["config_color"]
    return "#888888"


def plot_convergence_curves(all_results: list) -> None:
    """Plot 1: best-fitness convergence for all runs, per configuration.

    Each subplot shows individual run traces (thin, semi-transparent) plus the
    per-generation mean across runs (thick line). This reveals both the average
    learning trajectory and run-to-run variance.
    """
    labels = [c["label"] for c in CONFIGS]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Convergence Curves: Best Fitness per Generation", fontsize=14, fontweight="bold")

    for ax, label in zip(axes, labels):
        color = _config_color(all_results, label)
        runs = [r for r in all_results if r["config_label"] == label]
        n_converged = sum(1 for r in runs if r["converged"])
        max_len = max(len(r["fitness_history"]) for r in runs)

        # Pad shorter histories with their final value so arrays align
        histories = np.array([
            r["fitness_history"] + [r["final_fitness"]] * (max_len - len(r["fitness_history"]))
            for r in runs
        ])

        gens = np.arange(1, max_len + 1)
        mean_curve = histories.mean(axis=0)

        # Individual run traces
        for hist in histories:
            ax.plot(gens[:len(hist)], hist, color=color, alpha=0.25, linewidth=1)

        # Mean curve
        ax.plot(gens, mean_curve, color=color, linewidth=2.5, label=f"Mean ({N_RUNS} runs)")
        ax.axhline(500, color="gray", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_ylabel("Best Fitness", fontsize=10)
        ax.set_ylim(0, 530)
        ax.set_title(f"{label}  —  Converged: {n_converged}/{N_RUNS}", fontsize=11)
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Generation", fontsize=10)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "01_convergence_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved  → {path}")


def plot_fitness_boxplot(all_results: list) -> None:
    """Plot 2: distribution of final fitness values per configuration.

    Box plots + jittered individual points show where each config's solutions
    end up — the spread indicates consistency of the GA under that regime.
    """
    labels = [c["label"] for c in CONFIGS]
    colors = [_config_color(all_results, l) for l in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Final Fitness Distribution per Configuration", fontsize=13, fontweight="bold")

    data = [[r["final_fitness"] for r in all_results if r["config_label"] == l] for l in labels]

    bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.45,
                    medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Jittered scatter
    rng = np.random.default_rng(42)
    for i, (vals, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, color=color,
                   edgecolors="white", s=45, zorder=3, linewidths=0.5)

    ax.axvline(500, color="gray", linestyle="--", linewidth=1, alpha=0.8, label="Target (500)")
    ax.set_yticks(range(1, len(labels) + 1))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Final Best Fitness (steps balanced)", fontsize=10)
    ax.set_xlim(0, 530)
    ax.legend(fontsize=9)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "02_boxplot_fitness.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved  → {path}")


def plot_speed_boxplot(all_results: list) -> None:
    """Plot 3: distribution of generations needed to first reach fitness 500.

    Only converged runs are included. This directly answers the "learning
    speed" dimension of the analysis.
    """
    labels = [c["label"] for c in CONFIGS]
    colors = [_config_color(all_results, l) for l in labels]

    data = []
    excluded_notes = []
    for label in labels:
        runs = [r for r in all_results if r["config_label"] == label]
        speeds = [r["generations_to_500"] for r in runs
                  if r["converged"] and r["generations_to_500"] is not None]
        not_converged = sum(1 for r in runs if not r["converged"])
        data.append(speeds)
        excluded_notes.append(f"{not_converged}/{len(runs)} did not converge")

    # If no config has any converged runs, skip plot gracefully
    if all(len(d) == 0 for d in data):
        print("  Skipping plot 3 — no runs converged.")
        return

    # Replace empty lists with [None] placeholder so boxplot doesn't crash;
    # we'll mark these specially
    plot_data = [d if d else [MAX_GENS] for d in data]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Learning Speed: Generations to Reach Fitness 500", fontsize=13, fontweight="bold")

    bp = ax.boxplot(plot_data, vert=False, patch_artist=True, widths=0.45,
                    medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    rng = np.random.default_rng(42)
    for i, (vals, color) in enumerate(zip(data, colors), start=1):
        if not vals:
            continue
        jitter = rng.uniform(-0.18, 0.18, size=len(vals))
        ax.scatter(vals, np.full(len(vals), i) + jitter, color=color,
                   edgecolors="white", s=45, zorder=3, linewidths=0.5)

    ax.set_yticks(range(1, len(labels) + 1))
    yticklabels = [f"{l}\n({note})" for l, note in zip(labels, excluded_notes)]
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.set_xlabel("Generations to First Reach 500", fontsize=10)
    ax.set_xlim(0, MAX_GENS + 5)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "03_boxplot_speed.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved  → {path}")


def plot_diversity_curves(all_results: list) -> None:
    """Plot 4: population diversity (mean pairwise distance) over generations.

    Shows how quickly each configuration loses genetic diversity. Low
    randomization collapses diversity fast (premature convergence risk);
    high randomization maintains diversity but may not converge stably.
    """
    labels = [c["label"] for c in CONFIGS]
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Population Diversity Over Generations", fontsize=13, fontweight="bold")

    for label in labels:
        color = _config_color(all_results, label)
        runs = [r for r in all_results if r["config_label"] == label]
        max_len = max(len(r["diversity_history"]) for r in runs)

        histories = np.array([
            r["diversity_history"] + [r["diversity_history"][-1]] * (max_len - len(r["diversity_history"]))
            for r in runs
        ])

        gens = np.arange(1, max_len + 1)
        mean_div = histories.mean(axis=0)
        std_div = histories.std(axis=0)

        ax.plot(gens, mean_div, color=color, linewidth=2, label=label)
        ax.fill_between(gens, mean_div - std_div, mean_div + std_div,
                        color=color, alpha=0.15)

    ax.set_xlabel("Generation", fontsize=10)
    ax.set_ylabel("Mean Pairwise Euclidean Distance", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "04_diversity_over_generations.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved  → {path}")


def plot_hyperparameter_heatmap() -> None:
    """Plot 5: side-by-side hyperparameter comparison heatmap.

    Rows = the four axes that differentiate the configs.
    Columns = the three configurations.
    Cell colour reflects relative magnitude (normalised per row).
    Raw values are annotated in each cell for readability.
    """
    param_labels = [
        "Init range width\n(high − low)",
        "Mutation range\n(max − min)",
        "Mutation %\nof genes",
        "Keep parents\n(elitism)",
    ]

    # Raw values extracted from configs
    raw = np.array([
        [
            CONFIG_LOW["init_range_high"] - CONFIG_LOW["init_range_low"],
            CONFIG_BALANCED["init_range_high"] - CONFIG_BALANCED["init_range_low"],
            CONFIG_HIGH["init_range_high"] - CONFIG_HIGH["init_range_low"],
        ],
        [
            CONFIG_LOW["random_mutation_max_val"] - CONFIG_LOW["random_mutation_min_val"],
            CONFIG_BALANCED["random_mutation_max_val"] - CONFIG_BALANCED["random_mutation_min_val"],
            CONFIG_HIGH["random_mutation_max_val"] - CONFIG_HIGH["random_mutation_min_val"],
        ],
        [
            CONFIG_LOW["mutation_percent_genes"],
            CONFIG_BALANCED["mutation_percent_genes"],
            CONFIG_HIGH["mutation_percent_genes"],
        ],
        [
            CONFIG_LOW["keep_parents"],
            CONFIG_BALANCED["keep_parents"],
            CONFIG_HIGH["keep_parents"],
        ],
    ], dtype=float)

    # Normalise each row to [0, 1] for colour intensity
    row_min = raw.min(axis=1, keepdims=True)
    row_max = raw.max(axis=1, keepdims=True)
    norm = (raw - row_min) / np.where(row_max - row_min == 0, 1, row_max - row_min)

    col_labels = [c["label"] for c in CONFIGS]
    col_colors = [c["color"] for c in CONFIGS]

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.suptitle("Hyperparameter Configuration Overview", fontsize=13, fontweight="bold")

    im = ax.imshow(norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    # Annotate with raw values
    unit_map = {0: "", 1: "", 2: "%", 3: ""}
    for row in range(raw.shape[0]):
        for col in range(raw.shape[1]):
            val = raw[row, col]
            text = f"{int(val)}{unit_map[row]}" if val == int(val) else f"{val:.1f}{unit_map[row]}"
            # Dark text on light cells, light text on dark cells
            brightness = norm[row, col]
            text_color = "black" if 0.35 < brightness < 0.85 else "white" if brightness <= 0.35 else "black"
            ax.text(col, row, text, ha="center", va="center",
                    fontsize=12, fontweight="bold", color=text_color)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticks(range(len(param_labels)))
    ax.set_yticklabels(param_labels, fontsize=9)

    # Colour the x-axis tick labels with each config's colour
    for tick, color in zip(ax.get_xticklabels(), col_colors):
        tick.set_color(color)
        tick.set_fontweight("bold")

    cbar = plt.colorbar(im, ax=ax, orientation="vertical", fraction=0.03, pad=0.02)
    cbar.set_label("Relative magnitude (per parameter)", fontsize=8)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Low", "Medium", "High"])

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "05_heatmap_hyperparams.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved  → {path}")

# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("CartPole GA — Randomization Experiment")
    print(f"Configurations : {len(CONFIGS)}")
    print(f"Runs per config: {N_RUNS}")
    print(f"Max generations: {MAX_GENS}")
    print(f"Total runs     : {N_RUNS * len(CONFIGS)}")
    print(f"Results dir    : {RESULTS_DIR}/\n")

    t_start = time.perf_counter()
    all_results = run_all_experiments()
    t_total = time.perf_counter() - t_start

    print(f"\n{'=' * 60}")
    print(f"All runs complete in {t_total / 60:.1f} minutes")
    print("Generating plots and summary...")
    print(f"{'=' * 60}\n")

    aggregates = aggregate_results(all_results)
    save_summary_txt(all_results, aggregates)
    plot_convergence_curves(all_results)
    plot_fitness_boxplot(all_results)
    plot_speed_boxplot(all_results)
    plot_diversity_curves(all_results)
    plot_hyperparameter_heatmap()

    print(f"\nDone. All outputs saved to {RESULTS_DIR}/")
    print("Files:")
    for f in sorted(os.listdir(RESULTS_DIR)):
        print(f"  {os.path.join(RESULTS_DIR, f)}")
