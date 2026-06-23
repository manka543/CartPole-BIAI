import matplotlib
matplotlib.use("Agg")  # MUST come before any other matplotlib import — Windows safe

import os
import numpy as np
import gymnasium as gym
import pygad
import matplotlib.pyplot as plt
import imageio
from PIL import Image, ImageDraw, ImageFont

# ── Constants ──────────────────────────────────────────────────────────────────

N_GENES     = 5       # 4 weights + 1 bias
MAX_STEPS   = 500     # CartPole-v1 theoretical maximum
SOL_PER_POP = 20
NUM_GENS    = 100
RESULTS_DIR = "demo_results"
VIDEO_FPS   = 30
INIT_LOW    = -2.0
INIT_HIGH   =  2.0

# ── Controller helpers ─────────────────────────────────────────────────────────

def run_episode_headless(weights: np.ndarray) -> float:
    """Run one CartPole episode without rendering. Returns steps survived."""
    env = gym.make("CartPole-v1")
    obs, _ = env.reset()
    total = 0.0
    for _ in range(MAX_STEPS):
        action = 1 if float(np.dot(weights[:4], obs) + weights[4]) > 0 else 0
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if terminated or truncated:
            break
    env.close()
    return total


def fitness_func(ga_instance, solution, solution_idx):
    return run_episode_headless(solution)


def evaluate_population(population: np.ndarray) -> np.ndarray:
    """Evaluate every individual headlessly. Returns 1-D fitness array."""
    return np.array([run_episode_headless(w) for w in population])


def capture_episode_frames(weights: np.ndarray) -> list:
    """Run one episode with rgb_array rendering and return all frames."""
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    frames = []
    for _ in range(MAX_STEPS):
        frames.append(env.render())
        action = 1 if float(np.dot(weights[:4], obs) + weights[4]) > 0 else 0
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            frames.append(env.render())
            break
    env.close()
    return frames

# ── Video helpers ──────────────────────────────────────────────────────────────

def add_label_to_frame(frame: np.ndarray, label: str) -> np.ndarray:
    """Burn a text label onto a frame using Pillow."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        # Pillow < 10.1.0 fallback — load_default() ignores size arg
        font = ImageFont.load_default()
    draw.text((10, 10), label, fill=(255, 220, 0), font=font,
              stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(img)


def pad_frames_to_length(frames: list, target_len: int) -> list:
    """Extend frame list to target_len by repeating the last frame."""
    if len(frames) >= target_len:
        return frames[:target_len]
    return frames + [frames[-1]] * (target_len - len(frames))


def _pad_height(frame: np.ndarray, target_h: int) -> np.ndarray:
    delta = target_h - frame.shape[0]
    if delta <= 0:
        return frame
    return np.pad(frame, ((0, delta), (0, 0), (0, 0)), constant_values=0)


def make_side_by_side_frames(
    frames_left: list,
    frames_right: list,
    label_left: str = "INITIAL (untrained)",
    label_right: str = "FINAL (trained)",
) -> list:
    """Combine two equally-long frame lists side by side with text labels."""
    assert len(frames_left) == len(frames_right)
    result = []
    for fl, fr in zip(frames_left, frames_right):
        h = max(fl.shape[0], fr.shape[0])
        fl = _pad_height(fl, h)
        fr = _pad_height(fr, h)
        fl = add_label_to_frame(fl, label_left)
        fr = add_label_to_frame(fr, label_right)
        result.append(np.concatenate([fl, fr], axis=1))
    return result


def save_video(frames: list, path: str, fps: int = VIDEO_FPS) -> None:
    """Write frames to an MP4 file using imageio + ffmpeg."""
    writer = imageio.get_writer(
        path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=7,
        ffmpeg_log_level="quiet",
    )
    for frame in frames:
        writer.append_data(frame)
    writer.close()

# ── GA ─────────────────────────────────────────────────────────────────────────

def run_ga(initial_population: np.ndarray):
    """Run GA from a given initial population. Returns (best_weights, fitness_history)."""
    fitness_history = []

    def on_generation(ga):
        fitness_history.append(float(ga.best_solution()[1]))
        gen = ga.generations_completed
        best = fitness_history[-1]
        print(f"  Generation {gen:3d} | Best: {best:.0f}")

    ga = pygad.GA(
        num_generations=NUM_GENS,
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
        suppress_warnings=True,
    )
    ga.run()
    best_weights, best_fitness, _ = ga.best_solution()
    print(f"  Training complete. Best fitness: {best_fitness:.0f}")
    return np.array(best_weights), fitness_history

# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_initial_fitness(scores: np.ndarray, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores, bins=12, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(scores.mean(), color="red", linestyle="--", linewidth=1.5,
               label=f"Mean = {scores.mean():.1f}")
    ax.set_xlabel("Fitness (steps balanced)")
    ax.set_ylabel("Count")
    ax.set_title("Initial Population Fitness Distribution\n(before training, random weights)")
    ax.set_xlim(0, MAX_STEPS + 20)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_fitness_convergence(history: list, path: str) -> None:
    gens = list(range(1, len(history) + 1))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(gens, history, color="#4CAF50", linewidth=2)
    ax.fill_between(gens, 0, history, color="#4CAF50", alpha=0.12)
    ax.axhline(500, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Target (500)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Fitness (steps balanced)")
    ax.set_title("GA Training — Fitness Convergence")
    ax.set_ylim(0, 530)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_comparison(scores: np.ndarray, history: list, path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CartPole GA — Before vs After Training", fontsize=13, fontweight="bold")

    ax1.hist(scores, bins=12, color="#2196F3", edgecolor="white", alpha=0.85)
    ax1.axvline(scores.mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"Mean = {scores.mean():.1f}")
    ax1.set_xlabel("Fitness (steps balanced)")
    ax1.set_ylabel("Count")
    ax1.set_title("Initial Population\n(before training)")
    ax1.set_xlim(0, MAX_STEPS + 20)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    gens = list(range(1, len(history) + 1))
    ax2.plot(gens, history, color="#4CAF50", linewidth=2)
    ax2.fill_between(gens, 0, history, color="#4CAF50", alpha=0.12)
    ax2.axhline(500, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Target (500)")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best Fitness (steps balanced)")
    ax2.set_title("After Training\n(best individual per generation)")
    ax2.set_ylim(0, 530)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("=== CartPole GA Demo ===\n")

    # [1/7] Build initial population with fixed seed
    print("[1/7] Building initial population...")
    rng = np.random.default_rng(42)
    init_pop = rng.uniform(INIT_LOW, INIT_HIGH, size=(SOL_PER_POP, N_GENES))

    # [2/7] Evaluate initial population (for plot)
    print("[2/7] Evaluating initial population (headless)...")
    init_scores = evaluate_population(init_pop)
    print(f"      Mean initial fitness: {init_scores.mean():.1f}  |  "
          f"Best: {init_scores.max():.1f}  |  Worst: {init_scores.min():.1f}")

    # [3/7] Capture initial episode video (worst individual = most dramatic)
    print("[3/7] Capturing initial episode video...")
    worst_idx = int(np.argmin(init_scores))
    init_frames = capture_episode_frames(init_pop[worst_idx])
    init_video_path = os.path.join(RESULTS_DIR, "initial_episode.mp4")
    save_video(init_frames, init_video_path)
    print(f"      Saved {init_video_path}  ({len(init_frames)} frames)")

    # [4/7] Train GA
    print("[4/7] Running genetic algorithm...")
    best_weights, fitness_history = run_ga(init_pop)

    # [5/7] Capture final episode video (best trained controller)
    print("[5/7] Capturing final episode video...")
    final_frames = capture_episode_frames(best_weights)
    final_video_path = os.path.join(RESULTS_DIR, "final_episode.mp4")
    save_video(final_frames, final_video_path)
    print(f"      Saved {final_video_path}  ({len(final_frames)} frames)")

    # [6/7] Build and save side-by-side comparison video
    print("[6/7] Building comparison video...")
    target_len = max(len(init_frames), len(final_frames))
    combined = make_side_by_side_frames(
        pad_frames_to_length(init_frames, target_len),
        pad_frames_to_length(final_frames, target_len),
    )
    comp_video_path = os.path.join(RESULTS_DIR, "comparison_video.mp4")
    save_video(combined, comp_video_path)
    w = combined[0].shape[1]
    h = combined[0].shape[0]
    print(f"      Saved {comp_video_path}  ({len(combined)} frames, {w}x{h} px)")

    # [7/7] Save plots
    print("[7/7] Generating plots...")
    plot_initial_fitness(init_scores, os.path.join(RESULTS_DIR, "initial_population_fitness.png"))
    print(f"      Saved initial_population_fitness.png")
    plot_fitness_convergence(fitness_history, os.path.join(RESULTS_DIR, "final_fitness_curve.png"))
    print(f"      Saved final_fitness_curve.png")
    plot_comparison(init_scores, fitness_history, os.path.join(RESULTS_DIR, "comparison_plot.png"))
    print(f"      Saved comparison_plot.png")

    print(f"\nDone. All outputs saved to {RESULTS_DIR}/")
    print("Files:")
    for f in sorted(os.listdir(RESULTS_DIR)):
        size_kb = os.path.getsize(os.path.join(RESULTS_DIR, f)) // 1024
        print(f"  {os.path.join(RESULTS_DIR, f)}  ({size_kb} KB)")
