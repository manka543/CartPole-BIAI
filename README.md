# CartPole — Genetic Algorithm (BIAI Project)

A genetic algorithm that evolves a linear controller to balance a pole on a cart — **CartPole-v1** environment from [OpenAI Gymnasium](https://gymnasium.farama.org/).  
Developed as part of the **BIAI** (Biologically Inspired Artificial Intelligence) course.

---

## Project requirements

Requirements from `requirements.pdf`:

| Requirement | Status |
|---|---|
| Implement a genetic algorithm to solve a chosen problem | ✅ |
| Use an OpenAI Gymnasium environment | ✅ CartPole-v1 |
| Use the PyGAD library | ✅ |
| Visualisations with Matplotlib | ✅ |
| Host project on GitHub | ✅ |
| Final presentation with a working demonstration | ✅ `demo.py` |

---

## How it works

Each individual in the population is a set of 5 parameters: **4 weights + 1 bias**.  
At every step the controller computes `W · observation + bias` and pushes the cart left or right based on the sign.  
**Fitness = number of steps the pole stays balanced** (maximum: 500).

The GA evolves the population for up to 100 generations and stops early once a perfect score of 500 is reached.

### Default parameters

| Parameter | Value |
|---|---|
| Population size | 20 |
| Selection | Tournament (K=3) |
| Crossover | Single-point |
| Mutation | Random (±1.0, 10% of genes) |
| Elitism | 5 best individuals kept |
| Init range | [−2.0, 2.0] |

---

## Installation

**Requires:** Python 3.10 or newer.

### Windows

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs: gymnasium, pygad, matplotlib, numpy, imageio, imageio-ffmpeg, Pillow.  
`imageio-ffmpeg` ships its own ffmpeg binary — **no system-level ffmpeg installation required**.

---

## Running

### `python main.py` — single training run

Trains the controller and opens a window showing the best solution in real time.  
Results saved to **`main_results/`**:

| File | Contents |
|---|---|
| `01_fitness_convergence.png` | Convergence curve — best fitness per generation |
| `02_initial_vs_final.png` | Initial population histogram (left) + convergence curve (right) |

Expected output:

```
Evaluating initial population...
Running genetic algorithm on CartPole-v1...
Population: 20 | Max generations: 100

Generation   1 | Best fitness: 42.0
Generation   2 | Best fitness: 87.0
...
Generation  18 | Best fitness: 500.0

Best fitness achieved: 500.0 / 500
Plot saved → main_results/01_fitness_convergence.png
Plot saved → main_results/02_initial_vs_final.png

Visualizing best solution...
Final episode score: 500.0
```

---

### `python experiment.py` — randomisation experiment (~15–25 min)

Compares **3 GA configurations** (Low / Balanced / High randomisation) over 10 independent runs each (30 total).  
Results saved to **`experiment_results/`**:

| File | Contents |
|---|---|
| `01_convergence_curves.png` | Convergence curves for all 10 runs + mean per configuration |
| `02_boxplot_fitness.png` | Final fitness distribution (box plots + jitter) |
| `03_boxplot_speed.png` | Generations to reach fitness 500 (converged runs only) |
| `04_diversity_over_generations.png` | Population diversity over time (mean pairwise Euclidean distance) |
| `05_heatmap_hyperparams.png` | Hyperparameter overview heatmap |
| `experiment_summary.txt` | Text summary: success rates, convergence speed, conclusions |

#### Research question

> *What is the optimal balance between exploration and stability in a GA for CartPole?  
> How do high and low levels of randomisation affect learning speed and performance?*

#### Three configurations

| Parameter | Low Randomisation | Balanced | High Randomisation |
|---|---|---|---|
| Init range | [−0.5, 0.5] | [−2.0, 2.0] | [−5.0, 5.0] |
| Mutation range | [−0.3, 0.3] | [−1.0, 1.0] | [−3.0, 3.0] |
| Mutation % genes | 5% | 10% | 40% |
| Elitism (keep_parents) | 8 | 5 | 2 |

**Low Randomisation** — narrow init, small mutations, strong elitism. Converges fast when a good region is found, but prone to premature convergence.

**Balanced Randomisation** — mirrors `main.py` defaults. Moderate mutation and elitism provide stable learning while maintaining enough diversity.

**High Randomisation** — wide init, large mutations, minimal elitism. Maintains diversity throughout training, but strong perturbations slow down fine-tuning.

#### Results

| Configuration | Success rate | Mean gens to 500 | Mean final fitness |
|---|---|---|---|
| Low Randomisation | — | — | — |
| Balanced Randomisation | — | — | — |
| High Randomisation | — | — | — |

*Run `python experiment.py`, then check `experiment_results/experiment_summary.txt`.*

---

### `python demo.py` — presentation materials (~5–10 min)

Generates all demonstration materials for the final presentation.  
Results saved to **`demo_results/`**:

| File | Contents |
|---|---|
| `initial_episode.mp4` | Video of an untrained (random) controller — pole falls quickly |
| `final_episode.mp4` | Video of the best trained controller — pole stays up for 500 steps |
| `comparison_video.mp4` | Both videos side by side with text labels |
| `initial_population_fitness.png` | Fitness histogram of the initial population (before training) |
| `final_fitness_curve.png` | GA training convergence curve |
| `comparison_plot.png` | Both plots side by side |

---

## Project structure

```
.
├── main.py                      # single training run with live rendering
├── experiment.py                # 3-configuration randomisation experiment
├── demo.py                      # presentation demo materials
├── requirements.txt             # Python dependencies
├── README.md
├── requirements.pdf             # original BIAI project requirements
├── main_results/                # created by main.py
│   ├── 01_fitness_convergence.png
│   └── 02_initial_vs_final.png
├── experiment_results/          # created by experiment.py
│   ├── 01_convergence_curves.png
│   ├── 02_boxplot_fitness.png
│   ├── 03_boxplot_speed.png
│   ├── 04_diversity_over_generations.png
│   ├── 05_heatmap_hyperparams.png
│   └── experiment_summary.txt
└── demo_results/                # created by demo.py
    ├── initial_episode.mp4
    ├── final_episode.mp4
    ├── comparison_video.mp4
    ├── initial_population_fitness.png
    ├── final_fitness_curve.png
    └── comparison_plot.png
```
