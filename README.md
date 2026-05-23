# CartPole Genetic Algorithm

Genetic algorithm that evolves a linear controller to balance a pole on a cart (CartPole-v1, OpenAI Gymnasium). Based on Task 1 of the BIAI project.

## How it works

Each individual in the population is a set of 5 parameters (4 weights + 1 bias). At every step the controller computes `W · observation + bias` and pushes the cart left or right depending on the sign. Fitness = number of steps the pole stays balanced (max 500). The GA evolves the population over up to 100 generations and stops early once a perfect score of 500 is reached.

## Requirements

- Python 3.10 or newer
- Works on **Windows**, macOS, and Linux

## Installation

### Windows (Command Prompt or PowerShell)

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

## Running

```bash
python main.py
```

> On macOS/Linux you may need `python3 main.py` if `python` is not in PATH.

## Expected output

```
Running genetic algorithm on CartPole-v1...
Population: 50 | Max generations: 100

Generation   1 | Best fitness: 42.0
Generation   2 | Best fitness: 87.0
...
Generation  18 | Best fitness: 500.0

Best fitness achieved: 500.0 / 500
Fitness plot saved to fitness_plot.png
Visualizing best solution...
Final episode score: 500.0
```

After training:

- **`fitness_plot.png`** — chart of best fitness per generation
- A window opens showing the best controller balancing the pole in real time

## Project structure

```
.
├── main.py            # genetic algorithm
├── requirements.txt   # Python dependencies
└── README.md
```
