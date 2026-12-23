# DQN CartPole

A reproducible Deep Q-Network (DQN) implementation for **Gymnasium CartPole-v1**, built with PyTorch.

The project includes:
- A two-layer MLP Q-network
- Epsilon-greedy exploration with exponential decay
- Uniform experience replay
- A separately maintained target network
- Bellman TD targets and MSE loss
- Periodic evaluation, CSV logging, model checkpoints, and learning curves
- Seeded runs for repeatable experiments

> **Important:** No training results are bundled or claimed yet. Run the commands below to generate results on your machine. The previous uploaded files did not include `hyperparameters.yml` or a trained checkpoint, so the original experiment's performance cannot be reconstructed from those files alone.

## Environment

- Python 3.10+
- PyTorch
- Gymnasium classic-control
- NumPy, pandas, matplotlib, PyYAML

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train

```bash
python train.py --config configs/cartpole.yaml --seed 42
```

Run several independent seeds:

```bash
for seed in 11 22 33 44 55; do
  python train.py --config configs/cartpole.yaml --seed "$seed"
done
```

Each run writes to `runs/seed_<seed>/`:
- `training.csv`: episode reward, length, epsilon, and rolling reward
- `evaluation.csv`: evaluation mean, standard deviation, and success rate
- `learning_curve.png`: training reward and periodic evaluation curve
- `best_model.pt`: checkpoint selected by evaluation reward
- `config.json`: resolved experiment configuration

## Evaluate a checkpoint

```bash
python evaluate.py --checkpoint runs/seed_42/best_model.pt --episodes 100 --seed 1000
```

Success is defined as reaching the CartPole-v1 time-limit threshold of 500 steps. Evaluation uses a greedy policy (no epsilon exploration).

## Metrics to report

For a defensible resume or report, run at least 5 seeds and report:
- Mean and standard deviation of final evaluation mean reward across seeds
- Mean evaluation success rate across seeds
- Best and median evaluation reward
- Training episodes and wall-clock time
- A learning curve with uncertainty bands, if aggregating multiple seeds

Do not use the training maximum reward as the sole measure of performance; use held-out evaluation episodes.

## Algorithm

For a transition `(s, a, r, s', terminated)`, the one-step target is:

\[
y = r + \gamma(1-d)\max_{a'}Q_{\text{target}}(s',a')
\]

The online network minimizes:

\[
L(\theta)=\frac{1}{B}\sum_{i=1}^{B}
\left(Q_\theta(s_i,a_i)-y_i\right)^2
\]

The target network is synchronized from the online network at a fixed environment-step interval. Epsilon is decayed after each optimizer update.

## Project structure

```text
dqn-cartpole/
├── configs/cartpole.yaml
├── src/
│   ├── __init__.py
│   ├── dqn.py
│   ├── replay_buffer.py
│   └── utils.py
├── train.py
├── evaluate.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Notes / implementation choices

- `terminated` and `truncated` are handled separately. The bootstrap mask uses `terminated`; a time-limit truncation ends the episode but does not automatically imply a terminal MDP state.
- The CartPole-v1 500-step cap is treated as a successful episode for evaluation.
- Evaluation is deterministic and separate from exploration.
- The config is a sensible baseline, not a claim that these values are globally optimal.
