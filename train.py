import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch import nn

from src.dqn import DQN
from src.replay_buffer import ReplayBuffer
from src.utils import set_seed, linear_epsilon


def evaluate_policy(env_id, model, episodes, seed, device, success_reward):
    env = gym.make(env_id)
    rewards, lengths = [], []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        total, done, length = 0.0, False, 0
        while not done:
            with torch.no_grad():
                x = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                action = int(model(x).argmax(dim=1).item())
            state, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            length += 1
            done = terminated or truncated
        rewards.append(total)
        lengths.append(length)
    env.close()
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=1)) if len(rewards) > 1 else 0.0,
        "success_rate": float(np.mean(np.asarray(rewards) >= success_reward)),
        "mean_length": float(np.mean(lengths)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cartpole.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(args.seed)
    device = torch.device(args.device)
    run_dir = Path("runs") / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**cfg, "seed": args.seed}, indent=2))

    env = gym.make(cfg["env_id"])
    env.action_space.seed(args.seed)
    state, _ = env.reset(seed=args.seed)
    state_dim, action_dim = env.observation_space.shape[0], env.action_space.n

    online = DQN(state_dim, action_dim, cfg["hidden_dim"]).to(device)
    target = DQN(state_dim, action_dim, cfg["hidden_dim"]).to(device)
    target.load_state_dict(online.state_dict())
    target.eval()

    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["learning_rate"])
    loss_fn = nn.MSELoss()
    replay = ReplayBuffer(cfg["replay_capacity"], args.seed)

    train_rows, eval_rows = [], []
    best_eval = -float("inf")
    env_steps, updates = 0, 0
    start_time = time.time()

    for episode in range(1, cfg["total_episodes"] + 1):
        state, _ = env.reset(seed=args.seed + episode)
        episode_reward, episode_length, terminated, truncated = 0.0, 0, False, False

        while not (terminated or truncated):
            epsilon = linear_epsilon(
                env_steps, cfg["epsilon_start"], cfg["epsilon_end"], cfg["epsilon_decay_steps"]
            )
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    x = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(online(x).argmax(dim=1).item())

            next_state, reward, terminated, truncated, _ = env.step(action)
            replay.add(state, action, reward, next_state, terminated)
            state = next_state
            episode_reward += float(reward)
            episode_length += 1
            env_steps += 1

            if len(replay) >= cfg["batch_size"] and env_steps >= cfg["learning_starts"]:
                if env_steps % cfg["train_frequency"] == 0:
                    batch = replay.sample(cfg["batch_size"])
                    states = torch.as_tensor(np.asarray(batch.state), dtype=torch.float32, device=device)
                    actions = torch.as_tensor(batch.action, dtype=torch.long, device=device).unsqueeze(1)
                    rewards = torch.as_tensor(batch.reward, dtype=torch.float32, device=device)
                    next_states = torch.as_tensor(np.asarray(batch.next_state), dtype=torch.float32, device=device)
                    dones = torch.as_tensor(batch.terminated, dtype=torch.float32, device=device)

                    q_values = online(states).gather(1, actions).squeeze(1)
                    with torch.no_grad():
                        next_q = target(next_states).max(dim=1).values
                        targets = rewards + cfg["gamma"] * (1.0 - dones) * next_q

                    loss = loss_fn(q_values, targets)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(online.parameters(), max_norm=10.0)
                    optimizer.step()
                    updates += 1

                    if env_steps % cfg["target_update_interval"] == 0:
                        target.load_state_dict(online.state_dict())

        train_rows.append({
            "episode": episode, "reward": episode_reward, "length": episode_length,
            "epsilon": epsilon, "rolling_reward_100": float(np.mean([r["reward"] for r in train_rows[-99:]] + [episode_reward])),
        })

        if episode % cfg["eval_interval"] == 0 or episode == cfg["total_episodes"]:
            metrics = evaluate_policy(
                cfg["env_id"], online, cfg["eval_episodes"], args.seed + 100000,
                device, cfg["success_reward"]
            )
            eval_rows.append({"episode": episode, **metrics})
            print(f"Episode {episode:4d} | train={episode_reward:6.1f} | "
                  f"eval={metrics['mean_reward']:6.1f} ± {metrics['std_reward']:.1f} | "
                  f"success={metrics['success_rate']:.1%} | epsilon={epsilon:.3f}")
            if metrics["mean_reward"] > best_eval:
                best_eval = metrics["mean_reward"]
                torch.save({
                    "model_state_dict": online.state_dict(),
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "hidden_dim": cfg["hidden_dim"],
                    "config": cfg,
                    "seed": args.seed,
                    "best_eval_mean_reward": best_eval,
                }, run_dir / "best_model.pt")

    env.close()
    for name, rows in [("training.csv", train_rows), ("evaluation.csv", eval_rows)]:
        with (run_dir / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([r["episode"] for r in train_rows], [r["rolling_reward_100"] for r in train_rows],
            label="Training rolling mean (100 episodes)")
    ax.plot([r["episode"] for r in eval_rows], [r["mean_reward"] for r in eval_rows],
            marker="o", label="Greedy evaluation mean")
    ax.set(xlabel="Episode", ylabel="Reward", title=f"DQN CartPole — seed {args.seed}")
    ax.set_ylim(0, cfg["max_episode_steps"] + 10)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=160)
    plt.close(fig)

    elapsed = time.time() - start_time
    summary = {
        "seed": args.seed, "episodes": cfg["total_episodes"], "environment_steps": env_steps,
        "gradient_updates": updates, "wall_clock_seconds": elapsed,
        "best_evaluation_mean_reward": best_eval,
        "last_evaluation": eval_rows[-1],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
