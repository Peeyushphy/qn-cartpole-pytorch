import argparse
import json
import numpy as np
import gymnasium as gym
import torch

from src.dqn import DQN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = DQN(ckpt["state_dim"], ckpt["action_dim"], ckpt["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    env = gym.make(ckpt["config"]["env_id"])
    rewards, lengths = [], []
    for i in range(args.episodes):
        state, _ = env.reset(seed=args.seed + i)
        total, length, done = 0.0, 0, False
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

    result = {
        "episodes": args.episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards, ddof=1)) if args.episodes > 1 else 0.0,
        "median_reward": float(np.median(rewards)),
        "best_reward": float(np.max(rewards)),
        "success_rate": float(np.mean(np.asarray(rewards) >= ckpt["config"]["success_reward"])),
        "mean_episode_length": float(np.mean(lengths)),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
