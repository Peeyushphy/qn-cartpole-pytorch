import torch
from src.dqn import DQN
from src.replay_buffer import ReplayBuffer


def test_dqn_output_shape():
    model = DQN(state_dim=4, action_dim=2, hidden_dim=128)
    output = model(torch.randn(16, 4))
    assert output.shape == (16, 2)
    assert torch.isfinite(output).all()


def test_replay_buffer_sample():
    buffer = ReplayBuffer(capacity=10, seed=7)
    for i in range(8):
        buffer.add([i, 0, 0, 0], i % 2, 1.0, [i + 1, 0, 0, 0], False)
    batch = buffer.sample(4)
    assert len(batch.state) == 4
    assert len(buffer) == 8
