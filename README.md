# Soft Actor Critic

Soft Actor-Critic PyTorch implementation by Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine.

<div align="center">
    <img src="./figures/algorithm.png" />
</div>

## Usage

```py
from softac import SoftActorCritic

agent = SoftActorCritic(
    timesteps = 5_000_000,
    num_environments = 2048,
    buffer_size = 1_000_000,
    gamma = 0.99,
    tau = 0.005,
    batch_size = 2048,
    learning_starts = 10_000,
    actor_lr = 3e-4,
    critic_lr = 1e-3,
    actor_frequency = 2,
    target_network_frequency = 1,
    alpha = 0.2,
    train_alpha = True,
    num_critics = 2,
    critic_activation = torch.nn.GELU,
    actor_activation = torch.nn.GELU,
    critic_hidden_dimension = 256,
    actor_hidden_dimension = 256,
    std_min = -5,
    std_max = 2,
)
```

### Installation

Use PyPi:

```bash
pip install softac
```

## Abstract

Model-free deep reinforcement learning (RL) algorithms have been demonstrated on a range of challenging decision making and control tasks.  However, these methods typically suffer from two major challenges: very high sample complexity and brittle convergence properties, which necessitate meticulous hyperparameter tuning. Both of these challenges severely limit the applicability of such methods to complex, real-world domains.

In this paper, we propose soft actor-critic, an off-policy actor-critic deep RL algorithm based on the maximum entropy reinforcement learning framework. In this framework, the actor aims to maximize expected reward while also maximizing entropy. That is, to succeed at the task while acting as randomly as possible. Prior deep RL methods based on this framework have been formulated as Q-learning methods.

By combining off-policy updates with a stable stochastic actor-critic formulation, our method achieves state-of-the-art performance on a range of continuous control benchmark tasks, outperforming prior on-policy and off-policy methods. Furthermore, we demonstrate that, in contrast to other off-policy algorithms, our approach is very stable, achieving very similar performance across different random seeds.

## Reference

```bibtex
@misc{1801.01290,
    Title = {Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor},
    Author = {Tuomas Haarnoja and Aurick Zhou and Pieter Abbeel and Sergey Levine},
    Year = {2018},
    Eprint = {arXiv:1801.01290},
}
```