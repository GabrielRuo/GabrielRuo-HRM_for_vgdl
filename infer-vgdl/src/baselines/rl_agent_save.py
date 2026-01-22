import time
import numpy as np
from src.agent.datastore import DataStore
from src.utils import get_repo_path, AVATAR_NAME, pickle_save
import os
import pygame
from mpi4py import MPI
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from collections import deque


def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


@dataclass
class RolloutBuffer:
    """Storage for PPO rollouts"""

    def __init__(self, num_steps: int, num_envs: int, grid_shape: tuple, internal_state_dim: int, device: str):
        self.grid_obs = torch.zeros((num_steps, num_envs) + grid_shape).to(device)
        self.internal_obs = torch.zeros((num_steps, num_envs, internal_state_dim)).to(device) if internal_state_dim > 0 else None
        self.actions = torch.zeros((num_steps, num_envs)).to(device)
        self.logprobs = torch.zeros((num_steps, num_envs)).to(device)
        self.rewards = torch.zeros((num_steps, num_envs)).to(device)
        self.dones = torch.zeros((num_steps, num_envs)).to(device)
        self.wins = torch.zeros((num_steps, num_envs)).to(device)
        self.loss = torch.zeros((num_steps, num_envs)).to(device)
        self.timeouts = torch.zeros((num_steps, num_envs)).to(device)
        self.values = torch.zeros((num_steps, num_envs)).to(device)
        self.advantages = None
        self.returns = None
        self.step_idx = 0

    def store(self, grid_obs, internal_obs, action, logprob, value, reward, done, win, loss, timeout):
        idx = self.step_idx % self.grid_obs.shape[0]
        self.grid_obs[idx] = grid_obs
        if self.internal_obs is not None:
            self.internal_obs[idx] = internal_obs
        self.actions[idx] = action
        self.logprobs[idx] = logprob
        self.values[idx] = value
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.wins[idx] = win
        self.loss[idx] = loss
        self.timeouts[idx] = timeout
        self.step_idx += 1

    def compute_advantages(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """Compute GAE advantages and returns"""
        num_steps = self.grid_obs.shape[0]
        advantages = torch.zeros_like(self.rewards)
        lastgaelam = 0

        # Reverse through timesteps
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                # Only bootstrap if it's a timeout
                nextnonterminal = 1.0 if self.timeouts[t] else 0.0
                nextvalues = last_value * nextnonterminal
            else:
                nextnonterminal = 1.0 - self.dones[t + 1]
                nextvalues = self.values[t + 1]

            # GAE computation
            delta = self.rewards[t] + gamma * nextvalues * nextnonterminal - self.values[t]
            advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam

        self.advantages = advantages
        self.returns = advantages + self.values


class Agent(nn.Module):
    """Neural network for the PPO agent"""

    def __init__(self, grid_size: int, grid_shape: tuple, internal_state_dim: int, num_actions: int):
        super().__init__()

        # CNN architecture based on grid size
        min_dim = min(grid_shape[0], grid_shape[1])  # 11 in your case
        first_kernel = min(min_dim // 5, 7)  # See ~20% of smaller dimension, max 7
        first_stride = 1  # Keep full resolution at first since grid_size = 1
        self.return_rms = RunningMeanStd()

        self.grid_encoder = nn.Sequential(
            layer_init(nn.Conv2d(grid_shape[2], 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            nn.Flatten()
        )
        # self.grid_encoder = nn.Sequential(
        #     layer_init(nn.Conv2d(grid_shape[2], 32, first_kernel, stride=first_stride, padding=first_kernel // 2)),
        #     nn.ReLU(),
        #     layer_init(nn.Conv2d(32, 64, 3, stride=2, padding=1)),
        #     nn.ReLU(),
        #     layer_init(nn.Conv2d(64, 64, 3, stride=2, padding=1)),
        #     nn.ReLU(),
        #     nn.Flatten()
        # )

        # Calculate CNN output size
        with torch.no_grad():
            dummy_grid = torch.zeros(1, grid_shape[2], grid_shape[0], grid_shape[1])
            cnn_out_size = self.grid_encoder(dummy_grid).shape[1]

        self.internal_encoder = nn.Sequential(
            layer_init(nn.Linear(internal_state_dim, 64)),
            nn.Tanh(),
        )

        combined_dim = cnn_out_size + 64

        # Deeper value network
        self.critic = nn.Sequential(
            layer_init(nn.Linear(combined_dim, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 128)),
            nn.ReLU(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )


        self.actor = nn.Sequential(
            layer_init(nn.Linear(combined_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, num_actions), std=0.01),
        )

    def get_value(self, grid, internal_state):
        grid = grid.permute(0, 3, 1, 2)
        grid_features = self.grid_encoder(grid)
        internal_features = self.internal_encoder(internal_state)
        combined = torch.cat([grid_features, internal_features], dim=1)
        return self.critic(combined)  # Remove normalization

    def get_action_and_value(self, grid: torch.Tensor, internal_state: Optional[torch.Tensor],
                             action: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        grid = grid.permute(0, 3, 1, 2)
        grid_features = self.grid_encoder(grid)
        internal_features = self.internal_encoder(internal_state)
        combined = torch.cat([grid_features, internal_features], dim=1)

        logits = self.actor(combined)
        probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        return action, probs.log_prob(action), probs.entropy(), self.critic(combined)


class ExplorationTracker:
    """Tracks agent's exploration patterns"""

    def __init__(self, width: int, height: int):
        self.position_counts = {}
        self.total_positions = width * height
        self.episode_positions = set()
        self.coverage_history = deque(maxlen=100)
        self.revisit_rates = deque(maxlen=100)

    def update(self, pos: tuple):
        self.position_counts[pos] = self.position_counts.get(pos, 0) + 1
        self.episode_positions.add(pos)

    def reset_episode(self) -> dict:
        if not self.position_counts:
            return {}

        coverage = len(self.position_counts) / self.total_positions
        unique_positions_episode = len(self.episode_positions)
        total_visits = sum(self.position_counts.values())
        revisit_rate = (total_visits - len(self.position_counts)) / total_visits

        self.coverage_history.append(coverage)
        self.revisit_rates.append(revisit_rate)
        self.episode_positions = set()

        most_visited = max(self.position_counts.items(), key=lambda x: x[1])

        return {
            "coverage": coverage,
            "unique_positions": unique_positions_episode,
            "revisit_rate": revisit_rate,
            "most_visited": most_visited
        }


class RunningMeanStd:
    def __init__(self, epsilon=1e-4):
        self.mean = 0
        self.std = 1
        self.var = 1
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x)
        batch_var = np.var(x)
        batch_count = len(x)

        delta = batch_mean - self.mean
        self.mean += delta * batch_count / (self.count + batch_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / (self.count + batch_count)
        self.var = M2 / (self.count + batch_count)
        self.std = np.sqrt(self.var)
        self.count += batch_count

class PPOAgent:
    def __init__(self, game, params):
        # MPI setup
        self.game = game
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.verbose = params['verbose'] if self.rank == 0 else False

        # Basic initialization
        self.params = params
        self.i_steps = 0
        self.datastore = self.setup_data_store()
        self.time_tracker = params['time_tracker']
        self.data_path = params['exp_path'] + 'dumps/'
        self.device = "cuda"

        # Environment setup
        formats = self.params['true_game_info']['formats']
        self.max_width = np.max([f[0] for f in formats])
        self.max_height = np.max([f[1] for f in formats])
        self.explorer = ExplorationTracker(self.max_width, self.max_height)
        self.grid_size = self._compute_grid_size()
        self.objs = list(self.game.rules.obj.keys())
        self.history = []

        # Get observation space
        obs = self.format_obs(self.game.reset(lvl=0)['state'])
        self.grid_shape = obs['grid'].shape
        self.internal_state_dim = obs['internal_state'].size

        # PPO hyperparameters
        self.num_steps = 128
        self.num_envs = 1
        self.batch_size = self.num_steps * self.num_envs
        self.minibatch_size = self.batch_size // 4
        self.update_epochs = 8
        self.clip_coef = 0.1
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        self.gamma = 0.99
        self.gae_lambda = 0.95
        # Add return normalization
        self.comm_engine = None

        # Add exploration tracking
        self.visited_positions = set()

        # Initialize neural network and optimizer
        self.agent = Agent(self.grid_size, self.grid_shape, self.internal_state_dim, 4).to(self.device)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=2.5e-4, eps=1e-5)

        # Initialize storage
        self.rollout = RolloutBuffer(self.num_steps, self.num_envs, self.grid_shape, self.internal_state_dim, self.device)

        # Initialize tracking
        self.episode_rewards = deque(maxlen=100)
        self.true_episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        self.value_losses = deque(maxlen=100)
        self.policy_losses = deque(maxlen=100)
        self.entropy_losses = deque(maxlen=100)
        self.approx_kls = deque(maxlen=100)

        # Learning rate schedule
        self.initial_lr = 3e-4
        self.final_lr = 1e-4
        self.total_timesteps = 1_000_000

        self.reset(0)

    def _compute_grid_size(self) -> int:
        min_speed = 1
        for obj in self.game.rules.obj.dict.values():
            speed = obj.params.get('speed')
            if speed and speed < min_speed:
                min_speed = speed
        return int(1 / min_speed)

    def setup_data_store(self):
        return DataStore(self.params) if self.rank == 0 else None

    def format_obs(self, state) -> dict:
        grid = np.zeros((self.max_width * self.grid_size, self.max_height * self.grid_size, len(self.objs)))
        agent_pos = None
        agent_pos_normalized = None
        resource = np.array([])

        for col in state:
            for cell in col:
                for obj in cell:
                    i_obj = self.objs.index(obj['name'])
                    x, y = obj['pos']
                    x_grid = int(x * self.grid_size)
                    y_grid = int(y * self.grid_size)
                    grid[x_grid:x_grid + self.grid_size, y_grid:y_grid + self.grid_size, i_obj] += 1

                    if obj['name'] == 'avatar':
                        agent_pos = obj['pos']
                        agent_pos_normalized = np.array(obj['pos']) / np.array([self.max_width, self.max_height])
                        resources = obj.get('resources', {})
                        if resources:
                            resource = np.array(list(resources.values()))

        if agent_pos:
            self.explorer.update(agent_pos)

        normalized_step = np.array([self.i_steps / 1000.0])
        internal_state = np.concatenate([resource, agent_pos_normalized]) # normalized_step

        return {'grid': grid, 'internal_state': internal_state}

    def compute_shaped_reward(self, transition: dict) -> Tuple[float, float]:
        true_reward = float(transition['reward'])
        shaped_reward = true_reward

        # # Find agent and collectibles positions
        # agent_pos = None
        # collectible_positions = []
        #
        # for col in transition['state']:
        #     for cell in col:
        #         for obj in cell:
        #             if obj['name'] == 'avatar':
        #                 agent_pos = np.array(obj['pos'])
        #             elif obj['name'] == 'quiet':  # collectible
        #                 collectible_positions.append(np.array(obj['pos']))
        #
        # if agent_pos is not None and collectible_positions:
        #     # Calculate distance to nearest collectible
        #     distances = [np.linalg.norm(agent_pos - pos) for pos in collectible_positions]
        #     closest_dist = min(distances)
        #
        #     # Stronger distance-based shaping
        #     shaped_reward += 0.2 * (1 / (1 + closest_dist))  # Increased from 0.05

        # Add exploration bonus for visiting new positions
        # pos_tuple = tuple(agent_pos)
        # if pos_tuple not in self.visited_positions:
        #     shaped_reward += 0.1  # Exploration bonus
        #     self.visited_positions.add(pos_tuple)

        # Terminal rewards remain the same
        if transition['won']:
            print('\nWOOON\n')
            shaped_reward += 10
            true_reward += 10
        elif transition['lose']:
            print('LOST')
            shaped_reward -= 10
            true_reward -= 10

        return shaped_reward, true_reward

    def act(self, step_info: dict, transition: dict, end_episode: bool = False) -> Optional[int]:
        if self.rank != 0:
            return None

        self.i_steps += 1
        shaped_reward, true_reward = self.compute_shaped_reward(transition)
        if true_reward > 0:
            stop = 1

        # Get observations
        formatted_obs = self.format_obs(transition['state'])
        grid = torch.FloatTensor(formatted_obs['grid']).unsqueeze(0).to(self.device)
        internal = torch.FloatTensor(formatted_obs['internal_state']).unsqueeze(0).to(self.device)

        # Get action and value
        with torch.no_grad():
            action, logprob, _, value = self.agent.get_action_and_value(grid, internal)

        # Store transition in buffer
        is_timeout = transition['done'] and not transition['won']
        self.rollout.store(grid, internal, action, logprob, value.flatten(), shaped_reward, transition['done'], transition['won'], transition['lose'], is_timeout)

        # Update episode stats
        self.current_episode_reward += true_reward
        self.current_episode_length += 1

        if transition['done']:
            # Log episode stats
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)

            # Log exploration stats
            stats = self.explorer.reset_episode()
            if stats:
                print("\nExploration stats:")
                print(f"Coverage: {stats['coverage']:.2%}")
                print(f"Unique positions: {stats['unique_positions']}")
                print(f"Revisit rate: {stats['revisit_rate']:.2%}")
                print(f"Most visited: {stats['most_visited']}")

            # Log performance stats
            print(f"\nEpisode {len(self.episode_rewards)} stats:")
            print(f"True reward: {self.current_episode_reward:.2f}")
            print(f"Average reward (last 100): {np.mean(self.episode_rewards):.2f}")
            print(f"Average length (last 100): {np.mean(self.episode_lengths):.2f}")

            if self.value_losses:
                print(f"Average value loss: {np.mean(self.value_losses):.4f}")
                print(f"Average policy loss: {np.mean(self.policy_losses):.4f}")
                print(f"Average KL divergence: {np.mean(self.approx_kls):.4f}")

            # Reset episode trackers
            self.current_episode_reward = 0
            self.current_episode_length = 0

            # Update policy if we have enough steps
            if self.rollout.step_idx >= self.num_steps:
                self._update_policy()

            return None

        # If we've collected enough steps, update policy
        if self.rollout.step_idx >= self.num_steps:
            self._update_policy()

        return action.item()

    def _update_learning_rate(self):
        # Linear LR decay
        progress = min(self.i_steps / self.total_timesteps, 1.0)
        lr = self.initial_lr + (self.final_lr - self.initial_lr) * progress
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def _update_policy(self):
        """Update policy using PPO"""
        if self.rank != 0:
            return
        self._update_learning_rate()

        # Compute next value carefully for bootstrapping
        with torch.no_grad():
            last_idx = (self.rollout.step_idx - 1) % self.num_steps
            is_timeout = self.rollout.dones[last_idx].item() and not self.rollout.wins[last_idx] and not self.rollout.loss[last_idx]  # Need to pass timeout info


            if is_timeout:
                # For timeouts, bootstrap from next state instead of zero
                next_value = self.agent.get_value(
                    self.rollout.grid_obs[last_idx],
                    self.rollout.internal_obs[last_idx]
                ).reshape(1, -1)
            else:
                next_value = torch.zeros((1, 1), device=self.device)


        # Compute advantages with careful bootstrapping
        self.rollout.compute_advantages(next_value, self.gamma, self.gae_lambda)

        # Flatten rollout data
        b_grid = self.rollout.grid_obs.reshape((-1,) + self.grid_shape)
        b_internal = self.rollout.internal_obs.reshape(-1, self.internal_state_dim)
        b_logprobs = self.rollout.logprobs.reshape(-1)
        b_actions = self.rollout.actions.reshape(-1)
        b_advantages = self.rollout.advantages.reshape(-1)
        b_returns = self.rollout.returns.reshape(-1)
        b_values = self.rollout.values.reshape(-1)

        # After calculating returns
        self.agent.return_rms.update(self.rollout.returns.cpu().numpy().flatten())


        # Track update metrics
        batch_metrics = {
            'value_loss': [],
            'policy_loss': [],
            'entropy_loss': [],
            'approx_kl': [],
            'clip_frac': []
        }

        # Training loop
        b_inds = np.arange(self.batch_size)
        for epoch in range(self.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = self.agent.get_action_and_value(
                    b_grid[mb_inds],
                    b_internal[mb_inds],
                    b_actions[mb_inds]
                )

                # Policy loss
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    batch_metrics['approx_kl'].append(approx_kl.item())
                    clip_frac = ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                    batch_metrics['clip_frac'].append(clip_frac)

                # Normalize advantages
                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8) * 20.0

                # PPO policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                batch_metrics['policy_loss'].append(pg_loss.item())

                # Value loss
                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -self.clip_coef,
                    self.clip_coef,
                    )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                batch_metrics['value_loss'].append(v_loss.item())

                entropy_loss = entropy.mean()
                batch_metrics['entropy_loss'].append(entropy_loss.item())

                # Total loss
                loss = pg_loss - self.ent_coef * entropy_loss + v_loss * self.vf_coef

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                self.optimizer.step()

        # Store metrics
        self.value_losses.append(np.mean(batch_metrics['value_loss']))
        self.policy_losses.append(np.mean(batch_metrics['policy_loss']))
        self.entropy_losses.append(np.mean(batch_metrics['entropy_loss']))
        self.approx_kls.append(np.mean(batch_metrics['approx_kl']))

        # Reset rollout buffer
        self.rollout.step_idx = 0

        # Log update stats
        print(f"\nPolicy update stats:")
        print(f"Value loss: {self.value_losses[-1]:.4f}")
        print(f"Policy loss: {self.policy_losses[-1]:.4f}")
        print(f"Entropy loss: {self.entropy_losses[-1]:.4f}")
        print(f"KL divergence: {self.approx_kls[-1]:.4f}")
        print(f"Clip fraction: {np.mean(batch_metrics['clip_frac']):.4f}")

    def reset(self, lvl):
        """Reset environment and agent state"""
        self.lvl = lvl
        self.i_steps = 0
        self.current_episode_reward = 0
        self.current_episode_length = 0

    def store(self, sensorimotor_data=None, linguistic_data=None):
        """Store data in datastore"""
        if self.rank == 0:
            self.time_tracker.tic('main_store_data')
            self.datastore.load(linguistic_data=linguistic_data, sensorimotor_data=sensorimotor_data)
            self.time_tracker.toc('main_store_data')

    def think(self, step_info):
        """Think about current state (placeholder)"""
        pass

    def dump_data(self, life_step_tracker):
        """Dump agent data"""
        if self.rank == 0:
            self.datastore.dump_data(life_step_tracker)
            name = f'thinking_output_generation_{life_step_tracker["gen"]}_life_{life_step_tracker["life"]}_lvl_solved_{life_step_tracker["n_levels_solved"]}.pkl'
            pickle_save(self.history, self.data_path + name)