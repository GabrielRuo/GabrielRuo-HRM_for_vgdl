import numpy as np
from src.agent.datastore import DataStore
from src.utils import pickle_save
from mpi4py import MPI
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from typing import Tuple, Optional
from dataclasses import dataclass
from collections import deque

def layer_init(layer: nn.Module, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


@dataclass
class RolloutBuffer:
    def __init__(self, num_steps: int, num_envs: int, grid_shape: tuple, internal_state_dim: int, device: str):
        self.grid_obs = torch.zeros((num_steps, num_envs) + grid_shape).to(device)
        self.internal_obs = torch.zeros((num_steps, num_envs, internal_state_dim)).to(device) if internal_state_dim > 0 else None
        self.actions = torch.zeros((num_steps, num_envs)).to(device)
        self.logprobs = torch.zeros((num_steps, num_envs)).to(device)
        self.rewards = torch.zeros((num_steps, num_envs)).to(device)
        self.dones = torch.zeros((num_steps, num_envs)).to(device)
        self.wins = torch.zeros((num_steps, num_envs)).to(device)
        self.losses = torch.zeros((num_steps, num_envs)).to(device)
        self.timeouts = torch.zeros((num_steps, num_envs)).to(device)
        self.values = torch.zeros((num_steps, num_envs)).to(device)
        self.advantages = None
        self.returns = None
        self.step_idx = 0

    def store(self, grid_obs, internal_obs, action, logprob, value, reward, done, won, lost):
        idx = self.step_idx % self.grid_obs.shape[0]
        self.grid_obs[idx] = grid_obs
        if self.internal_obs is not None:
            self.internal_obs[idx] = internal_obs
        self.actions[idx] = action
        self.logprobs[idx] = logprob
        self.values[idx] = value
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.wins[idx] = won
        self.losses[idx] = lost
        self.timeouts[idx] = done and not (won or lost)
        self.step_idx += 1

    def compute_returns_and_advantages(self, last_value: torch.Tensor, gamma: float, gae_lambda: float):
        """Compute returns and advantages with proper terminal state handling"""
        num_steps = self.grid_obs.shape[0]
        advantages = torch.zeros_like(self.rewards)
        lastgaelam = 0

        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                # Only bootstrap for timeouts
                nextnonterminal = 1.0 if self.timeouts[t] else 0.0
                nextvalues = last_value * nextnonterminal
            else:
                # Normal episodes continue unless we hit a terminal state
                nextnonterminal = 1.0 - ((self.wins[t + 1] > 0) | (self.losses[t + 1] > 0)).float()
                nextvalues = self.values[t + 1]

            delta = self.rewards[t] + gamma * nextvalues * nextnonterminal - self.values[t]
            advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam

        self.returns = advantages + self.values
        self.advantages = advantages


class Agent(nn.Module):
    def __init__(self, grid_size, grid_shape: tuple, internal_state_dim: int, num_actions: int):
        super().__init__()

        self.grid_encoder = nn.Sequential(
            layer_init(nn.Conv2d(grid_shape[2], 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            nn.Flatten()
        )

        # Simple CNN for grid encoding
        self.grid_encoder = nn.Sequential(
            layer_init(nn.Conv2d(grid_shape[2], 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 32, 3, stride=1, padding=1)),
            nn.ReLU(),
            nn.Flatten()
        )

        # Calculate CNN output size
        with torch.no_grad():
            dummy_grid = torch.zeros(1, grid_shape[2], grid_shape[0], grid_shape[1])
            cnn_out_size = self.grid_encoder(dummy_grid).shape[1]

        # Internal state processing
        self.internal_encoder = nn.Sequential(
            layer_init(nn.Linear(internal_state_dim, 64)),
            nn.Tanh(),
        )

        combined_dim = cnn_out_size + 64

        # Value network
        self.critic = nn.Sequential(
            layer_init(nn.Linear(combined_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

        # Policy network
        self.actor = nn.Sequential(
            layer_init(nn.Linear(combined_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, num_actions), std=0.01),
        )

    def get_action_and_value(self, grid: torch.Tensor, internal_state: torch.Tensor,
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


class PPOAgent:
    def __init__(self, game, params):
        # MPI setup
        self.game = game
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.verbose = params['verbose'] if self.rank == 0 else False

        # Basic initialization
        self.params = params
        self.datastore = self.setup_data_store()
        self.time_tracker = params['time_tracker']
        self.data_path = params['exp_path'] + 'dumps/'
        self.device = "cuda"

        # Core hyperparameters
        self.num_steps = 128
        self.num_envs = 1
        self.num_epochs = 4
        self.batch_size = self.num_steps * self.num_envs
        self.minibatch_size = 32
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.clip_coef = 0.2
        self.ent_coef = 0.01
        self.vf_coef = 0.5
        self.max_grad_norm = 0.5
        self.num_actions = 4
        self.comm_engine = None

        # Environment setup
        formats = self.params['true_game_info']['formats']
        self.max_width = np.max([f[0] for f in formats])
        self.max_height = np.max([f[1] for f in formats])
        self.grid_size = self._compute_grid_size()
        self.objs = list(self.game.rules.obj.keys())
        self.history = []

        # Get observation space
        self.i_steps = 0
        obs = self.format_obs(self.game.reset(lvl=0)['state'])
        self.grid_shape = obs['grid'].shape
        self.internal_state_dim = obs['internal_state'].size

        # Initialize neural network and optimizer
        # Initialize neural network and optimizer
        self.agent = Agent(self.grid_size, self.grid_shape, self.internal_state_dim, self.num_actions).to(self.device)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=2.5e-4, eps=1e-5)


        # Initialize storage
        self.rollout = RolloutBuffer(self.num_steps, self.num_envs, self.grid_shape, self.internal_state_dim, self.device)

        # Training metrics
        self.episode_rewards = deque(maxlen=100)
        self.episode_lengths = deque(maxlen=100)
        self.reset(0)

    def reset(self, lvl):
        """Reset environment and agent state"""
        self.lvl = lvl
        self.i_steps = 0
        self.current_episode_reward = 0
        self.current_episode_length = 0

    def format_obs(self, state) -> dict:
        grid = np.zeros((self.max_width * self.grid_size, self.max_height * self.grid_size, len(self.objs)))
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
                        agent_pos_normalized = np.array(obj['pos']) / np.array([self.max_width, self.max_height])
                        resources = obj.get('resources', {})
                        if resources:
                            resource = np.array(list(resources.values()))

        normalized_step = np.array([self.i_steps / 1000.0])
        internal_state = np.concatenate([resource, agent_pos_normalized]) # normalized_step

        return {'grid': grid, 'internal_state': internal_state}


    def _compute_grid_size(self) -> int:
        min_speed = 1
        for obj in self.game.rules.obj.dict.values():
            speed = obj.params.get('speed')
            if speed and speed < min_speed:
                min_speed = speed
        return int(1 / min_speed)

    def act(self, step_info: dict, transition: dict, end_episode: bool = False) -> Optional[int]:
        if self.rank != 0:
            return None

        self.i_steps += 1
        reward = float(transition['reward'])

        # Handle terminal rewards
        if transition['won']:
            reward += 10
        elif transition['lose']:
            reward -= 10

        # Update last transition's reward and terminal info in rollout
        if transition['done'] and self.rollout.step_idx > 0:
            idx = (self.rollout.step_idx - 1) % self.num_steps
            self.rollout.rewards[idx] = reward
            self.rollout.dones[idx] = True
            self.rollout.wins[idx] = transition['won']
            self.rollout.losses[idx] = transition['lose']

            # Update episode stats
            self.current_episode_reward += reward
            self.current_episode_length += 1

            # Log episode stats
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)

            # Log performance stats
            print(f"\nEpisode {len(self.episode_rewards)} stats:")
            print(f"True reward: {self.current_episode_reward:.2f}")
            print(f"Average reward (last 100): {np.mean(list(self.episode_rewards)):.2f}")
            print(f"Average length (last 100): {np.mean(list(self.episode_lengths)):.2f}")

            # Reset episode trackers
            self.current_episode_reward = 0
            self.current_episode_length = 0

            # Update policy if we have enough steps
            if self.rollout.step_idx >= self.num_steps:
                self._update_policy()

            return None

        # For non-terminal states, process normally
        formatted_obs = self.format_obs(transition['state'])
        grid = torch.FloatTensor(formatted_obs['grid']).unsqueeze(0).to(self.device)
        internal = torch.FloatTensor(formatted_obs['internal_state']).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action, logprob, _, value = self.agent.get_action_and_value(grid, internal)

        # Store transition for non-terminal states
        self.rollout.store(grid, internal, action, logprob, value.flatten(), reward, False, False, False)

        # Update episode stats
        self.current_episode_reward += reward
        self.current_episode_length += 1

        # Update policy if we have enough steps
        if self.rollout.step_idx >= self.num_steps:
            self._update_policy()

        return action.item()

    def _update_policy(self):
        # Compute last value for bootstrapping
        with torch.no_grad():
            last_idx = (self.rollout.step_idx - 1) % self.num_steps
            last_value = self.agent.get_action_and_value(
                self.rollout.grid_obs[last_idx],
                self.rollout.internal_obs[last_idx]
            )[3]

        # Compute returns and advantages
        self.rollout.compute_returns_and_advantages(last_value, self.gamma, self.gae_lambda)

        # Flatten rollout data
        b_grid = self.rollout.grid_obs.reshape((-1,) + self.rollout.grid_obs.shape[2:])
        b_internal = self.rollout.internal_obs.reshape(-1, self.rollout.internal_obs.shape[-1])
        b_logprobs = self.rollout.logprobs.reshape(-1)
        b_actions = self.rollout.actions.reshape(-1)
        b_advantages = self.rollout.advantages.reshape(-1)
        b_returns = self.rollout.returns.reshape(-1)
        b_values = self.rollout.values.reshape(-1)

        # Training loop
        for epoch in range(self.num_epochs):
            # Generate random indices for minibatches
            indices = torch.randperm(self.batch_size)

            for start in range(0, self.batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_inds = indices[start:end]

                # Get minibatch data
                _, newlogprob, entropy, newvalue = self.agent.get_action_and_value(
                    b_grid[mb_inds], b_internal[mb_inds], b_actions[mb_inds]
                )

                # Calculate policy loss
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                # Normalize advantages
                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_coef, 1 + self.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                v_loss = 0.5 * (newvalue.squeeze() - b_returns[mb_inds]).pow(2).mean()

                # Entropy loss
                entropy_loss = entropy.mean()

                # Total loss
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy_loss

                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                self.optimizer.step()

        # Reset buffer
        self.rollout.step_idx = 0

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

    def setup_data_store(self):
        return DataStore(self.params) if self.rank == 0 else None
