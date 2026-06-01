from pathlib import Path
import os
import time
import json
import copy
import random
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from gymnasium import Env
from gymnasium.spaces import Discrete, Box
from scipy.interpolate import interp1d


# ============================================================
# Reproducibility and device
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Configuration
# ============================================================

ACTION_INTERVAL = 12
NUM_ACTIONS = 5
NUM_OBJECTIVES = 2  # [hydrologic/task, community trust]

NUM_EPISODES = 10000
MAX_STEPS_PER_EPISODE = 432

GAMMA = 0.85
LR = 0.002
BATCH_SIZE = 128
TARGET_UPDATE_FREQ = 100
REPLAY_CAPACITY = 70000

TRUST_COEF = 4000.0


ROOT = Path(__file__).resolve().parent.parent

SURROGATE_MODEL_PATH = ROOT/"models/trust_surrogate.pkl"
DAMAGE_MODEL_PATH = ROOT/"models/damage_transformer.pth"

INFLOW_FILE = ROOT/"data/inflow.csv"

SCALER_X_DAMAGE_PATH = ROOT/"scalers/scaler_X.pkl"
SCALER_Y_DAMAGE_PATH = ROOT/"scalers/scaler_Y.pkl"
SCALER_X_Q_PATH = ROOT/"scalers/scaler_X_release_storage_hours.pkl"


# ============================================================
# Scalers
# ============================================================

class TorchMinMaxScaler(nn.Module):
    def __init__(self, data_min, data_max):
        super().__init__()
        self.register_buffer("data_min", torch.tensor(data_min, dtype=torch.float32))
        self.register_buffer("data_max", torch.tensor(data_max, dtype=torch.float32))
        self.eps = 1e-8

    def forward(self, x):
        return (x - self.data_min) / (self.data_max - self.data_min + self.eps)

    def inverse(self, x):
        return x * (self.data_max - self.data_min + self.eps) + self.data_min


def load_torch_scaler(path):
    scaler = joblib.load(path)
    return TorchMinMaxScaler(scaler.data_min_, scaler.data_max_).to(device)


torch_scaler_X_damage = load_torch_scaler(SCALER_X_DAMAGE_PATH)
torch_scaler_y_damage = load_torch_scaler(SCALER_Y_DAMAGE_PATH)
torch_scaler_X_q = load_torch_scaler(SCALER_X_Q_PATH)


# ============================================================
# Damage prediction Transformer
# ============================================================

class PositionalEncoding(nn.Module):
    def __init__(self, seq_len, embedding_dim):
        super().__init__()
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2)
            * -(torch.log(torch.tensor(10000.0)) / embedding_dim)
        )
        pe = torch.zeros(seq_len, embedding_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class DamageTransformer(nn.Module):
    def __init__(
        self,
        input_dim,
        seq_len,
        embedding_dim=16,
        num_heads=4,
        ff_hidden_dim=32,
        num_layers=2,
    ):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embedding_dim)
        self.positional_encoding = PositionalEncoding(seq_len, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_hidden_dim,
            batch_first=True,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        return self.fc(x)


# ============================================================
# Trust surrogate utilities
# ============================================================

trust_surrogate_model = joblib.load(SURROGATE_MODEL_PATH)


def compute_episode_metrics(
    damage_series,
    dt_hours=1.0,
    damage_threshold=400.0,
    escalation_delta_threshold=5.0,
    escalation_window=3,
):
    d = np.asarray(damage_series, dtype=float)

    if d.size == 0:
        return {
            "max_damage_M$": 0.0,
            "duration_damage_ge_400_M$": 0.0,
            "time_integrated_M$hr": 0.0,
            "time_to_peak_hr": 0.0,
            "delay_escalation_hr": 0.0,
        }

    max_damage = float(d.max())
    duration_ge_400 = float(np.sum(d >= damage_threshold) * dt_hours)

    peak_idx = int(np.argmax(d))
    time_integrated = float(np.sum(d[:peak_idx + 1]) * dt_hours)
    time_to_peak = float(peak_idx * dt_hours)

    deltas = np.diff(d)
    if deltas.size == 0:
        delay_escalation = 0.0
    else:
        window = max(1, int(escalation_window))
        moving_avg = np.convolve(deltas, np.ones(window) / window, mode="same")
        idx = np.where(moving_avg >= escalation_delta_threshold)[0]
        delay_escalation = (
            float((idx[0] + 1) * dt_hours)
            if idx.size > 0
            else float((d.size - 1) * dt_hours)
        )

    return {
        "max_damage_M$": max_damage,
        "duration_damage_ge_400_M$": duration_ge_400,
        "time_integrated_M$hr": time_integrated,
        "time_to_peak_hr": time_to_peak,
        "delay_escalation_hr": delay_escalation,
    }


def predict_trust_score(metrics, model):
    X = pd.DataFrame([{
        "max_damage_M$": float(metrics["max_damage_M$"]),
        "duration_damage_ge_400_M$": float(metrics["duration_damage_ge_400_M$"]),
        "time_integrated_M$hr": float(metrics["time_integrated_M$hr"]),
        "time_to_peak_hr": float(metrics["time_to_peak_hr"]),
        "delay_escalation_hr": float(metrics["delay_escalation_hr"]),
    }])
    return float(model.predict(X)[0])


# ============================================================
# Reservoir environment
# ============================================================

class ReservoirEnv(Env):
    def __init__(
        self,
        damage_prediction_transformer,
        inflow_file,
        history_length_damage=12,
        history_length_q=12,
        action_interval=ACTION_INTERVAL,
    ):
        super().__init__()

        self.device = device
        self.damage_model = damage_prediction_transformer.to(self.device)
        self.damage_model.eval()

        self.history_length_damage = history_length_damage
        self.history_length_q = history_length_q
        self.action_interval = action_interval

        self.state_history_q = deque(maxlen=history_length_q)
        self.state_history_damage = deque(maxlen=history_length_damage)

        self.max_release = 1118.6
        self.min_release = 0.0
        self.max_storage = 725224.2519
        self.min_storage = 36601.0
        self.max_gate_opening = 7.0
        self.min_gate_opening = 0.0

        inflow_data = pd.read_csv(inflow_file)
        self.inflow_series = inflow_data["inflow"].values.astype(float)

        self.action_space = Discrete(NUM_ACTIONS)
        self.gate_opening_values = np.linspace(
            self.min_gate_opening,
            self.max_gate_opening,
            NUM_ACTIONS,
        )

        self.observation_space = Box(
            low=np.array([self.min_release, self.min_storage, 0.0], dtype=np.float32),
            high=np.array([self.max_release, self.max_storage, len(self.inflow_series)], dtype=np.float32),
            dtype=np.float32,
        )

        self.storage_values = [
            0, 12334.8, 24669.6, 49339.2, 86343.6,
            147984, 221964, 327867, 456387.6, 616740, 801762
        ]
        self.elevation_values = [
            202.69, 205.74, 207.26, 208.79, 210.31,
            211.83, 213.36, 214.88, 216.41, 218.10, 219.46
        ]
        self.storage_to_elevation = interp1d(
            self.storage_values,
            self.elevation_values,
            fill_value="extrapolate",
        )

        self.pool_elevation = np.array([217, 217.26, 217.38, 217.50, 217.65, 217.93, 218.24, 218.54, 218.85])
        self.spillway_discharge = np.array([0, 29.31, 56.63, 94, 169.90, 240.69, 368.12, 523.86, 693.76])
        self.spillway_curve = interp1d(
            self.pool_elevation,
            self.spillway_discharge,
            fill_value="extrapolate",
            bounds_error=False,
        )

        self.time_step_seconds = 3600.0
        self.conversion_factor = 1000.0

        self.reset()

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)

        self.current_step = 0
        self.previous_interval_damage = 0.0

        self.episode_damage = []
        self.episode_storage = []
        self.episode_gate_opening = []
        self.episode_release = []
        self.episode_reward = []

        self.gate_opening = 6.0
        self.previous_gate_opening = self.gate_opening
        self.reservoir_storage = 0.66 * self.max_storage

        self.H_t = float(self.storage_to_elevation(self.reservoir_storage))
        self.release = self._compute_release(self.H_t, self.gate_opening)

        state_q = [self.release, self.reservoir_storage, self.current_step]
        state_damage = [self.release, self.reservoir_storage, self.gate_opening]

        self.state_history_q.clear()
        self.state_history_damage.clear()

        self.state_history_q.extend([state_q] * self.history_length_q)
        self.state_history_damage.extend([state_damage] * self.history_length_damage)

        self.episode_storage.append(self.reservoir_storage)
        self.episode_gate_opening.append(self.gate_opening)
        self.episode_release.append(self.release)

        return np.array(self.state_history_q, dtype=np.float32), {}

    def _compute_release(self, elevation, gate_opening):
        delta_H = max(elevation - 199.1, 0.0)
        gate_release = 0.68 * 7.0 * gate_opening * np.sqrt(2 * 9.81 * delta_H)
        spillway_release = float(self.spillway_curve(elevation)) if elevation > 217.0 else 0.0
        return float(gate_release + spillway_release)

    def step(self, action):
        done = False
        action = int(np.clip(int(action), 0, self.action_space.n - 1))
        interval_damage_predictions = []

        for sub_step in range(self.action_interval):
            if sub_step == 0:
                self.gate_opening = float(self.gate_opening_values[action])

            if self.current_step >= len(self.inflow_series) - 1:
                done = True
                break

            inflow = float(self.inflow_series[self.current_step])

            self.reservoir_storage += (
                inflow * self.time_step_seconds / self.conversion_factor
                - self.release * self.time_step_seconds / self.conversion_factor
            )

            self.H_t = float(self.storage_to_elevation(self.reservoir_storage))
            self.release = self._compute_release(self.H_t, self.gate_opening)

            self.state_history_q.append([
                self.release,
                self.reservoir_storage,
                self.current_step,
            ])
            self.state_history_damage.append([
                self.release,
                self.reservoir_storage,
                self.gate_opening,
            ])

            self.episode_storage.append(self.reservoir_storage)
            self.episode_gate_opening.append(self.gate_opening)
            self.episode_release.append(self.release)

            damage_input = torch.tensor(
                np.array(self.state_history_damage, dtype=np.float32),
                device=self.device,
            ).unsqueeze(0)

            damage_input_scaled = torch_scaler_X_damage(damage_input)

            with torch.no_grad():
                damage_scaled = self.damage_model(damage_input_scaled)

            damage = torch_scaler_y_damage.inverse(damage_scaled).squeeze().item()
            damage_million = float(damage / 1e6)

            interval_damage_predictions.append(damage_million)
            self.episode_damage.append(damage_million)

            self.current_step += 1

            if self.current_step >= len(self.inflow_series) - 1:
                done = True
                break

        interval_damage = max(interval_damage_predictions) if interval_damage_predictions else 0.0

        damage_penalty = -5e-4 * interval_damage ** 2

        delta_damage = interval_damage - self.previous_interval_damage
        damage_slope_penalty = -delta_damage if delta_damage > 0 else 0.0
        self.previous_interval_damage = interval_damage

        gate_movement_penalty = -15.0 * abs(self.gate_opening - self.previous_gate_opening)
        self.previous_gate_opening = self.gate_opening

        elevation_reward = 100.0 if 210.0 <= self.H_t <= 217.0 else 0.0

        inflow_threshold = float(np.percentile(self.inflow_series, 75))
        early_release_reward = 0.0
        if inflow > inflow_threshold and self.gate_opening > 0:
            early_release_reward = 0.4 * (inflow - inflow_threshold)

        reward_task = float(
            damage_penalty
            + damage_slope_penalty
            + gate_movement_penalty
            + elevation_reward
            + early_release_reward
        )

        self.episode_reward.append(reward_task)

        obs = np.array(self.state_history_q, dtype=np.float32)
        info = {"action_taken": action}

        return obs, reward_task, done, False, info


# ============================================================
# Preference-conditioned vector-Q network
# ============================================================

class QValuePredictionTransformerVecCond(nn.Module):
    def __init__(
        self,
        input_dim=3,
        weight_dim=2,
        embedding_dim=16,
        num_heads=4,
        ff_hidden_dim=32,
        num_layers=2,
        num_actions=NUM_ACTIONS,
        num_objectives=NUM_OBJECTIVES,
        history_length_q=12,
        weight_embed_dim=32,
        fusion_hidden_dim=256,
        dropout=0.1,
    ):
        super().__init__()

        self.num_actions = num_actions
        self.num_objectives = num_objectives

        self.weight_encoder = nn.Sequential(
            nn.Linear(weight_dim, weight_embed_dim),
            nn.LayerNorm(weight_embed_dim),
            nn.GELU(),
            nn.Linear(weight_embed_dim, weight_embed_dim),
            nn.LayerNorm(weight_embed_dim),
            nn.GELU(),
        )

        self.embedding = nn.Linear(input_dim, embedding_dim)
        self.positional_encoding = PositionalEncoding(history_length_q, embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=ff_hidden_dim,
            dropout=dropout,
            batch_first=True,
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.head = nn.Sequential(
            nn.Linear(embedding_dim + weight_embed_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, num_actions * num_objectives),
        )

    def forward(self, x, w):
        """
        x: (B, T, state_dim)
        w: (B, 2), where w[:,0] is task weight and w[:,1] is trust weight
        returns: (B, A, 2)
        """
        x_emb = self.embedding(x)
        x_emb = self.positional_encoding(x_emb)
        x_enc = self.transformer_encoder(x_emb)

        state_feature = x_enc[:, -1, :]
        weight_feature = self.weight_encoder(w)

        combined = torch.cat([state_feature, weight_feature], dim=-1)
        out = self.head(combined)

        return out.reshape(x.shape[0], self.num_actions, self.num_objectives)


class TargetNetwork:
    def __init__(self, model):
        self.model = copy.deepcopy(model).to(device)
        self.model.eval()

    def update(self, source_model):
        if hasattr(source_model, "_orig_mod"):
            source_model = source_model._orig_mod
        self.model.load_state_dict(source_model.state_dict())

    def __call__(self, x, w):
        with torch.no_grad():
            return self.model(x, w)


# ============================================================
# Replay buffer and policy
# ============================================================

class ReplayBufferVec:
    def __init__(self, capacity, batch_size):
        self.buffer = deque(maxlen=capacity)
        self.batch_size = batch_size

    def add_episode(self, episode_transitions, priority_score, priority_scale=0.6):
        priority = 1.0 / (1.0 + np.exp(-priority_score / priority_scale))
        for transition in episode_transitions:
            self.buffer.append((transition, priority))

    def sample(self):
        experiences, priorities = zip(*self.buffer)

        priorities = np.asarray(priorities, dtype=np.float32)
        probabilities = priorities / priorities.sum()

        idx = np.random.choice(
            len(self.buffer),
            size=min(self.batch_size, len(self.buffer)),
            replace=False,
            p=probabilities,
        )

        batch = [experiences[i] for i in idx]
        states, actions, rewards, next_states, dones, weights = zip(*batch)

        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(weights, dtype=np.float32),
        )


class EpsilonGreedyPolicy:
    def __init__(self, epsilon_start=1.0, epsilon_final=0.0):
        self.epsilon_start = epsilon_start
        self.epsilon_final = epsilon_final
        self.epsilon = epsilon_start

    def decay(self, episode_num, num_episodes):
        k_sigmoid = 0.0015
        t0 = num_episodes // 2.9166

        if episode_num >= 8000:
            self.epsilon = self.epsilon_final
        else:
            self.epsilon = self.epsilon_final + (
                self.epsilon_start - self.epsilon_final
            ) / (1 + np.exp(k_sigmoid * (episode_num - t0)))


def sample_preference_weights(alpha=(1.0, 1.0)):
    return np.random.dirichlet(alpha).astype(np.float32)


def scalarize_normalized_q(q_vec, weights):
    """
    q_vec: (B, A, 2)
    weights: (B, 2)
    returns scalarized action values: (B, A)
    """
    q_min = q_vec.min(dim=1, keepdim=True).values
    q_max = q_vec.max(dim=1, keepdim=True).values
    q_norm = (q_vec - q_min) / (q_max - q_min + 1e-4)
    return (q_norm * weights[:, None, :]).sum(dim=-1)


# ============================================================
# Training update
# ============================================================

def train_one_batch(
    q_network,
    target_network,
    replay_buffer,
    optimizer,
    gamma,
    loss_history,
):
    if len(replay_buffer.buffer) < replay_buffer.batch_size:
        return None

    states, actions, r_vecs, next_states, dones, weights = replay_buffer.sample()

    states_t = torch.from_numpy(states).float().to(device)
    next_states_t = torch.from_numpy(next_states).float().to(device)
    actions_t = torch.from_numpy(actions).long().to(device)
    r_vecs_t = torch.from_numpy(r_vecs).float().to(device)
    dones_t = torch.from_numpy(dones).float().to(device)
    weights_t = torch.from_numpy(weights).float().to(device)

    with torch.no_grad():
        q_next = target_network(next_states_t, weights_t)
        next_scalar = scalarize_normalized_q(q_next, weights_t)
        next_actions = next_scalar.argmax(dim=1)

        q_next_star = q_next[
            torch.arange(q_next.size(0), device=device),
            next_actions,
        ]

        target_q_vec = r_vecs_t + gamma * q_next_star * (1.0 - dones_t.view(-1, 1))

    q_network.train()
    q_all = q_network(states_t, weights_t)
    q_sa = q_all[torch.arange(q_all.shape[0], device=device), actions_t]

    task_scale = 1000.0
    trust_scale = 250.0

    q_sa_scaled = q_sa.clone()
    target_scaled = target_q_vec.clone()

    q_sa_scaled[:, 0] /= task_scale
    q_sa_scaled[:, 1] /= trust_scale
    target_scaled[:, 0] /= task_scale
    target_scaled[:, 1] /= trust_scale

    loss_task = F.smooth_l1_loss(q_sa_scaled[:, 0], target_scaled[:, 0])
    loss_trust = F.smooth_l1_loss(q_sa_scaled[:, 1], target_scaled[:, 1])

    optimizer.zero_grad()
    loss_task.backward(retain_graph=True)

    task_grads = []
    task_norm_sq = 0.0

    for p in q_network.parameters():
        if p.grad is not None:
            task_norm_sq += p.grad.detach().pow(2).sum().item()
            task_grads.append(p.grad.detach().clone())
        else:
            task_grads.append(None)

    task_grad_norm = task_norm_sq ** 0.5

    optimizer.zero_grad()
    loss_trust.backward()

    trust_norm_sq = 0.0
    for p in q_network.parameters():
        if p.grad is not None:
            trust_norm_sq += p.grad.detach().pow(2).sum().item()

    trust_grad_norm = trust_norm_sq ** 0.5

    alpha_current = task_grad_norm / (trust_grad_norm + 1e-8)

    if not hasattr(train_one_batch, "alpha_ema"):
        train_one_batch.alpha_ema = 1.0

    train_one_batch.alpha_ema = 0.9 * train_one_batch.alpha_ema + 0.1 * alpha_current
    alpha = float(np.clip(train_one_batch.alpha_ema, 0.2, 5.0))

    for p, g_task in zip(q_network.parameters(), task_grads):
        if p.grad is None and g_task is None:
            continue
        if p.grad is None:
            p.grad = g_task.clone()
        elif g_task is None:
            p.grad.mul_(alpha)
        else:
            p.grad.mul_(alpha).add_(g_task)

    loss = loss_task + alpha * loss_trust
    loss_history.append(float(loss.item()))

    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()

    return float(loss.item())


# ============================================================
# Main MORL training loop
# ============================================================

def train_preference_conditioned_morl(
    env,
    q_network,
    target_network,
    replay_buffer,
    policy,
    output_dir,
    num_episodes=NUM_EPISODES,
    max_steps_per_episode=MAX_STEPS_PER_EPISODE,
    gamma=GAMMA,
    lr=LR,
    target_update_freq=TARGET_UPDATE_FREQ,
):
    os.makedirs(output_dir, exist_ok=True)

    optimizer = optim.Adam(q_network.parameters(), lr=lr)

    total_steps = 0
    loss_history = []
    episode_task_returns = []
    episode_trust_scores = []
    episode_priority_scores = []
    episode_weights = []

    trust_log_path = os.path.join(output_dir, "trust_log.csv")

    if not os.path.exists(trust_log_path):
        pd.DataFrame(columns=[
            "episode",
            "trust_score",
            "task_return",
            "max_damage_M$",
            "duration_damage_ge_400_M$",
            "time_integrated_M$hr",
            "time_to_peak_hr",
            "delay_escalation_hr",
        ]).to_csv(trust_log_path, index=False)

    for episode in range(num_episodes):
        policy.decay(episode, num_episodes)

        obs, _ = env.reset()
        done = False

        ep_task_return = 0.0
        episode_transitions = []

        weights = sample_preference_weights()
        episode_weights.append(weights.copy())

        for _ in range(max_steps_per_episode):
            state_tensor = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            state_scaled = torch_scaler_X_q(state_tensor)

            weights_t = torch.from_numpy(weights).float().to(device).unsqueeze(0)

            q_network.eval()
            with torch.no_grad():
                q_vec = q_network(state_scaled, weights_t)
                scalar_q = scalarize_normalized_q(q_vec, weights_t)
                scalar_q_np = scalar_q.squeeze(0).cpu().numpy()

            if np.random.rand() < policy.epsilon:
                action = int(np.random.randint(NUM_ACTIONS))
            else:
                action = int(np.argmax(scalar_q_np))

            next_obs, reward_task, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            next_state_tensor = torch.from_numpy(next_obs).float().to(device).unsqueeze(0)
            next_state_scaled = torch_scaler_X_q(next_state_tensor)

            transition = (
                state_scaled.squeeze(0).detach().cpu().numpy().astype(np.float32),
                action,
                np.array([float(reward_task), 0.0], dtype=np.float32),
                next_state_scaled.squeeze(0).detach().cpu().numpy().astype(np.float32),
                done,
                weights.copy(),
            )

            episode_transitions.append(transition)
            ep_task_return += float(reward_task)
            obs = next_obs

            train_one_batch(
                q_network=q_network,
                target_network=target_network,
                replay_buffer=replay_buffer,
                optimizer=optimizer,
                gamma=gamma,
                loss_history=loss_history,
            )

            total_steps += 1

            if total_steps % target_update_freq == 0:
                target_network.update(q_network)

            if done:
                break

        metrics = compute_episode_metrics(env.episode_damage, dt_hours=1.0)
        trust_score = predict_trust_score(metrics, trust_surrogate_model)
        trust_reward = float(TRUST_COEF * trust_score)

        if episode_transitions:
            s, a, r_vec, s2, dflag, w = episode_transitions[-1]
            r_vec = np.array([r_vec[0], trust_reward], dtype=np.float32)
            episode_transitions[-1] = (s, a, r_vec, s2, dflag, w)

        priority_score = float(
            0.5 * ep_task_return / 8000.0
            + 0.5 * trust_reward / 1500.0
        )

        replay_buffer.add_episode(
            episode_transitions=episode_transitions,
            priority_score=priority_score,
            priority_scale=0.6,
        )

        for _ in range(4):
            train_one_batch(
                q_network=q_network,
                target_network=target_network,
                replay_buffer=replay_buffer,
                optimizer=optimizer,
                gamma=gamma,
                loss_history=loss_history,
            )

        episode_task_returns.append(float(ep_task_return))
        episode_trust_scores.append(float(trust_score))
        episode_priority_scores.append(float(priority_score))

        log_row = {
            "episode": episode + 1,
            "trust_score": trust_score,
            "task_return": ep_task_return,
            **metrics,
        }
        pd.DataFrame([log_row]).to_csv(
            trust_log_path,
            mode="a",
            header=False,
            index=False,
        )

        with open(os.path.join(output_dir, "trust_surrogate.jsonl"), "a") as f:
            f.write(json.dumps({
                "episode": episode + 1,
                "metrics": metrics,
                "trust_score": trust_score,
                "model": SURROGATE_MODEL_PATH,
            }) + "\n")

        if (episode + 1) % 100 == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(
                f"[EP {episode+1}] "
                f"task_return={ep_task_return:.2f} "
                f"trust={trust_score:.3f} "
                f"priority={priority_score:.3f} "
                f"epsilon={policy.epsilon:.3f}"
            )

    weights_arr = np.asarray(episode_weights, dtype=np.float32)

    training_df = pd.DataFrame({
        "episode": np.arange(1, num_episodes + 1),
        "task_return": episode_task_returns,
        "trust_score": episode_trust_scores,
        "priority_score": episode_priority_scores,
        "w_task": weights_arr[:, 0],
        "w_trust": weights_arr[:, 1],
    })

    training_df.to_csv(
        os.path.join(output_dir, "training_curves_morl.csv"),
        index=False,
    )

    return {
        "q_network": q_network,
        "target_network": target_network,
        "optimizer": optimizer,
        "loss_history": loss_history,
        "training_df": training_df,
    }


# ============================================================
# Preference sweep evaluation
# ============================================================

def evaluate_preference_sweep(
    env,
    q_network,
    output_dir,
    w_task_values=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    max_steps_per_episode=MAX_STEPS_PER_EPISODE,
):
    q_network.eval()
    results = []

    for w_task in w_task_values:
        weights = np.array([w_task, 1.0 - w_task], dtype=np.float32)

        obs, _ = env.reset()
        task_return = 0.0

        for _ in range(max_steps_per_episode):
            state_tensor = torch.from_numpy(obs).float().to(device).unsqueeze(0)
            state_scaled = torch_scaler_X_q(state_tensor)
            weights_t = torch.from_numpy(weights).float().to(device).unsqueeze(0)

            with torch.no_grad():
                q_vec = q_network(state_scaled, weights_t)
                scalar_q = scalarize_normalized_q(q_vec, weights_t)
                action = int(torch.argmax(scalar_q, dim=1).item())

            obs, reward, terminated, truncated, _ = env.step(action)
            task_return += float(reward)

            if terminated or truncated:
                break

        metrics = compute_episode_metrics(env.episode_damage, dt_hours=1.0)
        trust_score = predict_trust_score(metrics, trust_surrogate_model)

        results.append({
            "w_task": float(w_task),
            "w_trust": float(1.0 - w_task),
            "task_return": float(task_return),
            "trust_score": float(trust_score),
            **metrics,
        })

        print(
            f"w_task={w_task:.2f} | "
            f"task_return={task_return:.2f} | "
            f"trust={trust_score:.3f}"
        )

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "pareto_sweep_results.csv"), index=False)

    return df


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    start_time = time.time()

    output_dir = os.path.join(
        "outputs",
        f"clean_MORL_vecQ_terminalTrust_Ep{NUM_EPISODES}_A{NUM_ACTIONS}_G{GAMMA}_"
        f"Int{ACTION_INTERVAL}_B{BATCH_SIZE}_LR{LR}_Freq{TARGET_UPDATE_FREQ}"
    )
    os.makedirs(output_dir, exist_ok=True)

    damage_prediction_transformer = torch.load(
        DAMAGE_MODEL_PATH,
        weights_only=False,
    ).to(device)

    damage_prediction_transformer = torch.compile(
        damage_prediction_transformer,
        backend="eager",
    )

    env = ReservoirEnv(
        damage_prediction_transformer=damage_prediction_transformer,
        inflow_file=INFLOW_FILE,
        action_interval=ACTION_INTERVAL,
    )

    q_network_raw = QValuePredictionTransformerVecCond(
        input_dim=3,
        embedding_dim=16,
        num_heads=4,
        ff_hidden_dim=32,
        num_layers=2,
        num_actions=NUM_ACTIONS,
        num_objectives=NUM_OBJECTIVES,
        history_length_q=12,
        weight_embed_dim=32,
        fusion_hidden_dim=256,
    ).to(device)

    target_network = TargetNetwork(q_network_raw)
    q_network = torch.compile(q_network_raw, backend="eager")

    replay_buffer = ReplayBufferVec(
        capacity=REPLAY_CAPACITY,
        batch_size=BATCH_SIZE,
    )

    policy = EpsilonGreedyPolicy(
        epsilon_start=1.0,
        epsilon_final=0.0,
    )

    results = train_preference_conditioned_morl(
        env=env,
        q_network=q_network,
        target_network=target_network,
        replay_buffer=replay_buffer,
        policy=policy,
        output_dir=output_dir,
    )

    sweep_df = evaluate_preference_sweep(
        env=env,
        q_network=q_network,
        output_dir=output_dir,
    )

    model_path = os.path.join(output_dir, "trained_q_network_morl_vec.pth")

    model_to_save = q_network._orig_mod if hasattr(q_network, "_orig_mod") else q_network

    torch.save({
        "model_state_dict": model_to_save.state_dict(),
        "optimizer_state_dict": results["optimizer"].state_dict(),
        "config": {
            "num_actions": NUM_ACTIONS,
            "num_objectives": NUM_OBJECTIVES,
            "gamma": GAMMA,
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "action_interval": ACTION_INTERVAL,
            "trust_coef": TRUST_COEF,
        },
        "notes": "Preference-conditioned vector-Q MORL with terminal-only trust reward.",
    }, model_path)

    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed / 60:.2f} minutes.")
    print(f"Model saved to: {model_path}")
    print(f"Outputs saved to: {output_dir}")


