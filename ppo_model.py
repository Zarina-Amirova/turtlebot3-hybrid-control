"""
ppo_model.py — Архитектура PPOActorCritic и RolloutBuffer

Архитектура сети:
  Вход: R^41 (наблюдение SashaBotEnv)
  Shared backbone: Linear(41→256) → LayerNorm → ReLU
                   Linear(256→256) → LayerNorm → ReLU
                   Linear(256→128) → LayerNorm → ReLU
  Actor head (mean):  Linear(128→2) → tanh
  Actor head (log_std): nn.Parameter(2,) обучаемый, независимый от состояния
  Critic head: Linear(128→1)

Инициализация: orthogonal (стандарт для PPO)
Гиперпараметры по умолчанию: γ=0.99, λ=0.95, ε_clip=0.2
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Dict, Generator, Optional, Tuple

# ──────────────────────────────────────────────────────────────
#  Гиперпараметры по умолчанию
# ──────────────────────────────────────────────────────────────
GAMMA       = 0.99    # коэффициент дисконтирования
GAE_LAMBDA  = 0.95    # λ для GAE
CLIP_EPS    = 0.2     # ε clip для PPO
ENTROPY_COEF = 0.01   # коэффициент энтропии
VALUE_COEF   = 0.5    # коэффициент critic loss
MAX_GRAD_NORM = 0.5   # max norm для gradient clipping
LR          = 3e-4    # learning rate

LOG_STD_MIN = -3.0    # нижний клип log_std
LOG_STD_MAX =  1.0    # верхний клип log_std


def get_device(no_cuda: bool = False) -> torch.device:
    """Автоматически определить устройство."""
    if not no_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _init_weights(module: nn.Module, gain: float = math.sqrt(2)):
    """Orthogonal initialization весов — стандарт для PPO."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


# ──────────────────────────────────────────────────────────────
#  Shared backbone
# ──────────────────────────────────────────────────────────────
class _Backbone(nn.Module):
    def __init__(self, obs_dim: int = 41, hidden: int = 256, out: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
            nn.LayerNorm(out),
            nn.ReLU(),
        )
        self.net.apply(lambda m: _init_weights(m, gain=math.sqrt(2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ──────────────────────────────────────────────────────────────
#  PPOActorCritic
# ──────────────────────────────────────────────────────────────
class PPOActorCritic(nn.Module):
    """
    Actor-Critic для PPO.

    Actor: гауссовая политика π(a|s) с обучаемым log_std.
    Critic: оценивает V(s).
    """

    def __init__(self, obs_dim: int = 41, act_dim: int = 2):
        super().__init__()
        self.backbone = _Backbone(obs_dim=obs_dim)

        # Actor mean head
        self.actor_mean = nn.Sequential(
            nn.Linear(128, act_dim),
            nn.Tanh(),
        )
        _init_weights(self.actor_mean[0], gain=0.01)  # небольшой gain для head

        # Обучаемый log_std — не зависит от состояния
        self.actor_log_std = nn.Parameter(torch.zeros(act_dim))

        # Critic head
        self.critic = nn.Linear(128, 1)
        _init_weights(self.critic, gain=1.0)

    def _get_distribution(self, obs: torch.Tensor) -> Normal:
        """Вычислить гауссовое распределение π(a|s)."""
        features = self.backbone(obs)
        mean = self.actor_mean(features)
        log_std = self.actor_log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        return Normal(mean, std)

    def get_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor]:
        """
        Сэмплировать действие.

        Args:
            obs: numpy array, shape (obs_dim,)
            deterministic: True → использовать mean (без шума)

        Returns:
            action (np.ndarray): действие в [-1, 1]^2
            log_prob (Tensor): log π(a|s)
            value (Tensor): V(s)
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        obs_t = obs_t.to(next(self.parameters()).device)

        with torch.no_grad():
            dist = self._get_distribution(obs_t)
            if deterministic:
                action_t = dist.mean
            else:
                action_t = dist.sample()
            # Клипировать в [-1, 1] — tanh уже ограничивает mean,
            # но std может вывести за диапазон
            action_t = action_t.clamp(-1.0, 1.0)
            log_prob = dist.log_prob(action_t).sum(dim=-1)
            features = self.backbone(obs_t)
            value = self.critic(features)

        return (
            action_t.squeeze(0).cpu().numpy().astype(np.float32),
            log_prob,
            value.squeeze(-1),
        )

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Вычислить log_prob, value и энтропию для заданных (obs, actions).
        Используется при обновлении PPO.

        Returns:
            log_probs: (batch,)
            values: (batch,)
            entropy: (batch,)
        """
        dist = self._get_distribution(obs)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        features = self.backbone(obs)
        values = self.critic(features).squeeze(-1)
        return log_probs, values, entropy

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Только critic — для GAE на последнем шаге."""
        with torch.no_grad():
            features = self.backbone(obs)
            return self.critic(features).squeeze(-1)


# ──────────────────────────────────────────────────────────────
#  RolloutBuffer
# ──────────────────────────────────────────────────────────────
class RolloutBuffer:
    """
    Буфер для хранения rollout данных одного шага сбора.

    Поддерживает:
    - Добавление переходов (add)
    - GAE для вычисления advantages и returns
    - Итерацию по mini-batch (get_batches)
    """

    def __init__(
        self,
        buffer_size: int,
        obs_dim: int = 41,
        act_dim: int = 2,
        device: Optional[torch.device] = None,
    ):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device or torch.device("cpu")
        self._ptr = 0
        self._full = False
        self._alloc()

    def _alloc(self):
        """Выделить память для буфера."""
        B = self.buffer_size
        self.observations = np.zeros((B, self.obs_dim), dtype=np.float32)
        self.actions      = np.zeros((B, self.act_dim), dtype=np.float32)
        self.rewards      = np.zeros(B, dtype=np.float32)
        self.values       = np.zeros(B, dtype=np.float32)
        self.log_probs    = np.zeros(B, dtype=np.float32)
        self.dones        = np.zeros(B, dtype=np.float32)
        self.advantages   = np.zeros(B, dtype=np.float32)
        self.returns      = np.zeros(B, dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        value: float,
        log_prob: float,
        done: bool,
    ):
        """Добавить один переход в буфер."""
        assert self._ptr < self.buffer_size, "RolloutBuffer переполнен"
        self.observations[self._ptr] = obs
        self.actions[self._ptr]      = action
        self.rewards[self._ptr]      = reward
        self.values[self._ptr]       = value
        self.log_probs[self._ptr]    = log_prob
        self.dones[self._ptr]        = float(done)
        self._ptr += 1
        if self._ptr == self.buffer_size:
            self._full = True

    def compute_returns_and_advantages(
        self,
        last_value: float,
        gamma: float = GAMMA,
        gae_lambda: float = GAE_LAMBDA,
    ):
        """
        GAE (Generalized Advantage Estimation).

        δ_t = r_t + γ·V(s_{t+1})·(1-done) - V(s_t)
        A_t = δ_t + γ·λ·(1-done)·A_{t+1}
        Returns_t = A_t + V(s_t)
        """
        last_gae = 0.0
        next_value = last_value
        for t in reversed(range(self._ptr)):
            next_non_terminal = 1.0 - self.dones[t]
            next_val = next_value if t == self._ptr - 1 else self.values[t + 1]
            delta = (
                self.rewards[t]
                + gamma * next_val * next_non_terminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
            next_value = self.values[t]

        self.returns = self.advantages + self.values

    def get_batches(
        self, batch_size: int
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """
        Случайное перемешивание и нарезка на mini-batch.

        Нормализация advantages перед обновлением:
            A = (A - mean(A)) / (std(A) + 1e-8)

        Yields: словарь тензоров для одного mini-batch
        """
        n = self._ptr
        indices = np.random.permutation(n)

        # Нормализация advantages
        adv = self.advantages[:n].copy()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]
            yield {
                "observations": torch.as_tensor(
                    self.observations[idx], dtype=torch.float32, device=self.device
                ),
                "actions": torch.as_tensor(
                    self.actions[idx], dtype=torch.float32, device=self.device
                ),
                "old_log_probs": torch.as_tensor(
                    self.log_probs[idx], dtype=torch.float32, device=self.device
                ),
                "advantages": torch.as_tensor(
                    adv[idx], dtype=torch.float32, device=self.device
                ),
                "returns": torch.as_tensor(
                    self.returns[idx], dtype=torch.float32, device=self.device
                ),
                "old_values": torch.as_tensor(
                    self.values[idx], dtype=torch.float32, device=self.device
                ),
            }

    def reset(self):
        """Сбросить буфер для следующего rollout."""
        self._ptr = 0
        self._full = False

    @property
    def size(self) -> int:
        return self._ptr

    @property
    def is_full(self) -> bool:
        return self._full


# ──────────────────────────────────────────────────────────────
#  PPO Loss (утилита для train_ppo.py)
# ──────────────────────────────────────────────────────────────
def compute_ppo_loss(
    batch: Dict[str, torch.Tensor],
    model: PPOActorCritic,
    clip_eps: float = CLIP_EPS,
    value_coef: float = VALUE_COEF,
    entropy_coef: float = ENTROPY_COEF,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Вычислить полный PPO loss.

    Returns:
        loss (Tensor): суммарный loss для backward
        metrics (dict): словарь метрик для логирования
    """
    obs      = batch["observations"]
    actions  = batch["actions"]
    old_lp   = batch["old_log_probs"]
    advantages = batch["advantages"]
    returns  = batch["returns"]
    old_vals = batch["old_values"]

    log_probs, values, entropy = model.evaluate_actions(obs, actions)

    # ── Policy loss (clipped surrogate) ─────────────────────
    ratio = torch.exp(log_probs - old_lp)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # ── Value loss (clipped) ─────────────────────────────────
    values_clipped = old_vals + torch.clamp(
        values - old_vals, -clip_eps, clip_eps
    )
    v_loss_unclipped = (returns - values) ** 2
    v_loss_clipped   = (returns - values_clipped) ** 2
    value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

    # ── Entropy bonus ────────────────────────────────────────
    entropy_loss = -entropy.mean()

    # ── Суммарный loss ───────────────────────────────────────
    total_loss = policy_loss + value_coef * value_loss + entropy_coef * entropy_loss

    # ── Метрики для логирования ──────────────────────────────
    with torch.no_grad():
        approx_kl = ((ratio - 1) - (log_probs - old_lp)).mean().item()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
        explained_var = 1.0 - (returns - values).var() / (returns.var() + 1e-8)

    metrics = {
        "policy_loss":       policy_loss.item(),
        "value_loss":        value_loss.item(),
        "entropy":          -entropy_loss.item(),
        "approx_kl":         approx_kl,
        "clip_fraction":     clip_frac,
        "explained_variance": explained_var.item(),
    }
    return total_loss, metrics


# ──────────────────────────────────────────────────────────────
#  Тест
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Тест PPOActorCritic ===")

    device = get_device()
    print(f"Устройство: {device}")

    model = PPOActorCritic(obs_dim=41, act_dim=2).to(device)
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,}")

    # Тест get_action
    dummy_obs = np.random.randn(41).astype(np.float32)
    action, log_prob, value = model.get_action(dummy_obs, deterministic=False)
    print(f"action shape: {action.shape}, range: [{action.min():.3f}, {action.max():.3f}]")
    print(f"log_prob: {log_prob.item():.4f}, value: {value.item():.4f}")

    # Тест deterministic
    action_det, _, _ = model.get_action(dummy_obs, deterministic=True)
    print(f"deterministic action: {action_det}")

    # Тест RolloutBuffer
    buf = RolloutBuffer(buffer_size=2048, obs_dim=41, act_dim=2, device=device)
    for _ in range(2048):
        obs = np.random.randn(41).astype(np.float32)
        act = np.random.uniform(-1, 1, 2).astype(np.float32)
        buf.add(obs, act, reward=float(np.random.randn()),
                value=float(np.random.randn()), log_prob=float(np.random.randn()), done=False)

    buf.compute_returns_and_advantages(last_value=0.0)
    print(f"Buffer size: {buf.size}, is_full: {buf.is_full}")

    # Тест mini-batch
    batches = list(buf.get_batches(batch_size=256))
    print(f"Mini-batches: {len(batches)}, первый batch obs: {batches[0]['observations'].shape}")

    # Тест compute_ppo_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss, metrics = compute_ppo_loss(batches[0], model)
    loss.backward()
    optimizer.step()
    print(f"PPO loss: {loss.item():.4f}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n✓ Все тесты пройдены")
