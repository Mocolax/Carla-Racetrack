import torch
import torch.nn as nn
from torch.distributions import Normal


def orthogonal_init(module, gain=1.0):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.constant_(module.bias, 0.0)


def make_mlp(input_dim, hidden_dim):
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Tanh(),
    )


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.tanh_epsilon = 1e-6

        self.actor_body = make_mlp(state_dim, hidden_dim)
        self.critic_body = make_mlp(state_dim, hidden_dim)

        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

        init_logstd = torch.full((1, action_dim), -0.7)
        if action_dim >= 3:
            init_logstd[0, 0] = -1.4  # steer
            init_logstd[0, 1] = -0.8  # throttle
            init_logstd[0, 2] = -1.5  # brake
        self.actor_logstd = nn.Parameter(init_logstd)

        self._initialize_weights(action_dim)

    def _initialize_weights(self, action_dim):
        self.actor_body.apply(lambda module: orthogonal_init(module, gain=nn.init.calculate_gain("tanh")))
        self.critic_body.apply(lambda module: orthogonal_init(module, gain=nn.init.calculate_gain("tanh")))
        orthogonal_init(self.actor_mean, gain=0.01)
        orthogonal_init(self.critic, gain=1.0)

        if action_dim >= 3:
            with torch.no_grad():
                # Initial deterministic action after tanh:
                # steer ~= 0, throttle ~= 0.55, brake below deadband.
                self.actor_mean.bias[0] = 0.0
                self.actor_mean.bias[1] = 0.10
                self.actor_mean.bias[2] = -2.0

    def forward(self, state):
        """Devuelve la distribucion gaussiana cruda y V(s)."""
        actor_features = self.actor_body(state)
        critic_features = self.critic_body(state)
        mean = self.actor_mean(actor_features)
        logstd = torch.clamp(self.actor_logstd, min=-5.0, max=2.0)
        std = torch.exp(logstd).expand_as(mean)
        dist = Normal(mean, std)
        value = self.critic(critic_features)
        return dist, value

    def _squashed_log_prob(self, dist, action):
        """
        Log-prob de una accion ya acotada con tanh.

        PPO reevalua la accion enviada al entorno, asi que se invierte tanh
        con atanh y se corrige por el jacobiano de la transformacion.
        """
        clamped_action = torch.clamp(
            action,
            -1.0 + self.tanh_epsilon,
            1.0 - self.tanh_epsilon,
        )
        raw_action = torch.atanh(clamped_action)
        gaussian_log_prob = dist.log_prob(raw_action).sum(dim=-1, keepdim=True)
        tanh_correction = torch.log(
            1.0 - clamped_action.pow(2) + self.tanh_epsilon
        ).sum(dim=-1, keepdim=True)
        return gaussian_log_prob - tanh_correction

    def evaluate_actions(self, states, actions):
        """Recalcula log-prob, entropia y valor para acciones de rollout."""
        dist, values = self.forward(states)
        log_probs = self._squashed_log_prob(dist, actions)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_probs, entropy, values

    def get_value(self, state):
        """Calcula V(s) para bootstrap o evaluacion."""
        device = next(self.parameters()).device
        state = torch.as_tensor(state, dtype=torch.float32, device=device)
        if state.ndim == 1:
            state = state.unsqueeze(0)

        with torch.no_grad():
            _, value = self.forward(state)
        return value.cpu()

    def get_action(self, state, deterministic=False):
        """Muestrea una accion continua acotada en [-1, 1]."""
        device = next(self.parameters()).device
        state = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            dist, value = self.forward(state)
            raw_action = dist.mean if deterministic else dist.sample()
            action = torch.tanh(raw_action)
            log_prob = self._squashed_log_prob(dist, action)

        return action.squeeze(0).cpu(), log_prob.cpu(), value.cpu()
