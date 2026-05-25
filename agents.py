"""
RL agent wrappers around stable-baselines3.

Agents: A2C, PPO, DDPG
Each returns a trained model that can be used with model.predict(obs).

Requires:
    pip install stable-baselines3[extra] gymnasium
"""

import numpy as np
from stable_baselines3 import A2C, PPO, DDPG
from stable_baselines3.common.noise import NormalActionNoise
from env import StockTradingEnv


# ---------------------------------------------------------------------------
# Hyper-parameters (from Yang et al. 2020 / standard defaults)
# ---------------------------------------------------------------------------
A2C_PARAMS = dict(
    learning_rate = 7e-4,
    n_steps       = 5,
    gamma         = 0.99,
    gae_lambda    = 1.0,
    ent_coef      = 0.01,
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    policy        = "MlpPolicy",
    verbose       = 0,
)

PPO_PARAMS = dict(
    learning_rate = 3e-4,
    n_steps       = 2048,
    batch_size    = 64,
    n_epochs      = 10,
    gamma         = 0.99,
    gae_lambda    = 0.95,
    clip_range    = 0.2,
    ent_coef      = 0.01,
    policy        = "MlpPolicy",
    verbose       = 0,
)

DDPG_PARAMS = dict(
    learning_rate  = 1e-3,
    buffer_size    = 100_000,
    learning_starts= 100,
    batch_size     = 64,
    gamma          = 0.99,
    tau            = 0.005,
    policy         = "MlpPolicy",
    verbose        = 0,
)

TRAIN_TIMESTEPS      = 100_000  # legacy default (not used directly)
A2C_TIMESTEPS_DEFAULT  = 50_000  # A2C is fast (1 update / 5 steps)
PPO_TIMESTEPS_DEFAULT  = 30_000  # PPO is moderate (batch every 2048)
DDPG_TIMESTEPS_DEFAULT = 10_000  # DDPG is slow (1 grad update / step)


# ---------------------------------------------------------------------------
# Training functions  (prev_model = warm-start from previous quarter)
# ---------------------------------------------------------------------------
def _spaces_match(model, env) -> bool:
    return (model.observation_space == env.observation_space and
            model.action_space      == env.action_space)


def train_a2c(env: StockTradingEnv, timesteps: int = A2C_TIMESTEPS_DEFAULT,
              prev_model: A2C = None) -> A2C:
    model = A2C(**A2C_PARAMS, env=env)
    model.learn(total_timesteps=timesteps)
    return model


def train_ppo(env: StockTradingEnv, timesteps: int = PPO_TIMESTEPS_DEFAULT,
              prev_model: PPO = None) -> PPO:
    model = PPO(**PPO_PARAMS, env=env)
    model.learn(total_timesteps=timesteps)
    return model


def train_ddpg(env: StockTradingEnv, timesteps: int = DDPG_TIMESTEPS_DEFAULT,
               prev_model: DDPG = None) -> DDPG:
    n_actions    = env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean  = np.zeros(n_actions),
        sigma = 0.1 * np.ones(n_actions),
    )
    model = DDPG(**DDPG_PARAMS, env=env, action_noise=action_noise)
    if prev_model is not None and _spaces_match(prev_model, env):
        # Copy actor/critic weights; use a fresh replay buffer for the new quarter
        model.actor.load_state_dict(prev_model.actor.state_dict())
        model.critic.load_state_dict(prev_model.critic.state_dict())
        model.actor_target.load_state_dict(prev_model.actor_target.state_dict())
        model.critic_target.load_state_dict(prev_model.critic_target.state_dict())
    model.learn(total_timesteps=timesteps)
    return model


# ---------------------------------------------------------------------------
# Run a trained model on an environment, collecting portfolio values
# ---------------------------------------------------------------------------
def run_model(model, env: StockTradingEnv) -> list[float]:
    """
    Runs model on env until termination.
    Returns list of portfolio values (length = T).
    """
    obs, _ = env.reset()
    portfolio_values = [env.portfolio_values[0]]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        portfolio_values.append(info["portfolio_value"])
        done = terminated or truncated
    return portfolio_values
