import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
import gym_trading_env
import stable_baselines3 as sb3
import wandb
from stable_baselines3.common.callbacks import BaseCallback


class WandbA2CMetricsCallback(BaseCallback):
    def _log_training_metrics(self):
        names_to_values = self.logger.name_to_value
        metric_names = (
            "train/value_loss",
            "train/policy_loss",
            "train/std",
        )

        metrics = {
            name: float(names_to_values[name])
            for name in metric_names
            if name in names_to_values
        }

        if metrics:
            wandb.log({
                "train/env_steps": int(self.num_timesteps),
                **metrics,
            })

    def _on_rollout_start(self):
        # A2C records losses after a rollout; these are from the previous update.
        self._log_training_metrics()

    def _on_step(self):
        return True

    def _on_training_end(self):
        # Capture the final update, which has no following rollout.
        self._log_training_metrics()


def preprocess(df):
    df = df.sort_index()
    df = df.dropna()
    df = df.drop_duplicates()
    return df


run = wandb.init(
    project="devenir-riche",
    name="a2c-louis-19",
    config={
        "position_range": (-1, 2),
        "total_timesteps": 1000000,
        "learning_rate": 0.0007,
        "n_steps": 5,
        "gamma": 0.99,
        "gae_lambda": 1.00,
        "ent_coef": 0.00,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "use_rms_prop": True,
        "normalize_advantage": False,
    },
)

wandb.define_metric("train/env_steps")
wandb.define_metric("train/value_loss", step_metric="train/env_steps")
wandb.define_metric("train/policy_loss", step_metric="train/env_steps")
wandb.define_metric("train/std", step_metric="train/env_steps")

env = gym.make(
    "MultiDatasetTradingEnv",
    dataset_dir="data/*.pkl",
    preprocess=preprocess,
    position_range=run.config.position_range,
    # LIGNES SUIVANTES :
    # Valeur initiale du portefeuille
    portfolio_initial_value=1_000,
    # Frais de transactions
    trading_fees=0.1/100,
    # Intérêts sur les prêts
    borrow_interest_rate=0.02/100/24,
)

model = sb3.A2C(
    "MlpPolicy",
    env,
    verbose=1,
    device="cpu",
    learning_rate=run.config.learning_rate,
    n_steps=run.config.n_steps,
    gamma=run.config.gamma,
    gae_lambda=run.config.gae_lambda,
    ent_coef=run.config.ent_coef,
    vf_coef=run.config.vf_coef,
    max_grad_norm=run.config.max_grad_norm,
    use_rms_prop=run.config.use_rms_prop,
    normalize_advantage=run.config.normalize_advantage
)

model.learn(
    total_timesteps=run.config.total_timesteps,
    callback=WandbA2CMetricsCallback()
)


def metric_portfolio_valuation(history):
    return round(history['portfolio_valuation', -1], 2)

env.add_metric('Portfolio Valuation', metric_portfolio_valuation)


def run_episode(env, model, initial_value=1_000):
    obs, _ = env.reset()
    portfolio_values = [float(initial_value)]
    close_prices = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        portfolio_values.append(float(info["portfolio_valuation"]))
        close_prices.append(float(info["data_close"]))

        if terminated or truncated:
            break

    metrics = env.get_metrics()

    # Scale the market price series to the same starting value as the portfolio.
    market_values = [float(initial_value)]
    market_values.extend(
        initial_value * price / close_prices[0]
        for price in close_prices
    )

    return metrics, portfolio_values, market_values


def plot_episode_curves(num_episodes, episode_curves):
    fig, axes = plt.subplots(
        num_episodes,
        1,
        figsize=(12, 3 * num_episodes),
        squeeze=False,
    )

    for episode, (portfolio_values, market_values) in enumerate(episode_curves):
        ax = axes[episode, 0]
        ax.plot(portfolio_values, label="Portfolio")
        ax.plot(market_values, label="Market (buy and hold)")
        ax.set_title(f"Evaluation episode {episode + 1}")
        ax.set_ylabel("Valuation")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[-1, 0].set_xlabel("Environment step")
    fig.tight_layout()

    return fig


def evaluate_model(env, model, num_episodes=20):
    results = []

    for episode in range(num_episodes):
        print(f"Episode {episode + 1}/{num_episodes}")

        _, portfolio_values, market_values = run_episode(env, model)

        portfolio = np.asarray(portfolio_values, dtype=float)
        market = np.asarray(market_values, dtype=float)

        portfolio_return = portfolio[-1] / portfolio[0] - 1
        market_return = market[-1] / market[0] - 1
        drawdown = portfolio / np.maximum.accumulate(portfolio) - 1

        result = {
            "portfolio_return": float(portfolio_return),
            "market_return": float(market_return),
            "excess_return": float(portfolio_return - market_return),
            "max_drawdown": float(drawdown.min()),
        }
        results.append(result)

        wandb.log({
            "eval/episode": episode + 1,
            **{f"eval/{name}": value for name, value in result.items()},
        })

    summary = {}
    for name in results[0]:
        values = np.asarray([result[name] for result in results])
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_median"] = float(np.median(values))

    summary["share_beating_market"] = float(np.mean([
        result["excess_return"] > 0 for result in results
    ]))

    for name, value in summary.items():
        print(f"{name}: {value:.2%}")

    wandb.log({
        f"eval/summary_{name}": value
        for name, value in summary.items()
    })

    return results, summary


evaluate_model(env, model, num_episodes=20)
run.finish()