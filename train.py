"""
Train an RL agent to play Euchre using MaskablePPO (action masking).

v2 improvements:
  - 224-dim observation (per-player card tracking, trick history)
  - Per-trick reward shaping
  - Curriculum: half envs play against rule-based opponents, half self-play
  - Larger network: [512, 512, 256]

Usage:
    python train.py
    python train.py --timesteps 20000000 --envs 16 --save models/euchre_v2
"""
import os
import argparse
from functools import partial

from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import MaskablePPO

from env.euchre_env import EuchreEnv


def _has_tensorboard() -> bool:
    try:
        import tensorboard  # noqa: F401
        return True
    except ImportError:
        return False


def _make_env(use_rule_opponents: bool) -> EuchreEnv:
    return EuchreEnv(use_rule_opponents=use_rule_opponents)


def train(
    total_timesteps: int = 20_000_000,
    n_envs: int = 16,
    save_path: str = "models/euchre_v2",
    log_dir: str = "logs/",
    resume_from: str = None,
) -> MaskablePPO:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # Curriculum mix: first half vs rule-based opponents, second half self-play
    n_rule = n_envs // 2
    n_self = n_envs - n_rule
    env_fns = (
        [partial(_make_env, True)  for _ in range(n_rule)] +
        [partial(_make_env, False) for _ in range(n_self)]
    )
    print(f"Environments: {n_rule} vs rule-based opponents + {n_self} self-play")

    # Use SubprocVecEnv for true parallelism; fall back to DummyVecEnv if needed
    try:
        env = SubprocVecEnv(env_fns)
    except Exception:
        env = DummyVecEnv(env_fns)

    if resume_from:
        print(f"Resuming from {resume_from}…")
        model = MaskablePPO.load(resume_from, env=env,
                                 tensorboard_log=log_dir if _has_tensorboard() else None)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=log_dir if _has_tensorboard() else None,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=512,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=[512, 512, 256]),
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, 500_000 // n_envs),
        save_path=os.path.dirname(save_path) or "models",
        name_prefix=os.path.basename(save_path),
    )

    print(f"Training MaskablePPO for {total_timesteps:,} steps across {n_envs} envs…")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
    model.save(save_path)
    print(f"\nModel saved → {save_path}.zip")

    env.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=20_000_000,
                        help="Total environment steps (default: 20M)")
    parser.add_argument("--envs",      type=int, default=16,
                        help="Number of parallel environments (default: 16)")
    parser.add_argument("--save",      type=str, default="models/euchre_v2",
                        help="Output model path (without .zip)")
    parser.add_argument("--logdir",    type=str, default="logs/",
                        help="TensorBoard log directory")
    parser.add_argument("--resume",    type=str, default=None,
                        help="Path to existing model to continue training (without .zip)")
    args = parser.parse_args()

    train(args.timesteps, args.envs, args.save, args.logdir, args.resume)
