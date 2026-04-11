"""
Train (optionally resuming from a base model) then evaluate against
multiple opponent types: random, rule-based, and named models.

Example:
    python train_and_eval.py \\
        --timesteps 50000000 --envs 16 --lr 1e-4 \\
        --resume models/euchre_v3 --save models/euchre_v5 \\
        --opponent_models models/euchre_v3 models/euchre_v4 \\
        --eval_games 1000
"""
import os
import random
import argparse
from functools import partial

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

from game.euchre_game import EuchreGame, Phase, N_ACTIONS
from env.euchre_env import EuchreEnv
from env.model_opponent_env import ModelOpponentEnv
from agents.rule_agent import RuleBasedAgent
from agents.attention_extractor import CardAttentionExtractor


# ---------------------------------------------------------------------------
# Observation helper
# ---------------------------------------------------------------------------

def get_obs(game):
    env = EuchreEnv.__new__(EuchreEnv)
    env.game = game
    return env._get_obs()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model_a, opponent, n_games: int = 1000,
             label_a: str = "A", label_b: str = "B"):
    """
    model_a  = Team 0 (players 0 & 2) — always a MaskablePPO model
    opponent = Team 1 (players 1 & 3) — MaskablePPO | RuleBasedAgent | None (random)
    """
    wins   = [0, 0]
    points = [0, 0]
    euchred = [0, 0]
    marches = [0, 0]
    rule_agent = RuleBasedAgent()

    for _ in range(n_games):
        game = EuchreGame(dealer=random.randint(0, 3))
        while not game.is_game_over():
            if game.phase == Phase.HAND_OVER:
                game.start_new_hand()
                continue
            p    = game.current_player
            valid = game.get_valid_actions()
            team  = p % 2

            if team == 0:
                obs  = get_obs(game)
                mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
                action, _ = model_a.predict(obs, action_masks=mask, deterministic=True)
                action = int(action)
            elif opponent is None:
                action = random.choice(valid)
            elif isinstance(opponent, RuleBasedAgent):
                action = rule_agent.get_action(game, p)
            else:  # MaskablePPO
                obs  = get_obs(game)
                mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
                action, _ = opponent.predict(obs, action_masks=mask, deterministic=True)
                action = int(action)

            game.apply_action(action)

            if game.phase == Phase.HAND_OVER:
                makers = game.makers_team
                tricks = game.tricks_won[makers]
                if tricks < 3:
                    euchred[makers] += 1
                if tricks == 5:
                    marches[makers] += 1

        points[0] += game.scores[0]
        points[1] += game.scores[1]
        if game.scores[0] >= 10:
            wins[0] += 1
        else:
            wins[1] += 1

    print(f"\n{'='*54}")
    print(f"  {label_a} (T0)  vs  {label_b} (T1)   —  {n_games} games")
    print(f"{'='*54}")
    print(f"  Game wins:     {label_a}={wins[0]} ({wins[0]/n_games*100:.1f}%)  "
          f"{label_b}={wins[1]} ({wins[1]/n_games*100:.1f}%)")
    print(f"  Avg pts/game:  {label_a}={points[0]/n_games:.2f}  "
          f"{label_b}={points[1]/n_games:.2f}")
    print(f"  Marches (5-0): {label_a}={marches[0]}  {label_b}={marches[1]}")
    print(f"  Euchred:       {label_a}={euchred[0]}  {label_b}={euchred[1]}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _make_env_random(use_rule):
    return EuchreEnv(use_rule_opponents=use_rule)

def _make_env_model(path):
    return ModelOpponentEnv(opponent_model_path=path)


def _make_lr_schedule(lr_start: float, lr_end: float = None):
    """Return a fixed LR or a linear-decay schedule callable."""
    if lr_end is None:
        return lr_start
    def schedule(progress_remaining: float) -> float:
        # progress_remaining: 1.0 at start → 0.0 at end
        return lr_end + progress_remaining * (lr_start - lr_end)
    return schedule


def train(
    total_timesteps: int,
    n_envs: int,
    save_path: str,
    log_dir: str = "logs/",
    resume_from: str = None,
    learning_rate: float = 3e-4,
    learning_rate_end: float = None,
    opponent_models: list = None,
    model_envs_each: int = None,
    use_attention: bool = True,
):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    opponent_models = opponent_models or []

    # Model-opponent envs: use explicit count if given, else split evenly
    if model_envs_each is not None:
        n_model = model_envs_each * len(opponent_models)
        n_remaining = max(0, n_envs - n_model)
        n_rule = n_remaining // 2
        n_self = n_remaining - n_rule
        counts_model = [model_envs_each] * len(opponent_models)
    else:
        n_types   = 2 + len(opponent_models)
        base_size = n_envs // n_types
        remainder = n_envs % n_types
        counts_all = [base_size] * n_types
        for i in range(remainder):
            counts_all[i] += 1
        n_rule, n_self = counts_all[0], counts_all[1]
        counts_model = counts_all[2:]

    env_fns = (
        [partial(_make_env_random, True)  for _ in range(n_rule)] +
        [partial(_make_env_random, False) for _ in range(n_self)] +
        [partial(_make_env_model, path)
         for path, c in zip(opponent_models, counts_model)
         for _ in range(c)]
    )

    desc_parts = ([f"{n_rule} rule-based", f"{n_self} self-play"] +
                  [f"{c} vs {os.path.basename(p)}"
                   for p, c in zip(opponent_models, counts_model)])
    print(f"Environments: {' + '.join(desc_parts)}")
    lr = _make_lr_schedule(learning_rate, learning_rate_end)
    if learning_rate_end is not None:
        print(f"Learning rate: {learning_rate} → {learning_rate_end} (linear decay)")
    else:
        print(f"Learning rate: {learning_rate} (fixed)")

    try:
        env = SubprocVecEnv(env_fns)
    except Exception:
        env = DummyVecEnv(env_fns)

    try:
        import tensorboard  # noqa
        tb_log = log_dir
    except ImportError:
        tb_log = None

    if use_attention:
        policy_kwargs = dict(
            features_extractor_class=CardAttentionExtractor,
            features_extractor_kwargs=dict(
                features_dim=512, embed_dim=64, n_heads=4
            ),
            net_arch=[256, 256],
        )
        print("Policy: CardAttentionExtractor + [256, 256] MLP")
    else:
        policy_kwargs = dict(net_arch=[512, 512, 256])
        print("Policy: MLP [512, 512, 256]")

    if resume_from:
        print(f"Resuming from {resume_from}…")
        model = MaskablePPO.load(resume_from, env=env,
                                 tensorboard_log=tb_log,
                                 learning_rate=lr)
    else:
        model = MaskablePPO(
            "MlpPolicy", env, verbose=1,
            tensorboard_log=tb_log,
            learning_rate=lr,
            n_steps=2048, batch_size=512, n_epochs=10,
            gamma=0.99, gae_lambda=0.95,
            ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, 500_000 // n_envs),
        save_path=os.path.dirname(save_path) or "models",
        name_prefix=os.path.basename(save_path),
    )

    print(f"Training for {total_timesteps:,} steps across {n_envs} envs…")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_cb)
    model.save(save_path)
    print(f"\nModel saved → {save_path}.zip")
    env.close()
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps",       type=int,   default=20_000_000)
    parser.add_argument("--envs",            type=int,   default=16)
    parser.add_argument("--resume",          type=str,   default=None)
    parser.add_argument("--save",            type=str,   required=True)
    parser.add_argument("--logdir",          type=str,   default="logs/")
    parser.add_argument("--lr",              type=float, default=3e-4)
    parser.add_argument("--opponent_models", type=str,   nargs="*", default=[])
    parser.add_argument("--eval_games",      type=int,   default=1000)
    parser.add_argument("--model_envs_each", type=int,   default=None,
                        help="Envs per model opponent (rest split rule/self-play)")
    parser.add_argument("--lr_end",          type=float, default=None,
                        help="Final LR for linear decay schedule (omit for fixed LR)")
    parser.add_argument("--no_attention",    action="store_true",
                        help="Use plain MLP instead of attention extractor")
    args = parser.parse_args()

    # Train
    train(
        total_timesteps=args.timesteps,
        n_envs=args.envs,
        save_path=args.save,
        log_dir=args.logdir,
        resume_from=args.resume,
        learning_rate=args.lr,
        learning_rate_end=args.lr_end,
        opponent_models=args.opponent_models,
        model_envs_each=args.model_envs_each,
        use_attention=not args.no_attention,
    )

    # Evaluate
    new_name = os.path.basename(args.save)
    print(f"\nLoading {new_name} for evaluation…")
    v_new = MaskablePPO.load(args.save)

    opponents = [
        (None,            "random"),
        (RuleBasedAgent(), "rule-based"),
    ]
    for path in args.opponent_models:
        opponents.append((MaskablePPO.load(path), os.path.basename(path)))

    for opp, label in opponents:
        evaluate(v_new, opp, args.eval_games, label_a=new_name, label_b=label)
