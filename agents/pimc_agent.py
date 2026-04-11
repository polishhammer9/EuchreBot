"""
Perfect Information Monte Carlo (PIMC) agent.

At each decision, samples N plausible assignments of hidden cards to
opponents ("worlds"), then for each world runs R rollouts per candidate
action using the trained policy for all players.  The action with the
highest average outcome is chosen.

This wraps any trained MaskablePPO model and can be used as a drop-in
replacement at inference time — no retraining required.

Usage:
    from agents.pimc_agent import PIMCAgent
    from sb3_contrib import MaskablePPO

    model = MaskablePPO.load("models/euchre_v7")
    agent = PIMCAgent(model, n_worlds=20, n_rollouts=3)
    action = agent.get_action(game, agent_team=0)
"""
import copy
import random
import numpy as np

from game.euchre_game import EuchreGame, Phase, N_ACTIONS
from game.card import ALL_CARDS


def _get_obs(game: EuchreGame) -> np.ndarray:
    from env.euchre_env import EuchreEnv
    env = EuchreEnv.__new__(EuchreEnv)
    env.game = game
    return env._get_obs()


class PIMCAgent:
    """
    Parameters
    ----------
    model       : MaskablePPO — the policy used for rollouts and direct decisions
    n_worlds    : int  — number of hidden-card assignments to sample per decision
    n_rollouts  : int  — number of full-game rollouts per (world, action) pair
    play_only   : bool — if True, only use MCTS during PLAY phase;
                         use direct policy for bidding/discard
    """

    def __init__(self, model, n_worlds: int = 20, n_rollouts: int = 3,
                 play_only: bool = True):
        self.model      = model
        self.n_worlds   = n_worlds
        self.n_rollouts = n_rollouts
        self.play_only  = play_only

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_action(self, game: EuchreGame, agent_team: int = 0) -> int:
        valid = game.get_valid_actions()
        if len(valid) == 1:
            return valid[0]

        # Optionally skip MCTS for non-play phases
        if self.play_only and game.phase != Phase.PLAY:
            return self._model_action(game)

        scores = {a: 0.0 for a in valid}

        for _ in range(self.n_worlds):
            world = self._sample_world(game)
            for action in valid:
                for _ in range(self.n_rollouts):
                    scores[action] += self._rollout(world, action, agent_team)

        return max(valid, key=lambda a: scores[a])

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _model_action(self, game: EuchreGame) -> int:
        obs  = _get_obs(game)
        mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
        action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        return int(action)

    def _sample_world(self, game: EuchreGame) -> EuchreGame:
        """
        Deep-copy the game and redistribute hidden cards among other players,
        respecting known hand sizes and cards already played/visible.
        """
        world = copy.deepcopy(game)
        p = game.current_player

        # Cards we can directly observe
        known = set(game.hands[p]) | set(game.played_cards)
        if game.flipped_card is not None:
            known.add(game.flipped_card)

        # Pool of cards whose location is unknown
        unknown = [c for c in ALL_CARDS if c not in known]
        random.shuffle(unknown)

        # Distribute unknown cards to other seats, preserving hand sizes
        idx = 0
        for seat in range(1, 4):
            q    = (p + seat) % 4
            size = len(game.hands[q])
            world.hands[q] = unknown[idx: idx + size]
            idx += size

        return world

    def _rollout(self, world: EuchreGame, first_action: int,
                 agent_team: int) -> float:
        """
        Copy world, apply first_action, then play to hand completion
        using the model for all players.  Returns score delta for agent_team.
        """
        game = copy.deepcopy(world)
        game.apply_action(first_action)

        while game.phase != Phase.HAND_OVER:
            obs  = _get_obs(game)
            mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
            action, _ = self.model.predict(obs, action_masks=mask,
                                           deterministic=False)
            game.apply_action(int(action))

        hd = game.hand_score_delta
        return float(hd[agent_team] - hd[1 - agent_team])
