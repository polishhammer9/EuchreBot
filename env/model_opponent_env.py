"""
EuchreEnv variant where odd-seat opponents (players 1 & 3) are driven
by a pre-trained MaskablePPO model loaded from disk.
"""
import numpy as np
from game.euchre_game import Phase, N_ACTIONS
from env.euchre_env import EuchreEnv


class ModelOpponentEnv(EuchreEnv):
    def __init__(self, opponent_model_path: str, render_mode=None):
        super().__init__(render_mode=render_mode, use_rule_opponents=False)
        self._opp_model_path = opponent_model_path
        self._opp_model = None  # loaded lazily

    def _load_opp_model(self):
        if self._opp_model is None:
            from sb3_contrib import MaskablePPO
            self._opp_model = MaskablePPO.load(self._opp_model_path)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._run_model_opponents()
        obs  = self._get_obs()
        info = {"action_masks": np.array(self.game.get_action_mask(N_ACTIONS), dtype=bool)}
        return obs, info

    def step(self, action: int):
        # Parent handles the agent's action (and any resulting hand-over)
        obs, reward, terminated, truncated, info = super().step(action)

        if not terminated:
            # Advance model opponents; they may also complete a hand
            r2, hand_over2 = self._run_model_opponents()
            reward += r2
            if hand_over2:
                terminated = self._handle_hand_over()
                # If a new hand started, advance opponents for the opening bids
                if not terminated:
                    r3, _ = self._run_model_opponents()
                    reward += r3

        obs  = self._get_obs()
        info = {"action_masks": np.array(self.game.get_action_mask(N_ACTIONS), dtype=bool)}
        return obs, reward, terminated, False, info

    def _run_model_opponents(self):
        """Play all consecutive odd-seat turns with the opponent model.
        Returns (total_reward, hand_over)."""
        self._load_opp_model()
        game = self.game
        total_reward = 0.0
        agent_team   = 0

        while game.phase != Phase.HAND_OVER and game.current_player % 2 == 1:
            tricks_before = list(game.tricks_won)
            obs  = self._get_obs()
            mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
            action, _ = self._opp_model.predict(obs, action_masks=mask,
                                                 deterministic=False)
            hand_over    = game.apply_action(int(action))
            total_reward += self._step_reward(tricks_before, agent_team, hand_over)
            if hand_over:
                return total_reward, True

        return total_reward, False
