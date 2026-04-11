"""
Gymnasium environment for Euchre — v2.

Improvements over v1:
  - 224-dim observation with relative player encoding & per-player card history
  - Trick winner history (5 bits)
  - Per-trick intermediate reward shaping (+0.2 per trick won, -0.2 per trick lost)
  - Optional rule-based opponent auto-play (use_rule_opponents=True) for curriculum

Observation layout (224-dim float32, all values in [0, 1]):
  [  0: 24]  My hand (one-hot)
  [ 24: 48]  My own played cards this hand
  [ 48: 72]  Partner's played cards
  [ 72: 96]  Left opponent's played cards
  [ 96:120]  Right opponent's played cards
  [120:124]  Trump suit (one-hot, zeros if unset)
  [124:128]  Led suit this trick (one-hot, zeros if no lead yet)
  [128:152]  Flipped card (one-hot, zeros if gone)
  [152:156]  Phase (one-hot: BID_R1, BID_R2, DISCARD, PLAY)
  [156:160]  Dealer (one-hot, absolute)
  [160:164]  Current player (one-hot, absolute)
  [164:168]  Caller / trump-caller (one-hot, zeros if not yet called)
  [168]      My team tricks won / 5
  [169]      Opponent tricks won / 5
  [170]      My team score / 10
  [171]      Opponent score / 10
  [172]      My team called trump (0/1)
  [173]      Cards played so far in current trick / 4
  [174:178]  Which players have played in current trick (bitmask)
  [178:202]  Cards in current trick (one-hot union)
  [202:207]  Was each of the 5 tricks played? (mask)
  [207:212]  Did my team win each of the 5 tricks?
  [212:224]  Padding (zeros)

Action space: Discrete(6) with masking — same encoding as v1.

Reward:
  +0.2 / -0.2  per trick won / lost (intermediate)
  +N  / -N     end-of-hand score delta (N = 1 or 2)
  +0.3 / -0.3  bidding bonus: march or euchre opponent (+), get euchred (-)
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from game.euchre_game import EuchreGame, Phase, N_ACTIONS

OBS_DIM = 224
TRICK_REWARD = 0.2
BID_BONUS    = 0.3   # extra reward for decisive bidding outcomes


class EuchreEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, render_mode: str | None = None, use_rule_opponents: bool = False):
        super().__init__()
        self.render_mode = render_mode
        self.use_rule_opponents = use_rule_opponents

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self._rule_agent = None
        if use_rule_opponents:
            from agents.rule_agent import RuleBasedAgent
            self._rule_agent = RuleBasedAgent()

        self.game = EuchreGame()

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            import random
            random.seed(seed)
            np.random.seed(seed)
        self.game = EuchreGame()
        if self.use_rule_opponents:
            self._advance_opponents()
        return self._get_obs(), {}

    def step(self, action: int):
        game = self.game
        mask = game.get_action_mask(N_ACTIONS)
        if not mask[int(action)]:
            action = int(np.random.choice(game.get_valid_actions()))

        # Team of the agent acting now (0 when use_rule_opponents, varies in self-play)
        agent_team = game.team_of(game.current_player)

        total_reward = 0.0
        terminated = False

        # Agent's action
        tricks_before = list(game.tricks_won)
        hand_over = game.apply_action(int(action))
        total_reward += self._step_reward(tricks_before, agent_team, hand_over)

        if hand_over:
            terminated = self._handle_hand_over()
        elif self.use_rule_opponents:
            r, hand_over2 = self._advance_opponents(agent_team)
            total_reward += r
            if hand_over2:
                terminated = self._handle_hand_over()

        obs = self._get_obs()
        info = {"action_masks": np.array(game.get_action_mask(N_ACTIONS), dtype=bool)}

        if self.render_mode == "human":
            self.render()

        return obs, total_reward, terminated, False, info

    def action_masks(self) -> np.ndarray:
        return np.array(self.game.get_action_mask(N_ACTIONS), dtype=bool)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _advance_opponents(self, agent_team: int = 0):
        """Auto-play rule-based opponents (odd-numbered players) until it's an agent turn."""
        game = self.game
        total_reward = 0.0
        hand_over = False

        while game.phase != Phase.HAND_OVER and game.current_player % 2 == 1:
            tricks_before = list(game.tricks_won)
            opp_action = self._rule_agent.get_action(game, game.current_player)
            hand_over = game.apply_action(opp_action)
            total_reward += self._step_reward(tricks_before, agent_team, hand_over)
            if hand_over:
                break

        return total_reward, hand_over

    def _handle_hand_over(self) -> bool:
        """Start new hand if game not over; return True if game terminated."""
        game = self.game
        if game.is_game_over():
            return True
        game.start_new_hand()
        if self.use_rule_opponents:
            self._advance_opponents()
        return False

    def _step_reward(self, tricks_before: list, agent_team: int, hand_over: bool) -> float:
        game = self.game
        trick_delta = [game.tricks_won[i] - tricks_before[i] for i in range(2)]
        reward = (trick_delta[agent_team] - trick_delta[1 - agent_team]) * TRICK_REWARD
        if hand_over:
            hd = game.hand_score_delta
            reward += float(hd[agent_team] - hd[1 - agent_team])
            reward += self._bid_reward(agent_team)
        return reward

    def _bid_reward(self, agent_team: int) -> float:
        """Extra reward shaping for bidding quality at hand end."""
        game = self.game
        makers = game.makers_team
        if makers is None:
            return 0.0
        tricks = game.tricks_won[makers]
        if makers == agent_team:
            if tricks == 5:   # called and marched
                return BID_BONUS
            if tricks < 3:    # called and got euchred
                return -BID_BONUS
        else:
            if tricks < 3:    # opponent called, agent euchred them
                return BID_BONUS
        return 0.0

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        game = self.game
        p = game.current_player
        pt = game.team_of(p)

        # Relative player seats
        partner    = (p + 2) % 4
        left_opp   = (p + 1) % 4
        right_opp  = (p + 3) % 4

        # [0:24] My hand
        for card in game.hands[p]:
            obs[card.id] = 1.0

        # [24:48] My played cards
        for card in game.cards_played_by[p]:
            obs[24 + card.id] = 1.0

        # [48:72] Partner's played cards
        for card in game.cards_played_by[partner]:
            obs[48 + card.id] = 1.0

        # [72:96] Left opp's played cards
        for card in game.cards_played_by[left_opp]:
            obs[72 + card.id] = 1.0

        # [96:120] Right opp's played cards
        for card in game.cards_played_by[right_opp]:
            obs[96 + card.id] = 1.0

        # [120:124] Trump
        if game.trump is not None:
            obs[120 + int(game.trump)] = 1.0

        # [124:128] Led suit
        if game.led_suit is not None:
            obs[124 + int(game.led_suit)] = 1.0

        # [128:152] Flipped card
        if game.flipped_card is not None:
            obs[128 + game.flipped_card.id] = 1.0

        # [152:156] Phase
        phase_idx = {Phase.BID_ROUND1: 152, Phase.BID_ROUND2: 153,
                     Phase.DISCARD: 154, Phase.PLAY: 155}
        if game.phase in phase_idx:
            obs[phase_idx[game.phase]] = 1.0

        # [156:160] Dealer — relative: 0=me, 1=left_opp, 2=partner, 3=right_opp
        obs[156 + (game.dealer - p) % 4] = 1.0

        # [160:164] Current player — always me (index 0); kept for layout consistency
        obs[160] = 1.0

        # [164:168] Caller — relative seat same as dealer encoding
        if game.caller is not None:
            obs[164 + (game.caller - p) % 4] = 1.0

        # [168:172] Tricks / scores
        obs[168] = game.tricks_won[pt] / 5.0
        obs[169] = game.tricks_won[1 - pt] / 5.0
        obs[170] = game.scores[pt] / 10.0
        obs[171] = game.scores[1 - pt] / 10.0

        # [172] My team called trump
        if game.makers_team is not None:
            obs[172] = 1.0 if game.makers_team == pt else 0.0

        # [173] Trick progress
        obs[173] = len(game.current_trick) / 4.0

        # [174:178] Who played in current trick — relative seat
        for cp, _ in game.current_trick:
            obs[174 + (cp - p) % 4] = 1.0

        # [178:202] Cards in current trick
        for _, card in game.current_trick:
            obs[178 + card.id] = 1.0

        # [202:207] Trick played mask; [207:212] My team won trick i
        for i, winner in enumerate(game.trick_winners):
            obs[202 + i] = 1.0
            if game.team_of(winner) == pt:
                obs[207 + i] = 1.0

        # [212:224] Padding (zeros)

        return obs

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode in ("human", "ansi"):
            g = self.game
            print(f"\n[Phase={g.phase.name} | P={g.current_player} | "
                  f"Trump={g.trump} | Scores={g.scores}]")
            for i, h in enumerate(g.hands):
                print(f"  P{i}{'◄' if i==g.current_player else ' '}: {h}")
            if g.current_trick:
                print(f"  Trick: {g.current_trick}")
