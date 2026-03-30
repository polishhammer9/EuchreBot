"""
Core Euchre game logic — no RL, no GUI dependencies.

Players are numbered 0-3.  Teams: Team 0 = players 0 & 2, Team 1 = players 1 & 3.
Dealer rotates after each hand (increases by 1 mod 4).
"""
import random
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Optional

from game.card import Card, Suit, Rank, make_deck, SUIT_NAMES


class Phase(IntEnum):
    BID_ROUND1 = 0   # Can "order up" or pass
    BID_ROUND2 = 1   # Can call a suit or pass (dealer must call)
    DISCARD = 2      # Dealer discards one card after picking up flipped card
    PLAY = 3         # Normal trick-taking
    HAND_OVER = 4    # Hand completed, waiting for reset


@dataclass
class TrickRecord:
    winner: int
    cards: list  # list of (player_id, Card)


# ---------------------------------------------------------------------------
# Action encoding
# ---------------------------------------------------------------------------
# BID_ROUND1 : 0 = pass,   1 = order_up
# BID_ROUND2 : 0 = pass,   1 = call Spades,  2 = call Hearts,
#              3 = call Diamonds,  4 = call Clubs
# DISCARD    : 0-5  = discard hand[i]   (dealer has 6 cards after pickup)
# PLAY       : 0-4  = play hand[i]
#
# Maximum action index = 5  →  action space Discrete(6)
# ---------------------------------------------------------------------------
N_ACTIONS = 6


class EuchreGame:
    def __init__(self, dealer: int = 0):
        self.scores: list[int] = [0, 0]
        self.dealer: int = dealer
        self._deal()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _deal(self) -> None:
        deck = make_deck()
        random.shuffle(deck)

        self.hands: list[list[Card]] = [deck[i * 5:(i + 1) * 5] for i in range(4)]
        self.kitty: list[Card] = deck[20:24]
        self.flipped_card: Optional[Card] = self.kitty[0]

        self.phase: Phase = Phase.BID_ROUND1
        self.current_player: int = (self.dealer + 1) % 4

        self.trump: Optional[Suit] = None
        self.makers_team: Optional[int] = None
        self.caller: Optional[int] = None

        self.tricks_won: list[int] = [0, 0]
        self.current_trick: list[tuple[int, Card]] = []
        self.trick_leader: int = (self.dealer + 1) % 4
        self.led_suit: Optional[Suit] = None
        self.played_cards: list[Card] = []
        self.completed_tricks: list[TrickRecord] = []
        self.cards_played_by: list[list[Card]] = [[] for _ in range(4)]
        self.trick_winners: list[int] = []  # winning player per completed trick

        self.hand_score_delta: list[int] = [0, 0]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @staticmethod
    def team_of(player: int) -> int:
        return player % 2

    def get_valid_actions(self) -> list[int]:
        player = self.current_player

        if self.phase == Phase.BID_ROUND1:
            return [0, 1]

        if self.phase == Phase.BID_ROUND2:
            # Actions 1-4 map to Suit(action-1); can't call the turned-down suit
            valid = [1 + int(s) for s in Suit if s != self.flipped_card.suit]
            if player != self.dealer:
                valid = [0] + valid  # Non-dealers can pass
            return sorted(valid)

        if self.phase == Phase.DISCARD:
            return list(range(len(self.hands[self.dealer])))

        if self.phase == Phase.PLAY:
            hand = self.hands[player]
            if self.led_suit is None:
                return list(range(len(hand)))
            following = [i for i, c in enumerate(hand)
                         if c.effective_suit(self.trump) == self.led_suit]
            return following if following else list(range(len(hand)))

        return []

    def get_action_mask(self, n: int = N_ACTIONS) -> list[bool]:
        valid = set(self.get_valid_actions())
        return [i in valid for i in range(n)]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def apply_action(self, action: int) -> bool:
        """
        Apply the action for the current player.
        Returns True if the hand just ended.
        """
        player = self.current_player

        if self.phase == Phase.BID_ROUND1:
            return self._bid_r1(player, action)

        if self.phase == Phase.BID_ROUND2:
            return self._bid_r2(player, action)

        if self.phase == Phase.DISCARD:
            return self._discard(player, action)

        if self.phase == Phase.PLAY:
            return self._play(player, action)

        return False

    def _bid_r1(self, player: int, action: int) -> bool:
        if action == 1:  # Order up
            self.trump = self.flipped_card.suit
            self.makers_team = self.team_of(player)
            self.caller = player
            self.hands[self.dealer].append(self.flipped_card)
            self.flipped_card = None
            self.phase = Phase.DISCARD
            self.current_player = self.dealer
        else:  # Pass
            if player == self.dealer:
                # All four players passed — go to round 2
                self.phase = Phase.BID_ROUND2
                self.current_player = (self.dealer + 1) % 4
            else:
                self.current_player = (player + 1) % 4
        return False

    def _bid_r2(self, player: int, action: int) -> bool:
        if action == 0:  # Pass (only non-dealers can do this)
            self.current_player = (player + 1) % 4
        else:  # Call a suit
            self.trump = Suit(action - 1)
            self.makers_team = self.team_of(player)
            self.caller = player
            self.phase = Phase.PLAY
            self.current_player = (self.dealer + 1) % 4
            self.trick_leader = (self.dealer + 1) % 4
        return False

    def _discard(self, player: int, action: int) -> bool:
        self.hands[self.dealer].pop(action)
        self.phase = Phase.PLAY
        self.current_player = (self.dealer + 1) % 4
        self.trick_leader = (self.dealer + 1) % 4
        return False

    def _play(self, player: int, action: int) -> bool:
        card = self.hands[player].pop(action)

        if not self.current_trick:
            self.led_suit = card.effective_suit(self.trump)

        self.current_trick.append((player, card))
        self.played_cards.append(card)
        self.cards_played_by[player].append(card)

        if len(self.current_trick) == 4:
            return self._resolve_trick()

        self.current_player = (player + 1) % 4
        return False

    def _resolve_trick(self) -> bool:
        """Determine trick winner, update state. Returns True if hand over."""
        winner_idx = 0
        for i in range(1, 4):
            _, c = self.current_trick[i]
            _, cw = self.current_trick[winner_idx]
            if c.beats(cw, self.trump, self.led_suit):
                winner_idx = i

        winner = self.current_trick[winner_idx][0]
        self.tricks_won[self.team_of(winner)] += 1
        self.completed_tricks.append(TrickRecord(winner, list(self.current_trick)))
        self.trick_winners.append(winner)

        self.current_trick = []
        self.led_suit = None
        self.trick_leader = winner
        self.current_player = winner

        if sum(self.tricks_won) == 5:
            self._score_hand()
            self.phase = Phase.HAND_OVER
            return True

        return False

    def _score_hand(self) -> None:
        makers = self.makers_team
        defenders = 1 - makers
        tricks = self.tricks_won[makers]

        self.hand_score_delta = [0, 0]
        if tricks >= 5:
            pts = 2  # March
            self.scores[makers] += pts
            self.hand_score_delta[makers] = pts
        elif tricks >= 3:
            pts = 1
            self.scores[makers] += pts
            self.hand_score_delta[makers] = pts
        else:
            # Euchred
            self.scores[defenders] += 2
            self.hand_score_delta[defenders] = 2

    # ------------------------------------------------------------------
    # Hand / game management
    # ------------------------------------------------------------------

    def start_new_hand(self) -> None:
        self.dealer = (self.dealer + 1) % 4
        self._deal()

    def is_game_over(self) -> bool:
        return max(self.scores) >= 10

    def winning_team(self) -> Optional[int]:
        if self.scores[0] >= 10:
            return 0
        if self.scores[1] >= 10:
            return 1
        return None

    # ------------------------------------------------------------------
    # Debug
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        lines = [
            f"Phase={self.phase.name}  Player={self.current_player}  Dealer={self.dealer}",
            f"Trump={self.trump}  Makers={self.makers_team}  Scores={self.scores}",
            f"Tricks won={self.tricks_won}",
        ]
        for i, h in enumerate(self.hands):
            lines.append(f"  Hand {i}: {h}")
        if self.flipped_card:
            lines.append(f"  Flipped: {self.flipped_card}")
        if self.current_trick:
            lines.append(f"  Trick: {self.current_trick}")
        return "\n".join(lines)
