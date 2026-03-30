"""
Simple rule-based Euchre agent.  Used as a fallback opponent in the GUI
and as a training baseline.
"""
import random
from game.euchre_game import EuchreGame, Phase
from game.card import Card, Suit, Rank, PARTNER_SUIT


class RuleBasedAgent:
    """
    Heuristic agent:
      - Bidding: order/call if you have strong trump holdings
      - Discard: throw weakest non-trump (or weakest trump if no choice)
      - Play: win the trick cheaply if possible; throw off cheaply otherwise
    """

    def get_action(self, game: EuchreGame, player: int) -> int:
        valid = game.get_valid_actions()
        phase = game.phase

        if phase == Phase.BID_ROUND1:
            return self._bid_r1(game, player, valid)
        if phase == Phase.BID_ROUND2:
            return self._bid_r2(game, player, valid)
        if phase == Phase.DISCARD:
            return self._discard(game, player, valid)
        if phase == Phase.PLAY:
            return self._play(game, player, valid)
        return valid[0]

    # ------------------------------------------------------------------

    def _trump_score(self, hand: list[Card], trump: Suit) -> int:
        """Simple measure of trump hand strength."""
        score = 0
        for c in hand:
            if c.is_right_bower(trump):
                score += 4
            elif c.is_left_bower(trump):
                score += 3
            elif c.is_trump(trump):
                if c.rank == Rank.ACE:
                    score += 2
                else:
                    score += 1
        return score

    def _bid_r1(self, game: EuchreGame, player: int, valid: list[int]) -> int:
        hand = game.hands[player]
        trump = game.flipped_card.suit
        score = self._trump_score(hand, trump)
        # If dealer, also count the flipped card
        if player == game.dealer:
            score += self._trump_score([game.flipped_card], trump)
        return 1 if score >= 3 else 0

    def _bid_r2(self, game: EuchreGame, player: int, valid: list[int]) -> int:
        hand = game.hands[player]
        best_action, best_score = 0, 0

        for action in valid:
            if action == 0:
                continue
            suit = Suit(action - 1)
            score = self._trump_score(hand, suit)
            if score > best_score:
                best_score = score
                best_action = action

        # Call if strong enough, or dealer has no choice
        if best_score >= 3:
            return best_action
        if player == game.dealer and best_action != 0:
            return best_action  # Dealer must call (stick the dealer)
        return 0

    def _discard(self, game: EuchreGame, player: int, valid: list[int]) -> int:
        hand = game.hands[game.dealer]
        trump = game.trump

        # Find weakest non-trump
        non_trump = [(i, c) for i, c in enumerate(hand) if not c.is_trump(trump)]
        if non_trump:
            return min(non_trump, key=lambda x: x[1].strength(trump))[0]

        # All trump — discard lowest trump
        return min(valid, key=lambda i: hand[i].strength(trump))

    def _play(self, game: EuchreGame, player: int, valid: list[int]) -> int:
        hand = game.hands[player]
        trump = game.trump
        led = game.led_suit

        # Leading
        if not game.current_trick:
            # Lead highest card
            return max(valid, key=lambda i: hand[i].strength(trump, led if led is not None else hand[i].effective_suit(trump)))

        # Find current trick winner
        cur_winner_p, cur_winner_c = game.current_trick[0]
        for p, c in game.current_trick[1:]:
            if c.beats(cur_winner_c, trump, led):
                cur_winner_p, cur_winner_c = p, c

        team_winning = (cur_winner_p % 2 == player % 2)

        if team_winning:
            # Let partner win; play lowest card
            return min(valid, key=lambda i: hand[i].strength(trump, led))

        # Try to win with the cheapest winning card
        winning = [i for i in valid if hand[i].beats(cur_winner_c, trump, led)]
        if winning:
            return min(winning, key=lambda i: hand[i].strength(trump, led))

        # Can't win — play lowest
        return min(valid, key=lambda i: hand[i].strength(trump, led))
