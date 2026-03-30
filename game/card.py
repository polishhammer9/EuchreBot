from enum import IntEnum
from typing import Optional


class Suit(IntEnum):
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3


class Rank(IntEnum):
    NINE = 0
    TEN = 1
    JACK = 2
    QUEEN = 3
    KING = 4
    ACE = 5


# Same-color partner suit (for left bower logic)
PARTNER_SUIT: dict[int, "Suit"] = {
    Suit.SPADES: Suit.CLUBS,
    Suit.CLUBS: Suit.SPADES,
    Suit.HEARTS: Suit.DIAMONDS,
    Suit.DIAMONDS: Suit.HEARTS,
}

SUIT_SYMBOLS = {Suit.SPADES: "\u2660", Suit.HEARTS: "\u2665", Suit.DIAMONDS: "\u2666", Suit.CLUBS: "\u2663"}
RANK_NAMES = {Rank.NINE: "9", Rank.TEN: "10", Rank.JACK: "J", Rank.QUEEN: "Q", Rank.KING: "K", Rank.ACE: "A"}
SUIT_NAMES = {Suit.SPADES: "Spades", Suit.HEARTS: "Hearts", Suit.DIAMONDS: "Diamonds", Suit.CLUBS: "Clubs"}

_RANK_ORDER = [Rank.NINE, Rank.TEN, Rank.JACK, Rank.QUEEN, Rank.KING, Rank.ACE]


class Card:
    """A single Euchre card. ID is suit*6 + rank_index (0-23)."""

    def __init__(self, suit: Suit, rank: Rank):
        self.suit = suit
        self.rank = rank
        self.id: int = int(suit) * 6 + _RANK_ORDER.index(rank)

    # ------------------------------------------------------------------
    # Trump / suit helpers
    # ------------------------------------------------------------------

    def effective_suit(self, trump: Optional[Suit]) -> Suit:
        """Left bower's effective suit is trump."""
        if trump is not None and self.rank == Rank.JACK and self.suit == PARTNER_SUIT[trump]:
            return trump
        return self.suit

    def is_right_bower(self, trump: Suit) -> bool:
        return self.rank == Rank.JACK and self.suit == trump

    def is_left_bower(self, trump: Suit) -> bool:
        return self.rank == Rank.JACK and self.suit == PARTNER_SUIT[trump]

    def is_trump(self, trump: Suit) -> bool:
        return self.effective_suit(trump) == trump

    # ------------------------------------------------------------------
    # Card strength (higher = wins)
    # ------------------------------------------------------------------

    def strength(self, trump: Optional[Suit], led_suit: Optional[Suit] = None) -> int:
        """
        Returns a numeric strength for comparison.
        Trump cards: 101-200. Led-suit non-trump: 11-20. Off-suit: 0 (can't win).
        """
        if trump is not None:
            if self.is_right_bower(trump):
                return 200
            if self.is_left_bower(trump):
                return 199
            if self.is_trump(trump):
                _trump_vals = {Rank.ACE: 106, Rank.KING: 105, Rank.QUEEN: 104,
                               Rank.TEN: 102, Rank.NINE: 101}
                return _trump_vals.get(self.rank, 100)

        if led_suit is not None and self.effective_suit(trump) == led_suit:
            _led_vals = {Rank.ACE: 20, Rank.KING: 19, Rank.QUEEN: 18,
                         Rank.JACK: 17, Rank.TEN: 16, Rank.NINE: 15}
            return _led_vals.get(self.rank, 14)

        # Off-suit discard — cannot win the trick
        return 0

    def beats(self, other: "Card", trump: Suit, led_suit: Suit) -> bool:
        return self.strength(trump, led_suit) > other.strength(trump, led_suit)

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"{RANK_NAMES[self.rank]}{SUIT_SYMBOLS[self.suit]}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Card) and self.id == other.id

    def __hash__(self) -> int:
        return self.id


# The canonical 24-card Euchre deck (consistent ordering / IDs)
ALL_CARDS: list[Card] = [Card(Suit(s), r) for s in range(4) for r in _RANK_ORDER]
_ID_TO_CARD: dict[int, Card] = {c.id: c for c in ALL_CARDS}


def make_deck() -> list[Card]:
    """Return a fresh (unshuffled) 24-card Euchre deck."""
    return list(ALL_CARDS)
