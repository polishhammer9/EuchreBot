"""
Pygame GUI for EuchreBot.

Modes
-----
  Human vs model  : human_player=0  (default)
  Watch self-play : human_player=None
  Debug overlay   : debug=True  (shows all hands + model probabilities)

Controls
--------
  Click cards to play (PLAY / DISCARD phases).
  Click buttons for bidding actions.
  R  — restart game
  D  — toggle debug overlay
  ESC — quit
"""
import pygame
import numpy as np
from typing import Optional

from game.euchre_game import EuchreGame, Phase, N_ACTIONS
from game.card import Card, Suit, SUIT_SYMBOLS, RANK_NAMES, SUIT_NAMES


def _find_unicode_font_path() -> str | None:
    """Return path to a font that can render Unicode suit symbols (♠♥♦♣)."""
    candidates = [
        "dejavusans", "dejavuserif", "freemono", "unifont", "symbola",
        "notosans", "notoserif",
    ]
    for name in candidates:
        path = pygame.font.match_font(name)
        if not path:
            continue
        try:
            f = pygame.font.Font(path, 20)
            surf = f.render("♠", True, (0, 0, 0))
            if surf.get_width() >= 12:
                return path
        except Exception:
            pass
    return None


def _make_font(path: str | None, size: int) -> pygame.font.Font:
    if path:
        return pygame.font.Font(path, size)
    return pygame.font.SysFont("Arial", size)


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
BG          = (15,  80,  15)
TABLE       = (20,  110, 20)
TABLE_EDGE  = (10,  60,  10)
CARD_BG     = (255, 253, 235)
CARD_HI     = (255, 240, 100)
CARD_BACK   = (30,  30,  160)
CARD_BACK_L = (60,  60,  200)
WHITE       = (255, 255, 255)
BLACK       = (0,   0,   0)
RED         = (210, 30,  30)
GOLD        = (255, 210, 0)
BLUE        = (40,  80,  200)
BLUE_HI     = (80,  130, 255)
GRAY        = (140, 140, 140)
LGRAY       = (210, 210, 210)
PANEL       = (10,  10,  30)

SUIT_COLORS = {
    Suit.SPADES:   BLACK,
    Suit.CLUBS:    BLACK,
    Suit.HEARTS:   RED,
    Suit.DIAMONDS: RED,
}

# ---------------------------------------------------------------------------
# Fixed card dimensions and initial window size
# ---------------------------------------------------------------------------
BASE_W, BASE_H = 1050, 720
CARD_W, CARD_H = 58, 84
OVERLAP        = 44
V_OVERLAP      = 30
DEBUG_W        = 230          # right panel width
TRICK_LINGER   = 1500         # ms to show a completed trick before clearing


class GameGUI:
    def __init__(self, human_player: Optional[int] = 0, debug: bool = False):
        pygame.init()
        pygame.display.set_caption("EuchreBot")
        self.screen = pygame.display.set_mode((BASE_W, BASE_H), pygame.RESIZABLE)
        self.clock = pygame.time.Clock()

        _ufont = _find_unicode_font_path()
        self.font_xl = _make_font(_ufont, 28)
        self.font_lg = _make_font(_ufont, 22)
        self.font_md = _make_font(_ufont, 17)
        self.font_sm = _make_font(_ufont, 13)
        self.font_xs = _make_font(_ufont, 11)

        self.human_player = human_player
        self.debug = debug
        self.model = None

        self.game = EuchreGame()
        self.action_buttons: list[tuple[pygame.Rect, int]] = []
        self.message = ""
        self.message_timer = 0
        self.waiting_for_human = False
        self.bot_delay_ms = 600
        self.last_bot_move = 0

        # Trick linger timer
        self._prev_trick_count = 0
        self._last_trick_time = 0

    # ------------------------------------------------------------------
    # Dynamic layout helpers (recomputed each frame from screen size)
    # ------------------------------------------------------------------

    @property
    def W(self) -> int:
        return self.screen.get_width()

    @property
    def H(self) -> int:
        return self.screen.get_height()

    @property
    def CX(self) -> int:
        return self.W // 2

    @property
    def CY(self) -> int:
        return self.H // 2

    @property
    def DW(self) -> int:
        """Width consumed by the debug panel (0 when hidden)."""
        return DEBUG_W if self.debug else 0

    def set_model(self, model) -> None:
        self.model = model

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        running = True
        while running:
            self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.game = EuchreGame()
                        self.message = ""
                    elif event.key == pygame.K_d:
                        self.debug = not self.debug
                elif event.type == pygame.WINDOWRESIZED:
                    # pygame 2.x resizes the surface automatically; just redraw
                    pass
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos)

            self._update()
            self._draw()
            pygame.display.flip()

        pygame.quit()

    # ------------------------------------------------------------------
    # Logic update
    # ------------------------------------------------------------------

    def _update(self) -> None:
        game = self.game

        if game.phase == Phase.HAND_OVER:
            self._handle_hand_over()
            return

        player = game.current_player
        is_human_turn = (self.human_player is not None and player == self.human_player)

        if is_human_turn:
            self.waiting_for_human = True
            return

        self.waiting_for_human = False
        now = pygame.time.get_ticks()
        if now - self.last_bot_move < self.bot_delay_ms:
            return
        self.last_bot_move = now

        action = self._bot_action(game, player)
        game.apply_action(action)

    def _handle_hand_over(self) -> None:
        if not self.message:
            d = self.game.hand_score_delta
            if d[0] > 0:
                msg = f"Team 0 scores {d[0]} point{'s' if d[0] > 1 else ''}!"
            else:
                msg = f"Team 1 scores {d[1]} point{'s' if d[1] > 1 else ''}!"
            if self.game.tricks_won[self.game.makers_team] < 3:
                msg = "Euchred!  " + msg
            self.message = msg
            self.message_timer = pygame.time.get_ticks()

        elapsed = pygame.time.get_ticks() - self.message_timer
        if elapsed > 2500:
            if self.game.is_game_over():
                self.message = f"Game over — Team {self.game.winning_team()} wins!"
                if elapsed > 5000:
                    self.game = EuchreGame()
                    self.message = ""
            else:
                self.game.start_new_hand()
                self.message = ""

    def _bot_action(self, game: EuchreGame, player: int) -> int:
        if self.model is not None:
            try:
                from agents.pimc_agent import PIMCAgent
                if isinstance(self.model, PIMCAgent):
                    agent_team = game.team_of(player)
                    return self.model.get_action(game, agent_team=agent_team)
                obs = self._get_obs()
                mask = np.array(game.get_action_mask(N_ACTIONS), dtype=bool)
                action, _ = self.model.predict(obs, action_masks=mask, deterministic=False)
                return int(action)
            except Exception:
                pass
        from agents.rule_agent import RuleBasedAgent
        return RuleBasedAgent().get_action(game, player)

    # ------------------------------------------------------------------
    # Mouse input
    # ------------------------------------------------------------------

    def _handle_click(self, pos) -> None:
        if not self.waiting_for_human:
            return

        game = self.game

        for rect, action in self.action_buttons:
            if rect.collidepoint(pos):
                game.apply_action(action)
                self.waiting_for_human = False
                return

        if game.phase in (Phase.PLAY, Phase.DISCARD):
            idx = self._card_at(pos, self.human_player)
            if idx is not None and idx in game.get_valid_actions():
                game.apply_action(idx)
                self.waiting_for_human = False

    def _card_at(self, pos, player: int) -> Optional[int]:
        for i, rect in enumerate(self._hand_rects(player, len(self.game.hands[player]))):
            if rect.collidepoint(pos):
                return i
        return None

    # ------------------------------------------------------------------
    # Observation for model
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        from env.euchre_env import EuchreEnv
        env = EuchreEnv.__new__(EuchreEnv)
        env.game = self.game
        return env._get_obs()

    # ------------------------------------------------------------------
    # Drawing — top level
    # ------------------------------------------------------------------

    def _draw(self) -> None:
        self.screen.fill(BG)
        self._draw_table()
        if self.debug:
            self._draw_kitty_debug()
        else:
            self._draw_flipped()
        self._draw_trick()
        self._draw_hands()
        self._draw_player_labels()
        # Draw all HUD text after hands so cards never cover it
        self._draw_scores()
        self._draw_trump_info()
        self._draw_trick_counts()
        self._draw_action_buttons()
        self._draw_play_prompt()
        self._draw_message()
        if self.debug:
            self._draw_debug_panel()

    # ------------------------------------------------------------------
    # HUD text helper
    # ------------------------------------------------------------------

    def _blit_hud(self, surf: pygame.Surface, x: int, y: int,
                  pad: int = 4) -> None:
        """Blit a text surface with a small dark backing rect for readability."""
        bg = pygame.Surface((surf.get_width() + pad * 2, surf.get_height() + pad * 2),
                            pygame.SRCALPHA)
        bg.fill((0, 0, 0, 160))
        self.screen.blit(bg, (x - pad, y - pad))
        self.screen.blit(surf, (x, y))

    # ------------------------------------------------------------------
    # Table / scores / trump
    # ------------------------------------------------------------------

    def _draw_table(self) -> None:
        cx, cy = self.CX, self.CY
        pygame.draw.ellipse(self.screen, TABLE,      (cx - 300, cy - 220, 600, 440))
        pygame.draw.ellipse(self.screen, TABLE_EDGE, (cx - 300, cy - 220, 600, 440), 4)

    def _draw_scores(self) -> None:
        g = self.game
        t0 = self.font_md.render(f"Team 0 (N/S): {g.scores[0]} pts", True, WHITE)
        t1 = self.font_md.render(f"Team 1 (E/W): {g.scores[1]} pts", True, WHITE)
        self._blit_hud(t0, 10, 10)
        self._blit_hud(t1, self.W - t1.get_width() - 10 - self.DW, 10)

    def _draw_trump_info(self) -> None:
        g = self.game
        cx = self.CX
        # Anchor just inside the top of the table ellipse (top edge at CY - 220)
        ROW1 = self.CY - 215
        ROW2 = ROW1 + 36
        if g.trump is None:
            txt = (f"Bid R1 — flip: {g.flipped_card}" if g.phase == Phase.BID_ROUND1
                   else "Bid R2 — call a suit" if g.phase == Phase.BID_ROUND2
                   else "")
            if txt:
                surf = self.font_lg.render(txt, True, GOLD)
                self._blit_hud(surf, cx - surf.get_width() // 2, ROW1)
        else:
            sym = SUIT_SYMBOLS[g.trump]
            col = RED if g.trump in (Suit.HEARTS, Suit.DIAMONDS) else WHITE
            surf = self.font_xl.render(f"Trump: {sym} {SUIT_NAMES[g.trump]}", True, col)
            self._blit_hud(surf, cx - surf.get_width() // 2, ROW1)
            if g.makers_team is not None:
                info = self.font_sm.render(f"(P{g.caller} called — Team {g.makers_team})", True, LGRAY)
                self._blit_hud(info, cx - info.get_width() // 2, ROW2)

    # ------------------------------------------------------------------
    # Flipped / kitty cards
    # ------------------------------------------------------------------

    def _draw_flipped(self) -> None:
        g = self.game
        if g.flipped_card is None:
            return
        rx, ry = self.CX + 160, self.CY - CARD_H // 2
        rect = pygame.Rect(rx, ry, CARD_W, CARD_H)
        self._draw_card(rect, g.flipped_card, face_up=True)
        lbl = self.font_xs.render("Kitty ↑", True, LGRAY)
        self.screen.blit(lbl, (rx + (CARD_W - lbl.get_width()) // 2, ry - 16))

    def _draw_kitty_debug(self) -> None:
        g = self.game
        cards = g.kitty
        gap = 4
        x0 = self.CX + 120
        y0 = self.CY + 130

        lbl = self.font_xs.render("Kitty (hidden)", True, LGRAY)
        self.screen.blit(lbl, (x0, y0 - 16))

        for i, card in enumerate(cards):
            rect = pygame.Rect(x0 + i * (CARD_W + gap), y0, CARD_W, CARD_H)
            self._draw_card(rect, card, face_up=True, dimmed=(i != 0))
            tag_text = "↑offered" if i == 0 else "hidden"
            tag_col  = GOLD if i == 0 else GRAY
            tag = self.font_xs.render(tag_text, True, tag_col)
            self.screen.blit(tag, (rect.x + (CARD_W - tag.get_width()) // 2, rect.bottom + 2))

    # ------------------------------------------------------------------
    # Trick display
    # ------------------------------------------------------------------

    def _trick_card_pos(self, player: int) -> tuple[int, int]:
        offsets = {0: (0, 90), 1: (-90, 0), 2: (0, -90), 3: (90, 0)}
        dx, dy = offsets[player]
        return self.CX + dx - CARD_W // 2, self.CY + dy - CARD_H // 2

    def _draw_trick(self) -> None:
        g = self.game

        # Update linger timer whenever a new trick completes
        n = len(g.completed_tricks)
        if n != self._prev_trick_count:
            self._prev_trick_count = n
            self._last_trick_time = pygame.time.get_ticks()

        # Draw active trick cards
        for p, c in g.current_trick:
            x, y = self._trick_card_pos(p)
            self._draw_card(pygame.Rect(x, y, CARD_W, CARD_H), c, face_up=True)

        # Show last completed trick only during the linger window
        linger_elapsed = pygame.time.get_ticks() - self._last_trick_time
        if g.completed_tricks and not g.current_trick and linger_elapsed < TRICK_LINGER:
            last = g.completed_tricks[-1]
            for p, c in last.cards:
                x, y = self._trick_card_pos(p)
                self._draw_card(pygame.Rect(x, y, CARD_W, CARD_H), c, face_up=True, dimmed=True)
            wx, wy = self._trick_card_pos(last.winner)
            lbl = self.font_sm.render(f"P{last.winner} wins", True, GOLD)
            self.screen.blit(lbl, (wx + (CARD_W - lbl.get_width()) // 2, wy - 16))

    def _draw_trick_counts(self) -> None:
        g = self.game
        txt = self.font_sm.render(
            f"Tricks — T0: {g.tricks_won[0]}   T1: {g.tricks_won[1]}", True, WHITE)
        # Bottom-right corner, clear of buttons (bottom-centre) and player labels
        self._blit_hud(txt, self.W - txt.get_width() - 14 - self.DW, self.H - 30)

    # ------------------------------------------------------------------
    # Hands
    # ------------------------------------------------------------------

    def _hand_rects(self, player: int, n: int) -> list[pygame.Rect]:
        if n == 0:
            return []
        cx, cy = self._hand_center(player)
        if player in (0, 2):
            total = CARD_W + (n - 1) * OVERLAP
            x0 = cx - total // 2
            return [pygame.Rect(x0 + i * OVERLAP, cy - CARD_H // 2, CARD_W, CARD_H)
                    for i in range(n)]
        else:
            total = CARD_H + (n - 1) * V_OVERLAP
            y0 = cy - total // 2
            return [pygame.Rect(cx - CARD_W // 2, y0 + i * V_OVERLAP, CARD_W, CARD_H)
                    for i in range(n)]

    def _hand_center(self, player: int) -> tuple[int, int]:
        return {
            0: (self.CX,                             self.H - 110),
            1: (85,                                  self.CY),
            2: (self.CX,                             95),
            3: (self.W - 85 - self.DW,               self.CY),
        }[player]

    def _draw_hands(self) -> None:
        g = self.game
        valid = set(g.get_valid_actions()) if self.waiting_for_human else set()

        for player in range(4):
            hand = g.hands[player]
            show_face = (player == self.human_player or self.debug
                         or g.phase == Phase.HAND_OVER)
            for i, (rect, card) in enumerate(zip(self._hand_rects(player, len(hand)), hand)):
                is_active = (show_face and self.waiting_for_human
                             and player == self.human_player
                             and g.phase in (Phase.PLAY, Phase.DISCARD)
                             and i in valid)
                hi        = is_active and g.phase == Phase.PLAY
                discard_hi = is_active and g.phase == Phase.DISCARD
                self._draw_card(rect, card if show_face else None,
                                face_up=show_face, highlighted=hi,
                                discard_hi=discard_hi)

    # ------------------------------------------------------------------
    # Player labels
    # ------------------------------------------------------------------

    def _draw_player_labels(self) -> None:
        g = self.game
        short_names = {0: "You" if self.human_player == 0 else "Bot",
                       1: "Bot", 2: "Partner" if self.human_player == 0 else "Bot", 3: "Bot"}
        if self.human_player is None:
            short_names = {i: "Bot" for i in range(4)}

        for p in range(4):
            is_cur    = (p == g.current_player and g.phase != Phase.HAND_OVER)
            is_dealer = (p == g.dealer)
            team      = p % 2

            # Build two label lines
            line1 = f"{'► ' if is_cur else ''}P{p}  {short_names[p]}  (T{team})"
            line2 = "◆ Dealer" if is_dealer else None

            col1 = GOLD  if is_cur    else LGRAY
            col2 = (255, 200, 80)   # warm amber for dealer badge

            s1 = self.font_sm.render(line1, True, col1)
            s2 = self.font_sm.render(line2, True, col2) if line2 else None

            cx, cy = self._hand_center(p)
            lh = s1.get_height()
            total_h = lh + (lh + 2 if s2 else 0)

            if p == 0:       # South — place above the hand bottom, centred
                lx = cx - s1.get_width() // 2
                ly = cy + CARD_H // 2 + 8
            elif p == 2:     # North — place below the hand top, centred
                lx = cx - s1.get_width() // 2
                ly = cy - CARD_H // 2 - 8 - total_h
            elif p == 1:     # West — place to the RIGHT of hand (toward table)
                lx = cx + CARD_W // 2 + 10
                ly = cy - total_h // 2
            else:            # East — place to the LEFT of hand (toward table), right-aligned
                lx = cx - CARD_W // 2 - 10 - max(s1.get_width(),
                                                   s2.get_width() if s2 else 0)
                ly = cy - total_h // 2

            self.screen.blit(s1, (lx, ly))
            if s2:
                self.screen.blit(s2, (lx, ly + lh + 2))

    # ------------------------------------------------------------------
    # Bid buttons
    # ------------------------------------------------------------------

    def _draw_action_buttons(self) -> None:
        self.action_buttons = []
        g = self.game

        if not self.waiting_for_human:
            return
        if g.phase not in (Phase.BID_ROUND1, Phase.BID_ROUND2):
            return

        valid = g.get_valid_actions()
        if g.phase == Phase.BID_ROUND1:
            labels = {0: "Pass", 1: "Order Up"}
        else:
            labels = {
                0: "Pass",
                1: f"{SUIT_SYMBOLS[Suit.SPADES]} Spades",
                2: f"{SUIT_SYMBOLS[Suit.HEARTS]} Hearts",
                3: f"{SUIT_SYMBOLS[Suit.DIAMONDS]} Diamonds",
                4: f"{SUIT_SYMBOLS[Suit.CLUBS]} Clubs",
            }

        btn_w, btn_h = 130, 42
        total = len(valid) * (btn_w + 10) - 10
        x0 = self.CX - total // 2
        by = self.H - 200
        mx, my = pygame.mouse.get_pos()

        for idx, action in enumerate(valid):
            rect = pygame.Rect(x0 + idx * (btn_w + 10), by, btn_w, btn_h)
            pygame.draw.rect(self.screen, BLUE_HI if rect.collidepoint(mx, my) else BLUE,
                             rect, border_radius=8)
            pygame.draw.rect(self.screen, WHITE, rect, 1, border_radius=8)

            label = labels.get(action, str(action))
            suit_col = (255, 160, 160) if any(s in label for s in ["♥", "♦"]) else WHITE
            lsurf = self.font_md.render(label, True, suit_col)
            self.screen.blit(lsurf, (rect.x + (btn_w - lsurf.get_width()) // 2,
                                     rect.y + (btn_h - lsurf.get_height()) // 2))
            self.action_buttons.append((rect, action))

        prompt = "Your turn to bid" if g.phase == Phase.BID_ROUND1 else "Call a suit (or pass)"
        psurf = self.font_sm.render(prompt, True, GOLD)
        self._blit_hud(psurf, 10, self.H - psurf.get_height() - 14)

    # ------------------------------------------------------------------
    # Play / discard prompt
    # ------------------------------------------------------------------

    def _draw_play_prompt(self) -> None:
        """Show a prompt when it's the human's turn to play or discard."""
        if not self.waiting_for_human:
            return
        g = self.game
        if g.phase == Phase.DISCARD:
            text = "Your turn — click a card to DISCARD (you picked up the flipped card)"
        elif g.phase == Phase.PLAY:
            if not g.current_trick:
                text = "Your turn — click a card to LEAD the trick"
            else:
                text = "Your turn — click a card to PLAY"
        else:
            return
        surf = self.font_sm.render(text, True, GOLD)
        self._blit_hud(surf, 10, self.H - surf.get_height() - 14)

    # ------------------------------------------------------------------
    # Message overlay
    # ------------------------------------------------------------------

    def _draw_message(self) -> None:
        if not self.message:
            return
        surf = self.font_xl.render(self.message, True, GOLD)
        px = self.CX - surf.get_width() // 2 - 12
        py = self.CY - surf.get_height() // 2 - 8
        bg = pygame.Surface((surf.get_width() + 24, surf.get_height() + 16), pygame.SRCALPHA)
        bg.fill((0, 0, 0, 180))
        self.screen.blit(bg, (px, py))
        self.screen.blit(surf, (px + 12, py + 8))

    # ------------------------------------------------------------------
    # Debug panel
    # ------------------------------------------------------------------

    def _draw_debug_panel(self) -> None:
        g = self.game
        panel_x = self.W - DEBUG_W
        pygame.draw.rect(self.screen, PANEL, pygame.Rect(panel_x, 0, DEBUG_W, self.H))
        pygame.draw.line(self.screen, GRAY, (panel_x, 0), (panel_x, self.H))

        y = 8

        def line(text, color=WHITE, font=None):
            nonlocal y
            s = (font or self.font_xs).render(text, True, color)
            self.screen.blit(s, (panel_x + 6, y))
            y += s.get_height() + 2

        line("── DEBUG ──", GOLD, self.font_sm)
        line(f"Phase:   {g.phase.name}")
        line(f"Player:  {g.current_player}")
        line(f"Dealer:  {g.dealer}")
        line(f"Trump:   {g.trump}")
        line(f"Led:     {g.led_suit}")
        line(f"Tricks:  T0={g.tricks_won[0]} T1={g.tricks_won[1]}")
        line(f"Scores:  T0={g.scores[0]} T1={g.scores[1]}")
        line(f"Makers:  Team {g.makers_team}")
        line(f"Caller:  P{g.caller}")
        line(f"Valid:   {g.get_valid_actions()}")
        y += 4
        line("── HANDS ──", GOLD, self.font_sm)
        for i, h in enumerate(g.hands):
            line(f"P{i}: {' '.join(str(c) for c in h)}")

        if self.model is not None and g.phase != Phase.HAND_OVER:
            y += 4
            line("── MODEL ──", GOLD, self.font_sm)
            try:
                obs  = self._get_obs()
                mask = np.array(g.get_action_mask(N_ACTIONS), dtype=bool)
                action, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
                line(f"Best action: {int(action)}", GOLD)
                import torch
                with torch.no_grad():
                    dist  = self.model.policy.get_distribution(
                                torch.FloatTensor(obs).unsqueeze(0))
                    probs = dist.distribution.probs.squeeze().numpy()
                for i, (p, m) in enumerate(zip(probs, mask)):
                    col = GOLD if i == int(action) else (LGRAY if m else GRAY)
                    line(f"  A{i}: {p:.3f}{'  ✓' if m else '  ✗'}", col)
            except Exception as e:
                line(f"Err: {str(e)[:28]}", RED)

    # ------------------------------------------------------------------
    # Card rendering
    # ------------------------------------------------------------------

    def _draw_card(self, rect: pygame.Rect, card: Optional[Card],
                   face_up: bool = True, highlighted: bool = False,
                   discard_hi: bool = False, dimmed: bool = False) -> None:
        if not face_up or card is None:
            pygame.draw.rect(self.screen, CARD_BACK,  rect, border_radius=5)
            pygame.draw.rect(self.screen, CARD_BACK_L, rect, 1, border_radius=5)
            pygame.draw.rect(self.screen, CARD_BACK_L, rect.inflate(-8, -8), border_radius=3)
            return

        bg = CARD_HI if highlighted else (BLUE_HI if discard_hi else CARD_BG)
        if dimmed:
            bg = tuple(max(0, c - 60) for c in bg)

        pygame.draw.rect(self.screen, bg,    rect, border_radius=5)
        pygame.draw.rect(self.screen, BLACK, rect, 1, border_radius=5)

        sc   = SUIT_COLORS[card.suit]
        rank = RANK_NAMES[card.rank]
        sym  = SUIT_SYMBOLS[card.suit]

        rs = self.font_xs.render(rank, True, sc)
        ss = self.font_xs.render(sym,  True, sc)
        self.screen.blit(rs, (rect.x + 3, rect.y + 2))
        self.screen.blit(ss, (rect.x + 3, rect.y + 13))

        cs = self.font_lg.render(sym, True, sc)
        self.screen.blit(cs, (rect.x + (rect.width  - cs.get_width())  // 2,
                               rect.y + (rect.height - cs.get_height()) // 2))

        rs2 = self.font_xs.render(rank, True, sc)
        ss2 = self.font_xs.render(sym,  True, sc)
        self.screen.blit(rs2, (rect.right - rs2.get_width()  - 3, rect.bottom - 24))
        self.screen.blit(ss2, (rect.right - ss2.get_width()  - 3, rect.bottom - 13))
