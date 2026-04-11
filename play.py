"""
Launch the Euchre GUI.

Usage examples
--------------
# Play against random/rule bots (no model needed):
    python play.py

# Play against a trained model:
    python play.py --model models/euchre_ppo

# Watch the model self-play:
    python play.py --model models/euchre_ppo --watch

# Watch with debug overlay (all cards visible + model probs):
    python play.py --model models/euchre_ppo --watch --debug

# Speed up/slow down bot moves (ms between moves):
    python play.py --delay 200

In-game controls:
  Click cards     — play or discard (your turn)
  Click buttons   — bid (your turn)
  R               — restart game
  D               — toggle debug overlay
  ESC             — quit
"""
import argparse
import os

from gui.game_gui import GameGUI


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Euchre via the GUI")
    parser.add_argument("--model",  type=str,  default=None,
                        help="Path to trained model (without .zip)")
    parser.add_argument("--watch",  action="store_true",
                        help="Watch model self-play (no human input)")
    parser.add_argument("--debug",  action="store_true",
                        help="Show debug panel (all cards + model probs)")
    parser.add_argument("--delay",   type=int,  default=600,
                        help="Milliseconds between bot moves (default 600)")
    parser.add_argument("--mcts",    action="store_true",
                        help="Wrap model with PIMC search at inference")
    parser.add_argument("--worlds",  type=int,  default=20,
                        help="PIMC: hand-assignment samples per decision (default 20)")
    parser.add_argument("--rollouts",type=int,  default=3,
                        help="PIMC: rollouts per (world, action) pair (default 3)")
    args = parser.parse_args()

    human_player = None if args.watch else 0
    gui = GameGUI(human_player=human_player, debug=args.debug)
    gui.bot_delay_ms = args.delay

    if args.model:
        model_path = args.model
        zip_path = model_path if model_path.endswith(".zip") else model_path + ".zip"
        if os.path.exists(zip_path):
            try:
                from sb3_contrib import MaskablePPO
                model = MaskablePPO.load(model_path)
                if args.mcts:
                    from agents.pimc_agent import PIMCAgent
                    model = PIMCAgent(model, n_worlds=args.worlds,
                                      n_rollouts=args.rollouts)
                    print(f"Loaded model with PIMC ({args.worlds} worlds × "
                          f"{args.rollouts} rollouts)")
                else:
                    print(f"Loaded model from {zip_path}")
                gui.set_model(model)
            except Exception as exc:
                print(f"Warning: could not load model ({exc}). Using rule-based bots.")
        else:
            print(f"Warning: model file not found at {zip_path}. Using rule-based bots.")

    print("Starting GUI…  (R=restart  D=debug  ESC=quit)")
    gui.run()


if __name__ == "__main__":
    main()
