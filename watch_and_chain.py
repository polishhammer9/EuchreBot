"""
Watches a training log for completion, then launches the next training run.
Usage:
    python watch_and_chain.py --watch logs/train_v7.log --then <cmd>
"""
import argparse
import subprocess
import time
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--watch", required=True, help="Log file to monitor")
parser.add_argument("--then",  required=True, nargs=argparse.REMAINDER,
                    help="Command to run after completion")
args = parser.parse_args()

print(f"Watching {args.watch} for completion…")
while True:
    try:
        with open(args.watch) as f:
            content = f.read()
        if "Model saved →" in content and content.rstrip().endswith(("games", "euchred", "Euchred")):
            # eval block finished
            print(f"\n{args.watch} — training + eval complete. Launching next run…")
            break
        # Also handle case where training finished but no eval (no opponent_models)
        lines = [l for l in content.splitlines() if l.strip()]
        for i, line in enumerate(lines):
            if "Model saved →" in line:
                # Check if eval results follow
                rest = "\n".join(lines[i:])
                if "Game wins:" in rest:
                    print(f"\n{args.watch} — training + eval complete. Launching next run…")
                    sys.exit(subprocess.run(args.then).returncode)
    except FileNotFoundError:
        pass
    time.sleep(30)

subprocess.run(args.then)
