"""Interactive mode: play Blackjack against the dealer with the trained agent
as your advisor, or watch the agent play.
 
    python scripts/play.py                     # you play, agent advises
    python scripts/play.py --watch --hands 10  # agent plays 10 hands
    python scripts/play.py --episodes 50000    # faster start, weaker agent
 
The agent is trained fresh at start-up with the project's CONFIG settings
(same seed, so it is the same Q-table as in the report).
"""
 
import argparse
import sys
from pathlib import Path
 
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
 
from blackjack_rl.agent import train_q_learning  # noqa: E402
from blackjack_rl.experiment import CONFIG  # noqa: E402
from blackjack_rl.interactive import play_session, watch_session  # noqa: E402
from blackjack_rl.optimal import optimal_q_table  # noqa: E402
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true", help="let the agent play by itself")
    parser.add_argument("--hands", type=int, default=5, help="hands to watch (with --watch)")
    parser.add_argument("--episodes", type=int, default=CONFIG["episodes"],
                        help="training episodes (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for the dealt cards (default: different every run)")
    args = parser.parse_args()
 
    print(f"Training the agent on {args.episodes:,} hands...")
    Q, _ = train_q_learning(
        episodes=args.episodes, alpha=CONFIG["alpha"], gamma=CONFIG["gamma"],
        eps_start=CONFIG["eps_start"], eps_end=CONFIG["eps_end"], seed=CONFIG["train_seed"],
    )
    print("Done.")
 
    if args.watch:
        watch_session(Q, hands=args.hands, seed=args.seed)
    else:
        try:
            play_session(Q, optimal_q_table(), seed=args.seed)
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
 
 
if __name__ == "__main__":
    main()
 