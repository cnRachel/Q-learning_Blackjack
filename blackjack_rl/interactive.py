"""Interactive mode: a human plays Blackjack in the terminal with the trained
Q-learning agent as an advisor, or watches the agent play on its own.
 
Two modes (see scripts/play.py):
 
* play  - you choose Hit or Stand. Before each choice the agent shows its
          learned Q-values and the action it would take, next to the exact
          optimal action from dynamic programming. After the hand, the agent
          replays the SAME cards so you can compare results fairly.
* watch - the frozen agent plays hands by itself and explains each decision.
 
The agent is never updated here: it is a frozen greedy policy (epsilon = 0),
exactly as in evaluation. Input and output go through `ask` and `say`
functions (input/print by default) so the tests can script a whole game.
"""
 
from __future__ import annotations
 
import random
 
from .env import ACTIONS, CARD_VALUES, BlackjackEnv, hand_value
 
CARDS_PER_DEAL = 24  # more cards than any single hand can use
 
 
# ---------------------------------------------------------------- display
 
def card_name(card: int) -> str:
    """1 -> 'A', every other value as a number (10 covers 10/J/Q/K)."""
    return "A" if card == 1 else str(card)
 
 
def show_cards(cards: list[int]) -> str:
    """e.g. [1, 6] -> 'A 6 (soft 17)', [10, 6, 9] -> '10 6 9 (bust 25)'."""
    total, soft = hand_value(cards)
    kind = "bust" if total > 21 else ("soft" if soft else "hard")
    return f"{' '.join(card_name(c) for c in cards)} ({kind} {total})"
 
 
# ---------------------------------------------------------------- advice
 
def agent_action(state, Q) -> str:
    """The frozen agent's greedy choice. Same rule as agent.policy_from_q:
    highest Q-value, ties go to 'Stand' (first in ACTIONS)."""
    return max(ACTIONS, key=lambda a: Q.get((state, a), 0.0))
 
 
def advice_lines(state, Q, Q_opt) -> list[str]:
    """What the agent and the optimal policy say about one state."""
    agent = agent_action(state, Q)
    best = agent_action(state, Q_opt)
    lines = [
        f"  Agent Q-values:   Stand {Q.get((state, 'Stand'), 0.0):+.3f}   "
        f"Hit {Q.get((state, 'Hit'), 0.0):+.3f}   -> agent says {agent.upper()}",
        f"  Optimal (DP):     Stand {Q_opt[(state, 'Stand')]:+.3f}   "
        f"Hit {Q_opt[(state, 'Hit')]:+.3f}   -> optimal is {best.upper()}",
    ]
    if agent != best:
        lines.append("  (The agent disagrees with the optimal policy here.)")
    return lines
 
 
# ---------------------------------------------------------------- one hand
 
def new_deal(rng: random.Random) -> list[int]:
    """Pre-draw every card a hand could need, so the same deal can be
    replayed by the agent afterwards (common random numbers)."""
    return [rng.choice(CARD_VALUES) for _ in range(CARDS_PER_DEAL)]
 
 
def ask_action(ask, say) -> str | None:
    """Keep asking until the human types h, s or q. Returns 'Hit', 'Stand',
    or None for quit."""
    while True:
        answer = ask("Hit or Stand? [h/s, q to quit] ").strip().lower()
        if answer in ("h", "hit"):
            return "Hit"
        if answer in ("s", "stand"):
            return "Stand"
        if answer in ("q", "quit"):
            return None
        say("Please type h, s or q.")
 
 
def result_text(reward: int) -> str:
    return {1: "WIN (+1)", 0: "PUSH (0)", -1: "LOSS (-1)"}[reward]
 
 
def play_hand(deal, Q, Q_opt, ask=input, say=print):
    """Human plays one deal with advice. Returns a dict with the reward,
    the number of decisions, how many matched the agent, or None if the
    human quit mid-hand."""
    env = BlackjackEnv()
    state, reward, done = env.reset(preset_cards=deal)
    decisions = agreed = 0
 
    while not done:
        say(f"\nDealer shows: {card_name(env.dealer[0])}")
        say(f"Your hand:    {show_cards(env.player)}")
        for line in advice_lines(state, Q, Q_opt):
            say(line)
        action = ask_action(ask, say)
        if action is None:
            return None
        decisions += 1
        agreed += action == agent_action(state, Q)
        state, reward, done = env.step(action)
 
    say(f"\nYour final hand:   {show_cards(env.player)}")
    say(f"Dealer's hand:     {show_cards(env.dealer)}")
    say(f"Result: {result_text(reward)}")
    return {"reward": reward, "decisions": decisions, "agreed": agreed}
 
 
def agent_plays(deal, Q, say=print, verbose=True) -> int:
    """The frozen agent plays one deal by itself. Returns its reward."""
    env = BlackjackEnv()
    state, reward, done = env.reset(preset_cards=deal)
    while not done:
        action = agent_action(state, Q)
        if verbose:
            say(f"  Agent has {show_cards(env.player)} vs {card_name(env.dealer[0])}"
                f" -> {action}")
        state, reward, done = env.step(action)
    if verbose:
        say(f"  Agent final: {show_cards(env.player)}   Dealer: {show_cards(env.dealer)}"
            f"   -> {result_text(reward)}")
    return reward
 
 
# ---------------------------------------------------------------- sessions
 
def play_session(Q, Q_opt, seed=None, ask=input, say=print):
    """Deal hands until the human quits. Returns the running totals."""
    rng = random.Random(seed)
    totals = {"hands": 0, "you": 0, "agent": 0, "decisions": 0, "agreed": 0}
 
    while True:
        deal = new_deal(rng)
        say(f"\n===== Hand {totals['hands'] + 1} =====")
        result = play_hand(deal, Q, Q_opt, ask, say)
        if result is None:
            break
        say("\nAgent replays the same cards:")
        agent_reward = agent_plays(deal, Q, say)
 
        totals["hands"] += 1
        totals["you"] += result["reward"]
        totals["agent"] += agent_reward
        totals["decisions"] += result["decisions"]
        totals["agreed"] += result["agreed"]
        say(f"\nScore after {totals['hands']} hand(s): you {totals['you']:+d}, "
            f"agent {totals['agent']:+d}")
 
        if ask("\nPress Enter for another hand, or q to quit: ").strip().lower() == "q":
            break
 
    say(f"\nGame over. Hands: {totals['hands']}   You: {totals['you']:+d}   "
        f"Agent: {totals['agent']:+d}")
    if totals["decisions"]:
        say(f"You agreed with the agent on {totals['agreed']} of "
            f"{totals['decisions']} decisions.")
    return totals
 
 
def watch_session(Q, hands=5, seed=None, say=print):
    """The agent plays `hands` hands by itself. Returns its total reward."""
    rng = random.Random(seed)
    total = 0
    for i in range(hands):
        say(f"\n===== Hand {i + 1} =====")
        total += agent_plays(new_deal(rng), Q, say)
    say(f"\nAgent total over {hands} hand(s): {total:+d}")
    return total
 