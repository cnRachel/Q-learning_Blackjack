"""Checks for interactive mode. Each test scripts the human's typing with a
list of answers and captures everything printed, so no keyboard is needed."""
 
from collections import defaultdict
 
from blackjack_rl.interactive import (agent_action, agent_plays, ask_action, card_name,
                                      play_hand, play_session, show_cards, watch_session)
from blackjack_rl.optimal import optimal_q_table
 
Q_OPT = optimal_q_table()
 
 
def scripted(answers):
    """Return (ask, say, printed): ask() hands out the answers in order,
    say() records every line that would have been printed."""
    answers = iter(answers)
    printed = []
    return (lambda prompt="": next(answers)), printed.append, printed
 
 
def test_card_display():
    assert card_name(1) == "A" and card_name(10) == "10"
    assert show_cards([1, 6]) == "A 6 (soft 17)"
    assert show_cards([10, 6]) == "10 6 (hard 16)"
    assert show_cards([10, 6, 9]) == "10 6 9 (bust 25)"
 
 
def test_agent_action_follows_q_and_ties_go_to_stand():
    s = (16, 10, False)
    assert agent_action(s, {(s, "Hit"): -0.5, (s, "Stand"): -0.6}) == "Hit"
    assert agent_action(s, {}) == "Stand"            # untrained: tie -> Stand
 
 
def test_bad_input_is_asked_again():
    ask, say, printed = scripted(["x", "", "H"])
    assert ask_action(ask, say) == "Hit"
    assert printed.count("Please type h, s or q.") == 2
 
 
def test_human_hits_then_stands_and_wins():
    """Deal: you 10+6 = 16, dealer 10 (hole 7). You hit a 5 -> 21 and stand.
    Dealer stays on 17, so you win +1."""
    deal = [10, 6, 10, 7, 5]
    Q = defaultdict(float, {((16, 10, False), "Hit"): 0.1})   # agent says Hit at 16
    ask, say, printed = scripted(["h", "s"])
    result = play_hand(deal, Q, Q_OPT, ask, say)
    assert result == {"reward": 1, "decisions": 2, "agreed": 2}
    assert "Result: WIN (+1)" in printed
 
 
def test_natural_ends_hand_without_asking():
    """A + 10 is a natural: no question should be asked at all."""
    ask, say, printed = scripted([])          # any ask() call would fail
    assert play_hand([1, 10, 5, 6], {}, Q_OPT, ask, say)["reward"] == 1
 
 
def test_quit_mid_hand_returns_none():
    ask, say, _ = scripted(["q"])
    assert play_hand([10, 6, 10, 7, 5], {}, Q_OPT, ask, say) is None
 
 
def test_agent_replay_uses_the_same_cards():
    """Agent that always hits: 10+6 hits the 5 (21), hits again and busts on the 10."""
    always_hit = defaultdict(float, {((t, 10, False), "Hit"): 1.0 for t in range(4, 22)})
    say = lambda line: None
    assert agent_plays([10, 6, 10, 7, 5, 10], always_hit, say) == -1
 
 
def test_play_session_keeps_score():
    """Always stand, play two hands, then quit. If you always stand and the
    agent is untrained (always stands too), you agree on every decision and
    both scores must be identical, because the agent replays the same cards."""
    next_hand_answers = iter(["", "q"])                 # one more hand, then quit
 
    def ask(prompt):
        return "s" if prompt.startswith("Hit or Stand") else next(next_hand_answers)
 
    printed = []
    totals = play_session({}, Q_OPT, seed=7, ask=ask, say=printed.append)
    assert totals["hands"] == 2
    assert totals["you"] == totals["agent"]
    assert totals["agreed"] == totals["decisions"]
    assert any("Game over. Hands: 2" in line for line in printed)
 
 
def test_watch_session_never_changes_q():
    Q = {((16, 10, False), "Hit"): 0.1}
    before = dict(Q)
    total = watch_session(Q, hands=20, seed=1, say=lambda line: None)
    assert -20 <= total <= 20
    assert Q == before
 