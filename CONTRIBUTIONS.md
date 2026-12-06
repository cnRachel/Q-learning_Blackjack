# Team Contributions

## Laura [last name] (GitHub: ldeleon2026)
- Designed and implemented interactive mode (blackjack_rl/interactive.py, scripts/play.py)
  - Human-play CLI: before each Hit/Stand decision, shows the trained agent's
    Q(s, Hit) and Q(s, Stand), its greedy action, and the DP-optimal action
  - Fair comparison: each hand's cards are pre-drawn and saved, then the agent
    replays the same cards so human and agent results can be compared directly
  - Running scoreboard of human vs. agent reward across hands
  - --watch mode, where the trained agent plays by itself and shows each decision
  - Input validation and quit handling
- Wrote tests/test_interactive.py (9 tests, using simulated keyboard input) and
  brought the suite to 27 passing tests
- Added the Interactive mode section to the README (usage and options)
- Reviewed the final report against the rubric and checkpoint feedback and
  identified the remaining fixes (sensitivity analysis, paired CI, repo link/tag,
  contribution statement)

## Rachel [last name] (GitHub: cnRachel)
- Created and maintains the team GitHub repository
- Pushed the initial codebase (Nov 20): environment simulator (env.py), Q-learning agent (agent.py), baselines, DP optimal policy (optimal.py), offline dataset processing (dataset.py), evaluation, experiment runner and plotting, plus the original 18 tests
- Built the checkpoint demo notebook, later renamed to final_project_demo.ipynb
- Ran the final training and evaluation experiment and updated the results files and figures (Dec 4)
- Wrote and updated the README for the checkpoint and final submissions

## Will [last name]
- [e.g. DP optimal-policy reference / baselines]
- [e.g. ran training and evaluation experiments]
- [report sections]



## Shared work
- brainstorming, design review, presentation prep, worked on final report together

## Note on commit history
Most early commits were pushed from Rachel's account while the team worked together. Interactive mode commits were made by Laura. A seperate branch was implemented and merged for interactive mode.