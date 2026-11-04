# CampusAI V6: Runnable Teaching Implementation of Previously Missing Features

## 1. Project Design Principles

This version builds on the CampusAI V5 delivery mission: a robot collects teaching materials from the library and delivers them to the engineering building while a support robot operates alongside it. V6 adds working implementations of constraint satisfaction (CSP), game-theoretic decision-making, space-time path planning, and noisy localization with feedback control. All these modules run within **the same mission**. The `trace_v6.json` log records state changes and algorithm outputs in chronological order.

## 2. Running the Project in VS Code on Windows

1. Extract the project ZIP file. In VS Code, **open the entire extracted folder**.
2. Install Python 3.9 or later. In the terminal, run `python -m pip install -r requirements.txt`.
3. Start the server with `python server.py`, then open `http://127.0.0.1:8765` in your browser. In the panel at the bottom labeled **“Section 8: V6”** (shown as **“八、V6”** in the Chinese interface), click the advanced mission button. You can change parameters such as the map, prior probabilities, and sensitivity, then run the mission again.
4. Alternatively, run `python mission_v6.py --seed 5` directly. This generates `trace_v6.json`.
5. To run the tests, use `python -m unittest test_v6 test_v5 test_mission -q`.

## 3. Four Main Extensions

| Module | Mathematical principle | Inputs | Outputs | Role in the mission |
|---|---|---|---|---|
| CSP | Minimum Remaining Values (MRV) variable selection, constraint checking, forward checking, and backtracking | Task names, robots, time slots, and binary constraints | Time assignments for pickup, delivery, and support | Confirms task assignments, ordering, and feasibility |
| Minimax | Chooses the action that maximizes utility under the worst-case scenario | Right-of-way priorities and light/heavy congestion costs | Best conservative priority choice and utility tree | Determines which robot is planned first |
| Space-time A* | Uses states of the form `(grid cell, time step)`; permits waiting and avoids same-cell and position-swap conflicts | Start and goal positions for two robots, map, and reserved trajectories | Target grid cell for each robot at each time step | Provides paths for the controller to follow and supports replanning when roads are blocked |
| Kalman filter + P controller | Predict-update filtering; `u = clip(Kp * (goal - x))` | Target cell, control input, and noisy position measurements | Position estimate, covariance, and control commands | Updates and displays robot states and actions |

## 4. Actual Execution Order Within One Mission

`nlp → csp_solve → minimax_priority → learning_demo + value_iteration + q_learning → plan_two_robots → controller → noisy observation → Kalman → Bayes → rule_engine → replan`

The action-observation cycle then repeats. The log also includes MDP, Q-learning, and neural-network recommendations at each step.

**Scope of the teaching implementation:** These are fully runnable **small-scale demonstration algorithms**, not production-grade implementations of every related research topic.

- **CSP:** The solver supports arbitrary finite domains and predicates checked after complete assignment. Its forward checking is appropriate for small problems; it is not an industrial scheduling system.
- **Game theory:** The game is a verifiable, finite, two-player, zero-sum minimax model. It is not a general multi-robot game that includes full beliefs, bargaining, non-zero-sum interactions, or Nash equilibria.
- **Space-time A*:** Priority-based planning checks both vertex (same-position) and edge-swap conflicts. However, **it does not guarantee global optimality or success for every solvable instance**. Conflict-Based Search (CBS) is one possible future improvement.
- **Kalman filter and P control:** The filter assumes a linear Gaussian model and simulated position sensors. The P controller sends commands to an idealized grid simulation. Real wheeled robots would also require motors, steering, dynamics, and hardware safety certification.
- **MDP, Q-learning, and neural networks:** These are recomputed during V6 execution to provide explanations and predictions. The space-time planner still determines the safe trajectories. **They are not three separate controllers simultaneously controlling physical motion.**
- **NLP:** Natural-language processing remains rule-based. “Complete” means the listed algorithms have executable implementations; it does not mean that a large language model, SLAM system, or physical robot has been built.

## 5. Suggested Undergraduate Experiments

1. Change the CSP constraint `pickup < dropoff` and observe the solver's response when the constraints become unsatisfiable.
2. Modify the game cost table so that the support robot receives priority. Check how the time-reserved trajectories change.
3. Remove the space-time A* **edge-swap conflict** check and use tests to demonstrate the potential risk of two robots swapping positions head-on.
4. Change the Kalman measurement variance `R` and observe the Kalman gain and estimated trajectory.
5. Increase the false-alarm rate, then examine the Bayesian posterior probability, number of replanning events, and final outcome.
6. Disable one module for a comparison experiment while keeping the random seed and map unchanged. **Do not assume that disabling a module will necessarily make the results worse.**

## 6. Files to Read First

- `mission_v6.py`: Follow **the execution order** to understand how data moves between modules.
- `advanced_algorithms.py`: General CSP, Minimax, time-expanded A*, and filtering/control implementations added in V6.
- `ai_algorithms.py`: Existing NLP, A*, Bayes, MDP, Q-learning, supervised learning, and neural-network algorithms.
- `test_v6.py`: Tests of verifiable properties for each algorithm.
- `mission_v2.py`, `index.html`, and `server.py`: The existing V5 teaching platform and the upgraded interface.
