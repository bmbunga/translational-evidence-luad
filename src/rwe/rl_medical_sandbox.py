from __future__ import annotations

import numpy as np
import pandas as pd


# ============================================================
# MINI RL MEDICAL SANDBOX
# ------------------------------------------------------------
# We simulate a very simple clinical decision process:
#
# State = (tumor_burden, toxicity)
#   tumor_burden: 0=low, 1=medium, 2=high
#   toxicity:     0=no,  1=yes
#
# Action:
#   0 = do not treat
#   1 = treat
#
# Goal:
#   Learn a policy that maximizes cumulative reward over time.
#
# Reward intuition:
#   - low tumor burden is good
#   - toxicity is bad
#   - progression to failure state is very bad
#
# We use tabular Q-learning because it is the simplest way
# to understand RL mechanics.
# ============================================================


SEED = 42
rng = np.random.default_rng(SEED)

# Discrete state space
TUMOR_STATES = [0, 1, 2]   # low, medium, high
TOX_STATES = [0, 1]        # no toxicity, toxicity

# Actions
ACTIONS = [0, 1]           # 0 = no treat, 1 = treat

# Q-learning hyperparameters
ALPHA = 0.1                # learning rate
GAMMA = 0.95               # discount factor
EPSILON = 0.15             # exploration probability

# Simulation setup
N_EPISODES = 5000
MAX_STEPS = 10


def state_to_tuple(tumor: int, tox: int) -> tuple[int, int]:
    """Represent the patient state as a tuple."""
    return (tumor, tox)


def initialize_q_table() -> dict[tuple[int, int], dict[int, float]]:
    """
    Initialize Q-values to zero for every state-action pair.

    Q[state][action] = expected long-term value of taking `action`
    in `state` and then following the learned policy.
    """
    q = {}
    for tumor in TUMOR_STATES:
        for tox in TOX_STATES:
            q[(tumor, tox)] = {0: 0.0, 1: 0.0}
    return q


def choose_action(q_table: dict, state: tuple[int, int], epsilon: float = EPSILON) -> int:
    """
    Epsilon-greedy policy:
    - with probability epsilon: explore randomly
    - otherwise: exploit best known action
    """
    if rng.uniform() < epsilon:
        return rng.choice(ACTIONS)

    q0 = q_table[state][0]
    q1 = q_table[state][1]

    if q1 > q0:
        return 1
    elif q0 > q1:
        return 0
    else:
        return rng.choice(ACTIONS)


def clinical_transition(
    state: tuple[int, int],
    action: int,
) -> tuple[tuple[int, int], float, bool]:
    """
    Simulate one clinical transition.

    Input:
      state  = (tumor_burden, toxicity)
      action = 0 (no treatment) or 1 (treatment)

    Output:
      next_state
      reward
      done  -> whether the episode ends
    """
    tumor, tox = state

    # --------------------------------------------------------
    # 1) Tumor dynamics
    # --------------------------------------------------------
    # We make a simple stochastic model:
    #
    # If action = treat:
    #   tumor burden tends to improve more often,
    #   but toxicity may increase.
    #
    # If action = no treat:
    #   toxicity is less likely,
    #   but tumor burden tends to worsen.
    # --------------------------------------------------------

    if action == 1:
        # treatment helps tumor
        if tumor == 2:  # high tumor burden
            next_tumor = rng.choice([1, 2], p=[0.60, 0.40])
        elif tumor == 1:  # medium
            next_tumor = rng.choice([0, 1, 2], p=[0.35, 0.50, 0.15])
        else:  # low
            next_tumor = rng.choice([0, 1], p=[0.80, 0.20])

        # toxicity risk under treatment
        next_tox = rng.choice([0, 1], p=[0.75, 0.25]) if tox == 0 else rng.choice([0, 1], p=[0.30, 0.70])

    else:
        # no treatment: tumor tends to worsen
        if tumor == 2:
            next_tumor = 2
        elif tumor == 1:
            next_tumor = rng.choice([1, 2], p=[0.55, 0.45])
        else:
            next_tumor = rng.choice([0, 1], p=[0.60, 0.40])

        # toxicity is less likely without treatment
        next_tox = rng.choice([0, 1], p=[0.95, 0.05]) if tox == 0 else rng.choice([0, 1], p=[0.60, 0.40])

    next_state = (int(next_tumor), int(next_tox))

    # --------------------------------------------------------
    # 2) Reward definition
    # --------------------------------------------------------
    # This is the heart of RL.
    # Reward encodes what we value clinically.
    #
    # Example:
    # - low tumor burden      => better
    # - medium tumor burden   => intermediate
    # - high tumor burden     => worse
    # - toxicity              => penalty
    #
    # We also define a terminal "bad" condition:
    # if tumor remains high with toxicity, we stop the episode.
    # --------------------------------------------------------

    # Base reward from tumor burden
    if next_tumor == 0:
        reward = 2.0
    elif next_tumor == 1:
        reward = 0.5
    else:
        reward = -2.0

    # Toxicity penalty
    if next_tox == 1:
        reward -= 1.0

    # --------------------------------------------------------
    # 3) Terminal condition
    # --------------------------------------------------------
    # If tumor burden is high AND toxicity is present,
    # we define that as a serious clinical failure state.
    # --------------------------------------------------------
    done = False
    if next_tumor == 2 and next_tox == 1:
        reward -= 5.0
        done = True

    return next_state, reward, done


def q_learning(
    n_episodes: int = N_EPISODES,
    max_steps: int = MAX_STEPS,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    epsilon: float = EPSILON,
) -> tuple[dict, pd.DataFrame]:
    """
    Run tabular Q-learning.

    Returns:
      q_table
      training_history
    """
    q_table = initialize_q_table()
    history = []

    for episode in range(n_episodes):
        # Random initial patient state
        init_tumor = rng.choice(TUMOR_STATES, p=[0.3, 0.4, 0.3])
        init_tox = 0
        state = (int(init_tumor), int(init_tox))

        total_reward = 0.0

        for step in range(max_steps):
            action = choose_action(q_table, state, epsilon=epsilon)

            next_state, reward, done = clinical_transition(state, action)
            total_reward += reward

            # Bellman update:
            #
            # Q(s,a) <- Q(s,a) + alpha * [reward + gamma * max_a' Q(s',a') - Q(s,a)]
            #
            best_next_q = max(q_table[next_state].values())
            td_target = reward + gamma * best_next_q
            td_error = td_target - q_table[state][action]

            q_table[state][action] += alpha * td_error

            state = next_state

            if done:
                break

        history.append({
            "episode": episode,
            "total_reward": total_reward,
        })

    return q_table, pd.DataFrame(history)


def derive_policy(q_table: dict) -> pd.DataFrame:
    """
    Convert Q-table into an interpretable policy:
    for each state, select the action with highest Q-value.
    """
    rows = []

    for state, action_values in q_table.items():
        best_action = max(action_values, key=action_values.get)
        rows.append({
            "tumor_burden": state[0],
            "toxicity": state[1],
            "q_no_treat": action_values[0],
            "q_treat": action_values[1],
            "best_action": best_action,
        })

    return pd.DataFrame(rows).sort_values(["tumor_burden", "toxicity"])


def evaluate_fixed_policy(
    policy_fn,
    n_patients: int = 1000,
    max_steps: int = MAX_STEPS,
) -> float:
    """
    Evaluate a fixed policy by simulation.

    policy_fn(state) -> action
    Returns average cumulative reward.
    """
    rewards = []

    for _ in range(n_patients):
        init_tumor = rng.choice(TUMOR_STATES, p=[0.3, 0.4, 0.3])
        init_tox = 0
        state = (int(init_tumor), int(init_tox))

        total_reward = 0.0

        for _ in range(max_steps):
            action = policy_fn(state)
            next_state, reward, done = clinical_transition(state, action)
            total_reward += reward
            state = next_state

            if done:
                break

        rewards.append(total_reward)

    return float(np.mean(rewards))


def make_policy_function(policy_df: pd.DataFrame):
    """
    Build a callable policy function from the learned policy table.
    """
    mapping = {
        (int(row["tumor_burden"]), int(row["toxicity"])): int(row["best_action"])
        for _, row in policy_df.iterrows()
    }

    def policy_fn(state: tuple[int, int]) -> int:
        return mapping[state]

    return policy_fn


def main() -> None:
    # --------------------------------------------------------
    # 1) Train RL agent
    # --------------------------------------------------------
    q_table, history = q_learning()

    # --------------------------------------------------------
    # 2) Derive learned policy
    # --------------------------------------------------------
    policy_df = derive_policy(q_table)
    learned_policy = make_policy_function(policy_df)

    # --------------------------------------------------------
    # 3) Define simple benchmark policies
    # --------------------------------------------------------
    def always_treat(state):
        return 1

    def never_treat(state):
        return 0

    def rule_based_policy(state):
        """
        Simple clinician-like heuristic:
        treat only if tumor burden is high
        """
        tumor, tox = state
        return 1 if tumor == 2 else 0

    # --------------------------------------------------------
    # 4) Evaluate policies
    # --------------------------------------------------------
    value_learned = evaluate_fixed_policy(learned_policy)
    value_always = evaluate_fixed_policy(always_treat)
    value_never = evaluate_fixed_policy(never_treat)
    value_rule = evaluate_fixed_policy(rule_based_policy)

    comparison = pd.DataFrame({
        "policy": ["learned_q_policy", "always_treat", "never_treat", "rule_based_high_tumor"],
        "mean_cumulative_reward": [value_learned, value_always, value_never, value_rule],
    }).sort_values("mean_cumulative_reward", ascending=False)

    # --------------------------------------------------------
    # 5) Display results
    # --------------------------------------------------------
    print("\n=== LEARNED POLICY ===")
    print(policy_df.to_string(index=False))

    print("\n=== POLICY COMPARISON ===")
    print(comparison.to_string(index=False))

    print("\n=== TRAINING HISTORY (LAST 10 EPISODES) ===")
    print(history.tail(10).to_string(index=False))

    print("\n=== MEAN TRAINING REWARD ===")
    print(history["total_reward"].mean())


if __name__ == "__main__":
    main()