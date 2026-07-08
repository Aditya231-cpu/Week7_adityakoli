import math
import numpy as np

class AmericanPutEnv:
    HOLD = 0
    EXERCISE = 1

    def __init__(self, S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, steps=50, seed=42):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.steps = steps
        self.rng = np.random.default_rng(seed)

        self.dt = T / steps
        self.u = math.exp(sigma * math.sqrt(self.dt))
        self.d = 1.0 / self.u
        self.p = (math.exp(r * self.dt) - self.d) / (self.u - self.d)
        self.discount = math.exp(-r * self.dt)
        self.reset()

    def _state(self):
        # Normalized features: [time_fraction, moneyness]
        return np.array([self.step / self.steps, self.spot / self.K], dtype=np.float32)

    def reset(self):
        self.step = 0
        self.spot = self.S0
        self.done = False
        return self._state()

    def step_env(self, action):
        if self.done:
            raise RuntimeError("Episode is already done. Call reset().")

        payoff = max(self.K - self.spot, 0.0)

        # Action: EXERCISE
        if action == self.EXERCISE:
            self.done = True
            return self._state(), payoff, True, {"reason": "exercise"}

        if action != self.HOLD:
            raise ValueError("action must be 0=hold or 1=exercise")

        # Risk-Neutral binomial step update
        if self.rng.random() < self.p:
            self.spot *= self.u
        else:
            self.spot *= self.d

        self.step += 1
        
        # Terminal condition: Expiry
        if self.step >= self.steps:
            self.done = True
            terminal_payoff = max(self.K - self.spot, 0.0)
            return self._state(), terminal_payoff, True, {"reason": "expiry"}

        return self._state(), 0.0, False, {"reason": "hold"}


# =====================================================================
# Unit Tests (Deliverable B.4)
# =====================================================================

def run_environment_tests():
    print("--- Running Environment Invariant Tests ---")
    
    # Test 1: Payoff must be strictly non-negative
    env = AmericanPutEnv(seed=101)
    for episode in range(50):
        state = env.reset()
        done = False
        while not done:
            action = env.rng.choice([env.HOLD, env.EXERCISE])
            _, reward, done, _ = env.step_env(action)
            assert reward >= 0.0, f"Violation: Negative reward encountered: {reward}"
    print("Test 1 Passed: Payoff is strictly non-negative under all decision paths.")

    # Test 2: Cannot step after done
    env = AmericanPutEnv(seed=102)
    env.reset()
    # Exercise immediately to terminate the episode
    _, _, done, _ = env.step_env(env.EXERCISE)
    assert done, "Episode should be terminated after exercising."
    
    try:
        env.step_env(env.HOLD)
        raise AssertionError("Violation: Environment allowed step execution post-termination.")
    except RuntimeError as e:
        print(f"Test 2 Passed: Correctly raised error after episode completion: '{e}'.")


# =====================================================================
# Five Sample Episodes (Deliverable B.5)
# =====================================================================

def run_sample_episodes():
    print("\n--- Running 5 Sample Episodes under Random Policy ---")
    env = AmericanPutEnv(seed=7) # Fixed seed for reproducibility
    
    for ep in range(1, 6):
        state = env.reset()
        done = False
        print(f"\nEpisode {ep} started. Initial state: Time fraction={state[0]:.2f}, Moneyness={state[1]:.4f} (Spot={env.spot:.2f})")
        
        while not done:
            # Random choice: HOLD (0) or EXERCISE (1)
            action = env.rng.choice([env.HOLD, env.EXERCISE])
            next_state, reward, done, info = env.step_env(action)
            
            action_name = "EXERCISE" if action == env.EXERCISE else "HOLD"
            print(f"  Step {env.step}: Action={action_name} | Spot={env.spot:.2f} | Moneyness={next_state[1]:.4f} | Reward={reward:.4f} | Done={done} ({info['reason']})")
            
            state = next_state


if __name__ == "__main__":
    run_environment_tests()
    run_sample_episodes()

import numpy as np
import matplotlib.pyplot as plt
from AmericanPutEnv import AmericanPutEnv, discretize_state

# =====================================================================
# 1. Base Policies Definitions
# =====================================================================

def evaluate_policy(env_class, policy_fn, seed=123, episodes=1000):
    env = env_class(seed=seed)
    rewards = []
    exercise_steps = []
    expiry_count = 0
    exercise_count = 0
    
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = policy_fn(state, env)
            state, reward, done, info = env.step_env(action)
            if done:
                # Present-value discounting back to step 0
                discounted_payoff = reward * (env.discount ** env.step)
                rewards.append(discounted_payoff)
                if info["reason"] == "exercise":
                    exercise_steps.append(env.step)
                    exercise_count += 1
                elif info["reason"] == "expiry":
                    expiry_count += 1
                    
    return np.array(rewards), np.array(exercise_steps), exercise_count, expiry_count

# Policies mapping
always_hold_policy = lambda s, env: env.HOLD
immediate_exercise_policy = lambda s, env: env.EXERCISE if env.step == 0 else env.HOLD
random_policy = lambda s, env: env.rng.choice([env.HOLD, env.EXERCISE])


def train_q_learning(env, episodes=300000, alpha_init=0.1, epsilon_init=0.3, n_time=20, n_money=30):
    n_actions = 2
    Q = np.zeros((n_time, n_money, n_actions), dtype=np.float64)
    
    # Prior domain knowledge: Initialize Exercise action to intrinsic value to accelerate learning
    for t in range(n_time):
        for m in range(n_money):
            m_val = 0.5 + m * (1.5 - 0.5) / n_money
            spot = m_val * env.K
            Q[t, m, env.EXERCISE] = max(env.K - spot, 0.0)

    env.rng = np.random.default_rng(42) # Set seed for reproducibility
    for episode in range(episodes):
        state = env.reset()
        done = False
        # Decay rates
        epsilon = max(0.01, epsilon_init * (1.0 - episode / episodes))
        alpha = max(0.005, alpha_init * (1.0 - episode / episodes))
        
        while not done:
            s_idx = discretize_state(state, n_time, n_money)
            if env.rng.random() < epsilon:
                action = int(env.rng.integers(0, n_actions))
            else:
                action = int(np.argmax(Q[s_idx]))
            
            next_state, reward, done, info = env.step_env(action)
            ns_idx = discretize_state(next_state, n_time, n_money)
            
            # Bellman Optimality update
            target = reward if done else reward + env.discount * np.max(Q[ns_idx])
            Q[s_idx + (action,)] += alpha * (target - Q[s_idx + (action,)])
            state = next_state
    return Q

# =====================================================================
# Main Execution, Benchmarking and Plots
# =====================================================================

if __name__ == "__main__":
    # Setup
    env_instance = AmericanPutEnv(seed=42)
    
    print("Training Tabular Q-Learning Agent (300,000 episodes)...")
    Q_table = train_q_learning(env_instance)
    
    # Create Q policy
    def q_policy_fn(state, env):
        s_idx = discretize_state(state)
        return int(np.argmax(Q_table[s_idx]))

    # Run evaluations
    hold_r, _, hold_ex, hold_exp = evaluate_policy(AmericanPutEnv, always_hold_policy)
    imm_r, _, imm_ex, imm_exp = evaluate_policy(AmericanPutEnv, immediate_exercise_policy)
    rand_r, rand_steps, rand_ex, rand_exp = evaluate_policy(AmericanPutEnv, random_policy)
    q_r, q_steps, q_ex, q_exp = evaluate_policy(AmericanPutEnv, q_policy_fn)

    # 1. Print Results Table
    print("\n" + "="*70)
    print(" POLICY COMPARISON RESULTS (1000 Episodes, S0=100, K=100)")
    print("="*70)
    print(f"Always Hold:        Avg Payoff = {hold_r.mean():.4f} | Exercise Rate = {hold_ex/1000:.4f} | Expiries = {hold_exp}")
    print(f"Immediate Exercise: Avg Payoff = {imm_r.mean():.4f} | Exercise Rate = {imm_ex/1000:.4f} | Expiries = {imm_exp}")
    print(f"Random Policy:      Avg Payoff = {rand_r.mean():.4f} | Exercise Rate = {rand_ex/1000:.4f} | Expiries = {rand_exp}")
    print(f"Trained Q-Policy:   Avg Payoff = {q_r.mean():.4f} | Exercise Rate = {q_ex/1000:.4f} | Expiries = {q_exp}")
    print("="*70)

    # 2. Textual Policy Boundary Mapping
    print("\nLearned Tabular Policy Map (X = Exercise, . = Hold):")
    n_time, n_money = 20, 30
    policy_grid = np.zeros((n_time, n_money))
    for t in range(n_time):
        for m in range(n_money):
            policy_grid[t, m] = np.argmax(Q_table[t, m])
            
    for m in reversed(range(n_money)):
        m_val = 0.5 + m * (1.5 - 0.5) / n_money
        row_chars = ["X" if policy_grid[t, m] == 1 else "." for t in range(n_time)]
        # Print representative lines for moneyness
        if m % 2 == 0:
            print(f"S/K = {m_val:.3f} | " + " ".join(row_chars))

    # =====================================================================
    # Plot Codes (Deliverable C.3)
    # =====================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot A: Exercise Steps Histogram for Nontrivial Policies
    axes[0].hist(rand_steps, bins=25, alpha=0.6, label='Random Policy', color='salmon', edgecolor='black')
    axes[0].hist(q_steps, bins=25, alpha=0.7, label='Learned Q-Policy', color='mediumseagreen', edgecolor='black')
    axes[0].set_title("Distribution of Early Exercise Steps", fontsize=12)
    axes[0].set_xlabel("Time step of exercise", fontsize=10)
    axes[0].set_ylabel("Occurrences", fontsize=10)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()

    # Plot B: Learned Q-Policy Boundary Heatmap
    # Y-axis bounds: [0.5, 1.5], X-axis bounds: [0.0, 1.0]
    heatmap = axes[1].imshow(policy_grid.T, origin='lower', extent=[0, 1, 0.5, 1.5], 
                             cmap='coolwarm', aspect='auto', alpha=0.85)
    axes[1].set_title("Learned Q-Policy Optimal Decision Regions", fontsize=12)
    axes[1].set_xlabel("Normalized Time step (t/T)", fontsize=10)
    axes[1].set_ylabel("Moneyness (S/K)", fontsize=10)
    
    # Boundary annotations
    cbar = fig.colorbar(heatmap, ax=axes[1], ticks=[0, 1])
    cbar.ax.set_yticklabels(['HOLD (Blue)', 'EXERCISE (Red)'])
    axes[1].axhline(1.0, color='black', linestyle=':', label='At-The-Money (S/K=1)')
    axes[1].legend(loc='upper right')

    plt.tight_layout()
    plt.savefig('policy_comparison_boundary.png', dpi=300)
    plt.show()