# K-Armed Bandits

## What this does
- Simulates a stationary 10-armed bandit problem.
- Uses ε-greedy action selection.
- Sweeps the required hyperparameters:
  - ε ∈ {0.0, 0.01, 0.1}
  - Q₁ ∈ {0, 5}
  - α ∈ {0.1 (constant), 1/n (sample average)}
- Logs per-step average reward, % optimal action, and cumulative regret to W&B (project defaults to `gambler-dilemma`, entity `am893120`).

## Quick start
1) Install deps:
   ```bash
   python -m pip install -r requirements.txt
   ```
2) Provide your W&B API key (needed because runs must be public and logged):
   - Easiest for this script: create a `.env` file in the repo root with  
     `WANDB_API_KEY=your_key_here`  
   - Or set it in your shell: `setx WANDB_API_KEY "<your_api_key>"` then reopen the shell.
3) Run the experiment:
   ```bash
   python bandit.py
   ```