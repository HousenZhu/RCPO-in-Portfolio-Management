# V4.2 daily Nasdaq-100 evaluation

- [Figure 1: training validation](figure_1_credit_learning.pdf)
- [Rollout ablation: validation](rollout_ablation/rollout_ablation_learning.pdf)
- [Rollout ablation: best-return holdout](rollout_ablation/best_return/rollout_ablation_holdout.pdf)
- [Rollout ablation: feasibility-selected holdout](rollout_ablation/best_feasible/rollout_ablation_holdout.pdf)
- [Main HMM results](best_return/average_seeds/table_1_hmm_holdout.csv)

Figure 1 uses the 20-path training validation log, not checkpoint replays. Points are spaced by 2,000 updates (4.096M transitions in the main figures). The log has no pre-training observation, so the figure shows 30 points from 2,000 through 60,000 with no artificial update-zero point. Its risk panel subtracts the common benchmark-derived allowance from logged drawdown cost (not the soft baseline's combined allocation and drawdown cost). Figure 1 intervals bootstrap only training seeds.

Section 9 validation history uses every logged validation point, including the first update and the regular 200-update cadence.

HMM holdout intervals use 5,000 bootstrap replicates over training seeds and the shared anchor blocks. The 2021 replay is one market path and has no confidence intervals. Feasibility-selected panels reuse PPO's best-return checkpoint, as in V4.1. Ablations are paired to their own controls by seed and market; training curves use matched updates, not matched transitions.
