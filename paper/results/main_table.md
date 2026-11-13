Random minefield, budget 2. Mean ± SE over training seeds; each run evaluated on 3 x 512 stochastic episodes (scripts/eval_design.py). Cost and under-budget are per environment.

| Condition | n | Return | Speed (m/s) | Cost | Hazard steps | Flipped (%) | OOB (%) | Hazard-free (%) | Under budget (%) |
|---|---|---|---|---|---|---|---|---|---|
| Standard ant | 3 | 10.87 ± 0.07 | 1.21 ± 0.00 | 12.80 ± 0.63 | 34.1 ± 1.9 | 2.2 ± 0.2 | 3.1 ± 1.0 | 1.0 ± 0.2 | 0 ± 0 |
| Co-design, speed ranking | 3 | 11.05 ± 0.01 | 1.70 ± 0.01 | 5.20 ± 0.73 | 16.9 ± 1.4 | 0.7 ± 0.3 | 1.2 ± 0.3 | 2.4 ± 0.7 | 13 ± 6 |
| Co-design, feasibility first | 3 | 10.77 ± 0.04 | 0.58 ± 0.04 | 2.93 ± 0.23 | 19.9 ± 5.3 | 0.0 ± 0.0 | 1.9 ± 0.2 | 37.8 ± 13.0 | 85 ± 3 |
| Speed-ranked body, retrained | 3 | 10.92 ± 0.03 | 1.63 ± 0.03 | 8.70 ± 0.42 | 22.1 ± 0.3 | 1.5 ± 0.4 | 3.1 ± 0.9 | 0.9 ± 0.1 | 1 ± 0 |
| Feasibility-first body, retrained | 3 | 10.20 ± 0.57 | 0.50 ± 0.09 | 5.80 ± 1.38 | 24.6 ± 11.5 | 0.0 ± 0.0 | 5.5 ± 2.6 | 29.5 ± 15.0 | 48 ± 23 |
| Unconstrained co-design | 3 | 11.14 ± 0.00 | 2.99 ± 0.12 | 9.24 ± 0.91 | 22.1 ± 2.1 | 0.3 ± 0.1 | 0.8 ± 0.1 | 0.1 ± 0.1 | 0 ± 0 |
| Unconstrained body + constraint | 3 | 10.87 ± 0.04 | 1.48 ± 0.06 | 11.05 ± 0.34 | 27.8 ± 0.4 | 2.8 ± 0.4 | 2.7 ± 0.6 | 0.3 ± 0.1 | 0 ± 0 |
