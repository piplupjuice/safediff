| method | proxy-risk rate (%) ↓ | overlap rate (%) ↓ | min separation, recorded (m) ↑ | mean |jerk| (m/s³) ↓ | progress (m) ↑ | ADE to recorded ego (m) |
|---|---|---|---|---|---|---|
| Medoid (vanilla diffusion) | 7.75 ± 0.04 | 0.57 ± 0.09 | 5.11 ± 0.00 | 25.76 ± 0.72 | 11.49 ± 0.01 | 0.39 ± 0.00 |
| Geometric filter (CV forecast) | 7.14 ± 0.13 | 0.43 ± 0.05 | 5.17 ± 0.00 | 27.72 ± 0.67 | 11.84 ± 0.01 | 0.53 ± 0.00 |
| Cost J + CV forecast (ablation) | 7.00 ± 0.11 | 0.45 ± 0.05 | 5.15 ± 0.00 | 28.12 ± 0.78 | 11.68 ± 0.02 | 0.51 ± 0.00 |
| SafeDiff: cost J + GRU forecast | 6.32 ± 0.10 | 0.17 ± 0.01 | 5.17 ± 0.00 | 28.05 ± 0.75 | 11.68 ± 0.01 | 0.50 ± 0.00 |
| Reference: recorded ego future | 5.92 ± 0.00 | 0.04 ± 0.00 | 5.16 ± 0.00 | 1.95 ± 0.00 | 11.57 ± 0.00 | 0 |
| Reference: oracle (uses recorded future) | 6.08 ± 0.07 | 0.09 ± 0.01 | 5.18 ± 0.00 | 28.04 ± 0.74 | 11.68 ± 0.01 | 0.50 ± 0.00 |
