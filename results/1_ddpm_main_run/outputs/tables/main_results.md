| method | proxy-risk rate (%) ↓ | overlap rate (%) ↓ | min separation, recorded (m) ↑ | mean |jerk| (m/s³) ↓ | progress (m) ↑ | ADE to recorded ego (m) |
|---|---|---|---|---|---|---|
| Medoid (vanilla diffusion) | 7.57 ± 0.04 | 0.47 ± 0.02 | 5.12 ± 0.00 | 22.68 ± 0.75 | 11.49 ± 0.01 | 0.37 ± 0.00 |
| Geometric filter (CV forecast) | 7.02 ± 0.08 | 0.41 ± 0.05 | 5.17 ± 0.00 | 24.68 ± 0.78 | 11.82 ± 0.02 | 0.51 ± 0.00 |
| Cost J + CV forecast (ablation) | 6.89 ± 0.04 | 0.41 ± 0.02 | 5.14 ± 0.01 | 24.79 ± 0.65 | 11.63 ± 0.02 | 0.48 ± 0.01 |
| SafeDiff: cost J + GRU forecast | 6.26 ± 0.02 | 0.16 ± 0.02 | 5.17 ± 0.00 | 24.97 ± 0.82 | 11.66 ± 0.02 | 0.48 ± 0.00 |
| Reference: recorded ego future | 5.92 ± 0.00 | 0.04 ± 0.00 | 5.16 ± 0.00 | 1.95 ± 0.00 | 11.57 ± 0.00 | 0 |
| Reference: oracle (uses recorded future) | 6.04 ± 0.03 | 0.09 ± 0.01 | 5.18 ± 0.00 | 24.95 ± 0.85 | 11.66 ± 0.02 | 0.48 ± 0.00 |
