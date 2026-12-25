| model | run | overrides | val_score | best_epoch | train_minutes | parameters |
|---|---|---|---|---|---|---|
| diffusion | diffusion_0 | {"diffusion.down_dims": [64, 128, 256], "diffusion.lr": 0.0003} | 0.2514 | 60 | 31.3 | 5313410 |
| diffusion | diffusion_1 | {"diffusion.down_dims": [64, 128, 256], "diffusion.lr": 0.001} | 0.2285 | 60 | 31.3 | 5313410 |
| diffusion | diffusion_2 | {"diffusion.down_dims": [128, 256, 512], "diffusion.lr": 0.0003} | 0.2425 | 60 | 79.1 | 17843138 |
| diffusion | diffusion_3 | {"diffusion.down_dims": [128, 256, 512], "diffusion.lr": 0.0001} | 0.2735 | 60 | 79.1 | 17843138 |
| gru | gru_0 | {"gru.hidden_dim": 64, "gru.lr": 0.001} | 0.4611 | 20 | 3.8 | 101378 |
| gru | gru_1 | {"gru.hidden_dim": 128, "gru.lr": 0.001} | 0.4209 | 20 | 7.1 | 233922 |
| gru | gru_2 | {"gru.hidden_dim": 256, "gru.lr": 0.001} | 0.3865 | 20 | 12.6 | 671042 |
| gru | gru_3 | {"gru.hidden_dim": 128, "gru.lr": 0.0003} | 0.542 | 20 | 8.0 | 233922 |
