# Stage C Amendment 18: evidence ablation (v11: image cnnv10_ens2 + evidence v8ens6)

## (1) Leakage-free DDR test (3630 images), fitted on DDR validation (2372)

| Model | QWK | Mild-DR sens | Referable sens / spec | dQWK vs M2 [95% CI] | d mild-DR sens vs M2 [95% CI] |
|---|---|---|---|---|---|
| Image only (M1) | 0.891 | 58.3% | 81.9 / 97.5 | -0.002 [-0.014, +0.009] | -14.7 [-20.2, -9.5] |
| Image + all evidence (M2, headline) | 0.894 | 73.0% | 79.4 / 98.8 | – | – |
| M2 without MA (9) | 0.886 | 69.3% | 78.1 / 98.7 | -0.008 [-0.014, -0.002] | -3.7 [-8.1, +0.6] |
| M2 without HE (9) | 0.886 | 76.7% | 77.5 / 98.9 | -0.008 [-0.014, -0.001] | +3.7 [+0.0, +7.5] |
| M2 without EX (5) | 0.894 | 72.4% | 79.6 / 98.7 | +0.001 [-0.002, +0.004] | -0.6 [-1.9, +0.0] |
| M2 without SE (5) | 0.897 | 76.7% | 80.2 / 98.8 | +0.003 [-0.003, +0.009] | +3.7 [-0.5, +8.1] |
| M2 without uncertainty (12) | 0.888 | 73.0% | 78.7 / 98.9 | -0.006 [-0.012, -0.000] | +0.0 [-4.3, +4.2] |
| M2 without vessel (4) | 0.893 | 69.9% | 78.8 / 98.6 | -0.001 [-0.006, +0.003] | -3.1 [-6.4, +0.0] |
| Image + MA only | 0.899 | 70.6% | 82.2 / 98.1 | +0.006 [-0.004, +0.015] | -2.5 [-7.2, +2.6] |
| Image + HE only | 0.905 | 58.3% | 83.0 / 97.8 | +0.011 [+0.001, +0.020] | -14.7 [-20.2, -9.5] |
| Image + EX only | 0.891 | 58.3% | 81.9 / 97.5 | -0.002 [-0.014, +0.009] | -14.7 [-20.2, -9.5] |
| Image + SE only | 0.869 | 64.4% | 75.6 / 98.5 | -0.025 [-0.035, -0.016] | -8.6 [-13.7, -3.7] |
| Image + uncertainty only | 0.890 | 69.3% | 78.6 / 98.6 | -0.004 [-0.010, +0.003] | -3.7 [-7.6, +0.0] |
| Image + vessel only | 0.893 | 63.2% | 82.5 / 98.0 | -0.001 [-0.012, +0.009] | -9.8 [-15.4, -4.7] |

## (2) Official gradable DDR test (3759 images, includes the 129 images removed from the leakage-free set)

| Model | Coverage | QWK | Accuracy | Mild-DR sens | Referable sens / spec |
|---|---|---|---|---|---|
| Image only (M1, calibrated) | 100% | 0.891 | 87.2 | 62.4% | 82.3 / 97.5 |
| Image only (M1, calibrated) | 80% | 0.958 | 94.4 | 73.8% | 90.7 / 99.4 |
| Image + evidence (M2) | 100% | 0.893 | 86.5 | 76.2% | 79.8 / 98.8 |
| Image + evidence (M2) | 80% | 0.950 | 93.2 | 82.6% | 87.4 / 99.7 |
