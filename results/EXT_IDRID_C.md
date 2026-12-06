# Stage C Amendment 18: external test on IDRiD Disease Grading (test only)

103 images, grades: 0: 34, 1: 5, 2: 32, 3: 19, 4: 13

| Model | Coverage | QWK | Accuracy | Mild-DR sens | Referable sens / spec | Referable AUROC |
|---|---|---|---|---|---|---|
| Image only (M1, calibrated on DDR) | 100% | 0.316 | 39.8 | 20.0% | 98.4 / 12.8 | 0.888 |
| Image only (M1, calibrated on DDR) | 80% | 0.307 | 42.7 | 0.0% | 100.0 / 10.7 | 0.886 |
| Image + evidence (M2) | 100% | 0.454 | 39.8 | 40.0% | 90.6 / 41.0 | 0.892 |
| Image + evidence (M2) | 80% | 0.404 | 43.9 | 25.0% | 96.4 / 22.2 | 0.900 |

- M2 - M1: QWK +0.138 [+0.044, +0.242] | mild-DR sens +20.0 [+0.0, +66.7] | referable AUROC +0.004 [-0.015, +0.027]
