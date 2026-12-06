# Stage C Amendment 27: ICDR rule grade from lesion evidence

Validation-chosen thresholds: MA >= 2 components, HE/EX/SE >= 3, severe if >= 1 quadrants with >= 20 HE (validation QWK grades 0-3: 0.787)

## DDR test (3759 images)

- Rule grade, images with grade 0-3 (3484): QWK 0.637, accuracy 0.734; mild-DR sensitivity 0.466
- Fused model M2, all images: QWK 0.893; agreement rule = M2 (M2 <= 3): 0.770
- Refer disagreeing images (21.3%): QWK on kept 0.918, accuracy 0.892 | same number by lowest confidence: QWK 0.952, accuracy 0.935
- Error rate among referred: disagreement 0.235 vs confidence 0.395

## IDRiD grading test (external) (103 images)

- Rule grade, images with grade 0-3 (90): QWK 0.345, accuracy 0.489; mild-DR sensitivity 0.400
- Fused model M2, all images: QWK 0.454; agreement rule = M2 (M2 <= 3): 0.828
- Refer disagreeing images (16.5%): QWK on kept 0.427, accuracy 0.453 | same number by lowest confidence: QWK 0.415, accuracy 0.442
- Error rate among referred: disagreement 0.882 vs confidence 0.824

