# R4 pipeline verification (protocol_log 2026-12-21)

## R4a: five T-E1 images

| grade | image | default run-to-run max dp | det run-to-run max dp | default vs saved | det vs saved |
|---|---|---|---|---|---|
| 0 | 20170429230701863.jpg | 0.0e+00 | 0.0e+00 | 4.7e-06 | 4.7e-06 |
| 1 | 007-3184-100.jpg | 0.0e+00 | 0.0e+00 | 3.3e-05 | 3.0e-05 |
| 2 | 20170524102406908.jpg | 0.0e+00 | 0.0e+00 | 3.2e-04 | 3.2e-04 |
| 3 | 007-6239-300.jpg | 0.0e+00 | 0.0e+00 | 5.4e-06 | 9.7e-06 |
| 4 | 007-7047-400.jpg | 0.0e+00 | 0.0e+00 | 4.0e-05 | 3.0e-05 |

## R4b: 100 random DDR leakage-free test images (numpy default_rng(2026))

compared: 98; stopped by quality gate: 2; missing/failed: 0
max |dp| vs saved: median 2.3e-05, max 1.7e-03
within 1e-4: 82/98; within 1e-3: 97/98
same grade: 98/98; same referral decision: 98/98; max confidence difference 1.7e-03
