| run | batch_size | epochs | temperature | head | crop_only | seed | acc_h | acc_z | train_hours |
|---|---|---|---|---|---|---|---|---|---|
| baseline_e1000_s0 | 512 | 1000 | 0.50 | nonlinear | False | 0 | 90.64 | 88.95 | 2.18 |
| baseline_e100_s0 | 512 | 100 | 0.50 | nonlinear | False | 0 | 82.54 | 78.14 | 0.21 |
| baseline_e200_s0 | 512 | 200 | 0.50 | nonlinear | False | 0 | 86.43 | 82.48 | 0.43 |
| baseline_e400_s0 | 512 | 400 | 0.50 | nonlinear | False | 0 | 89.07 | 86.28 | 0.90 |
| bs1024_e100_s0 | 1024 | 100 | 0.50 | nonlinear | False | 0 | 82.62 |  | 0.20 |
| bs1024_e200_s0 | 1024 | 200 | 0.50 | nonlinear | False | 0 | 85.56 |  | 0.39 |
| bs1024_e400_s0 | 1024 | 400 | 0.50 | nonlinear | False | 0 | 88.30 |  | 0.79 |
| bs1024_tau0.1_e200_s0 | 1024 | 200 | 0.10 | nonlinear | False | 0 | 84.95 |  | 0.39 |
| bs1024_tau1.0_e200_s0 | 1024 | 200 | 1.00 | nonlinear | False | 0 | 84.91 |  | 0.40 |
| bs256_e100_s0 | 256 | 100 | 0.50 | nonlinear | False | 0 | 82.55 |  | 0.29 |
| bs256_e200_s0 | 256 | 200 | 0.50 | nonlinear | False | 0 | 85.92 |  | 0.58 |
| bs256_e400_s0 | 256 | 400 | 0.50 | nonlinear | False | 0 | 88.86 |  | 1.15 |
| bs256_tau0.1_e200_s0 | 256 | 200 | 0.10 | nonlinear | False | 0 | 85.22 |  | 0.60 |
| bs256_tau1.0_e200_s0 | 256 | 200 | 1.00 | nonlinear | False | 0 | 84.53 |  | 0.57 |
| bs512_tau0.1_e200_s0 | 512 | 200 | 0.10 | nonlinear | False | 0 | 85.07 |  | 0.44 |
| bs512_tau1.0_e200_s0 | 512 | 200 | 1.00 | nonlinear | False | 0 | 84.54 |  | 0.42 |
| crop_only_e200_s0 | 512 | 200 | 0.50 | nonlinear | True | 0 | 62.95 |  | 0.35 |
| head_linear_e200_s0 | 512 | 200 | 0.50 | linear | False | 0 | 85.80 |  | 0.44 |
| head_none_e200_s0 | 512 | 200 | 0.50 | none | False | 0 | 84.34 |  | 0.42 |

random reference: 43.67%

supervised reference: 95.34%
