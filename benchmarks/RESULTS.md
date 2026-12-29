# Benchmarks: pyroxide vs numpyro

Machine: Apple M4 Max, Darwin 25.5.0. Single chain, CPU, float64 in both libraries.

`time` is wall-clock for warmup + sampling, median over repeats. numpyro `time` includes XLA compilation of the
sampler for that model; `cached` is a second run reusing the compiled program. `ESS/s` uses the minimum effective
sample size over all parameters divided by the (uncached) wall time.

| model | algo | warmup/samples (×walkers) | pyroxide time (s) | numpyro time (s) | numpyro cached (s) | speedup vs numpyro | speedup vs cached | pyroxide min ESS | numpyro min ESS | pyroxide ESS/s | numpyro ESS/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseball | nuts | 1000/1000 | 0.045 | 0.713 | 0.684 | 15.9x | 15.3x | 51 | 72 | 836 | 48 |
| eight_schools | nuts | 1000/1000 | 0.016 | 0.616 | 0.610 | 38.2x | 37.9x | 747 | 806 | 42247 | 1138 |
| funnel | nuts | 1000/1000 | 0.008 | 0.527 | 0.528 | 65.8x | 66.0x | 539 | 443 | 68752 | 733 |
| gauss | nuts | 1000/1000 | 0.038 | 0.455 | 0.435 | 12.0x | 11.5x | 833 | 892 | 21956 | 1758 |
| hier | nuts | 1000/1000 | 0.636 | 1.190 | 1.164 | 1.9x | 1.8x | 758 | 1101 | 1208 | 696 |
| logreg | nuts | 1000/1000 | 0.226 | 0.628 | 0.617 | 2.8x | 2.7x | 280 | 246 | 1218 | 296 |
| baseball | mams | 1000/1000 | 0.125 | 1.515 | 1.533 | 12.2x | 12.3x | 80 | 69 | 705 | 46 |
| eight_schools | mams | 1000/1000 | 0.007 | 1.143 | 1.146 | 163.3x | 163.7x | 67 | 80 | 9175 | 43 |
| funnel | mams | 1000/1000 | 0.003 | 0.990 | 0.978 | 380.6x | 376.2x | 76 | 60 | 26854 | 51 |
| gauss | mams | 1000/1000 | 0.007 | 0.931 | 0.934 | 133.0x | 133.5x | 294 | 297 | 42269 | 321 |
| hier | mams | 1000/1000 | 3.295 | 3.811 | 3.658 | 1.2x | 1.1x | 408 | 470 | 124 | 117 |
| logreg | mams | 1000/1000 | 0.225 | 1.110 | 1.107 | 4.9x | 4.9x | 492 | 548 | 2188 | 371 |
| baseball | barker | 2000/4000 | 0.015 | 0.432 | 0.437 | 29.8x | 30.2x | 32 | 29 | 2209 | 20 |
| eight_schools | barker | 2000/4000 | 0.009 | 0.392 | 0.368 | 41.3x | 38.7x | 219 | 193 | 23457 | 234 |
| funnel | barker | 2000/4000 | 0.007 | 0.311 | 0.311 | 43.9x | 43.8x | 416 | 350 | 55667 | 575 |
| gauss | barker | 2000/4000 | 0.031 | 0.298 | 0.303 | 9.5x | 9.7x | 84 | 52 | 2683 | 178 |
| hier | barker | 2000/4000 | 0.228 | 0.738 | 0.719 | 3.2x | 3.2x | 72 | 46 | 317 | 63 |
| logreg | barker | 2000/4000 | 0.089 | 0.327 | 0.327 | 3.7x | 3.7x | 118 | 83 | 1327 | 201 |
| baseball | hmc | 1000/1000 | 0.139 | 0.424 | 0.415 | 3.0x | 3.0x | 29 | 46 | 218 | 107 |
| eight_schools | hmc | 1000/1000 | 0.037 | 0.330 | 0.339 | 9.0x | 9.2x | 17 | 27 | 454 | 52 |
| funnel | hmc | 1000/1000 | 0.008 | 0.306 | 0.277 | 39.8x | 35.9x | 5 | 6 | 560 | 19 |
| gauss | hmc | 1000/1000 | 0.032 | 0.272 | 0.256 | 8.5x | 7.9x | 3 | 3 | 112 | 7 |
| hier | hmc | 1000/1000 | 5.465 | 1.258 | 1.222 | 0.2x | 0.2x | 3 | 4 | 1 | 3 |
| logreg | hmc | 1000/1000 | 0.553 | 0.653 | 0.623 | 1.2x | 1.1x | 1101 | 19 | 2112 | 29 |
| baseball | mh | 10000/20000 | 0.032 | 0.511 | 0.515 | 16.0x | 16.1x | 11 | 36 | 349 | 18 |
| eight_schools | mh | 10000/20000 | 0.014 | 0.423 | 0.421 | 31.1x | 31.0x | 389 | 527 | 28760 | 1261 |
| funnel | mh | 10000/20000 | 0.010 | 0.414 | 0.396 | 41.0x | 39.2x | 484 | 488 | 47854 | 1131 |
| gauss | mh | 10000/20000 | 0.077 | 1.189 | 1.182 | 15.4x | 15.3x | 5 | 7 | 69 | 6 |
| hier | mh | 10000/20000 | 0.510 | 1.555 | 1.508 | 3.1x | 3.0x | 4 | 4 | 7 | 2 |
| logreg | mh | 10000/20000 | 0.358 | 0.739 | 0.736 | 2.1x | 2.1x | 1031 | 827 | 2869 | 1107 |
| baseball | aies | 2000/1000 ×20 | 0.060 | 0.578 | 0.583 | 9.6x | 9.7x | 10 | 10 | 170 | 18 |
| eight_schools | aies | 2000/1000 ×20 | 0.020 | 0.513 | 0.483 | 25.2x | 23.7x | 323 | 273 | 16169 | 544 |
| funnel | aies | 2000/1000 ×20 | 0.013 | 0.416 | 0.425 | 31.5x | 32.2x | 392 | 366 | 29857 | 791 |
| gauss | aies | 2000/1000 ×220 | 0.229 | 0.663 | 0.633 | 2.9x | 2.8x | 339 | 333 | 1482 | 487 |
| hier | aies | 2000/1000 ×220 | 8.460 | 2.187 | 2.191 | 0.3x | 0.3x | 117 | 121 | 14 | 54 |
| logreg | aies | 2000/1000 ×20 | 0.712 | 1.601 | 1.604 | 2.2x | 2.3x | 1015 | 1024 | 1427 | 640 |
| baseball | ess | 2000/1000 ×20 | 0.264 | 0.974 | 0.976 | 3.7x | 3.7x | 10 | 10 | 40 | 11 |
| eight_schools | ess | 2000/1000 ×20 | 0.075 | 0.667 | 0.665 | 8.8x | 8.8x | 748 | 716 | 9697 | 1078 |
| funnel | ess | 2000/1000 ×20 | 0.044 | 0.576 | 0.553 | 13.0x | 12.5x | 778 | 691 | 17374 | 1147 |
| gauss | ess | 2000/1000 ×220 | 0.830 | 1.750 | 1.748 | 2.1x | 2.1x | 533 | 473 | 669 | 270 |
| hier | ess | 2000/1000 ×220 | 47.432 | 58.922 | 58.330 | 1.2x | 1.2x | 112 | 110 | 2 | 2 |
| logreg | ess | 2000/1000 ×20 | 3.562 | 6.140 | 6.167 | 1.7x | 1.7x | 1984 | 1917 | 557 | 293 |

## Sampler diagnostics (median over repeats)

| model | algo | lib | leapfrog steps | mean accept | divergences | max R-hat |
|---|---|---|---:|---:|---:|---:|
| baseball | nuts | pyroxide | 13291 | 0.838 | 2 | 1.011 |
| baseball | nuts | numpyro | 14222 | 0.858 | 2 | 1.019 |
| eight_schools | nuts | pyroxide | 6892 | 0.850 | 0 | 1.002 |
| eight_schools | nuts | numpyro | 7756 | 0.894 | 0 | 1.002 |
| funnel | nuts | pyroxide | 6744 | 0.903 | 0 | 1.006 |
| funnel | nuts | numpyro | 6568 | 0.886 | 0 | 1.005 |
| gauss | nuts | pyroxide | 7000 | 0.847 | 0 | 1.003 |
| gauss | nuts | numpyro | 7000 | 0.844 | 0 | 1.005 |
| hier | nuts | pyroxide | 7432 | 0.842 | 0 | 1.006 |
| hier | nuts | numpyro | 14352 | 0.876 | 0 | 1.003 |
| logreg | nuts | pyroxide | 7814 | 0.915 | 0 | 1.004 |
| logreg | nuts | numpyro | 7836 | 0.920 | 0 | 1.008 |
| baseball | mams | pyroxide | 12907 | 0.823 | 0 | 1.014 |
| baseball | mams | numpyro | 10606 | 0.720 | 0 | 1.010 |
| eight_schools | mams | pyroxide | 1831 | 0.933 | 0 | 1.010 |
| eight_schools | mams | numpyro | 1691 | 0.897 | 0 | 1.012 |
| funnel | mams | pyroxide | 1000 | 0.926 | 0 | 1.007 |
| funnel | mams | numpyro | 1000 | 0.923 | 0 | 1.015 |
| gauss | mams | pyroxide | 1000 | 0.897 | 0 | 1.016 |
| gauss | mams | numpyro | 1000 | 0.888 | 0 | 1.016 |
| hier | mams | pyroxide | 17692 | 0.972 | 0 | 1.011 |
| hier | mams | numpyro | 17567 | 0.975 | 0 | 1.010 |
| logreg | mams | pyroxide | 2773 | 0.914 | 0 | 1.002 |
| logreg | mams | numpyro | 2758 | 0.910 | 0 | 1.002 |
| baseball | barker | pyroxide | 0 | 0.272 | 0 | 1.049 |
| baseball | barker | numpyro | 0 | 0.461 | 0 | 1.115 |
| eight_schools | barker | pyroxide | 0 | 0.369 | 0 | 1.013 |
| eight_schools | barker | numpyro | 0 | 0.248 | 0 | 1.016 |
| funnel | barker | pyroxide | 0 | 0.394 | 0 | 1.006 |
| funnel | barker | numpyro | 0 | 0.304 | 0 | 1.016 |
| gauss | barker | pyroxide | 0 | 0.348 | 0 | 1.043 |
| gauss | barker | numpyro | 0 | 0.210 | 0 | 1.069 |
| hier | barker | pyroxide | 0 | 0.383 | 0 | 1.046 |
| hier | barker | numpyro | 0 | 0.208 | 0 | 1.067 |
| logreg | barker | pyroxide | 0 | 0.340 | 0 | 1.012 |
| logreg | barker | numpyro | 0 | 0.247 | 0 | 1.002 |
| baseball | hmc | pyroxide | 41000 | 0.905 | 3 | 1.026 |
| baseball | hmc | numpyro | 41000 | 0.896 | 4 | 1.015 |
| eight_schools | hmc | pyroxide | 23000 | 0.953 | 0 | 1.028 |
| eight_schools | hmc | numpyro | 24000 | 0.972 | 0 | 1.067 |
| funnel | hmc | pyroxide | 9000 | 0.920 | 0 | 1.665 |
| funnel | hmc | numpyro | 9000 | 0.919 | 0 | 1.404 |
| gauss | hmc | pyroxide | 13000 | 0.899 | 0 | 2.283 |
| gauss | hmc | numpyro | 14000 | 0.915 | 0 | 2.438 |
| hier | hmc | pyroxide | 15000 | 0.895 | 0 | 2.417 |
| hier | hmc | numpyro | 15000 | 0.892 | 0 | 1.992 |
| logreg | hmc | pyroxide | 17000 | 0.939 | 0 | 1.000 |
| logreg | hmc | numpyro | 14000 | 0.934 | 0 | 1.172 |
| baseball | mh | pyroxide | 0 | 0.225 | 0 | 1.023 |
| baseball | mh | numpyro | 0 | 0.270 | 0 | 1.064 |
| eight_schools | mh | pyroxide | 0 | 0.220 | 0 | 1.006 |
| eight_schools | mh | numpyro | 0 | 0.226 | 0 | 1.005 |
| funnel | mh | pyroxide | 0 | 0.197 | 0 | 1.004 |
| funnel | mh | numpyro | 0 | 0.231 | 0 | 1.006 |
| gauss | mh | pyroxide | 0 | 0.163 | 0 | 1.589 |
| gauss | mh | numpyro | 0 | 0.227 | 0 | 1.509 |
| hier | mh | pyroxide | 0 | 0.111 | 0 | 2.136 |
| hier | mh | numpyro | 0 | 0.213 | 0 | 1.984 |
| logreg | mh | pyroxide | 0 | 0.223 | 0 | 1.001 |
| logreg | mh | numpyro | 0 | 0.245 | 0 | 1.001 |
| baseball | aies | pyroxide | 0 | 0.008 | 0 | 9.287 |
| baseball | aies | numpyro | 0 | nan | 0 | 9.464 |
| eight_schools | aies | pyroxide | 0 | 0.245 | 0 | 1.066 |
| eight_schools | aies | numpyro | 0 | nan | 0 | 1.071 |
| funnel | aies | pyroxide | 0 | 0.257 | 0 | 1.058 |
| funnel | aies | numpyro | 0 | nan | 0 | 1.068 |
| gauss | aies | pyroxide | 0 | 0.237 | 0 | 1.440 |
| gauss | aies | numpyro | 0 | nan | 0 | 1.436 |
| hier | aies | pyroxide | 0 | 0.080 | 0 | 4.877 |
| hier | aies | numpyro | 0 | nan | 0 | 3.993 |
| logreg | aies | pyroxide | 0 | 0.291 | 0 | 1.018 |
| logreg | aies | numpyro | 0 | nan | 0 | 1.024 |
| baseball | ess | pyroxide | 0 | nan | 0 | 5.411 |
| baseball | ess | numpyro | 0 | nan | 0 | 4.927 |
| eight_schools | ess | pyroxide | 0 | nan | 0 | 1.030 |
| eight_schools | ess | numpyro | 0 | nan | 0 | 1.037 |
| funnel | ess | pyroxide | 0 | nan | 0 | 1.030 |
| funnel | ess | numpyro | 0 | nan | 0 | 1.031 |
| gauss | ess | pyroxide | 0 | nan | 0 | 1.272 |
| gauss | ess | numpyro | 0 | nan | 0 | 1.296 |
| hier | ess | pyroxide | 0 | nan | 0 | 14.258 |
| hier | ess | numpyro | 0 | nan | 0 | 32.637 |
| logreg | ess | pyroxide | 0 | nan | 0 | 1.014 |
| logreg | ess | numpyro | 0 | nan | 0 | 1.011 |
