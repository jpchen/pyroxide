# Tutorial datasets

Small published datasets used by the tutorials, vendored so that the tutorials
run offline and the documentation build is reproducible. NumPyro's tutorials
download the same files from the URLs below.

| file | used by | source | original publication |
|---|---|---|---|
| `WaffleDivorce.csv` | `bayesian_regression` | <https://raw.githubusercontent.com/rmcelreath/rethinking/master/data/WaffleDivorce.csv> | McElreath, *Statistical Rethinking* (2016), ch. 5; compiled from US state statistics |
| `EfronMorrisBB.txt` | `baseball` | <https://github.com/pyro-ppl/datasets/blob/master/EfronMorrisBB.txt> | Efron & Morris, "Data analysis using Stein's estimator and its generalizations", *JASA* 70 (1975) |
| `UCBadmit.csv` | `ucbadmit` | <https://github.com/pyro-ppl/datasets/blob/master/UCBadmit.csv> | Bickel, Hammel & O'Connell, "Sex bias in graduate admissions: data from Berkeley", *Science* 187 (1975) |

The upstream repositories do not declare a license. The files are small tables
of published facts. If you prefer not to redistribute them, the tutorials can
fetch them at build time instead.
