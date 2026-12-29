data { int<lower=0> N; array[N] int at_bats; array[N] int hits; }
parameters { real loc; real<lower=0> scale; vector[N] alpha; }
model {
  loc ~ normal(-1, 1);
  scale ~ cauchy(0, 1);
  alpha ~ normal(loc, scale);
  hits ~ binomial_logit(at_bats, alpha);
}
