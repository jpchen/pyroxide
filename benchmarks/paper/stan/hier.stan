data { int<lower=0> N; int<lower=0> G; array[N] int<lower=1, upper=G> g; vector[N] x; vector[N] y; }
parameters {
  real mu_a; real<lower=0> sigma_a; real mu_b; real<lower=0> sigma_b;
  vector[G] a; vector[G] b; real<lower=0> sigma;
}
model {
  mu_a ~ normal(0, 5); sigma_a ~ normal(0, 2);
  mu_b ~ normal(0, 5); sigma_b ~ normal(0, 2);
  a ~ normal(mu_a, sigma_a); b ~ normal(mu_b, sigma_b);
  sigma ~ normal(0, 1);
  y ~ normal(a[g] + b[g] .* x, sigma);
}
