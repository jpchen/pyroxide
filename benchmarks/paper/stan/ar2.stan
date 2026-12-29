data { int<lower=3> T; vector[T] y; }
parameters { vector[3] coef; real<lower=0> sigma; }
model {
  coef ~ std_normal();
  sigma ~ normal(0, 1);
  y[3:T] ~ normal(coef[1] + coef[2] * y[2:(T - 1)] + coef[3] * y[1:(T - 2)], sigma);
}
