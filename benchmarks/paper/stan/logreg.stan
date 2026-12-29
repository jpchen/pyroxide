data { int<lower=0> N; int<lower=0> D; matrix[N, D] X; array[N] int<lower=0, upper=1> y; }
parameters { vector[D] coefs; }
model {
  coefs ~ std_normal();
  y ~ bernoulli_logit_glm(X, 0, coefs);
}
