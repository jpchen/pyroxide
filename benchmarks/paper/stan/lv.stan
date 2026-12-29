functions {
  vector dz_dt(real t, vector z, vector theta) {
    vector[2] d;
    d[1] = (theta[1] - theta[2] * z[2]) * z[1];
    d[2] = (theta[4] * z[1] - theta[3]) * z[2];
    return d;
  }
}
data { int<lower=2> N; vector<lower=0>[N] hare; vector<lower=0>[N] lynx; array[N - 1] real ts; }
parameters { vector<lower=0>[4] theta; vector<lower=0>[2] sigma; vector<lower=0>[2] z_init; }
model {
  array[N - 1] vector[2] z = ode_rk45_tol(dz_dt, z_init, 0, ts, 1e-6, 1e-5, 10000, theta);
  theta[{1, 3}] ~ lognormal(0, 0.5);
  theta[{2, 4}] ~ lognormal(-3, 0.5);
  sigma ~ lognormal(-1, 1);
  z_init ~ lognormal(log(10), 1);
  hare[1] ~ lognormal(log(z_init[1]), sigma[1]);
  lynx[1] ~ lognormal(log(z_init[2]), sigma[2]);
  for (n in 2:N) {
    hare[n] ~ lognormal(log(z[n - 1][1]), sigma[1]);
    lynx[n] ~ lognormal(log(z[n - 1][2]), sigma[2]);
  }
}
