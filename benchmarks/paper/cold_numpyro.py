"""Cold start: a fresh Python process fits eight schools with NumPyro."""
import jax.numpy as jnp
from jax import random

import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

numpyro.enable_x64()
y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
sigma = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def model():
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfCauchy(5.0))
    eta = numpyro.sample("eta", dist.Normal(0.0, 1.0).expand([8]))
    numpyro.sample("y", dist.Normal(mu + tau * eta, sigma), obs=y)


mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=1000, progress_bar=False)
mcmc.run(random.PRNGKey(0))
mcmc.print_summary()
