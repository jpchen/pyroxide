"""Cold start: a fresh Python process fits eight schools with an already
compiled Stan model through cmdstanpy."""
import logging
import os

import cmdstanpy

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
here = os.path.dirname(os.path.abspath(__file__))
model = cmdstanpy.CmdStanModel(stan_file=os.path.join(here, "stan", "eight_schools.stan"))
fit = model.sample(
    data={"y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]},
    chains=1, seed=1, show_progress=False,
)
print(fit.summary())
