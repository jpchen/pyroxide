parameters { real y; vector[9] x_base; }
model { y ~ normal(0, 3); x_base ~ std_normal(); }
generated quantities { vector[9] x = x_base * exp(y / 2); }
