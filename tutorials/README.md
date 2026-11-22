# pyroxide tutorials

Each file in `src/bin/` is one tutorial: a complete Rust program that is also
the source of a book page, a Jupyter notebook and a downloadable project.

```
cargo run --release -p pyroxide-tutorials --bin baseball   # run one
python3 tutorials/build.py                                 # build every page
python3 tutorials/build.py baseball funnel                 # or some of them
mdbook build book                                          # then the book
```

`build.py` runs each tutorial, captures what every code cell prints, and writes
`book/src/tutorials/<name>.md` plus `files/<name>.ipynb` and
`files/<name>.zip`. Those are generated (and git-ignored). CI runs the same
build on every pull request.

## Writing a tutorial

A tutorial is a program in a literate "percent" format:

```rust
//! # Title
//!
//! Introduction, in markdown. Say which NumPyro tutorial it ports, if any.

// %% md
// ## A section
// Prose, as `//` comments.

// %%
use pyroxide::prelude::*;

struct MyModel { y: Vec<f64> }
// ...

fn main() {
    let y = parse(include_str!("../../data/my_data.csv"));

    // %% md
    // More prose.

    // %%
    let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000).run(0);
    samples.print_summary();
}
```

* `// %% md` starts a markdown cell; `// %%` starts a code cell. Cells inside
  `fn main` are shown dedented, without the `fn main() {` line and its closing
  brace. `fn main` must be the last item.
* Add the tutorial to the Tutorials section of `book/src/SUMMARY.md` (the build
  fails if a tutorial is missing there) and to the table in
  `book/src/tutorials.md`.
* Keep tutorials self-contained: depend only on `pyroxide`, `rand` and
  `rand_distr`, and on files in `data/` (record their provenance in
  `data/SOURCES.md`). Read data with `include_str!("../../data/<file>")`, used
  directly as a function argument.
* **Notebook rule.** The evcxr Jupyter kernel cannot keep a variable that holds
  a borrow from one cell to the next. So no top-level `let` in `main` may hold
  a reference: write `MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), ..)`
  inline, call `.clone()` or `.to_vec()` on values taken from `Samples`, and
  keep `SVI` inside a block that returns owned results. Closures that capture
  references count too; use `fn` items instead.
  evcxr also needs explicit types where inference relies on later lines
  (e.g. `let mut rng: ChainRng = ChainRng::seed_from_u64(0);`).
* Check every claim in the prose against the printed output, and compare with
  NumPyro's published numbers where they exist.

## Checking the notebooks

```
cargo build --release --locked --manifest-path tutorials/nbcheck/Cargo.toml
python3 tutorials/build.py --check-notebooks tutorials/nbcheck/target/release/nbcheck
```

executes each notebook cell by cell, with a local path dependency on
pyroxide. `nbcheck` (in `nbcheck/`) is a small program on top of the
[`evcxr`](https://crates.io/crates/evcxr) library that calls
`CommandContext::execute` once per cell, as the Jupyter kernel does. Expect
about 40 seconds per notebook: evcxr compiles every cell.
