#!/usr/bin/env python3
"""Build the tutorial pages, notebooks and downloadable projects.

Every tutorial is one Rust program, ``tutorials/src/bin/<name>.rs``, written in
a literate "percent" format:

    //! # Title
    //!
    //! Introduction (markdown).

    // %% md
    // ## A section
    // Prose, as `//` comments.

    // %%
    use pyroxide::prelude::*;

    fn main() {
        // %% md
        // More prose.
        // %%
        let x = 1.0;
        println!("{x}");
    }

``// %% md`` starts a markdown cell and ``// %%`` a code cell. Cells inside
``fn main`` are shown dedented, without the ``fn main() {`` line and its
closing brace. Data files are embedded with ``include_str!("../../data/X")``,
used only as a function argument (so notebooks can swap in a runtime read).

For each tutorial this script

1. instruments a copy of the program so that every code cell inside ``main``
   prints a sentinel, builds and runs it, and splits stdout per cell;
2. writes ``book/src/tutorials/<name>.md`` (prose, code, captured output);
3. writes ``book/src/tutorials/files/<name>.ipynb`` for the evcxr Jupyter
   kernel, with the captured output stored in the notebook;
4. writes ``book/src/tutorials/files/<name>.zip``: a standalone Cargo project
   (``src/main.rs``, data, the notebook).

Usage:

    python3 tutorials/build.py                 # everything
    python3 tutorials/build.py ar2 hmm         # selected tutorials
    python3 tutorials/build.py --check-notebooks CHECKER     # execute notebooks with evcxr

A failing tutorial (compile error, panic, non-zero exit) fails the build.
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TUT = ROOT / "tutorials"
BIN = TUT / "src" / "bin"
DATA = TUT / "data"
BOOK = ROOT / "book" / "src"
OUT = BOOK / "tutorials"
FILES = OUT / "files"
RUN = ROOT / "target" / "tutorial-run"
REPO = "https://github.com/jpchen/pyroxide"
SENTINEL = "@@pyroxide-tutorial-cell@@ "
MARKER = re.compile(r"^(\s*)// %%( md)?\s*$")
INCLUDE = re.compile(r'include_str!\("\.\./\.\./data/([^"]+)"\)')
DEPS = {"rand": '"0.9"', "rand_distr": '"0.5"'}


# ----------------------------------------------------------------- parsing --

class Cell:
    def __init__(self, kind, lines, in_main, marker_line):
        self.kind = kind  # "md" | "code"
        self.lines = lines
        self.in_main = in_main
        self.marker_line = marker_line  # index of the marker in the source, or None
        self.output = ""

    def text(self):
        if self.kind == "md":
            out = []
            for l in self.lines:
                s = l.strip()
                if s.startswith("// "):
                    out.append(s[3:])
                elif s == "//":
                    out.append("")
                elif s:
                    raise ValueError(f"non-comment line in markdown cell: {l!r}")
                else:
                    out.append("")
            return "\n".join(out).strip("\n")
        lines = list(self.lines)
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if self.in_main:
            lines = [l[4:] if l.startswith("    ") else l.lstrip() for l in lines]
        return "\n".join(lines)


def parse(src):
    lines = src.split("\n")
    intro, i = [], 0
    while i < len(lines) and lines[i].startswith("//!"):
        intro.append(lines[i][4:] if lines[i].startswith("//! ") else lines[i][3:])
        i += 1
    if not intro or not intro[0].startswith("# "):
        raise ValueError("a tutorial must start with `//! # Title`")
    title = intro[0][2:].strip()
    try:
        main = lines.index("fn main() {")
    except ValueError:
        raise ValueError("a tutorial needs `fn main() {` on its own line")
    end = max(j for j, l in enumerate(lines) if l.strip())
    if lines[end] != "}":
        raise ValueError("`fn main` must be the last item, closed by `}` at column 0")

    cells, cur = [], None
    for j in range(i, end):
        if j == main:
            cur = None  # code after `fn main() {` starts a new cell
            continue
        m = MARKER.match(lines[j])
        if m:
            cur = Cell("md" if m.group(2) else "code", [], j > main, j)
            cells.append(cur)
            continue
        if cur is None:
            if not lines[j].strip():
                continue
            cur = Cell("code", [], j > main, None)
            cells.append(cur)
        cur.lines.append(lines[j])
    cells = [c for c in cells if c.text().strip()]
    return title, "\n".join(intro[1:]).strip("\n"), cells, lines, main, end


def data_files(src):
    return sorted(set(INCLUDE.findall(src)))


# ----------------------------------------------------------------- running --

def instrument(lines, cells, main):
    """Make every code cell inside `main` print a sentinel when it starts."""
    out = list(lines)
    first = None
    for k, c in enumerate(cells):
        if c.kind != "code" or not c.in_main:
            continue
        if c.marker_line is None:
            first = k  # code directly after `fn main() {`, before any marker
        else:
            indent = MARKER.match(lines[c.marker_line]).group(1)
            out[c.marker_line] = f'{indent}println!("{SENTINEL}{k}");'
    if first is not None:
        out.insert(main + 1, f'    println!("{SENTINEL}{first}");')
    return "\n".join(out)


def write_run_crate(names, sources):
    (RUN / "src" / "bin").mkdir(parents=True, exist_ok=True)
    for old in (RUN / "src" / "bin").glob("*.rs"):
        if old.stem not in names:
            old.unlink()
    deps = "\n".join(f"{k} = {v}" for k, v in DEPS.items())
    (RUN / "Cargo.toml").write_text(
        f'[package]\nname = "tutorial-run"\nversion = "0.0.0"\nedition = "2021"\npublish = false\n\n'
        f'[workspace]\n\n[dependencies]\npyroxide = {{ path = "{ROOT}" }}\n{deps}\n\n'
        f"[profile.release]\nopt-level = 3\n"
    )
    link = RUN / "data"
    if not link.exists():
        link.symlink_to(DATA)
    for name in names:
        p = RUN / "src" / "bin" / f"{name}.rs"
        if not p.exists() or p.read_text() != sources[name]:
            p.write_text(sources[name])


def run_all(names, cells_by_name):
    env = dict(os.environ, CARGO_TARGET_DIR=str(ROOT / "target"))
    print("building tutorials ...", flush=True)
    r = subprocess.run(
        ["cargo", "build", "--release", "--quiet", "--manifest-path", str(RUN / "Cargo.toml")],
        env=env,
    )
    if r.returncode:
        sys.exit("tutorial build failed")
    for name in names:
        t0 = time.time()
        exe = ROOT / "target" / "release" / name
        r = subprocess.run([str(exe)], cwd=TUT, capture_output=True, text=True, timeout=1800)
        if r.returncode:
            sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
            sys.exit(f"tutorial {name} failed (exit {r.returncode})")
        split_output(r.stdout, cells_by_name[name])
        print(f"  ran {name} in {time.time() - t0:.1f}s", flush=True)


def split_output(stdout, cells):
    cur, buf = None, []
    def flush():
        if cur is not None:
            cells[cur].output = "".join(buf).rstrip("\n")
    # not str.splitlines: it also splits on control characters such as \x1e
    for line in stdout.split("\n"):
        line += "\n"
        if line.startswith(SENTINEL):
            flush()
            cur, buf = int(line[len(SENTINEL):]), []
        else:
            buf.append(line)
    flush()


# ------------------------------------------------------------------ output --

def links(name):
    return (
        f'<p class="tutorial-links">'
        f'<a href="files/{name}.zip">Download project (.zip)</a> · '
        f'<a href="files/{name}.ipynb">Jupyter notebook (.ipynb)</a> · '
        f'<a href="{REPO}/blob/main/tutorials/src/bin/{name}.rs">Source</a>'
        f"</p>"
    )


def page(name, title, intro, cells):
    out = [f"# {title}", "", links(name), "", intro, ""]
    for c in cells:
        if c.kind == "md":
            out += [c.text(), ""]
        else:
            out += ["```rust", c.text(), "```", ""]
            if c.output.strip():
                out += ['<div class="tutorial-output">', "", "```text", c.output, "```", "", "</div>", ""]
    return "\n".join(out).rstrip("\n") + "\n"


def notebook_source(text):
    # data files live next to the notebook in the downloaded project
    return INCLUDE.sub(lambda m: f'&std::fs::read_to_string("data/{m.group(1)}").unwrap()', text)


def notebook(name, title, intro, cells, pyroxide_dep):
    def src(text):
        lines = text.split("\n")
        return [l + "\n" for l in lines[:-1]] + [lines[-1]]

    deps = [f":dep pyroxide = {pyroxide_dep}"] + [f":dep {k} = {v}" for k, v in DEPS.items()]
    deps.append(":opt 2")  # optimized builds: MCMC in debug mode is very slow
    nb_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": src(
            f"# {title}\n\n{intro}\n\n"
            "This notebook runs on the [evcxr](https://github.com/evcxr/evcxr) Rust "
            "Jupyter kernel. Data files are read from `data/`, next to the notebook "
            "(the downloadable project has them).")},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": src("\n".join(deps))},
    ]
    for c in cells:
        if c.kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src(c.text())})
        else:
            outputs = []
            if c.output.strip():
                outputs.append({"name": "stdout", "output_type": "stream", "text": src(c.output + "\n")})
            nb_cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                             "outputs": outputs, "source": src(notebook_source(c.text()))})
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Rust", "language": "rust", "name": "rust"},
            "language_info": {"codemirror_mode": "rust", "file_extension": ".rs",
                              "mimetype": "text/rust", "name": "Rust", "pygment_lexer": "rust",
                              "version": ""},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def project_zip(name, title, src, nb_json, files):
    buf = io.BytesIO()
    deps = "\n".join(f"{k} = {v}" for k, v in DEPS.items())
    cargo = (
        f'[package]\nname = "{name.replace("_", "-")}"\nversion = "0.1.0"\nedition = "2021"\n'
        f"publish = false\n\n[dependencies]\npyroxide = {{ git = \"{REPO}\" }}\n{deps}\n\n"
        f"[profile.release]\nopt-level = 3\n"
    )
    readme = (
        f"# {title}\n\nA pyroxide tutorial: {REPO}\n\n"
        f"Run it:\n\n    cargo run --release\n\n"
        f"Or open `{name}.ipynb` with the evcxr Jupyter kernel "
        f"(https://github.com/evcxr/evcxr), from this directory.\n"
    )
    main_rs = src.replace('include_str!("../../data/', 'include_str!("../data/')
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def add(path, data):
            info = zipfile.ZipInfo(f"{name}/{path}", date_time=(2026, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        add("Cargo.toml", cargo)
        add("README.md", readme)
        add("src/main.rs", main_rs)
        add(f"{name}.ipynb", json.dumps(nb_json, indent=1) + "\n")
        for f in files:
            add(f"data/{f}", (DATA / f).read_bytes())
    return buf.getvalue()


def check_summary(names):
    summary = (BOOK / "SUMMARY.md").read_text()
    listed = set(re.findall(r"\(tutorials/(\w+)\.md\)", summary))
    missing, extra = set(names) - listed, listed - set(names)
    if missing or extra:
        sys.exit(f"book/src/SUMMARY.md is out of date: missing {sorted(missing)}, "
                 f"no such tutorial {sorted(extra)}")


# ------------------------------------------------------- notebook checking --

def check_notebooks(checker, names):
    """Execute every notebook with a local path dependency, one whole cell at a
    time, using `checker`: a small program built on the `evcxr` library's
    `CommandContext::execute` (the API the evcxr Jupyter kernel uses). Slow,
    since evcxr compiles each cell, so this is a local check rather than part
    of the default build."""
    failed = []
    for name in names:
        src = (BIN / f"{name}.rs").read_text()
        title, intro, cells, *_ = parse(src)
        work = RUN / "notebooks" / name
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        (work / "data").symlink_to(DATA)
        nb = notebook(name, title, intro, cells, f'{{ path = "{ROOT}" }}')
        (work / f"{name}.ipynb").write_text(json.dumps(nb, indent=1))
        t0 = time.time()
        r = subprocess.run([checker, f"{name}.ipynb"], cwd=work, capture_output=True, text=True,
                           timeout=3600)
        (work / "check.log").write_text(r.stdout + r.stderr)
        ok = r.returncode == 0 and "@@nbcheck ok" in r.stdout
        print(f"  notebook {name}: {'ok' if ok else 'FAILED'} ({time.time() - t0:.0f}s)"
              + ("" if ok else f" — see {work / 'check.log'}"), flush=True)
        if not ok:
            failed.append(name)
    if failed:
        sys.exit(f"notebooks failed: {failed}")


# -------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="tutorials to build (default: all)")
    ap.add_argument("--check-notebooks", metavar="CHECKER",
                    help="execute the notebooks with this evcxr-based checker binary")
    ap.add_argument("--pyroxide-dep", default=f'{{ git = "{REPO}" }}',
                    help="dependency spec notebooks use for pyroxide")
    args = ap.parse_args()

    all_names = sorted(p.stem for p in BIN.glob("*.rs"))
    names = args.names or all_names
    for n in names:
        if n not in all_names:
            sys.exit(f"no tutorial named {n}")
    if args.check_notebooks:
        return check_notebooks(args.check_notebooks, names)
    check_summary(all_names)

    parsed, instrumented = {}, {}
    for n in names:
        src = (BIN / f"{n}.rs").read_text()
        title, intro, cells, lines, main_line, _ = parse(src)
        for f in data_files(src):
            if not (DATA / f).exists():
                sys.exit(f"{n}: missing data file tutorials/data/{f}")
        parsed[n] = (src, title, intro, cells)
        instrumented[n] = instrument(lines, cells, main_line)
    write_run_crate(all_names if not args.names else names, instrumented)
    run_all(names, {n: parsed[n][3] for n in names})

    FILES.mkdir(parents=True, exist_ok=True)
    for n in names:
        src, title, intro, cells = parsed[n]
        (OUT / f"{n}.md").write_text(page(n, title, intro, cells))
        nb = notebook(n, title, intro, cells, args.pyroxide_dep)
        (FILES / f"{n}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
        (FILES / f"{n}.zip").write_bytes(project_zip(n, title, src, nb, data_files(src)))
    print(f"wrote {len(names)} tutorial page(s) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
