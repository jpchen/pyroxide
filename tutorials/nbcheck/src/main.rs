//! Execute a Jupyter notebook's code cells with evcxr, one whole cell per
//! `execute` call (the same API the evcxr Jupyter kernel uses). Exits non-zero
//! on the first cell that fails.
use std::io::Write;

fn main() {
    evcxr::runtime_hook();
    let path = std::env::args().nth(1).expect("usage: nbcheck NOTEBOOK.ipynb");
    let nb: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (mut ctx, outputs) = evcxr::CommandContext::new().expect("evcxr init");
    let out = std::thread::spawn(move || {
        for line in outputs.stdout.iter() {
            println!("{line}");
        }
    });
    let err = std::thread::spawn(move || {
        for line in outputs.stderr.iter() {
            eprintln!("{line}");
        }
    });
    for (i, cell) in nb["cells"].as_array().unwrap().iter().enumerate() {
        if cell["cell_type"] != "code" {
            continue;
        }
        let src: String = cell["source"].as_array().unwrap().iter().map(|l| l.as_str().unwrap()).collect();
        println!("@@nbcheck cell {i}");
        std::io::stdout().flush().unwrap();
        if let Err(e) = ctx.execute(&src) {
            eprintln!("@@nbcheck FAILED cell {i}:\n{src}\n---\n{e}");
            std::process::exit(1);
        }
    }
    drop(ctx);
    out.join().unwrap();
    err.join().unwrap();
    println!("@@nbcheck ok");
}
