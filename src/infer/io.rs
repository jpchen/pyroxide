//! Saving and loading [`Samples`] as JSON.
//!
//! The layout is the nested dictionary ArviZ builds an `InferenceData` /
//! `DataTree` from: one object per group (`posterior`, `sample_stats`,
//! optionally `log_likelihood`, `posterior_predictive`, ...), each mapping a
//! variable name to a `chain x draw (x element)` nested array. In Python:
//!
//! ```python
//! import json, numpy as np, arviz as az
//! groups = json.load(open("fit.json"))
//! idata = az.from_dict({g: {k: np.asarray(v) for k, v in vs.items()} for g, vs in groups.items()})
//! az.loo(idata)
//! ```
//!
//! Non-finite values are written as `NaN`, `Infinity` and `-Infinity`, which
//! Python's `json` module reads. Sampler statistics are written under ArviZ's
//! names (`acceptance_rate`, `n_steps`, `lp`) and mapped back on load.

use std::fmt::Write as _;
use std::path::Path;

use super::mcmc::{Array, Samples};

/// `(pyroxide name, ArviZ name, sign)` of the statistics that are renamed.
const STAT_NAMES: [(&str, &str, f64); 3] = [
    ("accept_prob", "acceptance_rate", 1.0),
    ("num_steps", "n_steps", 1.0),
    ("potential_energy", "lp", -1.0),
];

fn write_number(out: &mut String, v: f64) {
    if v.is_nan() {
        out.push_str("NaN");
    } else if v.is_infinite() {
        out.push_str(if v > 0.0 { "Infinity" } else { "-Infinity" });
    } else {
        write!(out, "{v:?}").unwrap();
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_array(out: &mut String, a: &Array, sign: f64) {
    out.push('[');
    for c in 0..a.chains {
        if c > 0 {
            out.push(',');
        }
        out.push('[');
        for d in 0..a.draws {
            if d > 0 {
                out.push(',');
            }
            let row = a.draw(c, d);
            if a.len == 1 {
                write_number(out, sign * row[0]);
            } else {
                out.push('[');
                for (i, v) in row.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_number(out, sign * v);
                }
                out.push(']');
            }
        }
        out.push(']');
    }
    out.push(']');
}

fn write_group<'a>(out: &mut String, name: &str, vars: impl Iterator<Item = (&'a str, &'a Array, f64)>) {
    write_string(out, name);
    out.push_str(":{");
    for (i, (n, a, sign)) in vars.enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_string(out, n);
        out.push(':');
        write_array(out, a, sign);
    }
    out.push('}');
}

/// Serialize a fit as ArviZ-layout JSON: `posterior` and `sample_stats` from
/// `posterior`, plus the sites of each `(group name, samples)` pair in
/// `groups` (e.g. `("log_likelihood", &ll)`, `("posterior_predictive", &pp)`).
pub fn to_arviz_json(posterior: &Samples, groups: &[(&str, &Samples)]) -> String {
    let mut out = String::from("{");
    write_group(
        &mut out,
        "posterior",
        posterior.sites.iter().map(|(n, a)| (n.as_str(), a, 1.0)),
    );
    if !posterior.extras.is_empty() {
        out.push(',');
        write_group(
            &mut out,
            "sample_stats",
            posterior
                .extras
                .iter()
                .map(|(n, a)| match STAT_NAMES.iter().find(|(ours, _, _)| ours == n) {
                    Some((_, theirs, sign)) => (*theirs, a, *sign),
                    None => (n.as_str(), a, 1.0),
                }),
        );
    }
    for (name, s) in groups {
        out.push(',');
        write_group(&mut out, name, s.sites.iter().map(|(n, a)| (n.as_str(), a, 1.0)));
    }
    out.push('}');
    out
}

impl Samples {
    /// Serialize as ArviZ-layout JSON (see the [module docs](self)).
    pub fn to_json(&self) -> String {
        to_arviz_json(self, &[])
    }

    /// Write [`to_json`](Self::to_json) to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }

    /// Read samples written by [`save`](Self::save).
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Samples> {
        let text = std::fs::read_to_string(path)?;
        Samples::from_json(&text).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Parse the output of [`to_json`](Self::to_json): the `posterior` group
    /// becomes the sites and `sample_stats` the diagnostics. Other groups are
    /// ignored; read them with [`from_json_group`](Self::from_json_group).
    pub fn from_json(text: &str) -> Result<Samples, String> {
        let root = Parser::new(text).document()?;
        let mut s = group_samples(&root, "posterior")?;
        if root.iter().any(|(n, _)| n == "sample_stats") {
            let stats = group_samples(&root, "sample_stats")?;
            s.extras = stats
                .sites
                .into_iter()
                .map(
                    |(n, mut a)| match STAT_NAMES.iter().find(|(_, theirs, _)| *theirs == n) {
                        Some((ours, _, sign)) => {
                            a.map_in_place(|v| sign * v);
                            (ours.to_string(), a)
                        }
                        None => (n, a),
                    },
                )
                .collect();
        }
        Ok(s)
    }

    /// Parse one named group (e.g. `"log_likelihood"`) of an ArviZ-layout
    /// JSON document.
    pub fn from_json_group(text: &str, group: &str) -> Result<Samples, String> {
        group_samples(&Parser::new(text).document()?, group)
    }
}

type Group = Vec<(String, Array)>;

fn group_samples(root: &[(String, Group)], group: &str) -> Result<Samples, String> {
    let sites = root
        .iter()
        .find(|(n, _)| n == group)
        .map(|(_, g)| g.clone())
        .ok_or_else(|| format!("no group named '{group}'"))?;
    let (chains, draws) = sites.first().map(|(_, a)| (a.chains, a.draws)).unwrap_or((0, 0));
    if sites.iter().any(|(_, a)| (a.chains, a.draws) != (chains, draws)) {
        return Err(format!("group '{group}': variables disagree on chains x draws"));
    }
    Ok(Samples {
        sites,
        extras: Vec::new(),
        num_chains: chains,
        num_samples: draws,
    })
}

/// A parser for the subset of JSON this module writes: an object of groups,
/// each an object of rectangular numeric arrays of depth two or three.
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Parser {
            s: text.as_bytes(),
            i: 0,
        }
    }

    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("JSON: {what} at byte {}", self.i))
    }

    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }

    fn expect(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }

    fn string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = Vec::new();
        loop {
            let Some(&c) = self.s.get(self.i) else {
                return self.err("unterminated string");
            };
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let Some(&e) = self.s.get(self.i) else {
                        return self.err("unterminated escape");
                    };
                    self.i += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let hex = self
                                .s
                                .get(self.i..self.i + 4)
                                .and_then(|h| std::str::from_utf8(h).ok());
                            let code = hex.and_then(|h| u32::from_str_radix(h, 16).ok());
                            let Some(ch) = code.and_then(char::from_u32) else {
                                return self.err("bad \\u escape");
                            };
                            self.i += 4;
                            out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                        }
                        other => out.push(other),
                    }
                }
                c => out.push(c),
            }
        }
        String::from_utf8(out).or_else(|_| self.err("invalid UTF-8 in string"))
    }

    fn number(&mut self) -> Result<f64, String> {
        self.ws();
        let start = self.i;
        while self.i < self.s.len()
            && !matches!(self.s[self.i], b',' | b']' | b'}')
            && !self.s[self.i].is_ascii_whitespace()
        {
            self.i += 1;
        }
        match std::str::from_utf8(&self.s[start..self.i]).unwrap_or("") {
            "NaN" | "null" => Ok(f64::NAN),
            "Infinity" => Ok(f64::INFINITY),
            "-Infinity" => Ok(f64::NEG_INFINITY),
            "true" => Ok(1.0),
            "false" => Ok(0.0),
            t => t.parse().or_else(|_| self.err("expected a number")),
        }
    }

    /// Calls `item` for each element of a comma-separated sequence closed by `close`.
    fn sequence(
        &mut self,
        close: u8,
        mut item: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.peek() == Some(close) {
            self.i += 1;
            return Ok(());
        }
        loop {
            item(self)?;
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(c) if c == close => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return self.err("expected ',' or a closing bracket"),
            }
        }
    }

    /// `[[x, ...], ...]` or `[[[x, ...], ...], ...]` as a chains x draws x len array.
    fn array(&mut self) -> Result<Array, String> {
        let mut data = Vec::new();
        let (mut chains, mut draws, mut len) = (0, None, None);
        self.expect(b'[')?;
        self.sequence(b']', |p| {
            chains += 1;
            let mut n_draws = 0;
            p.expect(b'[')?;
            p.sequence(b']', |p| {
                n_draws += 1;
                let before = data.len();
                if p.peek() == Some(b'[') {
                    p.i += 1;
                    p.sequence(b']', |p| {
                        data.push(p.number()?);
                        Ok(())
                    })?;
                } else {
                    data.push(p.number()?);
                }
                let n = data.len() - before;
                if *len.get_or_insert(n) != n {
                    return p.err("ragged array");
                }
                Ok(())
            })?;
            if *draws.get_or_insert(n_draws) != n_draws {
                return p.err("chains of different lengths");
            }
            Ok(())
        })?;
        let (draws, len) = (draws.unwrap_or(0), len.unwrap_or(0));
        let mut a = Array::new(chains, draws, len);
        a.fill_from(&data);
        Ok(a)
    }

    fn document(&mut self) -> Result<Vec<(String, Group)>, String> {
        let mut groups = Vec::new();
        self.expect(b'{')?;
        self.sequence(b'}', |p| {
            let name = p.string()?;
            p.expect(b':')?;
            let mut vars = Vec::new();
            p.expect(b'{')?;
            p.sequence(b'}', |p| {
                let var = p.string()?;
                p.expect(b':')?;
                vars.push((var, p.array()?));
                Ok(())
            })?;
            groups.push((name, vars));
            Ok(())
        })?;
        if self.peek().is_some() {
            return self.err("trailing characters");
        }
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit() -> Samples {
        let mut a = Array::new(2, 3, 1);
        let mut b = Array::new(2, 3, 2);
        let mut pe = Array::new(2, 3, 1);
        for c in 0..2 {
            for d in 0..3 {
                a.set_draw(c, d, &[0.1 * (c * 3 + d) as f64 - 1e-9]);
                b.set_draw(c, d, &[(c + d) as f64, -1.5e300]);
                pe.set_draw(c, d, &[2.5 + d as f64]);
            }
        }
        b.set_draw(1, 2, &[f64::NAN, f64::NEG_INFINITY]);
        Samples {
            sites: vec![("mu".into(), a), ("the \"b\"".into(), b)],
            extras: vec![("potential_energy".into(), pe.clone()), ("diverging".into(), pe)],
            num_chains: 2,
            num_samples: 3,
        }
    }

    #[test]
    fn json_round_trip_is_exact() {
        let s = fit();
        let text = s.to_json();
        assert!(text.contains("\"lp\":[[-2.5,-3.5,-4.5]"), "{text}");
        let back = Samples::from_json(&text).unwrap();
        assert_eq!(back.site_names(), s.site_names());
        assert_eq!((back.num_chains, back.num_samples), (2, 3));
        for ((_, x), (_, y)) in s
            .sites
            .iter()
            .zip(&back.sites)
            .chain(s.extras.iter().zip(&back.extras))
        {
            assert_eq!((x.chains, x.draws, x.len), (y.chains, y.draws, y.len));
            for (p, q) in x.data().iter().zip(y.data()) {
                assert!(p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()));
            }
        }
        assert_eq!(back.extras[0].0, "potential_energy");
        let with_ll = to_arviz_json(&s, &[("log_likelihood", &s)]);
        let ll = Samples::from_json_group(&with_ll, "log_likelihood").unwrap();
        assert_eq!(ll.get("mu").data(), s.get("mu").data());
        assert!(Samples::from_json("{\"posterior\":{\"a\":[[1,2],[3]]}}").is_err());
        assert!(Samples::from_json_group(&text, "prior").is_err());
    }
}
