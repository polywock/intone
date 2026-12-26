//! Accuracy floors: checked together, failing once with every broken one.

/// The floors checked so far and the ones broken.
#[derive(Debug)]
pub struct Floors {
    test: &'static str,
    measured: Vec<String>,
    broken: Vec<String>,
}

impl Floors {
    /// No floor checked yet, for the test named `test`.
    #[must_use]
    pub fn new(test: &'static str) -> Floors {
        Floors { test, measured: Vec::new(), broken: Vec::new() }
    }

    /// `value` is at least `min` (NaN breaks it).
    pub fn at_least(&mut self, what: &str, value: f64, min: f64) {
        self.measured.push(format!("{what} {value:.4} (floor {min:.4})"));
        if value.is_nan() || value < min {
            self.broken.push(format!("{what} {value:.4} < {min:.4}"));
        }
    }

    /// `value` is at most `max` (NaN breaks it).
    pub fn at_most(&mut self, what: &str, value: f64, max: f64) {
        self.measured.push(format!("{what} {value:.4} (ceiling {max:.4})"));
        if value.is_nan() || value > max {
            self.broken.push(format!("{what} {value:.4} > {max:.4}"));
        }
    }

    /// `ok`, or the failure `what`.
    pub fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        if !ok {
            self.broken.push(what());
        }
    }

    /// Prints every measurement, then fails with every broken floor, if any.
    ///
    /// # Panics
    /// When a floor is broken.
    pub fn assert(self) {
        eprintln!("{}: {} floors:\n  {}", self.test, self.measured.len(), self.measured.join("\n  "));
        assert!(
            self.broken.is_empty(),
            "{}: {} floors broken:\n  {}",
            self.test,
            self.broken.len(),
            self.broken.join("\n  ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_broken_floor_is_reported() {
        let mut f = Floors::new("t");
        f.at_least("a", 0.5, 0.4);
        f.at_least("b", 0.3, 0.4);
        f.at_most("c", f64::NAN, 1.0);
        f.check(false, || "d".into());
        assert_eq!(f.broken, ["b 0.3000 < 0.4000", "c NaN > 1.0000", "d"]);
        let err = std::panic::catch_unwind(|| f.assert()).unwrap_err();
        assert!(err.downcast_ref::<String>().unwrap().contains("3 floors broken"));
    }
}
