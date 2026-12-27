//! Distortions and bids: the pessimistic average behind every conic portfolio.
//!
//! Work through the exercises in order. Run one exercise's tests with
//! `cargo test ex1` (then `ex2`, `ex3`).

/// CVaR distortion: spreads all the weight evenly over the worst `tail` share
/// of outcomes, so `tail = 0.5` averages the worst half.
///
/// ```text
/// Ψ(u) = min(u / tail, 1)
/// ```
///
/// This one is finished, as an example of Rust syntax:
/// - `u: f64` is an argument named `u` holding a 64-bit decimal number.
/// - `-> f64` is the type the function returns.
/// - The last line has no semicolon, which makes it the return value.
pub fn cvar(u: f64, tail: f64) -> f64 {
    let scaled = u / tail;
    scaled.min(1.0)
}

/// Exercise 1: the MAXMINVAR distortion.
///
/// ```text
/// Ψ(u) = (1 − (1−u)^(1+γ))^(1/(1+γ))
/// ```
///
/// Hints:
/// - Powers are written `x.powf(y)`, not `x^y`. In Rust, `^` means bitwise XOR.
/// - Write `1.0`, not `1`. Rust does not mix whole numbers and decimals.
/// - `let name = ...;` stores an intermediate value.
pub fn maxminvar(u: f64, gamma: f64) -> f64 {
    todo!("exercise 1: Ψ(u) for u = {u}, gamma = {gamma}")
}

/// Exercise 2: turn a distortion into one weight per outcome, worst first.
///
/// ```text
/// w_m = Ψ(m/M) − Ψ((m−1)/M)     for m = 1, ..., M
/// ```
///
/// `psi` is itself a function, so you can call `psi(0.25)`.
/// `count` is M, the number of outcomes.
///
/// Hints:
/// - `usize` is the whole-number type used for counts. `m as f64` converts it.
/// - `let mut weights = Vec::new();` makes an empty list you can change, and
///   `weights.push(x);` adds to it.
/// - `for m in 1..=count { ... }` loops from 1 up to and including `count`.
pub fn distortion_weights(psi: impl Fn(f64) -> f64, count: usize) -> Vec<f64> {
    let _ = psi(0.0); // Delete this line when you start.
    todo!("exercise 2: weights for {count} outcomes")
}

/// Exercise 3: the bid.
///
/// ```text
/// bid = Σ w_m · x_(m)     with x sorted from worst to best
/// ```
///
/// `&[f64]` means "borrow a list of numbers": you may read it, not change it.
///
/// Hints:
/// - Sorting changes a list, so make your own copy first:
///   `let mut sorted = returns.to_vec();`
/// - `sorted.sort_by(|a, b| a.total_cmp(b));` sorts from low to high. Plain
///   `.sort()` does not work on `f64`.
/// - `sorted[i]` reads one item, counting from 0.
/// - `sorted.len()` is the number of items.
pub fn bid(returns: &[f64], weights: &[f64]) -> f64 {
    assert_eq!(returns.len(), weights.len(), "need one weight per outcome");
    todo!("exercise 3: bid of {returns:?}")
}

#[cfg(test)]
mod tests {
    use super::*;

    // The two-stock example from the refresher, in percent.
    const A: [f64; 4] = [-8.0, -2.0, 4.0, 6.0];
    const B: [f64; 4] = [4.0, -6.0, -2.0, 4.0];
    const HALF_EACH: [f64; 4] = [-2.0, -4.0, 1.0, 5.0];

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1e-4,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn example_cvar() {
        assert_close(cvar(0.25, 0.5), 0.5);
        assert_close(cvar(0.75, 0.5), 1.0);
    }

    #[test]
    fn ex1_starts_at_zero_and_ends_at_one() {
        for gamma in [0.14, 1.0, 5.0] {
            assert_close(maxminvar(0.0, gamma), 0.0);
            assert_close(maxminvar(1.0, gamma), 1.0);
        }
    }

    #[test]
    fn ex1_no_stress_changes_nothing() {
        assert_close(maxminvar(0.3, 0.0), 0.3);
    }

    #[test]
    fn ex1_matches_known_values() {
        assert_close(maxminvar(0.25, 1.0), 0.661438);
        assert_close(maxminvar(0.25, 5.0), 0.967863);
        // The single worst of 10,000 simulated months.
        assert_close(maxminvar(0.0001, 5.0), 0.290407);
    }

    #[test]
    fn ex2_cvar_averages_the_worst_half() {
        let weights = distortion_weights(|u| cvar(u, 0.5), 4);
        assert_eq!(weights.len(), 4);
        for (actual, expected) in weights.iter().zip([0.5, 0.5, 0.0, 0.0]) {
            assert_close(*actual, expected);
        }
    }

    #[test]
    fn ex2_maxminvar_matches_the_refresher() {
        let weights = distortion_weights(|u| maxminvar(u, 1.0), 4);
        assert_eq!(weights.len(), 4);
        for (actual, expected) in weights.iter().zip([0.661438, 0.204588, 0.102220, 0.031754]) {
            assert_close(*actual, expected);
        }
    }

    #[test]
    fn ex2_weights_add_up_to_one() {
        let weights = distortion_weights(|u| maxminvar(u, 5.0), 10_000);
        assert_close(weights.iter().sum(), 1.0);
    }

    #[test]
    fn ex3_worst_half() {
        let weights = distortion_weights(|u| cvar(u, 0.5), 4);
        assert_close(bid(&A, &weights), -5.0);
        assert_close(bid(&B, &weights), -4.0);
        assert_close(bid(&HALF_EACH, &weights), -3.0);
    }

    #[test]
    fn ex3_diversification_gap() {
        let weights = distortion_weights(|u| maxminvar(u, 1.0), 4);
        let separate = 0.5 * bid(&A, &weights) + 0.5 * bid(&B, &weights);
        assert_close(bid(&HALF_EACH, &weights) - separate, 1.677652);
    }
}
