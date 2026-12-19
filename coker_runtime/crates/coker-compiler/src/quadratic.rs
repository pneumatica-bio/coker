//! Sparse degree-two polynomial algebra used by compiler lowerings.

use std::collections::BTreeMap;

/// Canonical ordering for an unordered quadratic variable pair.
#[inline]
pub fn canonical_pair(a: u32, b: u32) -> (u32, u32) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

/// A sparse polynomial containing only constant, linear, and quadratic terms.
#[derive(Debug, Clone, PartialEq)]
pub struct Quadratic {
    /// Constant coefficient.
    pub constant: f64,
    /// Linear coefficients keyed by variable.
    pub linear: BTreeMap<u32, f64>,
    /// Quadratic coefficients keyed by canonical unordered variable pairs.
    pub quadratic: BTreeMap<(u32, u32), f64>,
}

impl Default for Quadratic {
    fn default() -> Self {
        Self::zero()
    }
}

impl Quadratic {
    /// Returns the additive identity.
    pub fn zero() -> Self {
        Self {
            constant: 0.0,
            linear: BTreeMap::new(),
            quadratic: BTreeMap::new(),
        }
    }

    /// Creates a constant polynomial.
    pub fn constant(value: f64) -> Self {
        let mut out = Self::zero();
        out.constant = value;
        out
    }

    /// Creates a linear monomial.
    pub fn variable(variable: u32, coefficient: f64) -> Self {
        let mut out = Self::zero();
        out.insert_linear(variable, coefficient);
        out
    }

    /// Adds a coefficient to a linear term, omitting exact zeros.
    pub fn insert_linear(&mut self, variable: u32, coefficient: f64) {
        add_entry(&mut self.linear, variable, coefficient);
    }

    /// Adds a coefficient to a quadratic term, canonicalizing its pair.
    pub fn insert_quadratic(&mut self, a: u32, b: u32, coefficient: f64) {
        add_entry(&mut self.quadratic, canonical_pair(a, b), coefficient);
    }

    /// Adds another polynomial to this one.
    pub fn add_assign(&mut self, rhs: &Self) {
        self.constant += rhs.constant;
        for (&key, &value) in &rhs.linear {
            add_entry(&mut self.linear, key, value);
        }
        for (&key, &value) in &rhs.quadratic {
            add_entry(&mut self.quadratic, key, value);
        }
        if self.constant == 0.0 {
            self.constant = 0.0;
        }
    }

    /// Subtracts another polynomial from this one.
    pub fn sub_assign(&mut self, rhs: &Self) {
        self.constant -= rhs.constant;
        for (&key, &value) in &rhs.linear {
            add_entry(&mut self.linear, key, -value);
        }
        for (&key, &value) in &rhs.quadratic {
            add_entry(&mut self.quadratic, key, -value);
        }
        if self.constant == 0.0 {
            self.constant = 0.0;
        }
    }

    /// Applies a coefficient transformation to every stored coefficient.
    pub fn map_coefficients(&mut self, mut map: impl FnMut(f64) -> f64) {
        self.constant = map(self.constant);
        self.linear.values_mut().for_each(|v| *v = map(*v));
        self.quadratic.values_mut().for_each(|v| *v = map(*v));
        self.retain_nonzero();
    }

    /// Negates all coefficients.
    pub fn neg_assign(&mut self) {
        self.map_coefficients(|x| -x);
    }

    /// Multiplies two polynomials, rejecting products above degree two.
    pub fn multiply(&self, rhs: &Self) -> Result<Self, DegreeError> {
        let mut out = Self::zero();
        out.constant = self.constant * rhs.constant;
        for (&x, &a) in &self.linear {
            add_entry(&mut out.linear, x, a * rhs.constant);
            for (&y, &b) in &rhs.linear {
                out.insert_quadratic(x, y, a * b);
            }
            if !rhs.quadratic.is_empty() {
                return Err(DegreeError);
            }
        }
        for (&y, &b) in &rhs.linear {
            add_entry(&mut out.linear, y, self.constant * b);
        }
        for (&pair, &value) in &self.quadratic {
            add_entry(&mut out.quadratic, pair, value * rhs.constant);
            if !rhs.linear.is_empty() || !rhs.quadratic.is_empty() {
                return Err(DegreeError);
            }
        }
        for (&pair, &value) in &rhs.quadratic {
            add_entry(&mut out.quadratic, pair, self.constant * value);
        }
        out.retain_nonzero();
        Ok(out)
    }

    /// Divides by a variable-independent scalar coefficient.
    pub fn divide_by(&mut self, divisor: f64) -> Result<(), DivideError> {
        if divisor == 0.0 {
            return Err(DivideError);
        }
        self.map_coefficients(|x| x / divisor);
        Ok(())
    }
    /// Divides by a polynomial only when that polynomial is a nonzero constant.
    pub fn divide_by_variable_independent(&mut self, divisor: &Self) -> Result<(), DivideError> {
        if !divisor.linear.is_empty() || !divisor.quadratic.is_empty() {
            return Err(DivideError);
        }
        self.divide_by(divisor.constant)
    }

    fn retain_nonzero(&mut self) {
        self.linear.retain(|_, v| *v != 0.0);
        self.quadratic.retain(|_, v| *v != 0.0);
        if self.constant == 0.0 {
            self.constant = 0.0;
        }
    }
}

fn add_entry<K: Ord>(map: &mut BTreeMap<K, f64>, key: K, value: f64) {
    if value == 0.0 {
        return;
    }
    let entry = map.entry(key).or_insert(0.0);

    *entry += value;
    if *entry == 0.0 {
        *entry = 0.0;
        map.retain(|_, v| *v != 0.0);
    }
}

/// Error returned when multiplication would produce a cubic-or-higher term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DegreeError;
/// Error returned when division has a zero divisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DivideError;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_ordering() {
        assert_eq!(canonical_pair(9, 2), (2, 9));
    }
    #[test]
    fn sparse_product() {
        let mut a = Quadratic::variable(2, 3.0);
        a.insert_linear(1, 2.0);
        let b = Quadratic::variable(1, 4.0);
        let p = a.multiply(&b).unwrap();
        assert_eq!(p.quadratic.get(&(1, 2)), Some(&12.0));
        assert_eq!(p.quadratic.len(), 2);
    }
    #[test]
    fn cubic_rejected() {
        let mut a = Quadratic::variable(1, 1.0);
        a.insert_quadratic(2, 3, 1.0);
        assert_eq!(a.multiply(&Quadratic::variable(4, 1.0)), Err(DegreeError));
    }
    #[test]
    fn deterministic_merge_and_zero() {
        let mut a = Quadratic::zero();
        a.insert_linear(4, 1.0);
        a.insert_linear(4, -1.0);
        a.insert_quadratic(3, 2, 1.0);
        a.insert_quadratic(2, 3, 2.0);
        assert_eq!(a.linear.len(), 0);
        assert_eq!(a.quadratic.get(&(2, 3)), Some(&3.0));
    }
}
