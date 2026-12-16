//! Ré-échantillonnage polyphasé en flux, sans allocation après construction.
//!
//! L'état est conservé d'un bloc à l'autre, et un passe-bas précède la
//! décimation : ce qui dépasse 8 kHz est coupé au lieu de se replier dans la
//! bande de la parole, comme le ferait une interpolation linéaire.

use std::f64::consts::PI;

/// Longueur du filtre, en échantillons de la cadence la plus basse.
const FILTER_SPAN: f64 = 32.0;
/// Coupure, en fraction de la fréquence de Nyquist la plus basse.
const CUTOFF: f64 = 0.9;

pub struct Resampler {
    up: usize,
    down: usize,
    taps: usize,
    /// `up` sous-filtres de `taps` coefficients, chacun du plus ancien au plus récent.
    coefs: Vec<f32>,
    /// Historique écrit en double, pour en lire toujours une tranche contiguë.
    hist: Vec<f32>,
    head: usize,
    phase: usize,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Resampler {
    pub fn new(src: usize, dst: usize) -> Self {
        let g = gcd(src, dst);
        let (up, down) = (dst / g, src / g);
        if up == down {
            return Self {
                up, down, taps: 1, coefs: vec![1.0], hist: vec![0.0; 2], head: 0, phase: 0,
            };
        }
        let widest = up.max(down) as f64;
        let taps = (FILTER_SPAN * widest / up as f64).ceil() as usize;
        let len = taps * up;
        let fc = CUTOFF / widest; // relative à Nyquist de la cadence interne
        let mid = (len - 1) as f64 / 2.0;
        let proto: Vec<f64> = (0..len)
            .map(|i| {
                let x = i as f64 - mid;
                let sinc = if x == 0.0 { fc } else { (PI * fc * x).sin() / (PI * x) };
                let w = 2.0 * PI * i as f64 / (len - 1) as f64;
                sinc * (0.42 - 0.5 * w.cos() + 0.08 * (2.0 * w).cos()) // Blackman
            })
            .collect();
        let mut coefs = vec![0.0f32; len];
        for p in 0..up {
            // Gain unité par phase : un signal continu ressort sans ondulation.
            let sum: f64 = (0..taps).map(|j| proto[p + j * up]).sum();
            for j in 0..taps {
                coefs[p * taps + (taps - 1 - j)] = (proto[p + j * up] / sum) as f32;
            }
        }
        Self { up, down, taps, coefs, hist: vec![0.0; taps * 2], head: 0, phase: 0 }
    }

    #[inline]
    pub fn push(&mut self, sample: f32, mut emit: impl FnMut(f32)) {
        self.hist[self.head] = sample;
        self.hist[self.head + self.taps] = sample;
        self.head = (self.head + 1) % self.taps;
        while self.phase < self.up {
            let window = &self.hist[self.head..self.head + self.taps];
            let coefs = &self.coefs[self.phase * self.taps..(self.phase + 1) * self.taps];
            emit(window.iter().zip(coefs).map(|(x, c)| x * c).sum());
            self.phase += self.down;
        }
        self.phase -= self.up;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(src: usize, freq: f64) -> Vec<f32> {
        let mut r = Resampler::new(src, 16_000);
        let mut out = Vec::new();
        for i in 0..src {
            r.push((2.0 * PI * freq * i as f64 / src as f64).sin() as f32, |s| out.push(s));
        }
        out
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    #[test]
    fn duree_et_niveau_conserves() {
        for src in [16_000, 24_000, 44_100, 48_000, 96_000, 8_000] {
            let out = tone(src, 1_000.0);
            assert!((out.len() as i64 - 16_000).abs() <= 1, "{src}: {}", out.len());
            assert!((rms(&out[500..]) - 0.5f64.sqrt()).abs() < 0.01, "{src}: {}", rms(&out[500..]));
        }
    }

    #[test]
    fn pas_de_repliement() {
        for src in [44_100, 48_000] {
            let level = rms(&tone(src, 12_000.0)[500..]);
            assert!(level < 0.001, "{src}: {level}");
        }
    }
}
