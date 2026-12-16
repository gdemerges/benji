//! Tampon circulaire mono, un écrivain (callback temps réel) / un lecteur
//! (mixeur), sans verrou : le thread audio n'attend jamais le thread Python.
//!
//! Même contrat que `_Ring` dans `benji/audio/system_capture.py` : un lecteur en
//! retard perd le plus ancien, une lecture trop longue est complétée par du
//! silence placé *devant* le son réel.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub struct Ring {
    // f32 stockés en bits : un lecteur doublé par l'écrivain peut lire un
    // échantillon trop récent, jamais provoquer un comportement indéfini.
    buf: Box<[AtomicU32]>,
    written: AtomicU64,
    read: AtomicU64,
    overruns: AtomicU64,
}

impl Ring {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: (0..capacity.max(1)).map(|_| AtomicU32::new(0)).collect(),
            written: AtomicU64::new(0),
            read: AtomicU64::new(0),
            overruns: AtomicU64::new(0),
        }
    }

    /// Écrivain unique. Publie une fois par bloc, via `commit`.
    pub fn writer(&self) -> Writer<'_> {
        Writer { ring: self, pos: self.written.load(Ordering::Relaxed) }
    }

    /// Lecteur unique. Renvoie le nombre d'échantillons réels déposés.
    pub fn read_into(&self, out: &mut [f32]) -> usize {
        let cap = self.buf.len() as u64;
        let written = self.written.load(Ordering::Acquire);
        let mut read = self.read.load(Ordering::Relaxed);
        if written - read > cap {
            self.overruns.fetch_add(1, Ordering::Relaxed);
            read = written - cap;
        }
        let take = (written - read).min(out.len() as u64) as usize;
        let pad = out.len() - take;
        out[..pad].fill(0.0);
        for (i, slot) in out[pad..].iter_mut().enumerate() {
            let idx = ((read + i as u64) % cap) as usize;
            *slot = f32::from_bits(self.buf[idx].load(Ordering::Relaxed));
        }
        self.read.store(read + take as u64, Ordering::Relaxed);
        take
    }

    pub fn available(&self) -> usize {
        let pending =
            self.written.load(Ordering::Acquire) - self.read.load(Ordering::Relaxed);
        pending.min(self.buf.len() as u64) as usize
    }

    pub fn overruns(&self) -> u64 {
        self.overruns.load(Ordering::Relaxed)
    }

    /// Oublie ce qui n'a pas été lu. À n'appeler que côté lecteur.
    pub fn clear(&self) {
        self.read.store(self.written.load(Ordering::Acquire), Ordering::Relaxed);
    }
}

pub struct Writer<'a> {
    ring: &'a Ring,
    pos: u64,
}

impl Writer<'_> {
    #[inline]
    pub fn push(&mut self, sample: f32) {
        let idx = (self.pos % self.ring.buf.len() as u64) as usize;
        self.ring.buf[idx].store(sample.to_bits(), Ordering::Relaxed);
        self.pos += 1;
    }

    pub fn commit(self) {
        self.ring.written.store(self.pos, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(r: &Ring, data: &[f32]) {
        let mut w = r.writer();
        data.iter().for_each(|s| w.push(*s));
        w.commit();
    }

    #[test]
    fn silence_devant_le_son_reel() {
        let r = Ring::new(8);
        write(&r, &[1.0, 2.0]);
        let mut out = [9.0; 4];
        assert_eq!(r.read_into(&mut out), 2);
        assert_eq!(out, [0.0, 0.0, 1.0, 2.0]);
        assert_eq!(r.available(), 0);
    }

    #[test]
    fn debordement_garde_le_plus_recent() {
        let r = Ring::new(4);
        write(&r, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(r.available(), 4);
        let mut out = [0.0; 4];
        r.read_into(&mut out);
        assert_eq!(out, [3.0, 4.0, 5.0, 6.0]);
        assert_eq!(r.overruns(), 1);
    }

    #[test]
    fn concurrence_sans_desordre() {
        let r = Ring::new(1024);
        let total = 200_000u32;
        std::thread::scope(|s| {
            s.spawn(|| {
                for block in (1..=total).collect::<Vec<_>>().chunks(170) {
                    while r.available() > 512 {
                        std::thread::yield_now();
                    }
                    write(&r, &block.iter().map(|v| *v as f32).collect::<Vec<_>>());
                }
            });
            let (mut next, mut out) = (1u32, [0.0f32; 128]);
            while next <= total {
                let n = r.read_into(&mut out);
                for v in &out[128 - n..] {
                    assert_eq!(*v, next as f32);
                    next += 1;
                }
            }
        });
        assert_eq!(r.overruns(), 0);
    }
}
