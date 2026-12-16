//! Module Python `benji_tap`. `SystemTap` reprend la surface de
//! `SystemAudioCapture` (`start`, `stop`, `ring.read`) : `AudioMixer` l'accepte
//! tel quel.

pub mod resample;
pub mod ring;
#[cfg(target_os = "macos")]
pub mod tap;

#[cfg(target_os = "macos")]
#[pyo3::pymodule]
mod benji_tap {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    use numpy::{PyArray1, PyArrayMethods};
    use pyo3::prelude::*;

    use crate::tap::{self, Session, Shared};

    const RING_SECONDS: u32 = 2;

    #[derive(Default)]
    struct State {
        session: Option<Session>,
        last_error: Option<String>,
        source_rate: u32,
    }

    #[pyclass(frozen)]
    struct SystemTap {
        sample_rate: u32,
        shared: Arc<Shared>,
        state: Mutex<State>,
    }

    impl SystemTap {
        fn state(&self) -> MutexGuard<'_, State> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    #[pymethods]
    impl SystemTap {
        #[new]
        #[pyo3(signature = (sample_rate = 16000))]
        fn new(sample_rate: u32) -> PyResult<Self> {
            if !(8_000..=192_000).contains(&sample_rate) {
                return Err(pyo3::exceptions::PyValueError::new_err("sample_rate hors bornes"));
            }
            Ok(Self {
                sample_rate,
                shared: Arc::new(Shared::new((RING_SECONDS * sample_rate) as usize)),
                state: Mutex::default(),
            })
        }

        /// Démarre la capture. Faux en cas d'échec, détaillé dans `last_error`.
        fn start(&self, py: Python<'_>) -> bool {
            // Hors GIL : la première ouverture peut attendre le système.
            py.detach(|| {
                let mut state = self.state();
                if state.session.is_some() {
                    return true;
                }
                self.shared.reset();
                match Session::open(self.shared.clone(), self.sample_rate) {
                    Ok(session) => {
                        state.source_rate = session.source_rate;
                        state.session = Some(session);
                        state.last_error = None;
                        true
                    }
                    Err(e) => {
                        state.last_error = Some(e);
                        false
                    }
                }
            })
        }

        fn stop(&self, py: Python<'_>) {
            py.detach(|| drop(self.state().session.take()));
        }

        /// Exactement `n` échantillons float32, complétés par du silence devant.
        fn read<'py>(&self, py: Python<'py>, n: usize) -> Bound<'py, PyArray1<f32>> {
            let out = PyArray1::<f32>::zeros(py, n, false);
            // SAFETY: tableau neuf et contigu, aucune autre référence n'existe.
            if let Ok(slice) = unsafe { out.as_slice_mut() } {
                self.shared.ring.read_into(slice);
            }
            out
        }

        /// `AudioMixer` lit `system.ring.read(n)`.
        #[getter]
        fn ring(slf: Py<Self>) -> Py<Self> {
            slf
        }

        #[getter]
        fn available(&self) -> usize {
            self.shared.ring.available()
        }

        #[getter]
        fn overruns(&self) -> u64 {
            self.shared.ring.overruns()
        }

        #[getter]
        fn callbacks(&self) -> u64 {
            self.shared.callbacks.load(Ordering::Relaxed)
        }

        #[getter]
        fn max_callback_us(&self) -> f64 {
            self.shared.max_callback_ns.load(Ordering::Relaxed) as f64 / 1000.0
        }

        /// Crête depuis `start`. Reste à 0 si rien ne joue **ou** si
        /// l'autorisation manque : macOS livre alors du silence, sans erreur.
        #[getter]
        fn peak(&self) -> f32 {
            self.shared.peak()
        }

        #[getter]
        fn source_rate(&self) -> u32 {
            self.state().source_rate
        }

        #[getter]
        fn last_error(&self) -> Option<String> {
            self.state().last_error.clone()
        }
    }

    /// Vrai si ce macOS sait faire des process taps (14.2+).
    #[pyfunction]
    fn supported() -> bool {
        tap::supported()
    }
}
