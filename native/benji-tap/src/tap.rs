//! Process tap Core Audio (macOS 14.2+) : tout ce que la machine joue, en mono,
//! sans pilote de boucle et sans le couper dans le casque.
//!
//! tap global → périphérique agrégé privé qui ne contient que lui → IOProc →
//! ré-échantillonnage → anneau. L'agrégat n'inclut volontairement aucun
//! périphérique de sortie : la capture n'est pas arrimée à un casque donné.

use std::ffi::{c_void, CStr};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject};
use objc2::msg_send;
use objc2_core_audio::*;
use objc2_core_audio_types::{
    kAudioFormatFlagIsFloat, kAudioFormatLinearPCM, AudioBufferList,
    AudioStreamBasicDescription, AudioTimeStamp,
};
use objc2_core_foundation::CFDictionary;
use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSString, NSUUID};

use crate::resample::Resampler;
use crate::ring::Ring;

type CreateTap = unsafe extern "C-unwind" fn(*mut AnyObject, *mut AudioObjectID) -> i32;
type DestroyTap = unsafe extern "C-unwind" fn(AudioObjectID) -> i32;

/// Résolution à l'exécution : liées en dur, ces fonctions empêcheraient le
/// module de se charger sur macOS 13, que Benji supporte encore.
fn symbol(name: &CStr) -> Option<NonNull<c_void>> {
    NonNull::new(unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) })
}

struct Api {
    class: &'static AnyClass,
    create: CreateTap,
    destroy: DestroyTap,
}

fn api() -> Option<Api> {
    let class = AnyClass::get(c"CATapDescription")?;
    let create = symbol(c"AudioHardwareCreateProcessTap")?;
    let destroy = symbol(c"AudioHardwareDestroyProcessTap")?;
    // SAFETY: signatures de CoreAudio/AudioHardwareTapping.h.
    unsafe {
        Some(Api {
            class,
            create: std::mem::transmute::<*mut c_void, CreateTap>(create.as_ptr()),
            destroy: std::mem::transmute::<*mut c_void, DestroyTap>(destroy.as_ptr()),
        })
    }
}

pub fn supported() -> bool {
    api().is_some()
}

/// Partagé entre le callback et Python, uniquement par atomiques.
pub struct Shared {
    pub ring: Ring,
    pub callbacks: AtomicU64,
    pub max_callback_ns: AtomicU64,
    peak: AtomicU32,
}

impl Shared {
    pub fn new(capacity: usize) -> Self {
        Self {
            ring: Ring::new(capacity),
            callbacks: AtomicU64::new(0),
            max_callback_ns: AtomicU64::new(0),
            peak: AtomicU32::new(0),
        }
    }

    pub fn peak(&self) -> f32 {
        f32::from_bits(self.peak.load(Ordering::Relaxed))
    }

    pub fn reset(&self) {
        self.ring.clear();
        self.callbacks.store(0, Ordering::Relaxed);
        self.max_callback_ns.store(0, Ordering::Relaxed);
        self.peak.store(0, Ordering::Relaxed);
    }
}

struct Context {
    shared: Arc<Shared>,
    resampler: Resampler,
}

/// Thread temps réel : ni verrou, ni allocation, ni GIL.
unsafe extern "C-unwind" fn io_proc(
    _device: AudioObjectID,
    _now: NonNull<AudioTimeStamp>,
    input: NonNull<AudioBufferList>,
    _input_time: NonNull<AudioTimeStamp>,
    _output: NonNull<AudioBufferList>,
    _output_time: NonNull<AudioTimeStamp>,
    client: *mut c_void,
) -> i32 {
    let started = Instant::now();
    // SAFETY: `client` est le Context de la Session, libéré après l'arrêt de l'IOProc.
    let ctx = unsafe { &mut *(client as *mut Context) };
    let list = unsafe { input.as_ref() };
    let buffer = &list.mBuffers[0];
    if list.mNumberBuffers == 0 || buffer.mData.is_null() || buffer.mNumberChannels == 0 {
        return 0;
    }
    let channels = buffer.mNumberChannels as usize;
    // SAFETY: format float32 vérifié avant le démarrage.
    let samples = unsafe {
        std::slice::from_raw_parts(buffer.mData as *const f32, buffer.mDataByteSize as usize / 4)
    };
    let mut peak = ctx.shared.peak();
    let mut writer = ctx.shared.ring.writer();
    for frame in samples.chunks_exact(channels) {
        let mono = frame.iter().sum::<f32>() / channels as f32;
        peak = peak.max(mono.abs());
        ctx.resampler.push(mono, |s| writer.push(s));
    }
    writer.commit();
    ctx.shared.peak.store(peak.to_bits(), Ordering::Relaxed);
    ctx.shared.callbacks.fetch_add(1, Ordering::Relaxed);
    ctx.shared
        .max_callback_ns
        .fetch_max(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    0
}

fn check(status: i32, what: &str) -> Result<(), String> {
    if status == 0 {
        return Ok(());
    }
    let code = status.to_be_bytes();
    if code.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        Err(format!("{what} : '{}' ({status})", String::from_utf8_lossy(&code)))
    } else {
        Err(format!("{what} : OSStatus {status}"))
    }
}

/// Capture en cours. `Drop` défait dans l'ordre inverse ce qui a été créé, y
/// compris quand `open` échoue à mi-chemin.
pub struct Session {
    api: Api,
    tap: AudioObjectID,
    device: AudioObjectID,
    proc_id: AudioDeviceIOProcID,
    context: *mut Context,
    pub source_rate: u32,
}

// SAFETY: les identifiants Core Audio s'utilisent depuis n'importe quel thread ;
// `context` n'est touché que par l'IOProc puis par Drop, une fois celui-ci arrêté.
unsafe impl Send for Session {}

impl Session {
    pub fn open(shared: Arc<Shared>, sample_rate: u32) -> Result<Self, String> {
        let api = api().ok_or("process taps indisponibles (macOS 14.2 minimum)")?;
        let mut s = Session {
            api,
            tap: 0,
            device: 0,
            proc_id: None,
            context: std::ptr::null_mut(),
            source_rate: 0,
        };
        objc2::rc::autoreleasepool(|_| s.build(shared, sample_rate))?;
        Ok(s)
    }

    fn build(&mut self, shared: Arc<Shared>, sample_rate: u32) -> Result<(), String> {
        let tap_uid = NSUUID::UUID();
        // SAFETY: sélecteurs et types de CoreAudio/CATapDescription.h.
        unsafe {
            let alloc: Allocated<AnyObject> = msg_send![self.api.class, alloc];
            let excluded = NSArray::<NSNumber>::new();
            let desc: Retained<AnyObject> =
                msg_send![alloc, initMonoGlobalTapButExcludeProcesses: &*excluded];
            let _: () = msg_send![&desc, setUUID: &*tap_uid];
            let _: () = msg_send![&desc, setName: &*NSString::from_str("Benji")];
            let _: () = msg_send![&desc, setPrivate: true];
            check(
                (self.api.create)(Retained::as_ptr(&desc) as *mut AnyObject, &mut self.tap),
                "création du tap",
            )?;
        }

        let format = self.tap_format()?;
        if format.mFormatID != kAudioFormatLinearPCM
            || format.mFormatFlags & kAudioFormatFlagIsFloat == 0
            || format.mBitsPerChannel != 32
            || format.mSampleRate < 1.0
        {
            return Err("format de tap inattendu (float32 PCM requis)".into());
        }
        self.source_rate = format.mSampleRate as u32;

        let description = aggregate_description(&tap_uid.UUIDString());
        // SAFETY: NSDictionary et CFDictionary sont « toll-free bridged ».
        unsafe {
            let cf = &*(Retained::as_ptr(&description) as *const CFDictionary);
            check(
                AudioHardwareCreateAggregateDevice(cf, NonNull::from(&mut self.device)),
                "création du périphérique agrégé",
            )?;
            self.context = Box::into_raw(Box::new(Context {
                shared,
                resampler: Resampler::new(self.source_rate as usize, sample_rate as usize),
            }));
            check(
                AudioDeviceCreateIOProcID(
                    self.device,
                    Some(io_proc),
                    self.context as *mut c_void,
                    NonNull::from(&mut self.proc_id),
                ),
                "création de l'IOProc",
            )?;
            check(AudioDeviceStart(self.device, self.proc_id), "démarrage")
        }
    }

    fn tap_format(&self) -> Result<AudioStreamBasicDescription, String> {
        let mut address = AudioObjectPropertyAddress {
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        // SAFETY: structure C de scalaires, et `size` correspond à `format`.
        unsafe {
            let mut format: AudioStreamBasicDescription = std::mem::zeroed();
            let mut size = size_of::<AudioStreamBasicDescription>() as u32;
            check(
                AudioObjectGetPropertyData(
                    self.tap,
                    NonNull::from(&mut address),
                    0,
                    std::ptr::null(),
                    NonNull::from(&mut size),
                    NonNull::from(&mut format).cast(),
                ),
                "lecture du format",
            )?;
            Ok(format)
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: chaque identifiant n'est détruit que s'il a été créé ; le
        // contexte n'est libéré qu'une fois l'IOProc arrêté et retiré.
        unsafe {
            if self.proc_id.is_some() {
                AudioDeviceStop(self.device, self.proc_id);
                AudioDeviceDestroyIOProcID(self.device, self.proc_id);
            }
            if self.device != 0 {
                AudioHardwareDestroyAggregateDevice(self.device);
            }
            if self.tap != 0 {
                (self.api.destroy)(self.tap);
            }
            if !self.context.is_null() {
                drop(Box::from_raw(self.context));
            }
        }
    }
}

fn aggregate_description(tap_uid: &NSString) -> Retained<NSDictionary<NSString, AnyObject>> {
    fn key(k: &CStr) -> Retained<NSString> {
        NSString::from_str(k.to_str().unwrap_or_default())
    }
    fn dict(entries: &[(&CStr, &AnyObject)]) -> Retained<NSDictionary<NSString, AnyObject>> {
        let keys: Vec<_> = entries.iter().map(|(k, _)| key(k)).collect();
        let keys: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
        let values: Vec<&AnyObject> = entries.iter().map(|(_, v)| *v).collect();
        NSDictionary::from_slices(&keys, &values)
    }

    let yes = NSNumber::new_bool(true);
    let sub_tap = dict(&[
        (kAudioSubTapUIDKey, tap_uid),
        (kAudioSubTapDriftCompensationKey, &yes),
    ]);
    let taps = NSArray::from_retained_slice(&[sub_tap]);
    let uid = NSString::from_str(&format!("benji-tap-{tap_uid}"));
    dict(&[
        (kAudioAggregateDeviceNameKey, &NSString::from_str("Benji")),
        (kAudioAggregateDeviceUIDKey, &uid),
        // Privé : invisible des autres apps et des Réglages Son.
        (kAudioAggregateDeviceIsPrivateKey, &yes),
        (kAudioAggregateDeviceTapListKey, &taps),
        (kAudioAggregateDeviceTapAutoStartKey, &yes),
    ])
}
