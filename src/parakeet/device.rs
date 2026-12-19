//! Where macOS runs a GGUF speech model: Settings › Speech engine
//! (`transcription_device`), fixed for the launch.
//!
//! ggml's Metal kernels target Apple silicon; on an Intel Mac's AMD or Intel
//! GPU they can return garbage (one token repeated), so Auto uses the CPU
//! there. The CPU needs no GPU at all.

use std::sync::OnceLock;

use transcribe_cpp::Backend;

use crate::app_settings::TranscriptionDevice;

/// The Speech engine this launch loads models with: the first one applied, or
/// the saved one for a command that never loads settings.
static LAUNCH_DEVICE: OnceLock<TranscriptionDevice> = OnceLock::new();

/// Records Settings › Speech engine. Only the first call takes effect; a later
/// change applies when Hex restarts.
pub(crate) fn set_device(device: TranscriptionDevice) {
    let _ = LAUNCH_DEVICE.set(device);
}

fn launch_device() -> TranscriptionDevice {
    *LAUNCH_DEVICE.get_or_init(|| {
        if cfg!(test) {
            TranscriptionDevice::Auto
        } else {
            crate::app_settings::AppSettings::saved_transcription_device()
        }
    })
}

/// The backend models load on in this launch.
pub(crate) fn backend() -> Backend {
    backend_for(launch_device(), cfg!(target_arch = "aarch64"))
}

/// Whether choosing `device` changes where models run only after a restart.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn needs_restart(device: TranscriptionDevice) -> bool {
    let apple_silicon = cfg!(target_arch = "aarch64");
    backend_for(device, apple_silicon) != backend_for(launch_device(), apple_silicon)
}

fn backend_for(device: TranscriptionDevice, apple_silicon: bool) -> Backend {
    match device {
        TranscriptionDevice::Cpu => Backend::Cpu,
        TranscriptionDevice::Gpu => Backend::Metal,
        TranscriptionDevice::Auto if apple_silicon => Backend::Metal,
        TranscriptionDevice::Auto => Backend::Cpu,
    }
}

/// The `transcribe_cpp::Device::kind` a model loaded on `backend` reports.
pub(crate) fn expected_kind(backend: Backend) -> &'static str {
    if backend == Backend::Cpu {
        "cpu"
    } else {
        "metal"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_uses_metal_only_on_apple_silicon() {
        assert_eq!(backend_for(TranscriptionDevice::Auto, true), Backend::Metal);
        assert_eq!(backend_for(TranscriptionDevice::Auto, false), Backend::Cpu);
    }

    #[test]
    fn an_explicit_choice_wins_on_every_mac() {
        for apple_silicon in [true, false] {
            assert_eq!(
                backend_for(TranscriptionDevice::Cpu, apple_silicon),
                Backend::Cpu
            );
            assert_eq!(
                backend_for(TranscriptionDevice::Gpu, apple_silicon),
                Backend::Metal
            );
        }
    }
}
