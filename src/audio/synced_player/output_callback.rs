use super::{CallbackOutputs, PreparedOutputCallback};
use crate::audio::{OutputBackendError, RendererFault};
use parking_lot::Mutex;
use rtrb::{Consumer, Producer, PushError, RingBuffer};
use std::mem;
use std::sync::Arc;

// Allocate the execution off the audio thread so a callback boundary only
// has to move its pointer. An empty value represents an unbound output.
type Execution = Option<Box<PreparedOutputCallback>>;

pub(super) struct CallbackSlot {
    active: Execution,
    commands: Consumer<Execution>,
    retired: Producer<Execution>,
}

pub(crate) struct OutputCallbackControl {
    commands: Producer<Execution>,
    retired: Consumer<Execution>,
    pub(super) errors: Arc<StreamErrors>,
}

pub(super) fn slot(
    initial: PreparedOutputCallback,
    outputs: CallbackOutputs,
) -> (CallbackSlot, OutputCallbackControl) {
    let (command_tx, command_rx) = RingBuffer::new(1);
    let (retired_tx, retired_rx) = RingBuffer::new(1);
    (
        CallbackSlot {
            active: Some(Box::new(initial)),
            commands: command_rx,
            retired: retired_tx,
        },
        OutputCallbackControl {
            commands: command_tx,
            retired: retired_rx,
            errors: Arc::new(StreamErrors::new(outputs)),
        },
    )
}

impl CallbackSlot {
    pub(super) fn at_boundary(&mut self) -> Option<&mut PreparedOutputCallback> {
        // Reserve room for the old execution before accepting a command. Once
        // its return is visible, no further buffer can use that execution.
        if let Ok(return_slot) = self.retired.write_chunk_uninit(1) {
            if let Ok(next) = self.commands.pop() {
                return_slot.fill_from_iter([mem::replace(&mut self.active, next)]);
            }
        }
        self.active.as_deref_mut()
    }
}

impl OutputCallbackControl {
    pub(crate) fn check_for_error(&self) -> Result<(), OutputBackendError> {
        self.errors.0.lock().check()
    }

    // The scope handoff will use these methods through the existing owner.
    // The CPAL fixture drives that boundary before application wiring lands.
    #[allow(dead_code)]
    pub(super) fn request(&mut self, next: Execution) -> Result<(), Execution> {
        let errors = next.is_some().then(|| self.errors.0.lock());
        if errors
            .as_ref()
            .is_some_and(|state| state.target.is_none() || state.terminal.is_some())
        {
            return Err(next);
        }
        self.commands
            .push(next)
            .map_err(|PushError::Full(next)| next)
    }

    /// `Some(None)` acknowledges a command accepted while the slot was empty.
    #[allow(dead_code)]
    pub(super) fn take_retired(&mut self) -> Option<Execution> {
        self.retired.pop().ok()
    }

    /// After retiring the old execution, select the replacement's fault target
    /// before publishing it. A terminal fault during the gap prevents reuse.
    #[allow(dead_code)]
    pub(super) fn set_error_target(
        &mut self,
        target: Option<CallbackOutputs>,
    ) -> Result<(), OutputBackendError> {
        let mut state = self.errors.0.lock();
        if target.is_some() {
            state.check()?;
        }
        state.target = target;
        Ok(())
    }
}

pub(super) struct StreamErrors(Mutex<ErrorState>);

struct ErrorState {
    target: Option<CallbackOutputs>,
    terminal: Option<OutputBackendError>,
}

impl ErrorState {
    fn check(&self) -> Result<(), OutputBackendError> {
        self.terminal.clone().map_or(Ok(()), Err)
    }
}

impl StreamErrors {
    pub(super) fn new(target: CallbackOutputs) -> Self {
        Self(Mutex::new(ErrorState {
            target: Some(target),
            terminal: None,
        }))
    }

    pub(super) fn record(&self, err: cpal::Error) {
        let fault = match err.kind() {
            cpal::ErrorKind::DeviceChanged => {
                log::info!("Audio output rerouted without stopping: {err}");
                return;
            }
            cpal::ErrorKind::RealtimeDenied => {
                log::warn!("Audio thread priority promotion failed (non-fatal): {err}");
                return;
            }
            cpal::ErrorKind::Xrun => {
                log::warn!("Audio underrun reported; backend retains the stream: {err}");
                return;
            }
            cpal::ErrorKind::DeviceNotAvailable | cpal::ErrorKind::StreamInvalidated => {
                RendererFault::OutputInvalidated
            }
            _ => RendererFault::CallbackFailed,
        };
        log::error!("Audio stream error: {err}");
        let message = err.to_string();
        let target = {
            let mut state = self.0.lock();
            state
                .terminal
                .get_or_insert_with(|| OutputBackendError::new(message.clone()));
            state.target.clone()
        };
        // RendererOwner fences late notifications to this exact scope. Release
        // the stream mutex before entering the owner to avoid lock inversion.
        if let Some(CallbackOutputs {
            error,
            renderer,
            scope,
        }) = target
        {
            *error.lock() = Some(message);
            let _ = renderer.fault(scope, fault);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::software_output::SoftwareOutputDevice;
    use super::super::{
        default_renderer_limits, make_output_callback, CallbackConfig, PlaybackQueue, SyncedPlayer,
        SyncedPlayerConfig,
    };
    use super::*;
    use crate::audio::{
        AudioFormat, Codec, GainControl, RendererOperationOutcome, RendererOwner,
        SyncDiagnosticsReader,
    };
    use crate::sync::ClockSync;
    use crate::DefaultClock;
    use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfig};
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    #[test]
    fn native_callback_replaces_execution_after_prior_return_on_the_same_stream() {
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 48_000,
            channels: 1,
            bit_depth: 32,
            codec_header: None,
        };
        let device = SoftwareOutputDevice::new(SupportedStreamConfig::new(
            1,
            48_000,
            SupportedBufferSize::Unknown,
            SampleFormat::F32,
        ));
        let clock = Arc::new(Mutex::new(ClockSync::new(Arc::new(DefaultClock::new()))));
        let player = SyncedPlayer::with_process_callback(
            format.clone(),
            Arc::clone(&clock),
            SyncedPlayerConfig::new(device.device()),
            Box::new(|samples| samples.fill(0.25)),
        )
        .unwrap();
        let owner = &player.renderer;
        let scope = player.scope();
        let lifecycle = device.lifecycle();
        assert_eq!(
            (lifecycle.opens, lifecycle.starts, lifecycle.drops),
            (1, 1, 0)
        );
        let stream = lifecycle.active_streams[0];
        let render = || device.render(stream, 8, Duration::ZERO).unwrap().samples;
        assert_eq!(render(), [0.25; 8]);

        assert_eq!(player.close(), RendererOperationOutcome::Applied);
        owner
            .with_output_callback_control(scope, |control| {
                control.set_error_target(None).unwrap();
                assert!(control.request(None).is_ok());
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        owner
            .with_output_callback_control(scope, |control| {
                assert!(control.request(None).is_ok());
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        let retired = owner
            .with_output_callback_control(scope, |control| {
                // The unread retirement kept the second command queued.
                assert!(control.request(None).is_err());
                control.take_retired()
            })
            .flatten();
        assert!(matches!(retired, Some(Some(_))));
        drop(retired);
        assert_eq!(render(), [0.0; 8]);

        let renderer = RendererOwner::new(default_renderer_limits(format.sample_rate).unwrap());
        let replacement_scope = renderer.mint_scope().unwrap();
        let (replacement, _worker) = make_output_callback(
            Arc::new(Mutex::new(PlaybackQueue::new())),
            Arc::clone(&clock),
            format,
            CallbackConfig {
                max_callback_frames: None,
                gain_control: GainControl::new(100, false),
                process_callback: Some(Box::new(|samples| samples.fill(0.5))),
                static_delay_us: Arc::new(AtomicU64::new(0)),
            },
            renderer.clone(),
            replacement_scope,
            SyncDiagnosticsReader::new(clock),
        )
        .unwrap();
        let replacement_target = CallbackOutputs {
            renderer,
            scope: replacement_scope,
            error: Arc::new(Mutex::new(None)),
        };
        owner
            .with_output_callback_control(scope, |control| {
                assert!(matches!(control.take_retired(), Some(None)));
                control
                    .set_error_target(Some(replacement_target.clone()))
                    .unwrap();
                assert!(control.request(Some(Box::new(replacement))).is_ok());
            })
            .unwrap();
        assert_eq!(render(), [0.5; 8]);
        assert_eq!(device.lifecycle(), lifecycle);

        let errors = owner
            .with_output_callback_control(scope, |control| {
                assert!(matches!(control.take_retired(), Some(None)));
                control.set_error_target(None).unwrap();
                assert!(control.request(None).is_ok());
                Arc::clone(&control.errors)
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        errors.record(cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable));
        let rebind = owner
            .with_output_callback_control(scope, |control| {
                control.set_error_target(Some(replacement_target))
            })
            .unwrap();
        assert!(
            rebind.is_err(),
            "device failure while unbound survives until release"
        );

        let ack = player.teardown().finalization().unwrap().ack;
        assert!(ack.stream_released() && ack.callback_stopped());
        let closed = device.lifecycle();
        assert_eq!(closed.drops, 1);
        assert!(closed.active_streams.is_empty());
        assert!(device.render(stream, 8, Duration::ZERO).is_none());
    }
}
