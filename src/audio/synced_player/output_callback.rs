use super::{CallbackOutputs, NativeOutputFormat, PreparedOutputCallback};
use crate::audio::{OutputBackendError, RendererFault};
use parking_lot::Mutex;
use rtrb::{Consumer, Producer, PushError, RingBuffer};
use std::mem;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    pub(super) format: NativeOutputFormat,
}

pub(super) fn slot(
    initial: PreparedOutputCallback,
    outputs: CallbackOutputs,
    format: NativeOutputFormat,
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
            format,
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

    /// Linearize a handoff against the stream's physical fault latch.
    pub(crate) fn publish_if_healthy<T>(&self, publish: impl FnOnce() -> T) -> Option<T> {
        let errors = self.errors.0.lock();
        errors.terminal.is_none().then(publish)
    }

    pub(super) fn install(
        &mut self,
        callback: Box<PreparedOutputCallback>,
        outputs: CallbackOutputs,
    ) -> Result<(), OutputBackendError> {
        self.set_error_target(Some(outputs))?;
        self.request(Some(callback)).map_err(|_| {
            self.check_for_error()
                .err()
                .unwrap_or_else(|| OutputBackendError::new("native callback rejected replacement"))
        })
    }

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
    pub(super) fn take_retired(&mut self) -> Option<Execution> {
        self.retired.pop().ok()
    }

    /// After retiring the old execution, select the replacement's fault target
    /// before publishing it. A terminal fault during the gap prevents reuse.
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

    /// Called by the winning finalizer after it closes the media scope and
    /// extracts the stream from the owner. Drop the retired execution here,
    /// after the native callback has handed it back.
    pub(crate) fn retire_until(&mut self, deadline: Instant, cancelled: impl Fn() -> bool) -> bool {
        let mut requested = false;
        loop {
            if Instant::now() >= deadline || cancelled() || self.check_for_error().is_err() {
                return false;
            }
            // A rebound stream can still have its empty installation receipt.
            // Reclaim it so the next native callback can return our execution.
            if let Some(Some(execution)) = self.take_retired() {
                drop(execution);
                return requested && self.set_error_target(None).is_ok();
            }
            if !requested {
                requested = self.request(None).is_ok();
            }
            std::thread::park_timeout(
                deadline
                    .saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(1)),
            );
        }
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
        default_renderer_limits, make_output_callback, CallbackConfig, OutputRetirement,
        PlaybackQueue, SyncedPlayer, SyncedPlayerConfig,
    };
    use super::*;
    use crate::audio::{
        AudioBuffer, AudioFormat, Codec, EnqueueOutcome, GainControl, RendererOperationOutcome,
        RendererOwner, SyncDiagnosticsReader, TerminalState,
    };
    use crate::sync::{Clock, ClockSync};
    use crate::DefaultClock;
    use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfig};
    use std::sync::atomic::AtomicU64;
    use std::thread;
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
            .with_output_callback_control(scope, false, |control| {
                control.set_error_target(None).unwrap();
                assert!(control.request(None).is_ok());
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        owner
            .with_output_callback_control(scope, false, |control| {
                assert!(control.request(None).is_ok());
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        let retired = owner
            .with_output_callback_control(scope, false, |control| {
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
                media_output_callback: None,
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
            .with_output_callback_control(scope, false, |control| {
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
            .with_output_callback_control(scope, false, |control| {
                assert!(matches!(control.take_retired(), Some(None)));
                control.set_error_target(None).unwrap();
                assert!(control.request(None).is_ok());
                Arc::clone(&control.errors)
            })
            .unwrap();
        assert_eq!(render(), [0.0; 8]);
        errors.record(cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable));
        let rebind = owner
            .with_output_callback_control(scope, false, |control| {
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

    fn mono_output() -> (SoftwareOutputDevice, AudioFormat) {
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 1_000,
            channels: 1,
            bit_depth: 32,
            codec_header: None,
        };
        let device = SoftwareOutputDevice::new(SupportedStreamConfig::new(
            1,
            format.sample_rate,
            SupportedBufferSize::Unknown,
            SampleFormat::F32,
        ));
        (device, format)
    }

    #[test]
    fn native_retirement_rebinds_the_same_stream_and_preserves_final_media_boundary() {
        let (device, format) = mono_output();
        let raw = Arc::new(DefaultClock::new());
        let clock = Arc::new(Mutex::new(ClockSync::new_same_clock(raw.clone())));
        let old = SyncedPlayer::new(
            format.clone(),
            Arc::clone(&clock),
            SyncedPlayerConfig::new(device.device()),
        )
        .unwrap();
        let initially_open = device.lifecycle();
        let id = initially_open.active_streams[0];
        let drive_until_sound = || {
            let deadline = Instant::now() + Duration::from_secs(2);
            loop {
                let output = device.render(id, 1, Duration::ZERO).unwrap();
                if output.samples[0] != 0.0 {
                    return output.samples[0];
                }
                assert!(
                    Instant::now() < deadline,
                    "native callback must present PCM"
                );
                thread::park_timeout(Duration::from_millis(1));
            }
        };
        let audio_start = raw.now_micros();
        let input = |stamp, sample| AudioBuffer {
            timestamp: stamp,
            samples: Arc::from([sample; 1_000]),
            format: format.clone(),
        };
        assert!(matches!(
            old.enqueue(input(audio_start, 1 << 29)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(drive_until_sound(), 0.25);
        let last_media = old.media_boundary_us().unwrap().unwrap();
        assert!((audio_start + 1_000..=audio_start + 1_000_000).contains(&last_media));

        let retire = |player: &SyncedPlayer| {
            let deadline = Instant::now() + Duration::from_secs(2);
            thread::scope(|threads| {
                let retiring = threads.spawn(move || player.retire_output(deadline));
                while !retiring.is_finished() && Instant::now() < deadline {
                    if matches!(
                        player.renderer.terminal_state(player.scope()),
                        Ok(TerminalState::Finalizing { .. })
                    ) {
                        if let Some(output) = device.render(id, 1, Duration::ZERO) {
                            assert_eq!(output.samples, [0.0]);
                        }
                    }
                    thread::park_timeout(Duration::from_millis(1));
                }
                retiring.join().unwrap()
            })
        };
        let OutputRetirement::Retained {
            media_boundary_us,
            stream,
            finalization,
        } = retire(&old)
        else {
            panic!("the next callback returns the old execution and keeps the stream");
        };
        assert_eq!(media_boundary_us, Some(last_media));
        assert!(finalization.ack.media_retired());
        assert!(!finalization.ack.stream_released() && !finalization.ack.callback_stopped());
        assert_eq!(old.teardown().finalization(), Some(finalization));
        assert_eq!(
            old.enqueue(input(audio_start, 1 << 29)),
            EnqueueOutcome::Closed
        );

        let renderer = RendererOwner::new(default_renderer_limits(format.sample_rate).unwrap());
        let scope = renderer.mint_scope().unwrap();
        let next = SyncedPlayer::rebind_with_renderer(
            stream,
            format.clone(),
            clock,
            SyncedPlayerConfig::new(device.device()),
            renderer,
            scope,
        )
        .unwrap();
        assert!(matches!(
            next.enqueue(input(raw.now_micros(), -(1 << 29))),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(drive_until_sound(), -0.25);
        assert_eq!(device.lifecycle(), initially_open);

        let OutputRetirement::Retained { stream, .. } = retire(&next) else {
            panic!("the rebound execution can also be retired");
        };
        let released = stream.release();
        assert!(released.stream_released() && released.callback_stopped());
        assert_eq!(device.lifecycle().drops, 1);
        assert!(device.render(id, 1, Duration::ZERO).is_none());
    }

    #[test]
    fn native_retirement_deadline_falls_back_to_full_release() {
        let (device, format) = mono_output();
        let player = SyncedPlayer::new(
            format,
            Arc::new(Mutex::new(ClockSync::new_same_clock(Arc::new(
                DefaultClock::new(),
            )))),
            SyncedPlayerConfig::new(device.device()),
        )
        .unwrap();
        let OutputRetirement::Finalized { outcome, .. } = player.retire_output(Instant::now())
        else {
            panic!("an expired callback deadline must release the stream");
        };
        let ack = outcome.finalization().unwrap().ack;
        assert!(ack.stream_released() && ack.callback_stopped());
        assert!(!ack.media_retired());
        assert_eq!(device.lifecycle().drops, 1);
    }

    #[test]
    fn native_retirement_yields_to_a_racing_full_release_before_transfer() {
        let (device, format) = mono_output();
        let clock = Arc::new(Mutex::new(ClockSync::new_same_clock(Arc::new(
            DefaultClock::new(),
        ))));
        let player =
            SyncedPlayer::new(format, clock, SyncedPlayerConfig::new(device.device())).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        thread::scope(|threads| {
            let (finished, outcome) = std::sync::mpsc::channel();
            let player = &player;
            threads.spawn(move || {
                assert!(finished.send(player.retire_output(deadline)).is_ok());
            });
            while !matches!(
                player.renderer.terminal_state(player.scope()),
                Ok(TerminalState::Finalizing { .. })
            ) {
                assert!(
                    Instant::now() < deadline,
                    "retirement did not claim the stream"
                );
                thread::yield_now();
            }

            let full_release = threads.spawn(move || player.teardown());
            // No audio callback is driven. A full request must wake the original
            // claimant through its release flag before the retirement deadline.
            let OutputRetirement::Finalized { outcome, .. } = outcome
                .recv_timeout(Duration::from_secs(1))
                .expect("full release must interrupt the wait for an audio callback")
            else {
                panic!("full release leaves no retained handle");
            };
            let proof = outcome.finalization().unwrap();
            assert!(proof.ack.stream_released() && proof.ack.callback_stopped());
            assert_eq!(full_release.join().unwrap().finalization(), Some(proof));
        });
        assert_eq!(device.lifecycle().drops, 1);
    }
}
