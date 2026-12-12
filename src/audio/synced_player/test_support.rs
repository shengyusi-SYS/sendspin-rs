//! Hermetic fixtures for Sendspin rendering. Drive the preparation worker
//! directly with a synthetic clock, or exercise the CPAL stream lifecycle with
//! a software device that invokes the callback on demand.
use super::*;
use crate::sync::Clock;
use cpal::{OutputStreamTimestamp, OutputTimestampSource, StreamInstant};

pub use super::software_output::{
    SoftwareOutputBlock, SoftwareOutputDevice, SoftwareOutputLifecycle, SoftwareOutputStreamId,
};

struct TestClock(Instant);
impl Clock for TestClock {
    fn now_micros(&self) -> i64 {
        0
    }
    fn micros_to_instant(&self, micros: i64) -> Option<Instant> {
        self.0
            .checked_add(Duration::from_micros(micros.try_into().ok()?))
    }
    fn instant_to_micros(&self, instant: Instant) -> i64 {
        instant.duration_since(self.0).as_micros() as i64
    }
}

/// The player is shared independently of the driver: enqueue and callback do not
/// acquire a harness-wide lock. Drop the driver and player to release all resources.
pub struct HeadlessPlayerHarness {
    player: Arc<SyncedPlayer>,
    callback: PreparedOutputCallback,
    worker: runtime::Worker,
    origin: Instant,
}

impl HeadlessPlayerHarness {
    pub fn new(format: AudioFormat, limits: RendererQueueLimits) -> Result<Self, OpenError> {
        let origin = Instant::now();
        let clock = Arc::new(Mutex::new(ClockSync::new_same_clock(Arc::new(TestClock(
            origin,
        )))));
        let renderer = RendererOwner::new(limits);
        let scope = renderer.mint_scope()?;
        Self::with_clock_and_renderer(format, clock, renderer, scope, origin)
    }

    /// Run the regular callback in the clock and renderer scope already owned by the caller.
    pub fn with_clock_and_renderer(
        format: AudioFormat,
        clock: Arc<Mutex<ClockSync>>,
        renderer: RendererOwner,
        scope: PlayerScope,
        origin: Instant,
    ) -> Result<Self, OpenError> {
        Self::build(format, clock, renderer, scope, origin, None)
    }

    /// Exercise device format adaptation using the production enqueue and callback.
    pub fn with_format_adapter(
        source: AudioFormat,
        format: AudioFormat,
        clock: Arc<Mutex<ClockSync>>,
        renderer: RendererOwner,
        scope: PlayerScope,
        origin: Instant,
        adapter: impl PcmFormatAdapter + 'static,
    ) -> Result<Self, OpenError> {
        validate_output_format(&source)?;
        let adaptation = DevicePcmAdaptation {
            source,
            adapter: Mutex::new(Box::new(adapter)),
        };
        Self::build(format, clock, renderer, scope, origin, Some(adaptation))
    }

    fn build(
        format: AudioFormat,
        clock: Arc<Mutex<ClockSync>>,
        renderer: RendererOwner,
        scope: PlayerScope,
        origin: Instant,
        adaptation: Option<DevicePcmAdaptation>,
    ) -> Result<Self, OpenError> {
        validate_output_format(&format)?;
        let queue = Arc::new(Mutex::new(PlaybackQueue::new()));
        let gain = GainControl::new(100, false);
        let static_delay_us = Arc::new(AtomicU64::new(0));
        let diagnostics = SyncDiagnosticsReader::new(clock.clone());
        let (callback, worker) = make_output_callback(
            queue.clone(),
            clock,
            format.clone(),
            CallbackConfig {
                media_output_callback: None,
                max_callback_frames: None,
                gain_control: gain.clone(),
                process_callback: None,
                static_delay_us: static_delay_us.clone(),
            },
            renderer.clone(),
            scope,
            diagnostics.clone(),
        )
        .map_err(|error| OpenError::Backend(OutputBackendError::new(error.to_string())))?;
        let source_age = queue
            .lock()
            .publication
            .clone()
            .expect("prepared publication installed");
        let player = Arc::new(SyncedPlayer {
            source_age,
            diagnostics,
            format,
            adaptation,
            queue,
            renderer,
            scope,
            last_error: Arc::new(Mutex::new(None)),
            gain,
            static_delay_us,
        });
        Ok(Self {
            player,
            callback,
            worker,
            origin,
        })
    }

    /// Observe the same media selections as a configured device callback.
    pub fn set_media_output_callback(&mut self, callback: MediaOutputCallback) {
        self.callback.config.media_output_callback = Some(callback);
    }

    pub fn player(&self) -> Arc<SyncedPlayer> {
        self.player.clone()
    }

    /// Advance the non-realtime worker between two simulated device callbacks.
    pub fn prepare_at(&mut self, now_us: u64) {
        self.worker
            .step(self.origin + Duration::from_micros(now_us));
    }

    /// `now_us` is the callback time; `latency_us` supplies trusted device
    /// presentation timing, matching the existing production callback fixture.
    pub fn render_at(&mut self, now_us: u64, latency_us: u64, frames: usize) -> Vec<f32> {
        let captured_at = self.origin + Duration::from_micros(now_us);
        self.worker.step(captured_at);
        let mut output = vec![0.0; frames * usize::from(self.player.format.channels)];
        let callback = StreamInstant::from_nanos(now_us * 1_000);
        self.callback.render(
            &mut output,
            OutputStreamTimestamp {
                callback,
                playback: callback + Duration::from_micros(latency_us),
            },
            OutputTimestampSource::DevicePresentation,
            None,
            captured_at,
        );
        self.worker.step(captured_at);
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::Codec;
    use std::sync::atomic::AtomicUsize;

    struct BufferedTail {
        tail: Option<AdaptedPcm>,
        calls: Arc<AtomicUsize>,
    }

    impl PcmFormatAdapter for BufferedTail {
        fn output_frame_bound(&self, input_frames: usize) -> usize {
            if input_frames == 0 {
                usize::from(self.tail.is_some())
            } else {
                input_frames - 1
            }
        }

        fn push(
            &mut self,
            mut buffer: AudioBuffer,
            source_time: SourceFrameTime,
        ) -> Result<Option<AdaptedPcm>, Error> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let last = buffer.samples.len() - 1;
            self.tail = Some(AdaptedPcm {
                buffer: AudioBuffer {
                    timestamp: buffer.timestamp + (last as i64 * 1_000_000 / 48_000),
                    samples: Arc::from(&buffer.samples[last..]),
                    format: buffer.format.clone(),
                },
                source_time,
                media_end_us: None,
            });
            buffer.samples = Arc::from(&buffer.samples[..last]);
            Ok(Some(AdaptedPcm {
                buffer,
                source_time,
                media_end_us: None,
            }))
        }

        fn finish(&mut self) -> Result<Option<AdaptedPcm>, Error> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.tail.take())
        }

        fn clear(&mut self) {
            self.tail = None;
        }
    }

    #[test]
    fn device_adaptation_checks_capacity_before_consuming_input_or_tail() {
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 48_000,
            channels: 1,
            bit_depth: 32,
            codec_header: None,
        };
        let origin = Instant::now();
        let clock = Arc::new(Mutex::new(ClockSync::new_same_clock(Arc::new(TestClock(
            origin,
        )))));
        let renderer = RendererOwner::new(RendererQueueLimits::new(4, 2, 4).unwrap());
        let scope = renderer.mint_scope().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let harness = HeadlessPlayerHarness::with_format_adapter(
            format.clone(),
            format.clone(),
            clock,
            renderer,
            scope,
            origin,
            BufferedTail {
                tail: None,
                calls: Arc::clone(&calls),
            },
        )
        .unwrap();
        let player = harness.player();
        let input = |timestamp| AudioBuffer {
            timestamp,
            samples: Arc::from([i32::MAX / 4; 5]),
            format: format.clone(),
        };
        assert_eq!(
            player.enqueue_with_source_time(input(1_000_000), SourceFrameTime::Unknown),
            EnqueueOutcome::FormatMismatch,
        );
        assert!(matches!(
            player.enqueue_source_pcm(input(1_000_000), SourceFrameTime::Unknown),
            EnqueueOutcome::Accepted {
                queued_frames: 4,
                ..
            }
        ));
        assert!(matches!(
            player.enqueue_source_pcm(input(1_000_104), SourceFrameTime::Unknown),
            EnqueueOutcome::Full { .. }
        ));
        assert!(matches!(player.finish_input(), EnqueueOutcome::Full { .. }));
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        player.clear();
        assert!(matches!(
            player.enqueue_source_pcm(input(2_000_000), SourceFrameTime::Unknown),
            EnqueueOutcome::Accepted {
                queued_frames: 4,
                ..
            }
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
