// ABOUTME: Synced audio player with drift correction
// ABOUTME: Uses DAC callback timestamps to drop/insert frames for alignment

use crate::audio::gain::{GainControl, GainRamp};
use crate::audio::player_contract::{
    CallbackObservation, CallbackWindow, EnqueueOutcome, FramePresentation, OpenError,
    OutputBackendError, PlayerScope, PreStartAbortOutcome, RendererCapacitySnapshot,
    RendererHealthSnapshot, RendererOperationOutcome, RendererOwner, RendererQueueLimits,
    ScheduledArmOutcome, ScheduledStartOutcome, StartState, TerminalFinalization, TerminalOutcome,
};
#[cfg(test)]
use crate::audio::player_contract::{RendererCallbackPermit, RendererFault};
use crate::audio::{AudioBuffer, AudioFormat, SyncDiagnosticsReader, SyncDiagnosticsSnapshot};
use crate::error::Error;
use crate::log_sampling::should_log_sample;
use crate::sync::ClockSync;
use cpal::traits::DeviceTrait;
use cpal::{
    BufferSize, Device, SampleFormat, Stream, StreamConfig, SupportedBufferSize,
    SupportedStreamConfig, SupportedStreamConfigRange,
};
use cpal::{Sample, I24};
use parking_lot::Mutex;
#[cfg(test)]
use parking_lot::MutexGuard;
use std::collections::VecDeque;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

mod allocation;
mod feedback;
mod format_adapter;
use format_adapter::PcmTiming;
pub use format_adapter::{AdaptedPcm, PcmFormatAdapter};
mod preparation;
mod reader;
mod source;
mod source_age;
pub use source_age::{SourceAgePolicy, SourceFrameTime};
mod transport;

pub(crate) mod ingress;
pub(crate) mod output_callback;
mod runtime;

/// Callback for post-processing audio samples before output.
///
/// Receives `&mut [f32]` (interleaved, after gain is applied).
///
/// The callback is invoked on **every** audio callback, including during
/// pre-start silence when the buffer is all zeros. Long backend buffers may be
/// delivered in frame-aligned chunks from fixed scratch storage; each sample is
/// processed exactly once after gain. Consumers must not assume backend block
/// boundaries or exactly one invocation per backend callback.
///
/// # Thread Safety
///
/// This closure runs on the **audio callback thread**. It must:
/// - Not block (no locks, I/O, or sleeping)
/// - Not allocate (no `Vec::push`, `Box::new`, etc.)
/// - Not panic (would abort the audio thread)
///
/// # Why `Box<dyn>`?
///
/// Using dynamic dispatch (`Box<dyn FnMut>`) keeps `SyncedPlayer` a concrete,
/// non-generic type. This simplifies storage, trait object compatibility, and
/// downstream usage at the cost of one vtable indirect call per audio callback
/// (~1 ns vs the ~200 us callback budget).
pub type ProcessCallback = Box<dyn FnMut(&mut [f32]) + Send + 'static>;

/// A half-open interval of source media rendered in one output callback.
/// Coordinates use the enqueued media timeline, independent of device time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaOutputSpan {
    /// Renderer that selected the media.
    pub scope: PlayerScope,
    /// Control epoch of the active callback within this scope.
    pub epoch: u64,
    /// Inclusive source start in microseconds.
    pub start_us: i64,
    /// Exclusive source end in microseconds.
    pub end_us: i64,
}

/// Reports real media selected for output before user gain and post-processing.
/// A callback may report multiple disjoint spans. Interpolation may report the
/// same frame again. Discarded prefixes, starvation and source-age silence are
/// excluded. The same real-time restrictions as [`ProcessCallback`] apply.
pub type MediaOutputCallback = Box<dyn FnMut(MediaOutputSpan) + Send + 'static>;

/// Maximum static delay in milliseconds. The Sendspin protocol defines
/// `static_delay_ms` over 0–5000; values outside that range are rejected.
pub const MAX_STATIC_DELAY_MS: u16 = 5000;

/// A validated device-output delay in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceDelayMs(f64);

/// Typed rejection for an invalid device-output delay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DeviceDelayError {
    /// The supplied value was NaN or infinite.
    #[error("device delay must be finite")]
    NonFinite,
    /// The supplied value was outside the inclusive 0..=5000ms range.
    #[error("device delay must be in 0..=5000ms")]
    OutOfRange,
}

impl DeviceDelayMs {
    /// Validate a millisecond delay without clamping.
    pub fn new(value: f64) -> Result<Self, DeviceDelayError> {
        if !value.is_finite() {
            return Err(DeviceDelayError::NonFinite);
        }
        if !(0.0..=f64::from(MAX_STATIC_DELAY_MS)).contains(&value) {
            return Err(DeviceDelayError::OutOfRange);
        }
        Ok(Self(value))
    }

    /// Validated millisecond value.
    pub fn get(self) -> f64 {
        self.0
    }

    fn as_micros(self) -> u64 {
        (self.0 * 1_000.0).round() as u64
    }
}

/// Marker returned when a delay update requires a one-shot presentation reanchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReanchorRequired;

/// A selected CPAL format and callback capacity evidence for one leased device.
#[derive(Debug)]
pub struct NegotiatedOutput {
    config: SupportedStreamConfig,
    // None means no compatible range was reported. Unknown means a compatible
    // range was reported but cannot bound callbacks, even with a fixed request.
    buffer_range: Option<SupportedBufferSize>,
}

impl NegotiatedOutput {
    /// Read the chosen format to configure source PCM adaptation before opening.
    pub fn config(&self) -> &SupportedStreamConfig {
        &self.config
    }

    fn with_ranges(
        config: SupportedStreamConfig,
        ranges: impl Iterator<Item = SupportedStreamConfigRange>,
    ) -> Self {
        let buffer_range = ranges
            .filter(|range| {
                range.channels() == config.channels()
                    && range.sample_format() == config.sample_format()
                    && range.min_sample_rate() <= config.sample_rate()
                    && config.sample_rate() <= range.max_sample_rate()
            })
            .map(|range| *range.buffer_size())
            .reduce(|a, b| match (a, b) {
                (
                    SupportedBufferSize::Range {
                        min: a_min,
                        max: a_max,
                    },
                    SupportedBufferSize::Range {
                        min: b_min,
                        max: b_max,
                    },
                ) => SupportedBufferSize::Range {
                    min: a_min.min(b_min),
                    max: a_max.max(b_max),
                },
                _ => SupportedBufferSize::Unknown,
            });
        Self {
            config,
            buffer_range,
        }
    }

    fn callback_capacity(&self, buffer_size: BufferSize) -> Option<usize> {
        let fixed = match buffer_size {
            BufferSize::Fixed(frames) => Some(frames as usize),
            BufferSize::Default => None,
        };
        match self.buffer_range {
            Some(SupportedBufferSize::Range { max, .. }) => {
                Some((max as usize).max(fixed.unwrap_or(0)))
            }
            Some(SupportedBufferSize::Unknown) => None,
            None => fixed,
        }
    }
}

enum OutputSelection {
    Explicit(SupportedStreamConfig),
    Negotiated(NegotiatedOutput),
}

impl OutputSelection {
    fn config(&self) -> &SupportedStreamConfig {
        match self {
            Self::Explicit(config) => config,
            Self::Negotiated(output) => output.config(),
        }
    }
}

/// Configuration for [`SyncedPlayer`] construction.
pub struct SyncedPlayerConfig {
    media_output_callback: Option<MediaOutputCallback>,
    /// Explicitly selected, leased audio output device.
    device: Device,
    output: Option<(OutputSelection, Option<Box<dyn PcmFormatAdapter>>)>,
    /// Initial playback volume, 0-100.
    pub volume: u8,
    /// Initial mute state.
    pub muted: bool,
    /// Optional fixed cpal buffer size in frames. When `None`, Windows
    /// requests a 40ms endpoint buffer (see `WINDOWS_DEFAULT_BUFFER_MS` for
    /// the rationale) and other platforms use the cpal device default.
    pub buffer_size: Option<u32>,
}

impl SyncedPlayerConfig {
    /// Create a config for an explicitly selected output device.
    ///
    /// The library never queries or falls back to the platform default device.
    ///
    /// ```compile_fail
    /// use sendspin::audio::SyncedPlayerConfig;
    /// let _ = SyncedPlayerConfig::new();
    /// ```
    pub fn new(device: Device) -> Self {
        Self {
            device,
            media_output_callback: None,
            output: None,
            volume: 100,
            muted: false,
            buffer_size: None,
        }
    }

    /// Observe selected media synchronously on this renderer's audio thread.
    /// The observer must not allocate, block, panic or call back into the player.
    pub fn with_media_output_callback(mut self, callback: MediaOutputCallback) -> Self {
        self.media_output_callback = Some(callback);
        self
    }

    /// Use the selected configuration on the leased device. An optional
    /// adapter converts source PCM before queue admission. With an adapter,
    /// submit PCM using [`SyncedPlayer::enqueue_source_pcm`].
    pub fn with_device_format(
        mut self,
        output: SupportedStreamConfig,
        adapter: Option<Box<dyn PcmFormatAdapter>>,
    ) -> Self {
        self.output = Some((OutputSelection::Explicit(output), adapter));
        self
    }

    /// Select a format and callback capacity from the leased device's current
    /// capabilities. Supply its default configuration as `preferred`. When
    /// the requested PCM format cannot be matched, use the default format.
    pub fn negotiate_device_format(
        &self,
        requested: &AudioFormat,
        preferred: SupportedStreamConfig,
    ) -> Result<NegotiatedOutput, OpenError> {
        validate_output_format(requested)?;
        negotiate_device_output(
            &self.device,
            requested,
            preferred,
            OutputPolicy::AllowDefault,
        )
        .map(|(output, _)| output)
    }

    /// Prefer F32, I24 or I32 over a lower-precision output without changing
    /// the rate or channels selected by [`Self::negotiate_device_format`].
    /// Only an upgrade returns a second choice: the original negotiated
    /// output, for use if opening the preferred stream fails on this lease.
    pub fn negotiate_high_precision_output(
        &self,
        requested: &AudioFormat,
        preferred: SupportedStreamConfig,
    ) -> Result<(NegotiatedOutput, Option<NegotiatedOutput>), OpenError> {
        validate_output_format(requested)?;
        negotiate_device_output(
            &self.device,
            requested,
            preferred,
            OutputPolicy::HighPrecision,
        )
    }

    /// Open with the result of [`Self::negotiate_device_format`] on this lease.
    /// Re-negotiate after a route change. With an adapter, submit PCM using
    /// [`SyncedPlayer::enqueue_source_pcm`].
    pub fn with_negotiated_output(
        mut self,
        output: NegotiatedOutput,
        adapter: Option<Box<dyn PcmFormatAdapter>>,
    ) -> Self {
        self.output = Some((OutputSelection::Negotiated(output), adapter));
        self
    }

    /// Look for an unchanged output format on the configured device.
    /// To carry the capacity evidence into stream creation, use
    /// [`Self::negotiate_device_format`] and [`Self::with_negotiated_output`].
    pub fn matching_output_config(
        &self,
        source: &AudioFormat,
        preferred_sample_format: SampleFormat,
    ) -> Result<SupportedStreamConfig, OpenError> {
        let ranges: Vec<_> = supported_output_configs(&self.device)?.collect();
        select_device_output_config(source, preferred_sample_format, &ranges)
    }
}

/// Endpoint buffer requested on Windows when the caller does not override
/// [`SyncedPlayerConfig::buffer_size`].
///
/// WASAPI's shared-mode default allocates two engine periods (20ms at the
/// common 10ms period), so one late wake of the event-loop thread drains the
/// buffer completely and the next slip starves the mixer (silence insertion —
/// a real timeline displacement). Requesting ~40ms deepens the endpoint
/// queue only — the engine still wakes us every period — leaving roughly
/// three periods queued at each wake, so the mixer reliably survives two
/// consecutive late wakes (a third lands exactly at empty). That margin
/// matters even with MMCSS: the thread
/// shares the real-time class with every other pro-audio client and will
/// sometimes lose its slot.
///
/// Depth does not affect inter-device sync: the sync error is measured
/// against padding-compensated presentation timestamps, so queued depth
/// cancels out of the alignment math. The cost is bounded reaction latency —
/// a track-skip flush, volume ramp, or drift correction reaches the speaker
/// only after the already-queued frames drain.
const WINDOWS_DEFAULT_BUFFER_MS: u32 = 40;

const DEFAULT_RENDERER_FRAMES: usize = 96_000;
const DEFAULT_RENDERER_BUFFERS: usize = 64;

fn default_renderer_limits(sample_rate: u32) -> Result<RendererQueueLimits, Error> {
    let max_chunk_frames = usize::try_from(sample_rate)
        .map_err(|_| Error::Output("sample rate is not representable".to_string()))?
        .min(DEFAULT_RENDERER_FRAMES);
    RendererQueueLimits::new(
        DEFAULT_RENDERER_FRAMES,
        DEFAULT_RENDERER_BUFFERS,
        max_chunk_frames,
    )
    .map_err(|_| Error::Output("invalid renderer queue limits".to_string()))
}

fn validate_output_format(format: &AudioFormat) -> Result<(), OpenError> {
    if format.channels == 0 {
        return Err(OpenError::UnsupportedFormat);
    }
    if format.sample_rate == 0 {
        return Err(OpenError::UnsupportedFormat);
    }
    Ok(())
}

fn validate_enqueue_buffer(
    player_format: &AudioFormat,
    buffer: &AudioBuffer,
) -> Result<(usize, i64), EnqueueOutcome> {
    if buffer.format != *player_format {
        return Err(EnqueueOutcome::FormatMismatch);
    }
    let channels = usize::from(player_format.channels);
    if channels == 0
        || player_format.sample_rate == 0
        || !buffer.samples.len().is_multiple_of(channels)
    {
        return Err(EnqueueOutcome::InvalidBuffer);
    }
    let frames = buffer.samples.len() / channels;
    let duration_numerator = (frames as u128)
        .checked_mul(1_000_000)
        .and_then(|value| value.checked_add(u128::from(player_format.sample_rate) / 2))
        .ok_or(EnqueueOutcome::InvalidBuffer)?;
    let duration_us = duration_numerator / u128::from(player_format.sample_rate);
    let duration_us = i64::try_from(duration_us).map_err(|_| EnqueueOutcome::InvalidBuffer)?;
    buffer
        .timestamp
        .checked_add(duration_us)
        .ok_or(EnqueueOutcome::InvalidBuffer)?;
    Ok((frames, duration_us))
}

fn select_output_channels(
    input: u16,
    supported: impl Iterator<Item = u16>,
) -> Result<u16, OpenError> {
    let mut exact = false;
    let mut stereo = false;
    for channels in supported {
        exact |= channels == input;
        stereo |= channels == 2;
    }
    if exact {
        Ok(input)
    } else if input == 1 && stereo {
        Ok(2)
    } else {
        Err(OpenError::UnsupportedFormat)
    }
}

// Render in the input frame domain, then map into the physical output buffer.
fn render_output_channels<T: cpal::Sample>(
    data: &mut [T],
    mono_to_stereo: bool,
    render: impl FnOnce(&mut [T]),
) {
    if !mono_to_stereo {
        render(data);
        return;
    }
    let frames = data.len() / 2;
    render(&mut data[..frames]);
    // Expand backwards so unread mono samples are never overwritten. No
    // allocation or extra renderer/queue access occurs on the audio thread.
    for frame in (0..frames).rev() {
        let sample = data[frame];
        data[2 * frame] = sample;
        data[2 * frame + 1] = sample;
    }
    if data.len() % 2 != 0 {
        *data.last_mut().unwrap() = T::EQUILIBRIUM;
    }
}

fn supported_output_configs(
    device: &Device,
) -> Result<impl Iterator<Item = SupportedStreamConfigRange>, OpenError> {
    device
        .supported_output_configs()
        .map_err(|error| OpenError::Backend(OutputBackendError::new(error.to_string())))
}

enum OutputPolicy {
    MatchSource,
    AllowDefault,
    HighPrecision,
}

fn negotiate_device_output(
    device: &Device,
    requested: &AudioFormat,
    preferred: SupportedStreamConfig,
    policy: OutputPolicy,
) -> Result<(NegotiatedOutput, Option<NegotiatedOutput>), OpenError> {
    let upgrade = matches!(policy, OutputPolicy::HighPrecision);
    let direct = (preferred.sample_rate() == requested.sample_rate
        && preferred.channels() == u16::from(requested.channels)
        && supports_sample_format(preferred.sample_format())
        && matches!(*preferred.buffer_size(), SupportedBufferSize::Range { min, max } if max > 0 && min <= max))
        .then_some(NegotiatedOutput {
            config: preferred,
            buffer_range: Some(*preferred.buffer_size()),
        });

    if !upgrade || preferred.sample_format().bits_per_sample() >= 24 {
        if let Some(output) = direct {
            return Ok((output, None));
        }
    }
    let ranges: Vec<_> = match supported_output_configs(device) {
        Ok(ranges) => ranges.collect(),
        // An optional precision probe must not invalidate a usable default.
        Err(error) => return direct.map(|output| (output, None)).ok_or(error),
    };
    let original = if let Some(output) = direct {
        output
    } else {
        let selected =
            match select_device_output_config(requested, preferred.sample_format(), &ranges) {
                Err(OpenError::UnsupportedFormat)
                    if !matches!(policy, OutputPolicy::MatchSource) =>
                {
                    preferred
                }
                result => result?,
            };
        NegotiatedOutput::with_ranges(selected, ranges.iter().copied())
    };

    let selected = original.config();
    if upgrade && selected.sample_format().bits_per_sample() < 24 {
        for format in [SampleFormat::F32, SampleFormat::I24, SampleFormat::I32] {
            if let Some(config) = ranges
                .iter()
                .filter(|range| {
                    range.channels() == selected.channels() && range.sample_format() == format
                })
                .find_map(|range| range.try_with_sample_rate(selected.sample_rate()))
            {
                return Ok((
                    NegotiatedOutput::with_ranges(config, ranges.into_iter()),
                    Some(original),
                ));
            }
        }
    }
    Ok((original, None))
}

fn supports_sample_format(format: SampleFormat) -> bool {
    matches!(
        format,
        SampleFormat::F32
            | SampleFormat::F64
            | SampleFormat::I8
            | SampleFormat::I16
            | SampleFormat::I24
            | SampleFormat::I32
            | SampleFormat::I64
            | SampleFormat::U8
            | SampleFormat::U16
            | SampleFormat::U32
            | SampleFormat::U64
    )
}

fn select_device_output_config(
    format: &AudioFormat,
    preferred_sample_format: SampleFormat,
    ranges: &[SupportedStreamConfigRange],
) -> Result<SupportedStreamConfig, OpenError> {
    let candidates = ranges.iter().filter(|range| {
        supports_sample_format(range.sample_format())
            && range.min_sample_rate() <= format.sample_rate
            && format.sample_rate <= range.max_sample_rate()
    });
    let channels = select_output_channels(
        u16::from(format.channels),
        candidates.clone().map(|range| range.channels()),
    )?;
    candidates
        .filter(|range| range.channels() == channels)
        .min_by_key(|range| range.sample_format() != preferred_sample_format)
        .map(|range| range.with_sample_rate(format.sample_rate))
        .ok_or(OpenError::UnsupportedFormat)
}

/// Frames for [`WINDOWS_DEFAULT_BUFFER_MS`] at `sample_rate`.
const fn windows_default_buffer_frames(sample_rate: u32) -> u32 {
    sample_rate * WINDOWS_DEFAULT_BUFFER_MS / 1000
}

/// Endpoint buffer request when the caller does not specify one.
fn default_buffer_size(sample_rate: u32) -> cpal::BufferSize {
    if cfg!(target_os = "windows") {
        cpal::BufferSize::Fixed(windows_default_buffer_frames(sample_rate))
    } else {
        cpal::BufferSize::Default
    }
}

/// Opaque owner token retained for exactly as long as an enqueued buffer.
pub trait AudioBufferLifetime: Send + Sync {}

impl<T: Send + Sync> AudioBufferLifetime for T {}

struct QueuedAudioBuffer {
    source_time: SourceFrameTime,
    media_end_us: Option<i64>,
    source_id: u64,
    buffer: AudioBuffer,
    _lifetime: Option<Arc<dyn AudioBufferLifetime>>,
}

impl Clone for QueuedAudioBuffer {
    fn clone(&self) -> Self {
        Self {
            source_id: self.source_id,
            source_time: self.source_time,
            media_end_us: self.media_end_us,
            buffer: AudioBuffer {
                timestamp: self.timestamp,
                samples: Arc::clone(&self.samples),
                format: self.format.clone(),
            },
            _lifetime: self._lifetime.clone(),
        }
    }
}

impl Deref for QueuedAudioBuffer {
    type Target = AudioBuffer;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

struct PlaybackQueue {
    publication: Option<Arc<source::Publication>>,
    settled_consumed: u64,
    next_source_id: u64,
    retired_through: u64,
    queue: VecDeque<QueuedAudioBuffer>,
    /// Complete frames in `queue`; the current buffer is counted from its index.
    pending_frames: usize,
    /// Conservative maximum end of pending buffers, used only for fast append.
    pending_end_upper_bound: Option<i128>,
    current: Option<QueuedAudioBuffer>,
    index: usize,
    /// Current playback position in **server-time microseconds**. Periodically
    /// reanchored to the server's clock during clock-sync correction, so this
    /// represents "what server timestamp is playing right now", not how much
    /// audio content has been consumed.
    cursor_us: i64,
    cursor_remainder: i64,
    frame_start_us: i64,
    frame_source_time_us: Option<i64>,
    media_end_us: Option<i64>,
    initialized: bool,
    generation: u64,
    force_reanchor: bool,
    /// Buffers enqueued in this generation; the sampling key for the enqueue
    /// trace line. Reset by `clear()`.
    enqueue_count: u64,
}

fn buffer_end_zone_us(buffer: &AudioBuffer) -> i128 {
    let channels = i128::from(buffer.format.channels.max(1));
    let frames = buffer.samples.len() as i128 / channels;
    let rate = i128::from(buffer.format.sample_rate.max(1));
    let duration_us = (frames * 1_000_000 + rate / 2) / rate;
    i128::from(buffer.timestamp) + duration_us
}

impl PlaybackQueue {
    fn new() -> Self {
        Self {
            publication: None,
            settled_consumed: 0,
            next_source_id: 1,
            retired_through: 0,
            queue: VecDeque::new(),
            pending_frames: 0,
            pending_end_upper_bound: None,
            current: None,
            index: 0,
            cursor_us: 0,
            cursor_remainder: 0,
            frame_start_us: 0,
            frame_source_time_us: None,
            media_end_us: None,
            initialized: false,
            generation: 0,
            force_reanchor: true,
            enqueue_count: 0,
        }
    }

    fn clear(&mut self) {
        if let Some(publication) = &self.publication {
            publication
                .checkpoint
                .invalidate_before(publication.control.view().epoch());
            self.settled_consumed = publication.consumed.load(Ordering::Acquire);
        }
        self.retired_through = 0;
        self.queue.clear();
        self.pending_frames = 0;
        self.pending_end_upper_bound = None;
        self.current = None;
        self.index = 0;
        self.cursor_us = 0;
        self.cursor_remainder = 0;
        self.initialized = false;
        self.generation = self.generation.wrapping_add(1);
        self.force_reanchor = true;
        self.enqueue_count = 0;
    }

    #[cfg(test)]
    fn push(&mut self, buffer: AudioBuffer) {
        self.push_with_lifetime(buffer, None);
    }

    #[cfg(test)]
    fn push_with_lifetime(
        &mut self,
        buffer: AudioBuffer,
        lifetime: Option<Arc<dyn AudioBufferLifetime>>,
    ) {
        self.push_with_source_time(buffer, lifetime, SourceFrameTime::Unknown);
    }

    #[cfg(test)]
    fn push_with_source_time(
        &mut self,
        buffer: AudioBuffer,
        lifetime: Option<Arc<dyn AudioBufferLifetime>>,
        source_time: SourceFrameTime,
    ) {
        self.push_with_timing(buffer, lifetime, source_time.into());
    }

    fn push_with_timing(
        &mut self,
        buffer: AudioBuffer,
        lifetime: Option<Arc<dyn AudioBufferLifetime>>,
        timing: PcmTiming,
    ) {
        let PcmTiming {
            source_time,
            media_end_us,
        } = timing;
        let source_id = self.next_source_id;
        self.next_source_id = source_id
            .checked_add(1)
            .expect("scope source identity exhausted");
        // Initialize the cursor from the first enqueued buffer so the audio
        // callback can see a valid cursor_us before it starts reading. Without
        // this, the callback's pre-start gate can't evaluate timestamps and
        // outputs silence indefinitely. Use the minimum timestamp seen so far
        // since buffers may arrive out of order.
        if !self.initialized {
            self.cursor_us = buffer.timestamp;
            self.cursor_remainder = 0;
            self.initialized = true;
        }

        // Enqueue validation guarantees complete frames in the fixed player format.
        let frames = buffer.samples.len() / usize::from(buffer.format.channels);
        let new_end = buffer_end_zone_us(&buffer);
        let can_append = self.queue.is_empty()
            || (self
                .queue
                .back()
                .is_some_and(|tail| tail.timestamp <= buffer.timestamp)
                && self
                    .pending_end_upper_bound
                    .is_some_and(|end| i128::from(buffer.timestamp) >= end));
        if can_append {
            self.pending_frames += frames;
            self.pending_end_upper_bound = Some(
                self.pending_end_upper_bound
                    .map_or(new_end, |end| end.max(new_end)),
            );
            self.queue.push_back(QueuedAudioBuffer {
                source_time,
                media_end_us,
                source_id,
                buffer,
                _lifetime: lifetime,
            });
            return;
        }

        // When the server rebases its timeline backward (e.g. after event loop
        // starvation), new chunks arrive with timestamps that overlap chunks
        // already in the queue. Remove all overlapping buffers to prevent
        // duplicate audio that causes audible stuttering (~500ms of audio
        // played twice). The server will send fresh buffers for any gaps.
        // This works for any chunk size (the sendspin spec allows arbitrarily
        // small chunks), unlike the previous fixed-threshold approach.
        //
        // The overlap must be at least one frame to count. A sub-frame
        // "overlap" cannot contain a duplicated sample — it is timestamp
        // rounding, not a rebase: at rates where chunks are not a whole
        // number of microseconds (44.1kHz: 1102 frames = 24988.66µs), the
        // server's floor-based timestamp grid steps 24988µs while we measure
        // the buffer as 24989µs, landing a third of all chunks 1µs "inside"
        // their predecessor. Evicting on those phantom overlaps silently
        // discarded ~34% of all 44.1kHz audio (heard as continuous popping).
        let rate = i64::from(buffer.format.sample_rate.max(1));
        let frame_us = (1_000_000 + rate - 1) / rate;
        let mut retained_frames = 0;
        let mut retained_end: Option<i128> = None;
        self.queue.retain(|b| {
            let existing_end = buffer_end_zone_us(b);
            let overlap_us =
                new_end.min(existing_end) - i128::from(buffer.timestamp.max(b.timestamp));
            let keep = overlap_us < i128::from(frame_us);
            if keep {
                retained_frames += b.samples.len() / usize::from(b.format.channels);
                retained_end = Some(retained_end.map_or(existing_end, |end| end.max(existing_end)));
            }
            keep
        });
        self.pending_frames = retained_frames + frames;
        self.pending_end_upper_bound = Some(retained_end.map_or(new_end, |end| end.max(new_end)));

        let pos = self
            .queue
            .iter()
            .position(|b| b.timestamp > buffer.timestamp);
        if let Some(pos) = pos {
            self.queue.insert(
                pos,
                QueuedAudioBuffer {
                    source_time,
                    media_end_us,
                    source_id,
                    buffer,
                    _lifetime: lifetime,
                },
            );
        } else {
            self.queue.push_back(QueuedAudioBuffer {
                source_time,
                media_end_us,
                source_id,
                buffer,
                _lifetime: lifetime,
            });
        }
    }

    fn pop_pending(&mut self) -> Option<QueuedAudioBuffer> {
        let buffer = self.queue.pop_front()?;
        self.pending_frames -= buffer.samples.len() / usize::from(buffer.format.channels);
        if self.queue.is_empty() {
            self.pending_end_upper_bound = None;
        }
        Some(buffer)
    }

    fn consume_next_frame(
        &mut self,
        channels: usize,
        sample_rate: u32,
        destination: Option<&mut [f32]>,
    ) -> bool {
        // Preparation aligns the retained current chunk as well as newly popped
        // chunks. This does not publish disposition; the Reader accepts it later.
        loop {
            if self.current.is_none() {
                self.current = self.pop_pending();
                self.index = 0;
            }
            let Some(current) = self.current.as_ref() else {
                return false;
            };
            if self.initialized && current.timestamp < self.cursor_us {
                let skip = (i128::from(self.cursor_us) - i128::from(current.timestamp))
                    * i128::from(sample_rate)
                    / 1_000_000;
                self.index = self.index.max(
                    usize::try_from(skip)
                        .unwrap_or(usize::MAX)
                        .saturating_mul(channels)
                        .min(current.samples.len()),
                );
            }
            if self.index + channels <= current.samples.len() {
                self.initialized = true;
                break;
            }
            let end = current.media_end_us.unwrap_or_else(|| {
                current.timestamp.saturating_add(
                    ((current.samples.len() / channels) as i128 * 1_000_000
                        / i128::from(sample_rate)) as i64,
                )
            });
            self.media_end_us = Some(self.media_end_us.map_or(end, |old| old.max(end)));
            self.retired_through = current.source_id;
            self.current = None;
            self.index = 0;
        }

        let start = self.index;
        let end = self.index + channels;
        if let Some(destination) = destination {
            destination.copy_from_slice(
                &self.current.as_ref().expect("checked current").samples[start..end],
            );
        }
        let source = self.current.as_ref().expect("checked current");
        let timestamp = source.timestamp;
        self.frame_start_us = timestamp.saturating_add(
            ((start / channels) as i128 * 1_000_000 / i128::from(sample_rate)) as i64,
        );
        // Resolve against the PCM frame's media offset, never device queue depth.
        self.frame_source_time_us = source
            .source_time
            .at_offset(((start / channels) as i128 * 1_000_000 / i128::from(sample_rate)) as i64);
        let elapsed = (end / channels) as i128 * 1_000_000;
        self.cursor_us = timestamp.saturating_add((elapsed / i128::from(sample_rate)) as i64);
        self.cursor_remainder = (elapsed % i128::from(sample_rate)) as i64;
        let disposed = match source.media_end_us {
            Some(exact) if end == source.samples.len() => exact,
            Some(exact) => self.cursor_us.min(exact),
            None => self.cursor_us,
        };
        self.media_end_us = Some(self.media_end_us.map_or(disposed, |end| end.max(disposed)));
        self.index = end;
        if self
            .current
            .as_ref()
            .is_some_and(|current| self.index >= current.samples.len())
        {
            self.retired_through = self.current.as_ref().expect("checked current").source_id;
            self.current = None;
            self.index = 0;
        }
        true
    }

    #[cfg(test)]
    fn next_frame(&mut self, channels: usize, sample_rate: u32) -> Option<Vec<f32>> {
        let mut frame = vec![0.0; channels];
        self.consume_next_frame(channels, sample_rate, Some(&mut frame))
            .then_some(frame)
    }

    fn first_playable_cursor_at_or_after(&self, server_time_us: i64) -> Option<i64> {
        if let Some(buffer) = self.current.as_ref() {
            let remaining_start = buffer.timestamp.max(self.cursor_us);
            if buffer_end_zone_us(buffer) > i128::from(server_time_us.max(remaining_start)) {
                return Some(remaining_start.max(server_time_us));
            }
        }

        for buffer in &self.queue {
            if buffer_end_zone_us(buffer) > i128::from(server_time_us) {
                return Some(buffer.timestamp.max(server_time_us));
            }
        }

        None
    }

    fn queued_frames(&self, channels: usize) -> usize {
        let current_frames = self.current.as_ref().map_or(0, |current| {
            current.samples.len().saturating_sub(self.index) / channels
        });
        current_frames + self.pending_frames
    }

    fn queued_duration_us(&self, channels: usize, sample_rate: u32) -> u64 {
        self.queued_frames(channels) as u64 * 1_000_000 / sample_rate.max(1) as u64
    }

    fn buffer_count(&self) -> usize {
        self.queue.len() + usize::from(self.current.is_some())
    }
}

/// Microseconds as fractional milliseconds, for log formatting.
fn us_to_ms(us: u64) -> f64 {
    us as f64 / 1000.0
}

#[cfg(test)]
fn canonical_presentation_zone_us(
    device_presentation_zone_us: Option<i64>,
    static_delay_us: u64,
) -> Option<i64> {
    let delay_us = i64::try_from(static_delay_us).ok()?;
    device_presentation_zone_us?.checked_add(delay_us)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CallbackTimestampObservation {
    timestamp: cpal::OutputStreamTimestamp,
    source: cpal::OutputTimestampSource,
    monotonic_violation: bool,
}

fn classify_output_timestamp(
    timestamp: cpal::OutputStreamTimestamp,
    source: cpal::OutputTimestampSource,
    previous_playback: Option<cpal::StreamInstant>,
) -> CallbackTimestampObservation {
    CallbackTimestampObservation {
        timestamp,
        source,
        monotonic_violation: source != cpal::OutputTimestampSource::MonotonicFallback
            && previous_playback.is_some_and(|previous| timestamp.playback <= previous),
    }
}

/// Bundles gain and post-processing parameters for the data callback.
struct CallbackConfig {
    media_output_callback: Option<MediaOutputCallback>,
    // Internal allocation input, never a request to change the device period.
    // None reserves against the existing admitted-source bound.
    max_callback_frames: Option<usize>,
    gain_control: GainControl,
    process_callback: Option<ProcessCallback>,
    static_delay_us: Arc<AtomicU64>,
}

#[derive(Clone)]
struct CallbackOutputs {
    error: Arc<Mutex<Option<String>>>,
    renderer: RendererOwner,
    scope: PlayerScope,
}

#[derive(Clone, Copy)]
#[cfg(test)]
enum CallbackQueuePhase {
    TimingSnapshot,
    StartupReanchor,
    CorrectionReanchor,
    Render,
}

#[cfg(test)]
impl CallbackQueuePhase {
    fn label(self) -> &'static str {
        match self {
            Self::TimingSnapshot => "timing_snapshot",
            Self::StartupReanchor => "startup_reanchor",
            Self::CorrectionReanchor => "correction_reanchor",
            Self::Render => "render",
        }
    }
}

#[cfg(test)]
enum StartupReanchorOutcome {
    Applied(i64),
    NoPlayable,
    Stale,
}

#[cfg(test)]
fn try_callback_queue<T>(
    renderer: &RendererOwner,
    scope: PlayerScope,
    queue: &Mutex<PlaybackQueue>,
    silent_frames: usize,
    phase: CallbackQueuePhase,
    observation: &mut SyncDiagnosticsSnapshot,
    operation: impl FnOnce(&mut PlaybackQueue, &mut RendererCallbackPermit<'_>) -> T,
) -> Option<T> {
    let (mut permit, mut queue) =
        try_callback_queue_guards(renderer, scope, queue, silent_frames, phase, observation)?;
    Some(operation(&mut queue, &mut permit))
}

#[cfg(test)]
fn record_callback_access_failure(
    renderer: &RendererOwner,
    silent_frames: usize,
    phase: CallbackQueuePhase,
    renderer_unavailable: bool,
    observation: &mut SyncDiagnosticsSnapshot,
) {
    let counter = if renderer_unavailable {
        &mut observation.renderer_access_misses
    } else {
        &mut observation.queue_lock_misses
    };
    *counter = counter.saturating_add(1);
    observation.access_silence_frames = observation
        .access_silence_frames
        .saturating_add(silent_frames as u64);
    observation.last_access_miss_callback = observation.callbacks;
    observation.last_access_miss_phase = Some(phase.label());
    renderer.record_callback_underrun(silent_frames as u64);
}

#[cfg(test)]
fn try_callback_timing_queue<T>(
    renderer: &RendererOwner,
    queue: &Mutex<PlaybackQueue>,
    silent_frames: usize,
    observation: &mut SyncDiagnosticsSnapshot,
    operation: impl FnOnce(&PlaybackQueue) -> T,
) -> Option<T> {
    let Some(queue) = queue.try_lock() else {
        record_callback_access_failure(
            renderer,
            silent_frames,
            CallbackQueuePhase::TimingSnapshot,
            false,
            observation,
        );
        return None;
    };
    Some(operation(&queue))
}

#[cfg(test)]
fn try_callback_queue_guards<'a>(
    renderer: &'a RendererOwner,
    scope: PlayerScope,
    queue: &'a Mutex<PlaybackQueue>,
    silent_frames: usize,
    phase: CallbackQueuePhase,
    observation: &mut SyncDiagnosticsSnapshot,
) -> Option<(RendererCallbackPermit<'a>, MutexGuard<'a, PlaybackQueue>)> {
    let Some(permit) = renderer.try_callback_permit(scope) else {
        record_callback_access_failure(renderer, silent_frames, phase, true, observation);
        return None;
    };
    let Some(queue) = queue.try_lock() else {
        drop(permit);
        record_callback_access_failure(renderer, silent_frames, phase, false, observation);
        return None;
    };
    Some((permit, queue))
}

fn abort_before_start_with_queue<F>(
    owner: &RendererOwner,
    scope: PlayerScope,
    queue: &Mutex<PlaybackQueue>,
    after_queue_lock: F,
) -> PreStartAbortOutcome
where
    F: FnOnce(),
{
    let mut queue = queue.lock();
    after_queue_lock();
    owner.abort_before_start_with_actual(scope, || queue.clear())
}

fn teardown_with_queue(
    owner: &RendererOwner,
    scope: PlayerScope,
    queue: &Mutex<PlaybackQueue>,
) -> TerminalOutcome {
    let mut queue = queue.lock();
    let outcome = owner.teardown_with_actual(scope, || queue.clear());
    drop(queue);
    match outcome {
        crate::audio::player_contract::ActualTeardownOutcome::Complete(outcome) => outcome,
        crate::audio::player_contract::ActualTeardownOutcome::FinalizationPending => {
            owner.wait_for_claimed_terminal(scope)
        }
    }
}

fn set_device_delay_state(
    queue: &Mutex<PlaybackQueue>,
    static_delay_us: &AtomicU64,
    delay_ms: DeviceDelayMs,
) {
    let mut queue = queue.lock();
    static_delay_us.store(delay_ms.as_micros(), Ordering::Relaxed);
    if queue.initialized {
        queue.force_reanchor = true;
    }
}

/// Synced audio output with drift correction.
pub struct SyncedPlayer {
    source_age: Arc<source::Publication>,
    diagnostics: SyncDiagnosticsReader,
    format: AudioFormat,
    adaptation: Option<DevicePcmAdaptation>,
    queue: Arc<Mutex<PlaybackQueue>>,
    renderer: RendererOwner,
    scope: PlayerScope,
    /// Last error from the audio stream callback, if any.
    last_error: Arc<Mutex<Option<String>>>,
    gain: GainControl,
    /// Shared with the audio callback. See [`SyncedPlayer::set_static_delay`].
    static_delay_us: Arc<AtomicU64>,
}

struct DevicePcmAdaptation {
    source: AudioFormat,
    adapter: Mutex<Box<dyn PcmFormatAdapter>>,
}

/// A running native output with no media execution attached. Dropping this
/// one-shot handle releases the physical stream.
pub struct RetainedOutputStream {
    // Implicit drop stops CPAL before destroying the control endpoints.
    pub(crate) stream: Stream,
    pub(crate) callback: output_callback::OutputCallbackControl,
}

impl RetainedOutputStream {
    /// The originally selected device format, available without probing the device.
    pub fn device_format(&self) -> &SupportedStreamConfig {
        &self.callback.format.device
    }
}

/// The previous renderer's final media boundary and the result of retiring it.
pub enum OutputRetirement {
    /// The callback returned its media execution and the preparation worker stopped.
    Retained {
        /// Last media boundary published by the old execution, in its stream clock.
        media_boundary_us: Option<i64>,
        /// The open stream for one compatible replacement.
        stream: RetainedOutputStream,
        /// Proof that the old media execution stopped.
        finalization: TerminalFinalization,
    },
    /// This caller received no stream. The terminal proof describes any release.
    Finalized {
        /// Last media boundary published by the old execution, if available.
        media_boundary_us: Option<i64>,
        /// Final outcome from the shared terminal owner.
        outcome: TerminalOutcome,
    },
}

struct NativeOutputFormat {
    device: SupportedStreamConfig,
    buffer_size: BufferSize,
    render_channels: u8,
    max_callback_frames: Option<usize>,
}

impl NativeOutputFormat {
    fn matches(
        &self,
        device: &SupportedStreamConfig,
        buffer_size: BufferSize,
        render_channels: u8,
    ) -> bool {
        self.device.channels() == device.channels()
            && self.device.sample_rate() == device.sample_rate()
            && self.device.sample_format() == device.sample_format()
            && self.buffer_size == buffer_size
            && self.render_channels == render_channels
    }
}

impl SyncedPlayer {
    /// Create a new synced player using the provided clock sync and optional device.
    ///
    /// The player starts at `volume` (0-100) and `muted` state. These are
    /// applied immediately — the first audio callback uses the correct gain
    /// with no ramp from a default value.
    /// The `buffer_size` overrides the endpoint buffer request. If not set,
    /// Windows requests 40ms of margin (see `WINDOWS_DEFAULT_BUFFER_MS` for
    /// the rationale) and other platforms use the cpal device default.
    pub fn new(
        format: AudioFormat,
        clock_sync: Arc<Mutex<ClockSync>>,
        config: SyncedPlayerConfig,
    ) -> Result<Self, OpenError> {
        Self::build(format, clock_sync, config, None, None, None)
    }

    /// Create a player bound to a caller-owned renderer scope.
    ///
    /// This is intended for route/lease authorities that must use the same
    /// scope for device validation, callback fencing, capacity evidence, and
    /// terminal acknowledgement.
    pub fn new_with_renderer(
        format: AudioFormat,
        clock_sync: Arc<Mutex<ClockSync>>,
        config: SyncedPlayerConfig,
        renderer: RendererOwner,
        scope: PlayerScope,
    ) -> Result<Self, OpenError> {
        Self::build(
            format,
            clock_sync,
            config,
            None,
            Some((renderer, scope)),
            None,
        )
    }

    /// Bind a retired output to a fresh renderer scope using its running stream.
    /// The caller validates the retained route before handing it back. An omitted
    /// device configuration or buffer request uses the retained stream's choice.
    /// Failure releases the supplied stream.
    pub fn rebind_with_renderer(
        stream: RetainedOutputStream,
        format: AudioFormat,
        clock_sync: Arc<Mutex<ClockSync>>,
        config: SyncedPlayerConfig,
        renderer: RendererOwner,
        scope: PlayerScope,
    ) -> Result<Self, OpenError> {
        Self::build(
            format,
            clock_sync,
            config,
            None,
            Some((renderer, scope)),
            Some(stream),
        )
    }

    /// Create a player with a process callback for post-gain audio processing.
    ///
    /// The callback receives samples **after** gain/mute processing has been
    /// applied. See [`ProcessCallback`] for thread-safety requirements.
    ///
    /// # Example (requires physical audio hardware to run)
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use parking_lot::Mutex;
    /// # use cpal::traits::HostTrait;
    /// # use sendspin::audio::{AudioFormat, Codec, SyncedPlayer, SyncedPlayerConfig};
    /// # use sendspin::sync::ClockSync;
    /// # use sendspin::DefaultClock;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let format = AudioFormat {
    ///     codec: Codec::Pcm,
    ///     sample_rate: 48_000,
    ///     channels: 2,
    ///     bit_depth: 24,
    ///     codec_header: None,
    /// };
    /// let clock_sync = Arc::new(Mutex::new(ClockSync::new(Arc::new(DefaultClock::new()))));
    /// let device = cpal::default_host()
    ///     .default_output_device()
    ///     .ok_or_else(|| std::io::Error::other("no output device available"))?;
    /// let player = SyncedPlayer::with_process_callback(
    ///     format,
    ///     clock_sync,
    ///     SyncedPlayerConfig::new(device),
    ///     Box::new(|data| { /* e.g. feed a VU meter or visualizer */ }),
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_process_callback(
        format: AudioFormat,
        clock_sync: Arc<Mutex<ClockSync>>,
        config: SyncedPlayerConfig,
        callback: ProcessCallback,
    ) -> Result<Self, OpenError> {
        Self::build(format, clock_sync, config, Some(callback), None, None)
    }

    fn build(
        format: AudioFormat,
        clock_sync: Arc<Mutex<ClockSync>>,
        config: SyncedPlayerConfig,
        process_callback: Option<ProcessCallback>,
        renderer_scope: Option<(RendererOwner, PlayerScope)>,
        retained: Option<RetainedOutputStream>,
    ) -> Result<Self, OpenError> {
        validate_output_format(&format)?;
        let device = config.device;
        let (output, adapter) = match config.output {
            Some(selected) => selected,
            None => {
                if let Some(stream) = &retained {
                    (OutputSelection::Explicit(*stream.device_format()), None)
                } else {
                    let preferred = device.default_output_config().map_err(|error| {
                        OpenError::Backend(OutputBackendError::new(error.to_string()))
                    })?;
                    let (output, _) = negotiate_device_output(
                        &device,
                        &format,
                        preferred,
                        OutputPolicy::MatchSource,
                    )?;
                    (OutputSelection::Negotiated(output), None)
                }
            }
        };
        let output_config = output.config();
        let (format, adaptation) = match adapter {
            Some(adapter) => {
                let rendered = AudioFormat {
                    sample_rate: output_config.sample_rate(),
                    channels: u8::try_from(output_config.channels())
                        .map_err(|_| OpenError::UnsupportedFormat)?,
                    ..format.clone()
                };
                validate_output_format(&rendered)?;
                let adaptation = DevicePcmAdaptation {
                    source: format,
                    adapter: Mutex::new(adapter),
                };
                (rendered, Some(adaptation))
            }
            None => {
                let channels = u16::from(format.channels);
                if output_config.sample_rate() != format.sample_rate
                    || (output_config.channels() != channels
                        && (channels, output_config.channels()) != (1, 2))
                {
                    return Err(OpenError::UnsupportedFormat);
                }
                (format, None)
            }
        };
        let buffer_size = match (config.buffer_size, &retained) {
            (Some(frames), _) => BufferSize::Fixed(frames),
            (None, Some(stream)) => stream.callback.format.buffer_size,
            (None, None) => default_buffer_size(output_config.sample_rate()),
        };

        let queue = Arc::new(Mutex::new(PlaybackQueue::new()));
        let queue_clone = Arc::clone(&queue);
        let format_clone = format.clone();
        let last_error = Arc::new(Mutex::new(None));
        let gain = GainControl::new(config.volume, config.muted);
        let static_delay_us = Arc::new(AtomicU64::new(0));
        let (renderer, scope) = match renderer_scope {
            Some((renderer, scope)) => {
                renderer
                    .capacity(scope)
                    .map_err(|_| OpenError::StaleGeneration)?;
                (renderer, scope)
            }
            None => {
                let renderer =
                    RendererOwner::new(default_renderer_limits(format.sample_rate).map_err(
                        |error| OpenError::Backend(OutputBackendError::new(error.to_string())),
                    )?);
                let scope = renderer.mint_scope()?;
                (renderer, scope)
            }
        };

        let mut cb_config = CallbackConfig {
            media_output_callback: config.media_output_callback,
            max_callback_frames: None,
            gain_control: gain.clone(),
            process_callback,
            static_delay_us: Arc::clone(&static_delay_us),
        };
        let callback_outputs = CallbackOutputs {
            error: Arc::clone(&last_error),
            renderer: renderer.clone(),
            scope,
        };

        let diagnostics = SyncDiagnosticsReader::new(Arc::clone(&clock_sync));
        let (stream, callback_control, replacement) = if let Some(retained) = retained {
            let native = &retained.callback.format;
            if !native.matches(output_config, buffer_size, format.channels) {
                return Err(OpenError::UnsupportedFormat);
            }
            retained
                .callback
                .check_for_error()
                .map_err(OpenError::Backend)?;
            cb_config.max_callback_frames = native.max_callback_frames;
            let callback = prepare_output_execution(
                queue_clone,
                clock_sync,
                format_clone,
                cb_config,
                &callback_outputs,
                diagnostics.clone(),
            )
            .map_err(|error| OpenError::Backend(OutputBackendError::new(error.to_string())))?;
            (
                retained.stream,
                retained.callback,
                Some((Box::new(callback), callback_outputs)),
            )
        } else {
            let output = match output {
                OutputSelection::Explicit(config) => {
                    NegotiatedOutput::with_ranges(config, supported_output_configs(&device)?)
                }
                OutputSelection::Negotiated(output) => output,
            };
            let (stream, callback) = Self::build_stream(
                &device,
                output,
                buffer_size,
                queue_clone,
                clock_sync,
                format_clone,
                cb_config,
                callback_outputs,
                diagnostics.clone(),
            )
            .map_err(|error| OpenError::Backend(OutputBackendError::new(error.to_string())))?;
            (stream, callback, None)
        };
        if renderer.attach_prepared_output_stream(scope, stream, callback_control)
            != RendererOperationOutcome::Applied
        {
            let _ = renderer.teardown(scope);
            return Err(OpenError::Backend(OutputBackendError::new(
                "renderer rejected opened stream ownership",
            )));
        }
        let started = match replacement {
            Some((callback, outputs)) => renderer
                .with_output_callback_control(scope, true, |control| {
                    control.install(callback, outputs)?;
                    Ok(RendererOperationOutcome::Applied)
                })
                .unwrap_or(Ok(RendererOperationOutcome::Closed)),
            None => renderer.start_output_stream(scope),
        };
        match started {
            Ok(RendererOperationOutcome::Applied) => {}
            Ok(_) => {
                let _ = renderer.teardown(scope);
                return Err(OpenError::Backend(OutputBackendError::new(
                    "renderer rejected leased output stream startup",
                )));
            }
            Err(error) => {
                let _ = renderer.teardown(scope);
                return Err(OpenError::Backend(error));
            }
        }
        log::info!(
            "SyncedPlayer started: {} channels, {} Hz, {}-bit",
            format.channels,
            format.sample_rate,
            format.bit_depth,
        );

        let source_age = queue
            .lock()
            .publication
            .clone()
            .expect("prepared publication installed");
        Ok(Self {
            source_age,
            diagnostics,
            format,
            adaptation,
            queue,
            renderer,
            scope,
            last_error,
            gain,
            static_delay_us,
        })
    }

    /// Enqueue a decoded buffer for playback.
    ///
    /// Scheduling uses `buffer.timestamp` (server time in microseconds) for
    /// drift-corrected playback.
    pub fn enqueue(&self, buffer: AudioBuffer) -> EnqueueOutcome {
        self.enqueue_with_optional_lifetime(buffer, None, SourceFrameTime::Unknown)
    }

    /// Enqueue a buffer while retaining an opaque owner token until the
    /// buffer is consumed, cleared, rejected, or the player is dropped.
    pub fn enqueue_with_lifetime(
        &self,
        buffer: AudioBuffer,
        lifetime: Arc<dyn AudioBufferLifetime>,
    ) -> EnqueueOutcome {
        self.enqueue_with_optional_lifetime(buffer, Some(lifetime), SourceFrameTime::Unknown)
    }

    /// Enqueue PCM with its oldest source provenance. Timing describes the
    /// first frame of this buffer, after any caller-owned format conversion.
    pub fn enqueue_with_source_time(
        &self,
        buffer: AudioBuffer,
        source_time: SourceFrameTime,
    ) -> EnqueueOutcome {
        self.enqueue_with_optional_lifetime(buffer, None, source_time)
    }

    /// Enqueue source PCM through the optional device format adapter. Without
    /// an adapter the block already has the configured renderer format.
    pub fn enqueue_source_pcm(
        &self,
        buffer: AudioBuffer,
        source_time: SourceFrameTime,
    ) -> EnqueueOutcome {
        let Some(adaptation) = &self.adaptation else {
            return self.enqueue_with_source_time(buffer, source_time);
        };
        let frames = match validate_enqueue_buffer(&adaptation.source, &buffer) {
            Ok((frames, _)) => frames,
            Err(outcome) => return outcome,
        };
        if frames == 0 {
            return self.renderer.enqueue(self.scope, 0);
        }
        let mut adapter = adaptation.adapter.lock();
        let bound = adapter.output_frame_bound(frames);
        if let Err(outcome) = self.check_adapted_capacity(bound) {
            return outcome;
        }
        self.enqueue_adapted(adapter.push(buffer, source_time), bound)
    }

    /// Flush a device format adapter at the producer's explicit end of input.
    pub fn finish_input(&self) -> EnqueueOutcome {
        let Some(adaptation) = self.adaptation.as_ref() else {
            return self.buffered_input_outcome();
        };
        let mut adapter = adaptation.adapter.lock();
        let bound = adapter.output_frame_bound(0);
        if let Err(outcome) = self.check_adapted_capacity(bound) {
            return outcome;
        }
        self.enqueue_adapted(adapter.finish(), bound)
    }

    fn check_adapted_capacity(&self, frames: usize) -> Result<(), EnqueueOutcome> {
        let publication = &self.source_age;
        let mut queue = self.queue.lock();
        loop {
            if self.renderer.needs_terminal_check(self.scope) {
                return Err(self.renderer.enqueue(self.scope, 0));
            }
            if frames == 0 {
                return Ok(());
            }
            if queue
                .reconcile_actual(publication, &self.renderer, self.scope)
                .is_ok()
            {
                break;
            }
            std::thread::yield_now();
        }
        let queued_frames = queue.queued_frames(publication.channels);
        let queued_buffers = queue.buffer_count();
        let limits = publication.limits;
        if frames > limits.max_chunk_frames()
            || frames > limits.hard_frames().saturating_sub(queued_frames)
            || queued_buffers >= limits.hard_buffers()
        {
            return Err(EnqueueOutcome::Full {
                queued_frames,
                queued_buffers,
            });
        }
        Ok(())
    }

    fn buffered_input_outcome(&self) -> EnqueueOutcome {
        if self.renderer.needs_terminal_check(self.scope) {
            // Resolve Closed versus StaleScope using the normal admission gate.
            return self.renderer.enqueue(self.scope, 0);
        }
        match self.renderer_capacity() {
            Ok(capacity) => EnqueueOutcome::Accepted {
                queued_frames: capacity.current_frames(),
                queued_buffers: capacity.current_buffers(),
            },
            Err(_) => EnqueueOutcome::StaleScope,
        }
    }

    fn enqueue_adapted(
        &self,
        result: Result<Option<AdaptedPcm>, Error>,
        frame_bound: usize,
    ) -> EnqueueOutcome {
        match result {
            Ok(Some(AdaptedPcm {
                buffer,
                source_time,
                media_end_us,
            })) => {
                if buffer.samples.len() / usize::from(self.format.channels) > frame_bound {
                    return EnqueueOutcome::InvalidBuffer;
                }
                self.enqueue_rendered(
                    buffer,
                    None,
                    PcmTiming {
                        source_time,
                        media_end_us,
                    },
                )
            }
            Ok(None) => self.buffered_input_outcome(),
            Err(error) => {
                log::debug!("Failed to prepare device PCM: {error}");
                EnqueueOutcome::InvalidBuffer
            }
        }
    }

    /// Set source-age admission independently of volume and user mute. Each
    /// callback uses one complete policy snapshot. Hold silences output while
    /// consuming media; Automatic restores ordinary playback. A new millisecond
    /// budget starts muted, recovering after two healthy 20 ms blocks with margin.
    pub fn set_source_age_policy(&self, policy: SourceAgePolicy) {
        self.source_age.source_age.set_policy(policy);
    }

    /// Whether source-age policy is awaiting healthy, trustworthy output.
    /// Includes unavailable output and observations older than two actual
    /// device callback periods. Automatic playback always reports `false`.
    pub fn source_age_muted(&self) -> bool {
        if SourceAgePolicy::from_config(self.source_age.source_age.config())
            == SourceAgePolicy::Automatic
        {
            return false;
        }
        let view = self.source_age.control.view();
        self.renderer.needs_terminal_check(self.scope)
            || view.current_revoked()
            || view.timeline_reanchored()
            || self.source_age.source_age.muted()
    }

    fn enqueue_with_optional_lifetime(
        &self,
        buffer: AudioBuffer,
        lifetime: Option<Arc<dyn AudioBufferLifetime>>,
        source_time: SourceFrameTime,
    ) -> EnqueueOutcome {
        // One ingress owns format adaptation and capacity for this player.
        if self.adaptation.is_some() {
            return EnqueueOutcome::FormatMismatch;
        }
        self.enqueue_rendered(buffer, lifetime, source_time.into())
    }

    fn enqueue_rendered(
        &self,
        buffer: AudioBuffer,
        lifetime: Option<Arc<dyn AudioBufferLifetime>>,
        timing: PcmTiming,
    ) -> EnqueueOutcome {
        let channels = self.format.channels as usize;
        let (frames, buffer_duration_us) = match validate_enqueue_buffer(&self.format, &buffer) {
            Ok(validated) => validated,
            Err(outcome) => return outcome,
        };
        let buffer_timestamp = buffer.timestamp;
        let sample_rate = self.format.sample_rate;
        if let Some(end) = timing.media_end_us {
            let nominal_end = buffer_timestamp + buffer_duration_us;
            let device_frame_us = 1_000_000_u64.div_ceil(u64::from(sample_rate));
            if end < buffer_timestamp || end.abs_diff(nominal_end) > device_frame_us {
                return EnqueueOutcome::InvalidBuffer;
            }
        }
        let mut queue = self.queue.lock();
        let outcome = if let Some(publication) = queue.publication.clone() {
            let mut pending = (buffer, lifetime);
            loop {
                match queue.try_enqueue_prepared_with_timing(
                    &publication,
                    &self.renderer,
                    self.scope,
                    pending,
                    frames,
                    timing,
                ) {
                    Ok(outcome) => break outcome,
                    Err(input) => {
                        pending = input;
                        std::thread::yield_now();
                    }
                }
            }
        } else {
            self.renderer.enqueue_with_actual(self.scope, frames, || {
                queue.push_with_timing(buffer, lifetime, timing);
                queue.enqueue_count += 1;
                (queue.queued_frames(channels), queue.buffer_count())
            })
        };
        if !matches!(outcome, EnqueueOutcome::Accepted { .. }) {
            return outcome;
        }

        // Snapshot log fields under the lock but log after dropping it: the
        // audio callback contends on this lock, and logging can block on I/O.
        // Capture log fields only for sampled, trace-enabled enqueues.
        let trace_fields = {
            if log::log_enabled!(log::Level::Trace) && should_log_sample(queue.enqueue_count) {
                Some((
                    queue.enqueue_count,
                    queue.queued_duration_us(channels, sample_rate),
                    queue.buffer_count(),
                    queue.cursor_us,
                    queue.generation,
                ))
            } else {
                None
            }
        };
        drop(queue);

        if let Some((enqueue_count, queued_us, buffers, cursor_us, generation)) = trace_fields {
            log::trace!(
                "Audio buffer enqueued: enqueue={}, ts={}µs, duration={:.1}ms, queued={:.1}ms, buffers={}, cursor={}µs, generation={}",
                enqueue_count,
                buffer_timestamp,
                buffer_duration_us as f64 / 1000.0,
                us_to_ms(queued_us),
                buffers,
                cursor_us,
                generation,
            );
        }
        outcome
    }

    /// Clear queued audio and reset playback state.
    pub fn clear(&self) {
        let mut adapter = self
            .adaptation
            .as_ref()
            .map(|adaptation| adaptation.adapter.lock());
        let channels = self.format.channels as usize;
        let sample_rate = self.format.sample_rate;

        // Snapshot log fields under the lock but log after dropping it: the
        // audio callback contends on this lock, and logging can block on I/O.
        let debug_fields = {
            let mut queue = self.queue.lock();
            let fields = log::log_enabled!(log::Level::Debug).then(|| {
                (
                    queue.queued_duration_us(channels, sample_rate),
                    queue.buffer_count(),
                    queue.cursor_us,
                    queue.generation,
                )
            });
            if self
                .renderer
                .clear_with_actual(self.scope, || queue.clear())
                != RendererOperationOutcome::Applied
            {
                return;
            }
            fields
        };
        if let Some(adapter) = &mut adapter {
            adapter.clear();
        }

        if let Some((queued_us, buffers, cursor_us, generation)) = debug_fields {
            log::debug!(
                "Cleared playback queue: queued={:.1}ms, buffers={}, cursor={}µs, generation={}",
                us_to_ms(queued_us),
                buffers,
                cursor_us,
                generation,
            );
        }
    }

    /// Release the underlying audio output device.
    ///
    /// Consuming the player drops its active `cpal::Stream`, allowing another
    /// local source to open the same device. Use this before advertising
    /// `state: "external_source"`.
    ///
    /// The returned [`GainControl`] preserves Sendspin's software volume/mute
    /// state across the handoff. It does not reflect hardware or OS mixer
    /// changes made by the external source.
    pub fn release_audio_device(self) -> GainControl {
        let gain = self.gain.clone();
        let _ = self.teardown();
        gain
    }

    /// Current opaque renderer scope.
    pub fn scope(&self) -> PlayerScope {
        self.scope
    }

    /// Read bounded renderer capacity from the scope-fenced owner.
    pub fn renderer_capacity(&self) -> Result<RendererCapacitySnapshot, RendererOperationOutcome> {
        self.renderer.capacity(self.scope)
    }

    /// Read complete typed renderer health from the scope-fenced owner.
    pub fn renderer_health(&self) -> Result<RendererHealthSnapshot, RendererOperationOutcome> {
        self.renderer.health(self.scope)
    }

    /// Observe the prepared and consumed positions without polling the source queue.
    /// The output preparation worker publishes changes, outside the audio callback.
    pub fn subscribe_prepared_output(
        &self,
    ) -> tokio::sync::watch::Receiver<crate::audio::PreparedOutputProgress> {
        self.source_age.prepared_progress.subscribe()
    }

    /// Latest physical device callback window, including silent callbacks.
    pub fn callback_window(&self) -> Result<Option<CallbackWindow>, RendererOperationOutcome> {
        self.renderer.callback_window(self.scope)
    }

    /// Physical buffer demand and, when measured, its presentation window.
    pub fn callback_observation(
        &self,
    ) -> Result<Option<CallbackObservation>, RendererOperationOutcome> {
        self.renderer.callback_observation(self.scope)
    }

    /// Read committed consumption without waiting for timestamp telemetry.
    pub fn media_boundary_us(&self) -> Result<Option<i64>, RendererOperationOutcome> {
        self.renderer.media_boundary_us(self.scope)
    }

    /// The last callback's paired media/device observation for this active output.
    pub fn frame_presentation(
        &self,
    ) -> Result<Option<FramePresentation>, RendererOperationOutcome> {
        self.renderer.frame_presentation(self.scope)
    }

    /// Count media frames consumed by this renderer scope.
    pub fn consumed_frames(&self) -> Result<u64, RendererOperationOutcome> {
        self.renderer.consumed_frames(self.scope)
    }

    /// Close queue acceptance and callback consumption without dropping the stream.
    pub fn close(&self) -> RendererOperationOutcome {
        self.renderer.close(self.scope)
    }

    /// Hold output for an explicit release. Call before arming or enqueueing
    /// PCM. Returns whether the fresh open scope accepted the hold.
    /// Processing hooks still receive silent buffers during the hold, with
    /// their changes discarded for those buffers.
    pub fn defer_scheduled_start(&self) -> bool {
        self.renderer.defer_scheduled_start(self.scope)
    }

    /// Arm an explicit Zone presentation timestamp for this scope.
    pub fn arm_scheduled_start(&self, start_at_zone_us: i64) -> ScheduledArmOutcome {
        self.renderer
            .arm_scheduled_start(self.scope, start_at_zone_us)
    }

    /// Release the deferred start with the same timestamp passed to arm.
    /// Returns whether the current open scope accepted the release.
    pub fn release_scheduled_start(&self, start_at_zone_us: i64) -> bool {
        self.renderer
            .release_scheduled_start(self.scope, start_at_zone_us)
    }

    /// Read the scheduled presentation state for this scope.
    pub fn start_state(&self) -> Result<StartState, RendererOperationOutcome> {
        self.renderer.start_state(self.scope)
    }

    /// Abort only while the scheduled boundary has not won.
    pub fn abort_before_start(&self) -> PreStartAbortOutcome {
        abort_before_start_with_queue(&self.renderer, self.scope, &self.queue, || {})
    }

    /// Drop the stream through the sole shared terminal finalizer.
    pub fn teardown(&self) -> TerminalOutcome {
        teardown_with_queue(&self.renderer, self.scope, &self.queue)
    }

    /// Close this execution and retain its running stream after the callback
    /// returns the previous execution by `deadline`. On timeout or device fault,
    /// the same terminal finalizer releases the stream instead. Native shutdown
    /// and worker cleanup may finish after the deadline.
    pub fn retire_output(&self, deadline: Instant) -> OutputRetirement {
        let boundary = self.renderer.media_boundary_publisher(self.scope).ok();
        let mut queue = self.queue.lock();
        // The finalizer consumes this closure at the claim or before waiting on
        // a competing claim. That releases the queue before the worker is joined.
        let (outcome, stream) =
            self.renderer
                .retire_output_with_actual(self.scope, deadline, move || queue.clear());
        let media_boundary_us = boundary.and_then(|boundary| boundary.read());
        match stream {
            Some(stream) => OutputRetirement::Retained {
                media_boundary_us,
                stream,
                finalization: outcome
                    .finalization()
                    .expect("retained stream is finalized"),
            },
            None => OutputRetirement::Finalized {
                media_boundary_us,
                outcome,
            },
        }
    }

    /// Return the configured audio format.
    pub fn format(&self) -> &AudioFormat {
        &self.format
    }

    /// Check if the audio stream has encountered an error.
    ///
    /// Returns the error message if one occurred, clearing it in the process.
    pub fn take_error(&self) -> Option<String> {
        self.last_error.lock().take()
    }

    /// Check if the audio stream has an error without clearing it.
    pub fn has_error(&self) -> bool {
        self.last_error.lock().is_some()
    }

    /// Get a reference to the volume/mute control.
    ///
    /// Call `.clone()` if you need an owned handle to share across threads
    /// (cloning is cheap — single `Arc` increment, no data copy).
    pub fn gain_control(&self) -> &GainControl {
        &self.gain
    }

    // -- Volume/mute convenience methods --
    //
    // These promote the most common operations for ergonomics in simple
    // use-cases. For full control, use `gain_control()` directly.

    /// Current volume as 0-100.
    pub fn volume(&self) -> u8 {
        self.gain.volume()
    }

    /// Whether playback is currently muted.
    pub fn is_muted(&self) -> bool {
        self.gain.is_muted()
    }

    /// Set playback volume (0-100).
    pub fn set_volume(&self, volume: u8) {
        self.gain.set_volume(volume);
    }

    /// Set mute state.
    pub fn set_mute(&self, muted: bool) {
        self.gain.set_mute(muted);
    }

    /// Set a validated device playback delay.
    ///
    /// Compensates for external speaker/amplifier latency: the server pre-sends
    /// audio by this amount, so the player shifts each sample's emission earlier
    /// by the same delay to keep alignment correct. Publishes a delay update and
    /// requests a reanchor; returning does not mean the audible transition has
    /// completed. Until preparation can apply the new target, playback retains
    /// the previous effective delay.
    ///
    /// A delay change is an intentional local timing offset, not clock drift.
    /// Request a one-shot reanchor so the audio callback either skips forward or
    /// waits for the new target time instead of feeding the delay delta through
    /// pitch-shifting drift correction.
    pub fn set_device_delay(&self, delay_ms: DeviceDelayMs) -> ReanchorRequired {
        set_device_delay_state(&self.queue, &self.static_delay_us, delay_ms);
        ReanchorRequired
    }

    /// Validate and set a protocol static delay without clamping.
    pub fn set_static_delay(&self, delay_ms: u16) -> Result<ReanchorRequired, DeviceDelayError> {
        DeviceDelayMs::new(f64::from(delay_ms)).map(|delay| self.set_device_delay(delay))
    }

    /// Observe sync on a host-owned, non-audio thread. No logging is performed
    /// by this observer; dropping the player still closes the stream normally.
    pub fn sync_diagnostics(&self) -> SyncDiagnosticsReader {
        self.diagnostics.clone()
    }

    /// Current static delay in milliseconds.
    pub fn static_delay_ms(&self) -> u16 {
        (self.static_delay_us.load(Ordering::Relaxed) / 1_000) as u16
    }

    /// Current validated device delay in fractional milliseconds.
    pub fn device_delay_ms(&self) -> f64 {
        self.static_delay_us.load(Ordering::Relaxed) as f64 / 1_000.0
    }

    fn build_stream(
        device: &Device,
        output: NegotiatedOutput,
        buffer_size: BufferSize,
        queue: Arc<Mutex<PlaybackQueue>>,
        clock_sync: Arc<Mutex<ClockSync>>,
        format: AudioFormat,
        mut cb_config: CallbackConfig,
        outputs: CallbackOutputs,
        diagnostics: SyncDiagnosticsReader,
    ) -> Result<(Stream, output_callback::OutputCallbackControl), Error> {
        let scope = outputs.scope;
        let device_config = output.config();
        let mut stream_config = device_config.config();
        stream_config.buffer_size = buffer_size;
        let mono_to_stereo = format.channels == 1 && stream_config.channels == 2;
        cb_config.max_callback_frames = output.callback_capacity(buffer_size);
        let native = NativeOutputFormat {
            device: *device_config,
            buffer_size,
            render_channels: format.channels,
            max_callback_frames: cb_config.max_callback_frames,
        };

        macro_rules! output_stream {
            ($sample:ty) => {{
                let callback = prepare_output_execution(
                    queue,
                    clock_sync,
                    format,
                    cb_config,
                    &outputs,
                    diagnostics,
                )?;
                let renderer_for_preparation = outputs.renderer.clone();
                let (mut slot, control) = output_callback::slot(callback, outputs, native);
                let errors = Arc::clone(&control.errors);
                let result = build_prepared_output_stream(
                    device,
                    stream_config,
                    move |data: &mut [$sample], info: &cpal::OutputCallbackInfo| {
                        let Some(callback) = slot.at_boundary() else {
                            data.fill(<$sample as Sample>::EQUILIBRIUM);
                            return;
                        };
                        render_output_channels(data, mono_to_stereo, |input| {
                            callback.render(
                                input,
                                info.timestamp(),
                                info.timestamp_source(),
                                info.timestamp_diagnostics(),
                                Instant::now(),
                            );
                        });
                    },
                    move |err| errors.record(err),
                )
                .map_err(|e| Error::Output(e.to_string()));
                if result.is_err() {
                    let _ = renderer_for_preparation.teardown(scope);
                }
                result.map(|stream| (stream, control))
            }};
        }

        log::debug!(
            "Using output device: {}, config: {:?}",
            device
                .id()
                .map(|id| format!("{:?}", id))
                .map_err(|e| Error::Output(e.to_string()))?,
            device_config,
        );
        match device_config.sample_format() {
            SampleFormat::F32 => output_stream!(f32),
            SampleFormat::F64 => output_stream!(f64),
            SampleFormat::I8 => output_stream!(i8),
            SampleFormat::I16 => output_stream!(i16),
            SampleFormat::I24 => output_stream!(I24),
            SampleFormat::I32 => output_stream!(i32),
            SampleFormat::I64 => output_stream!(i64),
            SampleFormat::U8 => output_stream!(u8),
            SampleFormat::U16 => output_stream!(u16),
            SampleFormat::U32 => output_stream!(u32),
            SampleFormat::U64 => output_stream!(u64),
            _ => Err(Error::Output(format!(
                "Unsupported sample format: {:?}",
                device_config.sample_format()
            ))),
        }
    }
}

/// PulseAudio's server-managed default may prefill seconds in one request.
/// Bound this player's server queue without asking PulseAudio to adjust the
/// sink hardware latency (Fixed's behavior, which under-serves some WSLg sinks).
/// Other hosts and callers' explicit Fixed settings retain their normal path.
fn build_prepared_output_stream<T, D, E>(
    device: &Device,
    config: StreamConfig,
    data_callback: D,
    error_callback: E,
) -> Result<Stream, cpal::Error>
where
    T: cpal::SizedSample,
    D: FnMut(&mut [T], &cpal::OutputCallbackInfo) + Send + 'static,
    E: FnMut(cpal::Error) + Send + 'static,
{
    #[cfg(target_os = "linux")]
    if config.buffer_size == cpal::BufferSize::Default {
        if let cpal::platform::DeviceInner::PulseAudio(pulse) = device.as_inner() {
            // 20ms minreq / 40ms target fits the ordinary 60ms ready horizon,
            // including a two-period prefill. This is a server queue budget,
            // not a guarantee about arbitrary host scheduling or bursts.
            return pulse
                .build_output_stream_with_buffer_budget(
                    config,
                    (config.sample_rate / 50).max(1),
                    data_callback,
                    error_callback,
                    None,
                )
                .map(Stream::from);
        }
    }
    device.build_output_stream(config, data_callback, error_callback, None)
}

/// Rendering state for one player scope. The output stream supplies the native
/// sample buffer, its timestamps, and the local capture instant.
struct PreparedOutputCallback {
    device: runtime::Device,
    config: CallbackConfig,
    renderer: RendererOwner,
    scope: PlayerScope,
}

impl PreparedOutputCallback {
    fn render<T: cpal::SizedSample + cpal::FromSample<f32>>(
        &mut self,
        data: &mut [T],
        timestamp: cpal::OutputStreamTimestamp,
        source: cpal::OutputTimestampSource,
        evidence: Option<cpal::OutputTimestampDiagnostics>,
        captured_at: Instant,
    ) {
        self.device.render(
            data,
            timestamp,
            source,
            evidence,
            captured_at,
            &mut self.config,
            &self.renderer,
            self.scope,
        );
    }
}

fn prepare_output_execution(
    queue: Arc<Mutex<PlaybackQueue>>,
    clock_sync: Arc<Mutex<ClockSync>>,
    format: AudioFormat,
    config: CallbackConfig,
    outputs: &CallbackOutputs,
    diagnostics: SyncDiagnosticsReader,
) -> Result<PreparedOutputCallback, Error> {
    let (callback, worker) = make_output_callback(
        queue,
        clock_sync,
        format,
        config,
        outputs.renderer.clone(),
        outputs.scope,
        diagnostics,
    )?;
    outputs
        .renderer
        .attach_preparation_resource(outputs.scope, Box::new(worker.spawn()?))
        .map_err(|_| Error::Output("renderer rejected preparation ownership".into()))?;
    Ok(callback)
}

fn make_output_callback(
    queue: Arc<Mutex<PlaybackQueue>>,
    clock_sync: Arc<Mutex<ClockSync>>,
    format: AudioFormat,
    config: CallbackConfig,
    renderer: RendererOwner,
    scope: PlayerScope,
    diagnostics: SyncDiagnosticsReader,
) -> Result<(PreparedOutputCallback, runtime::Worker), Error> {
    let (device, worker) = runtime::build(
        queue,
        clock_sync,
        &format,
        &config,
        renderer.clone(),
        scope,
        diagnostics,
    )?;
    Ok((
        PreparedOutputCallback {
            device,
            config,
            renderer,
            scope,
        },
        worker,
    ))
}

impl Drop for SyncedPlayer {
    fn drop(&mut self) {
        let _ = self.teardown();
    }
}

#[cfg(test)]
mod tests {
    // Note: SyncedPlayer's convenience methods (volume, is_muted, set_volume,
    // set_mute, gain_control) delegate to GainControl which is thoroughly tested
    // in gain.rs. Canonical data callback tests are in callback_tests.

    use super::{
        abort_before_start_with_queue, canonical_presentation_zone_us, classify_output_timestamp,
        default_renderer_limits, set_device_delay_state, teardown_with_queue, try_callback_queue,
        try_callback_timing_queue, validate_enqueue_buffer, validate_output_format,
        windows_default_buffer_frames, CallbackQueuePhase, DeviceDelayError, DeviceDelayMs,
        PlaybackQueue, SyncDiagnosticsSnapshot, MAX_STATIC_DELAY_MS,
    };
    use crate::audio::{
        AudioBuffer, AudioFormat, Codec, EnqueueOutcome, PlayerScope, PreStartAbortOutcome,
        RendererFault, RendererOperationOutcome, RendererOwner, RendererQueueLimits,
        ScheduledArmOutcome, ScheduledStartOutcome, TerminalOutcome,
    };
    use cpal::Sample;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{mpsc, Arc};
    use std::thread;

    fn record_output_error(
        renderer: &RendererOwner,
        scope: PlayerScope,
        error: &Arc<Mutex<Option<String>>>,
        err: cpal::Error,
    ) {
        super::output_callback::StreamErrors::new(super::CallbackOutputs {
            renderer: renderer.clone(),
            scope,
            error: Arc::clone(error),
        })
        .record(err);
    }

    #[test]
    fn output_terminal_contract_nonfatal_route_and_priority_keep_stream_active() {
        for kind in [
            cpal::ErrorKind::DeviceChanged,
            cpal::ErrorKind::RealtimeDenied,
            cpal::ErrorKind::Xrun,
        ] {
            let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
            let scope = owner.mint_scope().unwrap();
            let error = Arc::new(Mutex::new(None));
            record_output_error(&owner, scope, &error, cpal::Error::new(kind));
            assert_eq!(owner.health(scope).unwrap().fault(), None, "{kind:?}");
            assert!(error.lock().is_none(), "{kind:?}");
            assert_eq!(owner.close(scope), RendererOperationOutcome::Applied);
        }
    }

    #[test]
    fn output_terminal_contract_unavailable_output_preserves_invalidation() {
        for kind in [
            cpal::ErrorKind::DeviceNotAvailable,
            cpal::ErrorKind::StreamInvalidated,
        ] {
            let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
            let scope = owner.mint_scope().unwrap();
            let error = Arc::new(Mutex::new(None));
            record_output_error(&owner, scope, &error, cpal::Error::new(kind));
            assert_eq!(
                owner.health(scope).unwrap().fault(),
                Some(RendererFault::OutputInvalidated)
            );
            assert!(error.lock().is_some());
        }
    }

    #[test]
    fn output_terminal_contract_other_failure_remains_terminal() {
        let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
        let scope = owner.mint_scope().unwrap();
        let error = Arc::new(Mutex::new(None));
        record_output_error(
            &owner,
            scope,
            &error,
            cpal::Error::new(cpal::ErrorKind::BackendError),
        );
        assert_eq!(
            owner.health(scope).unwrap().fault(),
            Some(RendererFault::CallbackFailed)
        );
        assert!(error.lock().is_some());
    }

    #[test]
    fn output_terminal_contract_finalization_preserves_scope_media_boundary() {
        for boundary in [None, Some(123_456)] {
            let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
            let scope = owner.mint_scope().unwrap();
            if let Some(boundary) = boundary {
                owner
                    .media_boundary_publisher(scope)
                    .unwrap()
                    .publish(boundary);
            }
            let error = Arc::new(Mutex::new(None));
            record_output_error(
                &owner,
                scope,
                &error,
                cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable),
            );
            let first = owner.teardown(scope).finalization().unwrap();
            assert_eq!(owner.media_boundary_us(scope), Ok(boundary));
            assert_eq!(owner.teardown(scope).finalization(), Some(first));
            let replacement = owner.mint_scope().unwrap();
            assert_eq!(
                owner.media_boundary_us(scope),
                Err(RendererOperationOutcome::StaleScope)
            );
            assert_eq!(owner.media_boundary_us(replacement), Ok(None));
        }
    }

    #[test]
    fn audio_path_output_config_accepts_nondefault_sample_format() {
        use cpal::{SampleFormat, SupportedBufferSize, SupportedStreamConfigRange};
        let candidates = [
            SupportedStreamConfigRange::new(
                2,
                44_100,
                44_100,
                SupportedBufferSize::Unknown,
                SampleFormat::F32,
            ),
            SupportedStreamConfigRange::new(
                2,
                48_000,
                96_000,
                SupportedBufferSize::Unknown,
                SampleFormat::I16,
            ),
        ];
        let selected =
            super::select_device_output_config(&test_format(), SampleFormat::F32, &candidates)
                .expect("a nondefault sample format supports the requested rate and channels");
        assert_eq!(selected.sample_rate(), 48_000);
        assert_eq!(selected.channels(), 2);
        assert_eq!(selected.sample_format(), SampleFormat::I16);
    }

    #[test]
    fn mono_output_prefers_native_and_falls_back_only_to_stereo() {
        assert_eq!(
            super::select_output_channels(1, [2, 1].into_iter()).unwrap(),
            1
        );
        assert_eq!(
            super::select_output_channels(1, [2].into_iter()).unwrap(),
            2
        );
        assert!(super::select_output_channels(1, [6].into_iter()).is_err());
        assert!(super::select_output_channels(2, [1].into_iter()).is_err());
        assert_eq!(
            super::select_output_channels(2, [2].into_iter()).unwrap(),
            2
        );
    }

    /// Standard test format: 48kHz stereo 24-bit PCM.
    fn test_format() -> AudioFormat {
        AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 24,
            codec_header: None,
        }
    }

    /// Mono variant of [`test_format`].
    fn test_format_mono() -> AudioFormat {
        AudioFormat {
            channels: 1,
            ..test_format()
        }
    }

    fn renderer_harness() -> (RendererOwner, PlayerScope, Arc<Mutex<PlaybackQueue>>) {
        let owner = RendererOwner::new(RendererQueueLimits::new(32, 8, 16).unwrap());
        let scope = owner.mint_scope().unwrap();
        (owner, scope, Arc::new(Mutex::new(PlaybackQueue::new())))
    }

    #[test]
    fn timestamp_provenance_callback_observation_uses_value_and_source_pair() {
        let first = cpal::OutputStreamTimestamp {
            callback: cpal::StreamInstant::from_nanos(10),
            playback: cpal::StreamInstant::from_nanos(20),
        };
        let equal = cpal::OutputStreamTimestamp {
            callback: cpal::StreamInstant::from_nanos(11),
            playback: cpal::StreamInstant::from_nanos(20),
        };
        let earlier = cpal::OutputStreamTimestamp {
            callback: cpal::StreamInstant::from_nanos(12),
            playback: cpal::StreamInstant::from_nanos(19),
        };
        let later = cpal::OutputStreamTimestamp {
            callback: cpal::StreamInstant::from_nanos(13),
            playback: cpal::StreamInstant::from_nanos(21),
        };

        let first_observation =
            classify_output_timestamp(first, cpal::OutputTimestampSource::DevicePresentation, None);
        assert_eq!(first_observation.timestamp, first);
        assert_eq!(
            first_observation.source,
            cpal::OutputTimestampSource::DevicePresentation
        );
        assert!(!first_observation.monotonic_violation);

        for (timestamp, source, expected_violation) in [
            (equal, cpal::OutputTimestampSource::MonotonicFallback, false),
            (earlier, cpal::OutputTimestampSource::Unspecified, true),
            (
                later,
                cpal::OutputTimestampSource::DevicePresentation,
                false,
            ),
        ] {
            let observation = classify_output_timestamp(timestamp, source, Some(first.playback));
            assert_eq!(observation.timestamp, timestamp);
            assert_eq!(observation.source, source);
            assert_eq!(observation.monotonic_violation, expected_violation);
        }
    }

    #[test]
    fn timestamp_provenance_survives_clear_and_reanchor_on_same_stream() {
        let (owner, scope, queue) = renderer_harness();
        assert!(owner.try_callback_telemetry(
            scope,
            cpal::OutputTimestampSource::DevicePresentation,
            false,
        ));
        let before = owner.health(scope).unwrap().output_timestamps();

        assert_eq!(owner.clear(scope), RendererOperationOutcome::Applied);
        let delay_us = AtomicU64::new(0);
        set_device_delay_state(&queue, &delay_us, DeviceDelayMs::new(25.0).unwrap());
        assert!(queue.lock().force_reanchor);

        assert_eq!(owner.health(scope).unwrap().output_timestamps(), before);
    }

    fn mono_buffer(timestamp: i64, frames: usize) -> AudioBuffer {
        AudioBuffer {
            timestamp,
            samples: Arc::from(vec![0f32; frames]),
            format: test_format_mono(),
        }
    }

    fn enqueue_harness(
        owner: &RendererOwner,
        scope: PlayerScope,
        queue: &Mutex<PlaybackQueue>,
        buffer: AudioBuffer,
    ) -> EnqueueOutcome {
        let frames = buffer.samples.len();
        let mut queue = queue.lock();
        owner.enqueue_with_actual(scope, frames, || {
            queue.push(buffer);
            (queue.queued_frames(1), queue.buffer_count())
        })
    }

    #[test]
    fn renderer_callback_commit_cannot_overwrite_later_enqueue() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));

        let mut permit = owner.try_callback_permit(scope).unwrap();
        let mut queue_guard = queue.try_lock().unwrap();
        assert!(queue_guard.next_frame(1, 48_000).is_some());
        let queued_frames = queue_guard.queued_frames(1);
        let queued_buffers = queue_guard.buffer_count();

        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let enqueue = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || {
                started_tx.send(()).unwrap();
                let outcome = enqueue_harness(&owner, scope, &queue, mono_buffer(10_000, 2));
                done_tx.send(()).unwrap();
                outcome
            })
        };
        started_rx.recv().unwrap();
        assert_eq!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty));
        permit.record_actual_progress(1, None, queued_frames, queued_buffers);
        drop(queue_guard);
        drop(permit);
        assert!(matches!(
            enqueue.join().unwrap(),
            EnqueueOutcome::Accepted { .. }
        ));

        let queue = queue.lock();
        let capacity = owner.capacity(scope).unwrap();
        assert_eq!(capacity.current_frames(), queue.queued_frames(1));
        assert_eq!(capacity.current_buffers(), queue.buffer_count());
        assert_eq!(capacity.current_frames(), 5);
    }

    #[test]
    fn close_after_heartbeat_fences_callback_consumption() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert!(owner.try_callback_heartbeat(scope));
        assert_eq!(owner.close(scope), RendererOperationOutcome::Applied);
        assert!(owner.try_callback_permit(scope).is_none());

        let queue = queue.lock();
        assert_eq!(queue.queued_frames(1), 4);
        let health = owner.health(scope).unwrap();
        assert_eq!(health.queued_frames(), 4);
        assert_eq!(health.consumed_frames(), 0);
    }

    #[test]
    fn open_scope_queue_contention_silence_is_observable() {
        let (owner, scope, queue) = renderer_harness();
        let mut observation = SyncDiagnosticsSnapshot::default();
        let queue_guard = queue.lock();
        for phase in [
            CallbackQueuePhase::TimingSnapshot,
            CallbackQueuePhase::StartupReanchor,
            CallbackQueuePhase::CorrectionReanchor,
            CallbackQueuePhase::Render,
        ] {
            observation.callbacks += 1;
            assert!(owner.try_callback_heartbeat(scope));
            assert!(try_callback_queue(
                &owner,
                scope,
                &queue,
                6,
                phase,
                &mut observation,
                |_, _| { unreachable!("contended queue must not run callback operation") }
            )
            .is_none());
        }
        drop(queue_guard);

        let health = owner.health(scope).unwrap();
        assert_eq!(health.callback_count(), 4);
        assert_eq!(health.underrun_frames(), 24);
        assert_eq!(observation.queue_lock_misses, 4);
        assert_eq!(observation.renderer_access_misses, 0);
        assert_eq!(observation.access_silence_frames, 24);
        assert_eq!(observation.last_access_miss_callback, 4);
        assert_eq!(observation.last_access_miss_phase, Some("render"));
        assert_eq!(health.consumed_frames(), 0);
    }

    #[test]
    fn scheduled_start_production_queue_waits_wins_and_reuses_frozen_boundary() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(scope, 100),
            ScheduledArmOutcome::Armed
        );
        assert_eq!(
            owner.arm_scheduled_start(scope, 200),
            ScheduledArmOutcome::AlreadyArmed {
                start_at_zone_us: 100,
            }
        );

        assert!(owner.try_callback_heartbeat(scope));
        let waiting = try_callback_queue(
            &owner,
            scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue, permit| {
                let decision = permit.scheduled_start(Some(99));
                (decision, queue.queued_frames(1), queue.buffer_count())
            },
        )
        .unwrap();
        assert_eq!(
            waiting,
            (
                ScheduledStartOutcome::Waiting {
                    start_at_zone_us: 100,
                },
                4,
                1,
            )
        );
        let waiting_health = owner.health(scope).unwrap();
        assert_eq!(waiting_health.callback_count(), 1);
        assert_eq!(waiting_health.consumed_frames(), 0);
        assert_eq!(waiting_health.last_presentation_boundary_zone_us(), None);

        assert!(owner.try_callback_heartbeat(scope));
        let won = try_callback_queue(
            &owner,
            scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue, permit| {
                let decision = permit.scheduled_start(Some(100));
                assert!(queue.next_frame(1, 48_000).is_some());
                permit.record_actual_progress(
                    1,
                    None,
                    queue.queued_frames(1),
                    queue.buffer_count(),
                );
                decision
            },
        )
        .unwrap();
        assert_eq!(
            won,
            ScheduledStartOutcome::BoundaryWon {
                start_at_zone_us: 100,
            }
        );

        assert!(owner.try_callback_heartbeat(scope));
        let started = try_callback_queue(
            &owner,
            scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue, permit| {
                let decision = permit.scheduled_start(None);
                assert!(queue.next_frame(1, 48_000).is_some());
                permit.record_actual_progress(
                    1,
                    None,
                    queue.queued_frames(1),
                    queue.buffer_count(),
                );
                decision
            },
        )
        .unwrap();
        assert_eq!(
            started,
            ScheduledStartOutcome::Started {
                start_at_zone_us: 100,
            }
        );
        let health = owner.health(scope).unwrap();
        assert_eq!(health.callback_count(), 3);
        assert_eq!(health.consumed_frames(), 2);
        assert_eq!(health.last_presentation_boundary_zone_us(), Some(100));

        {
            let mut queue = queue.lock();
            assert_eq!(
                owner.clear_with_actual(scope, || queue.clear()),
                RendererOperationOutcome::Applied
            );
            assert_eq!(queue.queued_frames(1), 0);
            assert_eq!(queue.buffer_count(), 0);
        }
        assert_eq!(
            owner.start_state(scope).unwrap(),
            crate::audio::StartState::BoundaryWon {
                start_at_zone_us: 100,
            }
        );
        assert_eq!(
            owner
                .health(scope)
                .unwrap()
                .last_presentation_boundary_zone_us(),
            Some(100)
        );
        assert_eq!(
            owner.arm_scheduled_start(scope, 200),
            ScheduledArmOutcome::BoundaryAlreadyWon {
                start_at_zone_us: 100,
            }
        );
    }

    #[test]
    fn scheduled_start_honors_positive_static_delay() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(scope, 100_000),
            ScheduledArmOutcome::Armed
        );

        let before = canonical_presentation_zone_us(Some(94_999), 5_000);
        let waiting = try_callback_queue(
            &owner,
            scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue, permit| {
                let outcome = permit.scheduled_start(before);
                (outcome, queue.queued_frames(1), queue.buffer_count())
            },
        )
        .unwrap();
        assert_eq!(
            waiting,
            (
                ScheduledStartOutcome::Waiting {
                    start_at_zone_us: 100_000,
                },
                4,
                1,
            )
        );

        let at_boundary = canonical_presentation_zone_us(Some(95_000), 5_000);
        let won = try_callback_queue(
            &owner,
            scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue, permit| {
                let outcome = permit.scheduled_start(at_boundary);
                assert!(queue.next_frame(1, 48_000).is_some());
                permit.record_actual_progress(
                    1,
                    None,
                    queue.queued_frames(1),
                    queue.buffer_count(),
                );
                outcome
            },
        )
        .unwrap();
        assert_eq!(
            won,
            ScheduledStartOutcome::BoundaryWon {
                start_at_zone_us: 100_000,
            }
        );
        assert_eq!(owner.health(scope).unwrap().consumed_frames(), 1);
        assert_eq!(canonical_presentation_zone_us(None, 5_000), None);
        assert_eq!(canonical_presentation_zone_us(Some(i64::MAX), 1), None);
        assert_eq!(canonical_presentation_zone_us(Some(0), u64::MAX), None);
    }

    #[test]
    fn timing_snapshot_reads_queue_during_renderer_contention() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        let permit = owner.try_callback_permit(scope).unwrap();
        let mut observation = SyncDiagnosticsSnapshot::default();
        let snapshot = try_callback_timing_queue(&owner, &queue, 1, &mut observation, |queue| {
            (queue.cursor_us, queue.generation)
        });
        drop(permit);
        assert_eq!(snapshot, Some((0, 0)));
        assert_eq!(observation.access_silence_frames, 0);
    }

    #[test]
    fn scheduled_start_timing_snapshot_changes_are_advisory() {
        let (owner, idle_scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, idle_scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        let idle_snapshot = try_callback_timing_queue(
            &owner,
            &queue,
            1,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue| (queue.cursor_us, queue.generation),
        )
        .unwrap();
        assert_eq!(idle_snapshot, (0, 0));
        assert_eq!(
            owner.arm_scheduled_start(idle_scope, 100),
            ScheduledArmOutcome::Armed
        );
        let armed_after_idle_snapshot = try_callback_queue(
            &owner,
            idle_scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |_queue, permit| permit.scheduled_start(Some(100)),
        )
        .unwrap();
        assert_eq!(
            armed_after_idle_snapshot,
            ScheduledStartOutcome::BoundaryWon {
                start_at_zone_us: 100,
            }
        );

        assert!(owner.teardown(idle_scope).finalization().is_some());
        queue.lock().clear();
        let armed_scope = owner.mint_scope().expect("first scope released");
        assert!(matches!(
            enqueue_harness(&owner, armed_scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(armed_scope, 200),
            ScheduledArmOutcome::Armed
        );
        let armed_snapshot = try_callback_timing_queue(
            &owner,
            &queue,
            1,
            &mut SyncDiagnosticsSnapshot::default(),
            |queue| (queue.cursor_us, queue.generation),
        )
        .unwrap();
        assert_eq!(armed_snapshot, (0, 1));
        {
            let mut actual_queue = queue.lock();
            assert_eq!(
                owner.clear_with_actual(armed_scope, || actual_queue.clear()),
                RendererOperationOutcome::Applied
            );
        }
        let idle_after_armed_snapshot = try_callback_queue(
            &owner,
            armed_scope,
            &queue,
            1,
            CallbackQueuePhase::Render,
            &mut SyncDiagnosticsSnapshot::default(),
            |_queue, permit| permit.scheduled_start(Some(200)),
        )
        .unwrap();
        assert_eq!(
            idle_after_armed_snapshot,
            ScheduledStartOutcome::Unscheduled
        );
    }

    #[test]
    fn pre_start_abort_clears_actual_queue_and_fences_callback() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(scope, 100),
            ScheduledArmOutcome::Armed
        );

        let outcome = {
            let mut queue = queue.lock();
            owner.abort_before_start_with_actual(scope, || queue.clear())
        };
        assert!(matches!(outcome, PreStartAbortOutcome::Won(_)));
        assert!(owner.try_callback_permit(scope).is_none());
        let queue = queue.lock();
        assert_eq!(queue.queued_frames(1), 0);
        assert_eq!(queue.buffer_count(), 0);
        let capacity = owner.capacity(scope).unwrap();
        assert_eq!(capacity.current_frames(), 0);
        assert_eq!(capacity.current_buffers(), 0);
    }

    #[test]
    fn scheduled_start_callback_and_actual_abort_linearize() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(scope, 100),
            ScheduledArmOutcome::Armed
        );
        let mut permit = owner.try_callback_permit(scope).unwrap();
        let queue_guard = queue.lock();
        let (started_tx, started_rx) = mpsc::channel();
        let abort = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || {
                started_tx.send(()).unwrap();
                abort_before_start_with_queue(&owner, scope, &queue, || {})
            })
        };
        started_rx.recv().unwrap();
        assert_eq!(
            permit.scheduled_start(Some(100)),
            ScheduledStartOutcome::BoundaryWon {
                start_at_zone_us: 100,
            }
        );
        drop(queue_guard);
        drop(permit);

        assert_eq!(
            abort.join().unwrap(),
            PreStartAbortOutcome::BoundaryAlreadyWon {
                start_at_zone_us: 100,
            }
        );
        assert!(matches!(
            owner.terminal_state(scope).unwrap(),
            crate::audio::TerminalState::Open
        ));
        assert_eq!(queue.lock().queued_frames(1), 4);
        assert_eq!(owner.capacity(scope).unwrap().current_frames(), 4);

        assert!(owner.teardown(scope).finalization().is_some());
        queue.lock().clear();
        let abort_scope = owner.mint_scope().expect("first scope released");
        assert!(matches!(
            enqueue_harness(&owner, abort_scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        assert_eq!(
            owner.arm_scheduled_start(abort_scope, 200),
            ScheduledArmOutcome::Armed
        );

        let permit = owner.try_callback_permit(abort_scope).unwrap();
        let (queue_locked_tx, queue_locked_rx) = mpsc::channel();
        let abort = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || {
                abort_before_start_with_queue(&owner, abort_scope, &queue, || {
                    queue_locked_tx.send(()).unwrap();
                })
            })
        };
        queue_locked_rx.recv().unwrap();
        assert!(queue.try_lock().is_none());
        drop(permit);

        let PreStartAbortOutcome::Won(finalization) = abort.join().unwrap() else {
            panic!("actual queue abort must win before the callback boundary")
        };
        assert_eq!(
            finalization.winner,
            crate::audio::TerminalWinner::PreStartAbort
        );
        assert!(owner.try_callback_permit(abort_scope).is_none());
        assert_eq!(queue.lock().queued_frames(1), 0);
        let capacity = owner.capacity(abort_scope).unwrap();
        assert_eq!(capacity.current_frames(), 0);
        assert_eq!(capacity.current_buffers(), 0);
    }

    #[test]
    fn realtime_handoff_admission_replacement_releases_capacity_before_callback() {
        // Characterize the real queue/owner admission boundary before any callback exists.
        // Counting both handoff entries until a later callback processes the replacement
        // would incorrectly reject the third enqueue, which the product treats as an error.
        let (owner, scope, queue) = renderer_harness();
        for timestamp in [0, 0] {
            assert_eq!(
                enqueue_harness(&owner, scope, &queue, mono_buffer(timestamp, 16)),
                EnqueueOutcome::Accepted {
                    queued_frames: 16,
                    queued_buffers: 1,
                }
            );
        }
        assert_eq!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(1_000_000, 16)),
            EnqueueOutcome::Accepted {
                queued_frames: 32,
                queued_buffers: 2,
            }
        );
        assert_eq!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(2_000_000, 1)),
            EnqueueOutcome::Full {
                queued_frames: 32,
                queued_buffers: 2,
            }
        );
    }

    #[test]
    fn realtime_handoff_early_source_read_changes_replacement_and_capacity() {
        // Compare actual device consumption with the proposed reuse of the same
        // destructive read for preparation. No new handoff algorithm is modelled.
        // Preparation must not inherit these irreversible queue side effects.
        for (read_before_replacement, expected_pcm, expected_queued) in [
            (false, vec![20.0, 21.0, 22.0, 23.0], 4),
            (true, vec![1.0, 2.0, 3.0, 4.0, 22.0, 23.0], 7),
        ] {
            let format = AudioFormat {
                sample_rate: 1_000,
                ..test_format_mono()
            };
            let mut queue = PlaybackQueue::new();
            queue.push(AudioBuffer {
                timestamp: 0,
                samples: Arc::from([1.0, 2.0, 3.0, 4.0]),
                format: format.clone(),
            });
            let mut output = Vec::new();
            if read_before_replacement {
                output.extend(queue.next_frame(1, 1_000).unwrap());
                assert_eq!(queue.queued_frames(1), 3);
            }
            queue.push(AudioBuffer {
                timestamp: 2_000,
                samples: Arc::from([20.0, 21.0, 22.0, 23.0]),
                format,
            });
            assert_eq!(queue.queued_frames(1), expected_queued);
            while let Some(frame) = queue.next_frame(1, 1_000) {
                output.extend(frame);
            }
            assert_eq!(output, expected_pcm);
            assert_eq!(queue.queued_frames(1), 0);
        }
    }

    #[test]
    fn realtime_handoff_capacity_remaining_frames_excludes_consumed_current_prefix() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 16)),
            EnqueueOutcome::Accepted { .. }
        ));
        {
            let mut permit = owner.try_callback_permit(scope).unwrap();
            let mut actual = queue.lock();
            for _ in 0..15 {
                assert!(actual.consume_next_frame(1, 48_000, None));
            }
            permit.record_actual_progress(15, None, actual.queued_frames(1), actual.buffer_count());
        }
        for (timestamp, frames) in [(1_000_000, 16), (2_000_000, 15)] {
            assert!(matches!(
                enqueue_harness(&owner, scope, &queue, mono_buffer(timestamp, frames)),
                EnqueueOutcome::Accepted { .. }
            ));
        }
        assert_eq!(owner.capacity(scope).unwrap().current_frames(), 32);
        let actual = queue.lock();
        // The current Arc still owns its consumed prefix. This is a payload
        // length observation, not an allocator/RSS or caller-owned memory metric.
        let held_samples = actual.current.as_ref().unwrap().samples.len()
            + actual.queue.iter().map(|b| b.samples.len()).sum::<usize>();
        assert_eq!(held_samples, 47);
        assert_eq!(actual.queued_frames(1), 32);
    }

    #[test]
    fn clear_and_enqueue_share_queue_owner_linearization() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();

        let clear = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || {
                let mut queue = queue.lock();
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                owner.clear_with_actual(scope, || queue.clear())
            })
        };
        locked_rx.recv().unwrap();
        let enqueue = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || enqueue_harness(&owner, scope, &queue, mono_buffer(20_000, 3)))
        };
        release_tx.send(()).unwrap();
        assert_eq!(clear.join().unwrap(), RendererOperationOutcome::Applied);
        assert!(matches!(
            enqueue.join().unwrap(),
            EnqueueOutcome::Accepted { .. }
        ));

        let queue = queue.lock();
        let capacity = owner.capacity(scope).unwrap();
        assert_eq!(capacity.current_frames(), queue.queued_frames(1));
        assert_eq!(capacity.current_buffers(), queue.buffer_count());
        assert_eq!(
            (capacity.current_frames(), capacity.current_buffers()),
            (3, 1)
        );
    }

    #[test]
    fn clear_after_inflight_callback_clears_queue_and_owner_together() {
        let (owner, scope, queue) = renderer_harness();
        assert!(matches!(
            enqueue_harness(&owner, scope, &queue, mono_buffer(0, 4)),
            EnqueueOutcome::Accepted { .. }
        ));

        let mut permit = owner.try_callback_permit(scope).unwrap();
        let mut queue_guard = queue.try_lock().unwrap();
        assert!(queue_guard.next_frame(1, 48_000).is_some());
        let queued_frames = queue_guard.queued_frames(1);
        let queued_buffers = queue_guard.buffer_count();

        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let clear = {
            let owner = owner.clone();
            let queue = Arc::clone(&queue);
            thread::spawn(move || {
                started_tx.send(()).unwrap();
                let mut queue = queue.lock();
                let outcome = owner.clear_with_actual(scope, || queue.clear());
                done_tx.send(()).unwrap();
                outcome
            })
        };
        started_rx.recv().unwrap();
        assert_eq!(done_rx.try_recv(), Err(mpsc::TryRecvError::Empty));

        permit.record_actual_progress(1, None, queued_frames, queued_buffers);
        drop(queue_guard);
        drop(permit);
        assert_eq!(clear.join().unwrap(), RendererOperationOutcome::Applied);

        let queue = queue.lock();
        let capacity = owner.capacity(scope).unwrap();
        assert_eq!(queue.queued_frames(1), 0);
        assert_eq!(queue.buffer_count(), 0);
        assert_eq!(capacity.current_frames(), 0);
        assert_eq!(capacity.current_buffers(), 0);
    }

    #[test]
    fn test_output_preflight_rejects_zero_channels_without_device_access() {
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 48_000,
            channels: 0,
            bit_depth: 24,
            codec_header: None,
        };
        assert_eq!(
            validate_output_format(&format),
            Err(crate::audio::OpenError::UnsupportedFormat)
        );
    }

    #[test]
    fn test_windows_default_buffer_frames_is_40ms() {
        assert_eq!(windows_default_buffer_frames(44_100), 1_764);
        assert_eq!(windows_default_buffer_frames(48_000), 1_920);
        assert_eq!(windows_default_buffer_frames(192_000), 7_680);
    }

    #[test]
    fn device_delay_validates_without_clamping() {
        assert_eq!(DeviceDelayMs::new(0.0).unwrap().as_micros(), 0);
        assert_eq!(DeviceDelayMs::new(100.25).unwrap().as_micros(), 100_250);
        assert_eq!(
            DeviceDelayMs::new(f64::from(MAX_STATIC_DELAY_MS))
                .unwrap()
                .as_micros(),
            MAX_STATIC_DELAY_MS as u64 * 1_000
        );
        assert_eq!(DeviceDelayMs::new(-0.1), Err(DeviceDelayError::OutOfRange));
        assert_eq!(
            DeviceDelayMs::new(5000.1),
            Err(DeviceDelayError::OutOfRange)
        );
        assert_eq!(
            DeviceDelayMs::new(f64::NAN),
            Err(DeviceDelayError::NonFinite)
        );
        assert_eq!(
            DeviceDelayMs::new(f64::INFINITY),
            Err(DeviceDelayError::NonFinite)
        );
    }

    #[test]
    fn device_delay_value_and_reanchor_are_published_under_one_queue_lock() {
        let queue = Arc::new(Mutex::new(PlaybackQueue::new()));
        queue.lock().initialized = true;
        queue.lock().force_reanchor = false;
        let delay_us = Arc::new(AtomicU64::new(0));
        let held = queue.lock();
        let update = {
            let queue = Arc::clone(&queue);
            let delay_us = Arc::clone(&delay_us);
            thread::spawn(move || {
                set_device_delay_state(&queue, &delay_us, DeviceDelayMs::new(25.0).unwrap())
            })
        };
        thread::yield_now();
        assert_eq!(delay_us.load(Ordering::Relaxed), 0);
        drop(held);
        update.join().unwrap();
        let snapshot = queue.lock();
        assert!(snapshot.force_reanchor);
        assert_eq!(delay_us.load(Ordering::Relaxed), 25_000);
    }

    #[test]
    fn default_renderer_capacity_uses_gate0_hard_limits() {
        let limits = default_renderer_limits(48_000).unwrap();
        assert_eq!(limits.hard_frames(), 96_000);
        assert_eq!(limits.hard_buffers(), 64);
        assert_eq!(limits.max_chunk_frames(), 48_000);

        let high_rate = default_renderer_limits(192_000).unwrap();
        assert_eq!(high_rate.hard_frames(), 96_000);
        assert_eq!(high_rate.hard_buffers(), 64);
        assert_eq!(high_rate.max_chunk_frames(), 96_000);
    }

    #[test]
    fn test_queue_clear_bumps_generation() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 96];
        queue.push(AudioBuffer {
            timestamp: 1234,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        let before = queue.generation;
        queue.clear();
        assert_ne!(queue.generation, before);
        assert!(queue.queue.is_empty());
        assert!(!queue.initialized);
    }

    #[test]
    fn capacity_lifetime_token_follows_queued_buffer_until_clear() {
        struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut queue = PlaybackQueue::new();
        queue.push_with_lifetime(
            AudioBuffer {
                timestamp: 1234,
                samples: Arc::from(vec![f32::EQUILIBRIUM; 96].into_boxed_slice()),
                format: test_format(),
            },
            Some(Arc::new(DropCounter(Arc::clone(&drops)))),
        );
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
        queue.clear();
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn capacity_lifetime_releases_on_last_frame_and_teardown() {
        struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut queue = PlaybackQueue::new();
        queue.push_with_lifetime(
            AudioBuffer {
                timestamp: 0,
                samples: Arc::from(vec![1.0].into_boxed_slice()),
                format: AudioFormat {
                    codec: Codec::Pcm,
                    sample_rate: 48_000,
                    channels: 1,
                    bit_depth: 32,
                    codec_header: None,
                },
            },
            Some(Arc::new(DropCounter(Arc::clone(&drops)))),
        );
        assert!(queue.consume_next_frame(1, 48_000, None));
        assert_eq!(queue.buffer_count(), 0);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);

        let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
        let scope = owner.mint_scope().unwrap();
        let queue = Mutex::new(PlaybackQueue::new());
        {
            let mut queue = queue.lock();
            let outcome = owner.enqueue_with_actual(scope, 1, || {
                queue.push_with_lifetime(
                    mono_buffer(1_000, 1),
                    Some(Arc::new(DropCounter(Arc::clone(&drops)))),
                );
                (queue.queued_frames(1), queue.buffer_count())
            });
            assert!(matches!(outcome, EnqueueOutcome::Accepted { .. }));
        }
        let before = owner.capacity(scope).unwrap();
        assert_eq!(before.current_frames(), 1);
        assert_eq!(before.current_buffers(), 1);
        let _ = teardown_with_queue(&owner, scope, &queue);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(queue.lock().buffer_count(), 0);
        let after = owner.capacity(scope).unwrap();
        assert_eq!(after.current_frames(), 0);
        assert_eq!(after.current_buffers(), 0);
    }

    #[test]
    fn terminal_loser_reconciles_actual_queue_after_fault_or_retained_owner_teardown() {
        struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }

        for mark_fault in [false, true] {
            let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let owner = RendererOwner::new(RendererQueueLimits::new(8, 2, 4).unwrap());
            let scope = owner.mint_scope().unwrap();
            let queue = Mutex::new(PlaybackQueue::new());
            {
                let mut queue = queue.lock();
                assert!(matches!(
                    owner.enqueue_with_actual(scope, 1, || {
                        queue.push_with_lifetime(
                            mono_buffer(1_000, 1),
                            Some(Arc::new(DropCounter(Arc::clone(&drops)))),
                        );
                        (queue.queued_frames(1), queue.buffer_count())
                    }),
                    EnqueueOutcome::Accepted { .. }
                ));
            }
            if mark_fault {
                assert_eq!(
                    owner.fault(scope, RendererFault::CallbackFailed),
                    RendererOperationOutcome::Applied
                );
            }

            let _ = owner.teardown(scope);
            let _ = teardown_with_queue(&owner, scope, &queue);
            let _ = teardown_with_queue(&owner, scope, &queue);

            assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert_eq!(queue.lock().buffer_count(), 0);
            let capacity = owner.capacity(scope).unwrap();
            assert_eq!(capacity.current_frames(), 0);
            assert_eq!(capacity.current_buffers(), 0);
        }
    }

    #[test]
    fn concurrent_terminal_requests_release_actual_queue_once() {
        struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner = Arc::new(RendererOwner::new(
            RendererQueueLimits::new(8, 2, 4).unwrap(),
        ));
        let scope = owner.mint_scope().unwrap();
        let queue = Arc::new(Mutex::new(PlaybackQueue::new()));
        {
            let mut queue = queue.lock();
            assert!(matches!(
                owner.enqueue_with_actual(scope, 1, || {
                    queue.push_with_lifetime(
                        mono_buffer(1_000, 1),
                        Some(Arc::new(DropCounter(Arc::clone(&drops)))),
                    );
                    (queue.queued_frames(1), queue.buffer_count())
                }),
                EnqueueOutcome::Accepted { .. }
            ));
        }
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let retained_owner = Arc::clone(&owner);
        let retained_barrier = Arc::clone(&barrier);
        let retained = std::thread::spawn(move || {
            retained_barrier.wait();
            retained_owner.teardown(scope)
        });
        let player_owner = Arc::clone(&owner);
        let player_queue = Arc::clone(&queue);
        let player_barrier = Arc::clone(&barrier);
        let player = std::thread::spawn(move || {
            player_barrier.wait();
            teardown_with_queue(&player_owner, scope, &player_queue)
        });
        barrier.wait();
        retained.join().unwrap();
        player.join().unwrap();
        let _ = teardown_with_queue(&owner, scope, &queue);

        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(queue.lock().buffer_count(), 0);
        let capacity = owner.capacity(scope).unwrap();
        assert_eq!(capacity.current_frames(), 0);
        assert_eq!(capacity.current_buffers(), 0);
    }

    #[test]
    fn pending_actual_teardown_claim_blocks_scope_rotation_until_stable_ack() {
        struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        struct BlockingDrop {
            started: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
        }
        impl Drop for BlockingDrop {
            fn drop(&mut self) {
                self.started.send(()).unwrap();
                self.release.recv().unwrap();
            }
        }

        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner = Arc::new(RendererOwner::new(
            RendererQueueLimits::new(8, 2, 4).unwrap(),
        ));
        let scope = owner.mint_scope().unwrap();
        let queue = Arc::new(Mutex::new(PlaybackQueue::new()));
        {
            let mut queue = queue.lock();
            assert!(matches!(
                owner.enqueue_with_actual(scope, 1, || {
                    queue.push_with_lifetime(
                        mono_buffer(1_000, 1),
                        Some(Arc::new(DropCounter(Arc::clone(&drops)))),
                    );
                    (queue.queued_frames(1), queue.buffer_count())
                }),
                EnqueueOutcome::Accepted { .. }
            ));
        }
        let (drop_started_tx, drop_started_rx) = mpsc::channel();
        let (release_drop_tx, release_drop_rx) = mpsc::channel();
        assert_eq!(
            owner.attach_test_terminal_resource(
                scope,
                Box::new(BlockingDrop {
                    started: drop_started_tx,
                    release: release_drop_rx,
                }),
            ),
            RendererOperationOutcome::Applied
        );

        let winner_owner = Arc::clone(&owner);
        let winner = std::thread::spawn(move || winner_owner.teardown(scope));
        drop_started_rx.recv().unwrap();
        let loser_owner = Arc::clone(&owner);
        let loser_queue = Arc::clone(&queue);
        let loser =
            std::thread::spawn(move || teardown_with_queue(&loser_owner, scope, &loser_queue));
        while queue.lock().buffer_count() != 0 {
            std::thread::yield_now();
        }

        let mint_owner = Arc::clone(&owner);
        let (minted_tx, minted_rx) = mpsc::channel();
        let mint = std::thread::spawn(move || {
            let next = mint_owner.mint_scope().unwrap();
            minted_tx.send(next).unwrap();
        });
        assert!(minted_rx
            .recv_timeout(std::time::Duration::from_millis(50))
            .is_err());

        release_drop_tx.send(()).unwrap();
        let TerminalOutcome::Won(won) = winner.join().unwrap() else {
            panic!("retained owner must win terminal finalization")
        };
        let TerminalOutcome::Lost(observed) = loser.join().unwrap() else {
            panic!("claimed actual-aware loser must observe the stable final ack")
        };
        assert_eq!(won, observed);
        let next_scope = minted_rx.recv().unwrap();
        mint.join().unwrap();
        assert_ne!(scope, next_scope);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn enqueue_validation_rejects_mismatch_malformed_and_timeline_overflow() {
        let format = test_format();
        let valid = AudioBuffer {
            timestamp: 0,
            samples: Arc::from(vec![0.0; 4].into_boxed_slice()),
            format: format.clone(),
        };
        assert_eq!(validate_enqueue_buffer(&format, &valid), Ok((2, 42)));

        let hard_limit = AudioBuffer {
            timestamp: 0,
            samples: Arc::from(vec![0.0; 96_000 * 2].into_boxed_slice()),
            format: format.clone(),
        };
        assert_eq!(
            validate_enqueue_buffer(&format, &hard_limit),
            Ok((96_000, 2_000_000))
        );

        let mismatch = AudioBuffer {
            format: AudioFormat {
                sample_rate: 44_100,
                ..format.clone()
            },
            ..valid
        };
        assert_eq!(
            validate_enqueue_buffer(&format, &mismatch),
            Err(EnqueueOutcome::FormatMismatch)
        );
        let malformed = AudioBuffer {
            timestamp: 0,
            samples: Arc::from(vec![0.0; 3].into_boxed_slice()),
            format: format.clone(),
        };
        assert_eq!(
            validate_enqueue_buffer(&format, &malformed),
            Err(EnqueueOutcome::InvalidBuffer)
        );
        let overflow = AudioBuffer {
            timestamp: i64::MAX,
            samples: Arc::from(vec![0.0; 2].into_boxed_slice()),
            format,
        };
        assert_eq!(
            validate_enqueue_buffer(&overflow.format, &overflow),
            Err(EnqueueOutcome::InvalidBuffer)
        );
    }

    #[test]
    fn queue_capacity_tracks_pending_current_and_clear() {
        let buffer = |timestamp, samples: &[f32]| AudioBuffer {
            timestamp,
            samples: Arc::from(samples),
            format: AudioFormat {
                sample_rate: 1_000,
                ..test_format_mono()
            },
        };
        let mut queue = PlaybackQueue::new();
        queue.push(buffer(0, &[1.0, 2.0, 3.0, 4.0]));
        queue.push(buffer(4_000, &[5.0, 6.0, 7.0, 8.0]));
        assert_eq!(queue.queued_frames(1), 8);
        for sample in [1.0, 2.0, 3.0] {
            assert_eq!(queue.next_frame(1, 1_000), Some(vec![sample]));
        }
        assert_eq!(queue.queued_frames(1), 5);
        for sample in [4.0, 5.0] {
            assert_eq!(queue.next_frame(1, 1_000), Some(vec![sample]));
        }
        assert_eq!(queue.queued_frames(1), 3);
        queue.clear();
        assert_eq!(queue.queued_frames(1), 0);
        queue.push(buffer(10_000, &[9.0, 10.0]));
        assert_eq!(queue.queued_frames(1), 2);
        for sample in [9.0, 10.0] {
            assert_eq!(queue.next_frame(1, 1_000), Some(vec![sample]));
        }
        assert_eq!(queue.queued_frames(1), 0);
    }

    #[test]
    fn queue_capacity_and_pcm_follow_replacement_and_cursor() {
        // Expected PCM comes from the input ranges, independently of queue accounting.
        let cases: &[(&str, &[(i64, &[f32])], i64, usize, &[f32])] = &[
            (
                "out of order",
                &[(4_000, &[5.0, 6.0, 7.0, 8.0]), (0, &[1.0, 2.0, 3.0, 4.0])],
                0,
                8,
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            ),
            (
                "overlap replacement",
                &[
                    (0, &[1.0, 2.0, 3.0, 4.0]),
                    (2_000, &[20.0, 21.0, 22.0, 23.0]),
                ],
                0,
                4,
                &[20.0, 21.0, 22.0, 23.0],
            ),
            (
                "stale pending",
                &[(0, &[1.0, 2.0]), (4_000, &[5.0, 6.0, 7.0])],
                3_000,
                5,
                &[5.0, 6.0, 7.0],
            ),
            (
                "skip into current",
                &[(0, &[1.0, 2.0, 3.0, 4.0]), (4_000, &[5.0, 6.0])],
                2_000,
                6,
                &[3.0, 4.0, 5.0, 6.0],
            ),
        ];
        for &(name, buffers, cursor_us, before_frames, expected) in cases {
            let mut queue = PlaybackQueue::new();
            for &(timestamp, samples) in buffers {
                queue.push(AudioBuffer {
                    timestamp,
                    samples: Arc::from(samples),
                    format: AudioFormat {
                        sample_rate: 1_000,
                        ..test_format_mono()
                    },
                });
            }
            queue.cursor_us = cursor_us;
            assert_eq!(queue.queued_frames(1), before_frames, "{name}");
            for (index, &sample) in expected.iter().enumerate() {
                assert_eq!(queue.next_frame(1, 1_000), Some(vec![sample]), "{name}");
                assert_eq!(queue.queued_frames(1), expected.len() - index - 1, "{name}");
            }
            assert_eq!(queue.next_frame(1, 1_000), None, "{name}");
            assert_eq!(queue.queued_frames(1), 0, "{name}");
        }
    }

    #[test]
    fn test_queue_drops_stale_buffers() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Use distinct sample values so we can verify which buffer was returned.
        // 4800 stereo frames at 48kHz = 100ms per buffer.
        // With cursor at 150ms, the first buffer (ts=0, ends at 100ms) is stale.
        let stale_samples: Vec<f32> = (0..4800 * 2).map(|_| 111.0).collect();
        let fresh_samples: Vec<f32> = (0..4800 * 2).map(|_| 222.0).collect();

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(stale_samples.into_boxed_slice()),
            format: format.clone(),
        });
        queue.push(AudioBuffer {
            timestamp: 200_000,
            samples: Arc::from(fresh_samples.into_boxed_slice()),
            format,
        });

        queue.cursor_us = 150_000;
        queue.initialized = true;

        // Copy the frame data so we can release the mutable borrow on queue.
        let frame_data: Vec<f32> = queue
            .next_frame(2, 48_000)
            .expect("expected a frame")
            .to_vec();
        assert_eq!(queue.current.as_ref().unwrap().timestamp, 200_000);
        // Verify we got the fresh buffer's data, not the stale one
        assert_eq!(frame_data[0], 222.0);
        assert_eq!(frame_data[1], 222.0);
    }

    #[test]
    fn test_queue_push_sorts_by_timestamp() {
        let mut queue = PlaybackQueue::new();
        let format = test_format_mono();

        // Push out of order: 300, 100, 200
        for ts in [300_000i64, 100_000, 200_000] {
            let samples = vec![ts as f32; 48]; // 1ms of mono
            queue.push(AudioBuffer {
                timestamp: ts,
                samples: Arc::from(samples.into_boxed_slice()),
                format: format.clone(),
            });
        }

        // Reset cursor so stale-buffer-dropping doesn't interfere with
        // the sort-order verification (in real usage, sync reanchor sets
        // cursor before playback begins).
        queue.cursor_us = 0;

        // Drain and verify sorted order
        let _ = queue.next_frame(1, 48_000);
        assert_eq!(queue.current.as_ref().unwrap().timestamp, 100_000);

        // Exhaust the first buffer (48 frames)
        for _ in 1..48 {
            queue.next_frame(1, 48_000);
        }
        // Next frame should come from the second buffer
        let _ = queue.next_frame(1, 48_000);
        assert_eq!(queue.current.as_ref().unwrap().timestamp, 200_000);

        // Exhaust the second buffer
        for _ in 1..48 {
            queue.next_frame(1, 48_000);
        }
        // Next frame should come from the third buffer
        let _ = queue.next_frame(1, 48_000);
        assert_eq!(queue.current.as_ref().unwrap().timestamp, 300_000);
    }

    #[test]
    fn test_queue_cursor_advances_correctly() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // 480 stereo frames = 10ms at 48kHz
        let num_frames = 480;
        let samples = vec![f32::EQUILIBRIUM; num_frames * 2];
        let start_ts = 1_000_000i64; // 1 second
        queue.push(AudioBuffer {
            timestamp: start_ts,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        // Consume all frames
        for _ in 0..num_frames {
            let _ = queue.next_frame(2, 48_000);
        }

        // 480 frames at 48kHz = 10,000us = 10ms
        let expected_end = start_ts + 10_000;
        assert_eq!(
            queue.cursor_us,
            expected_end,
            "cursor should advance by exactly 10ms (10000us), got delta={}",
            queue.cursor_us - start_ts
        );
    }

    #[test]
    fn test_cursor_does_not_advance_during_underrun() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Push one buffer to initialize the cursor
        let samples = vec![f32::EQUILIBRIUM; 480 * 2]; // 10ms stereo
        let start_ts = 1_000_000i64;
        queue.push(AudioBuffer {
            timestamp: start_ts,
            samples: Arc::from(samples.into_boxed_slice()),
            format: format.clone(),
        });

        // Consume all frames
        for _ in 0..480 {
            assert!(queue.next_frame(2, 48_000).is_some());
        }
        let cursor_after_drain = queue.cursor_us;

        // Queue is now empty. Calling next_frame should return None
        // and NOT advance the cursor.
        for _ in 0..1000 {
            assert!(queue.next_frame(2, 48_000).is_none());
        }
        assert_eq!(
            queue.cursor_us,
            cursor_after_drain,
            "cursor must not advance during underrun; advanced by {}us",
            queue.cursor_us - cursor_after_drain
        );

        // Push a new buffer after the underrun. It should NOT be
        // dropped as stale — the cursor hasn't raced ahead.
        let fresh_samples: Vec<f32> = (0..480 * 2).map(|_| 999.0).collect();
        queue.push(AudioBuffer {
            timestamp: cursor_after_drain, // starts right where we left off
            samples: Arc::from(fresh_samples.into_boxed_slice()),
            format,
        });

        let frame = queue
            .next_frame(2, 48_000)
            .expect("buffer should not be dropped as stale");
        assert_eq!(
            frame[0], 999.0,
            "should get the fresh buffer, not stale data"
        );
    }

    #[test]
    fn test_push_initializes_cursor_from_first_buffer() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        assert!(!queue.initialized);
        assert_eq!(queue.cursor_us, 0);

        let samples = vec![f32::EQUILIBRIUM; 96];
        queue.push(AudioBuffer {
            timestamp: 500_000,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        assert!(queue.initialized);
        assert_eq!(queue.cursor_us, 500_000);
        assert_eq!(queue.cursor_remainder, 0);
    }

    #[test]
    fn test_push_does_not_regress_cursor_after_init() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 96];

        // First buffer at 500ms — initializes cursor
        queue.push(AudioBuffer {
            timestamp: 500_000,
            samples: Arc::from(samples.clone().into_boxed_slice()),
            format: format.clone(),
        });
        assert_eq!(queue.cursor_us, 500_000);

        // Consume a frame so cursor advances past init
        let _ = queue.next_frame(2, 48_000);
        let cursor_after_consume = queue.cursor_us;
        assert!(cursor_after_consume > 500_000);

        // Push an earlier buffer — cursor must NOT regress
        queue.push(AudioBuffer {
            timestamp: 200_000,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });
        assert_eq!(
            queue.cursor_us, cursor_after_consume,
            "cursor must not regress after playback has started"
        );
    }

    #[test]
    fn test_first_playable_cursor_skips_stale_audio() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 480 * 2]; // 10ms stereo

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        assert_eq!(queue.first_playable_cursor_at_or_after(5_000), Some(5_000));
        assert_eq!(queue.first_playable_cursor_at_or_after(10_000), None);
    }

    #[test]
    fn test_first_playable_cursor_waits_for_future_audio() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 480 * 2]; // 10ms stereo

        queue.push(AudioBuffer {
            timestamp: 20_000,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        assert_eq!(queue.first_playable_cursor_at_or_after(5_000), Some(20_000));
    }

    #[test]
    fn test_first_playable_cursor_uses_current_buffer() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 480 * 2]; // 10ms stereo

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        // Pull one frame so the buffer moves from `queue` into `current`,
        // exercising the `current` branch of first_playable_cursor_at_or_after.
        let _ = queue.next_frame(2, 48_000);
        assert!(queue.current.is_some());
        assert!(queue.queue.is_empty());

        assert_eq!(queue.first_playable_cursor_at_or_after(5_000), Some(5_000));
        assert_eq!(queue.first_playable_cursor_at_or_after(10_000), None);
    }

    #[test]
    fn test_first_playable_cursor_does_not_rewind_current_buffer() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();
        let samples = vec![f32::EQUILIBRIUM; 480 * 2]; // 10ms stereo

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        for _ in 0..240 {
            let _ = queue.next_frame(2, 48_000);
        }
        assert_eq!(queue.cursor_us, 5_000);

        assert_eq!(queue.first_playable_cursor_at_or_after(1_000), Some(5_000));
        assert_eq!(queue.first_playable_cursor_at_or_after(6_000), Some(6_000));
        assert_eq!(queue.first_playable_cursor_at_or_after(10_000), None);
    }

    #[test]
    fn test_next_frame_skips_into_overlapping_buffer() {
        // Simulates a backward timestamp jump from a server timeline rebase.
        // Buffer A is 50ms (2400 frames stereo at 48kHz). After consuming A
        // the cursor is at 50ms. Buffer B arrives at 25ms — the skip logic
        // should jump 25ms (1200 frames) into B.
        //
        // B is pushed AFTER A is consumed so dedup doesn't apply (A is no
        // longer in the queue).
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        let buf_a: Vec<f32> = (0..2400 * 2).map(|_| 111.0).collect();
        let buf_b: Vec<f32> = (0..2400 * 2)
            .map(|i| {
                // First half (1200 frames) = 222, second half = 333
                if i < 2400 {
                    222.0
                } else {
                    333.0
                }
            })
            .collect();

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(buf_a.into_boxed_slice()),
            format: format.clone(),
        });

        // Consume all of buffer A (2400 frames). Cursor advances to 50000µs.
        for _ in 0..2400 {
            assert!(queue.next_frame(2, 48_000).is_some());
        }
        assert_eq!(queue.cursor_us, 50_000);

        // Push B after A is consumed — no dedup, tests skip logic only.
        // push() no longer regresses cursor_us after init, so cursor stays
        // at 50000 and the skip logic activates naturally.
        queue.push(AudioBuffer {
            timestamp: 25_000,
            samples: Arc::from(buf_b.into_boxed_slice()),
            format,
        });

        // Buffer B starts at 25ms but cursor is at 50ms, so 25ms (1200 frames)
        // should be skipped. First returned frame should be Sample(333).
        let frame = queue
            .next_frame(2, 48_000)
            .expect("should get a frame from buffer B");
        assert_eq!(
            frame[0], 333.0,
            "expected skip into second half of buffer B (past the overlap), \
             got first half — backward-timestamped audio was replayed"
        );
    }

    #[test]
    fn test_next_frame_no_skip_when_buffer_starts_at_or_after_cursor() {
        // Verify that the skip logic doesn't activate for normal (non-overlapping)
        // buffers — only for buffers that start before the cursor.
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // 2400 frames = 50ms per buffer. Adjacent, non-overlapping.
        let samples_a: Vec<f32> = (0..2400 * 2).map(|_| 111.0).collect();
        let samples_b: Vec<f32> = (0..2400 * 2).map(|_| 222.0).collect();

        // Two consecutive, non-overlapping buffers.
        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format: format.clone(),
        });
        queue.push(AudioBuffer {
            timestamp: 50_000, // starts exactly where A ends
            samples: Arc::from(samples_b.into_boxed_slice()),
            format,
        });

        // Consume all of buffer A.
        for _ in 0..2400 {
            assert!(queue.next_frame(2, 48_000).is_some());
        }

        // Buffer B starts at cursor (50000µs) — no skip should occur.
        let frame = queue
            .next_frame(2, 48_000)
            .expect("should get first frame of buffer B");
        assert_eq!(
            frame[0], 222.0,
            "buffer B should play from the start (no skip needed)"
        );
    }

    #[test]
    fn test_push_dedup_replaces_overlapping_buffer() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Buffer A: 10ms at ts=0 (480 stereo frames)
        let samples_a: Vec<f32> = (0..480 * 2).map(|_| 111.0).collect();
        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format: format.clone(),
        });
        assert_eq!(queue.queue.len(), 1);

        // Buffer B: 10ms at ts=5000 (5ms) — overlaps A's range [0, 10000)
        let samples_b: Vec<f32> = (0..480 * 2).map(|_| 222.0).collect();
        queue.push(AudioBuffer {
            timestamp: 5_000,
            samples: Arc::from(samples_b.into_boxed_slice()),
            format,
        });

        // Should replace A, not add a second entry
        assert_eq!(queue.queue.len(), 1);
        assert_eq!(queue.queue[0].samples[0], 222.0);
    }

    #[test]
    fn test_push_dedup_no_false_positive_small_chunks() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Two adjacent 5ms chunks (240 stereo frames each).
        // Chunk A: [0, 5000), Chunk B: [5000, 10000) — no overlap.
        let samples_a: Vec<f32> = (0..240 * 2).map(|_| 111.0).collect();
        let samples_b: Vec<f32> = (0..240 * 2).map(|_| 222.0).collect();

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format: format.clone(),
        });
        queue.push(AudioBuffer {
            timestamp: 5_000,
            samples: Arc::from(samples_b.into_boxed_slice()),
            format,
        });

        // Both should be kept — they're adjacent, not overlapping
        assert_eq!(queue.queue.len(), 2);
        assert_eq!(queue.queue[0].timestamp, 0);
        assert_eq!(queue.queue[1].timestamp, 5_000);
    }

    #[test]
    fn test_push_keeps_chunks_on_44_1k_floor_timestamp_grid() {
        // Regression for the field "continuous popping" report: aiosendspin's
        // 25ms chunks at 44.1kHz are 1102 frames = 24988.66µs, and its
        // floor-based timestamp grid advances 24988µs for a third of chunks
        // while `duration_us` rounds every chunk to 24989µs. Those chunks
        // start 1µs "inside" their predecessor; the phantom overlap must not
        // evict anything (pre-fix it discarded ~34% of all queued audio).
        let mut queue = PlaybackQueue::new();
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 44_100,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        };

        // Mirror the server's residue arithmetic:
        // delta, residue = divmod(residue + frames * 1e6, rate).
        let mut ts = 282_697_405_880_i64; // first chunk ts from the field trace
        let mut residue = 0_i64;
        for _ in 0..12 {
            let samples: Vec<f32> = vec![0.0; 1102 * 2];
            queue.push(AudioBuffer {
                timestamp: ts,
                samples: Arc::from(samples.into_boxed_slice()),
                format: format.clone(),
            });
            residue += 1102 * 1_000_000;
            ts += residue / 44_100;
            residue %= 44_100;
        }

        assert_eq!(
            queue.queue.len(),
            12,
            "sub-frame timestamp jitter must never evict queued audio"
        );
    }

    #[test]
    fn test_push_keeps_floor_grid_chunks_at_all_supported_rates() {
        // The 44.1k regression swept across the whole rate family. 25ms
        // chunks are floor(rate/40) frames; the server grid advances by
        // floor-based (divmod) deltas. The mismatch between that grid and
        // our round-to-nearest duration_us is at most 1µs, which must stay
        // below the one-frame eviction threshold at every rate. (Only 44.1k
        // and 22.05k actually exhibit the mismatch; the rest divide 25ms
        // evenly and are exact.)
        for &rate in &[
            8_000_u32, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000,
            176_400, 192_000,
        ] {
            let mut queue = PlaybackQueue::new();
            let format = AudioFormat {
                codec: Codec::Pcm,
                sample_rate: rate,
                channels: 2,
                bit_depth: 16,
                codec_header: None,
            };
            let frames = (rate / 40) as usize;
            let mut ts = 1_000_000_i64;
            let mut residue = 0_i64;
            for _ in 0..16 {
                queue.push(AudioBuffer {
                    timestamp: ts,
                    samples: Arc::from(vec![0_f32; frames * 2].into_boxed_slice()),
                    format: format.clone(),
                });
                residue += frames as i64 * 1_000_000;
                ts += residue / i64::from(rate);
                residue %= i64::from(rate);
            }
            assert_eq!(
                queue.queue.len(),
                16,
                "rate {rate}: floor-grid timestamp jitter must not evict chunks"
            );
        }
    }

    #[test]
    fn test_push_dedup_still_evicts_one_frame_overlap_at_44_1k() {
        // Counterpart to the floor-grid regression: an overlap of a full
        // frame or more is real duplicate audio and must still dedup.
        let mut queue = PlaybackQueue::new();
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 44_100,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        };

        let samples_a: Vec<f32> = vec![111.0; 1102 * 2];
        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format: format.clone(),
        });
        // Chunk A spans [0, 24989). A chunk rebased 1ms back into it
        // overlaps by ~1ms ≫ one frame (23µs): evict A.
        let samples_b: Vec<f32> = vec![222.0; 1102 * 2];
        queue.push(AudioBuffer {
            timestamp: 23_989,
            samples: Arc::from(samples_b.into_boxed_slice()),
            format,
        });

        assert_eq!(queue.queue.len(), 1);
        assert_eq!(queue.queue[0].timestamp, 23_989);
    }

    #[test]
    fn test_push_dedup_removes_all_overlapping() {
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Buffer A: 10ms at ts=0 — range [0, 10000)
        let samples_a: Vec<f32> = (0..480 * 2).map(|_| 111.0).collect();
        // Buffer B: 10ms at ts=12000 — range [12000, 22000). No overlap with A.
        let samples_b: Vec<f32> = (0..480 * 2).map(|_| 222.0).collect();

        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format: format.clone(),
        });
        queue.push(AudioBuffer {
            timestamp: 12_000,
            samples: Arc::from(samples_b.into_boxed_slice()),
            format: format.clone(),
        });
        assert_eq!(queue.queue.len(), 2);

        // Buffer C: 20ms at ts=9000 — range [9000, 29000).
        // Overlaps both A (9000 < 10000 && 0 < 29000) and B (9000 < 22000 && 12000 < 29000).
        // Both stale buffers should be removed — the server will send fresh
        // data for any gaps. Keeping either would cause duplicate audio.
        let samples_c: Vec<f32> = (0..960 * 2).map(|_| 333.0).collect();
        queue.push(AudioBuffer {
            timestamp: 9_000,
            samples: Arc::from(samples_c.into_boxed_slice()),
            format,
        });

        assert_eq!(queue.queue.len(), 1);
        assert_eq!(queue.queue[0].timestamp, 9_000);
        assert_eq!(queue.queue[0].samples[0], 333.0);
    }

    #[test]
    fn test_push_keeps_adjacent_buffers_inserted_in_reverse_order() {
        // When buffer B is pushed *after* buffer A and they abut at the
        // boundary (B.ts == A.end), the existing dedup check keeps both
        // because `b.timestamp < new_end` is false at the boundary. The
        // symmetric case — pushing the *earlier* buffer second — must also
        // keep both: when we push the earlier buffer A and retain() walks
        // B, we see `B.ts == new_end` (A.end). The dedup has to treat the
        // boundary as *not* overlapping, otherwise we'd evict a buffer that
        // simply abuts — a common pattern when chunks arrive out-of-order.
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Two 5ms adjacent chunks: A at [0, 5000), B at [5000, 10000).
        let samples_a: Vec<f32> = (0..240 * 2).map(|_| 111.0).collect();
        let samples_b: Vec<f32> = (0..240 * 2).map(|_| 222.0).collect();

        // Push the *later* buffer (B) first …
        queue.push(AudioBuffer {
            timestamp: 5_000,
            samples: Arc::from(samples_b.into_boxed_slice()),
            format: format.clone(),
        });
        // … then push the *earlier* buffer (A). A.end == B.ts (boundary case).
        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples_a.into_boxed_slice()),
            format,
        });

        assert_eq!(
            queue.queue.len(),
            2,
            "adjacent buffers pushed in reverse order should both be kept"
        );
        // Should also be sorted: A first, then B.
        assert_eq!(queue.queue[0].timestamp, 0);
        assert_eq!(queue.queue[1].timestamp, 5_000);
    }

    #[test]
    fn test_next_frame_returns_final_frame_when_skip_lands_at_last_frame() {
        // When the cursor skip lands `self.index` at exactly
        // `samples.len() - channels`, there is still one playable frame at
        // the tail of the buffer. The "is this buffer exhausted?" check in
        // the outer match is `self.index + channels > c.samples.len()` —
        // strictly greater — so `index == samples.len() - channels` falls
        // through to the frame-return path. A non-strict comparison here
        // would silently drop the last frame of every buffer whose skip
        // landed on the final-frame boundary.
        //
        // Setup: 48-frame stereo buffer at ts=0, cursor at 980 µs.
        //   skip_us     = 980 - 0                          = 980
        //   skip_frames = 980 * 48_000 / 1_000_000         = 47
        //   self.index  = 47 * 2                           = 94
        //   samples.len = 48 * 2                           = 96
        //   94 + 2 == 96 — keep buffer, return last frame.
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // Distinctive sample values so we can assert *which* frame was returned.
        let samples: Vec<f32> = (0..48 * 2).map(|_| 111.0).collect();

        queue.initialized = true;
        queue.cursor_us = 980;
        queue.push(AudioBuffer {
            timestamp: 0,
            samples: Arc::from(samples.into_boxed_slice()),
            format,
        });

        let frame = queue
            .next_frame(2, 48_000)
            .expect("last frame should be returned, not discarded");
        // Final stereo frame — indices 94 and 95 of the flat sample array.
        assert_eq!(frame, &[111.0, 111.0]);
    }

    #[test]
    fn test_skip_past_entire_buffer_does_not_panic() {
        // When the cursor is far ahead of a buffer, the skip logic can set
        // self.index past the buffer's sample count. next_frame must not
        // panic; it should discard the buffer and return the next one.
        let mut queue = PlaybackQueue::new();
        let format = test_format();

        // 1ms buffer (48 stereo frames) at ts=49000. Duration = 1000µs,
        // so it ends at 50000 which is NOT < cursor (50000), surviving
        // the stale-drop. But the skip logic sees ts=49000 < cursor=50000
        // and tries to skip 1ms (48 frames) — exactly the buffer length.
        let short_samples: Vec<f32> = (0..48 * 2).map(|_| 111.0).collect();
        // Buffer that starts at cursor: 10ms at ts=50000
        let ahead_samples: Vec<f32> = (0..480 * 2).map(|_| 222.0).collect();

        queue.initialized = true;
        queue.cursor_us = 50_000;
        queue.push(AudioBuffer {
            timestamp: 49_000,
            samples: Arc::from(short_samples.into_boxed_slice()),
            format: format.clone(),
        });
        queue.push(AudioBuffer {
            timestamp: 50_000,
            samples: Arc::from(ahead_samples.into_boxed_slice()),
            format,
        });

        // The skip tries to skip 1ms (48 frames) into a 48-frame buffer —
        // index lands at the end. Must not panic; should discard the short
        // buffer and return from the next one (ts=50000).
        let frame = queue
            .next_frame(2, 48_000)
            .expect("should return a frame from the next buffer, not panic");
        assert_eq!(frame[0], 222.0, "expected frame from the ahead buffer");
    }
}

#[cfg(test)]
mod callback_tests;
#[cfg(test)]
mod output_config_tests;

#[cfg(any(test, feature = "test-support"))]
#[path = "synced_player/test_support/software_output.rs"]
mod software_output;

// Temporary protocol experiment; not wired into the production player.
#[cfg(test)]
#[path = "synced_player/handoff_probe.rs"]
mod handoff_probe;

/// Device-free verification support; never enabled by production defaults.
#[cfg(feature = "test-support")]
pub mod test_support;
