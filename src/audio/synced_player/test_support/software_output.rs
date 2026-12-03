use cpal::{
    platform::{CustomDevice, HostId},
    traits::{DeviceTrait, StreamTrait},
    BufferSize, Data, Device, DeviceDescription, DeviceDescriptionBuilder, DeviceId, Error,
    ErrorKind, FrameCount, InputCallbackInfo, OutputCallbackInfo, OutputStreamTimestamp,
    SampleFormat, StreamConfig, StreamInstant, SupportedBufferSize, SupportedStreamConfig,
    SupportedStreamConfigRange,
};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Identity assigned when CPAL opens a software output stream.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SoftwareOutputStreamId(u64);

/// Counts captured at the underlying CPAL open, play, and drop calls.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SoftwareOutputLifecycle {
    pub opens: usize,
    pub starts: usize,
    pub drops: usize,
    /// Streams still open, including those that have yet to start.
    pub active_streams: Vec<SoftwareOutputStreamId>,
}

/// The PCM and estimated presentation time for one software callback.
#[derive(Debug)]
pub struct SoftwareOutputBlock {
    pub playback_at: Instant,
    pub samples: Vec<f32>,
}

/// An f32 output device that uses CPAL's real stream ownership and callback API.
/// Clones refer to the same device and can drive any of its open streams.
#[derive(Clone)]
pub struct SoftwareOutputDevice {
    shared: Arc<DeviceState>,
}

impl SoftwareOutputDevice {
    /// Advertise one output configuration. The sample format must be f32.
    pub fn new(config: SupportedStreamConfig) -> Self {
        assert_eq!(config.sample_format(), SampleFormat::F32);
        assert!(config.channels() > 0 && config.sample_rate() > 0);
        Self {
            shared: Arc::new(DeviceState {
                id: DeviceId::new(
                    HostId::Custom,
                    format!(
                        "software-output-{}",
                        NEXT_ID.fetch_add(1, Ordering::Relaxed)
                    ),
                ),
                config,
                origin: Instant::now(),
                streams: Mutex::default(),
            }),
        }
    }

    pub fn device(&self) -> Device {
        CustomDevice::from_device(DeviceBackend(Arc::clone(&self.shared))).into()
    }

    pub fn lifecycle(&self) -> SoftwareOutputLifecycle {
        let streams = self.shared.streams.lock();
        SoftwareOutputLifecycle {
            opens: streams.opens,
            starts: streams.starts,
            drops: streams.drops,
            active_streams: streams.open.keys().copied().collect(),
        }
    }

    /// Run the CPAL callback once and collect its interleaved output.
    /// The first frame's estimated presentation time uses the supplied latency.
    /// A paused, unopened, or dropped stream returns `None`.
    pub fn render(
        &self,
        stream: SoftwareOutputStreamId,
        frames: usize,
        latency: Duration,
    ) -> Option<SoftwareOutputBlock> {
        self.render_with_playback_time(stream, frames, |captured_at| captured_at + latency)
    }

    /// Run the callback with a target presentation time shared by software devices.
    /// If the caller misses the target, the reported time follows actual callback time.
    pub fn render_for_presentation_at(
        &self,
        stream: SoftwareOutputStreamId,
        frames: usize,
        playback_at: Instant,
    ) -> Option<SoftwareOutputBlock> {
        self.render_with_playback_time(stream, frames, |captured_at| playback_at.max(captured_at))
    }

    fn render_with_playback_time(
        &self,
        stream: SoftwareOutputStreamId,
        frames: usize,
        playback_time: impl FnOnce(Instant) -> Instant,
    ) -> Option<SoftwareOutputBlock> {
        assert!(frames > 0);
        let stream = self.shared.streams.lock().open.get(&stream)?.upgrade()?;
        let mut stream = stream.lock();
        if !stream.playing {
            return None;
        }
        let callback = stream.callback.as_mut()?;
        let mut samples = vec![0.0_f32; frames * usize::from(self.shared.config.channels())];
        // SAFETY: The buffer contains initialized f32 samples and outlives the callback.
        let mut data = unsafe {
            Data::from_parts(
                samples.as_mut_ptr().cast(),
                samples.len(),
                SampleFormat::F32,
            )
        };
        let captured_at = Instant::now();
        let playback_at = playback_time(captured_at);
        callback(
            &mut data,
            &OutputCallbackInfo::new(OutputStreamTimestamp {
                callback: self.shared.stream_instant(captured_at),
                playback: self.shared.stream_instant(playback_at),
            }),
        );
        Some(SoftwareOutputBlock {
            playback_at,
            samples,
        })
    }
}

struct DeviceState {
    id: DeviceId,
    config: SupportedStreamConfig,
    origin: Instant,
    streams: Mutex<Streams>,
}

impl DeviceState {
    fn stream_instant(&self, now: Instant) -> StreamInstant {
        let elapsed = now.duration_since(self.origin);
        StreamInstant::new(elapsed.as_secs(), elapsed.subsec_nanos())
    }
}

#[derive(Default)]
struct Streams {
    opens: usize,
    starts: usize,
    drops: usize,
    open: BTreeMap<SoftwareOutputStreamId, Weak<Mutex<StreamState>>>,
}

type OutputCallback = Box<dyn FnMut(&mut Data, &OutputCallbackInfo) + Send>;

struct StreamState {
    playing: bool,
    callback: Option<OutputCallback>,
}

#[derive(Clone)]
struct DeviceBackend(Arc<DeviceState>);

impl PartialEq for DeviceBackend {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}

impl Eq for DeviceBackend {}

impl Hash for DeviceBackend {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.id.hash(state);
    }
}

impl fmt::Debug for DeviceBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0.id, f)
    }
}

impl fmt::Display for DeviceBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.id, f)
    }
}

impl DeviceTrait for DeviceBackend {
    type SupportedInputConfigs = std::iter::Empty<SupportedStreamConfigRange>;
    type SupportedOutputConfigs = std::iter::Once<SupportedStreamConfigRange>;
    type Stream = SoftwareStream;

    fn description(&self) -> Result<DeviceDescription, Error> {
        Ok(DeviceDescriptionBuilder::new(self.0.id.id()).build())
    }

    fn id(&self) -> Result<DeviceId, Error> {
        Ok(self.0.id.clone())
    }

    fn supported_input_configs(&self) -> Result<Self::SupportedInputConfigs, Error> {
        Ok(std::iter::empty())
    }

    fn supported_output_configs(&self) -> Result<Self::SupportedOutputConfigs, Error> {
        let config = self.0.config;
        Ok(std::iter::once(SupportedStreamConfigRange::new(
            config.channels(),
            config.sample_rate(),
            config.sample_rate(),
            *config.buffer_size(),
            config.sample_format(),
        )))
    }

    fn default_input_config(&self) -> Result<SupportedStreamConfig, Error> {
        Err(Error::new(ErrorKind::UnsupportedOperation))
    }

    fn default_output_config(&self) -> Result<SupportedStreamConfig, Error> {
        Ok(self.0.config)
    }

    fn build_input_stream_raw<D, E>(
        &self,
        _: StreamConfig,
        _: SampleFormat,
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> Result<Self::Stream, Error>
    where
        D: FnMut(&Data, &InputCallbackInfo) + Send + 'static,
        E: FnMut(Error) + Send + 'static,
    {
        Err(Error::new(ErrorKind::UnsupportedOperation))
    }

    fn build_output_stream_raw<D, E>(
        &self,
        config: StreamConfig,
        sample_format: SampleFormat,
        data_callback: D,
        _: E,
        _: Option<Duration>,
    ) -> Result<Self::Stream, Error>
    where
        D: FnMut(&mut Data, &OutputCallbackInfo) + Send + 'static,
        E: FnMut(Error) + Send + 'static,
    {
        let supported = self.0.config;
        if config.channels != supported.channels()
            || config.sample_rate != supported.sample_rate()
            || sample_format != supported.sample_format()
        {
            return Err(Error::new(ErrorKind::UnsupportedConfig));
        }
        let (min, max) = match *supported.buffer_size() {
            SupportedBufferSize::Range { min, max } => (min.max(1), max),
            SupportedBufferSize::Unknown => (1, FrameCount::MAX),
        };
        if min > max {
            return Err(Error::new(ErrorKind::UnsupportedConfig));
        }
        let frames = match config.buffer_size {
            BufferSize::Default => (config.sample_rate / 100).clamp(min, max),
            BufferSize::Fixed(frames) if (min..=max).contains(&frames) => frames,
            BufferSize::Fixed(_) => return Err(Error::new(ErrorKind::UnsupportedConfig)),
        };
        let id = SoftwareOutputStreamId(NEXT_ID.fetch_add(1, Ordering::Relaxed));
        let state = Arc::new(Mutex::new(StreamState {
            playing: false,
            callback: Some(Box::new(data_callback)),
        }));
        let mut streams = self.0.streams.lock();
        streams.open.insert(id, Arc::downgrade(&state));
        streams.opens += 1;
        Ok(SoftwareStream {
            id,
            device: Arc::clone(&self.0),
            frames,
            state,
        })
    }
}

struct SoftwareStream {
    id: SoftwareOutputStreamId,
    device: Arc<DeviceState>,
    frames: FrameCount,
    state: Arc<Mutex<StreamState>>,
}

impl StreamTrait for SoftwareStream {
    fn play(&self) -> Result<(), Error> {
        let mut state = self.state.lock();
        self.device.streams.lock().starts += 1;
        state.playing = true;
        Ok(())
    }

    fn pause(&self) -> Result<(), Error> {
        self.state.lock().playing = false;
        Ok(())
    }

    fn now(&self) -> StreamInstant {
        self.device.stream_instant(Instant::now())
    }

    fn buffer_size(&self) -> Result<FrameCount, Error> {
        Ok(self.frames)
    }
}

impl Drop for SoftwareStream {
    fn drop(&mut self) {
        // A callback in flight finishes before the stream is reported dropped.
        let callback = self.state.lock().callback.take();
        drop(callback);
        let mut streams = self.device.streams.lock();
        streams.open.remove(&self.id);
        streams.drops += 1;
    }
}
