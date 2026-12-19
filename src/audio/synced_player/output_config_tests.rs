use super::{runtime::PREPARED_WINDOW_CAPACITY, SyncedPlayer, SyncedPlayerConfig};
use crate::audio::{AudioFormat, Codec};
use crate::sync::ClockSync;
use crate::DefaultClock;
use cpal::{
    platform::{CustomDevice, HostId},
    traits::{DeviceTrait, StreamTrait},
    BufferSize, Data, Device, DeviceDescription, DeviceDescriptionBuilder, DeviceId, Error,
    ErrorKind, FrameCount, InputCallbackInfo, OutputCallbackInfo, SampleFormat, StreamConfig,
    StreamInstant, SupportedBufferSize, SupportedStreamConfig, SupportedStreamConfigRange,
};
use parking_lot::Mutex;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Default)]
struct DeviceCalls {
    defaults: usize,
    ranges: usize,
    streams: Vec<(StreamConfig, SampleFormat, Option<usize>)>,
}

#[derive(Clone, Debug)]
struct CountingOutputDevice {
    preferred: SupportedStreamConfig,
    ranges: Vec<SupportedStreamConfigRange>,
    calls: Arc<Mutex<DeviceCalls>>,
}

impl CountingOutputDevice {
    fn new(preferred: SupportedStreamConfig, ranges: Vec<SupportedStreamConfigRange>) -> Self {
        Self {
            preferred,
            ranges,
            calls: Arc::default(),
        }
    }

    fn as_device(&self) -> Device {
        CustomDevice::from_device(self.clone()).into()
    }
}

impl PartialEq for CountingOutputDevice {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.calls, &other.calls)
    }
}

impl Eq for CountingOutputDevice {}

impl Hash for CountingOutputDevice {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.calls).hash(state);
    }
}

impl fmt::Display for CountingOutputDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("counted output")
    }
}

impl DeviceTrait for CountingOutputDevice {
    type SupportedInputConfigs = std::iter::Empty<SupportedStreamConfigRange>;
    type SupportedOutputConfigs = std::vec::IntoIter<SupportedStreamConfigRange>;
    type Stream = TestStream;

    fn description(&self) -> Result<DeviceDescription, Error> {
        Ok(DeviceDescriptionBuilder::new("counted output").build())
    }

    fn id(&self) -> Result<DeviceId, Error> {
        Ok(DeviceId::new(HostId::Custom, "counted-output"))
    }

    fn supported_input_configs(&self) -> Result<Self::SupportedInputConfigs, Error> {
        Ok(std::iter::empty())
    }

    fn supported_output_configs(&self) -> Result<Self::SupportedOutputConfigs, Error> {
        self.calls.lock().ranges += 1;
        Ok(self.ranges.clone().into_iter())
    }

    fn default_input_config(&self) -> Result<SupportedStreamConfig, Error> {
        Err(Error::new(ErrorKind::UnsupportedOperation))
    }

    fn default_output_config(&self) -> Result<SupportedStreamConfig, Error> {
        self.calls.lock().defaults += 1;
        Ok(self.preferred)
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
        _: D,
        _: E,
        _: Option<Duration>,
    ) -> Result<Self::Stream, Error>
    where
        D: FnMut(&mut Data, &OutputCallbackInfo) + Send + 'static,
        E: FnMut(Error) + Send + 'static,
    {
        self.calls
            .lock()
            .streams
            .push((config, sample_format, PREPARED_WINDOW_CAPACITY.take()));
        Ok(TestStream)
    }
}

struct TestStream;

impl StreamTrait for TestStream {
    fn play(&self) -> Result<(), Error> {
        Ok(())
    }

    fn pause(&self) -> Result<(), Error> {
        Ok(())
    }

    fn now(&self) -> StreamInstant {
        StreamInstant::from_nanos(0)
    }

    fn buffer_size(&self) -> Result<FrameCount, Error> {
        Err(Error::new(ErrorKind::UnsupportedOperation))
    }
}

fn audio_format(channels: u8) -> AudioFormat {
    AudioFormat {
        codec: Codec::Pcm,
        sample_rate: 44_100,
        channels,
        bit_depth: 24,
        codec_header: None,
    }
}

fn clock_sync() -> Arc<Mutex<ClockSync>> {
    Arc::new(Mutex::new(ClockSync::new(Arc::new(DefaultClock::new()))))
}

#[test]
fn output_callback_capacity_matches_actual_stream_and_unknown_bound() {
    use SampleFormat::{F32, I16};
    use SupportedBufferSize::{Range, Unknown};

    let range = SupportedStreamConfigRange::new;
    let known = Range { min: 32, max: 2048 };
    let stereo_ranges = vec![
        range(6, 44_100, 48_000, Unknown, F32),
        range(2, 48_000, 96_000, Unknown, F32),
        range(2, 44_100, 48_000, known, F32),
    ];
    // At 44.1 kHz each delivery window covers 882 frames. Four callback
    // periods plus the two handoff windows give 12 and 21 credits for maxima
    // of 2048 and 4096 frames. The unknown bound uses the 96,000-frame source
    // horizon, which requires 111 credits including the handoff windows.
    let cases = [
        (
            audio_format(2),
            SupportedStreamConfig::new(2, 44_100, known, I16),
            vec![range(2, 44_100, 44_100, known, I16)],
            0,
            I16,
            None,
            12,
        ),
        (
            audio_format(1),
            SupportedStreamConfig::new(2, 44_100, known, F32),
            [
                stereo_ranges.clone(),
                vec![
                    range(2, 44_100, 48_000, Unknown, I16),
                    range(2, 44_100, 44_100, Range { min: 64, max: 4096 }, F32),
                ],
            ]
            .concat(),
            1,
            F32,
            Some(512),
            21,
        ),
        (
            audio_format(2),
            SupportedStreamConfig::new(2, 44_100, Unknown, F32),
            [stereo_ranges, vec![range(2, 44_100, 44_100, Unknown, F32)]].concat(),
            1,
            F32,
            Some(512),
            111,
        ),
    ];

    for (source, preferred, ranges, expected_queries, sample_format, fixed, windows) in cases {
        let fixture = CountingOutputDevice::new(preferred, ranges);
        let device = fixture.as_device();
        let mut config = SyncedPlayerConfig::new(device.clone());
        config.buffer_size = fixed;
        let selected = config
            .negotiate_device_format(&source, device.default_output_config().unwrap())
            .unwrap();
        let buffer_size = match fixed {
            Some(frames) => BufferSize::Fixed(frames),
            None if cfg!(windows) => BufferSize::Fixed(1764),
            None => BufferSize::Default,
        };
        let player = SyncedPlayer::new(
            source.clone(),
            clock_sync(),
            config.with_negotiated_output(selected, None),
        )
        .unwrap();
        assert_eq!(player.format(), &source);

        let calls = fixture.calls.lock();
        assert_eq!(calls.defaults, 1);
        assert_eq!(calls.ranges, expected_queries);
        assert_eq!(
            calls.streams.as_slice(),
            &[(
                StreamConfig {
                    channels: 2,
                    sample_rate: 44_100,
                    buffer_size,
                },
                sample_format,
                Some(windows),
            )]
        );
    }
}

#[test]
fn output_callback_capacity_matches_actual_stream_and_unknown_bound_for_existing_openers() {
    let buffer = SupportedBufferSize::Range { min: 32, max: 2048 };
    let preferred = SupportedStreamConfig::new(2, 48_000, buffer, SampleFormat::F32);
    let selected = SupportedStreamConfig::new(2, 44_100, buffer, SampleFormat::F32);
    let range = SupportedStreamConfigRange::new(2, 44_100, 48_000, buffer, SampleFormat::F32);

    for explicit in [false, true] {
        let fixture = CountingOutputDevice::new(preferred, vec![range]);
        let mut config = SyncedPlayerConfig::new(fixture.as_device());
        config.buffer_size = Some(512);
        if explicit {
            config = config.with_device_format(selected, None);
        }
        let _player = SyncedPlayer::new(audio_format(2), clock_sync(), config).unwrap();

        let calls = fixture.calls.lock();
        assert_eq!(calls.defaults, usize::from(!explicit));
        assert_eq!(calls.ranges, 1);
        assert_eq!(
            calls.streams.as_slice(),
            &[(
                StreamConfig {
                    channels: 2,
                    sample_rate: 44_100,
                    buffer_size: BufferSize::Fixed(512),
                },
                SampleFormat::F32,
                Some(12),
            )]
        );
    }
}

#[test]
fn high_precision_output_preserves_route_and_capacity_in_one_probe() {
    use SampleFormat::{F32, I16, I24, I32};
    use SupportedBufferSize::Range;
    let range = SupportedStreamConfigRange::new;
    let original = Range { min: 64, max: 512 };
    let wider = Range { min: 64, max: 2048 };
    for (default, upgrades, expected, probes) in [
        (I16, vec![I32, I24, F32], F32, 1),
        (I16, vec![I32, I24], I24, 1),
        (I16, vec![I32], I32, 1),
        (I16, vec![], I16, 1),
        (I24, vec![F32], I24, 0),
    ] {
        let preferred = SupportedStreamConfig::new(2, 44_100, original, default);
        let mut ranges = vec![
            range(2, 48_000, 96_000, wider, F32),
            range(6, 44_100, 48_000, wider, F32),
        ];
        ranges.extend(
            upgrades
                .into_iter()
                .map(|f| range(2, 44_100, 48_000, wider, f)),
        );
        let fixture = CountingOutputDevice::new(preferred, ranges);
        let (choice, fallback) = SyncedPlayerConfig::new(fixture.as_device())
            .negotiate_high_precision_output(&audio_format(2), preferred)
            .unwrap();
        assert_eq!(fixture.calls.lock().ranges, probes);
        assert_eq!(choice.config().sample_format(), expected);
        assert_eq!(choice.config().sample_rate(), 44_100);
        assert_eq!(choice.config().channels(), 2);
        if default == expected {
            assert!(fallback.is_none());
        } else {
            assert_eq!(choice.callback_capacity(BufferSize::Default), Some(2048));
            let fallback = fallback.unwrap();
            assert_eq!(*fallback.config(), preferred);
            assert_eq!(fallback.callback_capacity(BufferSize::Default), Some(512));
        }
    }
}

#[test]
fn occupied_renderer_is_not_a_device_format_failure() {
    let preferred = SupportedStreamConfig::new(
        2,
        44_100,
        SupportedBufferSize::Range { min: 64, max: 512 },
        SampleFormat::F32,
    );
    let fixture = CountingOutputDevice::new(preferred, vec![]);
    let owner = super::RendererOwner::new(super::default_renderer_limits(44_100).unwrap());
    let scope = owner.mint_scope().unwrap();
    let open = || {
        SyncedPlayer::new_with_renderer(
            audio_format(2),
            clock_sync(),
            SyncedPlayerConfig::new(fixture.as_device()),
            owner.clone(),
            scope,
        )
    };
    let _player = open().unwrap();
    assert!(matches!(open(), Err(super::OpenError::LeaseUnavailable)));
}
