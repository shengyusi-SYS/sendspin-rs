//! Optional device-format conversion before synchronized queue admission.

use super::SourceFrameTime;
use crate::{audio::AudioBuffer, error::Error};

/// Device PCM produced by one step of a streaming adapter.
pub struct AdaptedPcm {
    /// PCM on the device's frame grid, timestamped on the original media clock.
    pub buffer: AudioBuffer,
    /// The oldest known origin of the first frame.
    pub source_time: SourceFrameTime,
    /// Effective media endpoint when the last device frame straddles it.
    pub media_end_us: Option<i64>,
}

/// Converts source PCM to a selected device format outside the audio callback.
/// An adapter belongs to one player and may retain bounded filter history.
pub trait PcmFormatAdapter: Send {
    /// Upper bound on device frames returned by the next call. Zero input
    /// frames requests the bound for finishing the buffered interval.
    fn output_frame_bound(&self, input_frames: usize) -> usize;

    /// Accept one input block, returning `None` while more input is needed.
    fn push(
        &mut self,
        buffer: AudioBuffer,
        source_time: SourceFrameTime,
    ) -> Result<Option<AdaptedPcm>, Error>;

    /// Return the last valid device frames after an explicit end of input.
    fn finish(&mut self) -> Result<Option<AdaptedPcm>, Error>;

    /// Discard all buffered samples and filter history.
    fn clear(&mut self);
}

#[derive(Clone, Copy)]
pub(super) struct PcmTiming {
    pub source_time: SourceFrameTime,
    pub media_end_us: Option<i64>,
}

impl From<SourceFrameTime> for PcmTiming {
    fn from(source_time: SourceFrameTime) -> Self {
        Self {
            source_time,
            media_end_us: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{synced_player::PlaybackQueue, AudioFormat, Codec};
    use std::sync::Arc;

    #[test]
    fn effective_end_stays_on_media_clock_until_the_last_device_frame_is_disposed() {
        let format = AudioFormat {
            codec: Codec::Pcm,
            sample_rate: 32_000,
            channels: 1,
            bit_depth: 32,
            codec_header: None,
        };
        let mut queue = PlaybackQueue::new();
        queue.push_with_timing(
            AudioBuffer {
                timestamp: 1_000_000,
                samples: Arc::from([10.0, 11.0, 12.0, 13.0]),
                format,
            },
            None,
            PcmTiming {
                source_time: SourceFrameTime::Unknown,
                // Five 48 kHz source frames round up to four device frames.
                media_end_us: Some(1_000_104),
            },
        );
        for _ in 0..3 {
            assert!(queue.consume_next_frame(1, 32_000, None));
        }
        assert_eq!(queue.media_end_us, Some(1_000_093));
        assert!(queue.consume_next_frame(1, 32_000, None));
        assert_eq!(queue.media_end_us, Some(1_000_104));
        assert_eq!(queue.cursor_us, 1_000_125);
    }
}
