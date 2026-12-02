// ABOUTME: Opus decoder implementation
// ABOUTME: Stateful pure-Rust packet decoding through opus-rs

use crate::audio::decode::Decoder;
use crate::error::Error;
use opus_rs::multistream::{ChannelMappingTable, MultistreamDecoder};
use parking_lot::Mutex;
use std::sync::Arc;

/// Stateful Opus decoder for raw Sendspin Opus packets.
///
/// Sendspin carries one complete Opus packet per binary audio chunk. The
/// decoder is kept behind a mutex because the public [`Decoder`] trait is
/// shared by the player's message and audio handling paths while Opus itself
/// requires mutable state between packets.
pub struct OpusDecoder {
    decoder: Mutex<OpusStream>,
    channels: usize,
    sample_rate: u32,
}

enum OpusStream {
    Single(opus_rs::OpusDecoder),
    Multistream(MultistreamDecoder),
}

impl OpusDecoder {
    /// Create an Opus decoder for the stream's sample rate and channel count.
    pub fn new(sample_rate: u32, channels: u8) -> Result<Self, Error> {
        let channels = usize::from(channels);
        Self::validate_rate(sample_rate)?;
        if !matches!(channels, 1 | 2) {
            return Err(Error::Protocol(format!(
                "Unsupported Opus channel count: {channels}"
            )));
        }

        let decoder = opus_rs::OpusDecoder::new(sample_rate as i32, channels).map_err(|error| {
            Error::Protocol(format!("Opus decoder initialization failed: {error}"))
        })?;

        Ok(Self {
            decoder: Mutex::new(OpusStream::Single(decoder)),
            channels,
            sample_rate,
        })
    }

    /// Open a multistream whose exact output mapping is supplied with the stream.
    /// `mapping` orders the decoded channels, with paired streams first in the
    /// coded index space defined by Opus.
    pub fn with_channel_mapping(
        sample_rate: u32,
        stream_count: u8,
        coupled_count: u8,
        mapping: &[u8],
    ) -> Result<Self, Error> {
        Self::validate_rate(sample_rate)?;
        let channels = u8::try_from(mapping.len())
            .map_err(|_| Error::Protocol("Too many Opus channels".into()))?;
        let table = ChannelMappingTable {
            channels,
            stream_count,
            coupled_count,
            mapping: mapping.to_vec(),
        };
        let decoder = MultistreamDecoder::new(sample_rate as i32, table).map_err(|error| {
            Error::Protocol(format!("Opus multistream initialization failed: {error}"))
        })?;
        Ok(Self {
            decoder: Mutex::new(OpusStream::Multistream(decoder)),
            channels: usize::from(channels),
            sample_rate,
        })
    }

    fn validate_rate(sample_rate: u32) -> Result<(), Error> {
        if matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) {
            Ok(())
        } else {
            Err(Error::Protocol(format!(
                "Unsupported Opus sample rate: {sample_rate}"
            )))
        }
    }

    fn frame_size_from_toc(&self, toc: u8) -> Result<usize, Error> {
        let config = usize::from(toc >> 3);
        let frame_size = match config {
            0..=11 => [
                self.sample_rate / 100,
                self.sample_rate / 50,
                self.sample_rate / 25,
                self.sample_rate * 3 / 50,
            ][config & 3],
            12..=15 => [self.sample_rate / 100, self.sample_rate / 50][config & 1],
            16..=31 => [
                self.sample_rate / 400,
                self.sample_rate / 200,
                self.sample_rate / 100,
                self.sample_rate / 50,
            ][config & 3],
            _ => unreachable!(),
        };
        if frame_size == 0 {
            Err(Error::Protocol("Invalid Opus frame size".to_string()))
        } else {
            Ok(frame_size as usize)
        }
    }
}

impl Decoder for OpusDecoder {
    fn decode(&self, data: &[u8]) -> Result<Arc<[i32]>, Error> {
        if data.is_empty() {
            return Err(Error::Protocol("Empty Opus packet".to_string()));
        }

        let frame_size = self.frame_size_from_toc(data[0])?;
        let frame_count = match data[0] & 0x03 {
            0 => 1,
            1 | 2 => 2,
            3 => usize::from(
                data.get(1).ok_or_else(|| {
                    Error::Protocol("Opus code-3 packet is missing its frame count".to_string())
                })? & 0x3f,
            ),
            _ => unreachable!(),
        };
        if frame_count == 0 || frame_count > 48 {
            return Err(Error::Protocol(format!(
                "Invalid Opus frame count: {frame_count}"
            )));
        }
        let mut output = vec![0.0f32; frame_size * self.channels * frame_count];
        let mut decoder = self.decoder.lock();
        let expected = frame_size * frame_count;
        let samples_per_channel = match &mut *decoder {
            OpusStream::Single(decoder) => decoder.decode(data, expected, &mut output),
            OpusStream::Multistream(decoder) => decoder.decode(data, expected, &mut output),
        }
        .map_err(|error| Error::Protocol(format!("Opus decode error: {error}")))?;
        output.truncate(samples_per_channel * self.channels);

        let samples = output
            .into_iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * i32::MAX as f32).round() as i32)
            .collect::<Vec<_>>();
        Ok(Arc::from(samples.into_boxed_slice()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_opus_rs_packet() {
        let mut encoder =
            opus_rs::OpusEncoder::new(48_000, 2, opus_rs::Application::Audio).unwrap();
        encoder.bitrate_bps = 96_000;
        let input = vec![0.0f32; 960 * 2];
        let mut packet = vec![0u8; 1275];
        let length = encoder.encode(&input, 960, &mut packet).unwrap();

        let decoder = OpusDecoder::new(48_000, 2).unwrap();
        let decoded = decoder.decode(&packet[..length]).unwrap();
        assert_eq!(decoded.len(), 960 * 2);
    }

    #[test]
    fn rejects_invalid_stream_parameters() {
        assert!(OpusDecoder::new(44_100, 2).is_err());
        assert!(OpusDecoder::new(48_000, 6).is_err());
    }

    #[test]
    fn decodes_51_and_71_with_the_stream_mapping() {
        use opus_rs::multistream_encoder::MultistreamEncoder;

        for channels in [6, 8] {
            let mut encoder = MultistreamEncoder::new_surround(
                48_000,
                channels,
                1,
                opus_rs::Application::RestrictedLowDelay,
            )
            .unwrap();
            let decoder = OpusDecoder::with_channel_mapping(
                48_000,
                encoder.streams() as u8,
                encoder.coupled_streams() as u8,
                encoder.mapping(),
            )
            .unwrap();
            let mut samples = vec![0.0; 960 * channels];
            for (frame, sample) in samples.chunks_exact_mut(channels).enumerate() {
                sample[1] = (frame as f32 * 0.1).sin() * 0.5;
            }
            let mut packet = vec![0; 10_000];
            let length = encoder.encode(&samples, 960, &mut packet).unwrap();
            let decoded = decoder.decode(&packet[..length]).unwrap();
            assert_eq!(decoded.len(), 960 * channels);
            let peaks = |channel: usize| {
                decoded
                    .chunks_exact(channels)
                    .map(|frame| frame[channel])
                    .max()
                    .unwrap()
            };
            assert!(peaks(1) > i32::MAX / 8);
            assert!((0..channels)
                .filter(|channel| *channel != 1)
                .all(|channel| peaks(channel) < peaks(1) / 8));
        }
    }
}
