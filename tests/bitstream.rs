use jpeg_encoder::{Encoder, EncodingError, ImageBuffer, JfifWrite, JpegColorType, SamplingFactor};
use sha2::{Digest, Sha256};

struct Stripes;

impl ImageBuffer for Stripes {
    fn width(&self) -> u16 {
        49
    }

    fn height(&self) -> u16 {
        17
    }

    fn get_jpeg_color_type(&self) -> JpegColorType {
        JpegColorType::Luma
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        buffers[0].extend((0..self.width()).map(|x| match x / 8 {
            0 | 4 => 255,
            1 => 128,
            2 => 0,
            3 => (x + y) as u8,
            // A checkerboard leaves the last zigzag coefficient nonzero.
            _ => {
                if (x + y) & 1 == 0 {
                    0
                } else {
                    255
                }
            }
        }));
    }
}

fn encode_stripes(
    w: impl JfifWrite,
    progressive: bool,
    optimized: bool,
) -> Result<(), EncodingError> {
    let mut encoder = Encoder::new(w, 100);
    encoder.set_sampling_factor(SamplingFactor::F_1_1);
    encoder.set_progressive(progressive);
    encoder.set_optimized_huffman_tables(optimized);
    encoder.set_restart_interval(7);
    encoder.encode_image(Stripes)
}

const BASELINE_SHA256: &str = "d2ee903e60e8f4f6fcbe99b6f4ab30f52da231149d3806698e9ab49ef8d364b4";

#[test]
fn matches_scalar_071_streams() {
    for (progressive, optimized, expected_len, expected_hash) in [
        (false, false, 630, BASELINE_SHA256),
        (
            false,
            true,
            382,
            "ec8c834c0e80038fd255c56a272c750328aa6a5e5fefc87eb3e951ee42710af8",
        ),
        (
            true,
            false,
            689,
            "a0692450f050c56b963dd5c500c2673d9c6ea4401e90f1b76abdd49bbb53b5e9",
        ),
        (
            true,
            true,
            433,
            "2177da86bf8b62ac4b0a2ca0c992cf25b3286e133f7124db5089258b09049dda",
        ),
    ] {
        let mut bytes = Vec::new();
        encode_stripes(&mut bytes, progressive, optimized).unwrap();
        let hash = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!((bytes.len(), hash.as_str()), (expected_len, expected_hash));
    }
}

#[test]
#[cfg(feature = "std")]
fn completion_reports_short_writes_and_flush_errors() {
    use std::io::{BufWriter, Cursor};

    let mut expected = Vec::new();
    Encoder::new(&mut expected, 92)
        .encode_image(Stripes)
        .unwrap();

    // A buffered sink can accept the complete JPEG and fail only at final flush.
    for capacity in [0, expected.len() - 1, expected.len()] {
        let mut bytes = vec![0; capacity];
        let mut output = BufWriter::with_capacity(expected.len() + 1, Cursor::new(&mut bytes[..]));
        let result = Encoder::new(&mut output, 92).encode_image(Stripes);
        assert_eq!(result.is_ok(), capacity == expected.len());
        let (_, pending) = output.into_parts();
        assert_eq!(bytes, expected[..capacity]);
        assert_eq!(pending.unwrap().len(), expected.len() - capacity);
    }
}

#[test]
#[cfg(feature = "std")]
fn failed_writes_preserve_the_accepted_prefix() {
    fn encode(w: impl std::io::Write) -> Result<(), jpeg_encoder::EncodingError> {
        let mut encoder = Encoder::new(w, 92);
        encoder.add_app_segment(1, vec![0x5a; 8192])?;
        encoder.encode(&[255], 1, 1, jpeg_encoder::ColorType::Luma)
    }

    let mut expected = Vec::new();
    encode(&mut expected).unwrap();
    // Fail in the buffered header, the large segment, and the final drain.
    for capacity in [1, 2048, expected.len() - 1] {
        let mut bytes = vec![0; capacity];
        let error = encode(&mut bytes[..]).unwrap_err();
        assert!(matches!(error, jpeg_encoder::EncodingError::IoError(_)));
        assert_eq!(bytes, expected[..capacity]);
    }
}

#[cfg(feature = "std")]
mod scripted_io {
    use super::*;
    use std::collections::VecDeque;
    use std::io::{self, ErrorKind, Write};

    #[derive(Default)]
    struct Sink {
        bytes: Vec<u8>,
        writes: VecDeque<Result<usize, ErrorKind>>,
        flush_error: Option<io::Error>,
    }

    impl Write for Sink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let n = self
                .writes
                .pop_front()
                .unwrap_or(Ok(buf.len()))?
                .min(buf.len());
            self.bytes.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flush_error.take().map_or(Ok(()), Err)
        }
    }

    #[test]
    fn short_writes_retry_interrupted_and_preserve_other_errors() {
        let steps = [Ok(3), Err(ErrorKind::Interrupted), Ok(5)];
        let mut sink = Sink {
            writes: steps.into(),
            ..Sink::default()
        };
        encode_stripes(&mut sink, false, false).unwrap();
        assert_eq!(sink.bytes.len(), 630);
        assert_eq!(
            format!("{:x}", Sha256::digest(&sink.bytes)),
            BASELINE_SHA256
        );

        let mut failing = Sink {
            writes: steps.into(),
            ..Sink::default()
        };
        failing.writes.push_back(Err(ErrorKind::BrokenPipe));
        let error = encode_stripes(&mut failing, false, false).unwrap_err();
        assert!(matches!(error, EncodingError::IoError(e) if e.kind() == ErrorKind::BrokenPipe));
        assert_eq!(failing.bytes, sink.bytes[..8]);
    }

    #[test]
    fn final_flush_error_reaches_caller_after_eoi() {
        let mut sink = Sink {
            flush_error: Some(io::Error::new(ErrorKind::PermissionDenied, "final flush")),
            ..Sink::default()
        };
        let error = encode_stripes(&mut sink, false, false).unwrap_err();
        assert!(
            matches!(error, EncodingError::IoError(e) if e.kind() == ErrorKind::PermissionDenied && e.to_string() == "final flush")
        );
        assert!(sink.bytes.ends_with(&[0xff, 0xd9]));
        assert_eq!(
            format!("{:x}", Sha256::digest(&sink.bytes)),
            BASELINE_SHA256
        );
    }
}

#[cfg(not(feature = "std"))]
#[test]
fn borrowed_jfif_writer_forwards_flush_error() {
    struct Sink(Vec<u8>);
    impl JfifWrite for Sink {
        fn write_all(&mut self, buf: &[u8]) -> Result<(), EncodingError> {
            self.0.extend_from_slice(buf);
            Ok(())
        }

        fn flush_output(&mut self) -> Result<(), EncodingError> {
            Err(EncodingError::Write("custom flush failed".into()))
        }
    }

    let mut sink = Sink(Vec::new());
    let error = encode_stripes(&mut sink, false, false).unwrap_err();
    assert!(matches!(error, EncodingError::Write(message) if message == "custom flush failed"));
    assert!(sink.0.ends_with(&[0xff, 0xd9]));
}
