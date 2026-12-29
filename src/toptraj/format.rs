use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc, CrcReader};
use ordermap::OrderSet;
use std::io::{Cursor, Read, Write};

const MAGIC: [u8; 6] = [0xc0, b'T', b'O', b'P', b'T', b'R'];

/* =============== Read / Write helpers ============== */

impl<T> WriteExt for T
where
    T: Write,
{
    fn write_varint(&mut self, value: u64) -> std::io::Result<()> {
        let mut value = value;
        loop {
            // pseudocode from https://en.wikipedia.org/wiki/LEB128
            let mut byte = value & 0x7f;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            self.write_all(&[byte as u8])?;
            if value == 0 {
                break;
            }
        }
        Ok(())
    }

    fn write_zigzag(&mut self, value: i64) -> std::io::Result<()> {
        // https://gist.github.com/mfuerstenau/ba870a29e16536fdbaba
        self.write_varint(((value << 1) ^ (value >> 63)) as u64)
    }

    fn write_str(&mut self, value: &str) -> std::io::Result<()> {
        self.write_varint(value.len() as u64)?;
        self.write_all(value.as_bytes())
    }

    fn write_u8(&mut self, value: u8) -> std::io::Result<()> {
        self.write_all(&u8::to_le_bytes(value))
    }

    fn write_u16(&mut self, value: u16) -> std::io::Result<()> {
        self.write_all(&u16::to_le_bytes(value))
    }

    fn write_u32(&mut self, value: u32) -> std::io::Result<()> {
        self.write_all(&u32::to_le_bytes(value))
    }

    fn write_u64(&mut self, value: u64) -> std::io::Result<()> {
        self.write_all(&u64::to_le_bytes(value))
    }

    fn write_i8(&mut self, value: i8) -> std::io::Result<()> {
        self.write_all(&i8::to_le_bytes(value))
    }

    fn write_i16(&mut self, value: i16) -> std::io::Result<()> {
        self.write_all(&i16::to_le_bytes(value))
    }

    fn write_i32(&mut self, value: i32) -> std::io::Result<()> {
        self.write_all(&i32::to_le_bytes(value))
    }

    fn write_i64(&mut self, value: i64) -> std::io::Result<()> {
        self.write_all(&i64::to_le_bytes(value))
    }

    fn write_f32(&mut self, value: f32) -> std::io::Result<()> {
        self.write_all(&f32::to_le_bytes(value))
    }

    fn write_f64(&mut self, value: f64) -> std::io::Result<()> {
        self.write_all(&f64::to_le_bytes(value))
    }
}

trait WriteExt: Write {
    /// Write an unsigned LEB128 varint of up to 64 bit integer values.
    fn write_varint(&mut self, value: u64) -> std::io::Result<()>;
    /// Write a ZigZag encoded signed varint.
    fn write_zigzag(&mut self, value: i64) -> std::io::Result<()>;
    /// Write a string, with a single byte length prefix.
    fn write_str(&mut self, value: &str) -> std::io::Result<()>;
    /// Write a little endian u8.
    fn write_u8(&mut self, value: u8) -> std::io::Result<()>;
    /// Write a little endian u16.
    fn write_u16(&mut self, value: u16) -> std::io::Result<()>;
    /// Write a little endian u32.
    fn write_u32(&mut self, value: u32) -> std::io::Result<()>;
    /// Write a little endian u64.
    fn write_u64(&mut self, value: u64) -> std::io::Result<()>;
    /// Write a little endian i8.
    fn write_i8(&mut self, value: i8) -> std::io::Result<()>;
    /// Write a little endian i16.
    fn write_i16(&mut self, value: i16) -> std::io::Result<()>;
    /// Write a little endian i32.
    fn write_i32(&mut self, value: i32) -> std::io::Result<()>;
    /// Write a little endian i64.
    fn write_i64(&mut self, value: i64) -> std::io::Result<()>;
    /// Write a little endian f32.
    fn write_f32(&mut self, value: f32) -> std::io::Result<()>;
    /// Write a little endian f64.
    fn write_f64(&mut self, value: f64) -> std::io::Result<()>;
}

impl<T> ReadExt for T
where
    T: Read,
{
    fn read_varint(&mut self) -> std::io::Result<u64> {
        let mut result: u64 = 0;
        let mut shift = 0;
        let mut byte: [u8; 1] = [0];
        // pseudocode from https://en.wikipedia.org/wiki/LEB128
        loop {
            self.read_exact(&mut byte)?;
            if shift >= 63 && byte[0] > 1 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Varint too large to read.",
                ));
            }
            result |= (byte[0] as u64 & 0x7f) << shift;
            if (byte[0] & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        if byte[0] == 0 && shift > 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Varint with leading zeroes.",
            ));
        }
        Ok(result)
    }

    fn read_zigzag(&mut self) -> std::io::Result<i64> {
        // https://gist.github.com/mfuerstenau/ba870a29e16536fdbaba
        let i = self.read_varint()?;
        return Ok(((i >> 1) as i64) ^ -((i & 1) as i64));
    }

    fn read_str(&mut self) -> std::io::Result<String> {
        let len = self.read_varint()?;
        let mut buf = Vec::new();
        // read to EOF or string len
        self.by_ref().take(len).read_to_end(&mut buf)?;
        if buf.len() as u64 != len {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    fn read_u8(&mut self) -> std::io::Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(u8::from_le_bytes(buf))
    }
    fn read_u16(&mut self) -> std::io::Result<u16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn read_u32(&mut self) -> std::io::Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> std::io::Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }
    fn read_i8(&mut self) -> std::io::Result<i8> {
        let mut buf = [0u8; 1];
        self.read_exact(&mut buf)?;
        Ok(i8::from_le_bytes(buf))
    }
    fn read_i16(&mut self) -> std::io::Result<i16> {
        let mut buf = [0u8; 2];
        self.read_exact(&mut buf)?;
        Ok(i16::from_le_bytes(buf))
    }

    fn read_i32(&mut self) -> std::io::Result<i32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(i32::from_le_bytes(buf))
    }

    fn read_i64(&mut self) -> std::io::Result<i64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    fn read_f32(&mut self) -> std::io::Result<f32> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(f32::from_le_bytes(buf))
    }

    fn read_f64(&mut self) -> std::io::Result<f64> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(f64::from_le_bytes(buf))
    }

    fn read_into_vec(&mut self) -> std::io::Result<Vec<u8>> {
        let mut result = Vec::new();
        self.read_to_end(&mut result)?;
        return Ok(result);
    }
}

trait ReadExt: Read {
    fn read_varint(&mut self) -> std::io::Result<u64>;
    fn read_zigzag(&mut self) -> std::io::Result<i64>;
    fn read_str(&mut self) -> std::io::Result<String>;
    fn read_u8(&mut self) -> std::io::Result<u8>;
    fn read_u16(&mut self) -> std::io::Result<u16>;
    fn read_u32(&mut self) -> std::io::Result<u32>;
    fn read_u64(&mut self) -> std::io::Result<u64>;
    fn read_i8(&mut self) -> std::io::Result<i8>;
    fn read_i16(&mut self) -> std::io::Result<i16>;
    fn read_i32(&mut self) -> std::io::Result<i32>;
    fn read_i64(&mut self) -> std::io::Result<i64>;
    fn read_f32(&mut self) -> std::io::Result<f32>;
    fn read_f64(&mut self) -> std::io::Result<f64>;
    fn read_into_vec(&mut self) -> std::io::Result<Vec<u8>>;
}

/* ================ Chunk helpers ================== */
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(bytes);
    crc.sum()
}

fn write_chunk<T: Write>(
    mut handle: T,
    sim_step: u64,
    header_extra: &[u8],
    body: &[u8],
) -> std::io::Result<()> {
    // Compress chunk first
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(body)?;
    let compressed = encoder.finish()?;

    let (compression, container) = if compressed.len() < body.len() {
        (0x01, &compressed[..])
    } else {
        (0x00, body)
    };

    // Construct header middle
    let mut header = vec![0u8];
    header.write_varint(container.len() as u64)?;
    header.write_varint(body.len() as u64)?;
    header.write_u8(compression)?;
    header.write_varint(sim_step)?;
    header.write_all(header_extra)?;

    // Header length, excluding crc and length entry
    header[0] = u8::try_from(header.len() - 1).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Chunk header is longer than 255 bytes.",
        )
    })?;

    // Write it to handle
    handle.write_all(&header)?;
    handle.write_u32(crc32(&header))?;
    handle.write_all(container)?;
    handle.write_u32(crc32(container))
}

struct ChunkHeader {
    container_len: u64, // compressed
    body_len: u64,      // decompressed
    compression: u8,
    sim_step: u64,
    extra: Vec<u8>,
}

fn read_chunk_header<T: Read>(mut handle: T) -> std::io::Result<Option<ChunkHeader>> {
    // EOF => None
    let mut header_len = [0u8];
    let read = handle.read(&mut header_len)?;
    if read == 0 {
        return Ok(None);
    }

    let mut header = vec![0u8; header_len[0] as usize + 1];
    header[0] = header_len[0];
    handle.read_exact(&mut header[1..])?;
    let crc = handle.read_u32()?;
    if crc != crc32(&header) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "CRC32 mismatch in header.",
        ));
    }

    let mut cursor = Cursor::new(&header[1..]);

    // each line reads the next value ==> order matters
    Ok(Some(ChunkHeader {
        container_len: cursor.read_varint()?,
        body_len: cursor.read_varint()?,
        compression: cursor.read_u8()?,
        sim_step: cursor.read_varint()?,
        extra: cursor.read_into_vec()?,
    }))
}

fn read_chunk_body<T: Read>(mut handle: T, header: &ChunkHeader) -> std::io::Result<Vec<u8>> {
    let mut body = Vec::new();
    body.try_reserve_exact(header.body_len as usize)?;
    let mut data = CrcReader::new(handle.by_ref().take(header.container_len));

    let crc = match header.compression {
        0x00 => {
            // Uncompressed
            data.read_to_end(&mut body)?;
            if body.len() != header.body_len as usize || header.body_len != header.container_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Header length values invalid.",
                ));
            }
            data.crc().sum()
        }
        0x01 => {
            // Zlib
            let mut decoder = ZlibDecoder::new(data);
            // only allow decompressing 1 more than body len
            decoder
                .by_ref()
                // added here so it never decompresses more than expected on malicious input
                // +1 so zlib terminates the decompression, rather than .take
                .take(header.body_len.saturating_add(1))
                .read_to_end(&mut body)?;
            if decoder.total_out() != header.body_len || decoder.total_in() != header.container_len
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "Header length values invalid.",
                ));
            }
            decoder.get_ref().crc().sum()
        }
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "Compression type unknown.",
            ));
        }
    };

    if handle.read_u32()? != crc {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "CRC32 mismatch in body.",
        ));
    }

    return Ok(body);
}

/* =============== Chunk builder ================= */

#[repr(u8)]
#[derive(Debug, Clone, PartialEq)]
pub enum Data {
    Opaque(Vec<u8>) = 0x00,
    Str(Vec<String>) = 0x01,
    Integer(Vec<i64>) = 0x02,
    SortedInteger(Vec<i64>) = 0x03,
    F32(Vec<f32>) = 0x13,
    F64(Vec<f64>) = 0x14,
    I8(Vec<i8>) = 0x21,
    I16(Vec<i16>) = 0x22,
    I32(Vec<i32>) = 0x23,
    I64(Vec<i64>) = 0x24,
    U8(Vec<u8>) = 0x31,
    U16(Vec<u16>) = 0x32,
    U32(Vec<u32>) = 0x33,
    U64(Vec<u64>) = 0x34,
}

impl Data {
    pub fn len(&self) -> usize {
        macro_rules! len {
            ($($name:ident)*) => {
                match self {
                    Self::Opaque(_) => 1,
                    $(Self::$name(v) => v.len(),)*
                }
            }
        }
        len!(Str Integer SortedInteger F32 F64 I8 I16 I32 I64 U8 U16 U32 U64)
    }

    pub fn to_raw(
        &self,
        columns: usize,
        strings: &mut OrderSet<String>,
        buf: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        match self {
            Self::Opaque(v) | Self::U8(v) => {
                buf.extend_from_slice(v);
            }
            Self::Str(v) => v.iter().try_for_each(|x| {
                let idx = strings
                    .get_index_of(x)
                    .unwrap_or_else(|| strings.insert_full(x.to_string()).0);
                buf.write_varint(idx as u64)?;
                Ok::<_, std::io::Error>(())
            })?,
            Self::Integer(v) | Self::SortedInteger(v) => {
                v.chunks_exact(columns).try_fold(0i64, |acc, x| {
                    x.iter().try_fold(acc, |acc, x| {
                        buf.write_zigzag(x.checked_sub(acc).ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                "Overflow in difference encoding.",
                            )
                        })?)?;
                        Ok::<_, std::io::Error>(*x)
                    })?;
                    Ok::<_, std::io::Error>(x[0])
                })?;
            }
            Self::F32(v) => {
                // + 0.0 to normalize -0 to 0
                buf.extend(v.iter().flat_map(|x| (x + 0.).to_le_bytes()));
            }
            Self::F64(v) => {
                buf.extend(v.iter().flat_map(|x| (x + 0.).to_le_bytes()));
            }
            Self::U16(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::U32(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::U64(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::I8(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::I16(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::I32(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
            Self::I64(v) => buf.extend(v.iter().flat_map(|x| x.to_le_bytes())),
        }
        Ok(())
    }

    pub fn from_raw(
        type_: u8,
        rows: usize,
        columns: usize,
        strings: &OrderSet<String>,
        buf: &mut &[u8],
    ) {
    }
}

pub struct Entry {
    key: String,
    value: Data,
    columns: usize,
    rows: usize,
}

impl Entry {
    pub fn new(key: &str, columns: usize, value: Data) -> std::io::Result<Self> {}
}

pub struct Chunk {
    entries: Vec<Entry>,
}

impl Chunk {
    pub fn new() -> Self {
        Chunk {
            entries: Vec::new(),
        }
    }

    pub fn with(&mut self, entry: Entry) {
        self.entries.push(entry);
    }
}
