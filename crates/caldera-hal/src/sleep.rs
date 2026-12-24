use crate::HalError;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const DEFAULT_SYSTEM_DBUS_SOCKET: &str = "/run/dbus/system_bus_socket";

const DBUS_TYPE_METHOD_CALL: u8 = 1;
const DBUS_TYPE_SIGNAL: u8 = 4;
const DBUS_FIELD_PATH: u8 = 1;
const DBUS_FIELD_INTERFACE: u8 = 2;
const DBUS_FIELD_MEMBER: u8 = 3;
const DBUS_FIELD_DESTINATION: u8 = 6;
const DBUS_FIELD_SIGNATURE: u8 = 8;
const MAX_DBUS_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

pub struct SleepMonitor {
    stop_write_fd: libc::c_int,
    handle: Option<JoinHandle<()>>,
}

impl SleepMonitor {
    pub fn start_system<F>(on_event: F) -> Option<Self>
    where
        F: FnMut(bool) + Send + 'static,
    {
        Self::start_on_socket(DEFAULT_SYSTEM_DBUS_SOCKET, on_event).ok()
    }

    pub fn start_on_socket<F>(
        socket_path: impl AsRef<Path>,
        mut on_event: F,
    ) -> Result<Self, HalError>
    where
        F: FnMut(bool) + Send + 'static,
    {
        let mut stream = UnixStream::connect(socket_path.as_ref())?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;

        dbus_sasl_auth(&mut stream)?;
        let hello = encode_dbus_method_call(
            1,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "Hello",
            None,
        );
        stream.write_all(&hello)?;
        let add_match = encode_dbus_method_call(
            2,
            "org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "AddMatch",
            Some(
                "type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'",
            ),
        );
        stream.write_all(&add_match)?;
        stream.flush()?;
        stream.set_read_timeout(None)?;
        stream.set_write_timeout(None)?;

        let mut pipe_fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe(pipe_fds.as_mut_ptr()) } != 0 {
            return Err(HalError::Io(std::io::Error::last_os_error()));
        }
        let stop_read_fd = pipe_fds[0];
        let stop_write_fd = pipe_fds[1];

        let handle = thread::Builder::new()
            .name("caldera-sleep-watch".to_string())
            .spawn(move || {
                let dbus_fd = stream.as_raw_fd();
                loop {
                    let mut fds = [
                        libc::pollfd {
                            fd: dbus_fd,
                            events: libc::POLLIN,
                            revents: 0,
                        },
                        libc::pollfd {
                            fd: stop_read_fd,
                            events: libc::POLLIN,
                            revents: 0,
                        },
                    ];
                    let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
                    if rc < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        break;
                    }
                    if (fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                        break;
                    }
                    if (fds[0].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
                        && (fds[0].revents & libc::POLLIN) == 0
                    {
                        break;
                    }
                    if (fds[0].revents & libc::POLLIN) != 0 {
                        match read_dbus_message(&mut stream) {
                            Ok(msg) => {
                                if let Some(going_to_sleep) = parse_prepare_for_sleep(&msg) {
                                    on_event(going_to_sleep);
                                }
                            }
                            Err(_) => break,
                        }
                    }
                }
                unsafe {
                    libc::close(stop_read_fd);
                }
            })?;

        Ok(Self {
            stop_write_fd,
            handle: Some(handle),
        })
    }
}

impl Drop for SleepMonitor {
    fn drop(&mut self) {
        let byte = [1u8; 1];
        unsafe {
            libc::write(self.stop_write_fd, byte.as_ptr() as *const libc::c_void, 1);
            libc::close(self.stop_write_fd);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn dbus_sasl_auth(stream: &mut UnixStream) -> Result<(), HalError> {
    let uid = unsafe { libc::geteuid() };
    let uid_ascii = uid.to_string();
    let mut hex_uid = String::with_capacity(uid_ascii.len() * 2);
    for b in uid_ascii.as_bytes() {
        hex_uid.push_str(&format!("{b:02x}"));
    }
    let mut auth = Vec::with_capacity(32 + hex_uid.len());
    auth.push(0u8);
    auth.extend_from_slice(format!("AUTH EXTERNAL {hex_uid}\r\n").as_bytes());
    stream.write_all(&auth)?;
    stream.flush()?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    if !line.starts_with("OK ") {
        return Err(HalError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("dbus auth failed: {}", line.trim()),
        )));
    }
    stream.write_all(b"BEGIN\r\n")?;
    stream.flush()?;
    Ok(())
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn push_dbus_string(buf: &mut Vec<u8>, s: &str) {
    pad_to(buf, 4);
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
}

fn push_header_field_str(fields: &mut Vec<u8>, code: u8, sig_char: u8, val: &str) {
    pad_to(fields, 8);
    fields.push(code);
    fields.push(1);
    fields.push(sig_char);
    fields.push(0);
    if sig_char == b'g' {
        fields.push(val.len() as u8);
        fields.extend_from_slice(val.as_bytes());
        fields.push(0);
    } else {
        push_dbus_string(fields, val);
    }
}

fn encode_dbus_method_call(
    serial: u32,
    destination: &str,
    path: &str,
    interface: &str,
    member: &str,
    single_string_arg: Option<&str>,
) -> Vec<u8> {
    let mut body = Vec::new();
    if let Some(arg) = single_string_arg {
        push_dbus_string(&mut body, arg);
    }
    let mut fields = Vec::new();
    push_header_field_str(&mut fields, DBUS_FIELD_PATH, b'o', path);
    push_header_field_str(&mut fields, DBUS_FIELD_INTERFACE, b's', interface);
    push_header_field_str(&mut fields, DBUS_FIELD_MEMBER, b's', member);
    push_header_field_str(&mut fields, DBUS_FIELD_DESTINATION, b's', destination);
    if single_string_arg.is_some() {
        push_header_field_str(&mut fields, DBUS_FIELD_SIGNATURE, b'g', "s");
    }

    let mut msg = Vec::with_capacity(16 + fields.len() + 8 + body.len());
    msg.push(b'l');
    msg.push(DBUS_TYPE_METHOD_CALL);
    msg.push(0);
    msg.push(1);
    msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
    msg.extend_from_slice(&serial.to_le_bytes());
    msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    msg.extend_from_slice(&fields);
    pad_to(&mut msg, 8);
    msg.extend_from_slice(&body);
    msg
}

pub fn encode_prepare_for_sleep_signal(serial: u32, going_to_sleep: bool) -> Vec<u8> {
    let mut body = Vec::with_capacity(4);
    body.extend_from_slice(&(u32::from(going_to_sleep)).to_le_bytes());

    let mut fields = Vec::new();
    push_header_field_str(
        &mut fields,
        DBUS_FIELD_PATH,
        b'o',
        "/org/freedesktop/login1",
    );
    push_header_field_str(
        &mut fields,
        DBUS_FIELD_INTERFACE,
        b's',
        "org.freedesktop.login1.Manager",
    );
    push_header_field_str(&mut fields, DBUS_FIELD_MEMBER, b's', "PrepareForSleep");
    push_header_field_str(&mut fields, DBUS_FIELD_SIGNATURE, b'g', "b");

    let mut msg = Vec::with_capacity(16 + fields.len() + 8 + body.len());
    msg.push(b'l');
    msg.push(DBUS_TYPE_SIGNAL);
    msg.push(0);
    msg.push(1);
    msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
    msg.extend_from_slice(&serial.to_le_bytes());
    msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    msg.extend_from_slice(&fields);
    pad_to(&mut msg, 8);
    msg.extend_from_slice(&body);
    msg
}

struct DbusMessage {
    little_endian: bool,
    msg_type: u8,
    fields: Vec<u8>,
    body: Vec<u8>,
}

fn read_u32(bytes: &[u8], little_endian: bool) -> u32 {
    let arr: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if little_endian {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

fn read_dbus_message<R: Read>(reader: &mut R) -> Result<DbusMessage, std::io::Error> {
    let mut fixed = [0u8; 16];
    reader.read_exact(&mut fixed)?;
    let little_endian = match fixed[0] {
        b'l' => true,
        b'B' => false,
        _ => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid dbus endianness",
            ));
        }
    };
    let msg_type = fixed[1];
    let body_len = read_u32(&fixed[4..8], little_endian) as usize;
    let fields_len = read_u32(&fixed[12..16], little_endian) as usize;
    let padded_fields = (fields_len + 7) & !7;
    if padded_fields.saturating_add(body_len) > MAX_DBUS_MESSAGE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "dbus message exceeds size limit",
        ));
    }
    let mut fields_buf = vec![0u8; padded_fields];
    if padded_fields > 0 {
        reader.read_exact(&mut fields_buf)?;
    }
    fields_buf.truncate(fields_len);
    let mut body = vec![0u8; body_len];
    if body_len > 0 {
        reader.read_exact(&mut body)?;
    }
    Ok(DbusMessage {
        little_endian,
        msg_type,
        fields: fields_buf,
        body,
    })
}

fn align_up(pos: usize, align: usize) -> usize {
    let rem = pos % align;
    if rem == 0 { pos } else { pos + (align - rem) }
}

fn parse_prepare_for_sleep(msg: &DbusMessage) -> Option<bool> {
    if msg.msg_type != DBUS_TYPE_SIGNAL || msg.body.len() < 4 {
        return None;
    }
    let mut interface: Option<&str> = None;
    let mut member: Option<&str> = None;
    let buf = &msg.fields;
    let mut pos = 0usize;
    while pos < buf.len() {
        pos = align_up(pos, 8);
        if pos + 2 > buf.len() {
            break;
        }
        let code = buf[pos];
        pos += 1;
        let sig_len = buf[pos] as usize;
        pos += 1;
        if pos + sig_len + 1 > buf.len() {
            break;
        }
        let sig = &buf[pos..pos + sig_len];
        pos += sig_len + 1;
        match sig {
            b"s" | b"o" => {
                pos = align_up(pos, 4);
                if pos + 4 > buf.len() {
                    break;
                }
                let slen = read_u32(&buf[pos..pos + 4], msg.little_endian) as usize;
                pos += 4;
                if pos + slen + 1 > buf.len() {
                    break;
                }
                let val = std::str::from_utf8(&buf[pos..pos + slen]).ok();
                pos += slen + 1;
                if code == DBUS_FIELD_INTERFACE {
                    interface = val;
                } else if code == DBUS_FIELD_MEMBER {
                    member = val;
                }
            }
            b"g" => {
                if pos >= buf.len() {
                    break;
                }
                let glen = buf[pos] as usize;
                pos += 1 + glen + 1;
            }
            b"u" | b"i" | b"b" => {
                pos = align_up(pos, 4) + 4;
            }
            b"y" => {
                pos += 1;
            }
            b"q" | b"n" => {
                pos = align_up(pos, 2) + 2;
            }
            b"t" | b"x" | b"d" => {
                pos = align_up(pos, 8) + 8;
            }
            _ => break,
        }
    }
    if interface == Some("org.freedesktop.login1.Manager") && member == Some("PrepareForSleep") {
        let v = read_u32(&msg.body[0..4], msg.little_endian);
        Some(v != 0)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;

    #[test]
    fn sleep_monitor_receives_prepare_for_sleep_signals_and_exits_cleanly() {
        let sock_path =
            std::env::temp_dir().join(format!("caldera-dbus-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let server = thread::spawn(move || {
            let (mut conn, _) = listener.accept().unwrap();
            let mut nul = [0u8; 1];
            conn.read_exact(&mut nul).unwrap();
            assert_eq!(nul[0], 0);
            let mut reader = BufReader::new(conn.try_clone().unwrap());
            let mut auth_line = String::new();
            reader.read_line(&mut auth_line).unwrap();
            assert!(auth_line.starts_with("AUTH EXTERNAL "));
            conn.write_all(b"OK 0123456789abcdef\r\n").unwrap();
            let mut begin_line = String::new();
            reader.read_line(&mut begin_line).unwrap();
            assert_eq!(begin_line, "BEGIN\r\n");

            let m1 = read_dbus_message(&mut reader).unwrap();
            assert_eq!(m1.msg_type, DBUS_TYPE_METHOD_CALL);
            let m2 = read_dbus_message(&mut reader).unwrap();
            assert_eq!(m2.msg_type, DBUS_TYPE_METHOD_CALL);

            conn.write_all(&encode_prepare_for_sleep_signal(10, true))
                .unwrap();
            conn.write_all(&encode_prepare_for_sleep_signal(11, false))
                .unwrap();
            conn.flush().unwrap();
            thread::sleep(Duration::from_millis(100));
        });

        let (tx, rx) = mpsc::channel();
        let monitor = SleepMonitor::start_on_socket(&sock_path, move |going_to_sleep| {
            let _ = tx.send(going_to_sleep);
        })
        .unwrap();

        assert!(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        assert!(!rx.recv_timeout(Duration::from_secs(2)).unwrap());
        drop(monitor);
        server.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn sleep_monitor_graceful_error_on_missing_socket() {
        let missing = std::env::temp_dir().join("caldera-nonexistent-dbus-socket.sock");
        assert!(SleepMonitor::start_on_socket(&missing, |_| {}).is_err());
    }
}
