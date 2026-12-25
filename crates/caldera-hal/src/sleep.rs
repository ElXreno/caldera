use crate::HalError;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub const DEFAULT_SYSTEM_DBUS_SOCKET: &str = "/run/dbus/system_bus_socket";

const DBUS_TYPE_METHOD_CALL: u8 = 1;
const DBUS_TYPE_METHOD_RETURN: u8 = 2;
const DBUS_TYPE_ERROR: u8 = 3;
const DBUS_TYPE_SIGNAL: u8 = 4;

const DBUS_FIELD_PATH: u8 = 1;
const DBUS_FIELD_INTERFACE: u8 = 2;
const DBUS_FIELD_MEMBER: u8 = 3;
const DBUS_FIELD_ERROR_NAME: u8 = 4;
const DBUS_FIELD_REPLY_SERIAL: u8 = 5;
const DBUS_FIELD_DESTINATION: u8 = 6;
const DBUS_FIELD_SIGNATURE: u8 = 8;
const DBUS_FIELD_UNIX_FDS: u8 = 9;

const MAX_DBUS_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_SASL_LINE_BYTES: usize = 4096;
const MAX_SETUP_SKIP_MESSAGES: usize = 64;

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
        let sock_buf: PathBuf = socket_path.as_ref().to_path_buf();
        let (conn, inhibitor, pending) = connect_and_setup(&sock_buf)?;

        let mut pipe_fds = [0 as libc::c_int; 2];
        if unsafe { libc::pipe2(pipe_fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(HalError::Io(std::io::Error::last_os_error()));
        }
        let stop_read_fd = pipe_fds[0];
        let stop_write_fd = pipe_fds[1];

        let handle = match thread::Builder::new()
            .name("caldera-sleep-watch".to_string())
            .spawn(move || {
                run_sleep_monitor_loop(
                    sock_buf,
                    stop_read_fd,
                    conn,
                    inhibitor,
                    pending,
                    &mut on_event,
                );
                unsafe {
                    libc::close(stop_read_fd);
                }
            }) {
            Ok(h) => h,
            Err(e) => {
                unsafe {
                    libc::close(stop_read_fd);
                    libc::close(stop_write_fd);
                }
                return Err(HalError::Io(e));
            }
        };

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
            let _ = libc::write(self.stop_write_fd, byte.as_ptr() as *const libc::c_void, 1);
            libc::close(self.stop_write_fd);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn dispatch_sleep_event<F: FnMut(bool)>(
    going_to_sleep: bool,
    conn: &mut DbusConn,
    inhibitor: &mut Option<OwnedFd>,
    extra_signals: &mut VecDeque<bool>,
    on_event: &mut F,
) {
    if going_to_sleep {
        on_event(true);
        drop(inhibitor.take());
    } else {
        if inhibitor.is_none() {
            *inhibitor = conn.try_acquire_inhibitor_with_timeout(extra_signals);
        }
        on_event(false);
    }
}

fn wait_stop_or_timeout(stop_read_fd: libc::c_int, timeout_ms: libc::c_int) -> bool {
    let mut pfd = libc::pollfd {
        fd: stop_read_fd,
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return true;
        }
        return rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0;
    }
}

fn run_sleep_monitor_loop<F: FnMut(bool)>(
    sock_path: PathBuf,
    stop_read_fd: libc::c_int,
    initial_conn: DbusConn,
    initial_inhibitor: Option<OwnedFd>,
    initial_pending: VecDeque<bool>,
    on_event: &mut F,
) {
    let mut active = Some((initial_conn, initial_inhibitor, initial_pending));
    let mut backoff_ms: libc::c_int = 50;

    'outer: loop {
        let Some((mut conn, mut inhibitor, mut pending)) = active.take() else {
            if wait_stop_or_timeout(stop_read_fd, backoff_ms) {
                break 'outer;
            }
            match connect_and_setup(&sock_path) {
                Ok(state) => {
                    backoff_ms = 50;
                    active = Some(state);
                    continue 'outer;
                }
                Err(_) => {
                    backoff_ms = (backoff_ms.saturating_mul(2)).min(2000);
                    continue 'outer;
                }
            }
        };

        loop {
            while let Some(going_to_sleep) = pending.pop_front() {
                let mut extra = VecDeque::new();
                dispatch_sleep_event(
                    going_to_sleep,
                    &mut conn,
                    &mut inhibitor,
                    &mut extra,
                    on_event,
                );
                while let Some(ev) = extra.pop_back() {
                    pending.push_front(ev);
                }
            }

            if wait_stop_or_timeout(stop_read_fd, 0) {
                break 'outer;
            }

            if conn.has_buffered_bytes() {
                match conn.read_message() {
                    Ok(msg) => {
                        if let Some(going_to_sleep) = parse_prepare_for_sleep(&msg) {
                            pending.push_back(going_to_sleep);
                        }
                        continue;
                    }
                    Err(_) => {
                        drop(inhibitor.take());
                        break;
                    }
                }
            }

            let mut fds = [
                libc::pollfd {
                    fd: conn.as_raw_fd(),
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
                break 'outer;
            }
            if (fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0 {
                break 'outer;
            }
            if (fds[0].revents & libc::POLLIN) != 0 {
                match conn.read_message() {
                    Ok(msg) => {
                        if let Some(going_to_sleep) = parse_prepare_for_sleep(&msg) {
                            pending.push_back(going_to_sleep);
                        }
                    }
                    Err(_) => {
                        drop(inhibitor.take());
                        break;
                    }
                }
            } else if (fds[0].revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
                drop(inhibitor.take());
                break;
            }
        }
    }
}

#[repr(C, align(8))]
struct AlignedCmsgBuf([u8; 128]);

struct DbusConn {
    stream: UnixStream,
    rx_buf: VecDeque<u8>,
    rx_fds: VecDeque<OwnedFd>,
    unix_fd_supported: bool,
    next_serial: u32,
}

impl DbusConn {
    fn as_raw_fd(&self) -> libc::c_int {
        self.stream.as_raw_fd()
    }

    fn has_buffered_bytes(&self) -> bool {
        !self.rx_buf.is_empty()
    }

    fn next_serial(&mut self) -> u32 {
        let s = self.next_serial;
        self.next_serial = self.next_serial.wrapping_add(1).max(1);
        s
    }

    fn recv_once(&mut self) -> Result<(), std::io::Error> {
        let mut data = [0u8; 4096];
        let mut iov = libc::iovec {
            iov_base: data.as_mut_ptr() as *mut libc::c_void,
            iov_len: data.len(),
        };
        let mut cmsg_storage = AlignedCmsgBuf([0u8; 128]);
        let mut hdr: libc::msghdr = unsafe { std::mem::zeroed() };
        hdr.msg_iov = &mut iov;
        hdr.msg_iovlen = 1;
        hdr.msg_control = cmsg_storage.0.as_mut_ptr() as *mut libc::c_void;
        hdr.msg_controllen = cmsg_storage.0.len() as _;

        let n = loop {
            let rc =
                unsafe { libc::recvmsg(self.stream.as_raw_fd(), &mut hdr, libc::MSG_CMSG_CLOEXEC) };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            break rc as usize;
        };

        unsafe {
            let mut cmsg = libc::CMSG_FIRSTHDR(&hdr);
            while !cmsg.is_null() {
                if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                    let data_ptr = libc::CMSG_DATA(cmsg);
                    let hdr_base = cmsg as usize;
                    let data_base = data_ptr as usize;
                    let total_len = (*cmsg).cmsg_len as usize;
                    if total_len >= data_base.saturating_sub(hdr_base) {
                        let payload_bytes = total_len - (data_base - hdr_base);
                        let fd_count = payload_bytes / std::mem::size_of::<libc::c_int>();
                        for i in 0..fd_count {
                            let raw_fd =
                                std::ptr::read_unaligned((data_ptr as *const libc::c_int).add(i));
                            if raw_fd >= 0 {
                                self.rx_fds.push_back(OwnedFd::from_raw_fd(raw_fd));
                            }
                        }
                    }
                }
                cmsg = libc::CMSG_NXTHDR(&hdr, cmsg);
            }
        }

        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "dbus socket closed",
            ));
        }
        self.rx_buf.extend(&data[..n]);
        Ok(())
    }

    fn read_exact_buffered(&mut self, dst: &mut [u8]) -> Result<(), std::io::Error> {
        while self.rx_buf.len() < dst.len() {
            self.recv_once()?;
        }
        for slot in dst.iter_mut() {
            *slot = self.rx_buf.pop_front().unwrap();
        }
        Ok(())
    }

    fn read_message(&mut self) -> Result<DbusMessage, std::io::Error> {
        let mut fixed = [0u8; 16];
        self.read_exact_buffered(&mut fixed)?;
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
        let serial = read_u32(&fixed[8..12], little_endian);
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
            self.read_exact_buffered(&mut fields_buf)?;
        }
        fields_buf.truncate(fields_len);
        let mut body = vec![0u8; body_len];
        if body_len > 0 {
            self.read_exact_buffered(&mut body)?;
        }
        let parsed_hdr = parse_header_fields(&fields_buf, little_endian);
        let want_fds = parsed_hdr.unix_fds as usize;
        if self.rx_fds.len() < want_fds {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "dbus message missing SCM_RIGHTS file descriptors",
            ));
        }
        let mut fds = Vec::with_capacity(want_fds);
        for _ in 0..want_fds {
            fds.push(self.rx_fds.pop_front().unwrap());
        }
        Ok(DbusMessage {
            little_endian,
            msg_type,
            serial,
            fields: fields_buf,
            body,
            fds,
        })
    }

    fn call_and_wait_reply(
        &mut self,
        request: &[u8],
        expected_serial: u32,
        pending_signals: &mut VecDeque<bool>,
    ) -> Result<DbusMessage, HalError> {
        self.stream.write_all(request)?;
        self.stream.flush()?;
        for _ in 0..MAX_SETUP_SKIP_MESSAGES {
            let msg = self.read_message()?;
            let hdr = parse_header_fields(&msg.fields, msg.little_endian);
            if hdr.reply_serial == Some(expected_serial) {
                if msg.msg_type == DBUS_TYPE_ERROR {
                    let err_name = hdr.error_name.unwrap_or("org.freedesktop.DBus.Error");
                    return Err(HalError::Io(std::io::Error::other(format!(
                        "dbus method serial {expected_serial} returned error {err_name}"
                    ))));
                }
                if msg.msg_type == DBUS_TYPE_METHOD_RETURN {
                    return Ok(msg);
                }
                return Err(HalError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unexpected dbus reply message type",
                )));
            }
            if let Some(going_to_sleep) = parse_prepare_for_sleep(&msg) {
                pending_signals.push_back(going_to_sleep);
            }
        }
        Err(HalError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "exceeded message skip limit waiting for dbus reply",
        )))
    }

    fn try_acquire_inhibitor(&mut self, pending_signals: &mut VecDeque<bool>) -> Option<OwnedFd> {
        if !self.unix_fd_supported {
            return None;
        }
        let serial = self.next_serial();
        let req = encode_dbus_method_call_strings(
            serial,
            "org.freedesktop.login1",
            "/org/freedesktop/login1",
            "org.freedesktop.login1.Manager",
            "Inhibit",
            &["sleep", "caldera", "Park KV cache before suspend", "delay"],
        );
        let mut reply = self
            .call_and_wait_reply(&req, serial, pending_signals)
            .ok()?;
        if reply.body.len() < 4 {
            return None;
        }
        let fd_idx = read_u32(&reply.body[0..4], reply.little_endian) as usize;
        if fd_idx >= reply.fds.len() {
            return None;
        }
        Some(reply.fds.swap_remove(fd_idx))
    }

    fn try_acquire_inhibitor_with_timeout(
        &mut self,
        pending_signals: &mut VecDeque<bool>,
    ) -> Option<OwnedFd> {
        let _ = self.stream.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = self.stream.set_write_timeout(Some(Duration::from_secs(2)));
        let fd = self.try_acquire_inhibitor(pending_signals);
        let _ = self.stream.set_read_timeout(None);
        let _ = self.stream.set_write_timeout(None);
        fd
    }
}

fn connect_and_setup(
    socket_path: &Path,
) -> Result<(DbusConn, Option<OwnedFd>, VecDeque<bool>), HalError> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    let unix_fd_supported = dbus_sasl_auth(&mut stream)?;
    let mut conn = DbusConn {
        stream,
        rx_buf: VecDeque::with_capacity(4096),
        rx_fds: VecDeque::new(),
        unix_fd_supported,
        next_serial: 1,
    };
    let mut pending_signals = VecDeque::new();

    let hello_serial = conn.next_serial();
    let hello = encode_dbus_method_call_strings(
        hello_serial,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "Hello",
        &[],
    );
    let _ = conn.call_and_wait_reply(&hello, hello_serial, &mut pending_signals)?;

    let match_serial = conn.next_serial();
    let add_match = encode_dbus_method_call_strings(
        match_serial,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "AddMatch",
        &["type='signal',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'"],
    );
    let _ = conn.call_and_wait_reply(&add_match, match_serial, &mut pending_signals)?;

    let inhibitor = conn.try_acquire_inhibitor(&mut pending_signals);

    conn.stream.set_read_timeout(None)?;
    conn.stream.set_write_timeout(None)?;
    Ok((conn, inhibitor, pending_signals))
}

fn read_sasl_line(stream: &mut UnixStream) -> Result<String, std::io::Error> {
    let mut buf = Vec::with_capacity(64);
    let mut b = [0u8; 1];
    loop {
        stream.read_exact(&mut b)?;
        buf.push(b[0]);
        if b[0] == b'\n' {
            break;
        }
        if buf.len() >= MAX_SASL_LINE_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "dbus SASL line too long",
            ));
        }
    }
    String::from_utf8(buf)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))
}

fn dbus_sasl_auth(stream: &mut UnixStream) -> Result<bool, HalError> {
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

    let line = read_sasl_line(stream)?;
    if !line.starts_with("OK ") {
        return Err(HalError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            format!("dbus auth failed: {}", line.trim()),
        )));
    }

    stream.write_all(b"NEGOTIATE_UNIX_FD\r\n")?;
    stream.flush()?;
    let fd_line = read_sasl_line(stream)?;
    let unix_fd_supported = if fd_line.starts_with("AGREE_UNIX_FD") {
        true
    } else if fd_line.starts_with("ERROR") {
        false
    } else {
        return Err(HalError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "unexpected dbus NEGOTIATE_UNIX_FD reply: {}",
                fd_line.trim()
            ),
        )));
    };

    stream.write_all(b"BEGIN\r\n")?;
    stream.flush()?;
    Ok(unix_fd_supported)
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

fn push_header_field_u32(fields: &mut Vec<u8>, code: u8, val: u32) {
    pad_to(fields, 8);
    fields.push(code);
    fields.push(1);
    fields.push(b'u');
    fields.push(0);
    pad_to(fields, 4);
    fields.extend_from_slice(&val.to_le_bytes());
}

fn encode_dbus_method_call_strings(
    serial: u32,
    destination: &str,
    path: &str,
    interface: &str,
    member: &str,
    string_args: &[&str],
) -> Vec<u8> {
    let mut body = Vec::new();
    for &arg in string_args {
        push_dbus_string(&mut body, arg);
    }
    let mut fields = Vec::new();
    push_header_field_str(&mut fields, DBUS_FIELD_PATH, b'o', path);
    push_header_field_str(&mut fields, DBUS_FIELD_INTERFACE, b's', interface);
    push_header_field_str(&mut fields, DBUS_FIELD_MEMBER, b's', member);
    push_header_field_str(&mut fields, DBUS_FIELD_DESTINATION, b's', destination);
    if !string_args.is_empty() {
        let sig: String = std::iter::repeat_n('s', string_args.len()).collect();
        push_header_field_str(&mut fields, DBUS_FIELD_SIGNATURE, b'g', &sig);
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
    #[allow(dead_code)]
    serial: u32,
    fields: Vec<u8>,
    body: Vec<u8>,
    fds: Vec<OwnedFd>,
}

#[derive(Default)]
struct ParsedHeaderFields<'a> {
    interface: Option<&'a str>,
    member: Option<&'a str>,
    error_name: Option<&'a str>,
    reply_serial: Option<u32>,
    unix_fds: u32,
}

fn read_u32(bytes: &[u8], little_endian: bool) -> u32 {
    let arr: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if little_endian {
        u32::from_le_bytes(arr)
    } else {
        u32::from_be_bytes(arr)
    }
}

fn align_up(pos: usize, align: usize) -> usize {
    let rem = pos % align;
    if rem == 0 { pos } else { pos + (align - rem) }
}

fn parse_header_fields(buf: &[u8], little_endian: bool) -> ParsedHeaderFields<'_> {
    let mut out = ParsedHeaderFields::default();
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
                let slen = read_u32(&buf[pos..pos + 4], little_endian) as usize;
                pos += 4;
                if pos + slen + 1 > buf.len() {
                    break;
                }
                let val = std::str::from_utf8(&buf[pos..pos + slen]).ok();
                pos += slen + 1;
                match code {
                    DBUS_FIELD_INTERFACE => out.interface = val,
                    DBUS_FIELD_MEMBER => out.member = val,
                    DBUS_FIELD_ERROR_NAME => out.error_name = val,
                    _ => {}
                }
            }
            b"g" => {
                if pos >= buf.len() {
                    break;
                }
                let glen = buf[pos] as usize;
                if pos + 1 + glen + 1 > buf.len() {
                    break;
                }
                pos += 1 + glen + 1;
            }
            b"u" | b"i" | b"b" | b"h" => {
                pos = align_up(pos, 4);
                if pos + 4 > buf.len() {
                    break;
                }
                let v = read_u32(&buf[pos..pos + 4], little_endian);
                pos += 4;
                if code == DBUS_FIELD_REPLY_SERIAL {
                    out.reply_serial = Some(v);
                } else if code == DBUS_FIELD_UNIX_FDS {
                    out.unix_fds = v;
                }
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
    out
}

fn parse_prepare_for_sleep(msg: &DbusMessage) -> Option<bool> {
    if msg.msg_type != DBUS_TYPE_SIGNAL || msg.body.len() < 4 {
        return None;
    }
    let hdr = parse_header_fields(&msg.fields, msg.little_endian);
    if hdr.interface == Some("org.freedesktop.login1.Manager")
        && hdr.member == Some("PrepareForSleep")
    {
        let v = read_u32(&msg.body[0..4], msg.little_endian);
        Some(v != 0)
    } else {
        None
    }
}

#[allow(dead_code)]
fn encode_dbus_method_return_empty(serial: u32, reply_serial: u32) -> Vec<u8> {
    let mut fields = Vec::new();
    push_header_field_u32(&mut fields, DBUS_FIELD_REPLY_SERIAL, reply_serial);
    let mut msg = Vec::with_capacity(16 + fields.len() + 8);
    msg.push(b'l');
    msg.push(DBUS_TYPE_METHOD_RETURN);
    msg.push(0);
    msg.push(1);
    msg.extend_from_slice(&0u32.to_le_bytes());
    msg.extend_from_slice(&serial.to_le_bytes());
    msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    msg.extend_from_slice(&fields);
    pad_to(&mut msg, 8);
    msg
}

#[allow(dead_code)]
fn encode_dbus_error(serial: u32, reply_serial: u32, error_name: &str) -> Vec<u8> {
    let mut fields = Vec::new();
    push_header_field_str(&mut fields, DBUS_FIELD_ERROR_NAME, b's', error_name);
    push_header_field_u32(&mut fields, DBUS_FIELD_REPLY_SERIAL, reply_serial);
    let mut msg = Vec::with_capacity(16 + fields.len() + 8);
    msg.push(b'l');
    msg.push(DBUS_TYPE_ERROR);
    msg.push(0);
    msg.push(1);
    msg.extend_from_slice(&0u32.to_le_bytes());
    msg.extend_from_slice(&serial.to_le_bytes());
    msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
    msg.extend_from_slice(&fields);
    pad_to(&mut msg, 8);
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};

    fn read_raw_dbus_msg<R: Read>(reader: &mut R) -> DbusMessage {
        let mut fixed = [0u8; 16];
        reader.read_exact(&mut fixed).unwrap();
        let le = fixed[0] == b'l';
        let msg_type = fixed[1];
        let body_len = read_u32(&fixed[4..8], le) as usize;
        let serial = read_u32(&fixed[8..12], le);
        let fields_len = read_u32(&fixed[12..16], le) as usize;
        let padded = (fields_len + 7) & !7;
        let mut fields = vec![0u8; padded];
        if padded > 0 {
            reader.read_exact(&mut fields).unwrap();
        }
        fields.truncate(fields_len);
        let mut body = vec![0u8; body_len];
        if body_len > 0 {
            reader.read_exact(&mut body).unwrap();
        }
        DbusMessage {
            little_endian: le,
            msg_type,
            serial,
            fields,
            body,
            fds: Vec::new(),
        }
    }

    fn parse_body_strings(body: &[u8], count: usize) -> Vec<String> {
        let mut out = Vec::with_capacity(count);
        let mut pos = 0usize;
        for _ in 0..count {
            pos = align_up(pos, 4);
            let len = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            out.push(
                std::str::from_utf8(&body[pos..pos + len])
                    .unwrap()
                    .to_string(),
            );
            pos += len + 1;
        }
        out
    }

    fn accept_sasl(conn: &mut UnixStream, agree_fd: bool) {
        let mut nul = [0u8; 1];
        conn.read_exact(&mut nul).unwrap();
        assert_eq!(nul[0], 0);
        let auth_line = read_sasl_line(conn).unwrap();
        assert!(auth_line.starts_with("AUTH EXTERNAL "));
        conn.write_all(b"OK 0123456789abcdef\r\n").unwrap();
        let neg_line = read_sasl_line(conn).unwrap();
        assert_eq!(neg_line, "NEGOTIATE_UNIX_FD\r\n");
        if agree_fd {
            conn.write_all(b"AGREE_UNIX_FD\r\n").unwrap();
        } else {
            conn.write_all(b"ERROR fd passing disabled\r\n").unwrap();
        }
        let begin_line = read_sasl_line(conn).unwrap();
        assert_eq!(begin_line, "BEGIN\r\n");
    }

    fn send_inhibit_fd_reply(conn: &UnixStream, serial: u32, reply_serial: u32) -> OwnedFd {
        let mut fds = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let read_end = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let write_end = unsafe { OwnedFd::from_raw_fd(fds[1]) };

        let mut fields = Vec::new();
        push_header_field_u32(&mut fields, DBUS_FIELD_REPLY_SERIAL, reply_serial);
        push_header_field_str(&mut fields, DBUS_FIELD_SIGNATURE, b'g', "h");
        push_header_field_u32(&mut fields, DBUS_FIELD_UNIX_FDS, 1);
        let body = 0u32.to_le_bytes();

        let mut msg = Vec::with_capacity(16 + fields.len() + 8 + body.len());
        msg.push(b'l');
        msg.push(DBUS_TYPE_METHOD_RETURN);
        msg.push(0);
        msg.push(1);
        msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
        msg.extend_from_slice(&serial.to_le_bytes());
        msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
        msg.extend_from_slice(&fields);
        pad_to(&mut msg, 8);
        msg.extend_from_slice(&body);

        let mut iov = libc::iovec {
            iov_base: msg.as_mut_ptr() as *mut libc::c_void,
            iov_len: msg.len(),
        };
        let cmsg_space =
            unsafe { libc::CMSG_SPACE(std::mem::size_of::<libc::c_int>() as u32) } as usize;
        let mut cmsg_buf = AlignedCmsgBuf([0u8; 128]);
        let mut hdr: libc::msghdr = unsafe { std::mem::zeroed() };
        hdr.msg_iov = &mut iov;
        hdr.msg_iovlen = 1;
        hdr.msg_control = cmsg_buf.0.as_mut_ptr() as *mut libc::c_void;
        hdr.msg_controllen = cmsg_space as _;

        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&hdr);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<libc::c_int>() as u32) as _;
            std::ptr::write_unaligned(
                libc::CMSG_DATA(cmsg) as *mut libc::c_int,
                write_end.as_raw_fd(),
            );
            let sent = libc::sendmsg(conn.as_raw_fd(), &hdr, 0);
            assert_eq!(sent, msg.len() as isize);
        }
        drop(write_end);
        read_end
    }

    fn pipe_peer_open(read_fd: &OwnedFd) -> bool {
        let mut pfd = libc::pollfd {
            fd: read_fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
        rc == 0 || (pfd.revents & libc::POLLHUP) == 0
    }

    fn wait_pipe_closed(read_fd: &OwnedFd, timeout: Duration) -> bool {
        let mut pfd = libc::pollfd {
            fd: read_fd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout.as_millis() as i32) };
        rc > 0 && (pfd.revents & libc::POLLHUP) != 0
    }

    #[test]
    fn sleep_monitor_delay_inhibitor_lifecycle_and_reconnect() {
        let sock_path =
            std::env::temp_dir().join(format!("caldera-dbus-inhibit-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        let listener = UnixListener::bind(&sock_path).unwrap();

        let held_during_park = Arc::new(AtomicBool::new(false));
        let held_check = Arc::clone(&held_during_park);
        let (park_enter_tx, park_enter_rx) = mpsc::channel();
        let (park_release_tx, park_release_rx) = mpsc::channel();

        let server = thread::spawn(move || {
            let (mut conn1, _) = listener.accept().unwrap();
            accept_sasl(&mut conn1, true);

            let m_hello = read_raw_dbus_msg(&mut conn1);
            assert_eq!(m_hello.msg_type, DBUS_TYPE_METHOD_CALL);
            conn1
                .write_all(&encode_dbus_method_return_empty(100, m_hello.serial))
                .unwrap();

            let m_match = read_raw_dbus_msg(&mut conn1);
            assert_eq!(m_match.msg_type, DBUS_TYPE_METHOD_CALL);
            conn1
                .write_all(&encode_dbus_method_return_empty(101, m_match.serial))
                .unwrap();

            let m_inh1 = read_raw_dbus_msg(&mut conn1);
            let hdr_inh1 = parse_header_fields(&m_inh1.fields, m_inh1.little_endian);
            assert_eq!(hdr_inh1.interface, Some("org.freedesktop.login1.Manager"));
            assert_eq!(hdr_inh1.member, Some("Inhibit"));
            assert_eq!(
                parse_body_strings(&m_inh1.body, 4),
                vec!["sleep", "caldera", "Park KV cache before suspend", "delay",]
            );
            let inh_pipe1 = send_inhibit_fd_reply(&conn1, 102, m_inh1.serial);
            assert!(pipe_peer_open(&inh_pipe1));

            conn1
                .write_all(&encode_prepare_for_sleep_signal(103, true))
                .unwrap();
            conn1.flush().unwrap();

            park_enter_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            held_check.store(pipe_peer_open(&inh_pipe1), Ordering::SeqCst);
            park_release_tx.send(()).unwrap();

            assert!(wait_pipe_closed(&inh_pipe1, Duration::from_secs(2)));

            conn1
                .write_all(&encode_prepare_for_sleep_signal(104, false))
                .unwrap();
            conn1.flush().unwrap();

            let m_inh2 = read_raw_dbus_msg(&mut conn1);
            let hdr_inh2 = parse_header_fields(&m_inh2.fields, m_inh2.little_endian);
            assert_eq!(hdr_inh2.member, Some("Inhibit"));
            let inh_pipe2 = send_inhibit_fd_reply(&conn1, 105, m_inh2.serial);
            assert!(pipe_peer_open(&inh_pipe2));

            drop(conn1);

            let (mut conn2, _) = listener.accept().unwrap();
            accept_sasl(&mut conn2, true);
            let h2 = read_raw_dbus_msg(&mut conn2);
            conn2
                .write_all(&encode_dbus_method_return_empty(200, h2.serial))
                .unwrap();
            let a2 = read_raw_dbus_msg(&mut conn2);
            conn2
                .write_all(&encode_dbus_method_return_empty(201, a2.serial))
                .unwrap();
            let i2 = read_raw_dbus_msg(&mut conn2);
            let inh_pipe3 = send_inhibit_fd_reply(&conn2, 202, i2.serial);
            assert!(pipe_peer_open(&inh_pipe3));

            conn2
                .write_all(&encode_prepare_for_sleep_signal(203, false))
                .unwrap();
            conn2.flush().unwrap();
            thread::sleep(Duration::from_millis(100));
        });

        let (tx, rx) = mpsc::channel();
        let mut first_sleep = true;
        let monitor = SleepMonitor::start_on_socket(&sock_path, move |going_to_sleep| {
            if going_to_sleep && first_sleep {
                first_sleep = false;
                let _ = park_enter_tx.send(());
                let _ = park_release_rx.recv_timeout(Duration::from_secs(2));
            }
            let _ = tx.send(going_to_sleep);
        })
        .unwrap();

        assert!(rx.recv_timeout(Duration::from_secs(3)).unwrap());
        assert!(held_during_park.load(Ordering::SeqCst));
        assert!(!rx.recv_timeout(Duration::from_secs(3)).unwrap());
        assert!(!rx.recv_timeout(Duration::from_secs(3)).unwrap());

        drop(monitor);
        server.join().unwrap();
        let _ = std::fs::remove_file(&sock_path);
    }

    #[test]
    fn sleep_monitor_checks_hello_and_add_match_errors() {
        for fail_step in [1u32, 2u32] {
            let sock_path = std::env::temp_dir().join(format!(
                "caldera-dbus-err-{}-{fail_step}.sock",
                std::process::id()
            ));
            let _ = std::fs::remove_file(&sock_path);
            let listener = UnixListener::bind(&sock_path).unwrap();

            let server = thread::spawn(move || {
                let (mut conn, _) = listener.accept().unwrap();
                accept_sasl(&mut conn, false);
                let m1 = read_raw_dbus_msg(&mut conn);
                if fail_step == 1 {
                    conn.write_all(&encode_dbus_error(
                        10,
                        m1.serial,
                        "org.freedesktop.DBus.Error.AccessDenied",
                    ))
                    .unwrap();
                    return;
                }
                conn.write_all(&encode_dbus_method_return_empty(10, m1.serial))
                    .unwrap();
                let m2 = read_raw_dbus_msg(&mut conn);
                conn.write_all(&encode_dbus_error(
                    11,
                    m2.serial,
                    "org.freedesktop.DBus.Error.MatchRuleInvalid",
                ))
                .unwrap();
            });

            assert!(SleepMonitor::start_on_socket(&sock_path, |_| {}).is_err());
            server.join().unwrap();
            let _ = std::fs::remove_file(&sock_path);
        }
    }

    #[test]
    fn sleep_monitor_graceful_error_on_missing_socket() {
        let missing = std::env::temp_dir().join("caldera-nonexistent-dbus-socket.sock");
        assert!(SleepMonitor::start_on_socket(&missing, |_| {}).is_err());
    }
}
