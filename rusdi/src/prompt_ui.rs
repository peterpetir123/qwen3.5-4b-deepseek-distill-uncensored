//! Real-time interactive terminal prompt with live slash-command (`/`) dropdown menu.
//! Uses POSIX termios + ANSI escape codes on TTY, falling back cleanly to `stdin.read_line()`.

use std::io::{self, Write};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashOption {
    pub command: String,
    pub insert_text: String,
    pub description: String,
    pub submit_on_enter: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Line(String),
    Eof,
    Interrupt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyEvent {
    Char(char),
    Pasted(String),
    Enter,
    Tab,
    ShiftTab,
    Backspace,
    Delete,
    Esc,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    ClearLine,
    DeleteWord,
    CtrlC,
    CtrlD,
    Ignore,
}

fn truncate_chars(s: &str, limit: usize) -> String {
    if limit == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= limit {
        return s.to_string();
    }
    if limit == 1 {
        return s.chars().take(1).collect();
    }
    let mut out: String = s.chars().take(limit - 1).collect();
    out.push('…');
    out
}

fn pad_right_chars(s: &str, width: usize) -> String {
    let mut out = truncate_chars(s, width.saturating_sub(1).max(1));
    let len = out.chars().count();
    if len < width {
        out.extend(std::iter::repeat_n(' ', width - len));
    }
    out
}

pub struct PromptState {
    buf: Vec<char>,
    pos: usize,
    pub selected: usize,
    pub scroll_top: usize,
    pub menu_dismissed: bool,
    pub options: Vec<SlashOption>,
    history: Vec<String>,
    hist_idx: Option<usize>,
    saved_draft: String,
}

impl PromptState {
    pub fn new(history: &[String]) -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
            selected: 0,
            scroll_top: 0,
            menu_dismissed: false,
            options: Vec::new(),
            history: history.to_vec(),
            hist_idx: None,
            saved_draft: String::new(),
        }
    }

    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    pub fn menu_open(&self) -> bool {
        !self.menu_dismissed && !self.options.is_empty()
    }

    fn refresh_options<F>(&mut self, get_options: &F, reset_dismissed: bool)
    where
        F: Fn(&str) -> Vec<SlashOption>,
    {
        if reset_dismissed {
            self.menu_dismissed = false;
        }
        let next = get_options(&self.text());
        let same_cmds = next.len() == self.options.len()
            && next
                .iter()
                .zip(self.options.iter())
                .all(|(a, b)| a.command == b.command);
        if !same_cmds {
            self.selected = 0;
            self.scroll_top = 0;
        }
        self.options = next;
        if !self.options.is_empty() && self.selected >= self.options.len() {
            self.selected = self.options.len() - 1;
        }
    }

    fn set_text<F>(&mut self, value: &str, get_options: &F, reset_dismissed: bool)
    where
        F: Fn(&str) -> Vec<SlashOption>,
    {
        self.buf = value.chars().collect();
        self.pos = self.buf.len();
        self.refresh_options(get_options, reset_dismissed);
    }

    /// Process one key event. Returns `Some(outcome)` when line reading ends, or `None` to keep editing.
    pub fn handle_key<F>(&mut self, key: KeyEvent, get_options: &F) -> Option<ReadOutcome>
    where
        F: Fn(&str) -> Vec<SlashOption>,
    {
        match key {
            KeyEvent::CtrlC => {
                if !self.buf.is_empty() {
                    self.set_text("", get_options, true);
                    self.hist_idx = None;
                    None
                } else {
                    Some(ReadOutcome::Interrupt)
                }
            }
            KeyEvent::CtrlD => {
                if self.buf.is_empty() {
                    Some(ReadOutcome::Eof)
                } else {
                    if self.pos < self.buf.len() {
                        self.buf.remove(self.pos);
                        self.refresh_options(get_options, true);
                    }
                    None
                }
            }
            KeyEvent::Esc => {
                if self.menu_open() {
                    self.menu_dismissed = true;
                }
                None
            }
            KeyEvent::Up | KeyEvent::ShiftTab => {
                if self.menu_open() {
                    let len = self.options.len();
                    self.selected = (self.selected + len - 1) % len;
                } else if matches!(key, KeyEvent::Up) && !self.history.is_empty() {
                    let next_idx = match self.hist_idx {
                        None => {
                            self.saved_draft = self.text();
                            self.history.len() - 1
                        }
                        Some(0) => 0,
                        Some(i) => i - 1,
                    };
                    self.hist_idx = Some(next_idx);
                    let entry = self.history[next_idx].clone();
                    self.set_text(&entry, get_options, false);
                    self.menu_dismissed = true;
                }
                None
            }
            KeyEvent::Down => {
                if self.menu_open() {
                    self.selected = (self.selected + 1) % self.options.len();
                } else if let Some(idx) = self.hist_idx {
                    if idx + 1 < self.history.len() {
                        let next_idx = idx + 1;
                        self.hist_idx = Some(next_idx);
                        let entry = self.history[next_idx].clone();
                        self.set_text(&entry, get_options, false);
                        self.menu_dismissed = true;
                    } else {
                        self.hist_idx = None;
                        let draft = self.saved_draft.clone();
                        self.set_text(&draft, get_options, false);
                    }
                }
                None
            }
            KeyEvent::Left => {
                if self.pos > 0 {
                    self.pos -= 1;
                }
                None
            }
            KeyEvent::Right => {
                if self.pos < self.buf.len() {
                    self.pos += 1;
                }
                None
            }
            KeyEvent::Home => {
                self.pos = 0;
                None
            }
            KeyEvent::End => {
                self.pos = self.buf.len();
                None
            }
            KeyEvent::Backspace => {
                if self.pos > 0 {
                    self.pos -= 1;
                    self.buf.remove(self.pos);
                    self.hist_idx = None;
                    self.refresh_options(get_options, true);
                }
                None
            }
            KeyEvent::Delete => {
                if self.pos < self.buf.len() {
                    self.buf.remove(self.pos);
                    self.hist_idx = None;
                    self.refresh_options(get_options, true);
                }
                None
            }
            KeyEvent::ClearLine => {
                self.set_text("", get_options, true);
                self.hist_idx = None;
                None
            }
            KeyEvent::DeleteWord => {
                while self.pos > 0 && self.buf[self.pos - 1] == ' ' {
                    self.pos -= 1;
                    self.buf.remove(self.pos);
                }
                while self.pos > 0 && self.buf[self.pos - 1] != ' ' {
                    self.pos -= 1;
                    self.buf.remove(self.pos);
                }
                self.refresh_options(get_options, true);
                None
            }
            KeyEvent::Tab => {
                if self.menu_open() {
                    let ins = self.options[self.selected].insert_text.clone();
                    self.set_text(&ins, get_options, true);
                }
                None
            }
            KeyEvent::Enter => {
                if self.menu_open() {
                    let chosen = self.options[self.selected].clone();
                    if !chosen.submit_on_enter {
                        self.set_text(&chosen.insert_text, get_options, true);
                        return None;
                    }
                    self.set_text(&chosen.insert_text, get_options, false);
                    return Some(ReadOutcome::Line(chosen.insert_text.trim().to_string()));
                }
                Some(ReadOutcome::Line(self.text()))
            }
            KeyEvent::Char(ch) => {
                self.buf.insert(self.pos, ch);
                self.pos += 1;
                self.hist_idx = None;
                self.refresh_options(get_options, true);
                None
            }
            KeyEvent::Pasted(text) => {
                for ch in text.chars() {
                    if ch == '\r' {
                        continue;
                    }
                    self.buf.insert(self.pos, ch);
                    self.pos += 1;
                }
                self.hist_idx = None;
                self.refresh_options(get_options, true);
                None
            }
            KeyEvent::Ignore => None,
        }
    }
}

pub fn render_frame(
    prompt_plain: &str,
    prompt_styled: &str,
    state: &mut PromptState,
    cols: usize,
    rows: usize,
    no_color: bool,
) -> String {
    let prompt_len = prompt_plain.chars().count();
    let avail = cols.saturating_sub(prompt_len + 1).max(10);
    let total_chars = state.buf.len();

    let full_text = state.text();
    let is_multiline_or_long = full_text.contains('\n') || total_chars > 140;

    let (vis_text, cursor_col) = if is_multiline_or_long {
        let lines_count = full_text.lines().count().max(1);
        let pill = format!("[Pasted text: {} lines, {} chars]", lines_count, total_chars);
        let pill_len = pill.chars().count();
        let styled = if no_color {
            pill
        } else {
            format!(
                "\x1b[1;36m[Pasted text: \x1b[1;33m{} lines\x1b[1;36m, \x1b[1;33m{} chars\x1b[1;36m]\x1b[0m",
                lines_count, total_chars
            )
        };
        (styled, prompt_len + pill_len)
    } else if total_chars <= avail {
        (state.text(), prompt_len + state.pos)
    } else {
        let start = state.pos.saturating_sub(avail - 1);
        let end = (start + avail).min(total_chars);
        let s: String = state.buf[start..end].iter().collect();
        (s, prompt_len + (state.pos - start))
    };

    let mut out = String::with_capacity(512);
    out.push_str("\r\x1b[2K");
    out.push_str(if no_color { prompt_plain } else { prompt_styled });
    out.push_str(&vis_text);

    if state.menu_open() {
        let total = state.options.len();
        let visible_limit = rows.saturating_sub(4).clamp(3, 14);
        if state.selected < state.scroll_top {
            state.scroll_top = state.selected;
        } else if state.selected >= state.scroll_top + visible_limit {
            state.scroll_top = state.selected - visible_limit + 1;
        }
        let end = (state.scroll_top + visible_limit).min(total);
        let window = &state.options[state.scroll_top..end];

        let counter = if total > visible_limit {
            format!(" ({}/{})", state.selected + 1, total)
        } else {
            String::new()
        };
        let hint = truncate_chars(
            &format!("  ↑↓ pilih • Tab lengkapi • Enter jalankan • Esc tutup{counter}"),
            cols.saturating_sub(1),
        );
        if no_color {
            out.push_str(&format!("\n\r\x1b[2K{hint}"));
        } else {
            out.push_str(&format!("\n\r\x1b[2K\x1b[2m{hint}\x1b[0m"));
        }

        let max_cmd = state
            .options
            .iter()
            .map(|o| o.command.chars().count())
            .max()
            .unwrap_or(8);
        let cmd_width = (max_cmd + 2).clamp(10, 32);
        let max_desc = cols.saturating_sub(2 + cmd_width + 1);

        for (offset, opt) in window.iter().enumerate() {
            let idx = state.scroll_top + offset;
            let cmd_padded = pad_right_chars(&opt.command, cmd_width);
            let desc = truncate_chars(&opt.description, max_desc);
            if idx == state.selected {
                if no_color {
                    out.push_str(&format!("\n\r\x1b[2K> {cmd_padded}{desc}"));
                } else {
                    out.push_str(&format!(
                        "\n\r\x1b[2K\x1b[1;36m❯ \x1b[7m{cmd_padded}{desc}\x1b[0m"
                    ));
                }
            } else if no_color {
                out.push_str(&format!("\n\r\x1b[2K  {cmd_padded}{desc}"));
            } else {
                out.push_str(&format!(
                    "\n\r\x1b[2K  \x1b[36m{cmd_padded}\x1b[0m\x1b[2m{desc}\x1b[0m"
                ));
            }
        }

        let drawn_lines = 1 + window.len();
        out.push_str(&format!("\x1b[J\x1b[{drawn_lines}A"));
    } else {
        out.push_str("\x1b[J");
    }

    if cursor_col > 0 {
        out.push_str(&format!("\r\x1b[{cursor_col}C"));
    } else {
        out.push('\r');
    }
    out
}

#[cfg(unix)]
mod tty_unix {
    use super::*;
    use std::mem::MaybeUninit;

    struct RawModeGuard {
        fd: libc::c_int,
        old: libc::termios,
    }

    impl RawModeGuard {
        fn enter(fd: libc::c_int) -> io::Result<Self> {
            let mut old = MaybeUninit::<libc::termios>::uninit();
            if unsafe { libc::tcgetattr(fd, old.as_mut_ptr()) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let old = unsafe { old.assume_init() };
            let mut raw = old;
            raw.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG | libc::IEXTEN);
            raw.c_cc[libc::VMIN] = 1;
            raw.c_cc[libc::VTIME] = 0;
            if unsafe { libc::tcsetattr(fd, libc::TCSADRAIN, &raw) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let _ = io::stdout().write_all(b"\x1b[?2004h");
            let _ = io::stdout().flush();
            Ok(Self { fd, old })
        }
    }

    impl Drop for RawModeGuard {
        fn drop(&mut self) {
            let _ = io::stdout().write_all(b"\x1b[?2004l");
            let _ = io::stdout().flush();
            unsafe {
                libc::tcsetattr(self.fd, libc::TCSADRAIN, &self.old);
            }
        }
    }

    pub fn is_tty() -> bool {
        unsafe { libc::isatty(libc::STDIN_FILENO) == 1 && libc::isatty(libc::STDOUT_FILENO) == 1 }
    }

    fn term_size() -> (usize, usize) {
        let mut ws = MaybeUninit::<libc::winsize>::zeroed();
        let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, ws.as_mut_ptr()) };
        if rc == 0 {
            let ws = unsafe { ws.assume_init() };
            let c = if ws.ws_col > 0 { ws.ws_col as usize } else { 80 };
            let r = if ws.ws_row > 0 { ws.ws_row as usize } else { 24 };
            return (c, r);
        }
        (80, 24)
    }

    fn poll_readable(fd: libc::c_int, timeout_ms: i32) -> bool {
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        rc > 0 && (pfd.revents & libc::POLLIN) != 0
    }

    fn read_byte(fd: libc::c_int) -> Option<u8> {
        let mut b: u8 = 0;
        loop {
            let n = unsafe { libc::read(fd, (&mut b as *mut u8).cast(), 1) };
            if n == 1 {
                return Some(b);
            }
            if n == 0 {
                return None;
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return None;
        }
    }

    fn read_key(fd: libc::c_int) -> KeyEvent {
        let Some(b0) = read_byte(fd) else {
            return KeyEvent::CtrlD;
        };
        match b0 {
            3 => KeyEvent::CtrlC,
            4 => KeyEvent::CtrlD,
            10 | 13 => {
                if poll_readable(fd, 8) {
                    let mut burst = vec![b0];
                    while poll_readable(fd, 12) {
                        if let Some(b) = read_byte(fd) {
                            burst.push(b);
                        } else {
                            break;
                        }
                    }
                    let text = String::from_utf8_lossy(&burst).to_string();
                    return KeyEvent::Pasted(text);
                }
                KeyEvent::Enter
            }
            9 => KeyEvent::Tab,
            8 | 127 => KeyEvent::Backspace,
            1 => KeyEvent::Home,
            5 => KeyEvent::End,
            21 => KeyEvent::ClearLine,
            23 => KeyEvent::DeleteWord,
            14 => KeyEvent::Down,
            16 => KeyEvent::Up,
            27 => {
                if !poll_readable(fd, 30) {
                    return KeyEvent::Esc;
                }
                let Some(seq) = read_byte(fd) else {
                    return KeyEvent::Esc;
                };
                if seq == b'[' || seq == b'O' {
                    if !poll_readable(fd, 30) {
                        return KeyEvent::Esc;
                    }
                    let Some(first) = read_byte(fd) else {
                        return KeyEvent::Esc;
                    };
                    let mut buf = vec![first];
                    while let Some(&last) = buf.last() {
                        if (0x40..=0x7E).contains(&last) || buf.len() >= 12 {
                            break;
                        }
                        if !poll_readable(fd, 20) {
                            break;
                        }
                        if let Some(nxt) = read_byte(fd) {
                            buf.push(nxt);
                        } else {
                            break;
                        }
                    }
                    if buf.as_slice() == b"200~" {
                        // Bracketed paste start
                        let mut paste_bytes = Vec::new();
                        loop {
                            let Some(b) = read_byte(fd) else {
                                break;
                            };
                            if b == 27 && poll_readable(fd, 25) {
                                if let Some(b'[') = read_byte(fd) {
                                    let mut end_seq = Vec::new();
                                    while let Some(c) = read_byte(fd) {
                                        end_seq.push(c);
                                        if c == b'~' || end_seq.len() >= 6 {
                                            break;
                                        }
                                    }
                                    if end_seq == b"201~" {
                                        break;
                                    } else {
                                        paste_bytes.push(27);
                                        paste_bytes.push(b'[');
                                        paste_bytes.extend(end_seq);
                                        continue;
                                    }
                                }
                            }
                            paste_bytes.push(b);
                        }
                        let text = String::from_utf8_lossy(&paste_bytes).to_string();
                        return KeyEvent::Pasted(text);
                    }
                    return match buf.as_slice() {
                        b"A" => KeyEvent::Up,
                        b"B" => KeyEvent::Down,
                        b"C" => KeyEvent::Right,
                        b"D" => KeyEvent::Left,
                        b"H" | b"1~" | b"7~" => KeyEvent::Home,
                        b"F" | b"4~" | b"8~" => KeyEvent::End,
                        b"3~" => KeyEvent::Delete,
                        b"Z" => KeyEvent::ShiftTab,
                        _ => KeyEvent::Ignore,
                    };
                }
                KeyEvent::Ignore
            }
            b if b < 32 => KeyEvent::Ignore,
            b if b >= 0x80 => {
                let need = if (b & 0xE0) == 0xC0 {
                    1
                } else if (b & 0xF0) == 0xE0 {
                    2
                } else if (b & 0xF8) == 0xF0 {
                    3
                } else {
                    0
                };
                let mut raw = vec![b];
                for _ in 0..need {
                    if let Some(nxt) = read_byte(fd) {
                        raw.push(nxt);
                    }
                }
                match std::str::from_utf8(&raw).ok().and_then(|s| s.chars().next()) {
                    Some(ch) => KeyEvent::Char(ch),
                    None => KeyEvent::Ignore,
                }
            }
            b => KeyEvent::Char(b as char),
        }
    }

    pub fn read_line_tty<F>(
        prompt_plain: &str,
        prompt_styled: &str,
        get_options: F,
        history: &[String],
        no_color: bool,
    ) -> ReadOutcome
    where
        F: Fn(&str) -> Vec<SlashOption>,
    {
        let Ok(_guard) = RawModeGuard::enter(libc::STDIN_FILENO) else {
            return read_line_fallback(prompt_plain, prompt_styled, no_color);
        };

        let mut state = PromptState::new(history);
        let mut stdout = io::stdout();

        let draw = |st: &mut PromptState, out: &mut io::Stdout| {
            let (cols, rows) = term_size();
            let frame = render_frame(prompt_plain, prompt_styled, st, cols, rows, no_color);
            let _ = out.write_all(frame.as_bytes());
            let _ = out.flush();
        };

        draw(&mut state, &mut stdout);
        loop {
            let key = read_key(libc::STDIN_FILENO);
            if key == KeyEvent::Ignore {
                continue;
            }
            if let Some(outcome) = state.handle_key(key, &get_options) {
                let full_line = match &outcome {
                    ReadOutcome::Line(s) => s.as_str(),
                    _ => "",
                };
                let final_display = if full_line.contains('\n') || full_line.chars().count() > 140 {
                    let lines_count = full_line.lines().count().max(1);
                    let chars_count = full_line.chars().count();
                    if no_color {
                        format!("[Pasted text: {} lines, {} chars]", lines_count, chars_count)
                    } else {
                        format!(
                            "\x1b[1;36m[Pasted text: \x1b[1;33m{} lines\x1b[1;36m, \x1b[1;33m{} chars\x1b[1;36m]\x1b[0m",
                            lines_count, chars_count
                        )
                    }
                } else {
                    full_line.to_string()
                };
                let shown_prompt = if no_color { prompt_plain } else { prompt_styled };
                let _ = write!(stdout, "\r\x1b[2K{shown_prompt}{final_display}\x1b[J\n");
                let _ = stdout.flush();
                return outcome;
            }
            draw(&mut state, &mut stdout);
        }
    }
}

fn read_line_fallback(prompt_plain: &str, prompt_styled: &str, no_color: bool) -> ReadOutcome {
    let shown = if no_color { prompt_plain } else { prompt_styled };
    print!("{shown}");
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().read_line(&mut line) {
        Ok(0) | Err(_) => ReadOutcome::Eof,
        Ok(_) => ReadOutcome::Line(line.trim_end_matches(['\r', '\n']).to_string()),
    }
}

pub fn read_interactive_line<F>(
    prompt_plain: &str,
    prompt_styled: &str,
    get_options: F,
    history: &[String],
    no_color: bool,
) -> ReadOutcome
where
    F: Fn(&str) -> Vec<SlashOption>,
{
    #[cfg(unix)]
    {
        if tty_unix::is_tty() {
            return tty_unix::read_line_tty(prompt_plain, prompt_styled, get_options, history, no_color);
        }
    }
    read_line_fallback(prompt_plain, prompt_styled, no_color)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pasted_multiline_text_is_compacted_in_display_but_preserved_in_full() {
        let mut ps = PromptState::new(&[]);
        let dummy_opts = |_s: &str| Vec::new();
        let multiline_payload = "Line 1: Problem statement\nLine 2: Data item A\nLine 3: Target value\nLine 4: Solve this";

        let outcome = ps.handle_key(KeyEvent::Pasted(multiline_payload.to_string()), &dummy_opts);
        assert_eq!(outcome, None);
        assert_eq!(ps.text(), multiline_payload);

        let frame = render_frame("rusdi> ", "rusdi> ", &mut ps, 80, 24, true);
        assert!(frame.contains("[Pasted text: 4 lines,"));
        assert!(!frame.contains("Data item A"), "Multiline content should be collapsed into pill");

        // When pressing Enter, full uncollapsed text is submitted
        let submit = ps.handle_key(KeyEvent::Enter, &dummy_opts);
        assert_eq!(submit, Some(ReadOutcome::Line(multiline_payload.to_string())));
    }
}


