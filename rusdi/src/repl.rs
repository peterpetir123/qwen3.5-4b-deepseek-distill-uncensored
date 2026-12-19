use crate::prompt_ui::{ReadOutcome, SlashOption, read_interactive_line};
use crate::solver::{Message, SolverConfig, ToolCall, ToolFunctionCall, chat_complete_with_tools_stream};
use serde::Deserialize;
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const MAX_TOOL_ROUNDS: usize = 6;
const MAX_HISTORY_CHARS: usize = 12_000; // ~3.2k-3.8k tokens, leaving >=4k tokens free inside ctx-size 8192 for long tool/HTML output
const CONTEXT_REMINDER_INTERVAL: usize = 3; // ingatkan konteks awal tiap 3 giliran chat
const MAX_INITIAL_CONTEXT_CHARS: usize = 240;

const EMBEDDED_EXEMPLARS_JSON: &str = include_str!("exemplars.json");

const REPL_SYSTEM: &str = "Kamu `rusdi`, asisten nalar, fisika, MTK, dan coding multi-bahasa (Python, Rust, C, HTML, Go, Java, JS, JSON, SQL). \
Aturan: (1) Jawab PADAT langsung ke inti (tanpa basa-basi). \
(2) DILARANG LaTeX (`$...$`, `$$`, `\\boxed`, `\\frac`, `\\times`, `\\pmod`); pakai ASCII math (`*`, `/`, `^`). \
(3) Soal hitungan: langkah singkat, cek satuan/substitusi balik/total agar hasil akurat. \
(4) Kamu PUNYA tool sungguhan dan WAJIB memanggilnya (bukan sekadar menyebutnya di teks) untuk: hitungan aritmetika/kode -> `run_python`; baca file -> `read_file`; isi folder -> `list_dir`; fakta terkini dari internet -> `web_search`; ambil URL -> `fetch_url`. DILARANG menghitung aritmetika manual di kepala dan DILARANG menjawab tidak punya akses internet/file — panggil tool-nya. Jangan ulangi panggilan tool yang sama. \
(5) Setiap pesan baru bisa punya permintaan berbeda walau temanya sama; JANGAN menyalin atau mengulang jawaban sebelumnya. \
(6) Untuk script Python/HTML panjang: tulis RINGKAS (CSS minimal, tanpa komentar bertele-tele) atau pecah jadi 2 panggilan `run_python` (1: analisa & simpan JSON, 2: generate HTML dari JSON) agar argumen tool tidak terpotong.";

#[derive(Debug, Clone, Deserialize)]
struct ReplExemplar {
    #[allow(dead_code)]
    id: String,
    #[serde(default)]
    keywords: Vec<String>,
    invariant: String,
}

fn load_repl_exemplars() -> Vec<ReplExemplar> {
    serde_json::from_str(EMBEDDED_EXEMPLARS_JSON).unwrap_or_default()
}

fn select_repl_exemplar<'a>(input: &str, exemplars: &'a [ReplExemplar]) -> Option<&'a ReplExemplar> {
    let hay = input.to_lowercase();
    let mut best: Option<&ReplExemplar> = None;
    let mut best_hits = 0usize;
    for ex in exemplars {
        let hits = ex
            .keywords
            .iter()
            .filter(|kw| hay.contains(&kw.to_lowercase()))
            .count();
        if hits >= 2 && hits > best_hits {
            best_hits = hits;
            best = Some(ex);
        }
    }
    best
}

fn has_inline_dollar_math(text: &str) -> bool {
    let mut in_code = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            continue;
        }
        let mut rest = line;
        while let Some(start) = rest.find('$') {
            let after = &rest[start + 1..];
            let Some(end) = after.find('$') else {
                break;
            };
            let inner = &after[..end];
            if !inner.is_empty()
                && inner.chars().any(|c| matches!(c, '=' | '+' | '-' | '*' | '/' | '^' | '\\'))
            {
                return true;
            }
            rest = &after[end + 1..];
        }
    }
    false
}

fn find_raw_latex_tokens(text: &str) -> Vec<&'static str> {
    const MARKERS: [&str; 10] = [
        "\\boxed", "\\frac", "\\pmod", "\\times", "\\cdot", "\\(", "\\)", "\\[", "$$", "\\text{",
    ];
    let mut found: Vec<&'static str> = MARKERS
        .into_iter()
        .filter(|m| text.contains(m))
        .collect();
    if has_inline_dollar_math(text) {
        found.push("$...$");
    }
    found
}

fn compact_anchor(input: &str, max_chars: usize) -> String {
    let collapsed: String = input.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let head: String = collapsed.chars().take(max_chars).collect();
        format!("{head}...")
    }
}

fn build_turn_messages(
    history: &[Message],
    exemplar: Option<&ReplExemplar>,
    initial_context: Option<&str>,
    remind_context: bool,
) -> Vec<Message> {
    // Keep messages[0] (system prompt) strictly immutable so llama-server reuses KV-cache across turns.
    // Attach compact hints/anchors only to the latest user message copy.
    let mut msgs = history.to_vec();
    if let Some(last) = msgs.last_mut() {
        if last.role == "user" {
            let mut notes = Vec::new();
            if remind_context {
                if let Some(ctx) = initial_context.filter(|s| !s.trim().is_empty()) {
                    notes.push(format!(
                        "[Pengingat konteks awal pengguna: \"{}\". Jawab khusus permintaan TERBARU di atas yang berbeda dari chat sebelumnya; JANGAN menyalin/mengulang jawaban sebelumnya.]",
                        ctx
                    ));
                }
            }
            if let Some(ex) = exemplar {
                notes.push(format!(
                    "[Panduan singkat: {} Jawab padat tanpa LaTeX/$...$.]",
                    ex.invariant
                ));
            }
            if !notes.is_empty() {
                last.content = format!("{}\n\n{}", last.content, notes.join("\n"));
            }
        }
    }
    msgs
}

fn unwrap_braced_cmd(s: &str, cmd: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    let pat = format!("{cmd}{{");
    while let Some(idx) = rest.find(&pat) {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + pat.len()..];
        let mut depth = 1usize;
        let mut end = None;
        for (i, ch) in after.char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(e) = end {
            out.push_str(&after[..e]);
            rest = &after[e + 1..];
        } else {
            out.push_str(&rest[idx..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn replace_frac(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find("\\frac{") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 6..];
        if let Some(e1) = after.find('}') {
            let num = &after[..e1];
            let after2 = &after[e1 + 1..];
            if let Some(after_open) = after2.strip_prefix('{') {
                if let Some(e2) = after_open.find('}') {
                    let den = &after_open[..e2];
                    out.push_str(&format!("({num})/({den})"));
                    rest = &after_open[e2 + 1..];
                    continue;
                }
            }
        }
        out.push_str("\\frac{");
        rest = after;
    }
    out.push_str(rest);
    out
}

fn strip_inline_dollars_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find('$') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        if let Some(end) = after.find('$') {
            let inner = &after[..end];
            let is_math_op = inner
                .chars()
                .any(|c| matches!(c, '=' | '+' | '-' | '*' | '/' | '^' | '\\' | '<' | '>'));
            let is_pure_num_or_var = !inner.is_empty()
                && inner.len() <= 16
                && inner
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_'))
                && inner.chars().any(|c| c.is_ascii_digit());
            if is_math_op || is_pure_num_or_var {
                out.push_str(inner);
                rest = &after[end + 1..];
                continue;
            }
        }
        out.push('$');
        rest = after;
    }
    out.push_str(rest);
    out
}

/// Deterministically convert any stray raw LaTeX outside fenced code blocks into clean CLI ASCII math.
fn sanitize_latex_prose(text: &str) -> String {
    let mut in_code = false;
    let mut lines = Vec::new();
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            lines.push(line.to_string());
            continue;
        }
        if in_code {
            lines.push(line.to_string());
            continue;
        }
        let mut s = replace_frac(line);
        s = unwrap_braced_cmd(&s, "\\boxed");
        s = unwrap_braced_cmd(&s, "\\text");
        s = unwrap_braced_cmd(&s, "\\pmod");
        s = s
            .replace("$$", "")
            .replace("\\(", "")
            .replace("\\)", "")
            .replace("\\[", "")
            .replace("\\]", "")
            .replace("\\times", "*")
            .replace("\\cdot", "*")
            .replace("\\div", "/")
            .replace("\\approx", "~=")
            .replace("\\le", "<=")
            .replace("\\ge", ">=")
            .replace("\\ne", "!=");
        s = strip_inline_dollars_line(&s);
        lines.push(s);
    }
    lines.join("\n")
}

#[derive(Debug, Clone)]
pub struct ModeInfo {
    pub name: String,
    pub description: String,
    pub instruction: String,
    pub read_only: bool,
    pub builtin: bool,
}

fn builtin_modes() -> Vec<ModeInfo> {
    vec![
        ModeInfo {
            name: "plan".to_string(),
            description: "Analisis masalah & susun rencana langkah demi langkah tanpa mengubah file".to_string(),
            instruction: "Kamu berada di mode PLAN (read-only). Analisis masalah, identifikasi risiko dan edge case, lalu susun rencana terstruktur langkah demi langkah sebelum eksekusi. Jangan mengusulkan perubahan destruktif; sarankan beralih ke mode `build` saat siap implementasi.".to_string(),
            read_only: true,
            builtin: true,
        },
        ModeInfo {
            name: "build".to_string(),
            description: "Implementasi kode, edit, testing & verifikasi hasil".to_string(),
            instruction: "Kamu berada di mode BUILD. Berikan implementasi kode yang bersih, minimal, idiomatik, tangani edge case, dan sertakan langkah verifikasi/test.".to_string(),
            read_only: false,
            builtin: true,
        },
        ModeInfo {
            name: "orkes".to_string(),
            description: "Orkestrator: pecah tugas kompleks jadi subtugas fokus & koordinasikan alur".to_string(),
            instruction: "Kamu berada di mode ORKES (Orchestrator). Pecah tugas besar menjadi subtugas terurut (analisis/plan, implementasi/build, verifikasi/review), jelaskan peran tiap subtugas, dan satukan hasilnya secara konsisten.".to_string(),
            read_only: false,
            builtin: true,
        },
        ModeInfo {
            name: "smart".to_string(),
            description: "Self-repair harness solver (mode default untuk batch evaluasi)".to_string(),
            instruction: "Kamu berada di mode SMART. Fokus pada ketepatan logika, pemeriksaan edge case, dan perbaikan iteratif.".to_string(),
            read_only: false,
            builtin: true,
        },
        ModeInfo {
            name: "plain".to_string(),
            description: "Mode langsung dengan penalaran/thinking aktif".to_string(),
            instruction: "Kamu berada di mode PLAIN. Jawab langsung dan ringkas dengan penalaran terbuka.".to_string(),
            read_only: false,
            builtin: true,
        },
    ]
}

#[derive(Debug, PartialEq, Eq)]
pub enum LoopControl {
    Continue,
    Exit,
}

pub struct ReplState {
    pub agent_name: String,
    pub cfg: SolverConfig,
    pub no_color: bool,
    pub history: Vec<Message>,
    pub modes: Vec<ModeInfo>,
    pub models: Vec<String>,
    pub initial_context: Option<String>,
    pub history_trimmed: bool,
    pub session_used_tools: bool,
    exemplars: Vec<ReplExemplar>,
}

impl ReplState {
    pub fn new(agent_name: &str, cfg: SolverConfig, no_color: bool) -> Self {
        let modes = builtin_modes();
        let sys = compose_system_prompt(&cfg.mode, &modes);
        Self {
            agent_name: agent_name.to_string(),
            cfg,
            no_color,
            history: vec![Message::text("system", sys)],
            modes,
            models: vec![
                "Qwen3.5-4B".to_string(),
                "Qwen3.5-4B-Distill".to_string(),
                "Qwen3.5-9B".to_string(),
            ],
            initial_context: None,
            history_trimmed: false,
            session_used_tools: false,
            exemplars: load_repl_exemplars(),
        }
    }

    pub fn user_turn_count(&self) -> usize {
        self.history.iter().filter(|m| m.role == "user").count()
    }

    pub fn active_mode_info(&self) -> Option<&ModeInfo> {
        self.modes.iter().find(|m| m.name == self.cfg.mode)
    }

    pub fn switch_mode(&mut self, raw: &str) -> Result<String, String> {
        let norm = match raw.trim().to_lowercase().as_str() {
            "orchestrator" => "orkes".to_string(),
            other => other.to_string(),
        };
        let Some(info) = self.modes.iter().find(|m| m.name == norm).cloned() else {
            let avail: Vec<&str> = self.modes.iter().map(|m| m.name.as_str()).collect();
            return Err(format!(
                "Mode tidak valid `{raw}`. Gunakan salah satu: {}.",
                avail.join(", ")
            ));
        };
        self.cfg.mode = info.name.clone();
        if let Some(first) = self.history.first_mut() {
            first.content = compose_system_prompt(&self.cfg.mode, &self.modes);
        }
        let ro = if info.read_only { " [read-only]" } else { "" };
        Ok(format!(
            "Mode diganti ke `{}`{ro} — {}",
            info.name, info.description
        ))
    }

    pub fn create_custom_mode(&mut self, name: &str, description: &str) -> Result<String, String> {
        let norm = name.trim().to_lowercase();
        let valid_name = !norm.is_empty()
            && norm.len() <= 32
            && norm
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
            && norm.chars().next().is_some_and(|c| c.is_ascii_lowercase());
        if !valid_name {
            return Err(format!(
                "Nama mode tidak valid `{name}` (gunakan huruf kecil/angka/'-'/'_', diawali huruf)."
            ));
        }
        let desc = description.trim();
        if desc.is_empty() {
            return Err("Deskripsi mode wajib diisi: `/mode create <nama> <deskripsi>`.".to_string());
        }
        let info = ModeInfo {
            name: norm.clone(),
            description: desc.to_string(),
            instruction: format!("Kamu berada di mode kustom `{norm}`. Tujuan mode ini: {desc}."),
            read_only: false,
            builtin: false,
        };
        if let Some(existing) = self.modes.iter_mut().find(|m| m.name == norm) {
            *existing = info;
        } else {
            self.modes.push(info);
        }
        let msg = self.switch_mode(&norm)?;
        Ok(format!("Mode kustom `{norm}` dibuat. {msg}"))
    }
}

fn compose_system_prompt(mode: &str, modes: &[ModeInfo]) -> String {
    if let Some(info) = modes.iter().find(|m| m.name == mode) {
        format!("{REPL_SYSTEM}\n\n[Mode Aktif: {}]\n{}", info.name, info.instruction)
    } else {
        REPL_SYSTEM.to_string()
    }
}

pub struct SlashCommand {
    pub name: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
    pub handler: fn(args: &str, state: &mut ReplState, agent: &ureq::Agent) -> Result<String, String>,
}

fn health_url_from_api(api_url: &str) -> Option<String> {
    let idx = api_url.find("/v1/")?;
    Some(format!("{}/health", &api_url[..idx]))
}

fn cmd_status(_args: &str, state: &mut ReplState, _agent: &ureq::Agent) -> Result<String, String> {
    let server_status = if let Some(hurl) = health_url_from_api(&state.cfg.api_url) {
        let probe = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(2))
            .timeout_read(Duration::from_secs(2))
            .build();
        match probe.get(&hurl).call() {
            Ok(r) if r.status() == 200 => "ONLINE (200 OK)".to_string(),
            Ok(r) => format!("HTTP {}", r.status()),
            Err(_) => "OFFLINE / tidak terjangkau".to_string(),
        }
    } else {
        "N/A (custom endpoint)".to_string()
    };

    Ok(format!(
        "Status `{}`:\n\
         - OS        : {} ({})\n\
         - Server    : {} ({})\n\
         - Model     : {}\n\
         - Mode      : {} (max-iters={}, timeout={:.1}s)\n\
         - Riwayat   : {} giliran chat",
        state.agent_name,
        std::env::consts::OS,
        std::env::consts::ARCH,
        server_status,
        state.cfg.api_url,
        state.cfg.model,
        state.cfg.mode,
        state.cfg.max_iters,
        state.cfg.test_timeout_s,
        state.user_turn_count()
    ))
}

fn cmd_model(args: &str, state: &mut ReplState, _agent: &ureq::Agent) -> Result<String, String> {
    if args.is_empty() {
        let mut out = format!(
            "╭─ Model AI Tersedia (aktif: `{}`) ─────────────────────────╮\n",
            state.cfg.model
        );
        for (i, m) in state.models.iter().enumerate() {
            let is_active = m == &state.cfg.model;
            let marker = if is_active { "●" } else { "○" };
            let tag = if is_active { " [aktif]" } else { "" };
            let desc = match m.as_str() {
                "Qwen3.5-4B" => "4.3B params • HauhauCS Terbaru (Q4_K_M + Q6_K head • Cepat & Presisi)",
                "Qwen3.5-4B-Distill" => "4.3B params • Distilasi DeepSeek v4.1 Flash (Q4_K_M + imatrix • Rapi & Bebas LaTeX)",
                "Qwen3.5-9B" => "8.9B params • Base Model (IQ2_M • Penalaran)",
                _ => "Model LLM lokal",
            };
            out.push_str(&format!("│  {} {}. {:<18} ({}){}\n", marker, i + 1, m, desc, tag));
        }
        out.push_str("╰─────────────────────────────────────────────────────────────╯\n");
        out.push_str("Gunakan: `/model 4b`, `/model 9b`, atau ketik `/model` lalu pilih dengan panah ↑↓.");
        return Ok(out);
    }

    let clean = args.trim().to_lowercase().replace(' ', "");
    // 1. Exact match first so `Qwen3.5-4B-Distill` never collides with `Qwen3.5-4B`
    let matched = state
        .models
        .iter()
        .find(|m| m.to_lowercase().replace(' ', "") == clean)
        .or_else(|| {
            // 2. Numeric index (1-based) from `/model` list
            clean
                .parse::<usize>()
                .ok()
                .and_then(|idx| idx.checked_sub(1).and_then(|i| state.models.get(i)))
        })
        .or_else(|| {
            // 3. Specific shorthand aliases
            if clean.contains("distill") {
                state.models.iter().find(|m| m.to_lowercase().contains("distill"))
            } else if (clean == "4b" || clean == "q4" || clean == "qwen3.5-4b" || clean == "qwen-4b")
                && !clean.contains("14b")
                && !clean.contains("24b")
            {
                state
                    .models
                    .iter()
                    .find(|m| {
                        let ml = m.to_lowercase();
                        ml.contains("4b") && !ml.contains("distill")
                    })
            } else if clean == "9b" || clean == "qwen3.5-9b" || clean == "qwen-9b" {
                state.models.iter().find(|m| m.to_lowercase().contains("9b"))
            } else {
                None
            }
        })
        .cloned();

    let target_model = matched.unwrap_or_else(|| args.trim().to_string());
    state.cfg.model = target_model;
    Ok(format!("Model aktif diganti ke `{}`.", state.cfg.model))
}

fn cmd_mode(args: &str, state: &mut ReplState, _agent: &ureq::Agent) -> Result<String, String> {
    if args.is_empty() {
        let avail: Vec<&str> = state.modes.iter().map(|m| m.name.as_str()).collect();
        return Ok(format!(
            "Mode aktif saat ini: `{}` (pilihan: {}). Gunakan `/mode <nama>` atau `/mode create <nama> <deskripsi>`.",
            state.cfg.mode,
            avail.join(", ")
        ));
    }
    if let Some(rest) = args.strip_prefix("create ") {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let name = parts.next().unwrap_or("");
        let desc = parts.next().unwrap_or("");
        return state.create_custom_mode(name, desc);
    }
    state.switch_mode(args)
}

fn cmd_modes(_args: &str, state: &mut ReplState, _agent: &ureq::Agent) -> Result<String, String> {
    let mut out = format!("Daftar mode di `{}` (aktif: `{}`):\n", state.agent_name, state.cfg.mode);
    for m in &state.modes {
        let marker = if m.name == state.cfg.mode { "*" } else { " " };
        let tag = if m.builtin { "builtin" } else { "custom" };
        let ro = if m.read_only { ", read-only" } else { "" };
        out.push_str(&format!(
            " {marker} {:<12} ({tag}{ro})  {}\n",
            m.name, m.description
        ));
    }
    out.push_str("Tip: ketik `/plan`, `/build`, `/orkes`, atau `/mode create <nama> <deskripsi>`");
    Ok(out)
}

fn cmd_clear(_args: &str, state: &mut ReplState, _agent: &ureq::Agent) -> Result<String, String> {
    state.history.truncate(1); // Keep active mode system prompt at index 0
    state.initial_context = None;
    state.history_trimmed = false;
    state.session_used_tools = false;
    Ok("Riwayat percakapan & konteks awal dibersihkan.".to_string())
}

pub fn core_commands() -> Vec<SlashCommand> {
    vec![
        SlashCommand {
            name: "/plan",
            usage: "/plan",
            description: "Pindah ke mode PLAN [read-only] (analisis & rencana)",
            handler: |_, state, _| state.switch_mode("plan"),
        },
        SlashCommand {
            name: "/build",
            usage: "/build",
            description: "Pindah ke mode BUILD (coding, edit & verifikasi)",
            handler: |_, state, _| state.switch_mode("build"),
        },
        SlashCommand {
            name: "/orkes",
            usage: "/orkes",
            description: "Pindah ke mode ORKES (orkestrator pecah subtugas)",
            handler: |_, state, _| state.switch_mode("orkes"),
        },
        SlashCommand {
            name: "/mode",
            usage: "/mode [plan|build|orkes|...]",
            description: "Lihat, ganti, atau buat mode kerja (`/mode create <nama> <desk>`)",
            handler: cmd_mode,
        },
        SlashCommand {
            name: "/modes",
            usage: "/modes",
            description: "Tampilkan semua mode bawaan & kustom beserta status aktif",
            handler: cmd_modes,
        },
        SlashCommand {
            name: "/model",
            usage: "/model [nama]",
            description: "Lihat atau ganti model LLM aktif",
            handler: cmd_model,
        },
        SlashCommand {
            name: "/status",
            usage: "/status",
            description: "Cek koneksi server LLM, model aktif, OS, mode, dan riwayat",
            handler: cmd_status,
        },
        SlashCommand {
            name: "/clear",
            usage: "/clear",
            description: "Hapus riwayat chat sesi ini",
            handler: cmd_clear,
        },
        SlashCommand {
            name: "/help",
            usage: "/help",
            description: "Tampilkan daftar semua perintah slash",
            handler: |_, _, _| Ok(String::new()),
        },
        SlashCommand {
            name: "/exit",
            usage: "/exit (atau /quit)",
            description: "Keluar dari CLI interaktif",
            handler: |_, _, _| Ok(String::new()),
        },
    ]
}

pub fn build_slash_options(
    text: &str,
    active_mode: &str,
    modes: &[ModeInfo],
    active_model: &str,
    models: &[String],
) -> Vec<SlashOption> {
    if !text.starts_with('/') {
        return Vec::new();
    }

    // Sub-menu: `/mode <filter>`
    if let Some(arg) = text.strip_prefix("/mode ") {
        let q = arg.trim().to_lowercase();
        let mut opts: Vec<SlashOption> = modes
            .iter()
            .map(|m| {
                let mut tags = Vec::new();
                if m.name == active_mode {
                    tags.push("aktif");
                }
                if m.read_only {
                    tags.push("read-only");
                }
                let prefix = if tags.is_empty() {
                    String::new()
                } else {
                    format!("[{}] ", tags.join(", "))
                };
                SlashOption {
                    command: format!("/mode {}", m.name),
                    insert_text: format!("/mode {}", m.name),
                    description: format!("{prefix}{}", m.description),
                    submit_on_enter: true,
                }
            })
            .collect();
        opts.push(SlashOption {
            command: "/mode create".to_string(),
            insert_text: "/mode create ".to_string(),
            description: "Buat mode baru: /mode create <nama> <deskripsi>".to_string(),
            submit_on_enter: false,
        });
        if q.is_empty() {
            return opts;
        }
        let mut starts = Vec::new();
        let mut contains = Vec::new();
        for o in opts {
            let name_part = o.command.strip_prefix("/mode ").unwrap_or("").to_lowercase();
            if name_part.starts_with(&q) {
                starts.push(o);
            } else if o.command.to_lowercase().contains(&q)
                || o.description.to_lowercase().contains(&q)
            {
                contains.push(o);
            }
        }
        starts.extend(contains);
        return starts;
    }

    // Sub-menu: `/model` atau `/model <filter>`
    if text == "/model" || text.starts_with("/model ") {
        let arg = text.strip_prefix("/model ").unwrap_or("");
        let q = arg.trim().to_lowercase();
        let opts: Vec<SlashOption> = models
            .iter()
            .map(|m| {
                let tag = if m == active_model { " [aktif]" } else { "" };
                let desc = match m.as_str() {
                    "Qwen3.5-4B" => format!("4.3B params • HauhauCS Terbaru (Q4_K_M + Q6_K head • Cepat & Presisi){tag}"),
                    "Qwen3.5-4B-Distill" => format!("4.3B params • Distilasi DeepSeek v4.1 Flash (Q4_K_M + imatrix){tag}"),
                    "Qwen3.5-9B" => format!("8.9B params • Base Model (IQ2_M • Penalaran){tag}"),
                    _ => format!("Model lokal {}{tag}", m),
                };
                SlashOption {
                    command: m.clone(),
                    insert_text: format!("/model {}", m),
                    description: desc,
                    submit_on_enter: true,
                }
            })
            .collect();
        if q.is_empty() {
            return opts;
        }
        let mut starts = Vec::new();
        let mut contains = Vec::new();
        for o in opts {
            if o.command.to_lowercase().starts_with(&q) {
                starts.push(o);
            } else if o.command.to_lowercase().contains(&q)
                || o.description.to_lowercase().contains(&q)
            {
                contains.push(o);
            }
        }
        starts.extend(contains);
        return starts;
    }

    if text.contains(' ') {
        return Vec::new();
    }

    let tag = |name: &str| if active_mode == name { " [aktif]" } else { "" };

    let catalog = vec![
        SlashOption {
            command: "/plan".to_string(),
            insert_text: "/plan".to_string(),
            description: format!("Mode PLAN [read-only]: analisis & rencana tanpa ubah file{}", tag("plan")),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/build".to_string(),
            insert_text: "/build".to_string(),
            description: format!("Mode BUILD: implementasi kode, edit & verifikasi{}", tag("build")),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/orkes".to_string(),
            insert_text: "/orkes".to_string(),
            description: format!("Mode ORKES: orkestrator pecah subtugas & koordinasi{}", tag("orkes")),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/mode".to_string(),
            insert_text: "/mode ".to_string(),
            description: "Pilih/ganti mode aktif atau buat mode kustom".to_string(),
            submit_on_enter: false,
        },
        SlashOption {
            command: "/modes".to_string(),
            insert_text: "/modes".to_string(),
            description: "Tampilkan semua mode bawaan & kustom beserta statusnya".to_string(),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/model".to_string(),
            insert_text: "/model ".to_string(),
            description: format!("Pilih/ganti model LLM aktif (aktif: `{}`)", active_model),
            submit_on_enter: false,
        },
        SlashOption {
            command: "/status".to_string(),
            insert_text: "/status".to_string(),
            description: "Cek server LLM, model aktif, OS, mode & riwayat chat".to_string(),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/clear".to_string(),
            insert_text: "/clear".to_string(),
            description: "Bersihkan riwayat percakapan sesi ini".to_string(),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/help".to_string(),
            insert_text: "/help".to_string(),
            description: "Tampilkan daftar lengkap semua perintah".to_string(),
            submit_on_enter: true,
        },
        SlashOption {
            command: "/exit".to_string(),
            insert_text: "/exit".to_string(),
            description: "Keluar dari CLI interaktif".to_string(),
            submit_on_enter: true,
        },
    ];

    let q = text.to_lowercase();
    if q == "/" {
        return catalog;
    }
    let needle = &q[1..];
    let mut starts = Vec::new();
    let mut contains = Vec::new();
    for o in catalog {
        if o.command.to_lowercase().starts_with(&q) {
            starts.push(o);
        } else if o.command.to_lowercase().contains(needle)
            || o.description.to_lowercase().contains(needle)
        {
            contains.push(o);
        }
    }
    starts.extend(contains);
    starts
}

pub fn dispatch_slash(
    raw: &str,
    state: &mut ReplState,
    agent: &ureq::Agent,
    commands: &[SlashCommand],
) -> (LoopControl, String) {
    let mut parts = raw.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let args = parts.next().unwrap_or("").trim();

    if cmd == "/exit" || cmd == "/quit" {
        return (LoopControl::Exit, format!("Sampai jumpa dari `{}`!", state.agent_name));
    }
    if cmd == "/orchestrator" {
        let msg = match state.switch_mode("orkes") {
            Ok(s) => s,
            Err(e) => format!("Error ({cmd}): {e}"),
        };
        return (LoopControl::Continue, msg);
    }
    if cmd == "/" || cmd == "/help" || cmd == "/?" {
        let mut out = format!("Perintah tersedia di `{}`:\n", state.agent_name);
        for c in commands {
            out.push_str(&format!("  {:28} {}\n", c.usage, c.description));
        }
        return (LoopControl::Continue, out.trim_end().to_string());
    }
    if let Some(entry) = commands.iter().find(|c| c.name == cmd) {
        let msg = match (entry.handler)(args, state, agent) {
            Ok(s) => s,
            Err(e) => format!("Error ({cmd}): {e}"),
        };
        return (LoopControl::Continue, msg);
    }
    (
        LoopControl::Continue,
        format!("Perintah tidak dikenal `{cmd}`. Ketik `/` untuk memilih perintah."),
    )
}

fn print_banner(state: &ReplState) {
    if state.no_color {
        println!("+----------------------------------------------+");
        println!(
            "|  {}  •  Harness Agent CLI ({})            |",
            state.agent_name,
            std::env::consts::OS
        );
        println!("+----------------------------------------------+");
        println!("  Model : {} ({})", state.cfg.model, state.cfg.api_url);
        println!(
            "  Mode  : {} (pilihan cepat: /plan, /build, /orkes)",
            state.cfg.mode
        );
        println!("  Tip   : Ketik '/' untuk langsung memunculkan menu fitur (↑↓ pilih, Enter jalankan)\n");
    } else {
        println!("\x1b[1;36m╭──────────────────────────────────────────────╮\x1b[0m");
        println!(
            "\x1b[1;36m│\x1b[0m  \x1b[1m{:<10}\x1b[0m •  Harness Agent CLI ({:<6})    \x1b[1;36m│\x1b[0m",
            state.agent_name,
            std::env::consts::OS
        );
        println!("\x1b[1;36m╰──────────────────────────────────────────────╯\x1b[0m");
        println!("  Model : \x1b[1m{}\x1b[0m ({})", state.cfg.model, state.cfg.api_url);
        println!(
            "  Mode  : \x1b[33m{}\x1b[0m (pilihan cepat: \x1b[36m/plan\x1b[0m, \x1b[36m/build\x1b[0m, \x1b[36m/orkes\x1b[0m)",
            state.cfg.mode
        );
        println!("  Tip   : Ketik \x1b[1;33m/\x1b[0m untuk langsung memunculkan menu fitur (↑↓ pilih, Enter jalankan)\n");
    }
}

fn repl_tools_schema() -> serde_json::Value {
    serde_json::json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Baca isi file teks lokal (maks 120 baris).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path file"},
                        "start_line": {"type": "integer", "description": "Baris awal (1-based)"},
                        "end_line": {"type": "integer", "description": "Baris akhir (inklusif)"}
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_dir",
                "description": "Lihat daftar file dan folder dalam suatu direktori.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Path direktori (default '.')"}
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Jalankan kode Python RINGKAS (maks ~40 baris) di sandbox (timeout 5 detik) untuk verifikasi hitungan/data atau uji kode.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string", "description": "Kode Python yang akan dijalankan"}
                    },
                    "required": ["code"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Cari informasi, fakta, atau topik terbaru di internet (Wikipedia / Tavily).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Kata kunci pencarian"},
                        "lang": {"type": "string", "description": "Bahasa pencarian: 'id' atau 'en' (opsional)"}
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_url",
                "description": "Ambil dan baca isi teks dari URL publik (http:// atau https://).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "URL publik yang akan dibaca"}
                    },
                    "required": ["url"]
                }
            }
        }
    ])
}

fn truncate_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...\n[dipotong {} byte]", &s[..end], s.len() - end)
}

fn run_python_sandbox(code: &str, python_bin: &str, timeout_s: f64) -> String {
    let mut child = match Command::new(python_bin)
        .arg("-I")
        .arg("-c")
        .arg(code)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("Error menjalankan `{python_bin}`: {e}"),
    };

    let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.clamp(1.0, 10.0));
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    timed_out = true;
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return format!("Error menunggu proses Python: {e}"),
        }
    }

    if timed_out {
        return format!("TIMEOUT: eksekusi Python dihentikan paksa setelah {:.1}s (anti-infinite-loop).", timeout_s);
    }

    let mut out = String::new();
    let mut err = String::new();
    if let Some(mut s) = child.stdout.take() {
        let _ = s.read_to_string(&mut out);
    }
    if let Some(mut s) = child.stderr.take() {
        let _ = s.read_to_string(&mut err);
    }
    let combined = match (out.trim().is_empty(), err.trim().is_empty()) {
        (false, true) => out.trim().to_string(),
        (true, false) => format!("STDERR:\n{}", err.trim()),
        (false, false) => format!("{}\nSTDERR:\n{}", out.trim(), err.trim()),
        (true, true) => "(tidak ada output stdout)".to_string(),
    };
    truncate_str(&combined, 4096)
}

fn execute_repl_tool(name: &str, args_json: &str, python_bin: &str, timeout_s: f64) -> String {
    let args: serde_json::Value = serde_json::from_str(args_json).unwrap_or_else(|_| serde_json::json!({}));
    match name {
        "read_file" => {
            let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
                return "Error: parameter `path` wajib diisi.".to_string();
            };
            let content = match fs::read_to_string(path) {
                Ok(c) => c,
                Err(e) => return format!("Error membaca `{path}`: {e}"),
            };
            let lines: Vec<&str> = content.lines().collect();
            let start = args
                .get("start_line")
                .and_then(|v| v.as_u64())
                .map(|n| n.saturating_sub(1) as usize)
                .unwrap_or(0)
                .min(lines.len());
            let end = args
                .get("end_line")
                .and_then(|v| v.as_u64())
                .map(|n| (n as usize).min(lines.len()))
                .unwrap_or((start + 120).min(lines.len()))
                .min((start + 120).min(lines.len()));
            let body: String = lines[start..end]
                .iter()
                .enumerate()
                .map(|(i, l)| format!("{}: {}", start + i + 1, l))
                .collect::<Vec<_>>()
                .join("\n");
            truncate_str(&body, 8192)
        }
        "list_dir" => {
            let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
            let entries = match fs::read_dir(Path::new(path)) {
                Ok(rd) => rd,
                Err(e) => return format!("Error membuka direktori `{path}`: {e}"),
            };
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| {
                    let mut n = e.file_name().to_string_lossy().to_string();
                    if e.file_type().map(|t| t.is_dir()).unwrap_or(false) {
                        n.push('/');
                    }
                    n
                })
                .collect();
            names.sort();
            let truncated = names.len() > 60;
            names.truncate(60);
            if truncated {
                names.push("... (dipotong 60 entri pertama)".to_string());
            }
            if names.is_empty() {
                "(direktori kosong)".to_string()
            } else {
                names.join("\n")
            }
        }
        "run_python" => {
            let Some(code) = args.get("code").and_then(|v| v.as_str()) else {
                return "Error: parameter `code` wajib diisi.".to_string();
            };
            run_python_sandbox(code, python_bin, timeout_s)
        }
        "web_search" => {
            let Some(query) = args.get("query").and_then(|v| v.as_str()) else {
                return "Error: parameter `query` wajib diisi.".to_string();
            };
            let lang = args.get("lang").and_then(|v| v.as_str()).unwrap_or("id");
            tool_web_search(query, lang)
        }
        "fetch_url" => {
            let Some(url) = args.get("url").and_then(|v| v.as_str()) else {
                return "Error: parameter `url` wajib diisi.".to_string();
            };
            tool_fetch_url(url)
        }
        other => format!("Error: tool `{other}` tidak tersedia (tersedia: read_file, list_dir, run_python, web_search, fetch_url)."),
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn is_private_or_local_url(url: &str) -> bool {
    let rest = if let Some(r) = url.strip_prefix("https://") {
        r
    } else if let Some(r) = url.strip_prefix("http://") {
        r
    } else {
        return true; // block non-http(s) schemes like file://
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = if authority.starts_with('[') {
        authority.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        authority.split(':').next().unwrap_or("")
    }
    .to_lowercase();

    if host.is_empty()
        || host == "localhost"
        || host.ends_with(".local")
        || host == "::1"
        || host == "0.0.0.0"
        || host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.starts_with("169.254.")
    {
        return true;
    }
    if let Some(after_172) = host.strip_prefix("172.") {
        if let Some(second) = after_172.split('.').next().and_then(|s| s.parse::<u8>().ok()) {
            if (16..=31).contains(&second) {
                return true;
            }
        }
    }
    false
}

fn strip_html_blocks(html: &str, tag: &str) -> String {
    let lower = html.to_lowercase();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(html.len());
    let mut pos = 0usize;
    while let Some(rel_start) = lower[pos..].find(&open) {
        let start = pos + rel_start;
        out.push_str(&html[pos..start]);
        if let Some(rel_end) = lower[start..].find(&close) {
            pos = start + rel_end + close.len();
        } else {
            pos = html.len();
            break;
        }
    }
    out.push_str(&html[pos..]);
    out
}

fn strip_html_to_text(html: &str) -> String {
    let no_script = strip_html_blocks(html, "script");
    let no_style = strip_html_blocks(&no_script, "style");
    let mut no_style = no_style;
    for tag in ["p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "div", "tr"] {
        no_style = no_style.replace(&format!("</{tag}>"), "\n");
    }
    let mut raw = String::with_capacity(no_style.len());
    let mut in_tag = false;
    for ch in no_style.chars() {
        match ch {
            '<' => {
                in_tag = true;
                raw.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => raw.push(ch),
            _ => {}
        }
    }
    let decoded = raw
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    decoded
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn http_web_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(10))
        .user_agent("rusdi-local-agent/0.1")
        .build()
}

fn tool_fetch_url(url: &str) -> String {
    let url = url.trim();
    if is_private_or_local_url(url) {
        return "Error: URL ditolak (hanya mengizinkan http:// atau https:// publik, bukan alamat lokal/privat).".to_string();
    }
    let agent = http_web_agent();
    let resp = match agent.get(url).call() {
        Ok(r) => r,
        Err(e) => return format!("Error mengambil `{url}`: {e}"),
    };
    let ctype = resp.content_type().to_lowercase();
    let mut buf = Vec::new();
    let mut reader = resp.into_reader().take(131_072);
    if let Err(e) = reader.read_to_end(&mut buf) {
        return format!("Error membaca respons `{url}`: {e}");
    }
    let body = String::from_utf8_lossy(&buf).to_string();
    let text = if ctype.contains("html") || body.trim_start().starts_with('<') {
        strip_html_to_text(&body)
    } else {
        body
    };
    if text.trim().is_empty() {
        "(halaman kosong)".to_string()
    } else {
        truncate_str(text.trim(), 4096)
    }
}

fn search_wikipedia(agent: &ureq::Agent, domain: &str, query: &str) -> Result<Vec<(String, String, String)>, String> {
    let api_url = format!(
        "https://{domain}/w/api.php?action=query&list=search&srsearch={}&format=json&srlimit=4",
        url_encode(query)
    );
    let resp = agent.get(&api_url).call().map_err(|e| e.to_string())?;
    let val: serde_json::Value =
        serde_json::from_reader(resp.into_reader()).map_err(|e| e.to_string())?;
    let items = val
        .get("query")
        .and_then(|q| q.get("search"))
        .and_then(|s| s.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for it in items {
        let title = it.get("title").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let raw_snip = it.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
        let snip = strip_html_to_text(raw_snip).replace('\n', " ");
        let page_url = format!("https://{domain}/wiki/{}", url_encode(&title.replace(' ', "_")));
        if !title.is_empty() {
            out.push((title, page_url, snip));
        }
    }
    Ok(out)
}

fn tool_web_search(query: &str, lang: &str) -> String {
    let q = query.trim();
    if q.is_empty() {
        return "Error: `query` tidak boleh kosong.".to_string();
    }
    let agent = http_web_agent();

    if let Ok(tavily_key) = std::env::var("TAVILY_API_KEY") {
        let key = tavily_key.trim();
        if !key.is_empty() {
            let payload = serde_json::json!({
                "api_key": key,
                "query": q,
                "max_results": 4,
                "include_answer": true
            });
            if let Ok(resp) = agent
                .post("https://api.tavily.com/search")
                .set("Content-Type", "application/json")
                .send_string(&payload.to_string())
            {
                if let Ok(val) = serde_json::from_reader::<_, serde_json::Value>(resp.into_reader()) {
                    let mut lines = Vec::new();
                    if let Some(ans) = val.get("answer").and_then(|v| v.as_str()) {
                        if !ans.trim().is_empty() {
                            lines.push(format!("Ringkasan: {}", ans.trim()));
                        }
                    }
                    if let Some(results) = val.get("results").and_then(|v| v.as_array()) {
                        for (i, r) in results.iter().enumerate() {
                            let title = r.get("title").and_then(|v| v.as_str()).unwrap_or("-");
                            let url = r.get("url").and_then(|v| v.as_str()).unwrap_or("-");
                            let content = r.get("content").and_then(|v| v.as_str()).unwrap_or("");
                            lines.push(format!("{}. {}\n   URL: {}\n   {}", i + 1, title, url, content.trim()));
                        }
                    }
                    if !lines.is_empty() {
                        return truncate_str(&lines.join("\n"), 4096);
                    }
                }
            }
        }
    }

    let primary_domain = if lang.eq_ignore_ascii_case("en") {
        "en.wikipedia.org"
    } else {
        "id.wikipedia.org"
    };
    let secondary_domain = if primary_domain == "id.wikipedia.org" {
        "en.wikipedia.org"
    } else {
        "id.wikipedia.org"
    };

    let mut results = match search_wikipedia(&agent, primary_domain, q) {
        Ok(r) => r,
        Err(e) => return format!("Error mencari `{q}`: {e}"),
    };
    if results.is_empty() {
        if let Ok(r2) = search_wikipedia(&agent, secondary_domain, q) {
            results = r2;
        }
    }
    if results.is_empty() {
        return format!("Tidak ditemukan hasil untuk `{q}`.");
    }
    let formatted = results
        .iter()
        .enumerate()
        .map(|(i, (t, u, s))| format!("{}. {}\n   URL: {}\n   {}", i + 1, t, u, s))
        .collect::<Vec<_>>()
        .join("\n");
    truncate_str(&formatted, 4096)
}

/// Keep history[0] (system) and drop oldest user/assistant turns if char budget is exceeded.
/// Returns `true` if at least one older message was removed.
fn trim_history_to_budget(history: &mut Vec<Message>, max_chars: usize) -> bool {
    let total_chars = |h: &[Message]| -> usize { h.iter().map(|m| m.content.len()).sum() };
    let mut trimmed = false;
    while history.len() > 3 && total_chars(history) > max_chars {
        history.remove(1);
        trimmed = true;
    }
    trimmed
}

fn normalized_words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Detect cross-turn echo/parroting: returns true if `candidate` repeats one of the last 3
/// assistant replies verbatim or near-verbatim (Jaccard word similarity >= 0.80).
fn is_near_duplicate_reply(candidate: &str, history: &[Message]) -> bool {
    let cand_norm = candidate.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    if cand_norm.len() < 24 {
        return false;
    }
    let cand_words: HashSet<String> = normalized_words(&cand_norm).into_iter().collect();

    for prev in history.iter().rev().filter(|m| m.role == "assistant").take(3) {
        let prev_norm = prev.content.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        if prev_norm.is_empty() {
            continue;
        }
        if cand_norm == prev_norm {
            return true;
        }
        if cand_words.len() >= 8 {
            let prev_words: HashSet<String> = normalized_words(&prev_norm).into_iter().collect();
            if prev_words.len() >= 8 {
                let inter = cand_words.intersection(&prev_words).count();
                let union = cand_words.union(&prev_words).count();
                if union > 0 && (inter as f64 / union as f64) >= 0.80 {
                    return true;
                }
            }
        }
    }
    false
}

/// Detect and cut runaway repetitive tails (>= 4 consecutive identical blocks of >= 24 bytes).
fn trim_repetition_loop(text: &str) -> String {
    let bytes = text.as_bytes();
    let n = bytes.len();
    if n < 96 {
        return text.to_string();
    }
    let max_period = (n / 4).min(240);
    for period in 24..=max_period {
        let unit = &bytes[n - period..n];
        let mut reps = 1usize;
        let mut pos = n - period;
        while pos >= period && &bytes[pos - period..pos] == unit {
            reps += 1;
            pos -= period;
        }
        if reps >= 4 {
            // Keep one copy of the repeated unit and stop cleanly
            let mut cut = pos + period;
            while cut < n && !text.is_char_boundary(cut) {
                cut += 1;
            }
            return format!(
                "{}\n[dihentikan otomatis: deteksi pengulangan {}x]",
                text[..cut].trim_end(),
                reps
            );
        }
    }
    text.to_string()
}

/// Deteksi intent eksplisit dari pesan user. Model lokal kecil sering tidak mau
/// memanggil tool sendiri (terutama dengan thinking mati), jadi harness memaksa
/// ronde pertama via `tool_choice`. Hanya keyword yang tidak ambigu yang dipaksa.
fn forced_tool_for_intent(input: &str) -> Option<&'static str> {
    let t = input.to_lowercase();
    let explicit_fetch = t.contains("fetch_url")
        || (t.contains("ambil") && (t.contains("http://") || t.contains("https://")));
    if explicit_fetch {
        return Some("fetch_url");
    }
    let explicit_search = t.contains("web_search")
        || t.contains("cari di internet")
        || t.contains("cari informasinya di internet")
        || t.contains("cek di internet")
        || t.contains("search the web")
        || t.contains("search online");
    if explicit_search {
        return Some("web_search");
    }
    let has_local_file_ext = [".csv", ".tsv", ".txt", ".md", ".json", ".toml", ".rs", ".py", ".log"]
        .iter()
        .any(|ext| t.contains(ext));
    let explicit_file = t.contains("read_file")
        || t.contains("baca file")
        || (has_local_file_ext
            && (t.contains("analisis") || t.contains("baca") || t.contains("cek") || t.contains("/")));
    if explicit_file {
        return Some("read_file");
    }
    let explicit_dir = t.contains("list_dir") || t.contains("daftar isi folder") || t.contains("isi folder");
    if explicit_dir {
        return Some("list_dir");
    }
    let explicit_python = t.contains("run_python")
        || ((t.contains("hitung") || t.contains("calculate"))
            && t.chars().filter(|c| c.is_ascii_digit()).count() >= 4);
    if explicit_python {
        return Some("run_python");
    }
    None
}

fn forced_tool_choice(input: &str) -> Option<serde_json::Value> {
    // llama-server (b12676) expects `tool_choice` as a string ("required" / "auto" / "none"),
    // rejecting object-form tool_choice with type_error.302.
    forced_tool_for_intent(input).map(|_| serde_json::Value::String("required".to_string()))
}

/// Lazy Tool Schema: kirim skema 5 tool (~500 token) hanya saat pesan mengarah ke
/// file/folder, eksekusi Python/hitungan, laporan/HTML, atau pencarian web agar prompt eval (`pp`)
/// pada chat biasa jauh lebih cepat.
fn needs_tools_schema(input: &str) -> bool {
    if forced_tool_for_intent(input).is_some() {
        return true;
    }
    let t = input.to_lowercase();
    const CUES: [&str; 48] = [
        "read_file", "list_dir", "run_python", "web_search", "fetch_url",
        "file", "folder", "direktori", "directory", "http://", "https://",
        "internet", "berita", "terbaru", "wikipedia", "url",
        "python", "jalankan", "eksekusi", "verifikasi", "hitung", "calculate",
        "analisis", "analisa", "data",
        "baca", "buat", "tulis", "simpan", "laporan", "dashboard", "html",
        "jadwal", "catatan", "rapat", "cek", "lihat", "lanjut",
        ".csv", ".tsv", ".txt", ".md", ".log", ".rs", ".py", ".json", ".toml", ".html",
    ];
    CUES.iter().any(|k| t.contains(k))
}

/// Fallback parser for Qwen3.5 XML tool calls when `llama-server` emits them in raw `content`:
/// `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>`
/// Supports both single-line and multi-line multi-tool blocks.
fn parse_xml_tool_calls(text: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(fn_start) = rest.find("<function=") {
        let after_fn = &rest[fn_start + "<function=".len()..];
        let Some(name_end) = after_fn.find('>') else {
            break;
        };
        let fn_name = after_fn[..name_end].trim().to_string();
        let body_start = &after_fn[name_end + 1..];
        let Some(fn_close) = body_start.find("</function>") else {
            break;
        };
        let fn_body = &body_start[..fn_close];

        let mut params = serde_json::Map::new();
        let mut p_rest = fn_body;
        while let Some(p_start) = p_rest.find("<parameter=") {
            let after_p = &p_rest[p_start + "<parameter=".len()..];
            let Some(k_end) = after_p.find('>') else {
                break;
            };
            let key = after_p[..k_end].trim().to_string();
            let val_start = &after_p[k_end + 1..];
            let Some(p_close) = val_start.find("</parameter>") else {
                break;
            };
            let raw_val = &val_start[..p_close];
            let val_trimmed = raw_val.trim_matches(|c| c == '\n' || c == '\r');
            let val_clean = if key == "path" || key == "url" || key == "lang" || key == "query" {
                val_trimmed.trim().to_string()
            } else {
                val_trimmed.to_string()
            };
            let json_val = if matches!(key.as_str(), "start_line" | "end_line") {
                val_clean
                    .trim()
                    .parse::<i64>()
                    .map(|n| serde_json::Value::Number(n.into()))
                    .unwrap_or_else(|_| serde_json::Value::String(val_clean))
            } else {
                serde_json::Value::String(val_clean)
            };
            if !key.is_empty() {
                params.insert(key, json_val);
            }
            p_rest = &val_start[p_close + "</parameter>".len()..];
        }

        if !fn_name.is_empty() {
            idx += 1;
            calls.push(ToolCall {
                id: format!("xml_tc_{idx}"),
                kind: "function".to_string(),
                function: ToolFunctionCall {
                    name: fn_name,
                    arguments: serde_json::Value::Object(params).to_string(),
                },
            });
        }
        rest = &body_start[fn_close + "</function>".len()..];
    }

    calls
}

/// Remove any raw `<tool_call>...</tool_call>` or bare `<function=...>...</function>` blocks
/// (including truncated trailing tags) so XML tool markup never leaks to the terminal.
fn strip_xml_tool_calls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let next_tc = rest.find("<tool_call>");
        let next_fn = rest.find("<function=");
        let start = match (next_tc, next_fn) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => {
                out.push_str(rest);
                break;
            }
        };
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        if after.starts_with("<tool_call>") {
            if let Some(end) = after.find("</tool_call>") {
                rest = &after[end + "</tool_call>".len()..];
            } else {
                break; // truncated trailing <tool_call>
            }
        } else if let Some(end) = after.find("</function>") {
            rest = &after[end + "</function>".len()..];
        } else {
            break;
        }
    }
    out.trim().to_string()
}

/// Live streaming filter that immediately emits normal text with zero lag,
/// but suppresses stdout the moment `<tool_call>` or `<function=` appears
/// (even when split across SSE token chunks).
struct StreamGuard {
    pending: String,
    suppressed: bool,
}

impl StreamGuard {
    fn new() -> Self {
        Self {
            pending: String::new(),
            suppressed: false,
        }
    }

    fn push(&mut self, chunk: &str) -> String {
        if self.suppressed {
            return String::new();
        }
        self.pending.push_str(chunk);
        const TAGS: [&str; 2] = ["<tool_call>", "<function="];
        if let Some(pos) = TAGS.iter().filter_map(|t| self.pending.find(t)).min() {
            let safe = self.pending[..pos].to_string();
            self.pending.clear();
            self.suppressed = true;
            return safe;
        }
        // Hold back only a possible partial prefix of `<tool_call>` or `<function=` starting at the last `<`
        if let Some(lt) = self.pending.rfind('<') {
            let tail = &self.pending[lt..];
            let could_match = TAGS.iter().any(|t| t.starts_with(tail));
            if could_match {
                let safe = self.pending[..lt].to_string();
                let keep = tail.to_string();
                self.pending = keep;
                return safe;
            }
        }
        std::mem::take(&mut self.pending)
    }

    fn finish(&mut self) -> String {
        if self.suppressed {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

fn handle_chat_turn(input: &str, state: &mut ReplState, agent: &ureq::Agent) {
    if state.initial_context.is_none() {
        state.initial_context = Some(compact_anchor(input, MAX_INITIAL_CONTEXT_CHARS));
    }
    state.history.push(Message::text("user", input));
    if trim_history_to_budget(&mut state.history, MAX_HISTORY_CHARS) {
        state.history_trimmed = true;
    }

    let turn_num = state.user_turn_count();
    let remind_context = turn_num >= CONTEXT_REMINDER_INTERVAL
        && (turn_num % CONTEXT_REMINDER_INTERVAL == 0 || state.history_trimmed);

    let enable_thinking = state.cfg.mode == "plain" || state.cfg.mode == "plan";
    let matched_ex = select_repl_exemplar(input, &state.exemplars);
    let is_4b = state.cfg.model.to_lowercase().contains("4b");
    let chat_temp = if state.cfg.temperature <= 0.16 {
        if matched_ex.is_some() || is_4b {
            0.15
        } else {
            0.45
        }
    } else {
        state.cfg.temperature
    };
    let mut turn_messages = build_turn_messages(
        &state.history,
        matched_ex,
        state.initial_context.as_deref(),
        remind_context,
    );
    let use_tools = state.session_used_tools || needs_tools_schema(input);
    let tools = if use_tools { Some(repl_tools_schema()) } else { None };

    let no_color = state.no_color;
    let agent_name = state.agent_name.clone();
    let model_name = state.cfg.model.clone();

    let spawn_spinner = |label: String| -> (std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>) {
        let (tx, rx) = std::sync::mpsc::channel();
        let ag = agent_name.clone();
        let md = model_name.clone();
        let handle = std::thread::spawn(move || {
            use std::io::Write;
            let frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let t0 = Instant::now();
            let mut idx = 0;
            while rx.try_recv().is_err() {
                let elapsed = t0.elapsed().as_secs_f32();
                if no_color {
                    eprint!("\r{} {} [{}]... ({:.1}s)\x1b[K", ag, label, md, elapsed);
                } else {
                    eprint!(
                        "\r\x1b[1;36m{}\x1b[0m \x1b[1m{}\x1b[0m \x1b[2m{} [{}]... ({:.1}s)\x1b[0m\x1b[K",
                        frames[idx % frames.len()],
                        ag,
                        label,
                        md,
                        elapsed
                    );
                }
                let _ = std::io::stderr().flush();
                std::thread::sleep(Duration::from_millis(80));
                idx += 1;
            }
            eprint!("\r\x1b[2K");
            let _ = std::io::stderr().flush();
        });
        (tx, handle)
    };

    let print_tool_line = |line: &str| {
        if no_color {
            println!("  {line}");
        } else {
            println!("  \x1b[2;36m{line}\x1b[0m");
        }
    };

    let mut seen_calls: HashSet<(String, String)> = HashSet::new();
    let mut total_tokens: u64 = 0;
    let mut total_elapsed: f64 = 0.0;
    let mut last_tps: f64 = 0.0;
    let mut final_res: Result<String, String> = Err("Tidak ada respons dari LLM".to_string());
    let mut already_streamed = false;

    for round in 0..=MAX_TOOL_ROUNDS {
        let allow_tools = use_tools && round < MAX_TOOL_ROUNDS;
        let tools_arg = if allow_tools { tools.as_ref() } else { None };
        let forced = if round == 0 && allow_tools {
            forced_tool_choice(input)
        } else {
            None
        };

        let mut spinner: Option<(std::sync::mpsc::Sender<()>, std::thread::JoinHandle<()>)> =
            Some(spawn_spinner(if round == 0 {
                "sedang berpikir".to_string()
            } else {
                format!("memproses hasil tool (ronde {})", round + 1)
            }));
        let mut streamed_this_round = false;
        let mut guard = StreamGuard::new();

        let first_try = chat_complete_with_tools_stream(
            agent,
            &state.cfg,
            &turn_messages,
            chat_temp,
            enable_thinking,
            tools_arg,
            forced.as_ref(),
            |chunk: &str| {
                let emit = guard.push(chunk);
                if emit.is_empty() {
                    return;
                }
                use std::io::Write;
                if let Some((tx, h)) = spinner.take() {
                    let _ = tx.send(());
                    let _ = h.join();
                }
                if !streamed_this_round {
                    println!();
                    streamed_this_round = true;
                }
                print!("{emit}");
                let _ = std::io::stdout().flush();
            },
        );
        let completion = match first_try {
            Ok(out) => Ok(out),
            Err(e) if e.contains("Failed to parse tool call arguments") || e.contains("HTTP 500") => {
                if let Some((tx, h)) = spinner.take() {
                    let _ = tx.send(());
                    let _ = h.join();
                }
                print_tool_line("[anti-loop] argumen tool terpotong (HTTP 500 / ctx penuh) -> retry lebih ringkas");
                trim_history_to_budget(&mut turn_messages, MAX_HISTORY_CHARS);
                turn_messages.push(Message::text(
                    "user",
                    "[Sistem: panggilan tool sebelumnya terpotong karena terlalu panjang atau mendekati batas ctx 8192. Kerjakan SATU langkah saja dulu dengan kode Python SANGAT RINGKAS (maks 35 baris, CSS minimalis, tanpa komentar panjang).]",
                ));
                guard = StreamGuard::new();
                spinner = Some(spawn_spinner("retry lebih ringkas".to_string()));
                let retry1 = chat_complete_with_tools_stream(
                    agent,
                    &state.cfg,
                    &turn_messages,
                    chat_temp,
                    false,
                    tools_arg,
                    None,
                    |chunk: &str| {
                        let emit = guard.push(chunk);
                        if emit.is_empty() {
                            return;
                        }
                        use std::io::Write;
                        if let Some((tx, h)) = spinner.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        if !streamed_this_round {
                            println!();
                            streamed_this_round = true;
                        }
                        print!("{emit}");
                        let _ = std::io::stdout().flush();
                    },
                );
                match retry1 {
                    Ok(out) => Ok(out),
                    Err(e2) if e2.contains("Failed to parse tool call arguments") || e2.contains("HTTP 500") => {
                        if let Some((tx, h)) = spinner.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        print_tool_line("[anti-loop] retry tool tetap terpotong -> lanjut jawaban langsung tanpa tool");
                        guard = StreamGuard::new();
                        spinner = Some(spawn_spinner("menyusun jawaban ringkas".to_string()));
                        chat_complete_with_tools_stream(
                            agent,
                            &state.cfg,
                            &turn_messages,
                            chat_temp,
                            false,
                            None,
                            None,
                            |chunk: &str| {
                                let emit = guard.push(chunk);
                                if emit.is_empty() {
                                    return;
                                }
                                use std::io::Write;
                                if let Some((tx, h)) = spinner.take() {
                                    let _ = tx.send(());
                                    let _ = h.join();
                                }
                                if !streamed_this_round {
                                    println!();
                                    streamed_this_round = true;
                                }
                                print!("{emit}");
                                let _ = std::io::stdout().flush();
                            },
                        )
                    }
                    Err(e2) => Err(e2),
                }
            }
            Err(_e) if forced.is_some() => {
                if let Some((tx, h)) = spinner.take() {
                    let _ = tx.send(());
                    let _ = h.join();
                }
                print_tool_line("[tool] tool_choice ditolak server, retry tanpa paksa");
                guard = StreamGuard::new();
                spinner = Some(spawn_spinner("sedang berpikir".to_string()));
                chat_complete_with_tools_stream(
                    agent,
                    &state.cfg,
                    &turn_messages,
                    chat_temp,
                    enable_thinking,
                    tools_arg,
                    None,
                    |chunk: &str| {
                        let emit = guard.push(chunk);
                        if emit.is_empty() {
                            return;
                        }
                        use std::io::Write;
                        if let Some((tx, h)) = spinner.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        if !streamed_this_round {
                            println!();
                            streamed_this_round = true;
                        }
                        print!("{emit}");
                        let _ = std::io::stdout().flush();
                    },
                )
            }
            Err(e) => Err(e),
        };

        let tail_emit = guard.finish();
        if !tail_emit.is_empty() {
            use std::io::Write;
            if let Some((tx, h)) = spinner.take() {
                let _ = tx.send(());
                let _ = h.join();
            }
            if !streamed_this_round {
                println!();
                streamed_this_round = true;
            }
            print!("{tail_emit}");
            let _ = std::io::stdout().flush();
        }
        if let Some((tx, h)) = spinner.take() {
            let _ = tx.send(());
            let _ = h.join();
        }
        if streamed_this_round {
            println!();
        }

        match completion {
            Ok(out) => {
                total_tokens += out.tokens;
                total_elapsed += out.elapsed_s;
                last_tps = out.tps;

                // Fallback XML tool-call recovery if llama-server leaked `<tool_call><function=...>` in content
                let mut effective_tool_calls = out.tool_calls;
                if effective_tool_calls.is_empty()
                    && allow_tools
                    && (out.full_text.contains("<tool_call>") || out.full_text.contains("<function="))
                {
                    let parsed = parse_xml_tool_calls(&out.full_text);
                    if !parsed.is_empty() {
                        print_tool_line(&format!(
                            "[tool-fallback] menangkap {} panggilan <tool_call> XML",
                            parsed.len()
                        ));
                        effective_tool_calls = parsed;
                    }
                }

                if effective_tool_calls.is_empty() || !allow_tools {
                    let raw_clean = strip_xml_tool_calls(&out.full_text);
                    let mut clean = if !find_raw_latex_tokens(&raw_clean).is_empty() {
                        sanitize_latex_prose(&raw_clean)
                    } else {
                        raw_clean
                    };
                    clean = trim_repetition_loop(&clean);
                    already_streamed = streamed_this_round && !guard.suppressed;

                    // If final round only emitted raw `<tool_call>` (empty after stripping), force one clean text summary
                    if clean.trim().is_empty() && (out.full_text.contains("<tool_call>") || out.full_text.contains("<function=")) {
                        print_tool_line("[anti-loop] menyusun ringkasan akhir tanpa tag <tool_call>");
                        turn_messages.push(Message::text(
                            "user",
                            "[Sistem: semua ronde tool selesai. Berikan ringkasan hasil akhir dalam teks biasa yang rapi; DILARANG menulis tag <tool_call> atau <function=>.]",
                        ));
                        let mut sum_spin = Some(spawn_spinner("menyusun ringkasan akhir".to_string()));
                        let mut sum_guard = StreamGuard::new();
                        let mut sum_streamed = false;
                        let sum_res = chat_complete_with_tools_stream(
                            agent,
                            &state.cfg,
                            &turn_messages,
                            chat_temp,
                            false,
                            None,
                            None,
                            |chunk: &str| {
                                let emit = sum_guard.push(chunk);
                                if emit.is_empty() {
                                    return;
                                }
                                use std::io::Write;
                                if let Some((tx, h)) = sum_spin.take() {
                                    let _ = tx.send(());
                                    let _ = h.join();
                                }
                                if !sum_streamed {
                                    println!();
                                    sum_streamed = true;
                                }
                                print!("{emit}");
                                let _ = std::io::stdout().flush();
                            },
                        );
                        let sum_tail = sum_guard.finish();
                        if !sum_tail.is_empty() {
                            use std::io::Write;
                            if let Some((tx, h)) = sum_spin.take() {
                                let _ = tx.send(());
                                let _ = h.join();
                            }
                            if !sum_streamed {
                                println!();
                                sum_streamed = true;
                            }
                            print!("{sum_tail}");
                            let _ = std::io::stdout().flush();
                        }
                        if let Some((tx, h)) = sum_spin.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        if sum_streamed {
                            println!();
                        }
                        if let Ok(out_sum) = sum_res {
                            total_tokens += out_sum.tokens;
                            total_elapsed += out_sum.elapsed_s;
                            last_tps = out_sum.tps;
                            let sc = strip_xml_tool_calls(&out_sum.full_text);
                            clean = trim_repetition_loop(&sanitize_latex_prose(&sc));
                            already_streamed = sum_streamed && !sum_guard.suppressed;
                        }
                    }

                    if is_near_duplicate_reply(&clean, &state.history) {
                        print_tool_line("[anti-loop] jawaban duplikat lintas-chat terdeteksi -> regenerasi dengan pengingat konteks");
                        if let Some(last_user) = turn_messages.iter_mut().rev().find(|m| m.role == "user") {
                            let ctx_note = state
                                .initial_context
                                .as_deref()
                                .map(|c| format!(" Konteks awal pengguna: \"{c}\"."))
                                .unwrap_or_default();
                            last_user.content.push_str(&format!(
                                "\n\n[PERINGATAN ANTI-LOOP: Jawabanmu barusan sama persis dengan chat sebelumnya.{ctx_note} Permintaan terbaru ini BERBEDA — berikan jawaban BARU yang spesifik menjawab permintaan terakhir tanpa menyalin jawaban lama.]"
                            ));
                        }
                        let retry_temp = (chat_temp + 0.35).min(0.65);
                        let mut retry_spin = Some(spawn_spinner("regenerasi jawaban baru".to_string()));
                        let mut retry_streamed = false;
                        let mut on_retry_delta = |chunk: &str| {
                            use std::io::Write;
                            if let Some((tx, h)) = retry_spin.take() {
                                let _ = tx.send(());
                                let _ = h.join();
                            }
                            if !retry_streamed {
                                println!();
                                retry_streamed = true;
                            }
                            print!("{chunk}");
                            let _ = std::io::stdout().flush();
                        };
                        let retry_res = chat_complete_with_tools_stream(
                            agent,
                            &state.cfg,
                            &turn_messages,
                            retry_temp,
                            false,
                            None,
                            None,
                            &mut on_retry_delta,
                        );
                        if let Some((tx, h)) = retry_spin.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        if retry_streamed {
                            println!();
                        }
                        if let Ok(out_retry) = retry_res {
                            total_tokens += out_retry.tokens;
                            total_elapsed += out_retry.elapsed_s;
                            last_tps = out_retry.tps;
                            let mut retry_clean = strip_xml_tool_calls(&out_retry.full_text);
                            if !find_raw_latex_tokens(&retry_clean).is_empty() {
                                retry_clean = sanitize_latex_prose(&retry_clean);
                            }
                            retry_clean = trim_repetition_loop(&retry_clean);
                            if !retry_clean.trim().is_empty() {
                                clean = retry_clean;
                                already_streamed = retry_streamed;
                            }
                        }
                    }
                    final_res = Ok(clean);
                    break;
                }

                // Mark session as tool-active so follow-up turns (Chat 2+) keep tools enabled
                state.session_used_tools = true;

                // Append assistant tool-call message. Content dikosongkan: full_text
                // berisi <think>...</think> atau <tool_call> yang membuat template server bingung di
                // ronde berikutnya.
                turn_messages.push(Message {
                    role: "assistant".to_string(),
                    content: String::new(),
                    tool_calls: Some(effective_tool_calls.clone()),
                    tool_call_id: None,
                });

                let mut duplicate_hit = false;
                for tc in &effective_tool_calls {
                    let norm_args = tc.function.arguments.trim().to_string();
                    let sig = (tc.function.name.clone(), norm_args.clone());
                    let tool_output = if !seen_calls.insert(sig) {
                        duplicate_hit = true;
                        print_tool_line(&format!("[anti-loop] {} dipanggil berulang -> dihentikan", tc.function.name));
                        "Error (anti-loop): tool dan argumen yang sama sudah dipanggil sebelumnya. Langsung berikan jawaban final kepada pengguna.".to_string()
                    } else {
                        let res = execute_repl_tool(
                            &tc.function.name,
                            &norm_args,
                            &state.cfg.python_bin,
                            state.cfg.test_timeout_s,
                        );
                        let preview: String = res.lines().next().unwrap_or("").chars().take(60).collect();
                        print_tool_line(&format!("[tool] {} -> {}", tc.function.name, preview));
                        res
                    };
                    turn_messages.push(Message {
                        role: "tool".to_string(),
                        content: tool_output,
                        tool_calls: None,
                        tool_call_id: Some(tc.id.clone()),
                    });
                }

                if duplicate_hit {
                    let mut fin_spin = Some(spawn_spinner("menyusun jawaban akhir".to_string()));
                    let mut fin_streamed = false;
                    let mut on_fin_delta = |chunk: &str| {
                        use std::io::Write;
                        if let Some((tx, h)) = fin_spin.take() {
                            let _ = tx.send(());
                            let _ = h.join();
                        }
                        if !fin_streamed {
                            println!();
                            fin_streamed = true;
                        }
                        print!("{chunk}");
                        let _ = std::io::stdout().flush();
                    };
                    let fin_res = chat_complete_with_tools_stream(
                        agent,
                        &state.cfg,
                        &turn_messages,
                        chat_temp,
                        false,
                        None,
                        None,
                        &mut on_fin_delta,
                    );
                    if let Some((tx, h)) = fin_spin.take() {
                        let _ = tx.send(());
                        let _ = h.join();
                    }
                    if fin_streamed {
                        println!();
                    }
                    match fin_res {
                        Ok(out2) => {
                            total_tokens += out2.tokens;
                            total_elapsed += out2.elapsed_s;
                            last_tps = out2.tps;
                            let mut clean = if !find_raw_latex_tokens(&out2.full_text).is_empty() {
                                sanitize_latex_prose(&out2.full_text)
                            } else {
                                out2.full_text
                            };
                            clean = trim_repetition_loop(&clean);
                            already_streamed = fin_streamed;
                            final_res = Ok(clean);
                        }
                        Err(e) => final_res = Err(e),
                    }
                    break;
                }
            }
            Err(e) => {
                final_res = Err(e);
                break;
            }
        }
    }

    match final_res {
        Ok(text) => {
            if !already_streamed {
                println!("\n{}", text.trim());
            }
            if state.no_color {
                println!(
                    "[{} tok | {:.2} t/s | {:.1}s]\n",
                    total_tokens, last_tps, total_elapsed
                );
            } else {
                println!(
                    "\x1b[2m[{} tok | {:.2} t/s | {:.1}s]\x1b[0m\n",
                    total_tokens, last_tps, total_elapsed
                );
            }
            state.history.push(Message::text("assistant", text));
        }
        Err(e) => {
            state.history.pop(); // Roll back failed user turn
            eprintln!("Gagal menghubungi LLM: {e}\n");
        }
    }
}

pub fn run_repl(state: &mut ReplState, agent: &ureq::Agent) {
    let commands = core_commands();
    print_banner(state);

    let mut input_history: Vec<String> = Vec::new();
    loop {
        let ro_tag = if state.active_mode_info().is_some_and(|m| m.read_only) {
            "*ro"
        } else {
            ""
        };
        let prompt_plain = format!("{} [{}{ro_tag}]> ", state.agent_name, state.cfg.mode);
        let prompt_styled = format!(
            "\x1b[1;32m{}\x1b[0m \x1b[36m[{}{ro_tag}]\x1b[0m\x1b[1;32m>\x1b[0m ",
            state.agent_name, state.cfg.mode
        );

        let active_mode = state.cfg.mode.clone();
        let modes_snap = state.modes.clone();
        let active_model = state.cfg.model.clone();
        let models_snap = state.models.clone();
        let outcome = read_interactive_line(
            &prompt_plain,
            &prompt_styled,
            |txt| build_slash_options(txt, &active_mode, &modes_snap, &active_model, &models_snap),
            &input_history,
            state.no_color,
        );

        let raw = match outcome {
            ReadOutcome::Line(s) => s,
            ReadOutcome::Eof | ReadOutcome::Interrupt => {
                println!("Sampai jumpa dari `{}`!", state.agent_name);
                break;
            }
        };

        let input = raw.trim();
        if input.is_empty() {
            continue;
        }
        if input_history.last().map(String::as_str) != Some(input) {
            input_history.push(input.to_string());
        }

        if input.starts_with('/') {
            let (ctrl, msg) = dispatch_slash(input, state, agent, &commands);
            if !msg.is_empty() {
                println!("{msg}\n");
            }
            if ctrl == LoopControl::Exit {
                break;
            }
        } else {
            handle_chat_turn(input, state, agent);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_ui::{KeyEvent, PromptState, render_frame};
    use crate::solver::build_http_agent;

    fn dummy_state() -> ReplState {
        ReplState::new(
            "rusdi",
            SolverConfig {
                api_url: "http://127.0.0.1:8081/v1/chat/completions".into(),
                model: "Qwen3.5-9B".into(),
                api_key: None,
                python_bin: "python3".into(),
                mode: "smart".into(),
                max_iters: 3,
                temperature: 0.15,
                max_tokens: 768,
                test_timeout_s: 5.0,
            },
            true,
        )
    }

    #[test]
    fn slash_help_lists_all_core_commands() {
        let mut st = dummy_state();
        let agent = build_http_agent();
        let cmds = core_commands();
        let (ctrl, out) = dispatch_slash("/help", &mut st, &agent, &cmds);
        assert_eq!(ctrl, LoopControl::Continue);
        for expected in [
            "/plan", "/build", "/orkes", "/mode", "/modes", "/help", "/status", "/model", "/clear",
            "/exit",
        ] {
            assert!(out.contains(expected), "missing {expected} in:\n{out}");
        }
    }

    #[test]
    fn slash_model_and_mode_update_state() {
        let mut st = dummy_state();
        let agent = build_http_agent();
        let cmds = core_commands();

        // /model without args lists available models
        let (_, list_out) = dispatch_slash("/model", &mut st, &agent, &cmds);
        assert!(list_out.contains("Qwen3.5-4B"));
        assert!(list_out.contains("Qwen3.5-9B"));

        // /model with fuzzy shortcut '4b'
        let (_, m4b) = dispatch_slash("/model 4b", &mut st, &agent, &cmds);
        assert!(m4b.contains("Qwen3.5-4B"));
        assert_eq!(st.cfg.model, "Qwen3.5-4B");

        // Regression test: /model Qwen3.5-4B-Distill must NOT fall back to Qwen3.5-4B
        let (_, mdst) = dispatch_slash("/model Qwen3.5-4B-Distill", &mut st, &agent, &cmds);
        assert!(mdst.contains("Qwen3.5-4B-Distill"));
        assert_eq!(st.cfg.model, "Qwen3.5-4B-Distill");

        let (_, mdst2) = dispatch_slash("/model distill", &mut st, &agent, &cmds);
        assert!(mdst2.contains("Qwen3.5-4B-Distill"));
        assert_eq!(st.cfg.model, "Qwen3.5-4B-Distill");

        // /model with explicit name
        let (_, m_out) = dispatch_slash("/model Qwen3.5-14B", &mut st, &agent, &cmds);
        assert!(m_out.contains("Qwen3.5-14B"));
        assert_eq!(st.cfg.model, "Qwen3.5-14B");

        let (_, md_out) = dispatch_slash("/mode plain", &mut st, &agent, &cmds);
        assert!(md_out.contains("plain"));
        assert_eq!(st.cfg.mode, "plain");

        let (_, bad) = dispatch_slash("/mode turbo", &mut st, &agent, &cmds);
        assert!(bad.contains("Error"));
        assert_eq!(st.cfg.mode, "plain");
    }

    #[test]
    fn slash_plan_build_orkes_and_custom_mode() {
        let mut st = dummy_state();
        let agent = build_http_agent();
        let cmds = core_commands();

        let (_, out_plan) = dispatch_slash("/plan", &mut st, &agent, &cmds);
        assert_eq!(st.cfg.mode, "plan");
        assert!(out_plan.contains("read-only"));
        assert!(st.history[0].content.contains("PLAN"));

        let (_, out_build) = dispatch_slash("/build", &mut st, &agent, &cmds);
        assert_eq!(st.cfg.mode, "build");
        assert!(out_build.contains("build"));

        let (_, out_orkes) = dispatch_slash("/orkes", &mut st, &agent, &cmds);
        assert_eq!(st.cfg.mode, "orkes");
        assert!(out_orkes.contains("orkes"));
        assert!(st.history[0].content.contains("ORKES"));

        let (_, out_custom) = dispatch_slash(
            "/mode create reviewer Audit keamanan kode",
            &mut st,
            &agent,
            &cmds,
        );
        assert_eq!(st.cfg.mode, "reviewer");
        assert!(out_custom.contains("reviewer"));

        let (_, list_out) = dispatch_slash("/modes", &mut st, &agent, &cmds);
        for m in ["plan", "build", "orkes", "reviewer"] {
            assert!(list_out.contains(m), "missing mode {m} in:\n{list_out}");
        }
    }

    #[test]
    fn slash_clear_and_exit_work() {
        let mut st = dummy_state();
        st.history.push(Message::text("user", "hi"));
        let agent = build_http_agent();
        let cmds = core_commands();

        dispatch_slash("/clear", &mut st, &agent, &cmds);
        assert_eq!(st.history.len(), 1);

        let (ctrl, _) = dispatch_slash("/exit", &mut st, &agent, &cmds);
        assert_eq!(ctrl, LoopControl::Exit);

        let (ctrl_u, out_u) = dispatch_slash("/ngawur", &mut st, &agent, &cmds);
        assert_eq!(ctrl_u, LoopControl::Continue);
        assert!(out_u.contains("tidak dikenal"));
    }

    #[test]
    fn live_slash_dropdown_opens_on_single_slash_and_navigates() {
        let modes = builtin_modes();
        let models = vec![
            "Qwen3.5-4B".to_string(),
            "Qwen3.5-9B".to_string(),
        ];
        let get_opts = |t: &str| build_slash_options(t, "build", &modes, "Qwen3.5-4B", &models);
        let mut ps = PromptState::new(&[]);

        // Single '/' opens menu immediately
        assert_eq!(ps.handle_key(KeyEvent::Char('/'), &get_opts), None);
        assert!(ps.menu_open());
        let cmds: Vec<&str> = ps.options.iter().map(|o| o.command.as_str()).collect();
        assert_eq!(&cmds[..4], &["/plan", "/build", "/orkes", "/mode"]);

        let frame = render_frame("rusdi [build]> ", "rusdi [build]> ", &mut ps, 90, 24, false);
        assert!(frame.contains("/plan") && frame.contains("/orkes") && frame.contains("❯"));

        // Down twice -> /orkes -> Enter selects /orkes immediately
        assert_eq!(ps.handle_key(KeyEvent::Down, &get_opts), None);
        assert_eq!(ps.handle_key(KeyEvent::Down, &get_opts), None);
        assert_eq!(
            ps.handle_key(KeyEvent::Enter, &get_opts),
            Some(ReadOutcome::Line("/orkes".to_string()))
        );

        // Selecting /mode expands to '/mode ' and opens sub-menu
        let mut ps2 = PromptState::new(&[]);
        for ch in "/mode".chars() {
            assert_eq!(ps2.handle_key(KeyEvent::Char(ch), &get_opts), None);
        }
        assert_eq!(ps2.handle_key(KeyEvent::Enter, &get_opts), None);
        assert_eq!(ps2.text(), "/mode ");
        let sub: Vec<&str> = ps2.options.iter().map(|o| o.command.as_str()).collect();
        assert!(sub.contains(&"/mode plan"));
        assert!(sub.contains(&"/mode build"));
        assert!(sub.contains(&"/mode orkes"));

        // Typing /model immediately surfaces the 2 model options directly by name
        let opts_model = get_opts("/model");
        let model_cmds: Vec<&str> = opts_model.iter().map(|o| o.command.as_str()).collect();
        assert_eq!(model_cmds, vec!["Qwen3.5-4B", "Qwen3.5-9B"]);

        // Selecting /model surfaces the 2 model options in options list
        let mut ps3 = PromptState::new(&[]);
        for ch in "/model".chars() {
            assert_eq!(ps3.handle_key(KeyEvent::Char(ch), &get_opts), None);
        }
        assert_eq!(ps3.text(), "/model");
        let sub_models: Vec<&str> = ps3.options.iter().map(|o| o.command.as_str()).collect();
        assert!(sub_models.contains(&"Qwen3.5-4B"));
        assert!(sub_models.contains(&"Qwen3.5-9B"));
    }

    #[test]
    fn repl_exemplars_match_and_inject_without_mutating_history() {
        let exs = load_repl_exemplars();
        assert!(exs.len() >= 6, "embedded exemplars should load");

        let coin = select_repl_exemplar(
            "Tiga pedagang membawa koin emas, lalu memberi hingga 2 kali lipat. Berapa koin awal?",
            &exs,
        );
        assert_eq!(coin.map(|e| e.id.as_str()), Some("ex_reverse_conservation"));

        let phys = select_repl_exemplar(
            "Mobil bergerak dengan kecepatan awal 10 m/s dan percepatan 4 m/s^2, hitung jarak",
            &exs,
        );
        assert_eq!(phys.map(|e| e.id.as_str()), Some("ex_physics_kinematics_energy"));

        assert!(select_repl_exemplar("halo apa kabar", &exs).is_none());

        let mut st = dummy_state();
        st.history.push(Message::text("user", "Berapa koin awal?"));
        let orig_sys = st.history[0].content.clone();
        let turn_msgs = build_turn_messages(&st.history, coin, None, false);
        // System prompt stays untouched (KV-cache friendly); hint attaches only to last user message copy
        assert_eq!(turn_msgs[0].content, orig_sys);
        assert!(turn_msgs.last().unwrap().content.contains("Total koin T selalu kekal"));
        assert!(!st.history.last().unwrap().content.contains("Total koin T"));
    }

    #[test]
    fn raw_latex_detector_flags_latex_and_passes_ascii() {
        assert!(!find_raw_latex_tokens(r"Andi: \boxed{39}").is_empty());
        assert!(!find_raw_latex_tokens(r"v = u + a \times t").is_empty());
        assert!(!find_raw_latex_tokens(r"$$s = \frac{1}{2}at^2$$").is_empty());
        assert!(!find_raw_latex_tokens("Total = $24 + 24 = 48$").is_empty());
        assert!(find_raw_latex_tokens("v = u + a*t = 34 m/s, s = 0.5*a*t^2 = 132 m").is_empty());
        assert!(find_raw_latex_tokens("echo $HOME and $USER").is_empty());
        assert!(find_raw_latex_tokens("```bash\necho $a+$b\n```").is_empty());

        let cleaned = sanitize_latex_prose(
            "Andi = $\\boxed{39}$, $v = 21 \\times 2 = 42$, $$H = \\frac{900}{20}$$\n```bash\necho $a+$b\n```",
        );
        assert_eq!(
            cleaned,
            "Andi = 39, v = 21 * 2 = 42, H = (900)/(20)\n```bash\necho $a+$b\n```"
        );
    }

    #[test]
    fn repl_tools_execute_python_files_and_block_shell_and_infinite_loop() {
        // Exact Python calculation
        let calc = execute_repl_tool("run_python", r#"{"code":"print(98765 * 43210)"}"#, "python3", 3.0);
        assert_eq!(calc, "4267635650");

        // Infinite loop in Python must be killed cleanly by watchdog
        let inf = execute_repl_tool("run_python", r#"{"code":"while True: pass"}"#, "python3", 1.0);
        assert!(inf.contains("TIMEOUT"), "expected timeout, got: {inf}");

        // Shell tool must NOT be exposed
        let no_shell = execute_repl_tool("run_shell", r#"{"cmd":"ls"}"#, "python3", 3.0);
        assert!(no_shell.contains("tidak tersedia"), "got: {no_shell}");

        // list_dir and read_file error path
        let dir_out = execute_repl_tool("list_dir", r#"{"path":"."}"#, "python3", 3.0);
        assert!(dir_out.contains("Cargo.toml"), "expected Cargo.toml in:\n{dir_out}");
        let missing = execute_repl_tool("read_file", r#"{"path":"/nonexistent_rusdi_file_xyz"}"#, "python3", 3.0);
        assert!(missing.contains("Error membaca"));
    }

    #[test]
    fn anti_loop_repetition_and_history_budget_guards_work() {
        let normal = "Hasil akhir: v = 34 m/s, s = 132 m.";
        assert_eq!(trim_repetition_loop(normal), normal);

        let chunk = "Langkah ulang yang sama persis.\n";
        let looped = format!("Pembuka.\n{}", chunk.repeat(6));
        let cut = trim_repetition_loop(&looped);
        assert!(cut.contains("dihentikan otomatis: deteksi pengulangan 6x"), "got: {cut}");
        assert!(cut.len() < looped.len());

        let mut h = vec![
            Message::text("system", "SYS"),
            Message::text("user", "a".repeat(100)),
            Message::text("assistant", "b".repeat(100)),
            Message::text("user", "c".repeat(100)),
            Message::text("assistant", "d".repeat(100)),
        ];
        let trimmed = trim_history_to_budget(&mut h, 250);
        assert!(trimmed);
        assert_eq!(h[0].role, "system");
        assert!(h.len() <= 3);
        assert_eq!(h.last().unwrap().content, "d".repeat(100));
    }

    #[test]
    fn context_anchor_reminder_and_cross_turn_duplicate_guard_work() {
        let mut st = dummy_state();
        let anchor = compact_anchor("Buat aplikasi kasir CLI pakai Rust untuk toko buku", MAX_INITIAL_CONTEXT_CHARS);
        st.initial_context = Some(anchor.clone());
        st.history.push(Message::text("user", "Buat struktur struct Produk dulu"));
        st.history.push(Message::text(
            "assistant",
            "Berikut struct Produk di Rust dengan field nama, harga, dan stok untuk aplikasi kasir toko buku.",
        ));
        st.history.push(Message::text("user", "Sekarang buat fungsi hitung diskon member"));

        // When remind_context=true, anchor attaches only to the latest user copy without mutating system prompt or stored history
        let orig_sys = st.history[0].content.clone();
        let msgs = build_turn_messages(&st.history, None, st.initial_context.as_deref(), true);
        assert_eq!(msgs[0].content, orig_sys);
        let last = &msgs.last().unwrap().content;
        assert!(last.contains("Pengingat konteks awal pengguna"));
        assert!(last.contains("toko buku"));
        assert!(last.contains("JANGAN menyalin/mengulang"));
        assert!(!st.history.last().unwrap().content.contains("Pengingat konteks awal"));

        // Cross-turn duplicate guard catches exact & near-verbatim echoes on same theme
        assert!(is_near_duplicate_reply(
            "Berikut struct Produk di Rust dengan field nama, harga, dan stok untuk aplikasi kasir toko buku.",
            &st.history
        ));
        assert!(is_near_duplicate_reply(
            "Berikut struct Produk di Rust dengan field nama, harga, dan stok untuk kasir toko buku!",
            &st.history
        ));
        // Genuinely different answer on same theme must NOT be flagged
        assert!(!is_near_duplicate_reply(
            "Untuk diskon member 10%, gunakan fungsi hitung_diskon(total: u64) -> u64 { total * 90 / 100 }.",
            &st.history
        ));

        // /clear must reset initial_context and history_trimmed
        st.history_trimmed = true;
        let agent = ureq::agent();
        let _ = cmd_clear("", &mut st, &agent);
        assert!(st.initial_context.is_none());
        assert!(!st.history_trimmed);
    }

    #[test]
    fn web_tools_ssrf_guard_and_html_strip_work() {
        assert!(is_private_or_local_url("http://127.0.0.1:8081/v1/models"));
        assert!(is_private_or_local_url("http://localhost:8081"));
        assert!(is_private_or_local_url("http://192.168.1.1"));
        assert!(is_private_or_local_url("http://172.16.0.1"));
        assert!(is_private_or_local_url("file:///etc/passwd"));
        assert!(!is_private_or_local_url("https://en.wikipedia.org/wiki/Rust"));

        let blocked = execute_repl_tool("fetch_url", r#"{"url":"http://127.0.0.1:8081/health"}"#, "python3", 3.0);
        assert!(blocked.contains("ditolak"));

        let html = "<html><head><style>body{color:red}</style><script>alert(1)</script></head><body><h1>Halo &amp; Dunia</h1><p>Teks bersih.</p></body></html>";
        let text = strip_html_to_text(html);
        assert_eq!(text, "Halo & Dunia\nTeks bersih.");
        assert_eq!(url_encode("Qwen 3.5"), "Qwen%203.5");
    }

    #[test]
    fn forced_tool_intent_detection_only_triggers_on_explicit_keywords() {
        // Intent eksplisit -> dipaksa
        assert_eq!(forced_tool_for_intent("Hitung 98765 * 43210 pakai run_python"), Some("run_python"));
        assert_eq!(forced_tool_for_intent("Tolong hitung 98765 * 43210 dengan tepat"), Some("run_python"));
        assert_eq!(forced_tool_for_intent("Cari di internet berita terbaru tentang Rust"), Some("web_search"));
        assert_eq!(forced_tool_for_intent("Baca file Cargo.toml ini pakai read_file"), Some("read_file"));
        assert_eq!(forced_tool_for_intent("Tampilkan isi folder proyek ini dengan list_dir"), Some("list_dir"));
        assert_eq!(forced_tool_for_intent("Ambil isi https://example.com lewat fetch_url"), Some("fetch_url"));

        // Intent implisit/tanpa keyword -> TIDAK dipaksa (model bebas menjawab/tool sendiri)
        assert_eq!(forced_tool_for_intent("Berapakah 98765 * 43210?"), None);
        assert_eq!(forced_tool_for_intent("Apa itu Rust programming language?"), None);
        assert_eq!(forced_tool_for_intent("Jelaskan apa itu ownership di Rust"), None);
        assert_eq!(forced_tool_for_intent("Halo, apa kabar?"), None);
        // "hitung" tanpa angka panjang bukan aritmetika yang butuh run_python
        assert_eq!(forced_tool_for_intent("Hitung berapa jumlah provinsi di Indonesia"), None);

        // tool_choice string ("required") compatible with llama-server b12676
        let tc = forced_tool_choice("Hitung 12345 + 67890 pakai run_python").unwrap();
        assert_eq!(tc, "required");
        assert!(forced_tool_choice("Halo").is_none());

        // Lazy tool schema skips plain chat (~500 tokens saved) and activates on tool cues
        assert!(!needs_tools_schema("Halo, apa kabar?"));
        assert!(!needs_tools_schema("Jelaskan perbedaan KV Cache f16 dan q8_0"));
        assert!(!needs_tools_schema("Apa itu ownership di Rust?"));
        assert!(needs_tools_schema("Cek isi folder proyek ini"));
        assert!(needs_tools_schema("Baca Cargo.toml dan jelaskan"));
        assert!(needs_tools_schema("Hitung 987654 * 123456"));
        assert!(needs_tools_schema("Cari berita terbaru soal Qwen"));
        assert!(needs_tools_schema("Analisis keuangan_pribadi_maret.csv"));
        assert!(needs_tools_schema("Lanjutkan buat dashboard laporan html dari jadwal rapat"));
        assert_eq!(
            forced_tool_for_intent("Analisis /home/hengkerprotzy/Documents/demo_ai_offline/keuangan_pribadi_maret.csv"),
            Some("read_file")
        );
    }

    #[test]
    fn xml_tool_call_fallback_parser_and_stream_guard_prevent_leaks() {
        // Kasus A: single run_python with HTML/quotes inside <tool_call>
        let case_a = r#"<tool_call><function=run_python><parameter=code>
html = "<h1>Laporan</h1>"
print(len(html))
</parameter></function></tool_call>"#;
        let parsed_a = parse_xml_tool_calls(case_a);
        assert_eq!(parsed_a.len(), 1);
        assert_eq!(parsed_a[0].function.name, "run_python");
        let args_a: serde_json::Value = serde_json::from_str(&parsed_a[0].function.arguments).unwrap();
        assert!(args_a["code"].as_str().unwrap().contains("<h1>Laporan</h1>"));
        assert_eq!(strip_xml_tool_calls(case_a), "");

        // Kasus B: multi-tool read_file (jadwal.json + catatan_rapat.txt)
        let case_b = r#"<tool_call>
<function=read_file>
<parameter=path>
/home/hengkerprotzy/Documents/demo_laporan_harian/jadwal.json
</parameter>
</function>
</tool_call>
<tool_call>
<function=read_file>
<parameter=path>
/home/hengkerprotzy/Documents/demo_laporan_harian/catatan_rapat.txt
</parameter>
</function>
</tool_call>"#;
        let parsed_b = parse_xml_tool_calls(case_b);
        assert_eq!(parsed_b.len(), 2);
        assert_eq!(parsed_b[0].function.name, "read_file");
        assert_eq!(parsed_b[1].function.name, "read_file");
        let a0: serde_json::Value = serde_json::from_str(&parsed_b[0].function.arguments).unwrap();
        let a1: serde_json::Value = serde_json::from_str(&parsed_b[1].function.arguments).unwrap();
        assert_eq!(a0["path"], "/home/hengkerprotzy/Documents/demo_laporan_harian/jadwal.json");
        assert_eq!(a1["path"], "/home/hengkerprotzy/Documents/demo_laporan_harian/catatan_rapat.txt");

        // Truncated trailing <tool_call> must also be stripped cleanly
        assert_eq!(strip_xml_tool_calls("Ringkasan selesai.\n<tool_call><function=run_python>"), "Ringkasan selesai.");

        // StreamGuard: passes normal `<` comparison, suppresses split `<tool_call>` chunks
        let mut g = StreamGuard::new();
        let mut emitted = String::new();
        for ch in ["Hasil: a < b.\n", "Lanjut ", "<tool", "_call>", "<function=read_file>", "</tool_call>"] {
            emitted.push_str(&g.push(ch));
        }
        emitted.push_str(&g.finish());
        assert_eq!(emitted, "Hasil: a < b.\nLanjut ");
        assert!(g.suppressed);
    }
}
