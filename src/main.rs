mod canvas;
mod engine;
mod gpu;
mod telemetry;
mod ui;

use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use canvas::{ChartStyle, PixelBelt, kitty_delete_cmd};
use engine::{EnginePoller, EnginePreference};
use gpu::GpuPoller;
use telemetry::{ChartMetric, DemoGenerator, Phase, TelemetryState};
use ui::{RenderConfig, clip_ansi_line, osc7501, render_frame};

static STOP: AtomicBool = AtomicBool::new(false);
static RESIZED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" fn handle_winch(_sig: libc::c_int) {
    RESIZED.store(true, Ordering::SeqCst);
}

struct TermSize {
    cols: usize,
    rows: usize,
    px_w: usize,
    px_h: usize,
    cell_px_w: usize,
    cell_px_h: usize,
    has_pixels: bool,
}

fn query_term_size() -> TermSize {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
        let cols = ws.ws_col as usize;
        let rows = ws.ws_row as usize;
        let has_pixels = ws.ws_xpixel > 0 && ws.ws_ypixel > 0;
        let px_w = if has_pixels {
            ws.ws_xpixel as usize
        } else {
            cols * 14
        };
        let px_h = if has_pixels {
            ws.ws_ypixel as usize
        } else {
            rows * 28
        };
        let cell_px_w = (px_w / cols).clamp(6, 32);
        let cell_px_h = (px_h / rows).clamp(12, 64);
        TermSize {
            cols,
            rows,
            px_w,
            px_h,
            cell_px_w,
            cell_px_h,
            has_pixels,
        }
    } else {
        TermSize {
            cols: 120,
            rows: 32,
            px_w: 120 * 14,
            px_h: 32 * 28,
            cell_px_w: 14,
            cell_px_h: 28,
            has_pixels: false,
        }
    }
}

fn detect_kitty_graphics(has_pixels: bool) -> bool {
    if std::env::var("REX_GPU_BRAILLE")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return false;
    }
    if std::env::var("REX_GPU_PIXEL")
        .map(|v| v == "1")
        .unwrap_or(false)
    {
        return true;
    }
    if std::env::var("TMUX").is_ok() {
        return false;
    }
    if std::env::var("REX_BLOCK").is_ok() {
        return true;
    }
    let tp = std::env::var("TERM_PROGRAM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let term = std::env::var("TERM")
        .unwrap_or_default()
        .to_ascii_lowercase();
    if tp.contains("rex")
        || tp.contains("ghostty")
        || tp.contains("kitty")
        || tp.contains("wezterm")
        || term.contains("ghostty")
        || term.contains("kitty")
    {
        return true;
    }
    if tp.contains("apple_terminal") || tp.contains("vscode") || tp.contains("iterm") {
        return false;
    }
    std::env::var("SSH_CONNECTION").is_ok() && has_pixels
}

enum KeyEvent {
    Char(u8),
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    MouseClick { col: usize, row: usize },
    MouseWheelUp { row: usize },
    MouseWheelDown { row: usize },
}

fn parse_input_bytes(slice: &[u8]) -> Option<KeyEvent> {
    if slice.is_empty() {
        return None;
    }
    if slice[0] == 0x1b && slice.len() >= 3 && slice[1] == b'[' {
        // SGR mouse event: ESC [ < btn ; col ; row M/m
        if slice[2] == b'<' {
            let s = std::str::from_utf8(&slice[3..]).ok()?;
            let term_idx = s.find(['M', 'm'])?;
            let is_press = s.as_bytes()[term_idx] == b'M';
            let mut parts = s[..term_idx].split(';');
            let btn: u32 = parts.next()?.parse().ok()?;
            let col: usize = parts.next()?.parse().ok()?;
            let row: usize = parts.next()?.parse().ok()?;
            if btn == 64 {
                return Some(KeyEvent::MouseWheelUp { row });
            }
            if btn == 65 {
                return Some(KeyEvent::MouseWheelDown { row });
            }
            if is_press && (btn & 0x03) == 0 && (btn & 32) == 0 {
                return Some(KeyEvent::MouseClick { col, row });
            }
            return None;
        }
        return match slice[2] {
            b'A' => Some(KeyEvent::Up),
            b'B' => Some(KeyEvent::Down),
            b'C' => Some(KeyEvent::Right),
            b'D' => Some(KeyEvent::Left),
            b'5' => Some(KeyEvent::PageUp),
            b'6' => Some(KeyEvent::PageDown),
            _ => None,
        };
    }
    Some(KeyEvent::Char(slice[0]))
}

struct RawTerminal {
    fd: libc::c_int,
    saved: Option<libc::termios>,
}

impl RawTerminal {
    fn enter() -> Self {
        let fd = libc::STDIN_FILENO;
        let saved = if unsafe { libc::isatty(fd) } == 1 {
            let mut orig: libc::termios = unsafe { std::mem::zeroed() };
            if unsafe { libc::tcgetattr(fd, &mut orig) } == 0 {
                let mut raw = orig;
                raw.c_lflag &= !(libc::ICANON | libc::ECHO);
                raw.c_cc[libc::VMIN] = 0;
                raw.c_cc[libc::VTIME] = 0;
                unsafe { libc::tcsetattr(fd, libc::TCSADRAIN, &raw) };
                Some(orig)
            } else {
                None
            }
        } else {
            None
        };
        let mut out = io::stdout().lock();
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h");
        let _ = out.flush();
        Self { fd, saved }
    }

    fn poll_key(&self, timeout_ms: i32) -> Option<KeyEvent> {
        if self.saved.is_none() {
            std::thread::sleep(Duration::from_millis(timeout_ms.max(1) as u64));
            return None;
        }
        let mut pfd = libc::pollfd {
            fd: self.fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if n <= 0 || (pfd.revents & libc::POLLIN) == 0 {
            return None;
        }
        let mut buf = [0u8; 32];
        let r = unsafe { libc::read(self.fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if r <= 0 {
            return None;
        }
        parse_input_bytes(&buf[..r as usize])
    }
}

impl Drop for RawTerminal {
    fn drop(&mut self) {
        let mut out = io::stdout().lock();
        let _ = out.write_all(b"\x1b[?1006l\x1b[?1000l");
        let _ = out.write_all(kitty_delete_cmd().as_bytes());
        let _ = out.write_all(osc7501("idle", "rex-gpu", "stopped").as_bytes());
        let _ = out.write_all(b"\x1b[?2026l\x1b[?25h\x1b[?1049l");
        let _ = out.flush();
        if let Some(orig) = self.saved {
            unsafe { libc::tcsetattr(self.fd, libc::TCSADRAIN, &orig) };
        }
    }
}

fn print_help() {
    println!(
        "rex-gpu {} — 60fps Retina GPU & unified LLM inference telemetry HUD for Rex\n\n\
         Usage:\n  \
         rex-gpu [OPTIONS]\n\n\
         Options:\n  \
         --hud                   Compact HUD strip mode\n  \
         --url <URL|auto>        Inference endpoint for vLLM / SGLang / 1CatRT (optional)\n  \
         --engine <KIND>         auto | vllm | sglang | 1cat | none (default: auto)\n  \
         --gpu-host <SSH_HOST>   Remote SSH host for NVIDIA GPU & process polling\n  \
         --no-gpu                Disable NVIDIA GPU poller at startup\n  \
         --dots                  60fps 1:1 Retina dot-matrix bars (default in Rex)\n  \
         --blocks                60fps 1:1 Retina solid filled bars\n  \
         --braille               Plain-terminal Unicode Braille fallback\n  \
         --fps <N>               Target refresh rate (default: 60, range 10..120)\n  \
         --window <SECS>         Time window width in seconds (default: 40)\n  \
         --demo                  Run with synthetic 8x H100 + vLLM live workload\n  \
         --demo-idle             Run with synthetic 8x H100 standalone (no LLM engine)\n  \
         -V, --version           Print version\n  \
         -h, --help              Print help\n\n\
         Environment:\n  \
         REX_GPU_URL             Default inference endpoint URL\n  \
         REX_GPU_HOST            Default SSH host for remote NVIDIA GPUs",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut hud_mode = false;
    let mut style_override: Option<ChartStyle> = None;
    let mut target_fps: u32 = 60;
    let mut window_secs: f64 = 40.0;
    let mut url_override: Option<String> = None;
    let mut engine_pref = EnginePreference::Auto;
    let mut gpu_host: Option<String> = std::env::var("REX_GPU_HOST").ok().filter(|s| !s.is_empty());
    let mut gpu_start_enabled = true;
    let mut demo_mode = false;
    let mut demo_with_engine = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--hud" => hud_mode = true,
            "--blocks" => style_override = Some(ChartStyle::PixelBlocks),
            "--dots" => style_override = Some(ChartStyle::PixelDots),
            "--braille" => style_override = Some(ChartStyle::TextBraille),
            "--no-gpu" => gpu_start_enabled = false,
            "--demo" => {
                demo_mode = true;
                demo_with_engine = true;
            }
            "--demo-idle" => {
                demo_mode = true;
                demo_with_engine = false;
            }
            "--fps" if i + 1 < args.len() => {
                i += 1;
                target_fps = args[i].parse().unwrap_or(60).clamp(10, 120);
            }
            "--window" if i + 1 < args.len() => {
                i += 1;
                window_secs = args[i].parse::<f64>().unwrap_or(40.0).clamp(15.0, 240.0);
            }
            "--url" if i + 1 < args.len() => {
                i += 1;
                url_override = Some(args[i].clone());
            }
            "--engine" if i + 1 < args.len() => {
                i += 1;
                engine_pref = EnginePreference::parse(&args[i]);
            }
            "--gpu-host" if i + 1 < args.len() => {
                i += 1;
                gpu_host = Some(args[i].clone());
            }
            "-V" | "--version" => {
                println!("rex-gpu {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "-h" | "--help" => {
                print_help();
                return;
            }
            _ => {}
        }
        i += 1;
    }

    unsafe {
        libc::signal(libc::SIGINT, handle_stop as *const () as libc::sighandler_t);
        libc::signal(
            libc::SIGTERM,
            handle_stop as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGWINCH,
            handle_winch as *const () as libc::sighandler_t,
        );
    }

    let engine_poller = if demo_mode {
        None
    } else {
        Some(EnginePoller::start(
            url_override,
            engine_pref,
            Duration::from_millis(160),
        ))
    };
    let gpu_poller = if demo_mode {
        None
    } else {
        Some(GpuPoller::start(
            gpu_host,
            Duration::from_millis(2000),
            gpu_start_enabled,
        ))
    };

    let mut demo = if demo_mode {
        Some(DemoGenerator::new())
    } else {
        None
    };
    let mut demo_last_tick = Instant::now() - Duration::from_secs(1);
    let mut demo_gpus = Vec::new();

    let term = RawTerminal::enter();
    let init_sz = query_term_size();
    let kitty_ok = detect_kitty_graphics(init_sz.has_pixels);
    let mut chart_style = style_override.unwrap_or(if kitty_ok {
        ChartStyle::PixelDots
    } else {
        ChartStyle::TextBraille
    });
    let mut chart_metric = ChartMetric::Auto;
    let mut prev_had_kitty = false;
    let mut prev_size: (usize, usize) = (0, 0);
    let mut prev_screen: Vec<String> = Vec::new();

    let mut state = TelemetryState::new();
    let mut belt = PixelBelt::new();
    let mut paused = false;
    let mut selected_gpu: Option<usize> = Some(0);
    let mut proc_scroll: usize = 0;
    let mut last_seq = 0u64;
    let mut last_frame = Instant::now();
    let mut next_deadline = last_frame;
    let mut last_osc = Instant::now() - Duration::from_secs(5);
    let mut frame_buf = String::with_capacity(65536);

    while !STOP.load(Ordering::Relaxed) {
        let frame_start = Instant::now();
        let dt = frame_start
            .duration_since(last_frame)
            .as_secs_f64()
            .clamp(0.004, 0.25);
        last_frame = frame_start;
        let budget = Duration::from_secs_f64(1.0 / target_fps as f64);
        next_deadline = if next_deadline + budget > frame_start {
            next_deadline + budget
        } else {
            frame_start + budget
        };

        let (gpus, gpu_last_ok, gpu_err, gpu_enabled, gpu_source) = if let Some(ref mut d) = demo {
            if !paused && demo_last_tick.elapsed() >= Duration::from_millis(160) {
                demo_last_tick = Instant::now();
                let (eng_sample, g) = d.tick(demo_with_engine);
                demo_gpus = g;
                state.ingest_engine(
                    eng_sample,
                    demo_with_engine,
                    "demo".to_string(),
                    chart_metric,
                );
            }
            (
                demo_gpus.clone(),
                Some(demo_last_tick),
                String::new(),
                true,
                "demo".to_string(),
            )
        } else {
            if !paused
                && let Some(ref ep) = engine_poller
                && let Ok(guard) = ep.shared.lock()
                && guard.seq != last_seq
            {
                last_seq = guard.seq;
                let sample = guard.sample.clone();
                let configured = guard.configured;
                let endpoint = guard.endpoint.clone();
                drop(guard);
                state.ingest_engine(sample, configured, endpoint, chart_metric);
            }
            gpu_poller
                .as_ref()
                .map(|gp| gp.snapshot())
                .unwrap_or_else(|| (Vec::new(), None, String::new(), false, String::new()))
        };

        // Keep selected_gpu valid as GPUs appear/change
        if let Some(sel) = selected_gpu
            && !gpus.is_empty()
            && !gpus.iter().any(|g| g.idx == sel)
        {
            selected_gpu = Some(gpus[0].idx);
        }

        if !paused {
            state.animate(dt, window_secs, &gpus, chart_metric);
        }

        let sz = query_term_size();
        let winch = RESIZED.swap(false, Ordering::Relaxed);
        let cfg = RenderConfig {
            cols: sz.cols,
            rows: sz.rows,
            px_w: sz.px_w,
            px_h: sz.px_h,
            cell_px_w: sz.cell_px_w,
            cell_px_h: sz.cell_px_h,
            paused,
            chart_style,
            chart_metric,
            hud_mode,
            window_secs,
            target_fps,
            selected_gpu,
            proc_scroll,
            demo_mode,
        };
        let rendered = render_frame(
            &state,
            &gpus,
            gpu_last_ok,
            &gpu_err,
            gpu_enabled,
            &gpu_source,
            &mut belt,
            &cfg,
        );

        frame_buf.clear();
        let size_changed = winch || prev_size != (sz.cols, sz.rows);
        if size_changed {
            prev_size = (sz.cols, sz.rows);
            prev_screen.clear();
            prev_screen.resize(sz.rows, String::new());
            belt.invalidate();
        }
        let mut dirty = size_changed;
        let mut body_buf = String::new();
        if prev_had_kitty && !rendered.wants_kitty {
            body_buf.push_str(kitty_delete_cmd());
            belt.invalidate();
            dirty = true;
        }
        prev_had_kitty = rendered.wants_kitty;

        for r in 0..sz.rows {
            let line = if r < rendered.lines.len() {
                clip_ansi_line(&rendered.lines[r], sz.cols)
            } else {
                String::new()
            };
            if size_changed || prev_screen[r] != line {
                body_buf.push_str(&format!("\x1b[{};1H{line}\x1b[K", r + 1));
                prev_screen[r] = line;
                dirty = true;
            }
        }
        if let Some((row1, col1, payload)) = rendered.kitty_overlay {
            body_buf.push_str(&format!("\x1b[{row1};{col1}H"));
            body_buf.push_str(&payload);
            dirty = true;
        }

        // Emit Rex OSC 7501 Program Status every 1.5s (both LLM mode and GPU-only mode)
        if last_osc.elapsed() >= Duration::from_millis(1500) {
            last_osc = Instant::now();
            let (ostate, otitle, omsg) = if state.engine_online {
                let kind = state
                    .engine
                    .as_ref()
                    .map(|e| e.kind.label())
                    .unwrap_or("LLM");
                if state.badge_phase == Phase::Stalled {
                    (
                        "error",
                        format!("rex-gpu · {kind}"),
                        "STALLED (HTTP 503)".to_string(),
                    )
                } else {
                    let s = if state.badge_phase == Phase::Idle {
                        "idle"
                    } else {
                        "working"
                    };
                    let pr = if state.running_reqs > 0 {
                        format!(" ({:.0}/req)", state.sm_per_req.value)
                    } else {
                        String::new()
                    };
                    (
                        s,
                        format!("rex-gpu · {kind}"),
                        format!(
                            "{:.0} tok/s{pr} · KV {:.0}% · GPU {:.0}%",
                            state.sm_live_tps.value,
                            state.sm_kv_pct.value,
                            state.sm_gpu_avg_util.value
                        ),
                    )
                }
            } else if !gpus.is_empty() {
                let s = if state.badge_phase == Phase::Stalled {
                    "error"
                } else if state.badge_phase == Phase::Idle {
                    "idle"
                } else {
                    "working"
                };
                let n_procs: usize = gpus.iter().map(|g| g.processes.len()).sum();
                (
                    s,
                    format!("rex-gpu · {}×GPU", gpus.len()),
                    format!(
                        "{:.0}% util · {:.0}W · {} procs",
                        state.sm_gpu_avg_util.value, state.sm_gpu_total_w.value, n_procs
                    ),
                )
            } else {
                ("idle", "rex-gpu".to_string(), "standby".to_string())
            };
            body_buf.push_str(&osc7501(ostate, &otitle, &omsg));
            dirty = true;
        }

        if dirty {
            frame_buf.push_str("\x1b[?2026h");
            frame_buf.push_str(&body_buf);
            frame_buf.push_str("\x1b[?2026l");
            let mut out = io::stdout().lock();
            if out.write_all(frame_buf.as_bytes()).is_err() || out.flush().is_err() {
                break;
            }
        }

        let now_after = Instant::now();
        let wait_ms = next_deadline
            .saturating_duration_since(now_after)
            .as_millis() as i32;
        if let Some(ev) = term.poll_key(wait_ms.max(1)) {
            let two_col = sz.cols >= 104 && gpus.len() >= 4;
            let half = gpus.len().div_ceil(2).max(1);
            match ev {
                KeyEvent::Char(b'q' | b'Q' | 3) => break,
                KeyEvent::Char(b'p' | b'P') => paused = !paused,
                KeyEvent::Char(b'r' | b'R') => {
                    state.reset_history();
                    belt.invalidate();
                }
                KeyEvent::Char(b'g' | b'G') => {
                    if let Some(ref gp) = gpu_poller {
                        gp.toggle();
                    }
                }
                KeyEvent::Char(b'v' | b'V') => {
                    chart_style = chart_style.toggle(kitty_ok);
                    belt.invalidate();
                }
                KeyEvent::Char(b'm' | b'M') => {
                    chart_metric = chart_metric.cycle();
                    belt.invalidate();
                }
                KeyEvent::Char(b'a' | b'A') => {
                    selected_gpu = if selected_gpu.is_some() {
                        None
                    } else {
                        gpus.first().map(|g| g.idx)
                    };
                    proc_scroll = 0;
                }
                KeyEvent::Char(b'[') => {
                    window_secs = if window_secs > 40.0 { 40.0 } else { 20.0 };
                    belt.invalidate();
                }
                KeyEvent::Char(b']') => {
                    window_secs = if window_secs < 40.0 { 40.0 } else { 80.0 };
                    belt.invalidate();
                }
                KeyEvent::Char(b'f' | b'F') => {
                    target_fps = match target_fps {
                        30 => 60,
                        60 => 120,
                        _ => 30,
                    };
                }
                KeyEvent::Up | KeyEvent::Char(b'k') if !gpus.is_empty() => {
                    let cur = selected_gpu
                        .and_then(|id| gpus.iter().position(|g| g.idx == id))
                        .unwrap_or(0);
                    let next = if cur > 0 { cur - 1 } else { gpus.len() - 1 };
                    selected_gpu = Some(gpus[next].idx);
                    proc_scroll = 0;
                }
                KeyEvent::Down | KeyEvent::Char(b'j') if !gpus.is_empty() => {
                    let cur = selected_gpu
                        .and_then(|id| gpus.iter().position(|g| g.idx == id))
                        .unwrap_or(gpus.len() - 1);
                    let next = (cur + 1) % gpus.len();
                    selected_gpu = Some(gpus[next].idx);
                    proc_scroll = 0;
                }
                KeyEvent::Left | KeyEvent::Char(b'h') if !gpus.is_empty() => {
                    let cur = selected_gpu
                        .and_then(|id| gpus.iter().position(|g| g.idx == id))
                        .unwrap_or(0);
                    let next = if two_col && cur >= half {
                        cur - half
                    } else if cur > 0 {
                        cur - 1
                    } else {
                        gpus.len() - 1
                    };
                    selected_gpu = Some(gpus[next].idx);
                    proc_scroll = 0;
                }
                KeyEvent::Right | KeyEvent::Char(b'l') if !gpus.is_empty() => {
                    let cur = selected_gpu
                        .and_then(|id| gpus.iter().position(|g| g.idx == id))
                        .unwrap_or(0);
                    let next = if two_col && cur + half < gpus.len() {
                        cur + half
                    } else {
                        (cur + 1) % gpus.len()
                    };
                    selected_gpu = Some(gpus[next].idx);
                    proc_scroll = 0;
                }
                KeyEvent::PageUp => {
                    proc_scroll = proc_scroll.saturating_sub(4);
                }
                KeyEvent::PageDown => {
                    proc_scroll = proc_scroll.saturating_add(4);
                }
                KeyEvent::Char(c @ b'0'..=b'9') if !gpus.is_empty() => {
                    let want = (c - b'0') as usize;
                    if gpus.iter().any(|g| g.idx == want) {
                        selected_gpu = Some(want);
                        proc_scroll = 0;
                    }
                }
                KeyEvent::MouseClick { col, row } => {
                    if let Some(&(_, _, _, gpu_idx)) = rendered
                        .hitmap
                        .gpu_cells
                        .iter()
                        .find(|&&(r, c0, c1, _)| r == row && col >= c0 && col <= c1)
                    {
                        selected_gpu = Some(gpu_idx);
                        proc_scroll = 0;
                    } else if rendered.hitmap.all_toggle_row == Some(row)
                        || (rendered.hitmap.proc_start_row > 0
                            && row == rendered.hitmap.proc_start_row)
                    {
                        selected_gpu = if selected_gpu.is_some() {
                            None
                        } else {
                            gpus.first().map(|g| g.idx)
                        };
                        proc_scroll = 0;
                    }
                }
                KeyEvent::MouseWheelUp { row } => {
                    if rendered.hitmap.proc_start_row > 0 && row >= rendered.hitmap.proc_start_row {
                        proc_scroll = proc_scroll.saturating_sub(2);
                    } else if !gpus.is_empty() {
                        let cur = selected_gpu
                            .and_then(|id| gpus.iter().position(|g| g.idx == id))
                            .unwrap_or(0);
                        let next = if cur > 0 { cur - 1 } else { gpus.len() - 1 };
                        selected_gpu = Some(gpus[next].idx);
                        proc_scroll = 0;
                    }
                }
                KeyEvent::MouseWheelDown { row } => {
                    if rendered.hitmap.proc_start_row > 0 && row >= rendered.hitmap.proc_start_row {
                        proc_scroll = proc_scroll.saturating_add(2);
                    } else if !gpus.is_empty() {
                        let cur = selected_gpu
                            .and_then(|id| gpus.iter().position(|g| g.idx == id))
                            .unwrap_or(gpus.len() - 1);
                        let next = (cur + 1) % gpus.len();
                        selected_gpu = Some(gpus[next].idx);
                        proc_scroll = 0;
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(ep) = engine_poller {
        ep.stop();
    }
    if let Some(gp) = gpu_poller {
        gp.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sgr_mouse_click_and_wheel_events() {
        assert!(matches!(
            parse_input_bytes(b"\x1b[<0;85;14M"),
            Some(KeyEvent::MouseClick { col: 85, row: 14 })
        ));
        // Button release ('m') should not double-trigger click
        assert!(parse_input_bytes(b"\x1b[<0;85;14m").is_none());
        assert!(matches!(
            parse_input_bytes(b"\x1b[<64;40;22M"),
            Some(KeyEvent::MouseWheelUp { row: 22 })
        ));
        assert!(matches!(
            parse_input_bytes(b"\x1b[<65;40;22M"),
            Some(KeyEvent::MouseWheelDown { row: 22 })
        ));
    }
}
