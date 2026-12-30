use std::time::Instant;

use crate::canvas::{ChartStyle, PixelBelt, base64_encode, render_braille_fallback};
use crate::gpu::{GpuDevice, GpuProcess};
use crate::telemetry::{ChartMetric, Phase, ResolvedMetric, TelemetryState};

const ESC: &str = "\x1b";
const RESET: &str = "\x1b[0m";
const BOLD: &str = "\x1b[1m";

const C_MUTED: &str = "\x1b[38;2;148;163;184m";
const C_DIM: &str = "\x1b[38;2;100;116;139m";
const C_BORDER: &str = "\x1b[38;2;51;65;85m";
const C_GREEN: &str = "\x1b[38;2;52;211;153m";
const C_EMERALD: &str = "\x1b[38;2;16;185;129m";
const C_AMBER: &str = "\x1b[38;2;251;191;36m";
const C_CYAN: &str = "\x1b[38;2;56;189;248m";
const C_VIOLET: &str = "\x1b[38;2;167;139;250m";
const C_RED: &str = "\x1b[38;2;248;113;113m";
const C_WHITE: &str = "\x1b[39m";
const BG_SEL: &str = "\x1b[48;2;30;58;95m";

const SPARK_BLOCKS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

#[inline]
fn fg_rgb(r: u8, g: u8, b: u8) -> String {
    format!("{ESC}[38;2;{r};{g};{b}m")
}

#[inline]
fn bg_rgb(r: u8, g: u8, b: u8) -> String {
    format!("{ESC}[48;2;{r};{g};{b}m")
}

pub fn fmt_int(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format!("{n}")
    }
}

pub fn fmt_rate(v: f64) -> String {
    if v >= 100_000.0 {
        format!("{:4.0}k", v / 1000.0)
    } else if v >= 10_000.0 {
        format!("{:4.1}k", v / 1000.0)
    } else {
        format!("{v:5.0}")
    }
}

fn fmt_mem_mib(mib: f64) -> String {
    if mib >= 1024.0 {
        format!("{:5.1}G", mib / 1024.0)
    } else {
        format!("{:5.0}M", mib)
    }
}

fn color_for_util(u: f64) -> &'static str {
    if u >= 85.0 {
        C_GREEN
    } else if u >= 40.0 {
        C_CYAN
    } else if u >= 10.0 {
        C_AMBER
    } else {
        C_DIM
    }
}

fn color_for_temp(t: i32) -> &'static str {
    if t >= 82 {
        C_RED
    } else if t >= 70 {
        C_AMBER
    } else {
        C_MUTED
    }
}

fn make_bar(frac: f64, width: usize, fill_c: &str) -> String {
    let f = frac.clamp(0.0, 1.0);
    let filled = (f * width as f64).round() as usize;
    let empty = width.saturating_sub(filled);
    format!(
        "{fill_c}{}{C_BORDER}{}{RESET}",
        "█".repeat(filled),
        "░".repeat(empty)
    )
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else if max_chars <= 1 {
        "…".to_string()
    } else {
        let mut out: String = s.chars().take(max_chars - 1).collect();
        out.push('…');
        out
    }
}

pub fn spread_row(
    items: &[(String, usize)],
    total_w: usize,
    left_pad: usize,
    right_pad: usize,
    min_gap: usize,
) -> String {
    if items.is_empty() {
        return String::new();
    }
    if items.len() == 1 {
        return format!("{}{}", " ".repeat(left_pad), items[0].0);
    }
    let inner_w = total_w.saturating_sub(left_pad + right_pad);
    let used_w: usize = items.iter().map(|(_, w)| *w).sum();
    let n_gaps = items.len() - 1;
    let spare = inner_w as isize - used_w as isize;
    if spare <= (n_gaps * min_gap) as isize {
        let gap = " ".repeat(min_gap);
        let mut out = " ".repeat(left_pad);
        for (i, (s, _)) in items.iter().enumerate() {
            if i > 0 {
                out.push_str(&gap);
            }
            out.push_str(s);
        }
        return out;
    }
    let base_gap = (spare as usize) / n_gaps;
    let rem = (spare as usize) % n_gaps;
    let mut out = " ".repeat(left_pad);
    for (i, (s, _)) in items.iter().enumerate() {
        out.push_str(s);
        if i < n_gaps {
            out.push_str(&" ".repeat(base_gap + usize::from(i < rem)));
        }
    }
    out
}

pub fn clip_ansi_line(text: &str, max_w: usize) -> String {
    let mut vis = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut out = String::with_capacity(text.len() + 8);
    while i < bytes.len() {
        if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'[' {
            let mut j = i + 2;
            while j < bytes.len() && !(0x40..=0x7e).contains(&bytes[j]) {
                j += 1;
            }
            if j < bytes.len() {
                out.push_str(&text[i..=j]);
                i = j + 1;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap_or(' ');
        let cw = if ch == '⚡' { 2 } else { 1 };
        if vis + cw > max_w {
            break;
        }
        out.push(ch);
        vis += cw;
        i += ch.len_utf8();
    }
    out.push_str(RESET);
    out
}

pub fn osc7501(state: &str, title: &str, msg: &str) -> String {
    let t_b64 = base64_encode(title.as_bytes())
        .trim_end_matches('=')
        .to_string();
    let m_b64 = base64_encode(msg.as_bytes())
        .trim_end_matches('=')
        .to_string();
    format!("{ESC}]7501;state={state}:app=rex-gpu:title={t_b64}:msg={m_b64}{ESC}\\")
}

pub struct RenderConfig {
    pub cols: usize,
    pub rows: usize,
    pub px_w: usize,
    pub px_h: usize,
    pub cell_px_w: usize,
    pub cell_px_h: usize,
    pub paused: bool,
    pub chart_style: ChartStyle,
    pub chart_metric: ChartMetric,
    pub hud_mode: bool,
    pub window_secs: f64,
    pub target_fps: u32,
    pub selected_gpu: Option<usize>, // None = ALL GPUs
    pub proc_scroll: usize,
    pub demo_mode: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UiHitmap {
    /// (1-indexed row, 1-indexed col_start, 1-indexed col_end inclusive, gpu_idx)
    pub gpu_cells: Vec<(usize, usize, usize, usize)>,
    pub all_toggle_row: Option<usize>,
    pub proc_start_row: usize,
}

pub struct RenderedFrame {
    pub lines: Vec<String>,
    pub wants_kitty: bool,
    pub kitty_overlay: Option<(usize, usize, String)>,
    pub hitmap: UiHitmap,
}

fn format_badge(phase: Phase, engine_online: bool) -> String {
    let (br, bg, bb) = phase.bg_rgb();
    let (fr, fg, fb) = phase.rgb();
    format!(
        "{}{BOLD}{}{:^9}{RESET}",
        bg_rgb(br, bg, bb),
        fg_rgb(fr, fg, fb),
        phase.label(engine_online)
    )
}

#[allow(clippy::too_many_arguments)]
pub fn render_frame(
    st: &TelemetryState,
    gpus: &[GpuDevice],
    gpu_last_ok: Option<Instant>,
    gpu_err: &str,
    gpu_enabled: bool,
    gpu_source: &str,
    belt: &mut PixelBelt,
    cfg: &RenderConfig,
) -> RenderedFrame {
    if cfg.hud_mode || cfg.rows <= 11 {
        return RenderedFrame {
            lines: render_hud(st, gpus, gpu_err, gpu_enabled, cfg),
            wants_kitty: false,
            kitty_overlay: None,
            hitmap: UiHitmap::default(),
        };
    }
    render_full(
        st,
        gpus,
        gpu_last_ok,
        gpu_err,
        gpu_enabled,
        gpu_source,
        belt,
        cfg,
    )
}

fn render_hud(
    st: &TelemetryState,
    gpus: &[GpuDevice],
    gpu_err: &str,
    gpu_enabled: bool,
    cfg: &RenderConfig,
) -> Vec<String> {
    let mut lines = Vec::new();
    let badge = format_badge(st.badge_phase, st.engine_online);
    let pause_s = if cfg.paused {
        format!("{C_AMBER}[PAUSED]{RESET}")
    } else {
        "        ".to_string()
    };

    if st.engine_online {
        let eng = st.engine.as_ref().unwrap();
        let per_req_s = if st.running_reqs > 0 {
            format!("{:5.1}/req", st.sm_per_req.value)
        } else {
            "     idle".to_string()
        };
        lines.push(spread_row(
            &[
                (badge, 9),
                (
                    format!(
                        "{BOLD}{C_WHITE}{:6.1}{RESET} {C_GREEN}tok/s{RESET} {C_CYAN}({per_req_s}){RESET}",
                        st.sm_live_tps.value
                    ),
                    24,
                ),
                (
                    format!(
                        "{C_DIM}[{}] peak:{C_GREEN}{:5.0}{C_DIM} PF:{C_AMBER}{}{RESET}",
                        eng.kind.label(),
                        st.peak_tps,
                        fmt_rate(st.sm_pf_tps.value)
                    ),
                    28,
                ),
                (
                    format!(
                        "{C_CYAN}req:{:2}/{:<2}{RESET} {pause_s}",
                        st.running_reqs, st.waiting_reqs
                    ),
                    18,
                ),
            ],
            cfg.cols,
            1,
            1,
            2,
        ));
    } else {
        let n = gpus.len();
        let vram_used: f64 = gpus.iter().map(|g| g.mem_used_gib).sum();
        let vram_tot: f64 = gpus.iter().map(|g| g.mem_total_gib).sum();
        let max_t = gpus.iter().map(|g| g.temp_c).max().unwrap_or(0);
        let n_procs: usize = gpus.iter().map(|g| g.processes.len()).sum();
        lines.push(spread_row(
            &[
                (badge, 9),
                (
                    format!(
                        "{BOLD}{C_CYAN}⚡ rex-gpu{RESET} {C_WHITE}{:4.1}%{RESET} {C_DIM}({n}×GPU){RESET}",
                        st.sm_gpu_avg_util.value
                    ),
                    25,
                ),
                (
                    format!(
                        "{C_EMERALD}VRAM:{vram_used:5.1}/{vram_tot:4.0}G{RESET}  {C_AMBER}{:4.0}W{RESET}  {}{max_t}°C{RESET}",
                        st.sm_gpu_total_w.value,
                        color_for_temp(max_t)
                    ),
                    30,
                ),
                (
                    format!("{C_MUTED}procs:{n_procs:<2}{RESET} {pause_s}"),
                    18,
                ),
            ],
            cfg.cols,
            1,
            1,
            2,
        ));
    }

    // Continuous rolling sparkline
    let spark_w = cfg.cols.saturating_sub(2).max(12);
    let render_t = st.playout_t;
    let denom = st.scale.display.max(10.0);
    let mut sp = String::with_capacity(spark_w * 16 + 8);
    sp.push(' ');
    for i in 0..spark_w {
        let age = (1.0 - i as f64 / (spark_w - 1).max(1) as f64) * cfg.window_secs;
        if let Some((v, ph)) = crate::canvas::sample_at(&st.samples, render_t - age) {
            let idx = ((v / denom) * 8.0).round().clamp(0.0, 8.0) as usize;
            let (r, g, b) = ph.rgb();
            if v <= 0.5 {
                sp.push_str(&format!("{C_DIM}▁"));
            } else {
                sp.push_str(&format!("{}{}", fg_rgb(r, g, b), SPARK_BLOCKS[idx]));
            }
        } else {
            sp.push_str(&format!("{C_DIM}·"));
        }
    }
    sp.push_str(RESET);
    lines.push(sp);

    if cfg.rows >= 4 {
        if st.engine_online {
            let eng = st.engine.as_ref().unwrap();
            let spec_str = if let Some(avg_len) = eng.spec_avg_len {
                format!(
                    "{C_VIOLET}Spec{RESET} {BOLD}{C_WHITE}{avg_len:4.2}x{RESET} {C_DIM}({:4.1}%){RESET}",
                    st.sm_live_acc.value
                )
            } else {
                format!("{C_MUTED}{}{RESET}", truncate_str(&eng.model_name, 26))
            };
            lines.push(spread_row(
                &[
                    (spec_str, 26),
                    (
                        format!(
                            "{C_CYAN}ITL{RESET} {BOLD}{:4.1}/{:4.1}ms{RESET}  {C_EMERALD}Cache:{:4.1}%{RESET}  {C_MUTED}KV:{:4.1}%{RESET}",
                            st.sm_itl50.value,
                            st.sm_itl95.value,
                            st.sm_cache_pct.value,
                            st.sm_kv_pct.value
                        ),
                        45,
                    ),
                ],
                cfg.cols,
                1,
                1,
                2,
            ));
        } else if !gpus.is_empty() {
            let gpu_name = gpus[0].short_name();
            let eng_hint = if st.engine_configured {
                format!("{C_DIM}engine standby ({}){RESET}", st.engine_endpoint)
            } else {
                format!("{C_DIM}standalone GPU mode{RESET}")
            };
            lines.push(spread_row(
                &[
                    (
                        format!("{C_MUTED}{}× {gpu_name}{RESET}", gpus.len()),
                        gpu_name.len() + 4,
                    ),
                    (eng_hint, 30),
                    (format!("{C_DIM}[m]chart [q]quit{RESET}"), 16),
                ],
                cfg.cols,
                1,
                1,
                2,
            ));
        } else if gpu_enabled {
            lines.push(format!(
                " {C_DIM}GPU: {}  [q]quit{RESET}",
                if gpu_err.is_empty() {
                    "polling..."
                } else {
                    gpu_err
                }
            ));
        }
    }

    if cfg.rows >= 5 && st.engine_online && !gpus.is_empty() {
        let gpu_name = gpus[0].short_name();
        let vram_used: f64 = gpus.iter().map(|g| g.mem_used_gib).sum();
        let vram_tot: f64 = gpus.iter().map(|g| g.mem_total_gib).sum();
        let max_t = gpus.iter().map(|g| g.temp_c).max().unwrap_or(0);
        let n_procs: usize = gpus.iter().map(|g| g.processes.len()).sum();
        let left_plain = format!(
            "{}× {} {:4.1}% · {vram_used:5.1}/{vram_tot:4.0}G · {:4.0}W · {max_t}°C",
            gpus.len(),
            truncate_str(&gpu_name, 16),
            st.sm_gpu_avg_util.value,
            st.sm_gpu_total_w.value
        );
        lines.push(spread_row(
            &[
                (
                    format!(
                        "{C_MUTED}{}× {}{RESET} {C_GREEN}{:4.1}%{RESET} {C_DIM}· {vram_used:5.1}/{vram_tot:4.0}G · {:4.0}W · {max_t}°C{RESET}",
                        gpus.len(),
                        truncate_str(&gpu_name, 16),
                        st.sm_gpu_avg_util.value,
                        st.sm_gpu_total_w.value
                    ),
                    left_plain.chars().count(),
                ),
                (
                    format!("{C_DIM}procs:{n_procs}  [m]chart [v]mode [q]quit{RESET}"),
                    34,
                ),
            ],
            cfg.cols,
            1,
            1,
            2,
        ));
    }

    lines
}

#[allow(clippy::too_many_arguments)]
fn render_full(
    st: &TelemetryState,
    gpus: &[GpuDevice],
    gpu_last_ok: Option<Instant>,
    gpu_err: &str,
    gpu_enabled: bool,
    gpu_source: &str,
    belt: &mut PixelBelt,
    cfg: &RenderConfig,
) -> RenderedFrame {
    let mut lines: Vec<String> = Vec::with_capacity(cfg.rows);
    let mut hitmap = UiHitmap::default();
    let resolved_metric = cfg.chart_metric.resolve(st.engine_online);
    let badge_ansi = format_badge(st.badge_phase, st.engine_online);

    // 1. Header Bar
    let demo_tag = if cfg.demo_mode { " [DEMO]" } else { "" };
    let title_body = if let Some(ref eng) = st.engine {
        let meta = if eng.model_meta.is_empty() {
            String::new()
        } else {
            format!(" ({})", eng.model_meta)
        };
        format!(
            "[{}] {}{meta}{demo_tag}",
            eng.kind.label(),
            truncate_str(&eng.model_name, 34)
        )
    } else if !gpus.is_empty() {
        let name = gpus[0].short_name();
        let standby = if st.engine_configured {
            " · engine offline"
        } else {
            ""
        };
        format!("{}× {name} ({gpu_source}){standby}{demo_tag}", gpus.len())
    } else {
        format!("NVIDIA Telemetry ({gpu_source}){demo_tag}")
    };

    let title_plain_len = "⚡ rex-gpu  ".chars().count() + 1 + title_body.chars().count();
    let title_ansi = format!("{BOLD}{C_CYAN}⚡ rex-gpu{RESET}  {C_MUTED}{title_body}{RESET}");

    let mode_tag = cfg.chart_style.tag();
    let metric_tag = resolved_metric.unit();
    let fps_tag = format!(
        "{C_DIM}{:3}fps·{mode_tag:<3}·{metric_tag:<5} {:2.0}s{RESET}",
        cfg.target_fps, cfg.window_secs
    );
    let pause_slot = if cfg.paused {
        format!("{C_AMBER}[PAUSED]{RESET}")
    } else {
        String::new()
    };

    let right_cluster = if st.engine_online {
        format!(
            "{badge_ansi}  {C_CYAN}req:{:>2}/{:<2}{RESET}  {fps_tag} {pause_slot}",
            st.running_reqs, st.waiting_reqs
        )
    } else {
        let n_procs: usize = gpus.iter().map(|g| g.processes.len()).sum();
        format!("{badge_ansi}  {C_CYAN}procs:{n_procs:>2}{RESET}  {fps_tag} {pause_slot}")
    };
    let right_len = 9 + 2 + 10 + 2 + 20 + usize::from(cfg.paused) * 9;

    lines.push(spread_row(
        &[(title_ansi, title_plain_len), (right_cluster, right_len)],
        cfg.cols,
        1,
        1,
        2,
    ));
    lines.push(format!("{C_BORDER}{}{RESET}", "─".repeat(cfg.cols.max(10))));

    // 2. Hero KPI Row (Unified across vLLM / SGLang / 1CatRT, or Standalone GPU Standby)
    if let Some(ref eng) = st.engine {
        let trend_delta = st.sm_live_tps.target - st.sm_live_tps.value;
        let trend_glyph = if trend_delta > 15.0 {
            format!("{C_GREEN}▲{RESET}")
        } else if trend_delta < -15.0 {
            format!("{C_AMBER}▼{RESET}")
        } else {
            format!("{C_DIM}·{RESET}")
        };
        let per_req_ansi = if st.running_reqs > 0 {
            format!("{C_CYAN}({:5.1}/req){RESET}", st.sm_per_req.value)
        } else {
            format!("{C_DIM}(     idle){RESET}")
        };

        let mut kpis: Vec<(String, usize)> = vec![
            (
                format!(
                    "{BOLD}{C_WHITE}{:6.1}{RESET}{trend_glyph}{C_GREEN}tok/s{RESET} {per_req_ansi}",
                    st.sm_live_tps.value
                ),
                24,
            ),
            (
                format!("{C_MUTED}peak:{RESET}{C_GREEN}{:5.0}{RESET}", st.peak_tps),
                10,
            ),
            (
                format!(
                    "{C_MUTED}PF:{RESET}{C_AMBER}{}{RESET}",
                    fmt_rate(st.sm_pf_tps.value)
                ),
                9,
            ),
        ];

        if cfg.cols >= 88 {
            if eng.itl_p50_ms.is_some() {
                kpis.push((
                    format!(
                        "{C_CYAN}ITL:{RESET}{:4.1}/{:4.1}/{:4.1}ms",
                        st.sm_itl50.value, st.sm_itl95.value, st.sm_itl99.value
                    ),
                    20,
                ));
            }
            if eng.kv_usage_pct.is_some() {
                kpis.push((
                    format!("{C_EMERALD}KV:{:4.1}%{RESET}", st.sm_kv_pct.value),
                    8,
                ));
            }
            if eng.prefix_cache_hit_pct.is_some() {
                kpis.push((
                    format!("{C_GREEN}Cache:{:4.1}%{RESET}", st.sm_cache_pct.value),
                    11,
                ));
            }
            if eng.spec_avg_len.is_some() && cfg.cols >= 112 {
                kpis.push((
                    format!(
                        "{C_VIOLET}Spec:{RESET}{BOLD}{C_WHITE}{:4.2}x{RESET}",
                        st.sm_avg_len.value
                    ),
                    10,
                ));
            }
        }
        lines.push(spread_row(&kpis, cfg.cols, 1, 1, 2));
    } else {
        let vram_used: f64 = gpus.iter().map(|g| g.mem_used_gib).sum();
        let vram_tot: f64 = gpus.iter().map(|g| g.mem_total_gib).sum();
        let vram_pct = if vram_tot > 0.0 {
            vram_used / vram_tot * 100.0
        } else {
            0.0
        };
        let pwr_lim: f64 = gpus.iter().map(|g| g.power_limit_w).sum();
        let max_t = gpus.iter().map(|g| g.temp_c).max().unwrap_or(0);
        let active_gpus = gpus
            .iter()
            .filter(|g| g.effective_load_pct() >= 5.0 || !g.processes.is_empty())
            .count();

        let mut kpis: Vec<(String, usize)> = vec![
            (
                format!(
                    "{BOLD}{C_WHITE}{:5.1}%{RESET} {C_GREEN}avg GPU{RESET} {C_DIM}({active_gpus}/{:<2} active){RESET}",
                    st.sm_gpu_avg_util.value,
                    gpus.len()
                ),
                30,
            ),
            (
                format!(
                    "{C_EMERALD}VRAM:{RESET}{C_WHITE}{vram_used:5.1}{C_DIM}/{vram_tot:4.0}G ({vram_pct:4.1}%){RESET}"
                ),
                25,
            ),
            (
                format!(
                    "{C_AMBER}Power:{RESET}{C_WHITE}{:5.0}{C_DIM}/{pwr_lim:4.0}W{RESET}",
                    st.sm_gpu_total_w.value
                ),
                18,
            ),
        ];
        if cfg.cols >= 88 {
            kpis.push((
                format!(
                    "{C_MUTED}MaxTemp:{RESET}{}{max_t:2}°C{RESET}",
                    color_for_temp(max_t)
                ),
                13,
            ));
        }
        lines.push(spread_row(&kpis, cfg.cols, 1, 1, 2));
    }

    // 3. Calculate exact vertical budget so GPU matrix + process table fill 100% of remaining height!
    // Fixed overhead: header(2) + hero(1) + sep_after_chart(1) + optional engine detail(0 or 1)
    //                 + gpu_header(1) + sep_before_procs(1) + proc_header(2) + footer(1) = 9 or 10
    let show_engine_subrow = st.engine_online && cfg.rows >= 22;
    let two_col_gpu = cfg.cols >= 104 && gpus.len() >= 4;
    let natural_gpu_rows = if gpus.is_empty() {
        1
    } else if two_col_gpu {
        gpus.len().div_ceil(2)
    } else {
        gpus.len()
    };

    let fixed_overhead = 9 + usize::from(show_engine_subrow);
    let avail_flex = cfg.rows.saturating_sub(fixed_overhead);

    // Allocate chart height (plot rows; phase strip adds +1 row)
    let chart_h = if cfg.rows >= 30 {
        ((avail_flex as f64 * 0.36).round() as usize).clamp(6, 12)
    } else if cfg.rows >= 22 {
        ((avail_flex as f64 * 0.30).round() as usize).clamp(4, 8)
    } else {
        3
    };
    // Total chart rows including phase strip = chart_h + 1
    let rem_after_chart = avail_flex.saturating_sub(chart_h + 1);

    // Guarantee at least 3 rows for process list when height permits
    let min_proc_rows = if rem_after_chart >= 6 { 4 } else { 2 };
    let gpu_visible_rows = natural_gpu_rows
        .min(rem_after_chart.saturating_sub(min_proc_rows).max(1))
        .max(1);
    let proc_visible_rows = rem_after_chart.saturating_sub(gpu_visible_rows);

    // 4. 60 FPS Retina Pixel-Scrolling Chart + 1:1 Phase Strip
    let axis_w = 7usize;
    let chart_w = cfg.cols.saturating_sub(axis_w + 1).max(16);
    let scale_max = st.scale.display.max(10.0);
    let render_t = st.playout_t;
    let avg_vis = st.visible_avg(render_t, cfg.window_secs);
    let chart_start_row_1idx = lines.len() + 1;

    let fmt_axis = |v: f64| -> String {
        match resolved_metric {
            ResolvedMetric::GpuUtil => format!("{:4.0}% ┤", v),
            _ => format!("{:5.0} ┤", v),
        }
    };

    let wants_kitty = cfg.chart_style.is_pixel();
    let kitty_overlay = if wants_kitty {
        let mid_idx = chart_h / 2;
        for r in 0..=chart_h {
            let lbl = if r == 0 {
                fmt_axis(scale_max)
            } else if r == mid_idx && chart_h >= 4 {
                fmt_axis(scale_max * 0.5)
            } else if r == chart_h - 1 {
                if resolved_metric == ResolvedMetric::GpuUtil {
                    "   0% ┤".to_string()
                } else {
                    "    0 ┤".to_string()
                }
            } else if r == chart_h {
                "phase  ".to_string()
            } else {
                "      │".to_string()
            };
            lines.push(format!("{C_DIM}{lbl}{RESET}{}", " ".repeat(chart_w)));
        }
        let exact_px_w = (cfg.px_w * chart_w) / cfg.cols.max(1);
        let exact_px_h = (cfg.px_h * (chart_h + 1)) / cfg.rows.max(1);
        belt.render_kitty(
            &st.samples,
            render_t,
            cfg.window_secs,
            scale_max,
            chart_w,
            chart_h,
            exact_px_w,
            exact_px_h,
            cfg.cell_px_w,
            cfg.cell_px_h,
            cfg.chart_style,
        )
        .map(|payload| (chart_start_row_1idx, axis_w + 1, payload))
    } else {
        let chart_lines = render_braille_fallback(
            &st.samples,
            render_t,
            cfg.window_secs,
            scale_max,
            chart_w,
            chart_h,
        );
        let mid_idx = chart_h / 2;
        for (r, cl) in chart_lines.into_iter().enumerate() {
            let lbl = if r == 0 {
                fmt_axis(scale_max)
            } else if r == mid_idx && chart_h >= 4 {
                fmt_axis(scale_max * 0.5)
            } else if r == chart_h - 1 {
                if resolved_metric == ResolvedMetric::GpuUtil {
                    "   0% ┤".to_string()
                } else {
                    "    0 ┤".to_string()
                }
            } else if r == chart_h {
                "phase  ".to_string()
            } else {
                "      │".to_string()
            };
            lines.push(format!("{C_DIM}{lbl}{RESET}{cl}"));
        }
        None
    };

    lines.push(format!("{C_BORDER}{}{RESET}", "─".repeat(cfg.cols.max(10))));

    // 5. Optional Unified Engine Detail Row (identical across vLLM / SGLang / 1CatRT)
    if show_engine_subrow && let Some(ref eng) = st.engine {
        let tot_w: f64 = gpus.iter().map(|g| g.power_w).sum();
        let kw = tot_w / 1000.0;
        let eff = if kw > 0.1 {
            st.sm_live_tps.value / kw
        } else {
            0.0
        };
        let served_in = eng.prompt_tokens_total.unwrap_or(0);
        let served_out = eng.gen_tokens_total.unwrap_or(0);
        let qw50 = eng.qwait_p50_ms.unwrap_or(0.0);
        let qw95 = eng.qwait_p95_ms.unwrap_or(0.0);
        let preempt = eng.preemptions_total.unwrap_or(0);

        let mut items: Vec<(String, usize)> = vec![
            (
                format!(
                    "{BOLD}{C_VIOLET}ENGINE{RESET} {C_DIM}served:{C_WHITE}{:>6}{C_DIM}in/{C_GREEN}{:>6}{C_DIM}out{RESET}",
                    fmt_int(served_in),
                    fmt_int(served_out)
                ),
                33,
            ),
            (
                format!(
                    "{C_CYAN}qwait:{RESET}{qw50:4.1}/{qw95:5.1}ms {C_DIM}preempt:{preempt}{RESET}"
                ),
                27,
            ),
        ];
        if cfg.cols >= 96 {
            items.push((
                    format!(
                        "{C_AMBER}Power:{RESET}{kw:4.2}kW {C_GREEN}{eff:5.0} tok/s·kW{RESET} {C_DIM}avg:{avg_vis:5.0}{RESET}"
                    ),
                    38,
                ));
        }
        lines.push(spread_row(&items, cfg.cols, 1, 1, 2));
    }

    // 6. Adaptive GPU Matrix with Selection Cursor
    if !gpus.is_empty() {
        let age = gpu_last_ok.map(|t| t.elapsed().as_secs()).unwrap_or(0);
        let tot_w: f64 = gpus.iter().map(|g| g.power_w).sum();
        let tot_vram_used: f64 = gpus.iter().map(|g| g.mem_used_gib).sum();
        let tot_vram_cap: f64 = gpus.iter().map(|g| g.mem_total_gib).sum();
        let sel_label = match cfg.selected_gpu {
            Some(idx) => format!("{C_CYAN}selected: G{idx:02}{RESET}"),
            None => format!("{C_CYAN}selected: ALL{RESET}"),
        };
        let right_gpu_meta = if cfg.cols >= 88 {
            (
                format!(
                    "{C_DIM}VRAM:{tot_vram_used:5.1}/{tot_vram_cap:4.0}G · {tot_w:4.0}W · {gpu_source} {age}s{RESET}"
                ),
                36,
            )
        } else {
            (
                format!("{C_DIM}{tot_vram_used:.0}/{tot_vram_cap:.0}G · {tot_w:.0}W{RESET}"),
                18,
            )
        };
        hitmap.all_toggle_row = Some(lines.len() + 1);
        lines.push(spread_row(
            &[
                (
                    format!(
                        "{BOLD}{C_CYAN}GPUS ({}× {}){RESET}  {sel_label}",
                        gpus.len(),
                        truncate_str(&gpus[0].short_name(), if cfg.cols >= 88 { 24 } else { 14 })
                    ),
                    if cfg.cols >= 88 { 42 } else { 32 },
                ),
                right_gpu_meta,
            ],
            cfg.cols,
            1,
            1,
            2,
        ));

        if two_col_gpu {
            let half = gpus.len().div_ceil(2);
            let col_w = (cfg.cols.saturating_sub(5)) / 2;
            let show_mem = col_w >= 49;
            let mid_col = cfg.cols / 2;
            // Ensure selected GPU row is scrolled into view if > gpu_visible_rows
            let sel_row = cfg
                .selected_gpu
                .and_then(|id| gpus.iter().position(|g| g.idx == id))
                .map(|pos| pos % half)
                .unwrap_or(0);
            let start_row = if sel_row >= gpu_visible_rows {
                sel_row + 1 - gpu_visible_rows
            } else {
                0
            };

            for r in 0..gpu_visible_rows {
                let i = start_row + r;
                if i >= half {
                    break;
                }
                let row1 = lines.len() + 1;
                let g0 = &gpus[i];
                hitmap.gpu_cells.push((row1, 1, mid_col, g0.idx));
                let left = format_gpu_cell(
                    g0,
                    st.sm_gpu_util
                        .get(g0.idx)
                        .map(|s| s.value)
                        .unwrap_or(g0.effective_load_pct()),
                    st.sm_gpu_power
                        .get(g0.idx)
                        .map(|s| s.value)
                        .unwrap_or(g0.power_w),
                    show_mem,
                    cfg.selected_gpu == Some(g0.idx),
                );
                let right = if i + half < gpus.len() {
                    let g1 = &gpus[i + half];
                    hitmap
                        .gpu_cells
                        .push((row1, mid_col + 1, cfg.cols.max(mid_col + 1), g1.idx));
                    format_gpu_cell(
                        g1,
                        st.sm_gpu_util
                            .get(g1.idx)
                            .map(|s| s.value)
                            .unwrap_or(g1.effective_load_pct()),
                        st.sm_gpu_power
                            .get(g1.idx)
                            .map(|s| s.value)
                            .unwrap_or(g1.power_w),
                        show_mem,
                        cfg.selected_gpu == Some(g1.idx),
                    )
                } else {
                    String::new()
                };
                let cell_vis = if show_mem { 47 } else { 41 };
                lines.push(spread_row(
                    &[
                        (left, cell_vis),
                        (format!("{C_BORDER}│{RESET}"), 1),
                        (right, cell_vis),
                    ],
                    cfg.cols,
                    1,
                    1,
                    1,
                ));
            }
        } else {
            let show_mem = cfg.cols >= 68;
            let show_clk = cfg.cols >= 88;
            let sel_pos = cfg
                .selected_gpu
                .and_then(|id| gpus.iter().position(|g| g.idx == id))
                .unwrap_or(0);
            let start_row = if sel_pos >= gpu_visible_rows {
                sel_pos + 1 - gpu_visible_rows
            } else {
                0
            };
            for r in 0..gpu_visible_rows {
                let i = start_row + r;
                if i >= gpus.len() {
                    break;
                }
                let row1 = lines.len() + 1;
                let g = &gpus[i];
                hitmap.gpu_cells.push((row1, 1, cfg.cols.max(1), g.idx));
                let util = st
                    .sm_gpu_util
                    .get(g.idx)
                    .map(|s| s.value)
                    .unwrap_or(g.effective_load_pct());
                let pwr = st
                    .sm_gpu_power
                    .get(g.idx)
                    .map(|s| s.value)
                    .unwrap_or(g.power_w);
                let mut cell =
                    format_gpu_cell(g, util, pwr, show_mem, cfg.selected_gpu == Some(g.idx));
                if show_clk {
                    cell.push_str(&format!(
                        "  {C_DIM}{:4}MHz  {}p{RESET}",
                        g.sm_clock_mhz,
                        g.processes.len()
                    ));
                }
                lines.push(format!(" {cell}"));
            }
        }
    } else {
        let msg = if !gpu_enabled {
            "GPU poller paused — press [g] to enable"
        } else if gpu_err.is_empty() {
            "polling NVIDIA GPUs..."
        } else {
            gpu_err
        };
        lines.push(format!(" {BOLD}{C_CYAN}GPUS{RESET}  {C_DIM}{msg}{RESET}"));
        lines.push(format!(
            " {C_DIM}Tip: pass --gpu-host <ssh-host> to monitor remote GPUs, or --demo to preview.{RESET}"
        ));
    }

    // 7. Per-GPU Process Inspector Panel (fills all remaining vertical space cleanly!)
    lines.push(format!("{C_BORDER}{}{RESET}", "─".repeat(cfg.cols.max(10))));
    hitmap.proc_start_row = lines.len() + 1;

    let (proc_title, visible_procs, selected_total_vram_mib): (String, Vec<&GpuProcess>, f64) =
        match cfg.selected_gpu {
            Some(sel_idx) => {
                if let Some(g) = gpus.iter().find(|g| g.idx == sel_idx) {
                    let t = format!(
                        "PROCESSES · G{:02} ({}) · {} running · {:.1}/{:.0} GiB",
                        g.idx,
                        truncate_str(&g.short_name(), 22),
                        g.processes.len(),
                        g.mem_used_gib,
                        g.mem_total_gib
                    );
                    (
                        t,
                        g.processes.iter().collect(),
                        (g.mem_total_gib * 1024.0).max(1.0),
                    )
                } else {
                    ("PROCESSES · (no GPU selected)".to_string(), Vec::new(), 1.0)
                }
            }
            None => {
                let mut all: Vec<&GpuProcess> =
                    gpus.iter().flat_map(|g| g.processes.iter()).collect();
                all.sort_by(|a, b| {
                    b.mem_mib
                        .total_cmp(&a.mem_mib)
                        .then_with(|| a.gpu_idx.cmp(&b.gpu_idx))
                        .then_with(|| a.pid.cmp(&b.pid))
                });
                let total_vram: f64 = gpus.iter().map(|g| g.mem_total_gib * 1024.0).sum();
                let t = format!(
                    "PROCESSES · ALL {} GPUs · {} running",
                    gpus.len(),
                    all.len()
                );
                (t, all, total_vram.max(1.0))
            }
        };

    let total_procs = visible_procs.len();
    let scroll_max = total_procs.saturating_sub(proc_visible_rows.max(1));
    let scroll_off = cfg.proc_scroll.min(scroll_max);
    let scroll_hint = if total_procs > proc_visible_rows && proc_visible_rows > 0 {
        format!(
            "{C_DIM}{}-{}/{total_procs} [PgUp/Dn]{RESET}",
            scroll_off + 1,
            (scroll_off + proc_visible_rows).min(total_procs)
        )
    } else {
        format!("{C_DIM}[↑↓←→]select GPU  [a]all/single{RESET}")
    };

    lines.push(spread_row(
        &[
            (
                format!("{BOLD}{C_EMERALD}{proc_title}{RESET}"),
                proc_title.chars().count(),
            ),
            (scroll_hint, 31),
        ],
        cfg.cols,
        1,
        1,
        2,
    ));

    // Process table column header (responsive to terminal width)
    let wide_table = cfg.cols >= 96;
    let mid_table = cfg.cols >= 66;
    let show_gpu_col = cfg.selected_gpu.is_none();

    if wide_table {
        if show_gpu_col {
            lines.push(format!(
                " {C_DIM}{:<4} {:>7} {:<10} {:<4} {:>7} {:>6} {:>6} {:>9}  {}{RESET}",
                "GPU", "PID", "USER", "TYPE", "VRAM", "%MEM", "CPU%", "TIME", "COMMAND"
            ));
        } else {
            lines.push(format!(
                " {C_DIM}{:>7} {:<10} {:<4} {:>7} {:>6} {:>6} {:>9}  {}{RESET}",
                "PID", "USER", "TYPE", "VRAM", "%MEM", "CPU%", "TIME", "COMMAND"
            ));
        }
    } else if mid_table {
        if show_gpu_col {
            lines.push(format!(
                " {C_DIM}{:<4} {:>7} {:<9} {:>7}  {}{RESET}",
                "GPU", "PID", "USER", "VRAM", "COMMAND"
            ));
        } else {
            lines.push(format!(
                " {C_DIM}{:>7} {:<9} {:<4} {:>7}  {}{RESET}",
                "PID", "USER", "TYPE", "VRAM", "COMMAND"
            ));
        }
    } else {
        lines.push(format!(
            " {C_DIM}{:>7} {:>7}  {}{RESET}",
            "PID", "VRAM", "COMMAND"
        ));
    }

    // Reserve 1 final row for footer; fill every remaining row inside the process panel
    let target_before_footer = cfg.rows.saturating_sub(1);
    let actual_proc_slots = target_before_footer.saturating_sub(lines.len());

    if visible_procs.is_empty() {
        if actual_proc_slots > 0 {
            let idle_msg = match cfg.selected_gpu {
                Some(idx) => format!(
                    " {C_DIM}Idle — no active compute or graphics processes on G{idx:02}{RESET}"
                ),
                None => format!(" {C_DIM}Idle — no active GPU processes detected{RESET}"),
            };
            lines.push(idle_msg);
        }
    } else {
        for p in visible_procs
            .iter()
            .skip(scroll_off)
            .take(actual_proc_slots)
        {
            let gpu_vram_mib = gpus
                .iter()
                .find(|g| g.idx == p.gpu_idx)
                .map(|g| (g.mem_total_gib * 1024.0).max(1.0))
                .unwrap_or(selected_total_vram_mib);
            let pct = (p.mem_mib / gpu_vram_mib * 100.0).clamp(0.0, 100.0);
            let mem_col = if pct >= 70.0 {
                C_AMBER
            } else if pct >= 25.0 {
                C_GREEN
            } else {
                C_CYAN
            };
            let user_s = truncate_str(&p.user, 10);

            if wide_table {
                let prefix_w = if show_gpu_col { 61 } else { 56 };
                let cmd_w = cfg.cols.saturating_sub(prefix_w + 2).max(12);
                let cmd_s = truncate_str(&p.command, cmd_w);
                if show_gpu_col {
                    lines.push(format!(
                        " {C_CYAN}G{:02}{RESET}  {C_WHITE}{:>7}{RESET} {C_MUTED}{:<10}{RESET} {C_VIOLET}{:<4}{RESET} {mem_col}{:>7}{RESET} {C_DIM}{:5.1}%{RESET} {C_WHITE}{:5.1}%{RESET} {C_DIM}{:>9}{RESET}  {C_WHITE}{cmd_s}{RESET}",
                        p.gpu_idx,
                        p.pid,
                        user_s,
                        p.proc_type,
                        fmt_mem_mib(p.mem_mib),
                        pct,
                        p.cpu_pct,
                        truncate_str(&p.elapsed, 9)
                    ));
                } else {
                    lines.push(format!(
                        " {C_WHITE}{:>7}{RESET} {C_MUTED}{:<10}{RESET} {C_VIOLET}{:<4}{RESET} {mem_col}{:>7}{RESET} {C_DIM}{:5.1}%{RESET} {C_WHITE}{:5.1}%{RESET} {C_DIM}{:>9}{RESET}  {C_WHITE}{cmd_s}{RESET}",
                        p.pid,
                        user_s,
                        p.proc_type,
                        fmt_mem_mib(p.mem_mib),
                        pct,
                        p.cpu_pct,
                        truncate_str(&p.elapsed, 9)
                    ));
                }
            } else if mid_table {
                let prefix_w = 34usize;
                let cmd_w = cfg.cols.saturating_sub(prefix_w + 2).max(10);
                let cmd_s = truncate_str(&p.command, cmd_w);
                if show_gpu_col {
                    lines.push(format!(
                        " {C_CYAN}G{:02}{RESET}  {C_WHITE}{:>7}{RESET} {C_MUTED}{:<9}{RESET} {mem_col}{:>7}{RESET}  {C_WHITE}{cmd_s}{RESET}",
                        p.gpu_idx,
                        p.pid,
                        truncate_str(&p.user, 9),
                        fmt_mem_mib(p.mem_mib)
                    ));
                } else {
                    lines.push(format!(
                        " {C_WHITE}{:>7}{RESET} {C_MUTED}{:<9}{RESET} {C_VIOLET}{:<4}{RESET} {mem_col}{:>7}{RESET}  {C_WHITE}{cmd_s}{RESET}",
                        p.pid,
                        truncate_str(&p.user, 9),
                        p.proc_type,
                        fmt_mem_mib(p.mem_mib)
                    ));
                }
            } else {
                let cmd_w = cfg.cols.saturating_sub(20).max(8);
                let cmd_s = truncate_str(&p.command, cmd_w);
                lines.push(format!(
                    " {C_WHITE}{:>7}{RESET} {mem_col}{:>7}{RESET}  {C_WHITE}{cmd_s}{RESET}",
                    p.pid,
                    fmt_mem_mib(p.mem_mib)
                ));
            }
        }
    }

    // Pad remaining lines so the footer anchors cleanly to the very bottom row
    while lines.len() < target_before_footer {
        lines.push(String::new());
    }

    // 8. Bottom Footer Bar
    let legend = if st.engine_online {
        format!(
            "{C_GREEN}■{C_DIM}decode {C_CYAN}■{C_DIM}yield {C_AMBER}■{C_DIM}prefill · Rex 60fps/OSC-7501{RESET}"
        )
    } else {
        format!(
            "{C_GREEN}■{C_DIM}active {C_CYAN}■{C_DIM}busy {C_AMBER}■{C_DIM}peak · Rex 60fps/OSC-7501{RESET}"
        )
    };
    lines.push(spread_row(
        &[
            (
                format!(
                    "{C_DIM}[↑↓←→]gpu [a]all [m]metric [v]dot/blk [[/]]win [f]fps [p]pause [q]quit{RESET}"
                ),
                70,
            ),
            (legend, 45),
        ],
        cfg.cols,
        1,
        1,
        2,
    ));

    RenderedFrame {
        lines,
        wants_kitty,
        kitty_overlay,
        hitmap,
    }
}

fn format_gpu_cell(
    g: &GpuDevice,
    eff_util: f64,
    smooth_w: f64,
    show_mem: bool,
    selected: bool,
) -> String {
    let col = color_for_util(eff_util);
    let bar = make_bar(eff_util / 100.0, 8, col);
    let aliased = g.power_w > (g.power_limit_w * 0.65).max(180.0) && g.sm_util + 25.0 < eff_util;
    let mark = if aliased { "*" } else { "%" };
    let t_col = color_for_temp(g.temp_c);
    let (prefix_bg, cursor, id_col) = if selected {
        (BG_SEL, format!("{BOLD}{C_CYAN}▶{RESET}{BG_SEL}"), C_WHITE)
    } else {
        ("", " ".to_string(), C_MUTED)
    };
    let p_tag = if g.processes.is_empty() {
        format!("{C_DIM}· {RESET}")
    } else {
        format!("{C_EMERALD}{}p{RESET}", g.processes.len().min(9))
    };

    if show_mem {
        format!(
            "{prefix_bg}{cursor}{id_col}G{:02}{RESET}{prefix_bg} {bar}{prefix_bg} {col}{:3.0}{mark}{RESET}{prefix_bg} {C_DIM}M:{:2.0}%{RESET}{prefix_bg} {:4.1}/{:.0}G {t_col}{:2}°C{RESET}{prefix_bg} {:3.0}W {p_tag}{RESET}",
            g.idx, eff_util, g.mem_util, g.mem_used_gib, g.mem_total_gib, g.temp_c, smooth_w
        )
    } else {
        format!(
            "{prefix_bg}{cursor}{id_col}G{:02}{RESET}{prefix_bg} {bar}{prefix_bg} {col}{:3.0}{mark}{RESET}{prefix_bg} {:4.1}/{:.0}G {t_col}{:2}°C{RESET}{prefix_bg} {:3.0}W {p_tag}{RESET}",
            g.idx, eff_util, g.mem_used_gib, g.mem_total_gib, g.temp_c, smooth_w
        )
    }
}
