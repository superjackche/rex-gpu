use std::collections::VecDeque;
use std::io::Write;

use flate2::Compression;
use flate2::write::ZlibEncoder;

use crate::telemetry::{Phase, TimeSample};

const ESC: &str = "\x1b";
const RESET: &str = "\x1b[0m";
const BRAILLE_BASE: u32 = 0x2800;
const BRAILLE_BITS: [[u32; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartStyle {
    /// 60fps 1:1 Retina pixel-scrolling Strata dot-matrix bars (default in Rex).
    PixelDots,
    /// 60fps 1:1 Retina pixel-scrolling solid filled blocks.
    PixelBlocks,
    /// Plain-terminal cell-locked Unicode Braille fallback (for non-Kitty terminals / tmux).
    TextBraille,
}

impl ChartStyle {
    pub fn toggle(self, kitty_supported: bool) -> Self {
        if !kitty_supported {
            return ChartStyle::TextBraille;
        }
        match self {
            ChartStyle::PixelDots => ChartStyle::PixelBlocks,
            ChartStyle::PixelBlocks => ChartStyle::PixelDots,
            ChartStyle::TextBraille => ChartStyle::PixelDots,
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            ChartStyle::PixelDots => "DOT",
            ChartStyle::PixelBlocks => "BLK",
            ChartStyle::TextBraille => "BR",
        }
    }

    pub fn is_pixel(self) -> bool {
        matches!(self, ChartStyle::PixelDots | ChartStyle::PixelBlocks)
    }
}

/// Fast pure-Rust Base64 encoder (used for Kitty Graphics & Rex OSC 7501).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub fn kitty_delete_cmd() -> &'static str {
    "\x1b_Ga=d,d=I,i=1,q=2;\x1b\\\x1b_Ga=d,d=I,i=2,q=2;\x1b\\"
}

/// Point lookup at timestamp `t` (fallback when a fixed bar bucket has no raw poll inside it).
pub fn sample_at(samples: &VecDeque<TimeSample>, t: f64) -> Option<(f64, Phase)> {
    let first = samples.front()?;
    if t < first.t {
        return None;
    }
    let last = samples.back()?;
    if t >= last.t {
        return Some((last.value, last.phase));
    }
    let mut lo = 0usize;
    let mut hi = samples.len() - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if samples[mid].t <= t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let s0 = &samples[lo];
    let s1 = &samples[hi];
    let span = (s1.t - s0.t).max(1e-6);
    let u = ((t - s0.t) / span).clamp(0.0, 1.0);
    let val = (s0.value + (s1.value - s0.value) * u).max(0.0);
    let phase = if u < 0.5 { s0.phase } else { s1.phase };
    Some((val, phase))
}

/// Evaluates an IMMUTABLE fixed time bucket `[t0, t1)` belonging to one rigid bar on the belt.
fn sample_bucket(samples: &VecDeque<TimeSample>, t0: f64, t1: f64) -> Option<(f64, Phase)> {
    let first = samples.front()?;
    if t1 < first.t {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = samples.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if samples[mid].t < t0 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let mut sum = 0.0;
    let mut cnt = 0usize;
    let mut best_ph = Phase::Idle;
    let mut idx = lo;
    while idx < samples.len() && samples[idx].t < t1 {
        let s = &samples[idx];
        sum += s.value;
        cnt += 1;
        if s.phase.priority() >= best_ph.priority() {
            best_ph = s.phase;
        }
        idx += 1;
    }
    if cnt > 0 {
        Some((sum / cnt as f64, best_ph))
    } else {
        sample_at(samples, 0.5 * (t0 + t1))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_rect(
    buf: &mut [u8],
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgba: [u8; 4],
) {
    let cx0 = x0.max(0) as usize;
    let cx1 = x1.min(w as i32).max(0) as usize;
    let cy0 = y0.max(0) as usize;
    let cy1 = y1.min(h as i32).max(0) as usize;
    if cx0 >= cx1 || cy0 >= cy1 {
        return;
    }
    for y in cy0..cy1 {
        let row_off = y * w * 4;
        for x in cx0..cx1 {
            let i = row_off + x * 4;
            buf[i] = rgba[0];
            buf[i + 1] = rgba[1];
            buf[i + 2] = rgba[2];
            buf[i + 3] = rgba[3];
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BakedTexture {
    image_id: u32,
    view_w: usize,
    h: usize,
    chart_cols: usize,
    total_rows: usize,
    base_scroll_px: i64,
    runway_px: i64,
    scale_q: i64,
    style: ChartStyle,
    window_ms: i64,
}

/// 60 FPS Hardware GPU UV-Scrolling Retina Conveyor-Belt Renderer.
pub struct PixelBelt {
    rgba: Vec<u8>,
    zbuf: Vec<u8>,
    baked: Option<BakedTexture>,
    last_placed_dx: Option<i64>,
    next_image_id: u32,
}

impl PixelBelt {
    pub fn new() -> Self {
        Self {
            rgba: Vec::new(),
            zbuf: Vec::new(),
            baked: None,
            last_placed_dx: None,
            next_image_id: 1,
        }
    }

    pub fn invalidate(&mut self) {
        self.baked = None;
        self.last_placed_dx = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_kitty(
        &mut self,
        samples: &VecDeque<TimeSample>,
        playout_t: f64,
        window_secs: f64,
        scale_max: f64,
        chart_cols: usize,
        chart_rows: usize,
        exact_px_w: usize,
        exact_px_h: usize,
        cell_px_w: usize,
        cell_px_h: usize,
        style: ChartStyle,
    ) -> Option<String> {
        let total_rows = chart_rows + 1;
        let raw_w = exact_px_w.max(120);
        let raw_h = exact_px_h.max(48);
        let scale_down = (raw_w as f64 / 3840.0).max(raw_h as f64 / 640.0).max(1.0);
        let view_w = ((raw_w as f64 / scale_down).round() as usize).max(120);
        let h = ((raw_h as f64 / scale_down).round() as usize).max(48);

        let stride_px: i64 = match style {
            ChartStyle::PixelBlocks => (cell_px_w as i64).clamp(5, 20),
            ChartStyle::PixelDots => ((cell_px_w as f32 * 0.55).round() as i64).clamp(4, 12),
            ChartStyle::TextBraille => 8,
        };
        let px_per_sec = view_w as f64 / window_secs.max(5.0);
        let bar_dt = (stride_px as f64 / px_per_sec).max(0.05);

        let belt_t = (playout_t - bar_dt).max(0.0);
        let scroll_px = (belt_t * px_per_sec).round() as i64;
        let scale_q = (scale_max * 2.0).round() as i64;
        let window_ms = (window_secs * 1000.0).round() as i64;

        // FAST PATH: Hardware GPU UV-crop scroll in ~78 bytes — ZERO texture upload!
        if let Some(b) = self.baked {
            let compatible = b.view_w == view_w
                && b.h == h
                && b.chart_cols == chart_cols
                && b.total_rows == total_rows
                && b.scale_q == scale_q
                && b.style == style
                && b.window_ms == window_ms
                && scroll_px >= b.base_scroll_px
                && scroll_px <= b.base_scroll_px + b.runway_px;
            if compatible {
                let dx = scroll_px - b.base_scroll_px;
                if self.last_placed_dx == Some(dx) {
                    return None;
                }
                self.last_placed_dx = Some(dx);
                return Some(format!(
                    "{ESC}_Ga=p,i={},p=1,x={dx},y=0,w={view_w},h={h},c={chart_cols},r={total_rows},C=1,q=2;{ESC}\\",
                    b.image_id
                ));
            }
        }

        let latest_t = samples.back().map(|s| s.t).unwrap_or(0.0);
        let finalized_scroll_px = ((latest_t - bar_dt).max(0.0) * px_per_sec).floor() as i64;
        let max_runway_px = ((0.75 * px_per_sec).round() as i64).clamp(16, 72);
        let runway_px = (finalized_scroll_px - scroll_px).clamp(0, max_runway_px);
        let tex_w = view_w + runway_px as usize;

        let dpr = ((cell_px_h as f32) / 14.0).clamp(1.0, 2.6);
        let needed = tex_w * h * 4;
        self.rgba.resize(needed, 0);
        self.rgba.fill(0);

        let plot_band_h = ((h * chart_rows) / total_rows.max(1)).max(24);
        let row_h = h.saturating_sub(plot_band_h).max(8);
        let plot_top = (2.0 * dpr).round() as usize;
        let plot_bottom = plot_band_h
            .saturating_sub((row_h / 2).min((5.0 * dpr).round() as usize))
            .max(plot_top + 12);
        let plot_span = (plot_bottom - plot_top).max(1) as f64;
        let tape_h =
            ((row_h as f32 * 0.48).round() as usize).clamp(5, row_h.saturating_sub(2).max(5));
        let tape_y0 =
            (plot_band_h + (row_h.saturating_sub(tape_h)) / 2).min(h.saturating_sub(tape_h));
        let tape_y1 = (tape_y0 + tape_h).min(h);
        let denom = scale_max.max(10.0);

        for frac in [0.25_f64, 0.50, 0.75] {
            let gy = (plot_bottom as f64 - frac * plot_span).round() as i32;
            fill_rect(
                &mut self.rgba,
                tex_w,
                h,
                0,
                gy,
                tex_w as i32,
                gy + 1,
                [71, 85, 105, 42],
            );
        }
        fill_rect(
            &mut self.rgba,
            tex_w,
            h,
            0,
            plot_bottom as i32,
            tex_w as i32,
            plot_bottom as i32 + 1,
            [71, 85, 105, 130],
        );
        fill_rect(
            &mut self.rgba,
            tex_w,
            h,
            0,
            tape_y0 as i32,
            tex_w as i32,
            tape_y1 as i32,
            [30, 41, 59, 130],
        );

        let first_bar = ((scroll_px - view_w as i64).div_euclid(stride_px)) - 1;
        let last_bar = (scroll_px + runway_px).div_euclid(stride_px) + 1;
        let dot_sz = ((2.0 * dpr).round() as i32).clamp(2, 6);
        let dot_step = ((3.4 * dpr).round() as i32).clamp(3, 9);

        for bar_id in first_bar..=last_bar {
            if bar_id < 0 {
                continue;
            }
            let x0 = (view_w as i64 + bar_id * stride_px - scroll_px) as i32;
            let x1 = x0 + stride_px as i32;
            if x1 <= 0 || x0 >= tex_w as i32 {
                continue;
            }

            let t0 = bar_id as f64 * bar_dt;
            let t1 = (bar_id + 1) as f64 * bar_dt;
            let Some((val, phase)) = sample_bucket(samples, t0, t1) else {
                continue;
            };

            let (r, g, b) = phase.rgb();
            let norm = (val / denom).clamp(0.0, 1.0);
            let bar_h = (norm * plot_span).round() as i32;
            let y_top = (plot_bottom as i32 - bar_h).max(plot_top as i32);

            match style {
                ChartStyle::PixelDots => {
                    let dx0 = x0 + ((stride_px as i32 - dot_sz).max(0) / 2);
                    let dx1 = (dx0 + dot_sz).min(x1);
                    let mut py = plot_bottom as i32 - dot_sz;
                    while py >= y_top && bar_h > 0 {
                        fill_rect(
                            &mut self.rgba,
                            tex_w,
                            h,
                            dx0,
                            py,
                            dx1,
                            py + dot_sz,
                            [r, g, b, 245],
                        );
                        py -= dot_step;
                    }
                }
                ChartStyle::PixelBlocks => {
                    if bar_h > 0 {
                        fill_rect(
                            &mut self.rgba,
                            tex_w,
                            h,
                            x0,
                            y_top,
                            x1,
                            plot_bottom as i32,
                            [r, g, b, 232],
                        );
                        let cap_h = (dpr.round() as i32).clamp(1, 3);
                        fill_rect(
                            &mut self.rgba,
                            tex_w,
                            h,
                            x0,
                            y_top,
                            x1,
                            (y_top + cap_h).min(plot_bottom as i32),
                            [
                                r.saturating_add(35),
                                g.saturating_add(35),
                                b.saturating_add(35),
                                255,
                            ],
                        );
                    }
                }
                ChartStyle::TextBraille => {}
            }

            fill_rect(
                &mut self.rgba,
                tex_w,
                h,
                x0,
                tape_y0 as i32,
                x1,
                tape_y1 as i32,
                [r, g, b, 240],
            );
        }

        self.zbuf.clear();
        {
            let mut enc = ZlibEncoder::new(&mut self.zbuf, Compression::new(3));
            let _ = enc.write_all(&self.rgba);
            let _ = enc.finish();
        }
        let b64 = base64_encode(&self.zbuf);
        let bytes = b64.as_bytes();
        let chunk_sz = 4096usize;

        let new_id = self.next_image_id;
        let old_id = self.baked.map(|b| b.image_id);
        self.next_image_id = if new_id == 1 { 2 } else { 1 };

        let mut out = String::with_capacity(b64.len() + 256);
        let mut offset = 0usize;
        let mut first = true;
        while offset < bytes.len() {
            let end = (offset + chunk_sz).min(bytes.len());
            let more = if end < bytes.len() { 1 } else { 0 };
            let slice = &b64[offset..end];
            if first {
                out.push_str(&format!(
                    "{ESC}_Ga=T,f=32,o=z,i={new_id},p=1,s={tex_w},v={h},x=0,y=0,w={view_w},h={h},c={chart_cols},r={total_rows},C=1,q=2,m={more};{slice}{ESC}\\"
                ));
                first = false;
            } else {
                out.push_str(&format!("{ESC}_Gm={more};{slice}{ESC}\\"));
            }
            offset = end;
        }
        if let Some(oid) = old_id
            && oid != new_id
        {
            out.push_str(&format!("{ESC}_Ga=d,d=I,i={oid},q=2;{ESC}\\"));
        }

        self.baked = Some(BakedTexture {
            image_id: new_id,
            view_w,
            h,
            chart_cols,
            total_rows,
            base_scroll_px: scroll_px,
            runway_px,
            scale_q,
            style,
            window_ms,
        });
        self.last_placed_dx = Some(0);
        Some(out)
    }
}

pub fn render_braille_fallback(
    samples: &VecDeque<TimeSample>,
    render_t: f64,
    window_secs: f64,
    scale_max: f64,
    chart_cols: usize,
    chart_rows: usize,
) -> Vec<String> {
    let n_cols = chart_cols.max(8);
    let n_rows = chart_rows.max(2);
    let px_h = n_rows * 4;
    let denom = scale_max.max(10.0);
    let col_dt = (window_secs / n_cols as f64).max(0.08);
    let latest_cell = (render_t / col_dt).floor() as i64 - 1;

    let mut slots = vec![(false, 0.0_f64, 0.0_f64, Phase::Idle); n_cols];
    for (col, slot) in slots.iter_mut().enumerate() {
        let cell_id = latest_cell - (n_cols as i64 - 1 - col as i64);
        if cell_id < 0 {
            continue;
        }
        let t0 = cell_id as f64 * col_dt;
        let tm = (cell_id as f64 + 0.5) * col_dt;
        let t1 = (cell_id + 1) as f64 * col_dt;
        let l = sample_bucket(samples, t0, tm);
        let r = sample_bucket(samples, tm, t1);
        match (l, r) {
            (Some((lv, lp)), Some((rv, rp))) => {
                *slot = (true, lv, rv, if lv >= rv { lp } else { rp });
            }
            (Some((lv, lp)), None) => *slot = (true, lv, 0.0, lp),
            (None, Some((rv, rp))) => *slot = (true, 0.0, rv, rp),
            (None, None) => {}
        }
    }

    let mut lines = Vec::with_capacity(n_rows + 1);
    for row in 0..n_rows {
        let y_top = (n_rows - row) * 4 - 1;
        let mut s = String::with_capacity(n_cols * 16);
        let mut last_rgb: Option<(u8, u8, u8)> = None;
        for &(has, lv, rv, ph) in &slots {
            let mut bits = 0u32;
            if has {
                for (sub_x, col_bits) in BRAILLE_BITS.iter().enumerate() {
                    let v = if sub_x == 0 { lv } else { rv };
                    let h_px = ((v / denom) * px_h as f64).round().clamp(0.0, px_h as f64) as usize;
                    for (sub_y, &bit) in col_bits.iter().enumerate() {
                        if y_top.saturating_sub(sub_y) < h_px {
                            bits |= bit;
                        }
                    }
                }
            }
            if bits != 0 {
                let rgb = ph.rgb();
                if last_rgb != Some(rgb) {
                    s.push_str(&format!("{ESC}[38;2;{};{};{}m", rgb.0, rgb.1, rgb.2));
                    last_rgb = Some(rgb);
                }
                s.push(char::from_u32(BRAILLE_BASE + bits).unwrap_or(' '));
            } else if row == n_rows - 1 {
                let rgb = (51, 65, 85);
                if last_rgb != Some(rgb) {
                    s.push_str("\x1b[38;2;51;65;85m");
                    last_rgb = Some(rgb);
                }
                s.push('·');
            } else {
                s.push(' ');
            }
        }
        s.push_str(RESET);
        lines.push(s);
    }

    let mut ribbon = String::with_capacity(n_cols * 16);
    let mut last_fg: Option<(u8, u8, u8)> = None;
    for &(has, _, _, ph) in &slots {
        let fg = if has { ph.rgb() } else { (30, 41, 59) };
        if last_fg != Some(fg) {
            ribbon.push_str(&format!("{ESC}[38;2;{};{};{}m", fg.0, fg.1, fg.2));
            last_fg = Some(fg);
        }
        ribbon.push('▄');
    }
    ribbon.push_str(RESET);
    lines.push(ribbon);
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_uv_scroll_reuses_baked_texture_for_dozens_of_frames() {
        let mut q = VecDeque::new();
        for i in 0..400 {
            let t = i as f64 * 0.15;
            q.push_back(TimeSample {
                t,
                value: if i % 2 == 0 { 800.0 } else { 200.0 },
                phase: Phase::Decode,
            });
        }
        let mut belt = PixelBelt::new();
        let first = belt
            .render_kitty(
                &q,
                20.0,
                40.0,
                1000.0,
                174,
                10,
                2436,
                308,
                14,
                28,
                ChartStyle::PixelDots,
            )
            .expect("first bake must emit a=T");
        assert!(first.contains("a=T,f=32,o=z,i=1,p=1"));

        let mut uv_moves = 0usize;
        for f in 1..=30 {
            let t = 20.0 + f as f64 * (1.0 / 60.0);
            if let Some(cmd) = belt.render_kitty(
                &q,
                t,
                40.0,
                1000.0,
                174,
                10,
                2436,
                308,
                14,
                28,
                ChartStyle::PixelDots,
            ) {
                assert!(cmd.contains("a=p,i=1,p=1,x="));
                assert!(cmd.len() < 120);
                uv_moves += 1;
            }
        }
        assert!(uv_moves >= 25);
    }
}
