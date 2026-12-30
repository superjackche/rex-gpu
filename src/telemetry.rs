use std::collections::VecDeque;
use std::time::Instant;

use crate::engine::{EngineKind, UnifiedEngineSample};
use crate::gpu::{GpuDevice, GpuProcess};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Idle,
    Decode,
    Yield,
    Prefill,
    Stalled,
}

impl Phase {
    pub fn priority(self) -> u8 {
        match self {
            Phase::Idle => 0,
            Phase::Decode => 1,
            Phase::Yield => 2,
            Phase::Prefill => 3,
            Phase::Stalled => 4,
        }
    }

    pub fn label(self, engine_online: bool) -> &'static str {
        if !engine_online {
            return match self {
                Phase::Idle => "STANDBY",
                Phase::Decode => "ACTIVE",
                Phase::Yield => "BUSY",
                Phase::Prefill => "PEAK",
                Phase::Stalled => "THERMAL",
            };
        }
        match self {
            Phase::Idle => "IDLE",
            Phase::Decode => "DECODE",
            Phase::Yield => "YIELD",
            Phase::Prefill => "PREFILL",
            Phase::Stalled => "STALLED",
        }
    }

    pub fn rgb(self) -> (u8, u8, u8) {
        match self {
            Phase::Idle => (71, 85, 105),
            Phase::Decode => (52, 211, 153),
            Phase::Yield => (56, 189, 248),
            Phase::Prefill => (251, 191, 36),
            Phase::Stalled => (248, 113, 113),
        }
    }

    pub fn bg_rgb(self) -> (u8, u8, u8) {
        match self {
            Phase::Idle => (30, 41, 59),
            Phase::Decode => (6, 78, 59),
            Phase::Yield => (13, 82, 92),
            Phase::Prefill => (120, 53, 15),
            Phase::Stalled => (127, 29, 29),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartMetric {
    Auto,
    TokenSpeed,
    GpuUtil,
    PowerWatts,
}

impl ChartMetric {
    pub fn cycle(self) -> Self {
        match self {
            Self::Auto => Self::GpuUtil,
            Self::GpuUtil => Self::PowerWatts,
            Self::PowerWatts => Self::TokenSpeed,
            Self::TokenSpeed => Self::Auto,
        }
    }

    pub fn resolve(self, engine_online: bool) -> ResolvedMetric {
        match self {
            Self::Auto => {
                if engine_online {
                    ResolvedMetric::TokenSpeed
                } else {
                    ResolvedMetric::GpuUtil
                }
            }
            Self::TokenSpeed => {
                if engine_online {
                    ResolvedMetric::TokenSpeed
                } else {
                    ResolvedMetric::GpuUtil
                }
            }
            Self::GpuUtil => ResolvedMetric::GpuUtil,
            Self::PowerWatts => ResolvedMetric::PowerWatts,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedMetric {
    TokenSpeed,
    GpuUtil,
    PowerWatts,
}

impl ResolvedMetric {
    pub fn unit(self) -> &'static str {
        match self {
            Self::TokenSpeed => "tok/s",
            Self::GpuUtil => "GPU%",
            Self::PowerWatts => "W",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimeSample {
    pub t: f64,
    pub value: f64,
    pub phase: Phase,
}

#[derive(Debug, Clone)]
struct CounterSample {
    t: f64,
    gen_toks: u64,
    prompt_toks: u64,
}

/// Critically-damped exponential smoother for buttery high-FPS counter transitions.
#[derive(Debug, Clone, Copy)]
pub struct SmoothVal {
    pub value: f64,
    pub target: f64,
    initialized: bool,
}

impl SmoothVal {
    pub fn new(initial: f64) -> Self {
        Self {
            value: initial,
            target: initial,
            initialized: false,
        }
    }

    pub fn set_target(&mut self, target: f64) {
        if !self.initialized {
            self.value = target;
            self.target = target;
            self.initialized = true;
        } else {
            self.target = target;
        }
    }

    pub fn step(&mut self, dt: f64, tau: f64) {
        if !self.initialized {
            return;
        }
        let alpha = 1.0 - (-dt / tau.max(0.01)).exp();
        self.value += (self.target - self.value) * alpha;
        if (self.target - self.value).abs() < 0.02 {
            self.value = self.target;
        }
    }
}

const NICE_TICKS: &[f64] = &[
    100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0, 2000.0, 2500.0,
    3000.0, 4000.0, 6000.0, 8000.0, 10000.0,
];

fn snap_nice_ceil(v: f64) -> f64 {
    for &tick in NICE_TICKS {
        if tick >= v {
            return tick;
        }
    }
    ((v / 1000.0).ceil() * 1000.0).max(100.0)
}

#[derive(Debug, Clone)]
pub struct DynamicScale {
    pub target: f64,
    pub display: f64,
    high_since: Option<f64>,
    low_since: Option<f64>,
}

impl DynamicScale {
    pub fn new(initial: f64) -> Self {
        Self {
            target: initial,
            display: initial,
            high_since: None,
            low_since: None,
        }
    }

    pub fn reset(&mut self, initial: f64) {
        self.target = initial;
        self.display = initial;
        self.high_since = None;
        self.low_since = None;
    }

    pub fn update(
        &mut self,
        now: f64,
        dt: f64,
        visible_p98: f64,
        visible_max: f64,
        min_scale: f64,
    ) {
        let peak_ref = visible_p98.max(visible_max * 0.92).max(min_scale * 0.25);

        if peak_ref > self.target * 0.92 {
            self.low_since = None;
            let since = *self.high_since.get_or_insert(now);
            if now - since >= 0.30 {
                self.target = snap_nice_ceil((peak_ref * 1.15).max(min_scale));
                self.high_since = None;
            }
        } else if peak_ref < self.target * 0.55 && self.target > min_scale {
            self.high_since = None;
            let since = *self.low_since.get_or_insert(now);
            if now - since >= 6.0 {
                let next = snap_nice_ceil((peak_ref * 1.25).max(min_scale));
                if next < self.target {
                    self.target = next;
                }
                self.low_since = None;
            }
        } else {
            self.high_since = None;
            self.low_since = None;
        }

        let alpha = 1.0 - (-dt / 0.16).exp();
        self.display += (self.target - self.display) * alpha;
        if (self.target - self.display).abs() < 4.0 {
            self.display = self.target;
        }
    }
}

pub struct TelemetryState {
    pub t0: Instant,
    pub engine_online: bool,
    pub engine_configured: bool,
    pub engine_endpoint: String,
    pub engine: Option<UnifiedEngineSample>,
    pub samples: VecDeque<TimeSample>,
    counters: VecDeque<CounterSample>,
    pub peak_tps: f64,
    pub live_tps_raw: f64,
    pub tick_tps_raw: f64,
    pub prefill_tps_raw: f64,
    pub per_req_raw: f64,
    pub running_reqs: i64,
    pub waiting_reqs: i64,
    pub live_phase: Phase,
    pub badge_phase: Phase,
    badge_cand: Phase,
    badge_cand_since: f64,
    prev_pfy: Option<u64>,
    pub last_dpfy: u64,
    pub playout_t: f64,
    pub scale: DynamicScale,
    pub last_chart_metric: ResolvedMetric,
    last_gpu_sample_t: f64,
    // Smooth high-FPS display values
    pub sm_live_tps: SmoothVal,
    pub sm_per_req: SmoothVal,
    pub sm_step_tps: SmoothVal,
    pub sm_pf_tps: SmoothVal,
    pub sm_avg_len: SmoothVal,
    pub sm_live_acc: SmoothVal,
    pub sm_itl50: SmoothVal,
    pub sm_itl95: SmoothVal,
    pub sm_itl99: SmoothVal,
    pub sm_kv_pct: SmoothVal,
    pub sm_cache_pct: SmoothVal,
    pub sm_gpu_avg_util: SmoothVal,
    pub sm_gpu_total_w: SmoothVal,
    pub sm_gpu_util: Vec<SmoothVal>,
    pub sm_gpu_power: Vec<SmoothVal>,
}

impl TelemetryState {
    pub fn new() -> Self {
        Self {
            t0: Instant::now(),
            engine_online: false,
            engine_configured: false,
            engine_endpoint: String::new(),
            engine: None,
            samples: VecDeque::with_capacity(2048),
            counters: VecDeque::with_capacity(32),
            peak_tps: 0.0,
            live_tps_raw: 0.0,
            tick_tps_raw: 0.0,
            prefill_tps_raw: 0.0,
            per_req_raw: 0.0,
            running_reqs: 0,
            waiting_reqs: 0,
            live_phase: Phase::Idle,
            badge_phase: Phase::Idle,
            badge_cand: Phase::Idle,
            badge_cand_since: 0.0,
            prev_pfy: None,
            last_dpfy: 0,
            playout_t: 0.0,
            scale: DynamicScale::new(100.0),
            last_chart_metric: ResolvedMetric::GpuUtil,
            last_gpu_sample_t: -1.0,
            sm_live_tps: SmoothVal::new(0.0),
            sm_per_req: SmoothVal::new(0.0),
            sm_step_tps: SmoothVal::new(0.0),
            sm_pf_tps: SmoothVal::new(0.0),
            sm_avg_len: SmoothVal::new(0.0),
            sm_live_acc: SmoothVal::new(0.0),
            sm_itl50: SmoothVal::new(0.0),
            sm_itl95: SmoothVal::new(0.0),
            sm_itl99: SmoothVal::new(0.0),
            sm_kv_pct: SmoothVal::new(0.0),
            sm_cache_pct: SmoothVal::new(0.0),
            sm_gpu_avg_util: SmoothVal::new(0.0),
            sm_gpu_total_w: SmoothVal::new(0.0),
            sm_gpu_util: Vec::new(),
            sm_gpu_power: Vec::new(),
        }
    }

    pub fn now_secs(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    pub fn reset_history(&mut self) {
        self.samples.clear();
        self.peak_tps = 0.0;
        let init = match self.last_chart_metric {
            ResolvedMetric::GpuUtil => 100.0,
            ResolvedMetric::PowerWatts => 400.0,
            ResolvedMetric::TokenSpeed => 600.0,
        };
        self.scale.reset(init);
    }

    pub fn ingest_engine(
        &mut self,
        sample: Option<UnifiedEngineSample>,
        configured: bool,
        endpoint: String,
        chart_metric: ChartMetric,
    ) {
        let now = self.now_secs();
        self.engine_configured = configured;
        self.engine_endpoint = endpoint;

        let Some(eng) = sample else {
            self.engine_online = false;
            self.engine = None;
            self.live_tps_raw = 0.0;
            self.tick_tps_raw = 0.0;
            self.prefill_tps_raw = 0.0;
            self.running_reqs = 0;
            self.waiting_reqs = 0;
            return;
        };

        self.engine_online = true;
        let gen_toks = eng.gen_tokens_total.unwrap_or(0);
        let prompt_toks = eng.prompt_tokens_total.unwrap_or(0);

        if let Some(last) = self.counters.back()
            && gen_toks < last.gen_toks
        {
            self.counters.clear();
        }

        let step_dec = eng.step_decode_tps.unwrap_or(0.0);
        if let Some(prev) = self.counters.back() {
            let dt = now - prev.t;
            if dt >= 0.14 {
                let dgen = gen_toks.saturating_sub(prev.gen_toks) as f64;
                let raw = dgen / dt;
                let cap = step_dec.max(1200.0) * 2.5;
                self.tick_tps_raw = raw.min(cap);

                let dprompt = prompt_toks.saturating_sub(prev.prompt_toks) as f64;
                self.prefill_tps_raw = eng.step_prefill_tps.unwrap_or(dprompt / dt);
            }
        } else {
            self.tick_tps_raw = step_dec;
            self.prefill_tps_raw = eng.step_prefill_tps.unwrap_or(0.0);
        }

        self.counters.push_back(CounterSample {
            t: now,
            gen_toks,
            prompt_toks,
        });
        while self.counters.len() > 32 {
            self.counters.pop_front();
        }

        let mut ref_c: Option<&CounterSample> = None;
        for c in &self.counters {
            if now - c.t >= 1.1 {
                ref_c = Some(c);
            }
        }
        if ref_c.is_none() && self.counters.len() >= 2 {
            ref_c = self.counters.front();
        }
        if let Some(r) = ref_c {
            let dt = (now - r.t).max(0.15);
            let dgen = gen_toks.saturating_sub(r.gen_toks) as f64;
            self.live_tps_raw = dgen / dt;
        } else {
            self.live_tps_raw = self.tick_tps_raw;
        }

        self.running_reqs = eng.running_reqs;
        self.waiting_reqs = eng.waiting_reqs;
        self.per_req_raw = if eng.running_reqs > 0 {
            self.live_tps_raw / eng.running_reqs as f64
        } else {
            0.0
        };

        let cur_pfy = eng.prefill_yields.unwrap_or(0);
        let dpfy = match self.prev_pfy {
            Some(p) if cur_pfy >= p => cur_pfy - p,
            _ => 0,
        };
        self.prev_pfy = Some(cur_pfy);
        self.last_dpfy = dpfy;

        let raw_phase = eng.phase_hint.as_deref().unwrap_or("").to_ascii_lowercase();
        let pf_tps = self.prefill_tps_raw;

        self.live_phase = if eng.stalled {
            Phase::Stalled
        } else if eng.running_reqs == 0
            && !eng.gpu_step_in_flight.unwrap_or(false)
            && self.tick_tps_raw < 2.0
            && pf_tps < 50.0
        {
            Phase::Idle
        } else if raw_phase.contains("prefill") {
            if self.tick_tps_raw >= 2.0 && pf_tps < 4000.0 && dpfy <= 1 {
                Phase::Yield
            } else {
                Phase::Prefill
            }
        } else if raw_phase.contains("yield") || dpfy >= 1 || pf_tps >= 1500.0 {
            if dpfy >= 3 && pf_tps >= 4000.0 && self.tick_tps_raw < 120.0 {
                Phase::Prefill
            } else {
                Phase::Yield
            }
        } else if self.tick_tps_raw >= 2.0 {
            Phase::Decode
        } else if pf_tps >= 50.0 || eng.running_reqs > 0 {
            Phase::Prefill
        } else {
            Phase::Idle
        };

        self.update_badge_hysteresis(now);

        if self.live_tps_raw > self.peak_tps {
            self.peak_tps = self.live_tps_raw;
        }

        let resolved = chart_metric.resolve(true);
        if resolved == ResolvedMetric::TokenSpeed {
            let chart_val = match self.samples.back() {
                Some(prev) if now - prev.t < 0.8 => 0.72 * self.tick_tps_raw + 0.28 * prev.value,
                _ => self.tick_tps_raw,
            };
            self.push_sample(now, chart_val, self.live_phase);
        }

        self.sm_live_tps.set_target(self.live_tps_raw);
        self.sm_per_req.set_target(self.per_req_raw);
        self.sm_step_tps
            .set_target(eng.step_decode_tps.unwrap_or(self.tick_tps_raw));
        self.sm_pf_tps.set_target(self.prefill_tps_raw);
        self.sm_avg_len.set_target(eng.spec_avg_len.unwrap_or(0.0));
        self.sm_live_acc
            .set_target(eng.spec_accept_rate_pct.unwrap_or(0.0));
        self.sm_itl50.set_target(eng.itl_p50_ms.unwrap_or(0.0));
        self.sm_itl95.set_target(eng.itl_p95_ms.unwrap_or(0.0));
        self.sm_itl99.set_target(eng.itl_p99_ms.unwrap_or(0.0));
        self.sm_kv_pct.set_target(eng.kv_usage_pct.unwrap_or(0.0));
        self.sm_cache_pct
            .set_target(eng.prefix_cache_hit_pct.unwrap_or(0.0));

        self.engine = Some(eng);
    }

    fn update_badge_hysteresis(&mut self, now: f64) {
        if matches!(self.live_phase, Phase::Stalled | Phase::Idle) {
            self.badge_phase = self.live_phase;
            self.badge_cand = self.live_phase;
            self.badge_cand_since = now;
        } else if self.live_phase == self.badge_phase {
            self.badge_cand = self.live_phase;
            self.badge_cand_since = now;
        } else {
            if self.live_phase != self.badge_cand {
                self.badge_cand = self.live_phase;
                self.badge_cand_since = now;
            }
            let hold = if self.live_phase == Phase::Prefill {
                0.8
            } else {
                1.5
            };
            if self.badge_phase == Phase::Idle || (now - self.badge_cand_since) >= hold {
                self.badge_phase = self.live_phase;
                self.badge_cand_since = now;
            }
        }
    }

    fn push_sample(&mut self, t: f64, value: f64, phase: Phase) {
        self.samples.push_back(TimeSample { t, value, phase });
        while let Some(front) = self.samples.front() {
            if t - front.t > 240.0 || self.samples.len() > 2400 {
                self.samples.pop_front();
            } else {
                break;
            }
        }
    }

    /// Steps all 60fps animations and drives standalone GPU chart sampling when no engine is active.
    pub fn animate(
        &mut self,
        dt: f64,
        window_secs: f64,
        gpus: &[GpuDevice],
        chart_metric: ChartMetric,
    ) {
        let now = self.now_secs();
        let resolved = chart_metric.resolve(self.engine_online);
        if resolved != self.last_chart_metric {
            self.last_chart_metric = resolved;
            self.samples.clear();
            let init = match resolved {
                ResolvedMetric::GpuUtil => 100.0,
                ResolvedMetric::PowerWatts => {
                    let lim: f64 = gpus.iter().map(|g| g.power_limit_w).sum();
                    snap_nice_ceil(lim.max(300.0))
                }
                ResolvedMetric::TokenSpeed => 600.0,
            };
            self.scale.reset(init);
            self.playout_t = 0.0;
        }

        // Resize GPU smoothers dynamically to fit any number of GPUs (1..N)
        let max_idx = gpus.iter().map(|g| g.idx + 1).max().unwrap_or(0);
        if self.sm_gpu_util.len() < max_idx {
            self.sm_gpu_util.resize(max_idx, SmoothVal::new(0.0));
            self.sm_gpu_power.resize(max_idx, SmoothVal::new(0.0));
        }

        let mut util_sum = 0.0;
        let mut power_sum = 0.0;
        let mut max_temp = 0i32;
        let mut active_procs = 0usize;
        for g in gpus {
            let eff = g.effective_load_pct();
            util_sum += eff;
            power_sum += g.power_w;
            max_temp = max_temp.max(g.temp_c);
            active_procs += g.processes.len();
            if g.idx < self.sm_gpu_util.len() {
                self.sm_gpu_util[g.idx].set_target(eff);
                self.sm_gpu_power[g.idx].set_target(g.power_w);
            }
        }
        let avg_util = if !gpus.is_empty() {
            util_sum / gpus.len() as f64
        } else {
            0.0
        };
        self.sm_gpu_avg_util.set_target(avg_util);
        self.sm_gpu_total_w.set_target(power_sum);

        // When engine is offline OR user selected GPU%/Power chart, feed smooth 6Hz samples
        if !self.engine_online {
            self.live_phase = if max_temp >= 85 {
                Phase::Stalled
            } else if avg_util >= 75.0 {
                Phase::Prefill
            } else if avg_util >= 25.0 {
                Phase::Yield
            } else if avg_util >= 5.0 || active_procs > 0 {
                Phase::Decode
            } else {
                Phase::Idle
            };
            self.update_badge_hysteresis(now);
        }

        if resolved != ResolvedMetric::TokenSpeed && (now - self.last_gpu_sample_t) >= 0.16 {
            self.last_gpu_sample_t = now;
            let val = match resolved {
                ResolvedMetric::GpuUtil => avg_util,
                ResolvedMetric::PowerWatts => power_sum,
                ResolvedMetric::TokenSpeed => self.tick_tps_raw,
            };
            let phase = if self.engine_online {
                self.live_phase
            } else if max_temp >= 85 {
                Phase::Stalled
            } else if avg_util >= 75.0 {
                Phase::Prefill
            } else if avg_util >= 25.0 {
                Phase::Yield
            } else if avg_util >= 5.0 || active_procs > 0 {
                Phase::Decode
            } else {
                Phase::Idle
            };
            self.push_sample(now, val, phase);
        }

        const JITTER_BUFFER_SECS: f64 = 1.15;
        let latest_t = self.samples.back().map(|s| s.t).unwrap_or(now);
        let desired = (now - JITTER_BUFFER_SECS).max(0.0).min(latest_t);
        if self.playout_t == 0.0 && latest_t > 0.0 {
            self.playout_t = desired;
        } else {
            let err = desired - self.playout_t;
            let corr = (err * 1.2).clamp(-0.25, 0.25);
            let next = self.playout_t + dt * (1.0 + corr);
            self.playout_t = next.min(latest_t).max(self.playout_t);
        }

        self.sm_live_tps.step(dt, 0.14);
        self.sm_per_req.step(dt, 0.14);
        self.sm_step_tps.step(dt, 0.18);
        self.sm_pf_tps.step(dt, 0.16);
        self.sm_avg_len.step(dt, 0.18);
        self.sm_live_acc.step(dt, 0.18);
        self.sm_itl50.step(dt, 0.18);
        self.sm_itl95.step(dt, 0.18);
        self.sm_itl99.step(dt, 0.18);
        self.sm_kv_pct.step(dt, 0.20);
        self.sm_cache_pct.step(dt, 0.20);
        self.sm_gpu_avg_util.step(dt, 0.22);
        self.sm_gpu_total_w.step(dt, 0.22);
        for s in &mut self.sm_gpu_util {
            s.step(dt, 0.25);
        }
        for s in &mut self.sm_gpu_power {
            s.step(dt, 0.25);
        }

        match resolved {
            ResolvedMetric::GpuUtil => {
                self.scale.target = 100.0;
                self.scale.display = 100.0;
            }
            ResolvedMetric::PowerWatts | ResolvedMetric::TokenSpeed => {
                let cutoff = now - window_secs;
                let mut vis: Vec<f64> = self
                    .samples
                    .iter()
                    .filter(|s| s.t >= cutoff)
                    .map(|s| s.value)
                    .collect();
                if !vis.is_empty() {
                    vis.sort_by(|a, b| a.total_cmp(b));
                    let p98_idx = ((vis.len() as f64 * 0.98) as usize).min(vis.len() - 1);
                    let vis_p98 = vis[p98_idx];
                    let vis_max = *vis.last().unwrap_or(&0.0);
                    let min_scale = 200.0;
                    self.scale.update(now, dt, vis_p98, vis_max, min_scale);
                }
            }
        }
    }

    pub fn visible_avg(&self, now: f64, window_secs: f64) -> f64 {
        let cutoff = now - window_secs;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for s in &self.samples {
            if s.t >= cutoff {
                sum += s.value;
                cnt += 1;
            }
        }
        if cnt > 0 { sum / cnt as f64 } else { 0.0 }
    }
}

/// Built-in deterministic live demo generator for showcasing / testing without a live GPU cluster.
pub struct DemoGenerator {
    t0: Instant,
    gen_toks: u64,
    prompt_toks: u64,
    last_tick: Instant,
}

impl DemoGenerator {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            t0: now,
            gen_toks: 120_000,
            prompt_toks: 480_000,
            last_tick: now,
        }
    }

    pub fn tick(&mut self, with_engine: bool) -> (Option<UnifiedEngineSample>, Vec<GpuDevice>) {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_tick)
            .as_secs_f64()
            .clamp(0.01, 0.5);
        self.last_tick = now;
        let t = now.duration_since(self.t0).as_secs_f64();

        // Smooth cyclical workload (decode wave + brief prefill burst + calm valley)
        let wave = (t * 0.45).sin() * 0.5 + 0.5;
        let burst = if ((t as u64) % 18) >= 14 { 1.0 } else { 0.0 };
        let live_tps = if with_engine {
            280.0 + wave * 640.0 + (t * 1.9).cos() * 45.0
        } else {
            0.0
        };
        let pf_tps = if burst > 0.5 { 6800.0 } else { 420.0 * wave };
        self.gen_toks += (live_tps * dt).max(0.0) as u64;
        self.prompt_toks += (pf_tps * dt).max(0.0) as u64;

        let engine = if with_engine {
            Some(UnifiedEngineSample {
                kind: EngineKind::Vllm,
                model_name: "Qwen/Qwen3-32B-FP8".to_string(),
                model_meta: "TP4".to_string(),
                stalled: false,
                running_reqs: (2.0 + wave * 6.0).round() as i64,
                waiting_reqs: if burst > 0.5 { 2 } else { 0 },
                gen_tokens_total: Some(self.gen_toks),
                prompt_tokens_total: Some(self.prompt_toks),
                step_decode_tps: Some(live_tps * 1.06),
                step_prefill_tps: Some(pf_tps),
                kv_usage_pct: Some(32.0 + wave * 28.0),
                prefix_cache_hit_pct: Some(74.5 + (t * 0.2).sin() * 6.0),
                itl_p50_ms: Some(14.2 + wave * 5.0),
                itl_p95_ms: Some(21.8 + wave * 9.0),
                itl_p99_ms: Some(31.4 + burst * 12.0),
                qwait_p50_ms: Some(4.2 + burst * 14.0),
                qwait_p95_ms: Some(11.5 + burst * 28.0),
                preemptions_total: Some(0),
                spec_accept_rate_pct: Some(76.4),
                spec_avg_len: Some(3.28),
                phase_hint: Some(if burst > 0.5 { "prefill" } else { "decode" }.to_string()),
                prefill_yields: Some(0),
                gpu_step_in_flight: Some(true),
            })
        } else {
            None
        };

        let mut gpus = Vec::with_capacity(8);
        for idx in 0..8 {
            let active_card = idx < 4 || idx == 5;
            let phase_shift = idx as f64 * 0.6;
            let sm = if active_card {
                if idx < 4 {
                    (58.0 + wave * 36.0 + (t + phase_shift).sin() * 6.0).clamp(12.0, 99.0)
                } else {
                    (32.0 + (t * 0.8).cos() * 14.0).clamp(8.0, 65.0)
                }
            } else {
                0.0
            };
            let mem_used = if idx < 4 {
                54.2 + wave * 4.5
            } else if idx == 5 {
                21.6
            } else {
                0.4
            };
            let power_w = if active_card {
                140.0 + sm * 4.8
            } else {
                68.0 + (t + phase_shift).sin() * 1.5
            };
            let mut processes = Vec::new();
            if idx < 4 {
                processes.push(GpuProcess {
                    pid: 18420 + idx as u32,
                    gpu_idx: idx,
                    user: "mlops".to_string(),
                    proc_type: "C".to_string(),
                    mem_mib: (mem_used - 1.2) * 1024.0,
                    cpu_pct: 84.5 + idx as f64 * 3.1,
                    elapsed: "06:42:18".to_string(),
                    command: format!(
                        "python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B-FP8 --tensor-parallel-size 4 --worker-rank {idx}"
                    ),
                });
                if idx == 0 {
                    processes.push(GpuProcess {
                        pid: 19104,
                        gpu_idx: idx,
                        user: "alice".to_string(),
                        proc_type: "C".to_string(),
                        mem_mib: 1228.0,
                        cpu_pct: 18.2,
                        elapsed: "00:19:44".to_string(),
                        command: "python3 embed_indexer.py --batch-size 64 --device cuda:0"
                            .to_string(),
                    });
                }
            } else if idx == 5 {
                processes.push(GpuProcess {
                    pid: 22081,
                    gpu_idx: idx,
                    user: "bob".to_string(),
                    proc_type: "C".to_string(),
                    mem_mib: 22118.0,
                    cpu_pct: 112.4,
                    elapsed: "01:25:03".to_string(),
                    command: "torchrun --nproc_per_node=1 finetune_lora.py --bf16 --seq-len 8192"
                        .to_string(),
                });
            }

            gpus.push(GpuDevice {
                idx,
                uuid: format!("GPU-demo-{idx:02}"),
                name: "NVIDIA H100 80GB HBM3".to_string(),
                sm_util: sm,
                mem_util: if active_card { sm * 0.72 } else { 0.0 },
                mem_used_gib: mem_used,
                mem_total_gib: 80.0,
                temp_c: if active_card {
                    (46.0 + sm * 0.24) as i32
                } else {
                    31
                },
                power_w,
                power_limit_w: 700.0,
                sm_clock_mhz: if active_card { 1980 } else { 345 },
                processes,
            });
        }

        (engine, gpus)
    }
}
