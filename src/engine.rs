use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnginePreference {
    Auto,
    Vllm,
    Sglang,
    OneCat,
    None,
}

impl EnginePreference {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "vllm" => Self::Vllm,
            "sglang" => Self::Sglang,
            "1cat" | "1catrt" | "onecat" => Self::OneCat,
            "none" | "off" | "gpu" => Self::None,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineKind {
    #[default]
    None,
    Vllm,
    Sglang,
    OneCat,
}

impl EngineKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "GPU",
            Self::Vllm => "vLLM",
            Self::Sglang => "SGLang",
            Self::OneCat => "1CatRT",
        }
    }
}

/// Unified inference telemetry sample normalized across vLLM, SGLang, and 1CatRT.
#[derive(Debug, Clone, Default)]
pub struct UnifiedEngineSample {
    pub kind: EngineKind,
    pub model_name: String,
    pub model_meta: String,
    pub stalled: bool,
    pub running_reqs: i64,
    pub waiting_reqs: i64,
    pub gen_tokens_total: Option<u64>,
    pub prompt_tokens_total: Option<u64>,
    pub step_decode_tps: Option<f64>,
    pub step_prefill_tps: Option<f64>,
    pub kv_usage_pct: Option<f64>,
    pub prefix_cache_hit_pct: Option<f64>,
    pub itl_p50_ms: Option<f64>,
    pub itl_p95_ms: Option<f64>,
    pub itl_p99_ms: Option<f64>,
    pub qwait_p50_ms: Option<f64>,
    pub qwait_p95_ms: Option<f64>,
    pub preemptions_total: Option<u64>,
    pub spec_accept_rate_pct: Option<f64>,
    pub spec_avg_len: Option<f64>,
    pub phase_hint: Option<String>,
    pub prefill_yields: Option<u64>,
    pub gpu_step_in_flight: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct ParsedUrl {
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub explicit_path: Option<String>,
}

impl ParsedUrl {
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let rest = trimmed
            .strip_prefix("http://")
            .or_else(|| trimmed.strip_prefix("https://"))?;
        let (host_port, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse().ok()?),
            None => (host_port.to_string(), 80),
        };
        let clean = path.trim_end_matches('/');
        let (base_path, explicit_path) = if clean.ends_with("/v1/1cat/status") {
            (
                clean.trim_end_matches("/v1/1cat/status").to_string(),
                Some(clean.to_string()),
            )
        } else if clean.ends_with("/metrics") {
            (
                clean.trim_end_matches("/metrics").to_string(),
                Some(clean.to_string()),
            )
        } else {
            (clean.to_string(), None)
        };
        Some(Self {
            host,
            port,
            base_path,
            explicit_path,
        })
    }

    pub fn path_for(&self, suffix: &str) -> String {
        if self.base_path.is_empty() {
            suffix.to_string()
        } else {
            format!("{}{}", self.base_path, suffix)
        }
    }

    pub fn display_origin(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }
}

/// Persistent HTTP/1.1 Keep-Alive client: eliminates per-poll TCP handshake overhead & jitter.
pub struct KeepAliveClient {
    host: String,
    port: u16,
    reader: Option<BufReader<TcpStream>>,
}

impl KeepAliveClient {
    pub fn new(host: String, port: u16) -> Self {
        Self {
            host,
            port,
            reader: None,
        }
    }

    fn connect(&mut self, timeout: Duration) -> Option<()> {
        let addr: SocketAddr = format!("{}:{}", self.host, self.port)
            .to_socket_addrs()
            .ok()?
            .next()?;
        let stream = TcpStream::connect_timeout(&addr, timeout).ok()?;
        let _ = stream.set_nodelay(true);
        stream.set_read_timeout(Some(timeout)).ok()?;
        stream.set_write_timeout(Some(timeout)).ok()?;
        self.reader = Some(BufReader::new(stream));
        Some(())
    }

    pub fn reset(&mut self) {
        self.reader = None;
    }

    fn get_once(&mut self, path: &str, timeout: Duration) -> Option<(u16, String)> {
        let res = self.get_once_inner(path, timeout);
        if res.is_none() {
            self.reader = None;
        }
        res
    }

    fn get_once_inner(&mut self, path: &str, timeout: Duration) -> Option<(u16, String)> {
        if self.reader.is_none() {
            self.connect(timeout)?;
        }
        let reader = self.reader.as_mut()?;
        let _ = reader.get_ref().set_read_timeout(Some(timeout));
        let _ = reader.get_ref().set_write_timeout(Some(timeout));
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {}:{}\r\nConnection: keep-alive\r\nAccept: */*\r\n\r\n",
            self.host, self.port
        );
        reader.get_mut().write_all(req.as_bytes()).ok()?;

        let mut status_line = String::new();
        if reader.read_line(&mut status_line).ok()? == 0 {
            return None;
        }
        let code: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;

        let mut content_len: Option<usize> = None;
        let mut is_chunked = false;
        let mut close_conn = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).ok()?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            let lower = line.to_ascii_lowercase();
            if let Some(v) = lower.strip_prefix("content-length:") {
                content_len = v.trim().parse().ok();
            } else if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                is_chunked = true;
            } else if lower.starts_with("connection:") && lower.contains("close") {
                close_conn = true;
            }
        }

        let body = if is_chunked {
            let mut out = Vec::new();
            loop {
                let mut sz_line = String::new();
                if reader.read_line(&mut sz_line).ok()? == 0 {
                    return None;
                }
                let sz_hex = sz_line.trim().split(';').next().unwrap_or("");
                let sz = usize::from_str_radix(sz_hex, 16).ok()?;
                if sz == 0 {
                    let mut crlf = String::new();
                    let _ = reader.read_line(&mut crlf);
                    break;
                }
                let mut chunk = vec![0u8; sz];
                reader.read_exact(&mut chunk).ok()?;
                out.extend_from_slice(&chunk);
                let mut crlf = String::new();
                let _ = reader.read_line(&mut crlf);
            }
            String::from_utf8(out).ok()?
        } else if let Some(len) = content_len {
            let mut buf = vec![0u8; len.min(4 * 1024 * 1024)];
            reader.read_exact(&mut buf).ok()?;
            String::from_utf8(buf).ok()?
        } else {
            close_conn = true;
            let mut buf = String::new();
            reader.read_to_string(&mut buf).ok()?;
            buf
        };
        if close_conn {
            self.reader = None;
        }
        Some((code, body))
    }

    pub fn get(&mut self, path: &str, timeout: Duration) -> Option<(u16, String)> {
        if let Some(res) = self.get_once(path, timeout) {
            return Some(res);
        }
        self.get_once(path, timeout)
    }
}

// --- Minimal Prometheus text exposition parser (zero dependencies) ---

#[derive(Debug, Default)]
struct PromData {
    scalars: BTreeMap<String, f64>,
    histograms: BTreeMap<String, Vec<(f64, f64)>>, // metric -> [(le, count)]
    model_name: Option<String>,
}

fn parse_prometheus(text: &str) -> PromData {
    let mut data = PromData::default();
    let mut hist_maps: BTreeMap<String, BTreeMap<u64, (f64, f64)>> = BTreeMap::new();

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (metric_part, rest) = if let Some(brace_start) = line.find('{') {
            let Some(brace_end) = line[brace_start..].find('}') else {
                continue;
            };
            let end_idx = brace_start + brace_end;
            (&line[..=end_idx], line[end_idx + 1..].trim())
        } else {
            let Some((m, r)) = line.split_once(char::is_whitespace) else {
                continue;
            };
            (m, r.trim())
        };

        let val_str = rest.split_whitespace().next().unwrap_or("");
        let Ok(val) = val_str.parse::<f64>() else {
            continue;
        };
        if !val.is_finite() {
            continue;
        }

        let (name, labels) = match metric_part.find('{') {
            Some(i) => (
                &metric_part[..i],
                Some(&metric_part[i + 1..metric_part.len() - 1]),
            ),
            None => (metric_part, None),
        };

        if data.model_name.is_none()
            && let Some(lbl) = labels
            && let Some(m) = extract_label(lbl, "model_name")
            && !m.is_empty()
        {
            data.model_name = Some(m);
        }

        if name.ends_with("_bucket") {
            if let Some(lbl) = labels
                && let Some(le_str) = extract_label(lbl, "le")
            {
                let le = if le_str == "+Inf" || le_str == "Inf" {
                    f64::INFINITY
                } else if let Ok(v) = le_str.parse::<f64>() {
                    v
                } else {
                    continue;
                };
                let key = le.to_bits();
                let entry = hist_maps
                    .entry(name.to_string())
                    .or_default()
                    .entry(key)
                    .or_insert((le, 0.0));
                entry.1 += val;
            }
        } else {
            *data.scalars.entry(name.to_string()).or_insert(0.0) += val;
        }
    }

    for (name, map) in hist_maps {
        let mut buckets: Vec<(f64, f64)> = map.into_values().collect();
        buckets.sort_by(|a, b| a.0.total_cmp(&b.0));
        data.histograms.insert(name, buckets);
    }
    data
}

fn extract_label(labels: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = labels.find(&needle)? + needle.len();
    let rest = &labels[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Computes quantile (e.g. 0.50, 0.95, 0.99) from cumulative Prometheus histogram buckets,
/// preferring the delta against `prev` when recent samples exist.
fn histogram_quantile(cur: &[(f64, f64)], prev: Option<&[(f64, f64)]>, q: f64) -> Option<f64> {
    if cur.is_empty() {
        return None;
    }
    // Try delta buckets first for live latency responsiveness
    let delta: Vec<(f64, f64)> = if let Some(p) = prev {
        if p.len() == cur.len() {
            let mut out = Vec::with_capacity(cur.len());
            let mut valid = true;
            for ((le_c, c), (le_p, pv)) in cur.iter().zip(p.iter()) {
                if le_c.to_bits() != le_p.to_bits() || *c < *pv {
                    valid = false;
                    break;
                }
                out.push((*le_c, c - pv));
            }
            if valid && out.last().map(|(_, tot)| *tot).unwrap_or(0.0) >= 3.0 {
                out
            } else {
                cur.to_vec()
            }
        } else {
            cur.to_vec()
        }
    } else {
        cur.to_vec()
    };

    let total = delta.last()?.1;
    if total <= 0.0 {
        return None;
    }
    let rank = q * total;
    let mut prev_le = 0.0;
    let mut prev_cnt = 0.0;
    for &(le, cnt) in &delta {
        if cnt >= rank {
            if !le.is_finite() {
                return Some(prev_le);
            }
            let bucket_cnt = (cnt - prev_cnt).max(1e-9);
            let frac = ((rank - prev_cnt) / bucket_cnt).clamp(0.0, 1.0);
            return Some(prev_le + (le - prev_le) * frac);
        }
        if le.is_finite() {
            prev_le = le;
        }
        prev_cnt = cnt;
    }
    delta
        .iter()
        .rev()
        .find(|(le, _)| le.is_finite())
        .map(|(le, _)| *le)
}

#[derive(Default)]
struct HistHistory {
    prev_itl: Option<Vec<(f64, f64)>>,
    prev_qwait: Option<Vec<(f64, f64)>>,
}

fn prom_to_unified(
    kind: EngineKind,
    prom: &PromData,
    hist: &mut HistHistory,
    cached_model: &str,
    stalled: bool,
) -> UnifiedEngineSample {
    let prefix = match kind {
        EngineKind::Vllm => "vllm:",
        EngineKind::Sglang => "sglang:",
        _ => "",
    };
    let get = |names: &[&str]| -> Option<f64> {
        for &n in names {
            if let Some(&v) = prom.scalars.get(n) {
                return Some(v);
            }
            let full = format!("{prefix}{n}");
            if let Some(&v) = prom.scalars.get(&full) {
                return Some(v);
            }
        }
        None
    };

    let gen_tokens = get(&["generation_tokens_total"]).map(|v| v.max(0.0) as u64);
    let prompt_tokens = get(&["prompt_tokens_total"]).map(|v| v.max(0.0) as u64);

    let running = get(&["num_requests_running", "num_running_reqs"]).unwrap_or(0.0) as i64;
    let waiting = get(&["num_requests_waiting", "num_queue_reqs"]).unwrap_or(0.0) as i64;

    let kv_frac = get(&["kv_cache_usage_perc", "gpu_cache_usage_perc", "token_usage"]);
    let kv_usage_pct = kv_frac.map(|v| if v <= 1.0 { v * 100.0 } else { v }.clamp(0.0, 100.0));

    let prefix_cache_hit_pct = if let Some(rate) = get(&["cache_hit_rate"]) {
        Some((if rate <= 1.0 { rate * 100.0 } else { rate }).clamp(0.0, 100.0))
    } else if let (Some(hits), Some(queries)) = (
        get(&["prefix_cache_hits_total", "gpu_prefix_cache_hits_total"]),
        get(&[
            "prefix_cache_queries_total",
            "gpu_prefix_cache_queries_total",
        ]),
    ) {
        if queries > 0.0 {
            Some((hits / queries * 100.0).clamp(0.0, 100.0))
        } else {
            Some(0.0)
        }
    } else {
        None
    };

    let itl_buckets = prom
        .histograms
        .get(&format!("{prefix}time_per_output_token_seconds_bucket"))
        .or_else(|| {
            prom.histograms
                .get(&format!("{prefix}inter_token_latency_seconds_bucket"))
        });
    let (itl50, itl95, itl99) = if let Some(b) = itl_buckets {
        let p50 = histogram_quantile(b, hist.prev_itl.as_deref(), 0.50).map(|s| s * 1000.0);
        let p95 = histogram_quantile(b, hist.prev_itl.as_deref(), 0.95).map(|s| s * 1000.0);
        let p99 = histogram_quantile(b, hist.prev_itl.as_deref(), 0.99).map(|s| s * 1000.0);
        hist.prev_itl = Some(b.clone());
        (p50, p95, p99)
    } else {
        (None, None, None)
    };

    let qw_buckets = prom
        .histograms
        .get(&format!("{prefix}request_queue_time_seconds_bucket"))
        .or_else(|| {
            prom.histograms
                .get(&format!("{prefix}queue_time_seconds_bucket"))
        });
    let (qw50, qw95) = if let Some(b) = qw_buckets {
        let p50 = histogram_quantile(b, hist.prev_qwait.as_deref(), 0.50).map(|s| s * 1000.0);
        let p95 = histogram_quantile(b, hist.prev_qwait.as_deref(), 0.95).map(|s| s * 1000.0);
        hist.prev_qwait = Some(b.clone());
        (p50, p95)
    } else {
        (None, None)
    };

    let preemptions = get(&["num_preemptions_total"]).map(|v| v.max(0.0) as u64);
    let step_decode_tps = get(&["gen_throughput"]);

    let spec_accept_rate_pct = if let Some(r) = get(&["spec_accept_rate"]) {
        Some(if r <= 1.0 { r * 100.0 } else { r })
    } else if let (Some(acc), Some(draft)) = (
        get(&["spec_decode_num_accepted_tokens_total"]),
        get(&["spec_decode_num_draft_tokens_total"]),
    ) {
        if draft > 0.0 {
            Some((acc / draft * 100.0).clamp(0.0, 100.0))
        } else {
            None
        }
    } else {
        None
    };
    let spec_avg_len = get(&["spec_accept_length"]).or_else(|| {
        let acc = get(&["spec_decode_num_accepted_tokens_total"])?;
        let drafts = get(&["spec_decode_num_drafts_total"])?;
        if drafts > 0.0 {
            Some((acc + drafts) / drafts)
        } else {
            None
        }
    });

    let model_name = prom
        .model_name
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if cached_model.is_empty() {
                kind.label().to_string()
            } else {
                cached_model.to_string()
            }
        });

    UnifiedEngineSample {
        kind,
        model_name,
        model_meta: String::new(),
        stalled,
        running_reqs: running,
        waiting_reqs: waiting,
        gen_tokens_total: gen_tokens,
        prompt_tokens_total: prompt_tokens,
        step_decode_tps,
        step_prefill_tps: None,
        kv_usage_pct,
        prefix_cache_hit_pct,
        itl_p50_ms: itl50,
        itl_p95_ms: itl95,
        itl_p99_ms: itl99,
        qwait_p50_ms: qw50,
        qwait_p95_ms: qw95,
        preemptions_total: preemptions,
        spec_accept_rate_pct,
        spec_avg_len,
        phase_hint: None,
        prefill_yields: None,
        gpu_step_in_flight: None,
    }
}

// --- 1CatRT JSON response structures ---

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatHealth {
    status: Option<String>,
    running_reqs: Option<i64>,
    waiting_reqs: Option<i64>,
    kv_blocks_free: Option<i64>,
    kv_blocks_total: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatStatus {
    model: Option<OneCatModel>,
    inference: Option<OneCatInference>,
    scheduler: Option<OneCatScheduler>,
    prefix_cache: Option<OneCatPrefixCache>,
    kv: Option<OneCatKv>,
    requests: Option<OneCatRequests>,
    throughput: Option<OneCatThroughput>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatModel {
    served_model_name: Option<String>,
    quantization: Option<String>,
    tensor_parallel_size: Option<i64>,
    pipeline_parallel_size: Option<i64>,
    speculative: Option<OneCatSpec>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatSpec {
    accepted_tokens: Option<u64>,
    verified_tokens: Option<u64>,
    delivered_tokens: Option<u64>,
    regular_decode_tokens: Option<u64>,
    draft_accept_rate: Option<f64>,
    avg_accept_len: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatInference {
    decode_tps: Option<f64>,
    prefill_tps: Option<f64>,
    prefill_yields: Option<u64>,
    gpu_step_in_flight: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatScheduler {
    phase: Option<String>,
    prefill_yields: Option<u64>,
    preemptions_total: Option<u64>,
    queue_wait_p50_ms: Option<f64>,
    queue_wait_p95_ms: Option<f64>,
    itl_p50_ms: Option<f64>,
    itl_p95_ms: Option<f64>,
    itl_p99_ms: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatPrefixCache {
    hit_rate: Option<f64>,
    hit_tokens: Option<u64>,
    total_prompt_tokens: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatKv {
    blocks_free: Option<i64>,
    blocks_total: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatRequests {
    running: Option<i64>,
    waiting: Option<i64>,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct OneCatThroughput {
    http_prompt_tokens: Option<u64>,
    http_completion_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelsResp {
    data: Option<Vec<OpenAiModelEntry>>,
}

#[derive(Debug, Deserialize)]
struct OpenAiModelEntry {
    id: String,
}

fn onecat_to_unified(st: OneCatStatus, health: Option<&OneCatHealth>) -> UnifiedEngineSample {
    let model = st.model.unwrap_or_default();
    let spec = model.speculative.unwrap_or_default();
    let inf = st.inference.unwrap_or_default();
    let sched = st.scheduler.unwrap_or_default();
    let pc = st.prefix_cache.unwrap_or_default();
    let kv = st.kv.unwrap_or_default();
    let reqs = st.requests.unwrap_or_default();
    let tp = st.throughput.unwrap_or_default();

    let total_gen = spec
        .accepted_tokens
        .or(spec.verified_tokens)
        .or(spec.delivered_tokens)
        .unwrap_or(0)
        + spec.regular_decode_tokens.unwrap_or(0);
    let gen_tokens_total = if total_gen > 0 {
        Some(total_gen)
    } else {
        tp.http_completion_tokens
    };

    let kv_free = kv
        .blocks_free
        .or_else(|| health.and_then(|h| h.kv_blocks_free))
        .unwrap_or(0)
        .max(0) as f64;
    let kv_tot = kv
        .blocks_total
        .or_else(|| health.and_then(|h| h.kv_blocks_total))
        .unwrap_or(0);
    let kv_usage_pct = if kv_tot > 0 {
        Some(((1.0 - kv_free / kv_tot as f64) * 100.0).clamp(0.0, 100.0))
    } else {
        None
    };

    let mut hit_pct = pc.hit_rate.map(|r| r * 100.0);
    if hit_pct.unwrap_or(0.0) == 0.0
        && let Some(tot) = pc.total_prompt_tokens
        && tot > 0
    {
        hit_pct = Some(pc.hit_tokens.unwrap_or(0) as f64 / tot as f64 * 100.0);
    }

    let mut meta_parts = Vec::new();
    if let Some(q) = model.quantization.filter(|s| !s.is_empty()) {
        meta_parts.push(q);
    }
    match (model.pipeline_parallel_size, model.tensor_parallel_size) {
        (Some(pp), Some(tp_sz)) if pp > 1 || tp_sz > 1 => {
            meta_parts.push(format!("PP{pp}×TP{tp_sz}"));
        }
        (_, Some(tp_sz)) if tp_sz > 1 => meta_parts.push(format!("TP{tp_sz}")),
        _ => {}
    }

    let stalled = health
        .and_then(|h| h.status.as_deref())
        .map(|s| s.eq_ignore_ascii_case("stalled"))
        .unwrap_or(false);

    UnifiedEngineSample {
        kind: EngineKind::OneCat,
        model_name: model
            .served_model_name
            .unwrap_or_else(|| "1CatRT".to_string()),
        model_meta: meta_parts.join(" "),
        stalled,
        running_reqs: health
            .and_then(|h| h.running_reqs)
            .or(reqs.running)
            .unwrap_or(0),
        waiting_reqs: health
            .and_then(|h| h.waiting_reqs)
            .or(reqs.waiting)
            .unwrap_or(0),
        gen_tokens_total,
        prompt_tokens_total: tp.http_prompt_tokens,
        step_decode_tps: inf.decode_tps,
        step_prefill_tps: inf.prefill_tps,
        kv_usage_pct,
        prefix_cache_hit_pct: hit_pct,
        itl_p50_ms: sched.itl_p50_ms,
        itl_p95_ms: sched.itl_p95_ms,
        itl_p99_ms: sched.itl_p99_ms,
        qwait_p50_ms: sched.queue_wait_p50_ms,
        qwait_p95_ms: sched.queue_wait_p95_ms,
        preemptions_total: sched.preemptions_total,
        spec_accept_rate_pct: spec.draft_accept_rate.map(|r| r * 100.0),
        spec_avg_len: spec.avg_accept_len,
        phase_hint: sched.phase,
        prefill_yields: sched.prefill_yields.or(inf.prefill_yields),
        gpu_step_in_flight: inf.gpu_step_in_flight,
    }
}

pub struct EnginePollSnapshot {
    pub seq: u64,
    pub sample: Option<UnifiedEngineSample>,
    pub endpoint: String,
    pub configured: bool,
}

/// Async unified inference poller supporting vLLM, SGLang, and 1CatRT.
/// Never blocks the 60fps render loop and degrades cleanly when no engine is running.
pub struct EnginePoller {
    pub shared: Arc<Mutex<EnginePollSnapshot>>,
    stop: Arc<AtomicBool>,
}

impl EnginePoller {
    pub fn start(url_arg: Option<String>, pref: EnginePreference, interval: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let configured = pref != EnginePreference::None
            && (url_arg.is_some() || std::env::var("REX_GPU_URL").is_ok());

        let shared = Arc::new(Mutex::new(EnginePollSnapshot {
            seq: 0,
            sample: None,
            endpoint: url_arg
                .clone()
                .or_else(|| std::env::var("REX_GPU_URL").ok())
                .unwrap_or_default(),
            configured,
        }));

        if !configured {
            return Self { shared, stop };
        }

        let sh = Arc::clone(&shared);
        let st = Arc::clone(&stop);
        let raw_url = url_arg.or_else(|| std::env::var("REX_GPU_URL").ok());

        thread::spawn(move || {
            let mut active_url: Option<ParsedUrl> = raw_url.as_deref().and_then(|u| {
                if u.eq_ignore_ascii_case("auto") {
                    None
                } else {
                    ParsedUrl::parse(u)
                }
            });
            let auto_scan = raw_url
                .as_deref()
                .map(|u| u.eq_ignore_ascii_case("auto"))
                .unwrap_or(false);

            let mut client: Option<KeepAliveClient> = active_url
                .as_ref()
                .map(|u| KeepAliveClient::new(u.host.clone(), u.port));
            let mut detected_kind = match pref {
                EnginePreference::Vllm => EngineKind::Vllm,
                EnginePreference::Sglang => EngineKind::Sglang,
                EnginePreference::OneCat => EngineKind::OneCat,
                _ => EngineKind::None,
            };
            let mut cached_model = String::new();
            let mut hist = HistHistory::default();
            let mut last_health = Instant::now() - Duration::from_secs(10);
            let mut last_models_probe = Instant::now() - Duration::from_secs(60);
            let mut last_onecat_health: Option<OneCatHealth> = None;
            let mut last_stalled = false;
            let mut seq = 0u64;

            while !st.load(Ordering::Relaxed) {
                let tick_start = Instant::now();

                // Auto-scan localhost common ports if `--url auto` and not yet bound
                if active_url.is_none() && auto_scan {
                    let candidates = [
                        ("http://127.0.0.1:8000", EngineKind::None),
                        ("http://127.0.0.1:30000", EngineKind::None),
                        ("http://127.0.0.1:18200", EngineKind::OneCat),
                        ("http://127.0.0.1:18000", EngineKind::OneCat),
                    ];
                    for (cand, hint) in candidates {
                        if let Some(u) = ParsedUrl::parse(cand) {
                            let mut c = KeepAliveClient::new(u.host.clone(), u.port);
                            if let Some((kind, _)) = probe_engine(&mut c, &u, pref) {
                                detected_kind = if kind != EngineKind::None { kind } else { hint };
                                active_url = Some(u);
                                client = Some(c);
                                break;
                            }
                        }
                    }
                }

                let mut sample: Option<UnifiedEngineSample> = None;
                let mut endpoint_label = String::new();

                if let (Some(u), Some(c)) = (active_url.as_ref(), client.as_mut()) {
                    endpoint_label = u.display_origin();

                    if detected_kind == EngineKind::None {
                        if let Some((kind, initial)) = probe_engine(c, u, pref) {
                            detected_kind = kind;
                            sample = initial;
                        }
                    } else {
                        match detected_kind {
                            EngineKind::OneCat => {
                                let status_path = u
                                    .explicit_path
                                    .clone()
                                    .unwrap_or_else(|| u.path_for("/v1/1cat/status"));
                                let st_resp = c
                                    .get(&status_path, Duration::from_millis(1000))
                                    .and_then(|(code, body)| {
                                        if code == 200 {
                                            serde_json::from_str::<OneCatStatus>(&body).ok()
                                        } else {
                                            None
                                        }
                                    });
                                if st_resp.is_none() {
                                    c.reset();
                                }
                                if st_resp.is_none()
                                    || last_health.elapsed() >= Duration::from_secs(2)
                                {
                                    last_health = Instant::now();
                                    let hp = u.path_for("/health");
                                    if let Some((code, body)) =
                                        c.get(&hp, Duration::from_millis(600))
                                        && (code == 200 || code == 503)
                                        && let Ok(h) = serde_json::from_str::<OneCatHealth>(&body)
                                    {
                                        last_onecat_health = Some(h);
                                    }
                                }
                                if let Some(s) = st_resp {
                                    sample =
                                        Some(onecat_to_unified(s, last_onecat_health.as_ref()));
                                }
                            }
                            EngineKind::Vllm | EngineKind::Sglang => {
                                let metrics_path = u
                                    .explicit_path
                                    .clone()
                                    .unwrap_or_else(|| u.path_for("/metrics"));
                                let prom = c
                                    .get(&metrics_path, Duration::from_millis(1000))
                                    .and_then(|(code, body)| {
                                        if code == 200 {
                                            Some(parse_prometheus(&body))
                                        } else {
                                            None
                                        }
                                    });
                                if prom.is_none() {
                                    c.reset();
                                }
                                if let Some(p) = prom {
                                    if cached_model.is_empty()
                                        && p.model_name.is_none()
                                        && last_models_probe.elapsed() >= Duration::from_secs(10)
                                    {
                                        last_models_probe = Instant::now();
                                        if let Some((200, body)) = c.get(
                                            &u.path_for("/v1/models"),
                                            Duration::from_millis(500),
                                        ) && let Ok(m) =
                                            serde_json::from_str::<OpenAiModelsResp>(&body)
                                            && let Some(id) = m
                                                .data
                                                .and_then(|d| d.into_iter().next())
                                                .map(|e| e.id)
                                        {
                                            cached_model = id;
                                        }
                                    }
                                    if last_health.elapsed() >= Duration::from_secs(3) {
                                        last_health = Instant::now();
                                        if let Some((code, _)) = c
                                            .get(&u.path_for("/health"), Duration::from_millis(500))
                                        {
                                            last_stalled = code == 503;
                                        }
                                    }
                                    sample = Some(prom_to_unified(
                                        detected_kind,
                                        &p,
                                        &mut hist,
                                        &cached_model,
                                        last_stalled,
                                    ));
                                }
                            }
                            EngineKind::None => {}
                        }
                    }

                    // If disconnected under auto mode, allow re-detecting if engine switched
                    if sample.is_none() && pref == EnginePreference::Auto {
                        detected_kind = EngineKind::None;
                        if auto_scan {
                            active_url = None;
                            client = None;
                        }
                    }
                }

                seq = seq.wrapping_add(1);
                if let Ok(mut guard) = sh.lock() {
                    guard.seq = seq;
                    guard.sample = sample;
                    if !endpoint_label.is_empty() {
                        guard.endpoint = endpoint_label;
                    }
                }

                let sleep_target = if sample_was_none(&sh) {
                    Duration::from_millis(800)
                } else {
                    interval
                };
                let elapsed = tick_start.elapsed();
                if elapsed < sleep_target {
                    let mut rem = sleep_target - elapsed;
                    while rem > Duration::ZERO && !st.load(Ordering::Relaxed) {
                        let step = rem.min(Duration::from_millis(80));
                        thread::sleep(step);
                        rem = rem.saturating_sub(step);
                    }
                }
            }
        });

        Self { shared, stop }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn sample_was_none(sh: &Arc<Mutex<EnginePollSnapshot>>) -> bool {
    sh.lock().map(|g| g.sample.is_none()).unwrap_or(true)
}

fn probe_engine(
    client: &mut KeepAliveClient,
    url: &ParsedUrl,
    pref: EnginePreference,
) -> Option<(EngineKind, Option<UnifiedEngineSample>)> {
    let try_onecat = matches!(pref, EnginePreference::Auto | EnginePreference::OneCat);
    let try_prom = matches!(
        pref,
        EnginePreference::Auto | EnginePreference::Vllm | EnginePreference::Sglang
    );

    // If URL explicitly points to /v1/1cat/status, check 1CatRT first
    let explicit_onecat = url
        .explicit_path
        .as_deref()
        .map(|p| p.contains("1cat"))
        .unwrap_or(false);

    if explicit_onecat && try_onecat {
        let p = url
            .explicit_path
            .clone()
            .unwrap_or_else(|| url.path_for("/v1/1cat/status"));
        if let Some((200, body)) = client.get(&p, Duration::from_millis(600))
            && let Ok(st) = serde_json::from_str::<OneCatStatus>(&body)
        {
            return Some((EngineKind::OneCat, Some(onecat_to_unified(st, None))));
        }
    }

    if try_prom {
        let mp = url.path_for("/metrics");
        if let Some((200, body)) = client.get(&mp, Duration::from_millis(600)) {
            if body.contains("vllm:") {
                let prom = parse_prometheus(&body);
                let mut h = HistHistory::default();
                let s = prom_to_unified(EngineKind::Vllm, &prom, &mut h, "", false);
                return Some((EngineKind::Vllm, Some(s)));
            }
            if body.contains("sglang:") {
                let prom = parse_prometheus(&body);
                let mut h = HistHistory::default();
                let s = prom_to_unified(EngineKind::Sglang, &prom, &mut h, "", false);
                return Some((EngineKind::Sglang, Some(s)));
            }
        }
    }

    if try_onecat && !explicit_onecat {
        let p = url.path_for("/v1/1cat/status");
        if let Some((200, body)) = client.get(&p, Duration::from_millis(600))
            && let Ok(st) = serde_json::from_str::<OneCatStatus>(&body)
        {
            return Some((EngineKind::OneCat, Some(onecat_to_unified(st, None))));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vllm_prometheus_metrics_into_unified_sample() {
        let body = r#"
# HELP vllm:generation_tokens_total Number of generation tokens processed.
# TYPE vllm:generation_tokens_total counter
vllm:generation_tokens_total{model_name="Qwen/Qwen3-32B"} 125000.0
vllm:prompt_tokens_total{model_name="Qwen/Qwen3-32B"} 480000.0
vllm:num_requests_running{model_name="Qwen/Qwen3-32B"} 6.0
vllm:num_requests_waiting{model_name="Qwen/Qwen3-32B"} 2.0
vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-32B"} 0.425
vllm:prefix_cache_hits_total{model_name="Qwen/Qwen3-32B"} 300000.0
vllm:prefix_cache_queries_total{model_name="Qwen/Qwen3-32B"} 400000.0
vllm:time_per_output_token_seconds_bucket{model_name="Qwen/Qwen3-32B",le="0.01"} 10.0
vllm:time_per_output_token_seconds_bucket{model_name="Qwen/Qwen3-32B",le="0.02"} 60.0
vllm:time_per_output_token_seconds_bucket{model_name="Qwen/Qwen3-32B",le="0.05"} 95.0
vllm:time_per_output_token_seconds_bucket{model_name="Qwen/Qwen3-32B",le="+Inf"} 100.0
"#;
        let prom = parse_prometheus(body);
        let mut h = HistHistory::default();
        let u = prom_to_unified(EngineKind::Vllm, &prom, &mut h, "", false);
        assert_eq!(u.kind, EngineKind::Vllm);
        assert_eq!(u.model_name, "Qwen/Qwen3-32B");
        assert_eq!(u.running_reqs, 6);
        assert_eq!(u.waiting_reqs, 2);
        assert_eq!(u.gen_tokens_total, Some(125_000));
        assert!((u.kv_usage_pct.unwrap() - 42.5).abs() < 0.01);
        assert!((u.prefix_cache_hit_pct.unwrap() - 75.0).abs() < 0.01);
        let p50 = u.itl_p50_ms.unwrap();
        assert!(p50 > 15.0 && p50 < 20.0, "expected ~18ms, got {p50}");
    }

    #[test]
    fn parses_sglang_prometheus_metrics_into_unified_sample() {
        let body = r#"
sglang:generation_tokens_total{model_name="DeepSeek-R1"} 88000
sglang:prompt_tokens_total{model_name="DeepSeek-R1"} 210000
sglang:num_running_reqs{model_name="DeepSeek-R1"} 4
sglang:num_queue_reqs{model_name="DeepSeek-R1"} 1
sglang:token_usage{model_name="DeepSeek-R1"} 0.61
sglang:cache_hit_rate{model_name="DeepSeek-R1"} 0.84
sglang:gen_throughput{model_name="DeepSeek-R1"} 412.5
sglang:spec_accept_rate{model_name="DeepSeek-R1"} 0.72
sglang:spec_accept_length{model_name="DeepSeek-R1"} 3.45
"#;
        let prom = parse_prometheus(body);
        let mut h = HistHistory::default();
        let u = prom_to_unified(EngineKind::Sglang, &prom, &mut h, "", false);
        assert_eq!(u.kind, EngineKind::Sglang);
        assert_eq!(u.model_name, "DeepSeek-R1");
        assert_eq!(u.running_reqs, 4);
        assert_eq!(u.waiting_reqs, 1);
        assert!((u.kv_usage_pct.unwrap() - 61.0).abs() < 0.01);
        assert!((u.prefix_cache_hit_pct.unwrap() - 84.0).abs() < 0.01);
        assert!((u.step_decode_tps.unwrap() - 412.5).abs() < 0.01);
        assert!((u.spec_accept_rate_pct.unwrap() - 72.0).abs() < 0.01);
        assert!((u.spec_avg_len.unwrap() - 3.45).abs() < 0.01);
    }
}
