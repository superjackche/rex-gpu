use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct GpuProcess {
    pub pid: u32,
    pub gpu_idx: usize,
    pub user: String,
    pub proc_type: String, // "C", "G", "C+G"
    pub mem_mib: f64,
    pub cpu_pct: f64,
    pub elapsed: String,
    pub command: String,
}

#[derive(Debug, Clone, Default)]
pub struct GpuDevice {
    pub idx: usize,
    #[allow(dead_code)]
    pub uuid: String,
    pub name: String,
    pub sm_util: f64,
    pub mem_util: f64,
    pub mem_used_gib: f64,
    pub mem_total_gib: f64,
    pub temp_c: i32,
    pub power_w: f64,
    pub power_limit_w: f64,
    pub sm_clock_mhz: u32,
    pub processes: Vec<GpuProcess>,
}

impl GpuDevice {
    /// Estimates effective load when NVML SM% under-samples brief CUDA-Graph/Prefill bursts
    /// while the GPU draws high power relative to its TDP limit.
    pub fn effective_load_pct(&self) -> f64 {
        let tdp = if self.power_limit_w >= 80.0 {
            self.power_limit_w
        } else {
            300.0
        };
        let idle_w = (tdp * 0.20).clamp(20.0, 75.0);
        let active_span = (tdp - idle_w).max(60.0);
        let high_thresh = idle_w + active_span * 0.50;
        let power_est = if self.power_w > high_thresh {
            ((self.power_w - idle_w) / active_span * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };
        self.sm_util.max(power_est)
    }

    pub fn short_name(&self) -> String {
        let s = self
            .name
            .trim_start_matches("NVIDIA ")
            .trim_start_matches("Tesla ")
            .trim_start_matches("GeForce ");
        if s.is_empty() {
            "NVIDIA GPU".to_string()
        } else {
            s.to_string()
        }
    }
}

pub struct GpuSnapshot {
    pub gpus: Vec<GpuDevice>,
    pub last_ok: Option<Instant>,
    pub error: String,
    pub enabled: bool,
    pub source_label: String,
}

pub struct GpuPoller {
    shared: Arc<Mutex<GpuSnapshot>>,
    enabled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

impl GpuPoller {
    pub fn start(ssh_host: Option<String>, interval: Duration, start_enabled: bool) -> Self {
        let enabled = Arc::new(AtomicBool::new(start_enabled));
        let stop = Arc::new(AtomicBool::new(false));
        let source_label = match ssh_host.as_deref() {
            Some(h) if !h.is_empty() => format!("ssh:{h}"),
            _ => "local".to_string(),
        };
        let shared = Arc::new(Mutex::new(GpuSnapshot {
            gpus: Vec::new(),
            last_ok: None,
            error: String::new(),
            enabled: start_enabled,
            source_label: source_label.clone(),
        }));
        let sh = Arc::clone(&shared);
        let en = Arc::clone(&enabled);
        let st = Arc::clone(&stop);

        thread::spawn(move || {
            let has_local_gpu = Path::new("/dev/nvidia0").exists();
            let remote_host = ssh_host.filter(|h| !h.is_empty());

            #[cfg(target_os = "linux")]
            let mut nvml = if remote_host.is_none() && has_local_gpu {
                nvml_native::NvmlHandle::try_load()
            } else {
                None
            };

            while !st.load(Ordering::Relaxed) {
                let is_en = en.load(Ordering::Relaxed);
                if let Ok(mut g) = sh.lock() {
                    g.enabled = is_en;
                }

                if is_en {
                    let result: Result<(Vec<GpuDevice>, &'static str), String> =
                        if let Some(ref host) = remote_host {
                            poll_via_ssh(host).map(|v| (v, "ssh"))
                        } else if has_local_gpu {
                            #[cfg(target_os = "linux")]
                            {
                                if let Some(ref mut handle) = nvml {
                                    handle
                                        .poll()
                                        .map(|v| (v, "nvml"))
                                        .or_else(|_| poll_local_smi().map(|v| (v, "smi")))
                                } else {
                                    poll_local_smi().map(|v| (v, "smi"))
                                }
                            }
                            #[cfg(not(target_os = "linux"))]
                            {
                                poll_local_smi().map(|v| (v, "smi"))
                            }
                        } else {
                            Err("no local NVIDIA GPU (use --gpu-host <ssh> or --demo)".to_string())
                        };

                    match result {
                        Ok((gpus, backend)) => {
                            if let Ok(mut g) = sh.lock() {
                                g.gpus = gpus;
                                g.last_ok = Some(Instant::now());
                                g.error.clear();
                                g.source_label = match remote_host.as_deref() {
                                    Some(h) => format!("ssh:{h}"),
                                    None => backend.to_string(),
                                };
                            }
                        }
                        Err(msg) => {
                            if let Ok(mut g) = sh.lock() {
                                g.error = msg.chars().take(64).collect();
                            }
                        }
                    }
                }

                let mut slept = Duration::ZERO;
                while slept < interval && !st.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(100));
                    slept += Duration::from_millis(100);
                }
            }
        });

        Self {
            shared,
            enabled,
            stop,
        }
    }

    pub fn toggle(&self) {
        let prev = self.enabled.load(Ordering::Relaxed);
        self.enabled.store(!prev, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> (Vec<GpuDevice>, Option<Instant>, String, bool, String) {
        if let Ok(g) = self.shared.lock() {
            (
                g.gpus.clone(),
                g.last_ok,
                g.error.clone(),
                g.enabled,
                g.source_label.clone(),
            )
        } else {
            (Vec::new(), None, String::new(), false, String::new())
        }
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

const COMPOUND_SMI_CMD: &str = concat!(
    "nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,utilization.memory,",
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.current.sm ",
    "--format=csv,noheader,nounits; ",
    "echo '===COMPUTE==='; ",
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory ",
    "--format=csv,noheader,nounits 2>/dev/null || true; ",
    "echo '===GRAPHICS==='; ",
    "nvidia-smi --query-graphics-apps=gpu_uuid,pid,process_name,used_memory ",
    "--format=csv,noheader,nounits 2>/dev/null || true; ",
    "echo '===PS==='; ",
    "ps -eo pid=,user=,pcpu=,etime=,args= 2>/dev/null || true"
);

fn poll_local_smi() -> Result<Vec<GpuDevice>, String> {
    let out = Command::new("sh")
        .args(["-c", COMPOUND_SMI_CMD])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(err
            .lines()
            .last()
            .unwrap_or("nvidia-smi failed")
            .to_string());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let gpus = parse_compound_smi(&stdout);
    if gpus.is_empty() {
        Err("no GPUs reported by nvidia-smi".to_string())
    } else {
        Ok(gpus)
    }
}

fn poll_via_ssh(host: &str) -> Result<Vec<GpuDevice>, String> {
    let out = Command::new("ssh")
        .args([
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=3",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=60",
            "-o",
            "ControlPath=/tmp/rex-gpu-ssh-%C",
            host,
            COMPOUND_SMI_CMD,
        ])
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(err
            .lines()
            .last()
            .unwrap_or("ssh nvidia-smi failed")
            .to_string());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let gpus = parse_compound_smi(&stdout);
    if gpus.is_empty() {
        Err(format!("no GPUs reported on {host}"))
    } else {
        Ok(gpus)
    }
}

struct PsMeta {
    user: String,
    cpu_pct: f64,
    elapsed: String,
    command: String,
}

fn parse_compound_smi(stdout: &str) -> Vec<GpuDevice> {
    let mut section = 0usize; // 0=gpu, 1=compute, 2=graphics, 3=ps
    let mut gpus: Vec<GpuDevice> = Vec::new();
    let mut uuid_to_pos: HashMap<String, usize> = HashMap::new();
    let mut raw_apps: Vec<(String, u32, String, f64, &'static str)> = Vec::new();
    let mut ps_map: HashMap<u32, PsMeta> = HashMap::new();

    for line in stdout.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t {
            "===COMPUTE===" => {
                section = 1;
                continue;
            }
            "===GRAPHICS===" => {
                section = 2;
                continue;
            }
            "===PS===" => {
                section = 3;
                continue;
            }
            _ => {}
        }

        match section {
            0 => {
                let parts: Vec<&str> = t.split(',').map(str::trim).collect();
                if parts.len() < 11 {
                    continue;
                }
                let idx = parts[0].parse::<usize>().unwrap_or(gpus.len());
                let uuid = parts[1].to_string();
                let name = parts[2].to_string();
                let sm_util = parts[3].parse::<f64>().unwrap_or(0.0);
                let mem_util = parts[4].parse::<f64>().unwrap_or(0.0);
                let mem_used_gib = parts[5].parse::<f64>().unwrap_or(0.0) / 1024.0;
                let mem_total_gib = parts[6].parse::<f64>().unwrap_or(0.0) / 1024.0;
                let temp_c = parts[7].parse::<f64>().unwrap_or(0.0) as i32;
                let power_w = parts[8].parse::<f64>().unwrap_or(0.0);
                let power_limit_w = parts[9].parse::<f64>().unwrap_or(300.0);
                let sm_clock_mhz = parts[10].parse::<f64>().unwrap_or(0.0) as u32;
                uuid_to_pos.insert(uuid.clone(), gpus.len());
                gpus.push(GpuDevice {
                    idx,
                    uuid,
                    name,
                    sm_util,
                    mem_util,
                    mem_used_gib,
                    mem_total_gib,
                    temp_c,
                    power_w,
                    power_limit_w,
                    sm_clock_mhz,
                    processes: Vec::new(),
                });
            }
            1 | 2 => {
                let parts: Vec<&str> = t.split(',').map(str::trim).collect();
                if parts.len() < 4 {
                    continue;
                }
                let Ok(pid) = parts[1].parse::<u32>() else {
                    continue;
                };
                let mem_mib = parts[3].parse::<f64>().unwrap_or(0.0);
                let kind = if section == 1 { "C" } else { "G" };
                raw_apps.push((
                    parts[0].to_string(),
                    pid,
                    parts[2].to_string(),
                    mem_mib,
                    kind,
                ));
            }
            3 => {
                let mut iter = t.split_whitespace();
                let Some(pid_s) = iter.next() else { continue };
                let Ok(pid) = pid_s.parse::<u32>() else {
                    continue;
                };
                let user = iter.next().unwrap_or("-").to_string();
                let cpu_pct = iter
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let elapsed = iter.next().unwrap_or("-").to_string();
                let cmd: String = iter.collect::<Vec<&str>>().join(" ");
                ps_map.insert(
                    pid,
                    PsMeta {
                        user,
                        cpu_pct,
                        elapsed,
                        command: cmd,
                    },
                );
            }
            _ => {}
        }
    }

    for (uuid, pid, fallback_name, mem_mib, kind) in raw_apps {
        let Some(&pos) = uuid_to_pos.get(&uuid) else {
            continue;
        };
        let gpu_idx = gpus[pos].idx;
        if let Some(existing) = gpus[pos].processes.iter_mut().find(|p| p.pid == pid) {
            if existing.proc_type != kind && !existing.proc_type.contains(kind) {
                existing.proc_type = "C+G".to_string();
            }
            existing.mem_mib = existing.mem_mib.max(mem_mib);
            continue;
        }
        let (user, cpu_pct, elapsed, command) = match ps_map.get(&pid) {
            Some(ps) => (
                ps.user.clone(),
                ps.cpu_pct,
                ps.elapsed.clone(),
                if ps.command.is_empty() {
                    fallback_name
                } else {
                    ps.command.clone()
                },
            ),
            None => ("-".to_string(), 0.0, "-".to_string(), fallback_name),
        };
        gpus[pos].processes.push(GpuProcess {
            pid,
            gpu_idx,
            user,
            proc_type: kind.to_string(),
            mem_mib,
            cpu_pct,
            elapsed,
            command,
        });
    }

    for g in &mut gpus {
        g.processes.sort_by(|a, b| {
            b.mem_mib
                .total_cmp(&a.mem_mib)
                .then_with(|| a.pid.cmp(&b.pid))
        });
    }
    gpus
}

/// Native NVIDIA Management Library (NVML) dynamic loader for Linux.
/// Zero build-time CUDA dependency: uses `dlopen("libnvidia-ml.so.1")` at runtime.
#[cfg(target_os = "linux")]
mod nvml_native {
    use super::{GpuDevice, GpuProcess};
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void};
    use std::fs;

    type NvmlReturn = c_int;
    type NvmlDevice = *mut c_void;
    const NVML_SUCCESS: NvmlReturn = 0;
    const NVML_ERROR_INSUFFICIENT_SIZE: NvmlReturn = 7;

    #[repr(C)]
    #[derive(Default)]
    struct NvmlUtilization {
        gpu: c_uint,
        memory: c_uint,
    }

    #[repr(C)]
    #[derive(Default)]
    struct NvmlMemory {
        total: c_ulonglong,
        free: c_ulonglong,
        used: c_ulonglong,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlProcessInfoV2 {
        pid: c_uint,
        used_gpu_memory: c_ulonglong,
        gpu_instance_id: c_uint,
        compute_instance_id: c_uint,
    }

    pub struct NvmlHandle {
        lib: *mut c_void,
        shutdown: unsafe extern "C" fn() -> NvmlReturn,
        device_get_count: unsafe extern "C" fn(*mut c_uint) -> NvmlReturn,
        device_get_handle: unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn,
        device_get_name: unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
        device_get_uuid: unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
        device_get_util: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
        device_get_mem: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
        device_get_temp: unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn,
        device_get_power: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn,
        device_get_power_limit: unsafe extern "C" fn(NvmlDevice, *mut c_uint) -> NvmlReturn,
        device_get_clock: unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn,
        get_compute_procs: Option<
            unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfoV2) -> NvmlReturn,
        >,
        get_graphics_procs: Option<
            unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfoV2) -> NvmlReturn,
        >,
        uid_map: HashMap<u32, String>,
    }

    unsafe fn sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
        let cname = CString::new(name).ok()?;
        let ptr = unsafe { libc::dlsym(lib, cname.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute_copy(&ptr) })
        }
    }

    impl NvmlHandle {
        pub fn try_load() -> Option<Self> {
            let lib_name = CString::new("libnvidia-ml.so.1").ok()?;
            let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
            if lib.is_null() {
                return None;
            }
            unsafe {
                let init: unsafe extern "C" fn() -> NvmlReturn =
                    sym(lib, "nvmlInit_v2").or_else(|| sym(lib, "nvmlInit"))?;
                if init() != NVML_SUCCESS {
                    libc::dlclose(lib);
                    return None;
                }
                let shutdown = sym(lib, "nvmlShutdown")?;
                let device_get_count = sym(lib, "nvmlDeviceGetCount_v2")?;
                let device_get_handle = sym(lib, "nvmlDeviceGetHandleByIndex_v2")?;
                let device_get_name = sym(lib, "nvmlDeviceGetName")?;
                let device_get_uuid = sym(lib, "nvmlDeviceGetUUID")?;
                let device_get_util = sym(lib, "nvmlDeviceGetUtilizationRates")?;
                let device_get_mem = sym(lib, "nvmlDeviceGetMemoryInfo")?;
                let device_get_temp = sym(lib, "nvmlDeviceGetTemperature")?;
                let device_get_power = sym(lib, "nvmlDeviceGetPowerUsage")?;
                let device_get_power_limit = sym(lib, "nvmlDeviceGetPowerManagementLimit")?;
                let device_get_clock = sym(lib, "nvmlDeviceGetClockInfo")?;
                let get_compute_procs = sym(lib, "nvmlDeviceGetComputeRunningProcesses_v3")
                    .or_else(|| sym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
                let get_graphics_procs = sym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v3")
                    .or_else(|| sym(lib, "nvmlDeviceGetGraphicsRunningProcesses_v2"));

                Some(Self {
                    lib,
                    shutdown,
                    device_get_count,
                    device_get_handle,
                    device_get_name,
                    device_get_uuid,
                    device_get_util,
                    device_get_mem,
                    device_get_temp,
                    device_get_power,
                    device_get_power_limit,
                    device_get_clock,
                    get_compute_procs,
                    get_graphics_procs,
                    uid_map: load_uid_map(),
                })
            }
        }

        pub fn poll(&mut self) -> Result<Vec<GpuDevice>, String> {
            let mut count: c_uint = 0;
            if unsafe { (self.device_get_count)(&mut count) } != NVML_SUCCESS || count == 0 {
                return Err("nvmlDeviceGetCount failed".to_string());
            }
            let mut out = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let mut dev: NvmlDevice = std::ptr::null_mut();
                if unsafe { (self.device_get_handle)(idx, &mut dev) } != NVML_SUCCESS {
                    continue;
                }
                let mut name_buf = [0 as c_char; 96];
                let name = if unsafe {
                    (self.device_get_name)(dev, name_buf.as_mut_ptr(), name_buf.len() as c_uint)
                } == NVML_SUCCESS
                {
                    unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "NVIDIA GPU".to_string()
                };

                let mut uuid_buf = [0 as c_char; 96];
                let uuid = if unsafe {
                    (self.device_get_uuid)(dev, uuid_buf.as_mut_ptr(), uuid_buf.len() as c_uint)
                } == NVML_SUCCESS
                {
                    unsafe { CStr::from_ptr(uuid_buf.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    format!("GPU-{idx}")
                };

                let mut util = NvmlUtilization::default();
                let _ = unsafe { (self.device_get_util)(dev, &mut util) };

                let mut mem = NvmlMemory::default();
                let _ = unsafe { (self.device_get_mem)(dev, &mut mem) };

                let mut temp: c_uint = 0;
                let _ = unsafe { (self.device_get_temp)(dev, 0, &mut temp) };

                let mut power_mw: c_uint = 0;
                let _ = unsafe { (self.device_get_power)(dev, &mut power_mw) };

                let mut limit_mw: c_uint = 300_000;
                let _ = unsafe { (self.device_get_power_limit)(dev, &mut limit_mw) };

                let mut sm_clk: c_uint = 0;
                let _ = unsafe { (self.device_get_clock)(dev, 1, &mut sm_clk) };

                let mut procs = Vec::new();
                if let Some(f) = self.get_compute_procs {
                    collect_nvml_procs(dev, idx as usize, f, "C", &self.uid_map, &mut procs);
                }
                if let Some(f) = self.get_graphics_procs {
                    collect_nvml_procs(dev, idx as usize, f, "G", &self.uid_map, &mut procs);
                }
                procs.sort_by(|a, b| {
                    b.mem_mib
                        .total_cmp(&a.mem_mib)
                        .then_with(|| a.pid.cmp(&b.pid))
                });

                out.push(GpuDevice {
                    idx: idx as usize,
                    uuid,
                    name,
                    sm_util: util.gpu as f64,
                    mem_util: util.memory as f64,
                    mem_used_gib: mem.used as f64 / (1024.0 * 1024.0 * 1024.0),
                    mem_total_gib: mem.total as f64 / (1024.0 * 1024.0 * 1024.0),
                    temp_c: temp as i32,
                    power_w: power_mw as f64 / 1000.0,
                    power_limit_w: limit_mw as f64 / 1000.0,
                    sm_clock_mhz: sm_clk,
                    processes: procs,
                });
            }
            Ok(out)
        }
    }

    impl Drop for NvmlHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.shutdown)();
                libc::dlclose(self.lib);
            }
        }
    }

    fn collect_nvml_procs(
        dev: NvmlDevice,
        gpu_idx: usize,
        func: unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfoV2) -> NvmlReturn,
        kind: &str,
        uid_map: &HashMap<u32, String>,
        out: &mut Vec<GpuProcess>,
    ) {
        let mut count: c_uint = 64;
        let mut buf = vec![NvmlProcessInfoV2::default(); count as usize];
        let mut rc = unsafe { func(dev, &mut count, buf.as_mut_ptr()) };
        if rc == NVML_ERROR_INSUFFICIENT_SIZE && count > 0 {
            buf.resize(count as usize, NvmlProcessInfoV2::default());
            rc = unsafe { func(dev, &mut count, buf.as_mut_ptr()) };
        }
        if rc != NVML_SUCCESS {
            return;
        }
        for info in buf.iter().take(count as usize) {
            let pid = info.pid;
            let mem_mib = if info.used_gpu_memory == u64::MAX {
                0.0
            } else {
                info.used_gpu_memory as f64 / (1024.0 * 1024.0)
            };
            if let Some(existing) = out.iter_mut().find(|p| p.pid == pid) {
                if existing.proc_type != kind && !existing.proc_type.contains(kind) {
                    existing.proc_type = "C+G".to_string();
                }
                existing.mem_mib = existing.mem_mib.max(mem_mib);
                continue;
            }
            let (user, command) = read_proc_info(pid, uid_map);
            out.push(GpuProcess {
                pid,
                gpu_idx,
                user,
                proc_type: kind.to_string(),
                mem_mib,
                cpu_pct: 0.0,
                elapsed: "-".to_string(),
                command,
            });
        }
    }

    fn load_uid_map() -> HashMap<u32, String> {
        let mut map = HashMap::new();
        if let Ok(content) = fs::read_to_string("/etc/passwd") {
            for line in content.lines() {
                let parts: Vec<&str> = line.split(':').collect();
                if parts.len() >= 3 {
                    if let Ok(uid) = parts[2].parse::<u32>() {
                        map.insert(uid, parts[0].to_string());
                    }
                }
            }
        }
        map
    }

    fn read_proc_info(pid: u32, uid_map: &HashMap<u32, String>) -> (String, String) {
        let cmd = fs::read(format!("/proc/{pid}/cmdline"))
            .ok()
            .map(|bytes| {
                bytes
                    .split(|&b| b == 0)
                    .filter(|s| !s.is_empty())
                    .map(|s| String::from_utf8_lossy(s).into_owned())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|s| !s.is_empty())
            .or_else(|| {
                fs::read_to_string(format!("/proc/{pid}/comm"))
                    .ok()
                    .map(|s| s.trim().to_string())
            })
            .unwrap_or_else(|| format!("pid:{pid}"));

        let user = fs::read_to_string(format!("/proc/{pid}/status"))
            .ok()
            .and_then(|s| {
                s.lines().find_map(|l| {
                    l.strip_prefix("Uid:")
                        .and_then(|rest| rest.split_whitespace().next())
                        .and_then(|u| u.parse::<u32>().ok())
                        .map(|uid| {
                            uid_map
                                .get(&uid)
                                .cloned()
                                .unwrap_or_else(|| uid.to_string())
                        })
                })
            })
            .unwrap_or_else(|| "-".to_string());
        (user, cmd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compound_smi_with_per_gpu_processes() {
        let sample = "\
0, GPU-aaa, NVIDIA H100 80GB HBM3, 88, 62, 61440, 81920, 64, 540.5, 700.0, 1980
1, GPU-bbb, NVIDIA H100 80GB HBM3, 0, 0, 1024, 81920, 34, 72.0, 700.0, 345
===COMPUTE===
GPU-aaa, 4120, python3, 58368
GPU-aaa, 4299, python3, 2048
===GRAPHICS===
===PS===
 4120 alice 142.3 02:14:09 python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-32B
 4299 bob 12.0 00:08:11 python3 eval_runner.py
";
        let gpus = parse_compound_smi(sample);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].processes.len(), 2);
        assert_eq!(gpus[0].processes[0].pid, 4120);
        assert_eq!(gpus[0].processes[0].user, "alice");
        assert!(gpus[0].processes[0].command.contains("vllm"));
        assert_eq!(gpus[1].processes.len(), 0);
    }

    #[test]
    fn effective_load_scales_with_device_power_limit() {
        let g = GpuDevice {
            idx: 0,
            sm_util: 15.0,
            power_w: 610.0,
            power_limit_w: 700.0,
            ..Default::default()
        };
        assert!(g.effective_load_pct() > 80.0);
    }
}
