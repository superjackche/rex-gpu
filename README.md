# rex-gpu

A 60 FPS Retina GPU and unified LLM inference telemetry HUD plugin for the [Rex](https://www.superlogical.com/rex) terminal.

Works out of the box as a standalone NVIDIA GPU + per-GPU process monitor (including idle/standby states), and seamlessly overlays live token-speed charts and latency metrics when pointed at **vLLM**, **SGLang**, or **1CatRT** with a unified interface.

## Features

- **60/120 FPS Retina Pixel-Scrolling Chart**: Uses Rex/Ghostty's Metal-backed Kitty Graphics UV-cropping (`a=p,x=dx,w=view_w`) to scroll 1:1 Retina dot-matrix (`DOT`) or solid (`BLK`) waveforms at ~78 bytes/frame over SSH, with DEC Mode 2026 line-diffed text updates and automatic Unicode Braille fallback (`BR`) on non-Kitty terminals.
- **Unified Multi-Engine Inference Telemetry**: Auto-detects and normalizes **vLLM** (`/metrics`), **SGLang** (`/metrics`), and **1CatRT** (`/v1/1cat/status`) into the same live `tok/s`, per-request speed, prefill rate, ITL `p50/p95/p99`, KV cache usage, prefix cache hit rate, queue wait, and speculative decoding metrics.
- **Standalone & Standby Ready**: Runs cleanly with zero inference server configured or when an engine is offline/idle—the waveform switches to cluster GPU utilization (`GPU%`) or power draw (`W`) while keeping the GPU matrix and process inspector live.
- **Per-GPU Process Inspector**: Select any GPU (`↑↓←→` / `hjkl` / `0-9`) or toggle `ALL` (`a`) to inspect active compute and graphics processes (`PID`, `USER`, `TYPE`, `VRAM`, `%MEM`, `CPU%`, `TIME`, `COMMAND`). Uses native `libnvidia-ml.so.1` (NVML) via `dlopen` on Linux with zero build-time CUDA dependency, and falls back to multiplexed SSH `nvidia-smi` for remote GPU hosts.
- **Responsive Across All Rex Layouts**: Adapts dynamically to Rex floating HUDs (`new_layer`), docked bottom strips (`new_split`), narrow splits, iOS clients, and full-screen tabs, plus native **OSC 7501** tab status reporting.

## Installation

### 1. Install the `rex-gpu` binary

**Option A — Prebuilt binary (macOS arm64 / Linux x86_64 & arm64)**

Download the archive for your platform from [GitHub Releases](https://github.com/superjackche/rex-gpu/releases) and place `rex-gpu` in `~/.local/bin/rex-gpu` (or anywhere in `$PATH`).

**Option B — Build from source (Rust 1.85+)**

```sh
cargo install --git https://github.com/superjackche/rex-gpu
```

### 2. Install the Rex plugin

**With `rexpkg` (once listed):**

```sh
rexpkg install rex-gpu
```

**Manual install:**

```sh
git clone https://github.com/superjackche/rex-gpu ~/.config/rex/plugins/rex-gpu
```

Add to `~/.config/rex/init.lua`:

```lua
require("plugins.rex-gpu").setup()
```

Then reload Rex:

```sh
rex config reload
```

## Configuration

All options are optional; `setup()` works with no arguments:

```lua
require("plugins.rex-gpu").setup{
  -- Optional inference endpoint (vLLM, SGLang, or 1CatRT). Set to "auto" to probe localhost ports.
  url = "http://127.0.0.1:8000",

  -- Engine type: "auto" | "vllm" | "sglang" | "1cat" | "none"
  engine = "auto",

  -- Optional SSH host alias for monitoring remote NVIDIA GPUs (e.g. from macOS)
  gpu_host = "gpu-node",

  -- Optional explicit path to the rex-gpu binary
  binary = nil,

  -- Chart refresh rate (10..120) and time window in seconds (15..240)
  fps = 60,
  window = 40,

  -- Chart style: "dots" | "blocks" | "braille"
  style = "dots",

  -- Keybindings (set to false to disable any binding)
  hud_key = "shift+cmd+m",
  dock_key = "shift+cmd+k",
  tab_key = "shift+cmd+l",
}
```

### Rex Actions Added

- **GPU Monitor: Toggle Floating HUD** (`rex_gpu_hud`) — Floating overlay that keeps recording while minimized.
- **GPU Monitor: Toggle Bottom Strip** (`rex_gpu_dock`) — Compact live strip docked below the current pane.
- **GPU Monitor: Open Full Dashboard Tab** (`rex_gpu_tab`) — Full-window chart, GPU matrix, and per-GPU process inspector.
- **GPU Monitor: Connect to Endpoint or Host** (`rex_gpu_connect`) — Interactive prompt to connect to any inference URL or SSH host on the fly.

## Supported Inference Engines

| Engine | Endpoint | Auto-Detected | Unified Metrics |
| --- | --- | --- | --- |
| **vLLM** | `GET /metrics` | Yes (`vllm:`) | `tok/s`, Prefill, Req, ITL p50/p95/p99, KV%, Prefix Cache%, Queue Wait, Preempt, Spec Decode |
| **SGLang** | `GET /metrics` (`--enable-metrics`) | Yes (`sglang:`) | `tok/s`, Prefill, Req, ITL p50/p95/p99, KV%, Radix Cache%, Queue Wait, Spec Decode |
| **1CatRT** | `GET /v1/1cat/status` + `/health` | Yes | `tok/s`, Prefill, Req, ITL p50/p95/p99, KV%, Prefix Cache%, Queue Wait, Preempt, Spec Decode |
| **None / Offline** | — | Standalone | Cluster `GPU%` / `Power W` chart, full GPU matrix, per-GPU process inspector |

## CLI Usage & Preview

You can also run `rex-gpu` directly from any terminal or try the built-in synthetic demo without a GPU:

```sh
# Preview full dashboard with synthetic 8x H100 + vLLM traffic
rex-gpu --demo

# Preview standalone GPU-only mode (no inference engine)
rex-gpu --demo-idle

# Monitor remote GPUs over SSH + local vLLM endpoint
rex-gpu --gpu-host my-gpu-server --url http://127.0.0.1:8000
```

## Keybindings

| Key | Action |
| --- | --- |
| `↑` `↓` `←` `→` / `h` `j` `k` `l` / `0-9` / Click | Select GPU to inspect its running processes |
| `a` / Click GPU or Processes header | Toggle between selected single GPU and `ALL` GPUs |
| `PgUp` / `PgDn` / Mouse Wheel | Scroll process table (or cycle GPUs over the GPU matrix) |
| `m` | Cycle chart metric (`auto` → `GPU%` → `Power W` → `tok/s`) |
| `v` | Toggle 60fps dot-matrix (`DOT`) / solid bars (`BLK`) |
| `[` / `]` | Adjust time window (`20s` / `40s` / `80s`) |
| `f` | Cycle refresh rate (`30` / `60` / `120` FPS) |
| `g` | Pause / resume GPU poller |
| `p` | Pause / resume display |
| `r` | Reset chart history and peak |
| `q` / `Ctrl-C` | Quit |

## License

MIT
