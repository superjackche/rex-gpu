-- rex-gpu: 60fps Retina GPU & unified LLM inference telemetry plugin for Rex
--
-- Quick start in ~/.config/rex/init.lua:
--   require("plugins.rex-gpu").setup()
--
-- With options:
--   require("plugins.rex-gpu").setup{
--     url = "http://127.0.0.1:8000",   -- optional vLLM / SGLang / 1CatRT endpoint
--     engine = "auto",                 -- auto | vllm | sglang | 1cat | none
--     gpu_host = nil,                  -- optional SSH host for remote NVIDIA GPUs
--     fps = 60,                        -- 30 | 60 | 120
--     hud_key = "shift+cmd+m",
--     dock_key = "shift+cmd+k",
--     tab_key = "shift+cmd+l",
--   }

local M = {}

local SHELL = "com.superlogical.terminal.shell"

local DEFAULT_THEME = {
  background = "#0b1020",
  foreground = "#e2e8f0",
  cursor = "#38bdf8",
  scheme = "dark",
}

local function shell_quote(s)
  return "'" .. tostring(s):gsub("'", "'\\''") .. "'"
end

local function build_command(opts, hud_mode, extra_url, extra_host)
  local bin = opts.binary
  local prefix
  if bin and bin ~= "" then
    prefix = "exec " .. shell_quote(bin)
  else
    prefix = 'BIN="$(command -v rex-gpu || echo "$HOME/.local/bin/rex-gpu")"; '
      .. 'if [ ! -x "$BIN" ]; then echo "rex-gpu binary not found. Install via cargo or GitHub Releases: https://github.com/superjackche/rex-gpu"; sleep 6; exit 1; fi; '
      .. 'exec "$BIN"'
  end

  local parts = { prefix }
  if hud_mode then
    table.insert(parts, "--hud")
  end
  local url = extra_url or opts.url
  if url and url ~= "" then
    table.insert(parts, "--url " .. shell_quote(url))
  end
  if opts.engine and opts.engine ~= "" then
    table.insert(parts, "--engine " .. shell_quote(opts.engine))
  end
  local gpu_host = extra_host or opts.gpu_host
  if gpu_host and gpu_host ~= "" then
    table.insert(parts, "--gpu-host " .. shell_quote(gpu_host))
  end
  if opts.fps then
    table.insert(parts, "--fps " .. tostring(opts.fps))
  end
  if opts.window then
    table.insert(parts, "--window " .. tostring(opts.window))
  end
  if opts.style == "blocks" then
    table.insert(parts, "--blocks")
  elseif opts.style == "dots" then
    table.insert(parts, "--dots")
  elseif opts.style == "braille" then
    table.insert(parts, "--braille")
  end
  if opts.demo then
    table.insert(parts, "--demo")
  end
  return table.concat(parts, " ")
end

local function monitor_block(opts, label, hud_mode, extra_url, extra_host)
  local cmd = build_command(opts, hud_mode, extra_url, extra_host)
  return rex.layout.block{
    flavor = SHELL,
    label = label,
    options = {
      command = { "sh", "-lc", cmd },
      theme = opts.theme or DEFAULT_THEME,
      exit = { on_completion = true },
    },
  }
end

local function active_window(view)
  if not view or not view.windows then return nil end
  for _, w in ipairs(view.windows) do
    if w.window_id == view.active_window_id then
      return w
    end
  end
  return view.windows[1]
end

local function find_labeled_in_window(win, target_label)
  if not win or not win.layers then return nil, nil end
  for _, layer in ipairs(win.layers) do
    if layer.blocks then
      for _, b in ipairs(layer.blocks) do
        if b.label == target_label then
          return layer, b
        end
      end
    end
  end
  return nil, nil
end

function M.setup(opts)
  opts = opts or {}

  -- 1. Toggle Floating HUD (keeps sparkline running when minimized)
  rex.action{
    name = "rex_gpu_hud",
    title = "GPU Monitor: Toggle Floating HUD",
    description = "Toggle a floating GPU & LLM token-speed HUD without stealing focus",
    category = "GPU Telemetry",
    keywords = "gpu nvidia vllm sglang 1cat token speed hud monitor",
    run = function(_ctx, _args)
      local view, err = rex.session.view{}
      if err ~= nil then error(err, 0) end
      local win = active_window(view)
      if not win then return end

      local layer = find_labeled_in_window(win, "rex-gpu-hud")
      if layer and layer.kind ~= "tiled" then
        local next_state = (layer.state == "minimized") and "normal" or "minimized"
        local _, serr = rex.session.set_layer_state{
          layer_id = layer.layer_id,
          state = next_state,
        }
        if serr ~= nil then error(serr, 0) end
        return { action = next_state, layer_id = layer.layer_id }
      end

      local bounds = opts.hud_bounds or { 0.14, 0.02, 0.84, 0.28 }
      local res, lerr = rex.session.new_layer{
        window_id = win.window_id,
        bounds = bounds,
        focus = false,
        layout = monitor_block(opts, "rex-gpu-hud", true, nil, nil),
      }
      if lerr ~= nil then error(lerr, 0) end
      return { action = "created", layer_id = res.layer_id }
    end,
  }

  -- 2. Toggle Docked Bottom Strip
  rex.action{
    name = "rex_gpu_dock",
    title = "GPU Monitor: Toggle Bottom Strip",
    description = "Dock or close a compact live GPU & token-speed bar below the current pane",
    category = "GPU Telemetry",
    keywords = "gpu nvidia dock strip split monitor vllm sglang",
    run = function(_ctx, _args)
      local view, err = rex.session.view{}
      if err ~= nil then error(err, 0) end
      local win = active_window(view)
      if not win then return end

      local _, blk = find_labeled_in_window(win, "rex-gpu-dock")
      if blk then
        local _, cerr = rex.call("block.close", { block_id = blk.block_id })
        if cerr ~= nil then error(cerr, 0) end
        return { action = "closed", block_id = blk.block_id }
      end

      local res, serr = rex.session.new_split{
        window_id = win.window_id,
        direction = "vertical",
        side = "after",
        ratio = opts.dock_ratio or 0.80,
        focus = false,
        layout = monitor_block(opts, "rex-gpu-dock", true, nil, nil),
      }
      if serr ~= nil then error(serr, 0) end
      return { action = "docked", block_ids = res.block_ids }
    end,
  }

  -- 3. Open or Focus Dedicated Full Dashboard Tab
  rex.action{
    name = "rex_gpu_tab",
    title = "GPU Monitor: Open Full Dashboard Tab",
    description = "Open or focus a full-window GPU, per-GPU process, and LLM telemetry dashboard",
    category = "GPU Telemetry",
    keywords = "gpu nvidia processes dashboard tab vllm sglang monitor",
    run = function(_ctx, _args)
      local tab_label = opts.tab_label or "GPU-Monitor"
      local view, err = rex.session.view{}
      if err ~= nil then error(err, 0) end
      if view and view.windows then
        for _, w in ipairs(view.windows) do
          if w.label == tab_label then
            rex.session.focus_window{ window_id = w.window_id }
            return { action = "focused", window_id = w.window_id }
          end
        end
      end

      local res, werr = rex.session.new_window{
        label = tab_label,
        focus = true,
        layout = monitor_block(opts, "rex-gpu-full", false, nil, nil),
      }
      if werr ~= nil then error(werr, 0) end
      return { action = "opened", window_id = res.window_id }
    end,
  }

  -- 4. Interactive Connect (choose inference URL or remote SSH host on the fly)
  rex.action{
    name = "rex_gpu_connect",
    title = "GPU Monitor: Connect to Endpoint or Host",
    description = "Open a GPU dashboard connected to a custom vLLM/SGLang/1CatRT URL or SSH host",
    category = "GPU Telemetry",
    keywords = "gpu connect ssh vllm sglang 1cat url remote",
    run = function(_ctx, _args)
      local target, err = rex.ui.input{
        title = "GPU Monitor Target",
        prompt = "http://host:port (vLLM/SGLang/1CatRT) or ssh-host (leave empty for local GPUs)",
      }
      if err ~= nil or target == nil then return end
      target = tostring(target):match("^%s*(.-)%s*$")
      local extra_url, extra_host = nil, nil
      if target:match("^https?://") then
        extra_url = target
      elseif target ~= "" then
        extra_host = target
      end

      local label = (target ~= "" and ("GPU:" .. target)) or "GPU-Monitor"
      local res, werr = rex.session.new_window{
        label = label,
        focus = true,
        layout = monitor_block(opts, "rex-gpu-custom", false, extra_url, extra_host),
      }
      if werr ~= nil then error(werr, 0) end
      return { action = "opened", window_id = res.window_id, target = target }
    end,
  }

  -- Optional keybindings (defaults provided, set to false to disable)
  local hud_key = opts.hud_key
  if hud_key == nil then hud_key = "shift+cmd+m" end
  if hud_key then
    rex.bind(hud_key, "rex_gpu_hud")
  end
  if opts.hud_key_alt then
    rex.bind(opts.hud_key_alt, "rex_gpu_hud")
  end

  local dock_key = opts.dock_key
  if dock_key == nil then dock_key = "shift+cmd+k" end
  if dock_key then
    rex.bind(dock_key, "rex_gpu_dock")
  end
  if opts.dock_key_alt then
    rex.bind(opts.dock_key_alt, "rex_gpu_dock")
  end

  local tab_key = opts.tab_key
  if tab_key == nil then tab_key = "shift+cmd+l" end
  if tab_key then
    rex.bind(tab_key, "rex_gpu_tab")
  end
  if opts.tab_key_alt then
    rex.bind(opts.tab_key_alt, "rex_gpu_tab")
  end
end

return M
