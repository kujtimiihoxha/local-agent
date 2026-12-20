# local-agent

Run Muse Glimmer 1.5 30B locally on your Mac with [Splash](https://github.com/incoai/splash) and [fx](https://github.com/vercel-labs/fx).

```sh
./agent
```

On first run, `./agent` walks through setup step by step, asking for your
confirmation before each step:

1. Install [Homebrew](https://brew.sh) if missing (needed for Splash).
2. Install Splash (`incoai/tap/splash`) via Homebrew if missing.
3. Install `fx` (`https://fx.sh/setup.sh`) if missing.
4. Download [the model and vision projector](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
   and [the DFlash assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
   (~21 GiB plus room for the prefix cache) if not already on disk.
5. Add or update the `splash` connection in `~/.fx/settings.json` (preserving
   other providers, models, and settings).
6. Optionally link `~/.local/bin/local-agent` so you can run `local-agent`
   from any project directory.

On subsequent runs, `./agent` (or `local-agent`) starts Splash in the
background if needed, skips any step that is already done, and opens `fx`
directly. Extra arguments are forwarded to `fx` (for example,
`local-agent ask "read two files"`, `local-agent -c`, or `local-agent -- --help`).

## Requirements

Use an M3 or newer Mac with macOS 26.4 or later and Python 3. Tested on 48 GB
M3 Max and M5 Pro Macs with Splash 1.9.0.

The launcher reuses a complete local copy under
`~/Library/Application Support/local-agent/glimmer_1_5/` if the GGUF files
are in `model/` and the draft weights and config are in `assistant/`.

## fx configuration

`./agent` registers a `splash` connection (or `splash-<port>` when
`SPLASH_PORT` is changed) in `~/.fx/settings.json` (or `$FX_HOME/settings.json`)
with the server's live context limit, vision support, reasoning efforts
(`low`, `medium`, `high`, `xhigh`, defaulting to `medium`), and extended
timeouts while preserving other providers and settings.

It launches `fx` with `FX_PROVIDER` and `FX_MODEL` pointed at Splash, and
defaults `FX_PERMISSION_MODE=ask` when no `permission_mode` is saved in
`settings.json` so `fx`'s `auto` permission reviewer does not send extra
30B review requests to Splash. Pass `--auto`, `--full-access`, or run
`/permissions` inside `fx` to change it, and `/effort high` or `/effort xhigh`
whenever you want deeper reasoning.

## Server

| Command | What it does |
| --- | --- |
| `./agent [args]` | Set up if needed, start Splash in the background, and open `fx` |
| `./agent status` | Show the API address, KV/verify mode, GPU/ANE split, and cache usage |
| `./agent stop` | Save cached prefixes and free memory |
| `./agent serve` | Run the Splash server in the foreground |
| `./agent serve --disable-ane` | Start in GPU-only mode after stopping the server |
| `./agent serve --kv-format bf16 --verify-rows all` | Start in full-precision KV / repeatable-eval mode |
| `./agent serve --help` | List Splash server options |

OpenAI-compatible clients can also use `http://127.0.0.1:8000/v1` and model
`glimmer_1_5`, or open [local chat](http://127.0.0.1:8000) while Splash is
running. Set `SPLASH_PORT` to change the port. Background startup logs go to
`~/.cache/local-agent/splash-8000.log` on the default port.

[Persistent prefix caching](https://github.com/incoai/splash/blob/1.9.0/docs/server.md#persistent-cache)
stores prompt-derived data in `~/Library/Caches/Splash/prefix-cache/`.
Keep that directory private. Splash sizes the automatic SSD cache from free
disk space beyond a 10 GiB reserve and can evict older entries to free space.

The launcher uses the original weights, BF16 GPU activations, INT8 KV cache
(`--kv-format int8`), and adaptive draft verification (`--verify-rows auto`)
for higher throughput and lower KV memory usage at long contexts. Splash
chooses the [Neural Engine split](https://github.com/incoai/splash/blob/1.9.0/docs/internals.md#neural-engine-prefill)
automatically and uses INT8 on the Neural Engine.

## Tests

Run the test suite without installing anything or loading weights:

```sh
python3 -m unittest discover -s tests
```
