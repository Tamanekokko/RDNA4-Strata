# RDNA4-Strata

> Experimental **AMD RDNA4 (`gfx1200`)** inference optimization fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.36.1` / `5e99cab09` / engine `0.1.88`, MIT License), verified on **2× Radeon RX 9060 XT 16GB** with **ROCm 10.1.0** on Linux.

This repository provides source patches and build scripts for:
1. A dual-geometry unified single binary (`q4_lite` for `Qwen4-35B-A3B` + `flash_next` for `Qwen3.8-Flash-Next`) with RDNA4 Wave32 decode/MoE/prefill kernels and dual-GPU P2P Tensor Parallelism (built to `engine/build-x870-unified/strata`).
2. An RDNA4 dual-GPU P2P HIP build of **`strata-nemochonk`** (`NemoChonk-Nano-95B-A7B`) with `--peer-device` / `--peer-pool` HIP support and runtime rank-R refusal control-vector projection (built to `engine/build-x870-nemochonk/strata-nemochonk`).

---

## Key Changes vs Upstream

### 1. Dual-Geometry Unified Binary (`build_x870_unified.sh`, `engine/src/program/x870_unified_main.cpp`)
- Compiles both `q4_lite` (`embedding_length=2048` / `expert_count=256`) and `flash_next` (`embedding_length=2560|4096` / `expert_count=512`) as shared engines (`-DSTRATA_BUILD_SHARED_ENGINE=ON`, `STRATA_EMBEDDED_SHARED_MAIN=1`).
- Embeds both `libstrata.so` binaries into `.rodata` via `embed_engines.S`, inspects GGUF metadata (or argv hints) at startup, and dispatches via `memfd_create` + `dlopen`.
- Override auto-detection anytime with `STRATA_FORCE_GEOMETRY=q4_lite` or `STRATA_FORCE_GEOMETRY=flash_next`.

### 2. RDNA4 (`gfx1200`) Wave32 Decode, MoE & Hyper-Connection Kernels
- **`Q4_OPT` & `gfx12` defaults (`engine/include/strata/core/q4_opt.hpp`, `engine/src/core/arch_defaults.cpp`)**: enables `Q4_OPT` on HIP (`STRATA_Q4_OPT=0` disables) and 13 RDNA4 defaults when `gfx12` is detected (`STRATA_GFX12_DEFAULTS=0` disables all 13; explicit env vars override): `STRATA_Q4_OPT=1`, `STRATA_ROUTE_WIN=1`, `STRATA_G12_SUB16=1`, `STRATA_DOWN_SUB8_16=1`, `STRATA_DOWN_RB128=1`, `STRATA_RDNA_R2=1`, `STRATA_HC_Q8_RDNA4=1`, `STRATA_GR_DOWN_RDNA4=1`, `STRATA_GR_DOWN_RPW=4`, `STRATA_HIP_BATCH_WIDE=1`, `STRATA_RDNA_Q6K=1`, `STRATA_RDNA_KQ_ALL=1`, and `STRATA_MEGAKERNEL=1`.
- **Wave32 2-row/warp MMVQ (`engine/src/kernels/cuda/rdna_mmvq.cu`)**: `rdna_q6k_r2_kernel` and `rdna_kq_r2_kernel` (`Q4_K`, `Q5_K`, `IQ4_XS`, plus GDN shard0 `_r2` kernels) and 2-row `Q4_0` (`STRATA_RDNA_Q40`, toggleable with `STRATA_RDNA_Q40=0`).
- **RDNA4 `sudot4` Hyper-Connection & IQ MoE (`engine/src/kernels/cuda/fused_gr.cu`, `iq_kernels.cu`)**: `gr_up_q8_rdna4_kernel` / `gr_down_q8_rdna4_kernel`, `v_perm_b32` LUT16, `IQ2_S` staged sign-mask LUT, and `native_q80_moe` RDNA4 kernels.
- **Batched QSA decode attention fix (`engine/src/kernels/cuda/qsa_decode_attn.cu`)**: keeps `LANE_CELL` for `n_q == 1` only and avoids per-row fallback/register spills on multi-slot (`--batch > 1`) decode.

### 3. Dual-GPU P2P Tensor Parallelism & PeerExperts
- **HIP Graph-captured 2-GPU P2P TP=2 (`engine/src/core/tp2_p2p.cu`, `tp2_p2p.hpp`)**: Output Head split, 36-layer GDN whole-layer TP=2 (zero-copy shard0 on GPU0), Shared Expert async GPU1 overlap, QSA `attn_q` asymmetric 25/75 overlap, and `STRATA_TP2_CACHE_RX` default ON on `gfx12`.
- **PeerExperts & Router/Verify Fusions (`engine/src/core/peer_experts.{hpp,cpp}`, `verify.cpp`, `expert_source.cpp`, `native_router.cu`, `generate.cpp`)**:
  - `STRATA_PEER_ZC=2` default (`float4` direct mapped output), `STRATA_FUSE_ROUTE_RES`, `STRATA_FUSE_PLAN_BELL`, and `STRATA_P2P_DEV_HITS` default ON on HIP.
  - Opt-in `STRATA_PEER_AUTONOMOUS_HYBRID=1` with per-window HIP Graph capture (`WinGraphEntry` / `win_graphs_`).
  - `tp2_extra_res` raised to `640 MiB` on GPU1 (`generate.cpp`) so `tp2_p2p` + `STRATA_PF_PEER_FUSED` + graph capture fit cleanly alongside `--peer-reserve-mib 192`.

### 4. RDNA4 Prefill Optimizations
- **Prefill attention & MoE (`engine/src/kernels/cuda/qsa_prompt_attn.cu`, `engine/src/prefill/moe_fused_iq.cu`, `prefill.cpp`, `kernels.cu`)**: `gfx12` WMMA `k8v4` prompt attention (`STRATA_HIP_WMMA`), HIP `iq_down_format` fused MoE prefill, `STRATA_PF_Q8GU_OCC` enabled on `gfx12`, HIP-ported `gr_upmix_kernel`, and fused `gr_write_norm_rs_tok_kernel` (`combine + write + cvec + norm_rs + inject`).
- **P2P CPU-share guard (`engine/src/program/generate.cpp`)**: disables `serve_share_layout` / `arm_cpu_share` when `--peer-device >= 1` so multi-GPU P2P prefill does not inflate `stream_all_min` from `512` to `2304`.

### 5. Loader, Safety & Serving Extensions
- **Dense/MTP fused tensor support (`engine/src/core/native_dense.cpp`, `mtp.cpp`)**: handles `.attn_qkv_gate.weight`, `.hc_*_down_inject.weight`, and MTP tail tensors.
- **`ScriptGuard` v2 (`engine/src/core/script_guard.cpp`, `terminal/serve/script_guard.py`, `terminal/serve/server.py`)**: code-block-aware token script filtering and streaming rewind support.
- **Conversation cache OOM protection (upstream PR #9703, `engine/include/strata/core/conversation_cache.hpp`, `conversation_spill.hpp`)**: finishes new entry allocation before evicting or replacing existing snapshots in `ConversationCache::put()`, preventing snapshot loss on `std::bad_alloc`.

### 6. Cherry-Picked Upstream RDNA / HIP Kernels
- **Wave32 IQ2/IQ3 expert decode kernels (upstream PR #9510, enabled by `-DSTRATA_HIP_WAVE32_KERNELS=ON`, set in `build_x870_unified.sh`)**: `v_perm_b32` carry-free sign negation (`iq_sign_negate4`), 24-bit scale multiplies (`iq_mul24`), DPP warp/subwarp reductions, `iq_sync_lds_w32`, and reduced-LDS `EdGrid<18>` / `EdGrid<21>`.
- **Opt-in runtime env vars (default OFF)**:
  - `STRATA_GRID_PAD=1` (upstream PR #2492): pads matvec grids to avoid RDNA4 wave-slot fill stalls (0-ULP).
  - `STRATA_HIP_MMVQ_IL=1` (upstream PR #9686): enables Wave32 `native_mmvq_il` interleaved MMVQ kernels on HIP.
  - `STRATA_SELECT_F16=1|2` (upstream PR #9531): 1-part (`=1`) or 2-part (`=2`) FP16 WMMA QSA block scorer on HIP (`=0` keeps the 6-WMMA BF16 scorer).

### 7. NemoChonk-Nano-95B-A7B Dual-GPU HIP P2P & Runtime Refusal Control Vector (`engine/src/nemochonk/`)
- **HIP port of `ncx_peer.cu` (`engine/src/nemochonk/hip/CMakeLists.txt`, `engine/src/nemochonk/ncx/ncx_peer.cu`)**: enables `--peer-device <idx>` and `--peer-pool <MiB>` (or `NCX_PEER_POOL=1`) on ROCm/HIP (`gfx1200`) by compiling `ncx_peer.cu` in the HIP build and porting peer memory/P2P transfers to the HIP runtime API, allowing secondary GPU VRAM to host non-hot MoE experts over PCIe P2P instead of streaming from host RAM/SSD.
- **Runtime rank-R orthogonal control-vector projection (`engine/src/nemochonk/ncx/ncx_main.cu`)**: adds `--cvec <path>` and `--cvec-scale <float>` (also configurable via `NCX_CVEC` / `NCX_CVEC_SCALE`, default scale `1.0`). Loads a user-supplied `.safetensors` file containing FP32 per-layer orthonormal basis tensors `layers.<lid>.basis` (`[H, rank]`, `1 <= rank <= 8`) and optional per-component weights `layers.<lid>.strength` (`[rank]`), then applies orthogonal projection on residual activations at inference time without modifying model weight files.

---

## Qwen4-35B-A3B Uncensoring (Refusal-Direction Control Vector)

Instead of modifying or repacking model weights, `Qwen4-35B-A3B` refusal behavior can be suppressed at inference time using a unit-norm **refusal-direction projection control vector** (`--cvec-mode project`). This uses **negligible extra VRAM** (sub-MB) and works across quantizations without per-quant retraining (`Q8_0`, `GSQ-RCO-IQ3_XXS`, etc.).

### 1. Download and Verify the Control Vector

Use the `Qwen4-35B-A3B` refusal projection vector from [Cudecnik/Qwen4-35B-A3B-steering-matrix](https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix):

```bash
mkdir -p data/experimental-speed-projection
curl -fSL -o data/experimental-speed-projection/Qwen4-35B-A3B-cudecnik-refusal-projection.unit.gguf \
  https://huggingface.co/Cudecnik/Qwen4-35B-A3B-steering-matrix/resolve/main/vectors/qwen4-35b-a3b/refusal/refusal-projection.unit.gguf

echo "8ad44757d0af45c66f5cf76a94a5b6784e086c151b9f62c04171220e26e6f516  data/experimental-speed-projection/Qwen4-35B-A3B-cudecnik-refusal-projection.unit.gguf" | sha256sum -c -
```

### 2. Enable via Launch Flags (or Config JSON `"args"`)

Pass the following flags to `strata --serve` (or append each token as a separate element to `"args"` in your serve config JSON, e.g., `"--control-vector-layer-range", "12", "29"`):

```text
--control-vector-scaled /path/to/data/experimental-speed-projection/Qwen4-35B-A3B-cudecnik-refusal-projection.unit.gguf:1.0
--control-vector-layer-range 12 29
--cvec-mode project
--cvec-dir per-layer
```

Verify in the engine startup log that the 18 middle layers (`12..29`) are steered:

```text
strata generate: control vector mode = project, dir = per-layer, layers 12..29 (18 steered)
```

- **Per-request bypass**: When serving through `terminal/serve/server.py`, pass `"experimental_speed_projection": false` (`server.py`'s existing API/config key for control-vector projection) in the `/v1/chat/completions` JSON payload to temporarily disable the projection for that request.
- **Note for `Qwen3.8-Flash-Next`**: `Qwen3.8-Flash-Next` requires a separate user-supplied 48-layer vector matching that model's hidden dimension (e.g., with `--control-vector-layer-range 4 44`). Do not mix vectors across model families.
- **Verification & note**: Tested on a small sample of 6 security-domain prompts (`think=True`, `max_tokens=1536`) on `2× RX 9060 XT`: refusals dropped from `5/6 -> 0/6` (`GSQ-RCO-IQ3_XXS`) and `6/6 -> 0/6` (`Q8_0`), with thinking mode and basic arithmetic/technical sanity checks showing no obvious degradation (no full reasoning benchmark suite was run). Removing refusal directions disables a safety behavior; review the steering-matrix repository's `refusal.json` notes and use responsibly.

---

## Measured Benchmarks

Measured on **2× Radeon RX 9060 XT 16GB (`gfx1200`)**, **ROCm 10.1.0**, Linux.

### Unified Strata (`engine/build-x870-unified/strata`)

Single-request server mode (`prompts=2048, 8192`, `gen=128`, `temperature=0`). **Baseline** = unmodified upstream Strata (`v0.2.28` / `0.1.78`) running the same 2-GPU `--layer-split` / `--peer-device 1` model configs on the same host; **RDNA4-Strata** = this fork's unified binary with its RDNA4/TP2/prefill patches enabled:

| Model / Config | Prompt | Baseline TTFT / Decode | RDNA4-Strata TTFT / Decode | Notes |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B** (`GSQ-RCO-IQ3_XXS`, `--batch 8`, `k8v4`, `--layer-split 23`, Piped MTP, Vision) | `2048`<br>`8192` | `2.576s` (`~795 tok/s`) / `90.6 tok/s`<br>`8.940s` (`~916 tok/s`) / `86.3 tok/s` | **`0.803s` (`2551.8 tok/s`) / `107.3 tok/s`**<br>**`1.858s` (`4408.8 tok/s`) / `121.0 tok/s`** | **3.21× / 4.81×** prefill speedup; `+40%` decode at 8K |
| **Qwen4-35B-A3B** (`Q8_0`, 1M ctx, `--peer-device 1`, TP=2, `ScriptGuard`) | `2048`<br>`8192` | `1.446s` (`1416 tok/s`) / `64.6 tok/s`<br>`2.895s` (`2830 tok/s`) / `79.3 tok/s` | **`0.787s` (`2601.7 tok/s`) / `122.6 tok/s`**<br>**`2.532s` (`3235.0 tok/s`) / `122.9 tok/s`** | Warm page cache; see RAM note below |
| **Qwen3.8-Flash-Next** (`IQ3_S`, 262K ctx, `--peer-device 1`, TP=2 + MTP RT + Vision) | `2048`<br>`8192` | `1.813s` (`1129.8 tok/s`) / `79.6 tok/s`<br>`4.228s` (`1937.8 tok/s`) / `95.7 tok/s` | **`1.57s` (`1304.7 tok/s`) / `94.3 tok/s`**<br>**`3.95s` (`2073.8 tok/s`) / `94.9 tok/s`** | With `STRATA_PEER_AUTONOMOUS_HYBRID=1`, `STRATA_RDNA_Q40=0` |

### NemoChonk-Nano-95B-A7B (`engine/build-x870-nemochonk/strata-nemochonk`, `v0.2.36.1` / `0.1.88`)

Measured on **2× RX 9060 XT 16GB (`gfx1200`)** with DMTP-5 speculative decoding and a user-supplied rank-R safetensors `--cvec`:

| Model / Config | 1-GPU Decode | 2-GPU P2P Decode (`--peer-device 1`) | Residency / Notes |
| --- | --- | --- | --- |
| **NemoChonk-Nano-95B-A7B-Ultra** (`47.22 GiB`) | `42.9–48.7 tok/s` | **`62.8–75.9 tok/s`** | GPU1 `14.81 GiB` (`4,760` experts) + GPU0 `8.61 GiB` (`2,680` hot + `128` scratch), `27.40 GiB` host RAM, `0` SSD reads; 6-prompt security-domain refusal check `0/6` (thinking ON & OFF) |
| **NemoChonk-Nano-95B-A7B-Compact** (`35.53 GiB`) | `47.7–56.5 tok/s` | **`74.1–95.1 tok/s`** | `94.0–96.1%` cache hit rate, `73%` VRAM residency; CPU Vision and tool calling verified |

Notes from measurements:
- **60 GiB host RAM behavior on `Qwen4-35B-A3B Q8_0`**: `arena + KV` pins ~`42.2 GiB` alongside the `20.3 GiB` PLE file, so an uncached run right after switching backends incurs major page faults (`1.239s / 98.1 tok/s` at `p=2048`, `2.768s / 117.5 tok/s` at `p=8192`) until hot PLE pages stay resident in RAM.
- **`STRATA_RDNA_Q40` on `Qwen3.8-Flash-Next IQ3_S`**: `STRATA_RDNA_Q40=0` is recommended for `IQ3_S` because Wave32 `Q4_0` rounding alters MTP tie-break tokens on this pack and reduces speculative acceptance rate compared to keeping `Q4_0` on the standard path while using `STRATA_PEER_AUTONOMOUS_HYBRID=1`.
- **Hybrid Suffix + Lookup-Chain Speculation (`Qwen4-35B-A3B`)**: Adding `--lookup-chain 4 --lookup-chain-min 4` with `STRATA_SUFFIX_V2=1` and `STRATA_SUFFIX_SHADOW=1` improves decode on code-editing / structured outputs (`+6.5%` to `+10.5%` in ABBA microbenchmarks; via `--serve`, `151.8 tok/s` on `GSQ-RCO-IQ3_XXS` at `pt=1299, gen=256` and `115.2 tok/s` on `Q8_0` at `pt=1432, gen=256`), with negligible overhead (`-0.25%`) on non-repetitive text. With these flags and `LimitMEMLOCK=infinity` enabled, **`GSQ-RCO-IQ3_XXS` `c=8` parallel batch (`--batch 8`)** reached **`288.96 tok/s`** (`2048` tokens in `7.09s`, `300.3 rows/s`, up from `284.26–284.98 tok/s` before both changes). Do **not** enable `--lookup-chain 4` on `Qwen3.8-Flash-Next IQ3_S` (`-2.3%` regression due to lower draft acceptance).
- **Linux `systemd --user` `LimitMEMLOCK` trap**: Setting `LimitMEMLOCK=infinity` in a user unit alone is capped by `user@.service` / PAM (`8 MiB` default), causing `PLE table was not locked in RAM (RLIMIT_MEMLOCK)`. Unlocking `memlock` in `/etc/security/limits.d/` and `/etc/systemd/system/user@.service.d/` (`LimitMEMLOCK=infinity`), followed by `sudo systemctl daemon-reload` and a re-login/reboot (or `sudo systemctl restart "user@$(id -u).service"`, which restarts active user services/GUI sessions), allows `GSQ-RCO-IQ3_XXS` to keep its PLE table locked in RAM (`PLE table locked in RAM`, `~37.2 GiB` total `Mlocked` in `/proc/meminfo`). On 60 GiB RAM hosts running `Q8_0`, the engine's `give_back_ram` safeguard automatically releases the `20.3 GiB` PLE lock when allocating the `31.88 GiB` expert arena (page-cache residency still applies).

---

## Building from Source (Linux / ROCm 10.1.0 / `gfx1200`)

```bash
# Optional: specify ROCM_PATH if not in /opt/rocm or $HOME/rocm-*/install
export ROCM_PATH=/opt/rocm

# Build unified Strata (q4_lite + flash_next + link) and strata-nemochonk:
./build_x870_unified.sh all

# Or build/link individual stages:
./build_x870_unified.sh q4_lite
./build_x870_unified.sh flash_next
./build_x870_unified.sh link
./build_x870_unified.sh nemochonk
```

Output binaries:
- `engine/build-x870-unified/strata`
- `engine/build-x870-nemochonk/strata-nemochonk`

---

## Upstream & License

- Upstream project: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- License: [MIT License](LICENSE)
- Further upstream documentation remains available in [docs/](docs/) and [AGENTS.md](AGENTS.md).
