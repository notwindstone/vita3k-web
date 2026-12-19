# Ahead-of-time (AOT) Wasm module

The lazy region JIT (REGION_ABI.md) forms, emits and installs regions while the
guest runs, keeps them in an LRU cache, revalidates them after HLE and chains
them through a hashed dispatch map. On a retail title that streams through tens
of thousands of regions, that machinery costs far more than the generated code.
The AOT builder validates blocks during discovery. It translates each member
again with the recorded settings to emit its function body, then resolves
static exits after choosing the final owner of each address. This last step
only appends the dispatch tail. The lazy JIT handles uncovered code.

## Build and use

After loading the preload chain and `app0:eboot.bin`, the runtime applies the
title patches before building or verifying an image. The staged `patch`
directory takes precedence. For an offline build with no staged directory,
set `VITA3K_PATCH_DIR=browser/patches` to match the browser defaults. A change
to the patched text invalidates its range hash and the player rebuilds the
cached image.

```sh
VITA3K_NULL_GPU=1 VITA3K_AOT_BUILD=limbo.aot.wasm [VITA3K_AOT_SEEDS=seeds.txt] \
  node build/web64/browser/vita3k_web_app_bench.js .limbo_work/stage PCSE00268
```

* Code ranges: text segment (segment 0) of each loaded module with an unwind
  table, an entry point or a seed, up to the `.ARM.exidx` end-of-code sentinel
  (a final `EXIDX_CANTUNWIND` entry) or the module info, whichever comes first;
  the rest of the segment is read-only data (`WasmJitCPU::aot_code_size`).
* Roots: module start/stop, `.ARM.exidx` function starts
  (`WasmJitCPU::aot_exidx_functions`, which restores the Thumb bit SCE tables
  omit for some Thumb routines), function exports (variable exports are data),
  Thumb values of the module's absolute relocations (function pointers; a
  fixed-address executable such as Limbo has none), and optional seeds. Seeds
  are full location keys of blocks the lazy JIT executed
  (`VITA3K_AOT_SEEDS_OUT=<file>` records them in any JIT run).
* Discovery beyond the roots, so a title needs no seeds:
  * Calls and returns are followed; call targets become roots.
  * Switches: a block ending in Thumb `TBB`/`TBH [pc, Rm]` adds its cases as
    members. The builder validates every target before adding any cases. A
    bound requires `CMP Rm, #imm` followed immediately by `BHI`, `BGT` or
    `BCS` and then the switch, with no intervening instructions. Without a
    valid bound, the nearest case ends the scan. Only trailing zero padding
    for halfword or word alignment is accepted.
  * Gap sweep: after discovery, an uncovered spot that starts with a push of
    LR right after a function-ending instruction (return, unconditional
    branch, padding) becomes a candidate. The builder follows confirmed calls
    before taking another candidate, skipping decoded table spans. ARM
    prologues count only in ranges that already have ARM functions.
  * System modules loaded later: `run_app` preloads, right after the fixed
    preload chain and before the image is built or loaded, the auto-LLE
    sysmodules whose libraries the loaded modules import
    (`preload_imported_sysmodules`, `KernelState::imported_libraries`). They
    land at the same addresses in the build and in every run, so the image
    covers them, and the title's own `sceSysmoduleLoadModule` finds them
    loaded. Persona 4 Golden: `libscemp4` (movies) and `adhoc_matching`.

  Persona 4 Golden, scripted 100 s session, lazy-JIT block starts: 9022 with
  the roots alone, 1113 with the above (most of the rest is module_start code
  that runs before the image is loaded). An image built before the preload
  existed no longer matches and is rejected; rebuild it.
* The build also reports untranslatable blocks by first rejected IR op, and
  imported NIDs this build has no HLE body for.

At run time the module is supplied as a compiled `WebAssembly.Module`
(`Module.vita3kAotModule`; the Worker compiles `run-app`'s `aotUrl`, the Node
bench reads `VITA3K_AOT`). `WasmJitCPU::load_aot` verifies each range's bytes
against the build-time hash and refuses the module on any mismatch.

## Module ABI

Metadata version 11 requires rebuilding v10 images even at the same memory
width. A required u32 flags word follows the function spans. Bit 0
(`kAotFlagBulkLibc`) indicates at least one emitted bulk libc prologue.
Bit 1 (`kAotFlagSharedMemory`) indicates a shared memory import. The loader
rejects a missing word, unknown bits or a mismatch with the runtime's
memory sharing mode. Each Worker compares the entire `vita3k.aot` section
with the immutable metadata published alongside the LUT. It caches the
entry slot or rejection by module identity, metadata pointer and length,
using the lazy JIT until a matching module arrives. The exported
`entry(state, budget)` signature is unchanged.
Threaded images import `env.lwmutex_fast` with signature
`(host, i32, i32, i32) -> i32`. The table pointer in `JitState` selects
acceleration at run time, so one threaded image serves both settings.
Recognized hot stubs depend on all 12 bytes, including the return word and NID.
Each `env.fp64` call for NEON reciprocal or reciprocal-square-root estimates
handles four lanes.

Imports: `env.memory` (the building runtime's linear memory: Memory64 from the
web64 build, 32-bit from web32; the metadata records the width and
`load_aot` refuses an image for the other one), `env.mem_read`,
`env.mem_write`, `env.fp64`, the threaded helper above when sharing memory,
and the immutable global `env.aot_lut` (host pointer to the lookup table).
Defined function indices start at the function import count. In order these
are `entry`, the region fault helper, `transfer` and one region-shaped
`run(state, budget, memberIndex)` per AOT function in table order.

* The lookup table begins with one retirement word per range, followed by
  one u32 per halfword in range order. Each entry holds
  `aot_lut_entry(slot, block index, thumb)` or zero. Only default execution
  states (IT and E clear, default FPSCR mode) are addressable.
* Entry checks the FPSCR mode. Only `A32SetFpscr` can change its mode bits,
  so functions containing that operation recheck before transferring.
  Both checks give an exhausted budget priority over a mode mismatch.
  Functions that only change mode keep the CPSR packed. Functions that never
  use it skip flag promotion and publication.
* `transfer(state, remaining, pc, mode)` returns `Budget` for a nonpositive
  signed budget, `Miss` for an unowned PC and `EntryMiss` for mismatched mode.
  It probes the largest ranges first and passes the member index directly
  to the owner via `return_call_indirect`.
* Static exits can tail-call the owner directly while its range is live.
  A verified ARM MOVW/MOVT/BX veneer through r12 can also be skipped when
  the destination range is live and more than three ticks remain. The
  caller publishes r12 and the interworked PC and charges all three ticks.
  A failed guard transfers at the original address.
* Calls to verified TLS and lightweight mutex stubs can return straight
  to a member of the caller after two ticks. The ordinary call remains
  available for short budgets and retired stubs. A declined probe exits
  at SVC 0 with the stub's next PC and one tick charged for the SVC.
* The host sets each affected range flag before clearing individual LUT
  entries. This disables shortcuts into the range while unrelated functions
  in it remain reachable through ordinary lookup. Shortcuts spanning
  adjacent ranges check every range they depend on.

The host normally enters AOT without a lookup. On a miss it checks the Thumb
return sentinel, synchronizes the lazy cache with outstanding code writes,
and dispatches the uncovered PC lazily. A zero budget still gives the return
sentinel priority. Threaded CPUs publish their hot diagnostic counters on the
first and every 256th automatic entry, on nonzero returns, on explicit slices
and steps, and when releasing caches or destroying the CPU.

## Emission policy (deliberate differences from lazy regions)

* Entry by block index; no PC search tree, no stop/SMC polls, no dispatch
  counter. Budget is checked at transfers and backward member edges only, so a
  call may exceed its budget by one function's forward path (bounded by the
  region limit); the host accepts that overrun for AOT calls.
* Backward member edges branch directly to the target body.
* `unchecked_memory` (Memory64 only): guest accesses are plain window loads and
  stores. Guest faults are not reported and stores do not raise `smc_dirty`.
  AOT text is read-execute; a store into a covered page that does reach the
  checked path retires the functions on that page (the whole module only when
  the store spans pages that cannot be told apart). Invalidating a range, as
  unloading a module does, also retires its whole pages, so data later placed
  there stores without SMC checks (Persona 4 Golden unloads `libscemp4` after
  the movies). `VITA3K_AOT_CHECKED_MEMORY=1` keeps the probes for diagnosis.
* Unchecked Memory64 images can replace a root entry to SceLibc memcpy,
  memmove or memset with Wasm bulk memory operations. They mark every
  destination page, charge `4 + (length >> 5)` ticks and return via BX LR.
  This models the library ABI and approximates timing. Checked memory,
  non-root entries, overlapping memcpy, wrapping ranges, nonempty accesses
  to the first page and lengths over 32 MiB use translated instructions.
  The full charge must fit the remaining budget before any write, even
  for the four-tick zero-length return. Otherwise the translated body runs.
  `VITA3K_AOT_EXACT_LIBC=1` or active differential sampling
  (`VITA3K_AOT_DIFF` on single-Worker builds) disables bulk emission and
  rejects cached images with the bulk libc flag.
* Functions load only the memory bases their member blocks use. Direct stores
  with the same base and a combined span of at most 4096 bytes can share
  dirty-page marks within a block. The last store marks both ends before
  any barrier, helper or possible exit. Single stores retain a page-crossing
  test for widths above one byte. See [REGION_ABI.md](REGION_ABI.md).
* `fast_fp`: FP add/sub/mul/div/sqrt lower to native Wasm arithmetic without
  cumulative FPSCR flags; NaN payloads and NEON denormal flushing may differ.
  NEON float-to-integer VCVT with truncation and zero fractional bits uses
  saturating Wasm conversions with exact integer results and no new flags.
  Reciprocal estimates and fused steps retain exact results and flags.
  `VITA3K_AOT_EXACT_FP=1` restores the exact lowering.

## Tests

`vita3k_jit_aot_module_test_node` runs one Thumb program on the interpreter,
on lazy regions (whole and in slices) and on a built AOT module (whole and in
slices down to one instruction) and requires identical state, memory and
instruction counts.
