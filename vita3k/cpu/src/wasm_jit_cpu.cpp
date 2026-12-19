// Opt-in M14 proof: Dynarmic frontend/IR -> generated Wasm regions.
// No interpreter fallback. The display application's default backend is unchanged.
#include <cpu/common.h>
#include <cpu/impl/wasm_jit_cpu.h>

#include <cpu/inline_mutex.h>
#include <mem/functions.h>
#include <cpu/state.h>
#include "wasmjit/frontend.h"
#include "wasmjit/emit_wasm.h"
#include "wasmjit/fp64.h"
#include <dynarmic/frontend/A32/a32_location_descriptor.h>
#include <dynarmic/ir/basic_block.h>
#include <dynarmic/ir/opcodes.h>
#include <emscripten.h>
#include <emscripten/emscripten.h>
#include <emscripten/heap.h>
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
#include <pthread.h>
#endif

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <fmt/format.h>
#include <set>
#include <unordered_map>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "mem/functions.h"
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
constexpr uint32_t aot_memory_flag = vita3k::wasmjit::kAotFlagSharedMemory;
template <typename T> using SharedCounter = std::atomic<T>;
#else
constexpr uint32_t aot_memory_flag = 0;
template <typename T> using SharedCounter = T;
#endif
// Address width of the linear memory an AOT image imports (32 or 64).
constexpr uint32_t aot_memory_bits = vita3k::wasmjit::memory_address_type == vita3k::wasmjit::MemoryAddressType::I64 ? 64 : 32;
using JitState = vita3k::wasmjit::JitState;
using MemoryFunction = uint32_t (*)(JitState *, uint32_t, uint32_t) noexcept;

// --- M14c region formation -----------------------------------------------
// A region batches many guest blocks into ONE WebAssembly module with an
// in-module dispatch loop (REGION_ABI.md). Formation is a DFS over
// translate_block following terminal LinkBlock/LinkBlockFast targets; each
// successor is translated with the descriptor carried by the terminal edge,
// so chained in-region blocks assume the architecturally correct PSR/FPSCR
// by construction. The host cache is keyed by full location descriptor.
//
// Formation guarantees (relied on by the emitted dispatch loop):
//  - at most ONE block per guest PC per region (same PC with different PSR is
//    not a member; dispatch Misses and the host forms another region);
//  - blocks sorted by entry PC in the Region;
//  - per-block tick cost = CycleCount + ConditionFailedCycleCount (one tick
//    per guest instruction including condition-failed slots; conservative for
//    the budget check since conditions may pass).
constexpr uint32_t PSR_DISPATCH_MASK = Dynarmic::A32::LocationDescriptor::CPSR_MODE_MASK;
constexpr size_t REGION_MAX_BLOCKS = 512;
constexpr uint64_t REGION_MAX_TICKS = 32768;
constexpr uint32_t REGION_BLOCK_INSTR_LIMIT = 64;
constexpr size_t REGION_MAX_CODE_BYTES = REGION_BLOCK_INSTR_LIMIT * 4;
// Live-region budget for the (single-populated-cache) region cache. Every
// eviction bumps the global dispatch-map epoch, so an undersized limit makes
// a code-streaming title stale the whole map continuously and fall back to
// host round-trips instead of Wasm-side chaining. A stream of ~17k distinct
// regions through a 128-entry LRU showed emit+install at ~18% of wall time
// and a ~57x gap versus the hot-loop bench.
//
// MEASURED, do not raise this on its own. Interleaved A/B (n=3 each, one
// binary, 180s runs, ABBAAB so machine drift cancels): raising the limit to
// 4096 cuts the cost it targets hard - capacity_evictions 7869 -> 1636 (-79%),
// regions formed 8893 -> 5732 (-36%), emit 14770 -> 9181ms (-38%), run_js
// 74787 -> 44704ms (-40%) - but revalidation is O(live regions) per host
// entry, so it grew 26785 -> 69900ms (+161%) and the net accounted total got
// WORSE (115776 -> 123843ms). End to end the guest simply got less done:
// frames 33 -> 20 and reported 6.1 -> 3.7 MIPS, at an unchanged 5.5
// draws/frame, i.e. it was starved rather than finished sooner.
// The 4096 numbers are kept here because they are the prize: execution plus
// compilation is only ~54s instead of ~90s. Realizing it needs revalidation
// to cost O(regions whose code actually changed) instead of O(cache), after
// which this limit should be re-measured. Until then 1024 ships.
// Runtime-tunable so one binary can A/B it (see region_cache_limit()); the
// value is printed in the profile as cache_limit.
constexpr size_t REGION_CACHE_LIMIT = 1024;
constexpr uint32_t REGION_CALL_TICKS = 131072; // Bound latency of host stop checks.

// Region-cache size knob. Read once per process from the Module property
// VITA3K_WASMJIT_REGION_CACHE, else process.env, else REGION_CACHE_LIMIT.
// Values below 64 are clamped: a tiny cache thrashes the dispatch map and the
// value exists to A/B cache SIZE, not to re-test pathological limits.
EM_JS(int, vita3k_jit_region_cache_option, (), {
    const read = (name) => {
        if (typeof Module !== 'undefined' && Module[name] !== undefined)
            return String(Module[name]);
        return (typeof process !== 'undefined' && process.env) ? process.env[name] : undefined;
    };
    const raw = read('VITA3K_WASMJIT_REGION_CACHE');
    if (raw === undefined)
        return 0;
    const value = parseInt(String(raw), 10);
    return Number.isFinite(value) ? value : 0;
});
size_t region_cache_limit() noexcept {
    static const size_t limit = []() {
        const int requested = vita3k_jit_region_cache_option();
        if (requested <= 0)
            return REGION_CACHE_LIMIT;
        return std::max<size_t>(64, static_cast<size_t>(requested));
    }();
    return limit;
}

// Opt-out for matched A/B runs. C getenv does not read browser module
// properties (nor Node process.env), so use the same channel as JIT options.
EM_JS(int, vita3k_jit_inline_mutex_option, (), {
    const v = Module['VITA3K_JIT_INLINE_MUTEX'] ??
        (typeof process !== 'undefined' ? process.env?.VITA3K_JIT_INLINE_MUTEX : undefined);
    return String(v) === '0' ? 0 : 1;
});
bool inline_mutex_enabled() noexcept {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    // The main Worker forwards options to libc before creating guest CPUs.
    // Pthread Workers have separate JS Module objects.
    const auto *value = std::getenv("VITA3K_JIT_INLINE_MUTEX");
    return !value || std::strcmp(value, "0") != 0;
#else
    static const bool enabled = vita3k_jit_inline_mutex_option() != 0;
    return enabled;
#endif
}
// Only ARM little-endian stubs can match. Include return/NID in cache
// validation below so patching only the literal cannot retain an intrinsic.
uint32_t hot_stub_nid(const MemState &mem, uint32_t pc, uint32_t cpsr) noexcept {
    if ((cpsr & (0x20u | 0x200u)) || (pc & 3u))
        return 0;
    uint32_t words[3] = {};
    if (!mem_fetch(mem, pc, words, sizeof(words)))
        return 0;
    if (words[0] != 0xEF000000u || words[1] != 0xE1A0F00Eu)
        return 0;
    if (words[2] == vita3k::wasmjit::kGetTlsAddrNid)
        return words[2];
#ifndef __EMSCRIPTEN_SHARED_MEMORY__
    if (!inline_mutex_enabled())
        return 0;
#endif
    return vita3k::wasmjit::is_inline_mutex_nid(words[2]) ? words[2] : 0;
}

uint32_t counter_delta(uint32_t before, uint32_t after) noexcept {
    return after - before; // A call cannot execute a full 2^32 ticks.
}

struct RegionBlock {
    Address pc = 0;
    uint32_t psr_mask = 0, psr_value = 0; // dispatch validation bits
    uint32_t ticks = 0;                    // conservative tick cost
    uint32_t hot_nid = 0;                  // inline mutex fast path (0 = none)
    std::vector<uint8_t> original;         // decoded bytes; hot stubs also track return/NID
    std::vector<vita3k::wasmjit::StoreContinuation> store_continuations;
};
struct RegionPage {
    struct Span {
        size_t block_index, block_offset;
        uint32_t page_offset, size;
    };
    uint32_t page = 0;
    uint32_t begin = 4096, end = 0;
    // g_code_page_versions[page] as of the last successful validation of this
    // page. Equal means nothing wrote the page since, so the bytes cannot
    // differ and the mem_fetch + memcmp below is skipped entirely.
    uint32_t version = 0;
    std::vector<Span> spans;
};
struct Region {
    std::vector<RegionBlock> blocks; // sorted by pc
    uint64_t total_ticks = 0;
    Address page_begin = 0, page_end = 0; // Half-open page-index bounds.
    std::vector<uint32_t> code_pages;     // Only pages actually containing code.
    std::vector<RegionPage> validation_pages; // Built once, reused on every entry.
};

// Wide reference counts: multiple CPUs and cached entries can share pages.
std::array<SharedCounter<uint32_t>, 1 << 20> g_code_pages{};
using MutexFunction = uint32_t (*)(JitState *, uint32_t, uint32_t, uint32_t) noexcept;
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
// RegionState keeps live registers, flags and ticks in Wasm locals. This
// helper only observes its arguments and non-architectural JIT fields.
uint32_t mt_lwmutex_fast(JitState *state, uint32_t address, uint32_t request, uint32_t unlock) noexcept {
    using namespace vita3k::wasmjit;
    static_assert(vita3k::memory::direct_memory64 && std::atomic<uint64_t>::is_always_lock_free);
    const auto decline = [&]() noexcept {
        ++state->mutex_fast_fallback;
        return 0u;
    };
    auto *table = reinterpret_cast<MtLwMutexTable *>(state->mutex_table);
    const auto tid = state->guest_thread_id;
    constexpr uint32_t uid_offset = 16, page_size = MemState::guest_page_size;
    if (!table || !tid || tid > kMtOwnerMask || !request || request > UINT16_MAX
        || !address || (address & 3) || address % page_size > page_size - uid_offset - sizeof(uint32_t))
        return decline();
    const auto *mem = reinterpret_cast<const MemState *>(state->memory_cookie);
    const auto page = address / page_size;
    if (!mem || !mem->direct_host_memory || !mem->page_permissions
        || !(__atomic_load_n(reinterpret_cast<const uint8_t *>(&mem->page_permissions[page]), __ATOMIC_RELAXED)
            & static_cast<uint8_t>(MemPerm::ReadOnly))
        || g_code_pages[page].load(std::memory_order_relaxed))
        return decline();
    const auto *uid = reinterpret_cast<const uint32_t *>(vita3k::memory::direct_pointer(address + uid_offset));
    const auto guest_uid = __atomic_load_n(uid, __ATOMIC_RELAXED);
    if (!guest_uid || !table->entries[mt_lwmutex_index(address)].try_change(address, guest_uid, tid, request, unlock))
        return decline();
    state->exclusive_size = 0;
    ++(unlock ? state->mutex_fast_release : state->mutex_fast_take);
    return 1;
}
#else
constexpr MutexFunction mt_lwmutex_fast = nullptr;
#endif

// Per-page write generation, and a global generation that changes whenever any
// page a cached region could cover is written through a TRACKED path. These
// exist only to make the region-cache sweep affordable:
//
//   - guest stores to a cached code page take the checked path, set smc_dirty,
//     and the host answers with clear_regions_for_page(), which DROPS the
//     affected regions rather than revalidating them;
//   - invalidate_jit_cache() is the sanctioned host-side "this code changed"
//     notification and bumps the covered pages here.
//
// So in steady state no tracked path writes compiled code, the global
// generation does not move, and the sweep is skipped with a single integer
// compare per host entry instead of re-fetching and re-comparing every
// validation page of every cached region (that sweep measured 25-30s of a
// 180s retail run at a 1024-entry cache and ~70s at 4096, while never finding
// a single stale region: entry_evicted was 0 in every measured run).
//
// KNOWN LIMIT, unchanged by this: a host write through a raw pointer into a
// compiled code page bypasses both tracked paths, because HLE resolves guest
// pointers with Ptr<T>::get() -> mem_guest_to_host() and then memcpy's, which
// is indistinguishable from a read at that layer. Audit behind this change:
// across the 39 HLE sources the web build compiles there is no direct
// guest-memory mutation except memcpy through Ptr::get() in 13 places, all
// targeting thread/mutex info, GXM program/uniform data or file buffers - not
// loaded code - and module loading completes before any region exists.
std::array<SharedCounter<uint32_t>, 1 << 20> g_code_page_versions{};
std::atomic<uint32_t> g_code_write_epoch{1};

// AOT seeding: full location keys (Dynarmic UniqueHash) of every block the
// lazy JIT translated, recorded only when VITA3K_AOT_SEEDS_OUT is set.
bool aot_seed_recording() noexcept {
    static const bool enabled = std::getenv("VITA3K_AOT_SEEDS_OUT") != nullptr;
    return enabled;
}
std::unordered_set<uint64_t> g_aot_seed_keys;
std::mutex g_aot_seed_mutex;

// Record that pages [first_page, last_page] may have changed through a tracked
// path. Only pages that actually carry compiled code bump a generation, so
// data writes (the overwhelming majority of host traffic) cost one counter test
// and leave the sweep skipped.
void note_code_page_write(uint32_t first_page, uint32_t last_page) noexcept {
    // Callers compute the range from Address arithmetic, so a wrapped or
    // inverted range is possible; clamp to the array and reject it rather than
    // walking ~4e9 entries.
    constexpr uint32_t kMaxPage = (1u << 20) - 1;
    if (last_page < first_page || first_page > kMaxPage)
        return;
    if (last_page > kMaxPage)
        last_page = kMaxPage;
    bool any = false;
    for (uint32_t page = first_page; page <= last_page; ++page) {
        if (!g_code_pages[page])
            continue;
        ++g_code_page_versions[page];
        any = true;
    }
    if (any)
        g_code_write_epoch.fetch_add(1, std::memory_order_release);
}

void note_code_range_write(Address address, size_t size) noexcept {
    if (!size)
        return;
    const uint64_t end = (uint64_t(address) + size + 4095) >> 12;
    const uint32_t first = address >> 12;
    if (!first || end > (1u << 20))
        return;
    note_code_page_write(first, static_cast<uint32_t>(end - 1));
}

// Install the mem_write observer at library load, before any CPU exists, so
// every later code write through the memory funnel bumps the generations.
// Without this the conformance/backend suite is wrong in a way that looks like
// a JIT bug: it writes its own probe code with mem_write, and a region left
// over from an earlier test in the same process would be trusted as fresh, so
// the probe would execute stale bytes.
//
// Isolation switch: LIMBO's versioning build showed a reproducible +44% run_js
// and +66% emit_ms regression versus the pre-versioning baseline even though
// the revalidation saving was real. The observer (which fires on EVERY
// mem_write and mem_set_permissions, then walks the page range) is the prime
// suspect, so this toggle lets an A/B isolate it: explicitly '0' keeps the
// observer installed (indirect call remains) but makes its body a no-op,
// removing the page walk and the epoch/page-version bumps.
// DEFAULT IS ON and it is load-bearing for correctness, not just optimization:
// wasmjit_inline_mutex_tests.inc:202 patches a code page via mem_write and
// line 207 requires jit.invalidated_blocks() to increase, which only happens
// if the observer bumps the code write epoch. Turning it off breaks that test
// (and the production code-page-write invalidation guarantee), so OFF is a
// diagnostic state only, never a shipping default.
EM_JS(int, vita3k_jit_write_observer_option, (), {
    const v = Module['VITA3K_WASMJIT_WRITE_OBSERVER'] ??
        (typeof process !== 'undefined' ? process.env?.VITA3K_WASMJIT_WRITE_OBSERVER : undefined);
    return String(v) === '0' ? 0 : 1;
});
bool write_observer_enabled() noexcept {
    static const bool enabled = vita3k_jit_write_observer_option() != 0;
    return enabled;
}
namespace {
struct InstallMemWriteObserver {
    InstallMemWriteObserver() noexcept {
        ::g_mem_write_observer = [](Address addr, size_t size) {
            if (write_observer_enabled())
                note_code_range_write(addr, size);
        };
    }
} install_mem_write_observer;
} // namespace

void collect_code_pages(Region &region) {
    region.code_pages.clear();
    region.validation_pages.clear();
    // Overlapping blocks can cross a page and then start on the preceding
    // page again. Group by page explicitly; sorted block PCs alone do not
    // guarantee that their page fragments arrive in sorted order.
    std::map<uint32_t, RegionPage> pages;
    for (size_t i = 0; i < region.blocks.size(); ++i) {
        const auto &block = region.blocks[i];
        size_t offset = 0;
        while (offset < block.original.size()) {
            const uint64_t address = uint64_t(block.pc) + offset;
            const uint32_t page_number = static_cast<uint32_t>(address >> 12);
            const uint32_t page_offset = static_cast<uint32_t>(address & 0xfff);
            const uint32_t count = static_cast<uint32_t>(std::min(
                block.original.size() - offset, size_t(4096 - page_offset)));
            auto &page = pages[page_number];
            page.page = page_number;
            page.begin = std::min(page.begin, page_offset);
            page.end = std::max(page.end, page_offset + count);
            page.spans.push_back({i, offset, page_offset, count});
            offset += count;
        }
    }
    region.code_pages.reserve(pages.size());
    region.validation_pages.reserve(pages.size());
    for (auto &[number, page] : pages) {
        // Snapshot the current generation so the first validation of this
        // region can skip any page that has not been written since formation.
        page.version = g_code_page_versions[number];
        region.code_pages.push_back(number);
        region.validation_pages.push_back(std::move(page));
    }
    region.page_begin = region.code_pages.empty() ? 0 : region.code_pages.front();
    region.page_end = region.code_pages.empty() ? 0 : region.code_pages.back() + 1;
}

// Static successor targets of a terminal tree. ReturnToDispatch, PopRSBHint
// and FastDispatchHint have no static target and are reached via dispatch at
// runtime; Interpret/Invalid mean the emitter rejects the block entirely.
void collect_targets(const Dynarmic::IR::Term::Terminal &terminal,
    std::vector<Dynarmic::A32::LocationDescriptor> &out) {
    using namespace Dynarmic::IR::Term;
    struct Visitor {
        std::vector<Dynarmic::A32::LocationDescriptor> *out;
        void operator()(const Invalid &) const {}
        void operator()(const Interpret &) const {}
        void operator()(const ReturnToDispatch &) const {}
        void operator()(const PopRSBHint &) const {}
        void operator()(const FastDispatchHint &) const {}
        void operator()(const LinkBlock &t) const { out->push_back(Dynarmic::A32::LocationDescriptor{t.next}); }
        void operator()(const LinkBlockFast &t) const { out->push_back(Dynarmic::A32::LocationDescriptor{t.next}); }
        void operator()(const boost::recursive_wrapper<If> &t) const {
            collect_targets(t.get().then_, *out);
            collect_targets(t.get().else_, *out);
        }
        void operator()(const boost::recursive_wrapper<CheckBit> &t) const {
            collect_targets(t.get().then_, *out);
            collect_targets(t.get().else_, *out);
        }
        void operator()(const boost::recursive_wrapper<CheckHalt> &t) const {
            collect_targets(t.get().else_, *out);
        }
    } visitor{&out};
    boost::apply_visitor(visitor, terminal);
}

// DFS region formation from an entry location. Returns false when the ENTRY
// block cannot be translated/fetched (caller rejects); interior successors
// that fail fetch are skipped and handled by a runtime Miss, so a single
// unmapped branch target cannot poison the region. `ir_out` receives the
// translated blocks PERMUTED INTO THE SAME SORTED ORDER as region.blocks
// (emit_region validates meta against each block's own location).
bool form_region(MemState &mem, uint32_t entry_pc, uint32_t entry_cpsr,
    uint32_t entry_fpscr, Region &region, std::vector<Dynarmic::IR::Block> &ir_out,
    size_t max_store_continuations = vita3k::wasmjit::kDefaultMaxStoreContinuations) {
    using Dynarmic::A32::LocationDescriptor;
    region = Region{};
    ir_out.clear();
    std::vector<LocationDescriptor> stack;
    std::vector<Dynarmic::IR::Block> ir_blocks;
    std::unordered_set<uint32_t> member_pcs;
    member_pcs.reserve(REGION_MAX_BLOCKS * 2);
    stack.emplace_back(entry_pc, Dynarmic::A32::PSR{entry_cpsr},
        Dynarmic::A32::FPSCR{entry_fpscr});
    while (!stack.empty() && region.blocks.size() < REGION_MAX_BLOCKS
        && region.total_ticks < REGION_MAX_TICKS) {
        const auto location = stack.back();
        stack.pop_back();
        const uint32_t pc = location.PC();
        if (!member_pcs.insert(pc).second)
            continue;
        std::optional<Dynarmic::IR::Block> ir;
        RegionBlock block;
        const auto candidate = [&](uint32_t limit, bool continue_stores) {
            block.store_continuations.clear();
            try {
                auto translated = vita3k::wasmjit::translate_block(mem, pc,
                    location.CPSR().Value(), limit, location.FPSCR().Value(),
                    continue_stores ? &block.store_continuations : nullptr,
                    max_store_continuations);
                const uint64_t end = LocationDescriptor(translated.EndLocation()).PC();
                if (end <= pc || end - pc > REGION_MAX_CODE_BYTES)
                    return false;
                const uint64_t ticks = translated.CycleCount()
                    + translated.ConditionFailedCycleCount();
                if (!ticks || ticks > REGION_MAX_TICKS)
                    return false;
                block.pc = pc;
                block.hot_nid = hot_stub_nid(mem, pc, location.CPSR().Value());
                block.psr_mask = PSR_DISPATCH_MASK;
                block.psr_value = location.CPSR().Value() & PSR_DISPATCH_MASK;
                block.ticks = static_cast<uint32_t>(ticks);
                // Validate only the member body here. Building a complete
                // one-block module for every candidate duplicates the most
                // expensive part of region formation and is discarded as
                // soon as the next candidate is examined.
                if (!vita3k::wasmjit::validate_region_block(translated, block.store_continuations))
                    return false;
                block.original.resize(block.hot_nid ? 12 : static_cast<size_t>(end - pc));
                if (!mem_fetch(mem, pc, block.original.data(), block.original.size()))
                    return false;
                ir.emplace(std::move(translated));
                return true;
            } catch (const std::exception &) {
                return false;
            }
        };
        // A supported first instruction must not be poisoned by later
        // unsupported IR or speculative fetches across an unmapped boundary.
        bool accepted = candidate(REGION_BLOCK_INSTR_LIMIT, true);
        // If continuing past a store exposed an unsupported suffix or fetch
        // fault, recover the original supported store-ending block before
        // falling back to a single instruction.
        if (!accepted && !block.store_continuations.empty())
            accepted = candidate(REGION_BLOCK_INSTR_LIMIT, false);
        if (!accepted && !candidate(1, false)) {
            if (region.blocks.empty())
                return false;
            continue; // This edge becomes a runtime Miss.
        }
        if (region.total_ticks + block.ticks > REGION_MAX_TICKS)
            continue;
        region.total_ticks += block.ticks;
        collect_targets(ir->GetTerminal(), stack);
        if (block.hot_nid) {
            // Successful intrinsics fall through to the real MOV PC,LR.
            // Include it now: the fast arm can chain without a cold host miss.
            stack.emplace_back(ir->EndLocation());
        }
        if (ir->GetCondition() != Dynarmic::IR::Cond::AL
            && ir->HasConditionFailedLocation())
            stack.emplace_back(ir->ConditionFailedLocation());
        region.blocks.push_back(std::move(block));
        ir_blocks.push_back(std::move(*ir));
    }
    std::vector<size_t> order(region.blocks.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return region.blocks[a].pc < region.blocks[b].pc;
    });
    Region sorted;
    sorted.total_ticks = region.total_ticks;
    std::vector<Dynarmic::IR::Block> sorted_ir;
    sorted_ir.reserve(order.size());
    for (const auto i : order) {
        sorted.blocks.push_back(std::move(region.blocks[i]));
        sorted_ir.push_back(std::move(ir_blocks[i]));
    }
    collect_code_pages(sorted);
    region = std::move(sorted);
    ir_out = std::move(sorted_ir);
    return !region.blocks.empty();
}
// --- end region formation -------------------------------------------------

void mark_code_pages(const Region &region, int delta) {
    for (const uint32_t page : region.code_pages) {
        if (delta > 0)
            ++g_code_pages[page];
        else
            --g_code_pages[page];
    }
}

// Region-entry validation (replaces per-block unchanged()): revalidate the
// guest bytes of EVERY member block once per region entry, but only for pages
// whose write generation moved since the last successful check. Between
// entries, cached code pages are marked in g_code_pages, letting
// checked_memory_write flag smc_dirty for an immediate Smc exit instead of
// waiting for this check; a page whose version is unchanged here provably
// cannot differ, so it is skipped without touching memory.
// On success the observed versions are adopted, so a page that was rewritten
// with identical bytes is not re-read on every later entry.
// `force` ignores the generations and compares every page. It exists for the
// backend suite, whose byte-compare test corrupts the stored reference buffer
// directly (not through a guest write, so no generation moves) and for pages
// whose executability changed without a content write; both are cases the
// version filter would otherwise (correctly, in the real system) skip.
bool region_unchanged(Region &region, MemState &mem, bool force = false) {
    // No per-entry allocations, page grouping or binary searches. Only the
    // fetched range is read, so the scratch page needs no zero-initialization.
    std::array<uint8_t, 4096> bytes;
    for (auto &page : region.validation_pages) {
        const uint32_t version = g_code_page_versions[page.page];
        if (!force && page.version == version)
            continue;
        if (!mem_fetch(mem, page.page * 4096 + page.begin,
                bytes.data(), page.end - page.begin))
            return false;
        for (const auto &span : page.spans) {
            const auto &original = region.blocks[span.block_index].original;
            if (!std::equal(original.begin() + span.block_offset,
                    original.begin() + span.block_offset + span.size,
                    bytes.begin() + (span.page_offset - page.begin)))
                return false;
        }
        page.version = version;
    }
    return true;
}

uint32_t memory_fault(JitState &state, uint32_t address, bool write) noexcept {
    state.fault_address = address;
    state.fault_write = write;
    return static_cast<uint32_t>(vita3k::wasmjit::ExitReason::Fault);
}

// Profiling counters (worker is single-threaded; no atomics needed).
// g_mem_* are process-lifetime totals; the fast-path per-call scratch lives
// in JitState (REGION_ABI.md) and is accumulated here between calls.
SharedCounter<uint64_t> g_mem_reads = 0, g_mem_writes = 0;
SharedCounter<uint64_t> g_mem_fast_reads = 0, g_mem_fast_writes = 0;
// Slow-fallback reasons (high byte of the helper `bytes` argument).
SharedCounter<uint64_t> g_mem_slow_unmapped = 0, g_mem_slow_perms = 0, g_mem_slow_cross_page = 0,
    g_mem_slow_code_page = 0, g_mem_slow_other = 0;

void account_slow_reason(uint32_t bytes_arg) noexcept {
    switch (bytes_arg >> 8) {
    case 1: ++g_mem_slow_unmapped; break;
    case 2: ++g_mem_slow_perms; break;
    case 3: ++g_mem_slow_cross_page; break;
    case 4: ++g_mem_slow_code_page; break;
    case 5: ++g_mem_slow_other; break;
    default: break;
    }
}

void account_fast_counters(JitState &state) noexcept {
    if (state.mem_fast_reads) g_mem_fast_reads += state.mem_fast_reads;
    if (state.mem_fast_writes) g_mem_fast_writes += state.mem_fast_writes;
    state.mem_fast_reads = 0;
    state.mem_fast_writes = 0;
}

// M16 Wasm-side dispatch map (see emit_wasm.h): open-addressed
// location-hash -> table-slot cache in linear memory, read by generated
// dispatcher code. Entry layout: {key_lo, key_hi, slot, epoch}; epoch 0 =
// never written.
//
// One slice per core (MAX_CORE_COUNT cores exist; each guest thread owns one,
// recycled through CorenumAllocator). A slice only ever holds that core's own
// table slots, so switching cores no longer has to retire the outgoing core's
// compiled state, and a core can never chain into another core's code. Slices
// are allocated on first dispatch, so a run pays only for the cores it uses.
static uint32_t *dispatch_map_slices[MAX_CORE_COUNT] = {};
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
// A live guest thread exclusively owns its core number. Its map contains
// slots in its own Worker's table, and eviction must only stale that map.
static std::array<uint32_t, MAX_CORE_COUNT> dispatch_epochs = [] {
    std::array<uint32_t, MAX_CORE_COUNT> epochs;
    epochs.fill(1);
    return epochs;
}();
static std::array<uint64_t, MAX_CORE_COUNT> dispatch_versions{};
#else
static uint32_t dispatch_epoch = 1;
static uint64_t dispatch_global_version = 0;
#endif
static uint64_t dispatch_version(std::size_t core) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    return dispatch_versions[core];
#else
    return dispatch_global_version;
#endif
}
// Process-global eviction generation. Every dispatch_bump_epoch() (all region-
// eviction paths funnel through it) advances this, so each CPU can tell whether
// any map invalidation happened since its last pump entry without paying a
// per-entry epoch bump (which would stale its own just-inserted entries).
static uint32_t *dispatch_map_slice(std::size_t core) noexcept {
    if (core >= MAX_CORE_COUNT)
        return nullptr;
    uint32_t *&slice = dispatch_map_slices[core];
    if (!slice)
        slice = static_cast<uint32_t *>(
            std::calloc(vita3k::wasmjit::kDispatchMapEntries * 4, sizeof(uint32_t)));
    return slice;
}
static uintptr_t dispatch_map_base(std::size_t core) noexcept {
    return reinterpret_cast<uintptr_t>(dispatch_map_slice(core));
}
static uintptr_t dispatch_epoch_addr(std::size_t core = 0) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    return reinterpret_cast<uintptr_t>(&dispatch_epochs[core]);
#else
    return reinterpret_cast<uintptr_t>(&dispatch_epoch);
#endif
}
// Every region-cache removal path must bump the epoch (stale entries can
// never match afterwards); table slots are nulled on release as backup.
static void dispatch_bump_epoch(std::size_t core = 0) noexcept {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    auto &dispatch_epoch = dispatch_epochs[core];
    auto &dispatch_global_version = dispatch_versions[core];
#endif
    ++dispatch_global_version;
    ++dispatch_epoch;
    if (dispatch_epoch == 0) { // Never use the never-written marker.
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        if (auto *slice = dispatch_map_slices[core])
            std::memset(slice, 0, vita3k::wasmjit::kDispatchMapEntries * 4 * sizeof(uint32_t));
#else
        for (uint32_t *slice : dispatch_map_slices)
            if (slice)
                std::memset(slice, 0, vita3k::wasmjit::kDispatchMapEntries * 4 * sizeof(uint32_t));
#endif
        dispatch_epoch = 1;
    }
}
// Insert or refresh; bit-identical probing to the dispatcher emitter.
// Returns false only if no reusable slot exists within the probe limit
// (impossible at REGION_CACHE_LIMIT << map size; fails loudly if hit).
static bool dispatch_map_insert(std::size_t core, uint64_t key, uint32_t slot) noexcept {
    using namespace vita3k::wasmjit;
    uint32_t *base = dispatch_map_slice(core);
    if (!base)
        return false;
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    const auto dispatch_epoch = dispatch_epochs[core];
#endif
    const uint32_t lo = static_cast<uint32_t>(key);
    const uint32_t hi = static_cast<uint32_t>(key >> 32);
    uint32_t idx = dispatch_map_index(lo, hi);
    for (uint32_t i = 0; i < kDispatchMaxProbe; ++i) {
        uint32_t *e = &base[(idx & kDispatchMapMask) * 4];
        if (e[3] == dispatch_epoch && e[0] == lo && e[1] == hi) {
            e[2] = slot; // refresh existing mapping
            return true;
        }
        idx++;
    }
    idx = dispatch_map_index(lo, hi);
    for (uint32_t i = 0; i < kDispatchMaxProbe; ++i) {
        uint32_t *e = &base[(idx & kDispatchMapMask) * 4];
        if (e[3] != dispatch_epoch) { // empty or stale: overwrite
            e[0] = lo;
            e[1] = hi;
            e[2] = slot;
            e[3] = dispatch_epoch;
            return true;
        }
        idx++;
    }
    return false;
}

bool valid_memory_size(uint32_t bytes) noexcept {
    return bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8 || bytes == 16;
}

EMSCRIPTEN_KEEPALIVE uint32_t checked_memory_read(JitState *state, uint32_t address, uint32_t bytes) noexcept {
    // RegionState non-observer ABI: do not inspect/mutate CPSR, GPRs, PC or
    // accounting here, or call HLE/debug/context callbacks. Those fields may
    // be local until the region epilogue. Same rule applies to write below.
    ++g_mem_reads;
    account_slow_reason(bytes);
    const bool exclusive = (bytes & vita3k::wasmjit::kExclusiveAccessFlag) != 0;
    bytes &= 0xffu; // Fast-path fallback reason rides in the high byte.
    if (!valid_memory_size(bytes) || !state->memory_cookie)
        return memory_fault(*state, address, false);
    const auto *mem = reinterpret_cast<const MemState *>(static_cast<uintptr_t>(state->memory_cookie));
    if (exclusive) {
        uint64_t value = 0;
        if (!mem_read_exclusive(*mem, address, bytes, value))
            return memory_fault(*state, address, false);
        state->memory_value[0] = static_cast<uint32_t>(value);
        state->memory_value[1] = static_cast<uint32_t>(value >> 32);
        return 0;
    }
    std::array<uint8_t, 16> value{};
    if (!mem_read(*mem, address, value.data(), bytes))
        return memory_fault(*state, address, false);
    // Explicit little-endian lanes, zero-extending narrow reads. Publish only
    // after the entire checked access succeeds, including cross-page accesses.
    std::fill_n(state->memory_value, 4, 0);
    for (uint32_t i = 0; i < bytes; ++i)
        state->memory_value[i / 4] |= uint32_t(value[i]) << ((i % 4) * 8);
    return 0;
}

EMSCRIPTEN_KEEPALIVE uint32_t checked_memory_write(JitState *state, uint32_t address, uint32_t bytes) noexcept {
    ++g_mem_writes;
    account_slow_reason(bytes);
    const bool exclusive = (bytes & vita3k::wasmjit::kExclusiveAccessFlag) != 0;
    bytes &= 0xffu; // Fast-path fallback reason rides in the high byte.
    if (!valid_memory_size(bytes) || !state->memory_cookie)
        return memory_fault(*state, address, true);
    auto *mem = reinterpret_cast<MemState *>(static_cast<uintptr_t>(state->memory_cookie));
    if (exclusive) {
        // STREX with real concurrency: one atomic compare-and-swap against the
        // value LDREX observed (emit_wasm.cpp, exclusive_write).
        const uint64_t expected = state->exclusive_value | (uint64_t(state->exclusive_value_hi) << 32);
        const uint64_t desired = state->memory_value[0] | (uint64_t(state->memory_value[1]) << 32);
        bool swapped = false;
        if (bytes > 8 || !mem_compare_exchange(*mem, address, bytes, expected, desired, swapped))
            return memory_fault(*state, address, true);
        state->memory_value[2] = swapped ? 0 : 1;
        if (!swapped)
            return 0;
    } else {
        std::array<uint8_t, 16> value{};
        for (uint32_t i = 0; i < bytes; ++i)
            value[i] = static_cast<uint8_t>(state->memory_value[i / 4] >> ((i % 4) * 8));
        if (!mem_write(*mem, address, value.data(), bytes))
            return memory_fault(*state, address, true);
    }
    // Only successful writes dirty code. Widen before computing the range.
    const uint64_t end = uint64_t(address) + bytes;
    for (uint64_t page = address >> 12; page < (end + 4095) / 4096; ++page) {
        if (g_code_pages[page]) {
            if (!state->smc_dirty)
                state->smc_page = static_cast<uint32_t>(page);
            else if (state->smc_page != page)
                state->smc_page = std::numeric_limits<uint32_t>::max();
            state->smc_dirty = 1;
            // Tracked write: bump the page generation too, so any OTHER
            // cached region covering this page is revalidated on the next
            // host entry even if this thread's region is dropped instead.
            note_code_page_write(static_cast<uint32_t>(page), static_cast<uint32_t>(page));
        }
    }
    return 0;
}
// Helpers use only memory_value and fp_arguments for scratch. Returning
// flags keeps promoted architectural state private to generated code.
uint32_t fp64_helper(JitState *state, uint32_t operation, uint32_t fpscr) noexcept {
    if (operation & vita3k::wasmjit::vector_estimate_marker)
        return vita3k::wasmjit::fp_vector_estimate(operation ^ vita3k::wasmjit::vector_estimate_marker,
            state->memory_value, state->fp_arguments);
    if (operation & vita3k::wasmjit::extended_fp_marker) {
        const auto operand = [&](unsigned i) { return uint64_t(state->fp_arguments[i * 2]) | (uint64_t(state->fp_arguments[i * 2 + 1]) << 32); };
        const auto result = vita3k::wasmjit::fp_extended_arithmetic(operation, operand(0), operand(1), operand(2), fpscr);
        state->fp_arguments[0] = uint32_t(result.bits);
        state->fp_arguments[1] = uint32_t(result.bits >> 32);
        return result.flags;
    }
    const auto a = uint64_t(state->memory_value[0]) | (uint64_t(state->memory_value[1]) << 32);
    const auto b = uint64_t(state->memory_value[2]) | (uint64_t(state->memory_value[3]) << 32);
    const auto result = vita3k::wasmjit::fp64_arithmetic(operation, a, b, fpscr);
    state->memory_value[0] = uint32_t(result.bits);
    state->memory_value[1] = uint32_t(result.bits >> 32);
    return result.flags;
}

uint32_t aot_hash(const uint8_t *data, size_t size) noexcept {
    uint32_t hash = 0x811c9dc5;
    for (size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 0x01000193;
    }
    return hash;
}

// Process-wide loaded AOT module. The lookup table is host memory the module
// reads through its env.aot_lut global; the host uses it to choose AOT entry.
using AotEntry = uint32_t (*)(JitState *, uint32_t);
struct AotRuntime {
    std::vector<uint8_t> metadata;
    std::vector<vita3k::wasmjit::AotRange> ranges;
    std::vector<size_t> order;
    std::vector<uint64_t> offsets; // lookup-table word offset per range
    std::vector<uint32_t> lut;
    std::vector<std::pair<uint32_t, uint32_t>> spans; // per slot [begin, end)
    uint32_t slot(uint32_t pc) const noexcept {
        for (size_t k : order) {
            const uint32_t offset = pc - ranges[k].base;
            if (offset < ranges[k].size)
                return __atomic_load_n(&lut[offsets[k] + offset / 2], __ATOMIC_ACQUIRE);
        }
        return 0;
    }
    // Pages whose AOT functions were all retired (module unloaded, code
    // rewritten): they no longer hold live AOT code and no longer mark
    // g_code_pages on its behalf, so data later placed there stores freely.
    std::vector<uint8_t> retired_pages;
    bool covers_page(uint32_t page) const noexcept {
        if (!retired_pages.empty() && __atomic_load_n(&retired_pages[page], __ATOMIC_ACQUIRE))
            return false;
        for (const auto &range : ranges)
            if (page >= (range.base >> 12) && page <= ((range.base + range.size - 1) >> 12))
                return true;
        return false;
    }
    void retire_page(uint32_t page) noexcept {
        if (!covers_page(page))
            return;
        __atomic_store_n(&retired_pages[page], uint8_t(1), __ATOMIC_RELEASE);
        --g_code_pages[page];
    }
} g_aot;
std::atomic<bool> g_aot_loaded{false}, g_aot_disabled{false};
SharedCounter<uint64_t> g_aot_invalidated{0}, g_aot_retired_pages{0};
std::mutex g_aot_retire_mutex;
// A function-table slot belongs to one runtime instance (one Worker).
thread_local AotEntry g_aot_entry = nullptr;

// VITA3K_AOT_DIFF=N (diagnostic): every Nth AOT call is also executed by the
// lazy JIT from the same state and memory, and the results are compared.
struct AotDiffStats {
    uint64_t calls = 0, samples = 0, compared = 0, count_mismatch = 0, mismatches = 0;
    uint64_t fpscr_flags_only = 0, nan_payload_only = 0, snapshot_bytes = 0;
    std::map<std::string, uint64_t> classes;
    std::map<int, uint64_t> per_thread; // compared samples by guest thread id
};
AotDiffStats g_aot_diff;
uint64_t aot_diff_every() {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    return 0;
#else
    static const uint64_t every = [] {
        const char *value = std::getenv("VITA3K_AOT_DIFF");
        return value ? std::strtoull(value, nullptr, 10) : 0ull;
    }();
    return every;
#endif
}
bool trace_aot_misses() {
    static const bool enabled = std::getenv("VITA3K_AOT_TRACE_MISSES") != nullptr;
    return enabled;
}
bool is_nan32(uint32_t bits) { return (bits & 0x7fffffffu) > 0x7f800000u; }
bool jit_timing() noexcept {
    static const bool enabled = std::getenv("VITA3K_JIT_TIMING") != nullptr;
    return enabled;
}
// VITA3K_AOT_DIFF_AFTER=<seconds>: start sampling that long after startup.
double aot_diff_after_ms() {
    static const double after = [] {
        const char *value = std::getenv("VITA3K_AOT_DIFF_AFTER");
        return (value ? std::strtod(value, nullptr) * 1000.0 : 0.0) + emscripten_get_now();
    }();
    return after;
}
// VITA3K_AOT_DIFF_THREAD=<guest thread id>: sample only that thread's calls.
int aot_diff_thread() {
    static const int thread = [] {
        const char *value = std::getenv("VITA3K_AOT_DIFF_THREAD");
        return value ? std::atoi(value) : 0;
    }();
    return thread;
}

// --- AOT: whole-program ahead-of-time regions (AOT.md) --------------------
// The builder forms one region-shaped function per guest function from a
// static root set, using the same translation and emission rules as the lazy
// path, and assembles all of them into ONE module. At run time the module's
// lookup table maps every member entry PC to its owning function.
// Control-flow summary of one translated block. The IR itself is NOT kept:
// every Dynarmic IR::Block eagerly allocates a 4096-instruction pool, so a
// whole-program cache of blocks exhausts the host heap. Emission re-translates
// members with the recorded parameters, which reproduces the same block.
struct AotTranslated {
    RegionBlock block;
    uint32_t limit = 0;          // translate_block instruction budget used
    bool continue_stores = false; // translated with store continuations
    bool calls = false;          // contains PushRSB
    std::vector<Dynarmic::A32::LocationDescriptor> targets; // terminal links
    std::vector<Dynarmic::A32::LocationDescriptor> returns; // PushRSB targets
    std::optional<Dynarmic::A32::LocationDescriptor> fallthrough; // hot stub return
    std::optional<Dynarmic::A32::LocationDescriptor> condition_failed;
    uint64_t location = 0;
    uint32_t end_pc = 0; // first byte after the block's guest code
};

bool exact_libc_required() {
    const auto *exact = std::getenv("VITA3K_AOT_EXACT_LIBC");
    return (exact && std::strcmp(exact, "1") == 0) || aot_diff_every() > 0;
}

class AotBuilder {
public:
    AotBuilder(MemState &mem, const WasmJitCPU::AotBuildSpec &spec, vita3k::wasmjit::RegionStateOptions options)
        : mem(mem), spec(spec), options(options), validate_options(options) {
        bulk_memory = options.unchecked_memory && !exact_libc_required();
        validate_options.aot = true; // accept exactly what emit_aot_function emits
    }

    bool build(std::vector<uint8_t> &out, std::string &report) {
        using Dynarmic::A32::LocationDescriptor;
        for (const auto &range : spec.code)
            ranges.push_back({range.base, range.size});
        std::sort(ranges.begin(), ranges.end(), [](const auto &a, const auto &b) { return a.base < b.base; });
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].base < ranges[i - 1].base + ranges[i - 1].size)
                return fail(report, "overlapping AOT code ranges");
        for (const uint64_t value : spec.function_roots)
            add_root(LocationDescriptor{Dynarmic::IR::LocationDescriptor{value}});
        drain();
        // Seeds (locations the lazy JIT actually executed) must be owned by
        // some function in their own mode; uncovered ones become roots.
        for (const uint64_t value : spec.extra_entries) {
            const LocationDescriptor location{Dynarmic::IR::LocationDescriptor{value}};
            if (!owned(location))
                add_root(location);
        }
        drain();
        // Functions no root, call, switch or seed reaches (only called
        // through pointers built at run time): sweep what is left.
        for (int pass = 0; pass < 8 && sweep(); ++pass)
            drain();
        return assemble(out, report);
    }

private:
    struct Function {
        uint64_t root = 0;
        std::vector<const AotTranslated *> members; // sorted by PC
        vita3k::wasmjit::AotTail tail;
        std::vector<uint8_t> body;
    };
    MemState &mem;
    const WasmJitCPU::AotBuildSpec &spec;
    vita3k::wasmjit::RegionStateOptions options, validate_options;
    std::vector<vita3k::wasmjit::AotRange> ranges;
    std::deque<Dynarmic::A32::LocationDescriptor> pending_roots, speculative_roots;
    enum class RootKind { Confirmed, Speculative };
    std::unordered_map<uint64_t, RootKind> roots;
    std::unordered_map<uint64_t, std::unique_ptr<AotTranslated>> translated;
    std::unordered_set<uint64_t> untranslatable;
    std::unordered_map<uint64_t, std::string> root_failures;
    std::string last_rejection;
    std::map<std::string, size_t> rejections; // untranslatable blocks by first rejection
    std::vector<Function> functions;
    // Member locations of successfully emitted functions (mode-exact).
    std::unordered_set<uint64_t> covered;
    size_t split_roots = 0, emit_rejects = 0, member_count = 0;
    size_t fused_stubs = 0, fused_tls = 0;
    bool bulk_memory;
    const bool trace = std::getenv("VITA3K_AOT_TRACE") != nullptr;
    // Diagnostic: VITA3K_AOT_LIMIT=N stops forming after N functions so a
    // profiled build finishes quickly; the module is then incomplete.
    size_t limit = [] {
        const char *value = std::getenv("VITA3K_AOT_LIMIT");
        return value ? static_cast<size_t>(std::strtoull(value, nullptr, 10)) : SIZE_MAX;
    }();

    static bool fail(std::string &report, const char *why) {
        report = why;
        return false;
    }
    bool in_code_span(uint32_t pc, uint32_t bytes, vita3k::wasmjit::AotRangeSpan *span = nullptr) const {
        const uint64_t end = uint64_t(pc) + bytes;
        uint64_t cursor = pc;
        for (uint32_t k = 0; k < ranges.size(); ++k) {
            const auto &range = ranges[k];
            if (range.base > cursor)
                break;
            const auto next = uint64_t(range.base) + range.size;
            if (next <= cursor)
                continue;
            if (span && cursor == pc)
                span->first = k;
            cursor = next;
            if (cursor >= end) {
                if (span)
                    span->last = k;
                return true;
            }
        }
        return false;
    }
    bool in_code(uint32_t pc) const {
        return in_code_span(pc, 1);
    }
    bool owned(const Dynarmic::A32::LocationDescriptor &location) const {
        return covered.contains(location.UniqueHash());
    }
    void add_root(const Dynarmic::A32::LocationDescriptor &location, RootKind kind = RootKind::Confirmed) {
        if (!in_code(location.PC()))
            return;
        auto [it, inserted] = roots.emplace(location.UniqueHash(), kind);
        if (inserted) {
            (kind == RootKind::Confirmed ? pending_roots : speculative_roots).push_back(location);
        } else if (kind == RootKind::Confirmed && it->second == RootKind::Speculative) {
            it->second = kind;
            pending_roots.push_back(location);
        }
    }

    // One translation attempt; the same parameters reproduce the same block.
    std::optional<Dynarmic::IR::Block> translate_ir(const Dynarmic::A32::LocationDescriptor &location,
        uint32_t limit, bool continue_stores, RegionBlock &block, bool validate = true) {
        using Dynarmic::A32::LocationDescriptor;
        const uint32_t pc = location.PC();
        block = RegionBlock{};
        try {
            // AOT bodies continue across stores without polls, so a block
            // ends only at control flow or the instruction limit.
            auto ir = vita3k::wasmjit::translate_block(mem, pc, location.CPSR().Value(), limit,
                location.FPSCR().Value(), continue_stores ? &block.store_continuations : nullptr,
                REGION_BLOCK_INSTR_LIMIT);
            const uint64_t end = LocationDescriptor(ir.EndLocation()).PC();
            if (end <= pc || end - pc > REGION_MAX_CODE_BYTES)
                return std::nullopt;
            if (!in_code_span(pc, static_cast<uint32_t>(end - pc)))
                return std::nullopt;
            const uint64_t ticks = ir.CycleCount() + ir.ConditionFailedCycleCount();
            if (!ticks || ticks > REGION_MAX_TICKS)
                return std::nullopt;
            if (validate && !vita3k::wasmjit::validate_region_block(ir, block.store_continuations, &last_rejection, validate_options))
                return std::nullopt;
            block.pc = pc;
            // load_aot verifies only the supplied code ranges, including
            // any return instruction and literal we specialize here.
            if (in_code_span(pc, 12))
                block.hot_nid = hot_stub_nid(mem, pc, location.CPSR().Value());
            block.psr_mask = PSR_DISPATCH_MASK;
            block.psr_value = location.CPSR().Value() & PSR_DISPATCH_MASK;
            block.ticks = static_cast<uint32_t>(ticks);
            return ir;
        } catch (const std::exception &) {
            return std::nullopt;
        }
    }

    // Same candidate ladder as form_region: a full store-continued block,
    // then the store-ending block, then a single instruction.
    const AotTranslated *translate(const Dynarmic::A32::LocationDescriptor &location) {
        const uint64_t key = location.UniqueHash();
        if (const auto found = translated.find(key); found != translated.end())
            return found->second.get();
        if (untranslatable.contains(key) || !in_code(location.PC()))
            return nullptr;
        auto result = std::make_unique<AotTranslated>();
        std::optional<Dynarmic::IR::Block> ir;
        last_rejection.clear();
        if (trace) { // a Dynarmic assertion aborts the build: name the block first
            std::array<uint8_t, 8> bytes{};
            mem_fetch(mem, location.PC(), bytes.data(), bytes.size());
            std::fprintf(stderr, "[aot] translate %08x%s bytes=%02x%02x %02x%02x %02x%02x %02x%02x\n", location.PC(),
                location.TFlag() ? "T" : "A", bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]);
        }
        for (const auto [limit, continue_stores] : {std::pair{REGION_BLOCK_INSTR_LIMIT, true},
                 std::pair{REGION_BLOCK_INSTR_LIMIT, false}, std::pair{1u, false}}) {
            ir = translate_ir(location, limit, continue_stores, result->block);
            if (ir) {
                result->limit = limit;
                result->continue_stores = continue_stores;
                break;
            }
        }
        if (!ir) {
            // The single-instruction attempt names the first unsupported op.
            ++rejections[last_rejection.empty() ? "fetch/translate" : last_rejection];
            if (trace) {
                std::array<uint8_t, 4> bytes{};
                mem_fetch(mem, location.PC(), bytes.data(), bytes.size());
                std::fprintf(stderr, "[aot] untranslatable %08x%s bytes=%02x%02x%02x%02x %s\n", location.PC(),
                    location.TFlag() ? "T" : "A", bytes[0], bytes[1], bytes[2], bytes[3],
                    last_rejection.empty() ? "fetch/translate" : last_rejection.c_str());
            }
            untranslatable.insert(key);
            return nullptr;
        }
        result->location = key;
        result->end_pc = Dynarmic::A32::LocationDescriptor(ir->EndLocation()).PC();
        collect_targets(ir->GetTerminal(), result->targets);
        if (location.TFlag())
            thumb_jump_table_targets(location, result->end_pc, result->targets);
        for (const Dynarmic::IR::Inst &inst : *ir) {
            if (inst.GetOpcode() != Dynarmic::IR::Opcode::PushRSB)
                continue;
            result->calls = true;
            result->returns.emplace_back(Dynarmic::IR::LocationDescriptor{inst.GetArg(0).GetU64()});
        }
        if (result->block.hot_nid) {
            result->fallthrough.emplace(ir->EndLocation());
            result->end_pc = result->block.pc + 12;
        }
        if (ir->GetCondition() != Dynarmic::IR::Cond::AL && ir->HasConditionFailedLocation())
            result->condition_failed.emplace(ir->ConditionFailedLocation());
        auto *pointer = result.get();
        translated.emplace(key, std::move(result));
        return pointer;
    }

    // A block ending in a Thumb TBB/TBH [pc, Rm] is a switch: the jump is
    // indirect to the IR, so its cases (and all code only they reach) would
    // be found only at run time. Compilers bound Rm with a CMP Rm, #imm just
    // before (and a BHI to the default case), so the table has imm + 1 entries
    // right after the instruction; each entry is a forward halfword offset.
    void thumb_jump_table_targets(const Dynarmic::A32::LocationDescriptor &location, uint32_t end_pc,
        std::vector<Dynarmic::A32::LocationDescriptor> &out) {
        if (uint64_t(location.PC()) + 4 > end_pc)
            return;
        const auto read = [&](uint64_t address, auto &value) {
            return address <= UINT32_MAX && in_code_span(address, sizeof(value))
                && mem_read(mem, address, &value, sizeof(value));
        };
        uint16_t first = 0, second = 0;
        if (!read(end_pc - 4, first) || !read(end_pc - 2, second)
            || first != 0xE8DF || (second & 0xFFE0) != 0xF000)
            return;
        const bool half = second & 0x10;
        const uint32_t index = second & 0xF;
        if (index == 13 || index == 15)
            return;
        // Only adjacent CMP; Bcc; TBB/TBH can rule out an intervening
        // write to the flags or index. Decode backwards from the switch.
        const auto guarded_count = [&]() -> std::optional<uint32_t> {
            using Dynarmic::IR::Cond;
            uint32_t branch = end_pc - 4;
            uint16_t lo, hi;
            if (branch < 2 || !read(branch - 2, lo))
                return std::nullopt;
            Cond cond;
            if ((lo & 0xF000) == 0xD000) {
                cond = Cond((lo >> 8) & 15);
                branch -= 2;
            } else if ((lo & 0xD000) == 0x8000 && branch >= 4
                && read(branch - 4, hi) && (hi & 0xF800) == 0xF000) {
                cond = Cond((hi >> 6) & 15);
                branch -= 4;
            } else {
                return std::nullopt;
            }
            if (cond != Cond::HI && cond != Cond::GT && cond != Cond::CS)
                return std::nullopt;
            if (branch < 2 || !read(branch - 2, lo))
                return std::nullopt;
            // CMP T1 or CMP.W with an unmodified eight-bit immediate.
            const bool narrow = (lo & 0xF800) == 0x2800 && ((lo >> 8) & 7) == index;
            const bool wide = (lo & 0xFF00) == 0x0F00 && branch >= 4
                && read(branch - 4, hi) && hi == (0xF1B0 | index);
            if (!narrow && !wide)
                return std::nullopt;
            const uint32_t bound = lo & 0xFF;
            if (cond == Cond::CS && !bound)
                return std::nullopt;
            return bound + (cond != Cond::CS);
        }();
        // An unguarded CMP cannot justify a gap before the nearest case.
        // Scan to that case directly, including any alignment padding.
        const uint64_t table = end_pc;
        const unsigned width = half ? 2 : 1;
        std::vector<uint32_t> targets;
        const auto decode = [&](std::optional<uint32_t> count) {
            targets.clear();
            uint64_t nearest = table + 2 * UINT16_MAX;
            uint64_t cursor = table;
            while (count ? targets.size() < *count : cursor < nearest) {
                uint16_t offset = 0;
                if (half) {
                    if (!read(cursor, offset))
                        return false;
                } else {
                    uint8_t byte = 0;
                    if (!read(cursor, byte))
                        return false;
                    offset = byte;
                }
                if (!offset) {
                    if (count || targets.empty())
                        return false;
                    break;
                }
                const uint64_t target = table + 2 * offset;
                cursor += width;
                nearest = std::min(nearest, target);
                if (cursor > nearest || target > UINT32_MAX || !in_code_span(target, 2))
                    return false;
                targets.push_back(target);
            }
            // Only a guarded count can leave a gap before the first case.
            // Otherwise accept just the zero padding needed for alignment.
            const auto table_end = count ? cursor + (cursor & 1) : nearest;
            if (table_end > nearest || (table_end - cursor > 1
                    && ((table_end & 3) || table_end - cursor > 3)))
                return false;
            for (; cursor < table_end; ++cursor) {
                uint8_t pad;
                if (!read(cursor, pad) || pad)
                    return false;
            }
            table_spans.emplace_back(end_pc, table_end);
            return true;
        };
        if ((!guarded_count || !decode(guarded_count)) && !decode(std::nullopt))
            return;
        std::unordered_set<uint32_t> seen;
        for (const auto target : targets)
            if (seen.insert(target).second)
                out.push_back(location.SetPC(target).SetIT({}));
    }

    std::vector<std::pair<uint32_t, uint32_t>> table_spans;

    // Gap sweep: an uncovered spot of a code range that starts with a
    // function prologue (a push that saves LR) right after an instruction that
    // ends a function (return, unconditional branch or padding) becomes a
    // root. Both conditions together keep literal pools and tables out. ARM
    // prologues count only in ranges that already have ARM functions, so the
    // bytes of a Thumb module are never translated as ARM. Returns the number
    // of roots added.
    size_t sweep() {
        auto spans = table_spans;
        for (const auto &function : functions)
            for (const auto *member : function.members)
                spans.emplace_back(member->block.pc, member->end_pc);
        std::sort(spans.begin(), spans.end());
        const auto read16 = [&](uint32_t address) {
            uint16_t value = 0;
            if (!in_code(address) || !mem_read(mem, address, &value, sizeof(value)))
                return uint32_t(0xFFFFFFFF);
            return uint32_t(value);
        };
        const auto read32 = [&](uint32_t address) {
            uint32_t value = 0;
            if (!in_code(address) || !in_code(address + 3) || !mem_read(mem, address, &value, sizeof(value)))
                return uint32_t(0xFFFFFFFF);
            return value;
        };
        const auto thumb_end = [&](uint32_t p) {
            const uint32_t h = read16(p - 2), h2 = read16(p - 4);
            return h == 0x4770 || (h & 0xFF00) == 0xBD00 || h == 0xBF00 || h == 0 || (h & 0xF800) == 0xE000
                || (h2 == 0xE8BD && (h & 0x8000)) || ((h2 & 0xF800) == 0xF000 && (h & 0xD000) == 0x9000);
        };
        const auto arm_end = [&](uint32_t p) {
            const uint32_t w = read32(p - 4);
            return w == 0xE12FFF1E || (w & 0xFFFF8000) == 0xE8BD8000 || w == 0xE320F000 || w == 0
                || (w & 0xFF000000) == 0xEA000000;
        };
        size_t added = 0;
        auto span = spans.begin();
        for (const auto &range : ranges) {
            bool arm_range = false;
            for (const uint64_t value : spec.function_roots) {
                const Dynarmic::A32::LocationDescriptor root{Dynarmic::IR::LocationDescriptor{value}};
                if (!root.TFlag() && root.PC() - range.base < range.size) {
                    arm_range = true;
                    break;
                }
            }
            for (uint32_t p = range.base + 4; p + 4 <= range.base + range.size; p += 2) {
                while (span != spans.end() && span->second <= p)
                    ++span;
                if (span != spans.end() && span->first <= p) {
                    p = span->second - 2; // resumes at the end of the covered block
                    continue;
                }
                const uint32_t h = read16(p);
                const bool thumb_push = (h & 0xFF00) == 0xB500 || (h == 0xE92D && (read16(p + 2) & 0x4000));
                if (thumb_push && thumb_end(p)) {
                    const auto location = WasmJitCPU::aot_location(p | 1);
                    if (!owned(Dynarmic::A32::LocationDescriptor{Dynarmic::IR::LocationDescriptor{location}})
                        && !roots.contains(location)) {
                        add_root(Dynarmic::A32::LocationDescriptor{Dynarmic::IR::LocationDescriptor{location}}, RootKind::Speculative);
                        ++added;
                    }
                } else if (arm_range && !(p & 3) && (read32(p) & 0xFFFF4000) == 0xE92D4000 && arm_end(p)) {
                    const auto location = WasmJitCPU::aot_location(p);
                    if (!owned(Dynarmic::A32::LocationDescriptor{Dynarmic::IR::LocationDescriptor{location}})
                        && !roots.contains(location)) {
                        add_root(Dynarmic::A32::LocationDescriptor{Dynarmic::IR::LocationDescriptor{location}}, RootKind::Speculative);
                        ++added;
                    }
                }
            }
        }
        std::fprintf(stderr, "[aot] gap sweep: %zu new roots\n", added);
        return added;
    }

    void drain() {
        using Dynarmic::A32::LocationDescriptor;
        const auto known_tables = table_spans.size();
        while ((!pending_roots.empty() || !speculative_roots.empty()) && functions.size() < limit) {
            // A swept caller can expose a switch in a callee. Follow all
            // confirmed edges before considering the next apparent prologue.
            const bool speculative = pending_roots.empty();
            auto &queue = speculative ? speculative_roots : pending_roots;
            const LocationDescriptor root = queue.front();
            queue.pop_front();
            if (owned(root))
                continue;
            if (speculative) {
                if (roots.at(root.UniqueHash()) == RootKind::Confirmed)
                    continue; // already promoted to pending_roots
                // sweep() already excluded all previously known tables.
                if (std::any_of(table_spans.begin() + known_tables, table_spans.end(),
                        [&](auto span) { return span.first <= root.PC() && root.PC() < span.second; })) {
                    roots.erase(root.UniqueHash());
                    continue;
                }
            }
            if (trace)
                std::fprintf(stderr, "[aot] root %08x%s\n", root.PC(), root.TFlag() ? "T" : "A");
            form(root);
        }
    }

    vita3k::wasmjit::RegionBlockMeta::StubCall stub_call(const Function &function, const AotTranslated &member) {
        if (member.returns.size() != 1 || member.targets.size() != 1)
            return {};
        const auto &target = member.targets.front();
        const auto &ret = member.returns.front();
        if (target.TFlag() || target.EFlag() || target.IT().Value() || ret.IT().Value() || ret.EFlag())
            return {};
        vita3k::wasmjit::AotRangeSpan span;
        if (!in_code_span(target.PC(), 12, &span))
            return {};
        const auto nid = hot_stub_nid(mem, target.PC(), target.CPSR().Value());
        if (!nid)
            return {};
        for (uint32_t i = 0; i < function.members.size(); ++i)
            if (function.members[i]->location == ret.UniqueHash())
                return {target.PC(), nid, i, span};
        return {};
    }

    void form(const Dynarmic::A32::LocationDescriptor &root) {
        using Dynarmic::A32::LocationDescriptor;
        Function function;
        function.root = root.UniqueHash();
        if (bulk_memory) {
            using vita3k::wasmjit::BulkMemory;
            const uint32_t address = root.PC() | uint32_t(root.TFlag());
            if (address && address == spec.memcpy_pc)
                function.tail.bulk = BulkMemory::Copy;
            else if (address && address == spec.memmove_pc)
                function.tail.bulk = BulkMemory::Move;
            else if (address && address == spec.memset_pc)
                function.tail.bulk = BulkMemory::Fill;
        }
        std::vector<LocationDescriptor> stack{root};
        std::unordered_set<uint32_t> member_pcs;
        std::vector<LocationDescriptor> overflow;
        uint64_t ticks = 0;
        while (!stack.empty()) {
            const LocationDescriptor location = stack.back();
            stack.pop_back();
            if (member_pcs.contains(location.PC()))
                continue;
            const AotTranslated *block = translate(location);
            if (!block) {
                if (location.UniqueHash() == function.root) {
                    root_failures.emplace(function.root, "untranslatable root");
                    return;
                }
                continue; // runtime Miss -> host/lazy JIT for this edge
            }
            if (function.members.size() >= REGION_MAX_BLOCKS
                || ticks + block->block.ticks > REGION_MAX_TICKS) {
                overflow.push_back(location);
                continue;
            }
            member_pcs.insert(location.PC());
            function.members.push_back(block);
            ticks += block->block.ticks;
            for (const auto &target : block->targets) {
                // A call edge (the block pushed a return address) or a jump to
                // a known function entry leaves this function.
                // Code another function already owns is reached through the
                // lookup table instead of being duplicated here.
                if (block->calls || (roots.contains(target.UniqueHash()) && target.UniqueHash() != function.root))
                    add_root(target);
                else if (covered.contains(target.UniqueHash()))
                    continue;
                else
                    stack.push_back(target);
            }
            for (const auto &ret : block->returns)
                stack.push_back(ret);
            if (block->fallthrough)
                stack.push_back(*block->fallthrough);
            if (block->condition_failed)
                stack.push_back(*block->condition_failed);
        }
        for (const auto &location : overflow) {
            if (!member_pcs.contains(location.PC())) {
                ++split_roots;
                add_root(location);
            }
        }
        std::sort(function.members.begin(), function.members.end(),
            [](const AotTranslated *a, const AotTranslated *b) { return a->block.pc < b->block.pc; });
        // Re-translate the members for emission only; the IR dies here.
        std::vector<Dynarmic::IR::Block> ir_blocks;
        ir_blocks.reserve(function.members.size());
        std::vector<vita3k::wasmjit::RegionBlockMeta> meta;
        for (const auto *member : function.members) {
            const LocationDescriptor location{Dynarmic::IR::LocationDescriptor{member->location}};
            RegionBlock block;
            auto ir = translate_ir(location, member->limit, member->continue_stores, block, false);
            if (!ir || block.ticks != member->block.ticks) {
                root_failures.emplace(function.root, "nondeterministic retranslation");
                return;
            }
            ir_blocks.push_back(std::move(*ir));
            meta.push_back({block.pc, block.psr_mask, block.psr_value, block.ticks,
                std::move(block.store_continuations), block.hot_nid, stub_call(function, *member)});
            if (member->location == function.root)
                function.tail.root_index = meta.size() - 1;
        }
        std::vector<const Dynarmic::IR::Block *> blocks;
        blocks.reserve(ir_blocks.size());
        for (const auto &ir : ir_blocks)
            blocks.push_back(&ir);
        function.body = vita3k::wasmjit::emit_aot_function(blocks, meta, options, &function.tail);
        if (function.body.empty()) {
            ++emit_rejects;
            root_failures.emplace(function.root, "emission rejected");
            return;
        }
        for (const auto *member : function.members)
            covered.insert(member->location);
        for (const auto &m : meta) {
            if (!m.call.nid)
                continue;
            ++fused_stubs;
            fused_tls += m.call.nid == vita3k::wasmjit::kGetTlsAddrNid;
            if (trace)
                std::fprintf(stderr, "[aot] fused root=%08x block=%08x stub=%08x nid=%08x\n",
                    root.PC(), m.entry_pc, m.call.pc, m.call.nid);
        }
        member_count += function.members.size();
        functions.push_back(std::move(function));
        if (functions.size() % 2000 == 0)
            std::fprintf(stderr, "[aot] %zu functions, %zu members, %zu roots queued\n",
                functions.size(), member_count, pending_roots.size() + speculative_roots.size());
    }

    static void put(std::vector<uint8_t> &out, uint32_t word) {
        for (int i = 0; i < 4; ++i)
            out.push_back(static_cast<uint8_t>(word >> (8 * i)));
    }

    bool assemble(std::vector<uint8_t> &out, std::string &report) {
        if (functions.empty())
            return fail(report, "no AOT function could be formed");
        // Lookup table: a function's root first, then any member. Only
        // members in the default execution state (IT=0, E=0, FPSCR mode 0)
        // are addressable; the transfer helper checks exactly that.
        // One entry per PC. Several functions (or modes) can contain the same
        // PC; prefer what was observed executing (seeds), then roots, then
        // members, and Thumb on a tie (a data word decoded as ARM must not
        // shadow real Thumb code).
        std::map<uint32_t, std::pair<uint32_t, uint32_t>> ranked_owner; // pc -> (rank, entry)
        const std::unordered_set<uint64_t> observed(spec.extra_entries.begin(), spec.extra_entries.end());
        const auto enterable = [](const AotTranslated *member) {
            const Dynarmic::A32::LocationDescriptor location{Dynarmic::IR::LocationDescriptor{member->location}};
            return location.IT().Value() == 0 && !location.EFlag()
                && (location.FPSCR().Value() & Dynarmic::A32::LocationDescriptor::FPSCR_MODE_MASK) == 0;
        };
        if (functions.size() > vita3k::wasmjit::kAotMaxFunctions)
            return fail(report, "too many AOT functions for the lookup table encoding");
        for (uint32_t slot = 0; slot < functions.size(); ++slot) {
            const auto &members = functions[slot].members;
            for (uint32_t index = 0; index < members.size(); ++index) {
                const auto *member = members[index];
                if (!enterable(member))
                    continue;
                const bool thumb = Dynarmic::A32::LocationDescriptor{
                    Dynarmic::IR::LocationDescriptor{member->location}}.TFlag();
                const uint32_t rank = (observed.contains(member->location) ? 8 : 0)
                    + (member->location == functions[slot].root ? 4 : 0) + (thumb ? 1 : 0);
                const uint32_t entry = vita3k::wasmjit::aot_lut_entry(slot, index, thumb);
                auto [it, inserted] = ranked_owner.emplace(member->block.pc, std::pair{rank, entry});
                if (!inserted && rank > it->second.first)
                    it->second = {rank, entry};
            }
        }
        const auto lookup = [&](uint32_t address) -> uint32_t {
            const auto it = ranked_owner.find(address & ~1u);
            if (it == ranked_owner.end() || (it->second.second >> 30) != (address & 1))
                return 0;
            return it->second.second;
        };
        std::vector<uint8_t> metadata;
        put(metadata, WasmJitCPU::aot_magic);
        put(metadata, WasmJitCPU::aot_version);
        put(metadata, aot_memory_bits);
        put(metadata, static_cast<uint32_t>(ranges.size()));
        for (const auto &range : ranges) {
            std::vector<uint8_t> bytes(range.size);
            if (!mem_read(mem, range.base, bytes.data(), bytes.size()))
                return fail(report, "AOT code range is not readable");
            put(metadata, range.base);
            put(metadata, range.size);
            put(metadata, aot_hash(bytes.data(), bytes.size()));
        }
        put(metadata, static_cast<uint32_t>(ranked_owner.size()));
        for (const auto &[pc, ranked] : ranked_owner) {
            put(metadata, pc);
            put(metadata, ranked.second);
        }
        // Guest code span of every function (slot order), for invalidation.
        put(metadata, static_cast<uint32_t>(functions.size()));
        uint32_t flags = aot_memory_flag;
        for (const auto &function : functions) {
            if (function.tail.bulk != vita3k::wasmjit::BulkMemory::None)
                flags |= vita3k::wasmjit::kAotFlagBulkLibc;
            uint32_t begin = UINT32_MAX, end = 0;
            for (const auto *member : function.members) {
                begin = std::min(begin, member->block.pc);
                end = std::max(end, member->end_pc);
            }
            put(metadata, begin);
            put(metadata, end);
        }
        put(metadata, flags);
        std::vector<std::vector<uint8_t>> bodies;
        bodies.reserve(functions.size());
        size_t direct = 0, forwarded = 0;
        for (auto &function : functions) {
            for (auto &target : function.tail.direct_targets) {
                target.entry = lookup(target.address);
                if (!target.entry)
                    continue;
                ++direct;
                if (!in_code_span(target.address & ~1u, 1, &target.ranges))
                    return fail(report, "AOT target outside code");
                vita3k::wasmjit::AotRangeSpan veneer;
                if ((target.address & 3) || !in_code_span(target.address, 12, &veneer))
                    continue;
                uint32_t words[3];
                if (!mem_fetch(mem, target.address, words, sizeof(words))
                    || (words[0] & 0xfff0f000) != 0xe300c000 || (words[1] & 0xfff0f000) != 0xe340c000
                    || words[2] != 0xe12fff1c)
                    continue;
                const auto imm16 = [](uint32_t word) { return ((word >> 4) & 0xf000) | (word & 0xfff); };
                const auto raw = imm16(words[0]) | (imm16(words[1]) << 16);
                const auto destination = lookup(raw);
                if (!destination || !raw || (raw & 3) == 2)
                    continue;
                target.entry = destination;
                target.veneer_target = raw;
                target.ranges = veneer;
                vita3k::wasmjit::AotRangeSpan callee;
                if (!in_code_span(raw & ~1u, 1, &callee))
                    return fail(report, "AOT veneer destination outside code");
                target.destination_range = callee.first;
                ++forwarded;
            }
            vita3k::wasmjit::finish_aot_function(function.body, function.tail);
            bodies.push_back(std::move(function.body));
        }
        out = vita3k::wasmjit::assemble_aot_module(bodies, ranges, metadata, options);
        if (out.empty())
            return fail(report, "AOT module assembly rejected");
        std::map<std::string, size_t> failures;
        for (const auto &[root, why] : root_failures)
            ++failures[why];
        char line[512];
        std::snprintf(line, sizeof(line),
            "functions=%zu members=%zu translated=%zu untranslatable=%zu entries=%zu split_roots=%zu "
            "emit_rejects=%zu roots=%zu bytes=%zu direct=%zu forwarded=%zu fused=%zu tls=%zu",
            functions.size(), member_count, translated.size(), untranslatable.size(), ranked_owner.size(),
            split_roots, emit_rejects, roots.size(), out.size(), direct, forwarded, fused_stubs, fused_tls);
        report = line;
        for (const auto &[why, count] : failures)
            report += std::string(" ") + why + "=" + std::to_string(count);
        std::vector<std::pair<size_t, std::string>> ranked;
        for (const auto &[why, count] : rejections)
            ranked.emplace_back(count, why);
        std::sort(ranked.rbegin(), ranked.rend());
        if (!ranked.empty())
            report += "\n[vita3k-web] AOT untranslatable blocks by reason:";
        for (const auto &[count, why] : ranked)
            report += "\n  " + std::to_string(count) + " " + why;
        return true;
    }
};
} // namespace

// Compilation and host entry into generated functions cross JS. Inside a
// generated region, dispatch and checked memory helpers stay in Wasm.
// Imported helper pointers arrive as table indices.
EM_JS(int, vita3k_jit_install_impl, (const uint8_t *bytes, unsigned length,
    MemoryFunction read_memory, MemoryFunction write_memory, MemoryFunction arithmetic, MutexFunction mutex_fast), {
    let slot = -1;
    const freeSlots = Module['vita3kJitFreeSlots'] || (Module['vita3kJitFreeSlots'] = []);
    try {
        const raw = Module['vita3kHostBytes'](bytes, length).slice();
        if (typeof process !== 'undefined' && process.env?.VITA3K_DUMP_JIT) require('fs').writeFileSync('/tmp/jit-module.wasm', raw);
        const module = new WebAssembly.Module(raw);
        const instance = new WebAssembly.Instance(module, {env: {
            memory: wasmMemory,
            mem_read: Module['vita3kNativeFunction'](read_memory),
            mem_write: Module['vita3kNativeFunction'](write_memory),
            lwmutex_fast: mutex_fast ? Module['vita3kNativeFunction'](mutex_fast) : undefined,
            fp64: Module['vita3kNativeFunction'](arithmetic)
        }});
        // This is Emscripten's native function table, whose indexing ABI is
        // toolchain-owned. The independent M16 region table remains i32.
        slot = freeSlots.length ? freeSlots.pop()
            : Number(wasmTable.grow(Module['vita3kMemory64'] ? 1n : 1));
        setWasmTableEntry(slot, instance.exports.block);
        return slot;
    } catch (error) {
        if (slot >= 0) { setWasmTableEntry(slot, null); freeSlots.push(slot); }
        console.error('Vita3K JIT compilation failed:', error);
        return -1;
    }
});
int vita3k_jit_install(const uint8_t *bytes, unsigned length,
    MemoryFunction read_memory, MemoryFunction write_memory) {
    return vita3k_jit_install_impl(bytes, length, read_memory, write_memory, fp64_helper, mt_lwmutex_fast);
}
EM_JS(uint32_t, vita3k_jit_call, (int slot, uintptr_t state), {
    const fn = Module['vita3kNativeFunction'](slot);
    return fn(Module['vita3kHostPointer'](state));
});
EM_JS(void, vita3k_jit_release, (int slot), {
    setWasmTableEntry(slot, null);
    (Module['vita3kJitFreeSlots'] || (Module['vita3kJitFreeSlots'] = [])).push(slot);
});
// Region modules export run(state, budget) -> reason instead of block(state).
// The HOST calls run via EM_JS (never call_indirect from Wasm), so region
// functions live in a JS map keyed by slot — no shared-table slot aliasing.
// M16: region run functions are ALSO published into a host-shared funcref
// table so the Wasm-side dispatcher can call_indirect them without host
// round-trips. Table slots reuse the JS-map slot namespace (bounded by
// REGION_CACHE_LIMIT, far below the initial table size).
EM_JS(void, vita3k_jit_table_ensure, (), {
    if (!Module['vita3kJitTable'])
        Module['vita3kJitTable'] = new WebAssembly.Table({initial: 8192, element: 'anyfunc'});
});
EM_JS(int, vita3k_jit_install_region_impl, (const uint8_t *bytes, unsigned length,
    MemoryFunction read_memory, MemoryFunction write_memory, MemoryFunction arithmetic, MutexFunction mutex_fast), {
    const regions = Module['vita3kJitRegions'] || (Module['vita3kJitRegions'] = new Map());
    let slot = -1;
    const freeSlots = Module['vita3kJitFreeRegionSlots'] || (Module['vita3kJitFreeRegionSlots'] = []);
    try {
        const raw = Module['vita3kHostBytes'](bytes, length).slice();
        if (typeof process !== 'undefined' && process.env?.VITA3K_DUMP_JIT) require('fs').writeFileSync('/tmp/jit-region-' + arguments[2] + '-' + Date.now() + '.wasm', raw);
        const module = new WebAssembly.Module(raw);
        const instance = new WebAssembly.Instance(module, {env: {
            memory: wasmMemory,
            mem_read: Module['vita3kNativeFunction'](read_memory),
            mem_write: Module['vita3kNativeFunction'](write_memory),
            lwmutex_fast: mutex_fast ? Module['vita3kNativeFunction'](mutex_fast) : undefined,
            fp64: Module['vita3kNativeFunction'](arithmetic)
        }});
        const run = instance.exports.run;
        if (typeof run !== 'function') throw new Error('region module does not export run');
        slot = freeSlots.length ? freeSlots.pop() : regions.size;
        regions.set(slot, run);
        const table = Module['vita3kJitTable'];
        if (table) {
            while (slot >= table.length) table.grow(256);
            table.set(slot, run);
        }
        return slot;
    } catch (error) {
        if (slot >= 0) {
            regions.delete(slot);
            freeSlots.push(slot);
        }
        console.error('Vita3K JIT region compilation failed:', error);
        return -1;
    }
});
int vita3k_jit_install_region(const uint8_t *bytes, unsigned length,
    MemoryFunction read_memory, MemoryFunction write_memory) {
    return vita3k_jit_install_region_impl(bytes, length, read_memory, write_memory, fp64_helper, mt_lwmutex_fast);
}
// The multi-region dispatcher module is built once per process; it imports
// the shared region table and the same linear memory as the regions.
EM_JS(int, vita3k_jit_install_dispatch, (const uint8_t *bytes, unsigned length), {
    try {
        const raw = Module['vita3kHostBytes'](bytes, length).slice();
        if (typeof process !== 'undefined' && process.env?.VITA3K_DUMP_JIT) require('fs').writeFileSync('/tmp/jit-dispatch.wasm', raw);
        if (!Module['vita3kJitTable'])
            Module['vita3kJitTable'] = new WebAssembly.Table({initial: 8192, element: 'anyfunc'});
        const module = new WebAssembly.Module(raw);
        const instance = new WebAssembly.Instance(module, {env: {
            memory: wasmMemory,
            region_table: Module['vita3kJitTable']
        }});
        const dispatch = instance.exports.dispatch;
        if (typeof dispatch !== 'function') throw new Error('dispatch module does not export dispatch');
        Module['vita3kJitDispatch'] = dispatch;
        return 0;
    } catch (error) {
        console.error('Vita3K JIT dispatch compilation failed:', error);
        return -1;
    }
});
EM_JS(uint32_t, vita3k_jit_run_dispatch, (uintptr_t state, uint32_t remaining, uintptr_t map_base, uintptr_t epoch_addr), {
    const fn = Module['vita3kJitDispatch'];
    return fn(Module['vita3kHostPointer'](state), remaining,
        Module['vita3kHostPointer'](map_base), Module['vita3kHostPointer'](epoch_addr));
});
EM_JS(uint32_t, vita3k_jit_run, (int slot, uintptr_t state, uint32_t budget), {
    const fn = Module['vita3kJitRegions'].get(slot);
    return fn(Module['vita3kHostPointer'](state), budget);
});
EM_JS(void, vita3k_jit_release_region, (int slot), {
    Module['vita3kJitRegions'].delete(slot);
    (Module['vita3kJitFreeRegionSlots'] || (Module['vita3kJitFreeRegionSlots'] = [])).push(slot);
    // Null the shared-table entry too; the epoch guard makes it unreachable,
    // this only converts a hypothetical bug into a loud trap instead of
    // silent wrong-region execution.
    const table = Module['vita3kJitTable'];
    if (table && slot < table.length) table.set(slot, null);
});

// AOT module transport. The Worker supplies a precompiled WebAssembly.Module
// as Module.vita3kAotModule; Node benchmarks may name a file in VITA3K_AOT.
EM_JS(uint32_t, vita3k_aot_metadata_size, (), {
    let module = Module['vita3kAotModule'];
    if (!module) {
        const path = Module['VITA3K_AOT'] ??
            (typeof process !== 'undefined' ? process.env?.VITA3K_AOT : undefined);
        if (!path)
            return 0;
        module = new WebAssembly.Module(require('fs').readFileSync(path));
        Module['vita3kAotModule'] = module;
    }
    const sections = WebAssembly.Module.customSections(module, 'vita3k.aot');
    if (sections.length !== 1) {
        err('[vita3k-web] AOT module has no vita3k.aot metadata section');
        return 0;
    }
    Module['vita3kAotMetadata'] = new Uint8Array(sections[0]);
    return Module['vita3kAotMetadata'].length;
});
EM_JS(void, vita3k_aot_metadata_copy, (uint8_t *dest), {
    const metadata = Module['vita3kAotMetadata'];
    Module['vita3kHostBytes'](dest, metadata.length).set(metadata);
    delete Module['vita3kAotMetadata'];
});
// Returns the native function-table slot of the module's entry, so the host
// calls it directly (wasm call_indirect, no JS) as an AotEntry pointer.
EM_JS(int, vita3k_aot_instantiate, (const uint32_t *lut, const uint8_t *metadata, uint32_t size,
    MemoryFunction read_memory, MemoryFunction write_memory, MemoryFunction arithmetic, MutexFunction mutex_fast), {
    try {
        const module = Module['vita3kAotModule'];
        if (!module) return 0;
        if (Module['vita3kAotEntryModule'] === module && Module['vita3kAotEntryMetaPtr'] === metadata
            && Module['vita3kAotEntryMetaLen'] === size) return Module['vita3kAotEntrySlot'];
        if (Module['vita3kAotRejectedModule'] === module && Module['vita3kAotRejectedMetaPtr'] === metadata
            && Module['vita3kAotRejectedMetaLen'] === size) return 0;
        const reject = () => {
            Module['vita3kAotRejectedModule'] = module;
            Module['vita3kAotRejectedMetaPtr'] = metadata;
            Module['vita3kAotRejectedMetaLen'] = size;
            return 0;
        };
        const sections = WebAssembly.Module.customSections(module, 'vita3k.aot');
        if (sections.length !== 1 || sections[0].byteLength !== size) return reject();
        const actual = new Uint8Array(sections[0]);
        const expected = Module['vita3kHostBytes'](metadata, size);
        for (let i = 0; i < size; ++i)
            if (actual[i] !== expected[i]) return reject();
        const instance = new WebAssembly.Instance(module, {env: {
            memory: wasmMemory,
            mem_read: Module['vita3kNativeFunction'](read_memory),
            mem_write: Module['vita3kNativeFunction'](write_memory),
            lwmutex_fast: mutex_fast ? Module['vita3kNativeFunction'](mutex_fast) : undefined,
            fp64: Module['vita3kNativeFunction'](arithmetic),
            aot_lut: Module['vita3kHostPointer'](lut)
        }});
        const slot = Number(wasmTable.grow(Module['vita3kMemory64'] ? 1n : 1));
        setWasmTableEntry(slot, instance.exports.entry);
        Module['vita3kAotEntryModule'] = module;
        Module['vita3kAotEntryMetaPtr'] = metadata;
        Module['vita3kAotEntryMetaLen'] = size;
        Module['vita3kAotEntrySlot'] = slot;
        delete Module['vita3kAotRejectedModule'];
        delete Module['vita3kAotRejectedMetaPtr'];
        delete Module['vita3kAotRejectedMetaLen'];
        return slot;
    } catch (error) {
        err('[vita3k-web] AOT instantiation failed: ' + error);
        return -1;
    }
});

static int instantiate_aot() {
    return vita3k_aot_instantiate(g_aot.lut.data(), g_aot.metadata.data(), g_aot.metadata.size(),
        checked_memory_read, checked_memory_write, fp64_helper, mt_lwmutex_fast);
}

struct WasmJitCPU::Impl {
    using State = vita3k::wasmjit::JitState;
    using Key = std::pair<uint64_t, uint32_t>;
    struct Block {
        Address pc;
        std::vector<uint8_t> original;
        int table_index;
        uint32_t instruction_limit;
    };
    // M14c region: one WebAssembly.Module per REGION with an in-Wasm
    // dispatch loop. Keyed by entry location hash (the dispatch loop
    // validates PSR per block, so one region serves many locations).
    struct RegionEntry {
        std::shared_ptr<Region> region;
        int table_index = -1;
        uint64_t last_used = 0;
    };
    uint64_t region_clock = 0;
    uint64_t last_dispatch_version = 0;
    CPUState *parent;
    std::size_t core;
    State state{};
    std::atomic<bool> stopped{false};
    std::atomic<bool> invalidate_pending{false};
    bool breakpoint = false, log_code = false, log_mem = false;
    uint64_t budget = 1'000'000'000'000;
    // A guest CPU runs on one Worker. Only it can inspect unbatched totals.
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    std::atomic<pthread_t> owner_thread{};
    bool on_owner_thread() const {
        const auto owner = owner_thread.load(std::memory_order_relaxed);
        return owner && pthread_equal(pthread_self(), owner);
    }
#else
    bool on_owner_thread() const { return true; }
#endif
    struct CpuCounter {
        uint64_t total = 0;
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        std::atomic<uint64_t> snapshot{0};
        uint64_t published() const { return snapshot.load(std::memory_order_relaxed); }
#else
        uint64_t published() const { return total; }
#endif
    };
    auto counter_reader() const {
        return [live = on_owner_thread()](const CpuCounter &counter) {
            return live ? counter.total : counter.published();
        };
    }
    SharedCounter<uint64_t> compiled = 0, invalidated = 0, misses = 0, capacity_evictions = 0;
    CpuCounter executed, hits;
    // Phase profiling: milliseconds and counts for the JIT cost centers.
    SharedCounter<double> emit_ms = 0, install_ms = 0, run_js_ms = 0;
    CpuCounter js_calls, svc_exits, budget_exits;
    CpuCounter mutex_fast_take, mutex_fast_release, mutex_fast_fallback;
    // Dispatch-ownership telemetry (step-2 measurement, no behavior change).
    // host_entries: execute_regions host entries (region path only).
    // post_hle_entries: entries where svc_exits advanced since the previous
    //   entry, i.e. HLE ran between pumps (covers suspended-HLE returns).
    // version_syncs/version_bumps: Memory64 entry version comparisons vs ack
    //   bumps applied (each ack bump advances the global version, so
    //   alternating same-core CPUs bump on every switch even with no
    //   evictions; the miss cost only materializes under eviction churn).
    // entry_scanned/entry_evicted: Memory64 whole-cache revalidation probes
    //   vs regions dropped by the entry scan. select_checks/select_stale:
    //   loop-top selected-region validations vs stale drops.
    //   capacity_evictions: LRU victim removals.
    CpuCounter host_entries, post_hle_entries;
    uint64_t last_svc_at_entry = 0;
    CpuCounter version_syncs, version_bumps;
    CpuCounter entry_scanned, entry_evicted;
    // Wall time spent in the whole-cache revalidation sweep above. Diagnostic
    // only: it attributes the Memory64 entry cost that entry_scanned counts.
    SharedCounter<double> revalidate_ms = 0;
    // g_code_write_epoch as of this core's last whole-cache sweep. Zero forces
    // the first sweep, so regions formed before tracking started are checked.
    uint32_t swept_code_epoch = 0;
    CpuCounter select_checks, select_stale;
    // Region-mode profiling.
    SharedCounter<uint64_t> regions = 0, region_misses = 0;
    CpuCounter smc_exits, dispatches;
    // M16 pump counters: in-Wasm chained transfers (tx_wasm) vs dispatcher
    // Miss returns to the host (host_miss; ~all resolve to compiled regions
    // at the loop top, true compiles are region_misses).
    CpuCounter tx_wasm, host_miss;
    // AOT entries (host -> AOT module) and entry misses (PC/mode not owned).
    CpuCounter aot_calls, aot_entry_misses;
    void publish_counters() {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        for (auto *counter : {&executed, &hits, &js_calls, &svc_exits, &budget_exits,
                 &mutex_fast_take, &mutex_fast_release, &mutex_fast_fallback,
                 &host_entries, &post_hle_entries, &version_syncs, &version_bumps,
                 &entry_scanned, &entry_evicted, &select_checks, &select_stale,
                 &smc_exits, &dispatches, &tx_wasm, &host_miss, &aot_calls, &aot_entry_misses})
            counter->snapshot.store(counter->total, std::memory_order_relaxed);
#endif
    }
    uint32_t aot_skip_pc = 0xffffffffu;
    bool aot_enabled = true;    // per thread (VITA3K_AOT_EXCLUDE_THREADS)
    bool diff_reference = false; // running the lazy half of a VITA3K_AOT_DIFF sample
    const bool timing = jit_timing();
    bool dispatch_installed = false;
    // Region mode is the production path (M14c); single-block execution
    // remains for step() and the single-block module suite.
    bool region_mode = true;
    vita3k::wasmjit::RegionStateOptions region_options = vita3k::wasmjit::region_state_options();
    std::string error;
    std::map<Key, Block> cache;
    std::map<uint64_t, RegionEntry> region_cache;

    Impl(CPUState *parent, std::size_t core) : parent(parent), core(core) {
        static_assert(sizeof(vita3k::wasmjit::HostAddress) == sizeof(uintptr_t), "JIT host ABI must match the runtime");
        state.memory_cookie = reinterpret_cast<uintptr_t>(parent->mem);
        // MemState owns these arrays until deinit. Only sparse tables
        // contain page pointers (native tables contain address biases).
        const auto *mem_state = parent->mem;
        state.page_table_base = mem_state->sparse_host_memory
            ? reinterpret_cast<uintptr_t>(mem_state->page_table.get()) : 0;
        state.page_perms_base = reinterpret_cast<uintptr_t>(mem_state->page_permissions.get());
        state.code_pages_base = reinterpret_cast<uintptr_t>(g_code_pages.data());
        state.dirty_pages_base = reinterpret_cast<uintptr_t>(mem_state->dirty_pages.get());
        region_options.assume_fast_bases = parent->mem->page_permissions != nullptr
            && (parent->mem->direct_host_memory
                || (parent->mem->sparse_host_memory && parent->mem->page_table != nullptr));
    }
    ~Impl() {
        publish_counters();
        clear();
    }
    void begin_run() {
        aot_skip_pc = 0xffffffffu;
        if (stopped.load(std::memory_order_relaxed))
            stopped.store(false, std::memory_order_relaxed);
        parent->svc_called = false;
        if (!error.empty())
            error.clear();
        if (invalidate_pending.load(std::memory_order_acquire)
            && invalidate_pending.exchange(false, std::memory_order_acq_rel))
            clear();
    }
    void account_counters() {
        account_fast_counters(state);
        if (state.mutex_fast_take) mutex_fast_take.total += state.mutex_fast_take;
        if (state.mutex_fast_release) mutex_fast_release.total += state.mutex_fast_release;
        if (state.mutex_fast_fallback) mutex_fast_fallback.total += state.mutex_fast_fallback;
        state.mutex_fast_take = state.mutex_fast_release = state.mutex_fast_fallback = 0;
    }
    void clear_regions() {
        if (region_cache.empty()) return;
        for (auto &[key, entry] : region_cache) {
            if (entry.table_index >= 0) {
                vita3k_jit_release_region(entry.table_index);
                mark_code_pages(*entry.region, -1);
            }
        }
        invalidated += region_cache.size();
        region_cache.clear();
        dispatch_bump_epoch(core);
    }
    void clear_regions_for_page(uint32_t page) {
        bool erased = false;
        for (auto it = region_cache.begin(); it != region_cache.end();) {
            const Region &region = *it->second.region;
            if (!std::binary_search(region.code_pages.begin(), region.code_pages.end(), page)) {
                ++it;
                continue;
            }
            if (it->second.table_index >= 0)
                vita3k_jit_release_region(it->second.table_index);
            mark_code_pages(region, -1);
            it = region_cache.erase(it);
            ++invalidated;
            erased = true;
        }
        if (erased)
            dispatch_bump_epoch(core);
    }
    void clear() {
        for (const auto &[key, block] : cache) vita3k_jit_release(block.table_index);
        invalidated += cache.size();
        cache.clear();
        clear_regions();
    }
    int fail(const char *reason) {
        error = reason;
        std::fprintf(stderr, "WasmJitCPU PC=%08x: %s\n", state.regs[15], reason);
        return -1;
    }
    int reject(const Dynarmic::IR::Block &ir) {
        std::array<uint8_t, 4> opcode{};
        const bool fetched = mem_fetch(*parent->mem, state.regs[15], opcode.data(), opcode.size());
        std::fprintf(stderr, "WasmJitCPU rejected %s PC=%08x opcode(bytes LE)=%02x %02x %02x %02x%s\n%s\n",
            (state.cpsr & 0x20) ? "Thumb" : "ARM", state.regs[15],
            opcode[0], opcode[1], opcode[2], opcode[3], fetched ? "" : " (unavailable)",
            Dynarmic::IR::DumpBlock(ir).c_str());
        return fail("unsupported Dynarmic IR or terminal (no fallback)");
    }
    // ExitReason::Exception: the guest reached an instruction Dynarmic
    // translates to A32ExceptionRaised. Report it exactly like a block the
    // emitter rejected, at the raising instruction instead of the block entry.
    int exception_exit() {
        state.regs[15] = state.fault_pc;
        try {
            return reject(vita3k::wasmjit::translate_block(*parent->mem,
                state.fault_pc, state.cpsr, 1, state.fpscr));
        } catch (const std::exception &error) {
            return fail(error.what());
        }
    }
    bool unchanged(const Block &block) const {
        // M14.0 conservative coherence policy: revalidate executable bytes on
        // EVERY entry. This catches even trusted Ptr/HLE writes, remapping, and
        // permission changes without altering MemState or the reference CPU.
        // Replace with per-page generations only after every write path is tracked.
        std::array<uint8_t, 128> bytes{};
        return mem_fetch(*parent->mem, block.pc, bytes.data(), block.original.size())
            && std::equal(block.original.begin(), block.original.end(), bytes.begin());
    }
    // Region-mode execution: form/compile a region on miss, then let the
    // generated module's in-Wasm dispatch loop run many guest blocks per
    // host entry. Handles all ExitReason values from REGION_ABI.md.
    bool scheduler_slice = false;
    int budget_exhausted() {
        return scheduler_slice ? WasmJitCPU::slice_yield : fail("instruction budget exhausted");
    }
    // Shared region form/emit/install path for the lazy miss path in
    // execute_regions() and for AOT-1 precompile_region(). Forms the closure,
    // emits the Wasm module, installs it in the function table, and publishes
    // the cache entry WITHOUT executing guest code. Failures report through
    // fail()/reject() exactly as the lazy path does; the caller checks for
    // region_cache.end(). Per-build measurements (module bytes, block/tick
    // counts, emit/install time) are reported through `stats` when non-null.
    struct RegionBuildStats {
        size_t blocks = 0;
        uint32_t ticks = 0;
        size_t wasm_bytes = 0;
        double emit_ms = 0;
        double install_ms = 0;
    };
    std::map<uint64_t, RegionEntry>::iterator ensure_region(uint32_t pc, uint64_t key,
        RegionBuildStats *stats) {
        if (region_cache.size() >= region_cache_limit()) {
            ++capacity_evictions;
            const auto victim = std::min_element(region_cache.begin(), region_cache.end(),
                [](const auto &a, const auto &b) {
                    return a.second.last_used < b.second.last_used;
                });
            vita3k_jit_release_region(victim->second.table_index);
            mark_code_pages(*victim->second.region, -1);
            region_cache.erase(victim);
            ++invalidated;
                dispatch_bump_epoch(core);
        }
        const double t0 = emscripten_get_now();
        ++region_misses;
        auto region = std::make_shared<Region>();
        std::vector<Dynarmic::IR::Block> ir_blocks;
        if (!form_region(*parent->mem, pc, state.cpsr, state.fpscr, *region, ir_blocks)) {
            // Report the actual failing instruction, not just the
            // region failure (which hides the unsupported op).
            try {
                reject(vita3k::wasmjit::translate_block(*parent->mem,
                    pc, state.cpsr, 1, state.fpscr));
            } catch (const std::exception &error) {
                fail(error.what());
            }
            return region_cache.end();
        }
        std::vector<const Dynarmic::IR::Block *> block_ptrs;
        std::vector<vita3k::wasmjit::RegionBlockMeta> meta;
        block_ptrs.reserve(region->blocks.size());
        meta.reserve(region->blocks.size());
        for (size_t i = 0; i < region->blocks.size(); ++i) {
            if (aot_seed_recording()) {
                const std::lock_guard<std::mutex> guard(g_aot_seed_mutex);
                g_aot_seed_keys.insert(ir_blocks[i].Location().Value());
            }
            block_ptrs.push_back(&ir_blocks[i]);
            meta.push_back({region->blocks[i].pc, region->blocks[i].psr_mask,
                region->blocks[i].psr_value, region->blocks[i].ticks,
                region->blocks[i].store_continuations, region->blocks[i].hot_nid});
        }
        const auto bytes = vita3k::wasmjit::emit_region(block_ptrs, meta, region_options);
        const double emit_done = emscripten_get_now() - t0;
        emit_ms += emit_done;
        if (stats)
            stats->emit_ms = emit_done;
        if (bytes.empty()) {
            fail("region emission rejected (no fallback)");
            return region_cache.end();
        }
        // Allocate the map node before installing the JS function.
        auto found = region_cache.emplace(key,
            RegionEntry{std::move(region), -1}).first;
        const double t1 = emscripten_get_now();
        const int slot = vita3k_jit_install_region(bytes.data(), bytes.size(),
            checked_memory_read, checked_memory_write);
        const double install_done = emscripten_get_now() - t1;
        install_ms += install_done;
        if (stats)
            stats->install_ms = install_done;
        if (slot < 0) {
            region_cache.erase(found); // No pages were marked yet.
            fail("browser rejected generated region Wasm");
            return region_cache.end();
        }
        found->second.table_index = slot;
        mark_code_pages(*found->second.region, +1);
        ++regions;
        if (stats) {
            stats->blocks = found->second.region->blocks.size();
            stats->ticks = found->second.region->total_ticks;
            stats->wasm_bytes = bytes.size();
        }
        return found;
    }

    // AOT code is immutable. A store into a page it covers means the guest
    // rewrote translated code: stop using the whole module (fail closed to
    // the lazy JIT, which revalidates bytes) and say so loudly.
    void note_aot_smc() {
        if (!g_aot_loaded || g_aot_disabled)
            return;
        const uint32_t page = state.smc_page;
        if (page != std::numeric_limits<uint32_t>::max() && !g_aot.covers_page(page))
            return;
        if (page == std::numeric_limits<uint32_t>::max()) {
            g_aot_disabled = true;
            std::fprintf(stderr, "[vita3k-web] AOT disabled: guest store into AOT code pages (pc %08x)\n",
                state.regs[15]);
            return;
        }
        // Retire only the functions on the rewritten page; the rest of the
        // module stays in use.
        WasmJitCPU::retire_aot(page << 12, 4096);
        std::fprintf(stderr, "[vita3k-web] AOT retired code page %08x: guest store (pc %08x)\n",
            page << 12, state.regs[15]);
    }
    // One VITA3K_AOT_DIFF sample: run the AOT call, then the lazy JIT from the
    // same JitState and memory for the same instruction count, compare, and
    // leave the AOT outcome in place so the run continues unchanged. Every
    // allocated page is snapshotted: unchecked AOT stores ignore permissions.
    uint32_t aot_differential(uint32_t granted) {
        auto &mem = *parent->mem;
        auto &stats = g_aot_diff;
        ++stats.samples;
        constexpr uint32_t page_bytes = 4096, pages_total = 1u << 20, chunk = 256;
        std::vector<uint32_t> pages;
        for (uint32_t first = 1; first < pages_total; first += chunk) {
            const uint32_t end = std::min(first + chunk, pages_total);
            if (mem.allocator.free_slot_count(first, end) == int(end - first))
                continue;
            for (uint32_t page = first; page < end; ++page)
                if (mem.allocator.free_slot_count(page, page + 1) == 0)
                    pages.push_back(page);
        }
        const auto host = [&](uint32_t page) { return mem_guest_to_host(mem, page * page_bytes); };
        std::vector<uint8_t> snapshot(size_t(pages.size()) * page_bytes);
        for (size_t i = 0; i < pages.size(); ++i)
            std::memcpy(&snapshot[i * page_bytes], host(pages[i]), page_bytes);
        stats.snapshot_bytes = snapshot.size();
        const auto changed = [&] {
            std::map<uint32_t, std::vector<uint8_t>> result;
            for (size_t i = 0; i < pages.size(); ++i)
                if (std::memcmp(&snapshot[i * page_bytes], host(pages[i]), page_bytes) != 0)
                    result.emplace(pages[i], std::vector<uint8_t>(host(pages[i]), host(pages[i]) + page_bytes));
            return result;
        };
        const auto restore = [&](const std::map<uint32_t, std::vector<uint8_t>> &written) {
            for (const auto &[page, bytes] : written) {
                const size_t i = std::lower_bound(pages.begin(), pages.end(), page) - pages.begin();
                std::memcpy(host(page), &snapshot[i * page_bytes], page_bytes);
            }
        };
        // The inline-mutex table is host state the generated code updates
        // together with the guest workarea: isolate it like guest memory.
        using MutexTable = vita3k::wasmjit::InlineMutexTable;
        auto *mutex_table = reinterpret_cast<MutexTable *>(state.mutex_table);
        std::optional<MutexTable> mutexes_before, mutexes_after_aot;
        if (mutex_table)
            mutexes_before = *mutex_table;
        const vita3k::wasmjit::JitState initial = state;
        const uint32_t svc0 = parent->svc;
        const bool svc_called0 = parent->svc_called;
        const uint64_t executed0 = executed.total;
        const uint32_t aot_reason = g_aot_entry(&state, granted);
        const vita3k::wasmjit::JitState after_aot = state;
        const uint32_t aot_ticks = counter_delta(initial.executed, after_aot.executed);
        const auto aot_pages = changed();
        restore(aot_pages);
        if (mutex_table) {
            mutexes_after_aot = *mutex_table;
            *mutex_table = *mutexes_before;
        }

        state = initial;
        diff_reference = true;
        const bool slice = scheduler_slice;
        scheduler_slice = true;
        execute_regions(aot_ticks);
        scheduler_slice = slice;
        diff_reference = false;
        const vita3k::wasmjit::JitState after_lazy = state;
        const uint32_t lazy_ticks = counter_delta(initial.executed, after_lazy.executed);
        const auto lazy_pages = changed();

        // Compare. fast_fp AOT images drop cumulative FPSCR flags and may
        // differ in NaN payloads (AOT.md); those differences are counted apart.
        const bool fast_fp = !std::getenv("VITA3K_AOT_EXACT_FP");
        std::vector<std::string> classes;
        if (aot_ticks != lazy_ticks) {
            ++stats.count_mismatch;
        } else {
            ++stats.compared;
            ++stats.per_thread[parent->thread_id];
            for (unsigned r = 0; r < 16; ++r)
                if (after_aot.regs[r] != after_lazy.regs[r])
                    classes.push_back(fmt::format("r{} aot={:08x} jit={:08x}", r, after_aot.regs[r], after_lazy.regs[r]));
            if (after_aot.cpsr != after_lazy.cpsr)
                classes.push_back(fmt::format("cpsr aot={:08x} jit={:08x}", after_aot.cpsr, after_lazy.cpsr));
            const uint32_t fpscr_mask = fast_fp ? ~0x9fu : ~0u;
            if ((after_aot.fpscr & fpscr_mask) != (after_lazy.fpscr & fpscr_mask))
                classes.push_back(fmt::format("fpscr aot={:08x} jit={:08x}", after_aot.fpscr, after_lazy.fpscr));
            else if (after_aot.fpscr != after_lazy.fpscr)
                ++stats.fpscr_flags_only;
            bool nan_only = false;
            for (unsigned w = 0; w < 64; ++w) {
                if (after_aot.fpu[w] == after_lazy.fpu[w])
                    continue;
                if (fast_fp && is_nan32(after_aot.fpu[w]) && is_nan32(after_lazy.fpu[w])) {
                    nan_only = true;
                    continue;
                }
                classes.push_back(fmt::format("fpu[{}] aot={:08x} jit={:08x}", w, after_aot.fpu[w], after_lazy.fpu[w]));
            }
            if (nan_only) ++stats.nan_payload_only;
            if (mutex_table && std::memcmp(mutex_table, &*mutexes_after_aot, sizeof(MutexTable)) != 0)
                classes.push_back("inline-mutex table");
            if (after_aot.exclusive_size != after_lazy.exclusive_size
                || (after_aot.exclusive_size && (after_aot.exclusive_address != after_lazy.exclusive_address
                    || after_aot.exclusive_value != after_lazy.exclusive_value)))
                classes.push_back("exclusive monitor");
            std::set<uint32_t> touched;
            for (const auto &[page, bytes] : aot_pages) touched.insert(page);
            for (const auto &[page, bytes] : lazy_pages) touched.insert(page);
            for (const uint32_t page : touched) {
                const auto a = aot_pages.find(page), l = lazy_pages.find(page);
                const size_t i = std::lower_bound(pages.begin(), pages.end(), page) - pages.begin();
                const uint8_t *aot_bytes = a != aot_pages.end() ? a->second.data() : &snapshot[i * page_bytes];
                const uint8_t *lazy_bytes = l != lazy_pages.end() ? l->second.data() : &snapshot[i * page_bytes];
                for (uint32_t b = 0; b < page_bytes; ++b) {
                    if (aot_bytes[b] != lazy_bytes[b]) {
                        classes.push_back(fmt::format("mem {:08x} aot={:02x} jit={:02x}", page * page_bytes + b, aot_bytes[b], lazy_bytes[b]));
                        break;
                    }
                }
            }
        }
        if (!classes.empty()) {
            ++stats.mismatches;
            for (const auto &c : classes) ++stats.classes[c.substr(0, c.find(' '))];
            if (stats.mismatches <= 20) {
                std::fprintf(stderr, "[aot-diff] MISMATCH thread=%d pc=%08x cpsr=%08x ticks=%u reason=%u:", parent->thread_id,
                    initial.regs[15], initial.cpsr, aot_ticks, aot_reason);
                for (const auto &c : classes) std::fprintf(stderr, " | %s", c.c_str());
                std::fprintf(stderr, "\n");
            }
        }
        if (stats.samples % 25 == 0)
            std::fprintf(stderr, "[aot-diff] samples=%llu compared=%llu count_mismatch=%llu mismatches=%llu fpscr_flags_only=%llu nan_payload_only=%llu snapshot_mb=%.0f\n",
                (unsigned long long)stats.samples, (unsigned long long)stats.compared, (unsigned long long)stats.count_mismatch,
                (unsigned long long)stats.mismatches, (unsigned long long)stats.fpscr_flags_only,
                (unsigned long long)stats.nan_payload_only, stats.snapshot_bytes / 1048576.0);
        if (stats.samples % 25 == 0) {
            std::fprintf(stderr, "[aot-diff] compared per thread:");
            for (const auto &[tid, count] : stats.per_thread) std::fprintf(stderr, " %d:%llu", tid, (unsigned long long)count);
            std::fprintf(stderr, "\n");
        }

        // Keep the AOT outcome: undo the lazy writes, reapply the AOT ones.
        restore(lazy_pages);
        for (const auto &[page, bytes] : aot_pages)
            std::memcpy(host(page), bytes.data(), page_bytes);
        state = after_aot;
        if (mutex_table)
            *mutex_table = *mutexes_after_aot;
        parent->svc = svc0;
        parent->svc_called = svc_called0;
        executed.total = executed0;
        return aot_reason;
    }

    void sync_lazy_regions() {
        // Both checks below hold in every memory mode: regions chain through
        // the shared hint map in direct and page-table memory alike.
        {
            // Hint ownership, independent of the sweep gate below. The hint
            // map/table are process-global: discard hints from any other
            // cooperatively scheduled CPU before this CPU chains through the
            // map, because another CPU's regions are neither in this CPU's
            // cache nor covered by its sweep. After a bump every reachable hint
            // is re-inserted by this CPU's loop top, which validates the region
            // bytes first; that is also what covers tracked code writes made by
            // other CPUs, since any such CPU entered (and bumped) in between.
            // Bump ONLY when an eviction happened since this CPU last synced:
            // an unconditional per-entry bump would stale this CPU's own live
            // entries, forcing one host miss per pump re-entry (measured 717
            // vs 71 on the display fixture). All eviction paths funnel through
            // dispatch_bump_epoch(), which advances the global version.
            // NOTE: the ack bump below advances the global version itself, so
            // two same-core CPUs alternating entries re-bump every switch
            // (version_bumps tracks this ping-pong; host_miss stays flat
            // until real eviction churn stales chained targets).
            ++version_syncs.total;
            if (dispatch_version(core) != last_dispatch_version) {
                ++version_bumps.total;
                dispatch_bump_epoch(core);
                last_dispatch_version = dispatch_version(core);
            }
        }
        // Revalidate every cached region whose code a TRACKED path wrote since
        // this CPU's last sweep, on every entry: host code can change any
        // cached region while this CPU's hints stay live, and the writer need
        // not be this CPU's own HLE. Another guest thread's HLE (module
        // loading, a patch through mem_write) can run between two entries of
        // this CPU without an SVC of ours and without a pump entry of its own
        // to bump the dispatch version above, e.g. while it is suspended in
        // the call (backend test foreign_code_write). Guest writes by this CPU
        // take the checked path, set smc_dirty and drop the affected regions;
        // no host mutator runs inside the cooperative pump.
        {
            // Two-level filter, because the unconditional form was 14-16% of
            // wall clock and had never once found anything (entry_evicted was
            // 0 in every measured run):
            //   1. g_code_write_epoch only moves when a TRACKED path writes a
            //      page that currently carries compiled code (see
            //      note_code_page_write). Guest code writes take the smc path
            //      and drop the region outright; data writes are not code
            //      writes. Unchanged epoch => the whole sweep is provably
            //      redundant, so it costs one integer compare.
            //   2. When it does move, region_unchanged() re-reads only the
            //      pages whose own generation changed.
            const auto observed_epoch = g_code_write_epoch.load(std::memory_order_acquire);
            if (observed_epoch != swept_code_epoch) {
                const auto revalidate_started = std::chrono::steady_clock::now();
                for (auto it = region_cache.begin(); it != region_cache.end();) {
                    ++entry_scanned.total;
                    if (region_unchanged(*it->second.region, *parent->mem)) {
                        ++it;
                        continue;
                    }
                    ++entry_evicted.total;
                    vita3k_jit_release_region(it->second.table_index);
                    mark_code_pages(*it->second.region, -1);
                    it = region_cache.erase(it);
                    ++invalidated;
                    dispatch_bump_epoch(core);
                }
                swept_code_epoch = observed_epoch;
                revalidate_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - revalidate_started)
                                     .count();
            }
        }
    }

    bool at_return_sentinel() const {
        // ThreadState uses a per-kernel NOP+WFI return sentinel as LR.
        // Dynarmic translates WFI as a hint only when hooked; the JIT
        // frontend deliberately leaves hints unhooked, so recognize this
        // sentinel before region formation and report a clean guest return.
        if ((state.cpsr & 0x20) != 0) {
            std::array<uint8_t, 4> halt{};
            if (mem_fetch(*parent->mem, state.regs[15], halt.data(), halt.size())
                && halt[0] == 0x00 && halt[1] == 0xBF
                && halt[2] == 0x30 && halt[3] == 0xBF)
                return true;
        }
        return false;
    }

    int prepare_lazy_dispatch(uint32_t pc, uintptr_t &map_base) {
        // M16: the shared region table must exist before any region
        // install in this iteration publishes into it (installs that
        // run before the first dispatcher setup would otherwise leave
        // null slots behind and trap the pump's call_indirect). The
        // dispatcher module itself is installed once, lazily, here.
        if (!dispatch_installed) {
            vita3k_jit_table_ensure();
            const auto dbytes = vita3k::wasmjit::emit_dispatch();
            if (dbytes.empty())
                return fail("dispatch emission rejected");
            if (vita3k_jit_install_dispatch(dbytes.data(), dbytes.size()) < 0)
                return fail("browser rejected dispatch Wasm");
            dispatch_installed = true;
        }
        if (g_aot_entry && trace_aot_misses()) {
            static thread_local std::unordered_map<uint32_t, uint64_t> uncovered;
            const uint64_t frequency = ++uncovered[pc];
            if (frequency == 1 || frequency == 1000 || frequency == 100000)
                std::fprintf(stderr, "[aot] uncovered pc=%08x cpsr=%08x hits=%llu lut=%08x\n", pc, state.cpsr,
                    static_cast<unsigned long long>(frequency), g_aot.slot(pc));
        }
        const auto loc = Dynarmic::A32::LocationDescriptor{pc,
            Dynarmic::A32::PSR{state.cpsr}, Dynarmic::A32::FPSCR{state.fpscr}};
        const uint64_t key = loc.UniqueHash();
        auto found = region_cache.find(key);
        if (found != region_cache.end()) {
            ++select_checks.total;
            if (!region_unchanged(*found->second.region, *parent->mem)) {
                // Guest code changed under us (Ptr/HLE write without tracking,
                // or a store the smc bitmap missed). Drop and recompile.
                ++select_stale.total;
                vita3k_jit_release_region(found->second.table_index);
                mark_code_pages(*found->second.region, -1);
                region_cache.erase(found);
                ++invalidated;
                dispatch_bump_epoch(core);
                found = region_cache.end();
            }
        }
        if (found == region_cache.end()) {
            // The frontend reports untranslatable guest code (fetch
            // faults, bad encodings) by throwing: only this cold path is
            // inside a try, so the hot path keeps direct calls.
            try {
                RegionBuildStats build{};
                found = ensure_region(pc, key, &build);
            } catch (const std::exception &e) {
                return fail(e.what());
            }
            if (found == region_cache.end())
                return -1; // ensure_region already reported via fail()/reject().
        }
        found->second.last_used = ++region_clock;
        if (log_code)
            std::fprintf(stderr, "JIT region PC=%08x blocks=%zu\n",
                pc, found->second.region->blocks.size());
        // M16 pump: publish the entry mapping, then let the Wasm-side
        // dispatcher chain compiled-region transfers without host exits.
        // regs[15] is the transfer target after every Miss/Budget/Smc
        // return (all exits publish it), so the loop-top resolve below
        // serves both fresh entries and post-dispatcher Miss targets.
        if (found->second.table_index < 0
            || found->second.table_index >= static_cast<int>(vita3k::wasmjit::kDispatchTableLimit))
            return fail("region slot outside dispatch table");
        if (!dispatch_map_insert(core, key, static_cast<uint32_t>(found->second.table_index)))
            return fail("region map full");
        map_base = dispatch_map_base(core);
        if (map_base == 0)
            return fail("dispatch map allocation failed");
        state.stop_flag = stopped.load(std::memory_order_relaxed);
        return 0;
    }

    int execute_regions(uint64_t remaining_budget) {
        if (!g_aot_entry && g_aot_loaded.load(std::memory_order_acquire)) {
            const int slot = instantiate_aot();
            if (slot < 0) return fail("AOT instance unavailable on guest Worker");
            // The new module may still be in the Worker message queue.
            if (slot > 0)
                g_aot_entry = reinterpret_cast<AotEntry>(static_cast<uintptr_t>(slot));
        }
        ++host_entries.total;
        // HLE ran between this entry and the previous one (an SVC exit was
        // serviced, possibly with fiber suspension). Single-block SVC exits
        // share the same svc_exits tally, so this is a boundary marker, not
        // a per-import attribution.
        const bool hle_ran = svc_exits.total != last_svc_at_entry;
        if (hle_ran) {
            ++post_hle_entries.total;
            last_svc_at_entry = svc_exits.total;
        }
        state.guest_thread_id = static_cast<uint32_t>(parent->thread_id);
        bool lazy_synced = false;
        uint64_t budget_progress_mark = state.executed;
        using vita3k::wasmjit::ExitReason;
        while (true) {
            if (stopped || breakpoint)
                return 1;
            const uint32_t pc = state.regs[15];
            const bool via_aot = g_aot_entry && !g_aot_disabled.load(std::memory_order_relaxed)
                && aot_enabled && !diff_reference && pc != aot_skip_pc
                && (!aot_diff_every() || g_aot.slot(pc));
            if ((!via_aot || !remaining_budget) && at_return_sentinel())
                return 1;
            if (!remaining_budget)
                return budget_exhausted();
            aot_skip_pc = 0xffffffffu;
            uintptr_t map_base = 0;
            if (!via_aot) {
                if (!lazy_synced) {
                    sync_lazy_regions();
                    lazy_synced = true;
                }
                if (prepare_lazy_dispatch(pc, map_base) < 0)
                    return -1;
            }
            state.smc_dirty = 0;
            state.smc_page = 0;
            state.exit_reason = 0;
            state.svc = 0;
            // AOT transfers compare the unspent budget as a signed i32 (a
            // function may overrun by its forward path), so keep it positive.
            const uint32_t granted = static_cast<uint32_t>(std::min<uint64_t>(remaining_budget,
                via_aot ? (1u << 30) : UINT32_MAX));
            const uint32_t executed_before = state.executed;
            const double t2 = timing ? emscripten_get_now() : 0.0;
            uint32_t reason;
            if (via_aot) {
                const auto every = aot_diff_every();
                const bool diff_sample = every
                    && (!aot_diff_thread() || aot_diff_thread() == parent->thread_id)
                    && emscripten_get_now() >= aot_diff_after_ms()
                    && ++g_aot_diff.calls % every == 0;
                reason = diff_sample ? aot_differential(granted) : g_aot_entry(&state, granted);
            } else {
                const uint32_t dispatches_before = state.dispatches;
                const uint32_t tx_before = state.tx_wasm;
                reason = vita3k_jit_run_dispatch(reinterpret_cast<uintptr_t>(&state), granted, map_base, dispatch_epoch_addr(core));
                dispatches.total += counter_delta(dispatches_before, state.dispatches);
                tx_wasm.total += counter_delta(tx_before, state.tx_wasm);
            }
            if (timing)
                run_js_ms += emscripten_get_now() - t2;
            ++js_calls.total;
            account_counters();
            const uint32_t delta = counter_delta(executed_before, state.executed);
            if (via_aot && delta)
                lazy_synced = false;
            if (!via_aot || delta || reason != static_cast<uint32_t>(ExitReason::Miss)) {
                ++hits.total;
                if (via_aot)
                    ++aot_calls.total;
            }
            // AOT checks the budget only at transfers and backward edges, so a
            // call may overrun by at most one function's forward path.
            if (delta > granted && !via_aot)
                return fail("generated region overran its budget");
            executed.total += delta;
            remaining_budget -= std::min<uint64_t>(delta, remaining_budget);
            // Light-path chained edges can leave the loop (Budget/Stop/Miss/
            // Svc/Fault) without a loop-top smc poll after a code-page store
            // (REGION_ABI.md v1.2): the edge's budget check may exit first.
            // Normalize any pending smc_dirty on EVERY non-Smc exit so
            // "SMC wins over the dispatch budget check" holds everywhere.
            if (state.smc_dirty)
                note_aot_smc();
            if (reason != static_cast<uint32_t>(ExitReason::Smc) && state.smc_dirty) {
                ++smc_exits.total;
                if (state.smc_page == std::numeric_limits<uint32_t>::max())
                    clear_regions();
                else
                    clear_regions_for_page(state.smc_page);
                state.smc_dirty = 0;
            }
            if (reason == static_cast<uint32_t>(vita3k::wasmjit::DispatchReason::RegionOverrun))
                return fail("generated region overran its budget");
            switch (static_cast<ExitReason>(reason)) {
            case ExitReason::Svc:
                parent->svc = state.svc;
                parent->svc_called = true;
                ++svc_exits.total;
                return 0;
            case ExitReason::Fault: {
                // No rollback: completed blocks and the instructions before the
                // faulting memory op already executed architecturally
                // (REGION_ABI), and the checked helpers validate the whole
                // access before writing, so the faulting instruction left no
                // partial effects. What IS stale is the PC: region bodies
                // write regs[15] only at terminals, so it still points at the
                // block entry. Point it at the faulting instruction
                // (fault_pc), matching single-block faults.
                state.regs[15] = state.fault_pc;
                char message[96];
                std::snprintf(message, sizeof(message), "guest memory %s fault at %08x (pc %08x)",
                    state.fault_write ? "write" : "read", state.fault_address, state.fault_pc);
                if (std::getenv("VITA3K_WASMJIT_FAULT_TRACE")) {
                    std::fprintf(stderr, "WasmJitCPU fault trace: %s\n", message);
                    for (unsigned r = 0; r < 15; ++r)
                        std::fprintf(stderr, "  r%-2u=%08x%s", r, state.regs[r], (r % 4 == 3) ? "\n" : "  ");
                    std::fprintf(stderr, "r15=%08x cpsr=%08x\n", state.regs[15], state.cpsr);
                    std::fprintf(stderr, "fpu:");
                    for (unsigned w = 0; w < 8; ++w)
                        std::fprintf(stderr, " %08x", state.fpu[w]);
                    std::fprintf(stderr, "\n");
                    if (state.fault_pc >= 0x81000000 && state.fault_pc < 0x812D96CCu) {
                        const uint32_t word = *reinterpret_cast<const uint32_t *>(
                            mem_guest_to_host(*parent->mem, state.fault_pc & ~1u));
                        std::fprintf(stderr, "faulting instruction word @%08x = %08x\n", state.fault_pc, word);
                    }
                    std::fflush(stderr);
                }
                return fail(message);
            }
            case ExitReason::Miss:
                if (via_aot)
                    aot_skip_pc = state.next_pc;
                if (!via_aot || delta)
                    ++host_miss.total;
                continue;
            case ExitReason::Budget:
                ++budget_exits.total;
                // True exhaustion (budget fully consumed) is an error, exactly
                // like single-block mode and the interpreter oracle: the
                // budget is a runaway guard, not a completion.
                if (remaining_budget == 0)
                    return at_return_sentinel() ? 1 : budget_exhausted();
                // No forward progress: the next block cannot fit the remaining
                // budget slice. Report a clean slice boundary so the caller
                // can re-grant; not an error, and not a livelock.
                if (state.executed == budget_progress_mark)
                    return scheduler_slice ? WasmJitCPU::slice_yield : 0;
                budget_progress_mark = state.executed;
                continue; // re-enter with the remaining budget
            case ExitReason::Smc:
                ++smc_exits.total;
                // next_pc is a continuation, not the modified address.
                // Invalidate only regions that actually cover the dirty code
                // page; unrelated hot regions remain reusable.
                if (state.smc_page == std::numeric_limits<uint32_t>::max())
                    clear_regions();
                else
                    clear_regions_for_page(state.smc_page);
                state.smc_dirty = 0;
                continue;
            case ExitReason::Stop:
                return 1;
            case ExitReason::Exception:
                return exception_exit();
            case ExitReason::EntryMiss:
                // An AOT function does not own next_pc in the current mode.
                // regs[15] still equals next_pc; resolve it lazily once.
                ++aot_entry_misses.total;
                if (trace_aot_misses() && aot_entry_misses.total <= 40)
                    std::fprintf(stderr, "[aot] entry miss pc=%08x cpsr=%08x fpscr=%08x lut=%08x\n",
                        state.next_pc, state.cpsr, state.fpscr, g_aot.slot(state.next_pc));
                aot_skip_pc = state.next_pc;
                state.regs[15] = state.next_pc;
                continue;
            default:
                return fail("generated region returned unsupported exit");
            }
        }
    }

    int execute(uint32_t limit) {
        using namespace Dynarmic::A32;
        const LocationDescriptor location(state.regs[15], PSR{state.cpsr}, FPSCR{state.fpscr});
        const Key key{location.UniqueHash(), limit};
        try {
            auto found = cache.find(key);
            if (found != cache.end() && !unchanged(found->second)) {
                vita3k_jit_release(found->second.table_index);
                cache.erase(found);
                ++invalidated;
                found = cache.end();
            }
            if (found == cache.end()) {
                if (cache.size() >= 1024) clear(); // bounded prototype cache
                uint32_t translation_limit = limit;
                const double t0 = emscripten_get_now();
                auto ir = [&] {
                    try {
                        return vita3k::wasmjit::translate_block(*parent->mem,
                            state.regs[15], state.cpsr, translation_limit, state.fpscr);
                    } catch (const std::runtime_error &) {
                        // Speculative fetches beyond a valid first instruction
                        // may fault before the emitter can request a retry.
                        if (translation_limit == 1) throw;
                        translation_limit = 1;
                        return vita3k::wasmjit::translate_block(*parent->mem,
                            state.regs[15], state.cpsr, translation_limit, state.fpscr);
                    }
                }();
                // Inline mutex fast path: flag hot-stub blocks (regs[15] is
                // the block entry PC here, like block.pc in form_region).
                const uint32_t single_hot_nid = hot_stub_nid(*parent->mem, state.regs[15], state.cpsr);
                auto bytes = vita3k::wasmjit::emit_block(ir, single_hot_nid);
                if (bytes.empty() && translation_limit > 1) {
                    // Memory IR is initially safe only in a single guest
                    // instruction: precise CPU rollback and SMC revalidation
                    // must happen before entering the next guest instruction.
                    translation_limit = 1;
                    ir = vita3k::wasmjit::translate_block(*parent->mem,
                        state.regs[15], state.cpsr, translation_limit, state.fpscr);
                    bytes = vita3k::wasmjit::emit_block(ir, single_hot_nid);
                }
                emit_ms += emscripten_get_now() - t0;
                ++misses;
                if (bytes.empty()) return reject(ir);
                // Cache under the REQUESTED limit, even for a one-instruction
                // retry, so subsequent run() entries reuse the smaller block.
                // EndLocation is the sequential end of decoded bytes, not a
                // branch target. Reject wraparound/empty or unexpectedly large blocks.
                const uint64_t end = LocationDescriptor(ir.EndLocation()).PC();
                const uint64_t start = state.regs[15];
                if (end <= start || end - start > 128)
                    return fail("unsupported translated code span");
                Block block{state.regs[15], std::vector<uint8_t>(single_hot_nid ? 12 : end - start), -1, translation_limit};
                if (!mem_fetch(*parent->mem, block.pc, block.original.data(), block.original.size()))
                    return fail("guest code unavailable at compilation");
                // Allocate cache entry before installing so allocation failure
                // cannot leak a function-table slot.
                found = cache.emplace(key, std::move(block)).first;
                const double t1 = emscripten_get_now();
                found->second.table_index = vita3k_jit_install(bytes.data(), bytes.size(),
                    checked_memory_read, checked_memory_write);
                install_ms += emscripten_get_now() - t1;
                if (found->second.table_index < 0) {
                    cache.erase(found);
                    return fail("browser rejected generated Wasm");
                }
                ++compiled;
            } else ++hits.total;
            if (log_code)
                std::fprintf(stderr, "JIT block PC=%08x table=%d executed=%llu\n", state.regs[15], found->second.table_index, (unsigned long long)executed.total);
            state.executed = 0;
            state.exit_reason = 0;
            state.svc = 0;
            state.fault_address = 0;
            state.fault_write = 0;
            state.guest_thread_id = static_cast<uint32_t>(parent->thread_id);
            // Fast-path tallies are per-call scratch (REGION_ABI.md): zero
            // them before the snapshot so the fault rollback below cannot
            // resurrect stale counts.
            state.mem_fast_reads = 0;
            state.mem_fast_writes = 0;
            const State before = state;
            // Host entry currently uses the EM_JS trampoline below.
            // Guest faults use return reasons; checked helpers are Wasm imports.
            const uintptr_t state_offset = reinterpret_cast<uintptr_t>(&state);
            // Wall time in generated code costs two JS calls per entry: only
            // when requested (VITA3K_JIT_TIMING, progress guest_ms).
            const double t2 = timing ? emscripten_get_now() : 0.0;
            const uint32_t reason = vita3k_jit_call(found->second.table_index, state_offset);
            if (timing)
                run_js_ms += emscripten_get_now() - t2;
            ++js_calls.total;
            account_counters();
            if (reason == static_cast<uint32_t>(vita3k::wasmjit::ExitReason::Fault)) {
                const uint32_t address = state.fault_address, write = state.fault_write;
                state = before;
                state.fault_address = address;
                state.fault_write = write;
                state.exit_reason = reason;
                // Memory blocks contain one guest instruction. Roll back all
                // CPU state, including FPU/TLS and writeback registers. Earlier
                // stores WITHIN this instruction may already have committed;
                // memory is deliberately not transactional (e.g. faulting STM).
                char message[96];
                std::snprintf(message, sizeof(message), "guest memory %s fault at %08x",
                    write ? "write" : "read", address);
                if (std::getenv("VITA3K_WASMJIT_FAULT_TRACE")) {
                    // Rollback overwrote registers; print the pre-rollback snapshot.
                    std::fprintf(stderr, "WasmJitCPU fault trace: %s (pc %08x)\n", message, before.regs[15]);
                    for (unsigned r = 0; r < 15; ++r)
                        std::fprintf(stderr, "  r%-2u=%08x%s", r, before.regs[r], (r % 4 == 3) ? "\n" : "  ");
                    std::fprintf(stderr, "r15=%08x cpsr=%08x\n", before.regs[15], before.cpsr);
                    std::fflush(stderr);
                }
                return fail(message);
            }
            if (reason == static_cast<uint32_t>(vita3k::wasmjit::ExitReason::Exception))
                return exception_exit();
            if (!state.executed || state.executed > found->second.instruction_limit)
                return fail("invalid generated instruction count");
            executed.total += state.executed;
            if (reason == static_cast<uint32_t>(vita3k::wasmjit::ExitReason::Svc)) {
                parent->svc = state.svc;
                parent->svc_called = true;
                ++svc_exits.total;
                return 0;
            }
            if (reason != 0) return fail("generated block returned unsupported/fault exit");
            return 0;
        } catch (const std::exception &e) {
            return fail(e.what());
        }
    }
};

WasmJitCPU::WasmJitCPU(CPUState *parent, std::size_t core) : impl(std::make_unique<Impl>(parent, core)) {}
WasmJitCPU::~WasmJitCPU() = default;
uint64_t WasmJitCPU::aot_location(uint32_t address) {
    const bool thumb = address & 1;
    return Dynarmic::A32::LocationDescriptor{address & ~1u, Dynarmic::A32::PSR{thumb ? 0x20u : 0u},
        Dynarmic::A32::FPSCR{0}}.UniqueHash();
}

// The linker ends .ARM.exidx with an EXIDX_CANTUNWIND entry at the first
// byte past the code it covers, so the last function has an end (entries are
// sorted by function start; each function extends to the next entry). Past
// it, the text segment holds read-only data: module info, export tables,
// strings. Scanning that as code turns data into roots and junk blocks.
// Tables without the sentinel (they end with an import stub or a function
// with unwind data) give no end, but the module info the linker places after
// the code still does, as long as every function in the table starts below
// it; in every Limbo module with a sentinel, the sentinel is the module info.
uint32_t WasmJitCPU::aot_code_size(MemState &mem, uint32_t text, uint32_t size, uint32_t exidx_begin, uint32_t exidx_end,
    uint32_t module_info) {
    constexpr uint32_t exidx_cantunwind = 1;
    if (exidx_end < exidx_begin || exidx_end - exidx_begin < 16 || (exidx_end - exidx_begin) % 8)
        return size;
    std::array<uint32_t, 4> last{}; // the last two entries
    if (!mem_read(mem, exidx_end - 16, last.data(), sizeof(last)) || (last[0] | last[2]) & 0x80000000u)
        return size;
    const auto target = [](uint32_t entry, uint32_t word) {
        return entry + static_cast<uint32_t>(static_cast<int32_t>(word << 1) >> 1);
    };
    const uint32_t previous = target(exidx_end - 16, last[0]) & ~1u;
    const uint32_t end = target(exidx_end - 8, last[2]);
    uint32_t code = size;
    if (last[3] == exidx_cantunwind && !(end & 1) && previous < end && previous - text < size && end - text <= size)
        code = end - text;
    // The highest function start: the sentinel's predecessor, or the last entry.
    const uint32_t highest = code != size ? previous : end & ~1u;
    if (highest - text < size && module_info - text < code && highest < module_info)
        code = module_info - text;
    return code;
}

// Each 8-byte entry starts with a prel31 offset to a function. Its bit 0 is
// the Thumb bit of the symbol the linker resolved, and SCE modules have Thumb
// functions whose symbol lacks it (SceLibc 8035b520, SceLibHttp 803bf198:
// hand-written routines that relocations and executed code enter as Thumb).
// Taken as ARM they decode Thumb halfword pairs into junk blocks. No
// function starts with a conditional instruction (flags are undefined on
// entry), so an ARM start whose condition field is neither AL nor the
// unconditional space is Thumb code, as is a start that is not word-aligned.
std::vector<uint32_t> WasmJitCPU::aot_exidx_functions(MemState &mem, uint32_t exidx_begin, uint32_t exidx_end) {
    std::vector<uint32_t> functions;
    if (exidx_end < exidx_begin || exidx_end - exidx_begin >= (64u << 20))
        return functions;
    for (uint32_t entry = exidx_begin; exidx_end - entry >= 8; entry += 8) {
        uint32_t word = 0;
        if (!mem_read(mem, entry, &word, sizeof(word)) || (word & 0x80000000u))
            continue;
        uint32_t function = entry + static_cast<uint32_t>(static_cast<int32_t>(word << 1) >> 1);
        uint32_t first = 0;
        if (!(function & 1)
            && ((function & 3) || (mem_read(mem, function, &first, sizeof(first)) && (first >> 28) < 0xe)))
            function |= 1;
        functions.push_back(function);
    }
    return functions;
}

bool WasmJitCPU::build_aot(MemState &mem, const AotBuildSpec &spec, std::vector<uint8_t> &out, std::string &report) {
    if (vita3k::wasmjit::ablation_removes_budget_checks()) {
        report = "VITA3K_ABLATE with C (or F/G) removes the budget checks that bound AOT loops; "
                 "an image built under it can hang, so build it without the ablation";
        return false;
    }
    auto options = vita3k::wasmjit::region_state_options();
    // Same predicate as each CPU's lazy regions: the fast-path metadata arrays
    // live for the whole MemState lifetime.
    options.assume_fast_bases = mem.page_permissions != nullptr
        && (mem.direct_host_memory || (mem.sparse_host_memory && mem.page_table != nullptr));
    // Plain guest-window accesses: AOT text is read-execute, so its own
    // stores cannot rewrite translated code. VITA3K_AOT_CHECKED_MEMORY=1
    // keeps the fault-reporting probes (diagnosis of guest faults).
    options.unchecked_memory = mem.direct_host_memory && !std::getenv("VITA3K_AOT_CHECKED_MEMORY");
    // Native Wasm FP arithmetic without cumulative FPSCR flags
    // (RegionStateOptions::fast_fp); VITA3K_AOT_EXACT_FP=1 keeps exact flags.
    options.fast_fp = !std::getenv("VITA3K_AOT_EXACT_FP");
    AotBuilder builder(mem, spec, options);
    return builder.build(out, report);
}

int WasmJitCPU::load_aot(MemState &mem, std::string &report) {
    if (g_aot_loaded) {
        report = "already loaded";
        return 1;
    }
    const uint32_t size = vita3k_aot_metadata_size();
    if (!size) {
        report = "no AOT module supplied";
        return 0;
    }
    std::vector<uint8_t> metadata(size);
    vita3k_aot_metadata_copy(metadata.data());
    size_t cursor = 0;
    const auto word = [&](uint32_t &value) {
        if (cursor + 4 > metadata.size())
            return false;
        value = metadata[cursor] | (metadata[cursor + 1] << 8) | (metadata[cursor + 2] << 16)
            | (uint32_t(metadata[cursor + 3]) << 24);
        cursor += 4;
        return true;
    };
    uint32_t magic = 0, version = 0, memory_bits = 0, range_count = 0;
    if (!word(magic) || !word(version) || magic != aot_magic || version != aot_version) {
        report = "AOT metadata has the wrong magic/version";
        return -1;
    }
    // The image imports the linear memory of the runtime that built it.
    if (!word(memory_bits) || memory_bits != aot_memory_bits) {
        report = "AOT image was built for wasm" + std::to_string(memory_bits) + " memory; this runtime uses wasm"
            + std::to_string(aot_memory_bits) + " memory: rebuild it with this runtime (AOT.md)";
        return -1;
    }
    if (!word(range_count)) {
        report = "AOT metadata is truncated";
        return -1;
    }
    AotRuntime runtime;
    uint64_t lut_words = range_count;
    for (uint32_t i = 0; i < range_count; ++i) {
        uint32_t base = 0, bytes = 0, hash = 0;
        if (!word(base) || !word(bytes) || !word(hash)) {
            report = "truncated AOT range table";
            return -1;
        }
        std::vector<uint8_t> code(bytes);
        if (!mem_read(mem, base, code.data(), code.size()) || aot_hash(code.data(), code.size()) != hash) {
            char line[160];
            std::snprintf(line, sizeof(line), "guest code [%08x,+%x) differs from the AOT build; AOT not used",
                base, bytes);
            report = line;
            return -1;
        }
        runtime.ranges.push_back({base, bytes});
        runtime.offsets.push_back(lut_words);
        lut_words += bytes / 2;
    }
    runtime.order = aot_range_order(runtime.ranges);
    runtime.lut.assign(lut_words, 0);
    uint32_t pairs = 0;
    if (!word(pairs)) {
        report = "truncated AOT entry table";
        return -1;
    }
    uint32_t max_slot = 0;
    for (uint32_t i = 0; i < pairs; ++i) {
        uint32_t pc = 0, entry = 0;
        if (!word(pc) || !word(entry)) {
            report = "truncated AOT entry table";
            return -1;
        }
        const uint32_t slot = entry & vita3k::wasmjit::kAotMaxFunctions;
        if (!slot) {
            report = "AOT entry references out-of-range function";
            return -1;
        }
        max_slot = std::max(max_slot, slot);
        bool placed = false;
        for (size_t k = 0; k < runtime.ranges.size(); ++k) {
            const uint32_t offset = pc - runtime.ranges[k].base;
            if (offset < runtime.ranges[k].size && !(offset & 1)) {
                runtime.lut[runtime.offsets[k] + offset / 2] = entry;
                placed = true;
                break;
            }
        }
        if (!placed) {
            report = "AOT entry outside its code ranges";
            return -1;
        }
    }
    uint32_t function_count = 0;
    if (!word(function_count) || function_count > vita3k::wasmjit::kAotMaxFunctions) {
        report = "truncated AOT function table";
        return -1;
    }
    if (max_slot > function_count) {
        report = "AOT entry references out-of-range function";
        return -1;
    }
    runtime.spans.resize(function_count);
    for (auto &[begin, end] : runtime.spans) {
        if (!word(begin) || !word(end) || end < begin) {
            report = "truncated AOT function table";
            return -1;
        }
    }
    uint32_t flags = 0;
    if (!word(flags) || cursor != metadata.size() || (flags & ~vita3k::wasmjit::kAotFlagBulkLibc) != aot_memory_flag) {
        report = "invalid AOT metadata flags";
        return -1;
    }
    if ((flags & vita3k::wasmjit::kAotFlagBulkLibc) && exact_libc_required()) {
        report = "bulk libc image incompatible with VITA3K_AOT_EXACT_LIBC or VITA3K_AOT_DIFF";
        return -1;
    }
    runtime.metadata = std::move(metadata);
    runtime.retired_pages.resize(size_t(1) << 20);
    g_aot = std::move(runtime);
    const int entry_slot = instantiate_aot();
    if (entry_slot <= 0) {
        g_aot = AotRuntime{};
        report = "AOT module instantiation failed";
        return -1;
    }
    g_aot_entry = reinterpret_cast<AotEntry>(static_cast<uintptr_t>(entry_slot));
    // Stores into translated code must take the checked path so smc_dirty
    // reports them (the loaded module never revalidates its bytes).
    for (const auto &range : g_aot.ranges)
        for (uint32_t page = range.base >> 12; page <= (range.base + range.size - 1) >> 12; ++page)
            ++g_code_pages[page];
    g_aot_loaded = true;
    char line[160];
    std::snprintf(line, sizeof(line), "AOT loaded: %u ranges, %u entries, %llu table words",
        range_count, pairs, static_cast<unsigned long long>(lut_words));
    report = line;
    return 1;
}

bool WasmJitCPU::dump_aot_seeds(const char *path) {
    // Accumulate: seeds recorded by earlier runs (possibly with an AOT module
    // loaded, when only uncovered code reaches the lazy JIT) are kept.
    const std::lock_guard<std::mutex> guard(g_aot_seed_mutex);
    std::unordered_set<uint64_t> all(g_aot_seed_keys.begin(), g_aot_seed_keys.end());
    if (FILE *previous = std::fopen(path, "r")) {
        unsigned long long value = 0;
        while (std::fscanf(previous, "%llx", &value) == 1)
            all.insert(value);
        std::fclose(previous);
    }
    std::vector<uint64_t> keys(all.begin(), all.end());
    std::sort(keys.begin(), keys.end());
    FILE *out = std::fopen(path, "w");
    if (!out)
        return false;
    for (const uint64_t key : keys)
        std::fprintf(out, "%016llx\n", static_cast<unsigned long long>(key));
    return std::fclose(out) == 0;
}

int WasmJitCPU::run() {
    impl->begin_run();
    if (impl->region_mode) {
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
        if (!impl->host_entries.total)
            impl->owner_thread.store(pthread_self(), std::memory_order_relaxed);
        // Bound automatic slices for stop and foreign writes. Explicit
        // scheduler slices retain their own budget and exact counters.
        constexpr uint32_t automatic_slice = 512u << 10;
        if (!impl->scheduler_slice && impl->budget > automatic_slice) {
            impl->scheduler_slice = true;
            const int result = impl->execute_regions(automatic_slice);
            impl->scheduler_slice = false;
            const int rc = result == slice_yield ? 0 : result;
            const auto entries = impl->host_entries.total;
            if (rc || entries == 1 || entries % 256 == 0)
                impl->publish_counters();
            else
                // An import can present on another Worker or end the process
                // before the next batch. Publish only its instruction boundary.
                impl->executed.snapshot.store(impl->executed.total, std::memory_order_relaxed);
            return rc;
        }
#endif
        const int result = impl->execute_regions(impl->budget);
        impl->publish_counters();
        return result;
    }
    const uint64_t start = impl->executed.total;
    while (impl->executed.total - start < impl->budget) {
        if (impl->stopped || impl->breakpoint) return 1;
        const uint32_t limit = std::min<uint64_t>(32, impl->budget - (impl->executed.total - start));
        const int result = impl->execute(limit);
        impl->publish_counters();
        if (result || impl->parent->svc_called) return result;
    }
    return impl->budget_exhausted();
}
int WasmJitCPU::run_slice(uint64_t instructions) {
    const auto previous = impl->budget;
    const auto previous_slice = impl->scheduler_slice;
    impl->budget = instructions;
    impl->scheduler_slice = true;
    const int result = run();
    impl->budget = previous;
    impl->scheduler_slice = previous_slice;
    return result;
}
int WasmJitCPU::step() {
    impl->begin_run();
    const int result = impl->breakpoint ? 1 : impl->execute(1);
    impl->publish_counters();
    return result;
}
void WasmJitCPU::stop() { impl->stopped = true; }
uint32_t WasmJitCPU::get_reg(uint8_t i) { return impl->state.regs[i & 15]; }
void WasmJitCPU::set_reg(uint8_t i, uint32_t v) { impl->state.regs[i & 15] = v; }
uint32_t WasmJitCPU::get_sp() { return get_reg(13); }
void WasmJitCPU::set_sp(uint32_t v) { set_reg(13, v); }
uint32_t WasmJitCPU::get_lr() { return get_reg(14); }
void WasmJitCPU::set_lr(uint32_t v) { set_reg(14, v); }
uint32_t WasmJitCPU::get_pc() noexcept { return impl->state.regs[15]; }
void WasmJitCPU::set_pc(uint32_t v) {
    impl->state.cpsr = (impl->state.cpsr & ~0x20u) | ((v & 1) ? 0x20u : 0);
    set_reg(15, v & ((v & 1) ? ~1u : ~3u));
}
uint32_t WasmJitCPU::get_cpsr() { return impl->state.cpsr; }
void WasmJitCPU::set_cpsr(uint32_t v) { impl->state.cpsr = v; }
uint32_t WasmJitCPU::get_fpscr() { return impl->state.fpscr; }
void WasmJitCPU::set_fpscr(uint32_t v) { impl->state.fpscr = v; }
uint32_t WasmJitCPU::get_tpidruro() { return impl->state.tpidruro; }
void WasmJitCPU::set_tpidruro(uint32_t v) { impl->state.tpidruro = v; }
float WasmJitCPU::get_float_reg(uint8_t i) { return std::bit_cast<float>(impl->state.fpu[i & 63]); }
void WasmJitCPU::set_float_reg(uint8_t i, float v) { impl->state.fpu[i & 63] = std::bit_cast<uint32_t>(v); }
CPUContext WasmJitCPU::save_context() {
    CPUContext context{};
    std::copy_n(impl->state.regs, 16, context.cpu_registers.begin());
    std::memcpy(context.fpu_registers.data(), impl->state.fpu, sizeof(impl->state.fpu));
    context.cpsr = impl->state.cpsr;
    context.fpscr = impl->state.fpscr;
    return context;
}
void WasmJitCPU::load_context(const CPUContext &c) {
    std::copy(c.cpu_registers.begin(), c.cpu_registers.end(), impl->state.regs);
    std::memcpy(impl->state.fpu, c.fpu_registers.data(), sizeof(impl->state.fpu));
    // CPUContext has no TPIDRURO slot. Like the existing CPUInterface contract,
    // load_context leaves that per-thread register to set_tpidruro().
    impl->state.cpsr = c.cpsr;
    impl->state.fpscr = c.fpscr;
}
void WasmJitCPU::invalidate_jit_cache(Address start, size_t length) {
    if (!length) return;
    const uint64_t end = uint64_t(start) + std::min<uint64_t>(length, 0x100000000ULL - start);
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
    // Kernel invalidation can arrive on another Worker. Only the executing
    // Worker may remove slots from its JS tables or walk its region cache.
    note_code_page_write(start / 4096, (end - 1) / 4096);
    impl->invalidate_pending = true;
    retire_aot(start, length);
    return;
#endif
    // Invalidate every block touching any page in the changed range.
    const uint64_t first_page = start / 4096, end_page = (end + 4095) / 4096;
    for (auto it = impl->cache.begin(); it != impl->cache.end();) {
        const auto &b = it->second;
        const uint64_t b_end = (uint64_t(b.pc) + b.original.size() + 4095) / 4096;
        if (b.pc / 4096 < end_page && first_page < b_end) {
            vita3k_jit_release(b.table_index);
            it = impl->cache.erase(it);
            ++impl->invalidated;
        } else ++it;
    }
    bool erased_region = false;
    for (auto it = impl->region_cache.begin(); it != impl->region_cache.end();) {
        const Region &r = *it->second.region;
        if (first_page < r.page_end && r.page_begin < end_page) {
            // Sanctioned host-side "this code changed" notification: bump the
            // covered pages' generations so the version filter cannot let a
            // stale region survive, even though these entries are dropped.
            note_code_page_write(std::max<uint32_t>(r.page_begin, first_page),
                std::min<uint32_t>(r.page_end, end_page) - 1);
            if (it->second.table_index >= 0) vita3k_jit_release_region(it->second.table_index);
            mark_code_pages(r, -1);
            it = impl->region_cache.erase(it);
            ++impl->invalidated;
            erased_region = true;
        } else ++it;
    }
    // Nulling a slot alone does not retire its map entries; slot reuse can
    // otherwise make an old key dispatch unrelated code after host invalidation.
    if (erased_region)
        dispatch_bump_epoch(impl->core);
    retire_aot(start, length);
}
// AOT functions overlapping the changed code become unreachable: every
// transfer into a function goes through the lookup table, so clearing the
// function's entries retires it (the lazy JIT then retranslates). Process-wide,
// so every Worker observes the same retirement.
void WasmJitCPU::retire_aot(Address start, size_t length) {
    if (!length) return;
    const uint64_t end = uint64_t(start) + std::min<uint64_t>(length, 0x100000000ULL - start);
    const std::lock_guard<std::mutex> guard(g_aot_retire_mutex);
    if (g_aot_loaded) {
        // Fused callers also depend on stub words that need not own a LUT slot.
        for (size_t k = 0; k < g_aot.ranges.size(); ++k) {
            const auto &range = g_aot.ranges[k];
            if (range.base < end && uint64_t(range.base) + range.size > start)
                __atomic_store_n(&g_aot.lut[k], 1u, __ATOMIC_RELEASE);
        }
        for (uint32_t slot = 0; slot < g_aot.spans.size(); ++slot) {
            const auto [begin, span_end] = g_aot.spans[slot];
            if (begin >= end || span_end <= start)
                continue;
            bool cleared = false;
            for (uint32_t pc = begin; pc < span_end; pc += 2) {
                for (size_t k = 0; k < g_aot.ranges.size(); ++k) {
                    const uint32_t offset = pc - g_aot.ranges[k].base;
                    if (offset >= g_aot.ranges[k].size)
                        continue;
                    uint32_t &entry = g_aot.lut[g_aot.offsets[k] + offset / 2];
                    const uint32_t current = __atomic_load_n(&entry, __ATOMIC_ACQUIRE);
                    if (current && (current & vita3k::wasmjit::kAotMaxFunctions) == slot + 1) {
                        __atomic_store_n(&g_aot.lut[k], 1u, __ATOMIC_RELEASE);
                        __atomic_store_n(&entry, 0u, __ATOMIC_RELEASE);
                        cleared = true;
                    }
                    break;
                }
            }
            if (cleared)
                ++g_aot_invalidated;
        }
        // Every function overlapping the range is retired, so pages wholly
        // inside it hold no live AOT code (an unloaded module's segment).
        for (uint64_t page = (uint64_t(start) + 4095) >> 12; (page + 1) << 12 <= end; ++page) {
            if (g_aot.covers_page(uint32_t(page))) ++g_aot_retired_pages;
            g_aot.retire_page(uint32_t(page));
        }
    }
}
void WasmJitCPU::release_code_caches() {
    impl->publish_counters();
    for (const auto &[key, block] : impl->cache)
        vita3k_jit_release(block.table_index);
    impl->invalidated += impl->cache.size();
    impl->cache.clear();
    impl->clear_regions();
}
bool WasmJitCPU::is_thumb_mode() { return impl->state.cpsr & 0x20; }
bool WasmJitCPU::hit_breakpoint() noexcept { return impl->breakpoint; }
void WasmJitCPU::trigger_breakpoint() { impl->breakpoint = true; stop(); }
void WasmJitCPU::set_log_code(bool v) { impl->log_code = v; }
void WasmJitCPU::set_log_mem(bool v) { impl->log_mem = v; }
bool WasmJitCPU::get_log_code() { return impl->log_code; }
bool WasmJitCPU::get_log_mem() { return impl->log_mem; }
void WasmJitCPU::clear_exclusive() noexcept {
    // A reservation is only valid within the thread that took it: the kernel
    // calls this on a guest context switch. Ordinary stores deliberately do
    // not clear it (validity is decided by re-reading memory at STREX).
    impl->state.exclusive_size = 0;
}
std::size_t WasmJitCPU::processor_id() const { return impl->core; }
void WasmJitCPU::set_instruction_budget(uint64_t v) { impl->budget = v; }
void WasmJitCPU::set_region_mode(bool v) { impl->region_mode = v; }
bool WasmJitCPU::inline_mutex_fast_paths_enabled() { return inline_mutex_enabled(); }
#ifdef __EMSCRIPTEN_SHARED_MEMORY__
void WasmJitCPU::set_inline_mutex_table(vita3k::wasmjit::MtLwMutexTable *table) noexcept {
#else
void WasmJitCPU::set_inline_mutex_table(vita3k::wasmjit::InlineMutexTable *table) noexcept {
#endif
    impl->state.mutex_table = inline_mutex_enabled() ? reinterpret_cast<uintptr_t>(table) : 0;
}
const std::string &WasmJitCPU::get_last_error() const { return impl->error; }
uint32_t WasmJitCPU::get_fault_address() const { return impl->state.fault_address; }
bool WasmJitCPU::get_fault_write() const { return impl->state.fault_write != 0; }
uint64_t WasmJitCPU::instructions_executed() const {
    return impl->counter_reader()(impl->executed);
}
double WasmJitCPU::run_ms() const { return impl->run_js_ms; }
void WasmJitCPU::set_aot_enabled(bool enabled) { impl->aot_enabled = enabled; }
void WasmJitCPU::disable_aot() { g_aot_disabled = true; }
uint64_t WasmJitCPU::compiled_blocks() const { return impl->compiled; }
uint64_t WasmJitCPU::regions_formed() const { return impl->regions; }
// AOT-1: install the entry closure before first execution. Mirrors the
// execute_regions() entry setup (dispatch install + map publish) and shares
// its ensure_region() form/emit/install path, but executes no guest code.
WasmJitCPU::PrecompileResult WasmJitCPU::precompile_region() {
    PrecompileResult out{};
    out.entry_pc = impl->state.regs[15];
    const auto loc = Dynarmic::A32::LocationDescriptor{impl->state.regs[15],
        Dynarmic::A32::PSR{impl->state.cpsr}, Dynarmic::A32::FPSCR{impl->state.fpscr}};
    const uint64_t key = loc.UniqueHash();
    if (!impl->dispatch_installed) {
        vita3k_jit_table_ensure();
        const auto dbytes = vita3k::wasmjit::emit_dispatch();
        if (dbytes.empty()) {
            out.error = "dispatch emission rejected";
            return out;
        }
        if (vita3k_jit_install_dispatch(dbytes.data(), dbytes.size()) < 0) {
            out.error = "browser rejected dispatch Wasm";
            return out;
        }
        impl->dispatch_installed = true;
    }
    const auto cached = impl->region_cache.find(key);
    if (cached != impl->region_cache.end()) {
        if (!dispatch_map_insert(impl->core, key,
                static_cast<uint32_t>(cached->second.table_index))) {
            out.error = "region map full";
            return out;
        }
        out.ok = true;
        out.cache_hit = true;
        out.blocks = cached->second.region->blocks.size();
        out.ticks = cached->second.region->total_ticks;
        return out;
    }
    Impl::RegionBuildStats build{};
    const auto found = impl->ensure_region(impl->state.regs[15], key, &build);
    if (found == impl->region_cache.end()) {
        out.error = impl->error; // ensure_region already reported loudly.
        return out;
    }
    if (!dispatch_map_insert(impl->core, key,
            static_cast<uint32_t>(found->second.table_index))) {
        out.error = "region map full";
        return out;
    }
    out.ok = true;
    out.blocks = build.blocks;
    out.ticks = build.ticks;
    out.wasm_bytes = build.wasm_bytes;
    out.emit_ms = build.emit_ms;
    out.install_ms = build.install_ms;
    return out;
}
uint64_t WasmJitCPU::cache_hits() const { return impl->counter_reader()(impl->hits); }
uint64_t WasmJitCPU::invalidated_blocks() const { return impl->invalidated; }
std::string WasmJitCPU::get_profile() const {
    const auto read = impl->counter_reader();
    char buffer[1344];
    std::snprintf(buffer, sizeof(buffer),
        "emit_ms=%.1f install_ms=%.1f run_js_ms=%.1f js_calls=%llu misses=%llu "
        "svc_exits=%llu blocks=%llu mem_reads=%llu mem_writes=%llu "
        "regions=%llu region_misses=%llu smc_exits=%llu budget_exits=%llu dispatches=%llu "
        "fast_reads=%llu fast_writes=%llu slow_unmapped=%llu slow_perms=%llu "
        "slow_cross=%llu slow_code=%llu slow_other=%llu "
        "tx_wasm=%llu host_miss=%llu promote_flags=%u promote_accounting=%u "
        "mutex_take=%llu mutex_release=%llu mutex_fallback=%llu "
        "host_entries=%llu post_hle_entries=%llu version_syncs=%llu version_bumps=%llu "
        "entry_scanned=%llu entry_evicted=%llu select_checks=%llu select_stale=%llu "
        "capacity_evictions=%llu revalidate_ms=%.1f cache_limit=%zu "
        "aot=%d aot_calls=%llu aot_entry_misses=%llu aot_invalidated=%llu aot_retired_pages=%llu",
        double(impl->emit_ms), double(impl->install_ms), double(impl->run_js_ms),
        (unsigned long long)read(impl->js_calls), (unsigned long long)impl->misses,
        (unsigned long long)read(impl->svc_exits), (unsigned long long)impl->compiled,
        (unsigned long long)g_mem_reads, (unsigned long long)g_mem_writes,
        (unsigned long long)impl->regions, (unsigned long long)impl->region_misses,
        (unsigned long long)read(impl->smc_exits), (unsigned long long)read(impl->budget_exits),
        (unsigned long long)read(impl->dispatches),
        (unsigned long long)g_mem_fast_reads, (unsigned long long)g_mem_fast_writes,
        (unsigned long long)g_mem_slow_unmapped, (unsigned long long)g_mem_slow_perms,
        (unsigned long long)g_mem_slow_cross_page, (unsigned long long)g_mem_slow_code_page,
        (unsigned long long)g_mem_slow_other,
        (unsigned long long)read(impl->tx_wasm), (unsigned long long)read(impl->host_miss),
        unsigned(impl->region_options.promote_flags), unsigned(impl->region_options.promote_accounting),
        (unsigned long long)read(impl->mutex_fast_take), (unsigned long long)read(impl->mutex_fast_release),
        (unsigned long long)read(impl->mutex_fast_fallback),
        (unsigned long long)read(impl->host_entries), (unsigned long long)read(impl->post_hle_entries),
        (unsigned long long)read(impl->version_syncs), (unsigned long long)read(impl->version_bumps),
        (unsigned long long)read(impl->entry_scanned), (unsigned long long)read(impl->entry_evicted),
        (unsigned long long)read(impl->select_checks), (unsigned long long)read(impl->select_stale),
        (unsigned long long)impl->capacity_evictions, double(impl->revalidate_ms),
        region_cache_limit(),
        g_aot_loaded ? (g_aot_disabled ? -1 : 1) : 0,
        (unsigned long long)read(impl->aot_calls), (unsigned long long)read(impl->aot_entry_misses),
        (unsigned long long)g_aot_invalidated,
        (unsigned long long)g_aot_retired_pages);
    return buffer;
}

WasmJitCPU::PumpCounters WasmJitCPU::pump_counters() const {
    const auto read = impl->counter_reader();
    PumpCounters out{};
    out.host_entries = read(impl->host_entries);
    out.post_hle_entries = read(impl->post_hle_entries);
    out.version_syncs = read(impl->version_syncs);
    out.version_bumps = read(impl->version_bumps);
    out.entry_scanned = read(impl->entry_scanned);
    out.entry_evicted = read(impl->entry_evicted);
    out.select_checks = read(impl->select_checks);
    out.select_stale = read(impl->select_stale);
    out.capacity_evictions = impl->capacity_evictions;
    out.js_calls = read(impl->js_calls);
    out.host_miss = read(impl->host_miss);
    out.tx_wasm = read(impl->tx_wasm);
    return out;
}
