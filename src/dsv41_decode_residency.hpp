// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// DeepSeek-V4.1 decode / verify / draft expert residency: where a routed expert that is not in a persistent VRAM slot
// goes for one MoE wave. Index bookkeeping only (no device, no I/O); DeepseekV41Model::ensure_resident() turns the
// plan into copies. The data never changes with the plan, so the model output does not depend on it.
//
// A pool keeps three places for an expert: persistent VRAM slots (MoeHostTier `vram`), host RAM slots (`host`,
// exclusive with the persistent slots) and the checkpoint. On top of them a pool has probation slots: slab slots past
// the persistent ones that no index maps. A probation slot holds an expert for one epoch (one MoE wave group of one
// layer), and the next epoch reuses it.
//
// Why: before this, every RAM-tier hit took a persistent slot. That evicted a resident, which then moved to the host
// tier: one VRAM -> VRAM staging copy plus one VRAM -> RAM copy of a whole expert per hit, queued on the copy engine in
// front of the next layer's loads. A hit that streams into a probation slot costs the RAM -> VRAM copy alone and keeps
// its host copy.
//
// XE_DSV41_DEC_PROMOTE (N):
//   1        every RAM-tier hit takes a persistent slot, and a displaced resident always replaces the host tier's
//            coldest entry (the behaviour before probation slots; none are reserved)
//   2..16    default 2. A RAM-tier hit takes a persistent slot when one is free, or when the expert has N or more
//            hits in the decayed frequency table and a scanned resident has at least N - 1 fewer (N = 2: strictly
//            fewer). Otherwise it streams. A larger N swaps less: fewer demote copies, slower adoption of a newly
//            hot expert.
//   0        a RAM-tier hit only ever takes a free persistent slot; it never displaces a resident.
// With N != 1 a displaced resident moves to the host tier only into a free slot or over an entry that is not hotter.
// When every probation slot of the epoch is taken, the hit takes a persistent slot as with N = 1.
// A checkpoint (cold) miss always takes a persistent slot: its bytes exist nowhere else in memory.
#include "qwen4_moe_tiers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

inline constexpr int kDsv41DecPromoteDefault = 2;
inline constexpr int kDsv41DecPromoteMax = 16;
// Probation slots of a pool sized from free VRAM. A wave streams at most rows * top_k experts; the measured verify
// step (3 rows) has under one RAM-tier hit per layer on average.
inline constexpr int kDsv41DecProbSlots = 24;

// Decimal digits giving a whole number in [lo, hi] (0 <= lo), or `def` when the variable is unset or empty. Fails
// closed on anything else, including a sign or surrounding blanks.
inline int dsv41_parse_env_int(const char* name, const char* value, int def, int lo, int hi) {
    if (!value || !*value) return def;
    char* end = nullptr;
    const bool digits = value[0] >= '0' && value[0] <= '9';
    const long v = digits ? std::strtol(value, &end, 10) : 0;
    if (!digits || *end != '\0' || v < lo || v > hi)
        throw std::runtime_error(std::string("Fail-closed: ") + name + " must be a whole number in [" + std::to_string(lo) +
                                 ", " + std::to_string(hi) + "] (got '" + value + "')");
    return (int)v;
}

inline int dsv41_parse_dec_promote(const char* value) {
    return dsv41_parse_env_int("XE_DSV41_DEC_PROMOTE", value, kDsv41DecPromoteDefault, 0, kDsv41DecPromoteMax);
}

// Probation slots for a pool of `pool_slots` slab slots that offloads to a host tier.
//   carve:  the pool was sized from free VRAM; the probation slots come out of pool_slots (at most one eighth).
//   !carve: the slot count was forced; the probation slots are added on top (half the pool, at least one).
inline int dsv41_probation_slots(int pool_slots, bool carve, int promote_min) {
    if (promote_min == 1 || pool_slots < 2) return 0;
    if (carve) return std::min(kDsv41DecProbSlots, pool_slots / 8);
    return std::clamp(pool_slots / 2, 1, kDsv41DecProbSlots);
}

// Slab slots [first, first + size) handed out once per epoch, in order.
// Safe reuse across epochs rests on two facts of the caller: the compute list has finished every kernel of the
// previous epoch before this one plans (router wait), and the copy engine runs its copies in order.
class Dsv41ProbationSlots {
public:
    void configure(int first_slot, int n_slots) {
        if (first_slot < 0 || n_slots < 0) throw std::invalid_argument("Dsv41ProbationSlots: negative range");
        first_ = first_slot;
        n_ = n_slots;
        reset();
    }
    void reset() { used_ = 0; epoch_ = 0; }
    int first() const { return first_; }
    int size() const { return n_; }
    int used(uint64_t epoch) const { return epoch == epoch_ ? used_ : 0; }
    // Next free probation slot of `epoch`, or -1 when the epoch already holds every one.
    int take(uint64_t epoch) {
        if (epoch != epoch_) { epoch_ = epoch; used_ = 0; }
        if (used_ >= n_) return -1;
        return first_ + used_++;
    }

private:
    int first_ = 0, n_ = 0, used_ = 0;
    uint64_t epoch_ = 0;
};

struct Dsv41DecodePolicy {
    int promote_min = kDsv41DecPromoteDefault;   // XE_DSV41_DEC_PROMOTE
    int scan = 256;                              // LRU window of the persistent-slot victim scan (host tier: 2 * scan)
    uint64_t decay = 32768;                      // MoeHostTier::note_hit decay interval
};

struct Dsv41MissPlan {
    enum class Src : uint8_t { Cold, HostPromote, HostStream };
    Src src = Src::Cold;
    int slot = -1;          // slab slot the wave reads the expert from: persistent, or probation (HostStream)
    int host_src = -1;      // host slot that holds the expert's bytes (HostPromote, HostStream)
    int evicted_key = -1;   // resident displaced from `slot` (-1: the slot was free, or a probation slot)
    int demote_to = -1;     // host slot the displaced resident's bytes move to (-1: no copy)
};

struct Dsv41DecodeCounters {
    uint64_t stream = 0;        // RAM-tier hits streamed into a probation slot
    uint64_t promote = 0;       // RAM-tier hits that took a persistent slot
    uint64_t cold = 0;          // checkpoint reads
    uint64_t demote = 0;        // displaced residents copied to the host tier
    uint64_t demote_skip = 0;   // displaced residents dropped: no host tier, or it holds only hotter experts
    uint64_t prob_full = 0;     // RAM-tier hits that found every probation slot of the epoch taken
};

// Per-pool decode residency state.
struct Dsv41DecodeResidency {
    Dsv41DecodePolicy pol;
    Dsv41ProbationSlots prob;
    Dsv41DecodeCounters n;
    // One entry per key, all 1. As the frequency table of MoeHostTier::take_victim_lfu with max_victim_freq 0 it makes
    // the scan return a free slot or nothing.
    std::vector<uint16_t> never_evict;

    void configure(int n_keys, int first_prob_slot, int n_prob_slots, const Dsv41DecodePolicy& policy) {
        pol = policy;
        prob.configure(first_prob_slot, n_prob_slots);
        never_evict.assign((size_t)n_keys, 1u);
        n = Dsv41DecodeCounters{};
    }
};

// Plans one decode / verify / draft wave: keys[0..n) are the wave's experts that are not in a persistent slot, in wave
// order. Updates both indexes and fills out[i] for keys[i]. Throws when every persistent slot is pinned by this epoch
// (the caller resets its caches, as for any failed load).
//   - Every pending host hit is pinned before any slot is taken, so an earlier miss of the wave cannot evict it.
//   - Persistent slots taken here are pinned for `epoch`; a probation slot is unique within `epoch`.
//   - A streamed expert keeps its host slot (touched, pinned for the epoch) and takes no persistent slot.
inline void dsv41_plan_decode_misses(MoeHostTier& vram, MoeHostTier* host, Dsv41DecodeResidency& st, const int* keys,
                                     size_t n, uint64_t epoch, std::vector<Dsv41MissPlan>& out) {
    const Dsv41DecodePolicy& pol = st.pol;
    const bool legacy = pol.promote_min == 1;
    out.assign(n, Dsv41MissPlan{});
    if (host) {
        for (size_t i = 0; i < n; ++i) {
            const int hs = host->lookup(keys[i]);
            if (hs >= 0) {
                host->pin(hs, epoch);
                out[i].host_src = hs;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const int key = keys[i];
        Dsv41MissPlan& p = out[i];
        const int hs = p.host_src;
        int vs = -1, ev = -1;
        if (hs >= 0 && !legacy) {
            const uint32_t f = std::min<uint32_t>(65000u, (uint32_t)vram.hit_freq(key) + 1u);   // counts this hit
            if (pol.promote_min >= 2 && f >= (uint32_t)pol.promote_min)
                vs = vram.take_victim_lfu(epoch, pol.scan, &ev, nullptr, (uint16_t)(f - (uint32_t)(pol.promote_min - 1)));
            else
                vs = vram.take_victim_lfu(epoch, 1, &ev, &st.never_evict, 0u);
            if (vs < 0) {
                const int ps = st.prob.take(epoch);
                if (ps >= 0) {
                    vram.note_hit(key, pol.decay);
                    host->touch(hs);
                    p.src = Dsv41MissPlan::Src::HostStream;
                    p.slot = ps;
                    ++st.n.stream;
                    continue;
                }
                ++st.n.prob_full;
            }
        }
        if (vs < 0) vs = vram.take_victim_lfu(epoch, pol.scan, &ev);
        if (vs < 0) throw std::runtime_error("Fail-closed: every VRAM expert slot is pinned by this wave");
        vram.assign(vs, key);
        vram.pin(vs, epoch);
        vram.note_hit(key, pol.decay);
        p.slot = vs;
        p.evicted_key = ev;
        if (hs >= 0) {
            host->evict_key(key);   // the freed host slot stays pinned for this epoch: the promote still reads it
            p.src = Dsv41MissPlan::Src::HostPromote;
            ++st.n.promote;
        } else {
            p.src = Dsv41MissPlan::Src::Cold;
            ++st.n.cold;
        }
        if (ev < 0) continue;
        if (host && host->lookup(ev) >= 0) continue;   // the host tier already holds the displaced resident
        int hd = -1;
        if (host) {
            const uint16_t max_vf = legacy ? (uint16_t)65535u : vram.hit_freq(ev);
            hd = host->take_victim_lfu(epoch, 2 * pol.scan, nullptr, &vram.freq_table(), max_vf);
        }
        if (hd >= 0) {
            host->assign(hd, ev);
            host->pin(hd, epoch);
            p.demote_to = hd;
            ++st.n.demote;
        } else {
            ++st.n.demote_skip;
        }
    }
}

// Decode-loop accounting from the three calls a pipeline sees: a decode or verify call, the rollback after a verify,
// and the next call. No device work.
class Dsv41DecodeSteps {
public:
    // One decode (rows == 1) or verify (rows == 1 + drafted tokens) call starting at start_pos.
    void begin_step(int start_pos, int rows) {
        settle();
        ++steps_;
        drafted_ += (uint64_t)std::max(0, rows - 1);
        pend_pos_ = start_pos;
        pend_rows_ = rows;
    }
    // rollback(keep_pos) after the pending verify: rows [start_pos, keep_pos) stay.
    void commit(int keep_pos) {
        if (pend_rows_ == 0) return;
        const int kept = std::clamp(keep_pos - pend_pos_, 0, pend_rows_);
        emitted_ += (uint64_t)kept;
        accepted_ += (uint64_t)std::max(0, kept - 1);
        pend_rows_ = 0;
    }
    // A pending step that saw no rollback kept every row.
    void settle() {
        if (pend_rows_ == 0) return;
        emitted_ += (uint64_t)pend_rows_;
        accepted_ += (uint64_t)(pend_rows_ - 1);
        pend_rows_ = 0;
    }
    void reset() { *this = Dsv41DecodeSteps{}; }
    uint64_t steps() const { return steps_; }
    uint64_t emitted() const { return emitted_; }     // tokens kept by settled steps
    uint64_t drafted() const { return drafted_; }
    uint64_t accepted() const { return accepted_; }   // drafted tokens kept by settled steps
    double avg_k() const { return steps_ ? (double)drafted_ / (double)steps_ : 0.0; }
    double acc_rate() const {
        const uint64_t settled = drafted_ - (uint64_t)std::max(0, pend_rows_ - 1);
        return settled ? (double)accepted_ / (double)settled : 0.0;
    }

private:
    uint64_t steps_ = 0, emitted_ = 0, drafted_ = 0, accepted_ = 0;
    int pend_pos_ = 0, pend_rows_ = 0;
};

// Decode-loop counters of one pipeline stage since construction: decode and verify stage calls, plus the expert
// residency of every non-prefill MoE call (decode, verify, DSpark draft). Counted on the host with no added device
// sync, so the async router wait and the copy-engine overlap stay as they are (unlike XE_DSV41_PROF=1).
struct DsDecodeStageStats {
    uint64_t calls = 0, rows = 0;             // decode + verify stage calls and their rows
    uint64_t l1_hits = 0;                     // experts found in a persistent VRAM slot
    uint64_t l2_stream = 0, l2_prom = 0;      // RAM-tier hits: streamed into a probation slot / given a persistent slot
    uint64_t nvme_cold = 0;                   // checkpoint reads
    uint64_t demotes = 0, demote_skips = 0;   // displaced residents copied to RAM / dropped
    uint64_t prob_full = 0;                   // RAM-tier hits that found no free probation slot
    double resid_ms = 0;                      // host time inside ensure_resident (planning, NVMe waits, queueing)
    double call_ms = 0;                       // host time of the stage calls

    DsDecodeStageStats& operator+=(const DsDecodeStageStats& o) {
        calls += o.calls; rows += o.rows; l1_hits += o.l1_hits; l2_stream += o.l2_stream; l2_prom += o.l2_prom;
        nvme_cold += o.nvme_cold; demotes += o.demotes; demote_skips += o.demote_skips; prob_full += o.prob_full;
        resid_ms += o.resid_ms; call_ms += o.call_ms;
        return *this;
    }
    // Counters gained since `base` (an earlier copy of the same stage's counters).
    DsDecodeStageStats since(const DsDecodeStageStats& base) const {
        DsDecodeStageStats d = *this;
        d.calls -= base.calls; d.rows -= base.rows; d.l1_hits -= base.l1_hits; d.l2_stream -= base.l2_stream;
        d.l2_prom -= base.l2_prom; d.nvme_cold -= base.nvme_cold; d.demotes -= base.demotes;
        d.demote_skips -= base.demote_skips; d.prob_full -= base.prob_full;
        d.resid_ms -= base.resid_ms; d.call_ms -= base.call_ms;
        return d;
    }
};

// "l1_hits=.. l2_stream=.. l2_prom=.. nvme_cold=.. demotes=.. demote_skips=.. prob_full=.. resid_ms=.."
inline std::string dsv41_format_stage_stats(const DsDecodeStageStats& d) {
    char b[256];
    std::snprintf(b, sizeof(b), "l1_hits=%llu l2_stream=%llu l2_prom=%llu nvme_cold=%llu demotes=%llu demote_skips=%llu "
                  "prob_full=%llu resid_ms=%.1f",
                  (unsigned long long)d.l1_hits, (unsigned long long)d.l2_stream, (unsigned long long)d.l2_prom,
                  (unsigned long long)d.nvme_cold, (unsigned long long)d.demotes, (unsigned long long)d.demote_skips,
                  (unsigned long long)d.prob_full, d.resid_ms);
    return b;
}

// The XE_DSV41_DEC_STATS=1 line body: the decode loop of one generation, the residency of every stage summed, then
// each stage. step_ms is the wall time of the counted decode / verify calls (drafting and sampling are outside it).
inline std::string dsv41_format_dec_stats(const Dsv41DecodeSteps& steps, double step_ms,
                                          const std::vector<DsDecodeStageStats>& stages) {
    DsDecodeStageStats sum;
    for (const auto& d : stages) sum += d;
    char b[256];
    const double n = steps.steps() ? (double)steps.steps() : 1.0;
    std::snprintf(b, sizeof(b), "steps=%llu emitted_tok=%llu avg_k=%.2f acc_rate=%.3f tok_per_step=%.2f step_ms=%.2f | ",
                  (unsigned long long)steps.steps(), (unsigned long long)steps.emitted(), steps.avg_k(), steps.acc_rate(),
                  (double)steps.emitted() / n, step_ms / n);
    std::string s = b + dsv41_format_stage_stats(sum);
    for (size_t k = 0; stages.size() > 1 && k < stages.size(); ++k)
        s += " | st" + std::to_string(k) + ": " + dsv41_format_stage_stats(stages[k]);
    return s;
}

} // namespace xe2
