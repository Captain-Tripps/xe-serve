// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include "sampling_params.hpp"
#include "structured_output.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace xe2 {

// A compact, request-local exact form of the sampler's penalty and OpenAI logit-bias state.
// It never folds a finite penalty into the [-100] veto rule: hard vetoes come only from an
// explicit bias <= -100 or the separate suppressed-token marker.
class GpuLogitFilterPlan {
public:
    static constexpr int kMaxSparseItems = 4096;
    struct Item { int32_t id; float rep_penalty = 1.0f; float add_bias = -0.0f; int count = 0; bool biased = false; };
private:
    int vocab_, capacity_, window_, suppressed_;
    float rep_, presence_, frequency_;
    std::vector<int16_t> index_;
    std::vector<Item> items_;
    std::vector<int> recent_;
    size_t oldest_ = 0;
    bool fits_ = true;
    bool counts() const { return presence_ != 0 || frequency_ != 0; }
    Item* ensure(int id) {
        if (id < 0 || id >= vocab_ || !fits_) return nullptr;
        auto& slot = index_[id];
        if (slot >= 0) return &items_[slot];
        if ((int)items_.size() == capacity_) { fits_ = false; return nullptr; }
        slot = static_cast<int16_t>(items_.size());
        items_.push_back({id});
        return &items_.back();
    }
    void evict(int id) {
        if (id < 0 || id >= vocab_ || index_.empty()) return;
        const int pos = index_[id];
        if (pos < 0) return;
        auto& item = items_[pos];
        if (--item.count || item.biased || rep_ != 1.0f) return;
        item = items_.back();
        index_[item.id] = static_cast<int16_t>(pos);
        items_.pop_back();
        index_[id] = -1;
    }
public:
    GpuLogitFilterPlan(const SamplingParams& p, int vocab_size, std::span<const int> prompt = {},
                       int max_sparse_items = kMaxSparseItems)
        : vocab_(vocab_size), capacity_(std::clamp(max_sparse_items, 0, kMaxSparseItems)),
          window_(p.penalty_last_n), suppressed_(p.suppressed_token_id), rep_(p.repetition_penalty),
          presence_(p.presence_penalty), frequency_(p.frequency_penalty) {
        if (vocab_ <= 0 || p.logit_bias.size() > SamplingParams::kMaxLogitBias) { fits_ = false; return; }
        if (!p.has_penalties()) return;
        index_.assign(vocab_, -1);
        items_.reserve(std::min(capacity_, vocab_));
        // Never allocate a client-controlled INT_MAX window. Stay exact until storage runs out, then fall back.
        if (counts() && window_ > 0) recent_.reserve(std::min(window_, 1 << 20));
        for (auto [id, bias] : p.logit_bias) if (auto* it = ensure(id)) {
            it->add_bias = bias;
            it->biased = true;
        }
        if (rep_ != 1.0f) for (int id : prompt) if (auto* it = ensure(id)) it->rep_penalty = rep_;
    }
    bool push_generated(int id) {
        if (!fits_ || (!counts() && rep_ == 1.0f)) return fits_;
        if (counts() && window_ > 0) {
            if (recent_.size() < static_cast<size_t>(window_)) {
                if (recent_.size() == recent_.capacity()) {
                    fits_ = false;
                    return false;
                }
                recent_.push_back(id);
            } else {
                evict(recent_[oldest_]);
                recent_[oldest_] = id;
                if (++oldest_ == recent_.size()) oldest_ = 0;
            }
        }
        if (auto* it = ensure(id)) {
            it->rep_penalty = rep_;
            if (counts() && ++it->count > (1 << 24)) fits_ = false; // exact float wire count
        }
        return fits_;
    }
    bool fits() const { return fits_; }
    int vocab_size() const { return vocab_; }
    int suppressed_token_id() const { return suppressed_; }
    std::span<const Item> items() const { return items_; }
    float presence_penalty() const { return presence_; }
    float frequency_penalty() const { return frequency_; }
    float repetition_penalty() const { return rep_; }
    bool vetoes(int id) const {
        return id == suppressed_ || (id >= 0 && id < vocab_ && !index_.empty() && index_[id] >= 0 &&
                                    items_[index_[id]].add_bias <= -100.0f);
    }
};

// Shape validation is total and happens before any CPU or device write. A false return means the
// caller must use its existing CPU path; distinct suppression IDs are irreconcilable.
inline bool gpu_filter_compatible(const GpuLogitFilterPlan& plan, int V, GrammarGpuMaskView m) {
    using Kind = GrammarGpuMaskView::Kind;
    if (!plan.fits() || plan.vocab_size() != V || (m.vocab_size && m.vocab_size != V)) return false;
    if (m.suppressed_token_id >= 0 && plan.suppressed_token_id() >= 0 &&
        m.suppressed_token_id != plan.suppressed_token_id()) return false;
    if (m.kind == Kind::Passthrough) return true;
    if (m.kind == Kind::ForcedSingle && (m.forced_token_id < 0 || m.forced_token_id >= V ||
        plan.vetoes(m.forced_token_id) || m.forced_token_id == m.suppressed_token_id)) return false;
    return m.bitmask_words && m.num_words == 1 + (V - 1) / 32;
}

// Independent CPU oracle for the device path. The arithmetic deliberately mirrors TokenPenaltyState:
// sign-sensitive repetition and count penalties in double, one clamp-and-narrow, then the OpenAI bias
// in float. The neutral unbiased stamp is negative zero and is not added unless explicitly biased here.
inline bool apply_gpu_filter_plan_cpu_ref(float* logits, int V, const GpuLogitFilterPlan& plan,
                                          GrammarGpuMaskView mask = {}) {
    if (!logits || !gpu_filter_compatible(plan, V, mask)) return false;
    constexpr float blocked = -std::numeric_limits<float>::infinity();
    for (const auto& item : plan.items()) {
        float& v = logits[item.id];
        if (item.add_bias <= -100.0f) { v = blocked; continue; }
        if (!std::isfinite(v)) continue;
        double x = v;
        if (item.rep_penalty != 1.0f) x = x > 0.0 ? x / item.rep_penalty : x * item.rep_penalty;
        if (item.count) x -= plan.presence_penalty() + (double)plan.frequency_penalty() * item.count;
        constexpr double limit = std::numeric_limits<float>::max();
        v = static_cast<float>(std::clamp(x, -limit, limit));
        if (item.biased) v += item.add_bias;
    }
    if (mask.kind != GrammarGpuMaskView::Kind::Passthrough)
        for (int i = 0; i < V; ++i) if (!(mask.bitmask_words[i >> 5] & (1u << (i & 31)))) logits[i] = blocked;
    const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
    if (veto >= 0 && veto < V) logits[veto] = blocked;
    return true;
}

// Device-side wrapper. Runtime must outlive the object; the pinned host stamp and device slab are
// persistent runtime allocations rather than per-request temporary DMA buffers. apply() only enqueues
// work: it performs no sync or readback, rejects graph recording, and refuses reuse while an upload may
// still be outstanding. Call after_sync() only after the caller's ordinary immediate-list synchronization
// (for example the existing top-k readback sync). Command-submit failures propagate through Runtime.
template<class Runtime, class Module>
class GpuLogitFilterDevice {
    using Kernel = decltype(std::declval<Runtime&>().try_get_kernel(std::declval<Module>(), ""));
    Runtime& rt_;
    int vocab_;
    Kernel sparse_ = nullptr, mask_ = nullptr;
    std::byte* host_ = nullptr;
    std::byte* device_ = nullptr;
    bool pending_ = false;
public:
    GpuLogitFilterDevice(Runtime& rt, Module mod_xe2_256, std::type_identity_t<Module> mod_xe2_128, int vocab_size)
        : rt_(rt), vocab_(vocab_size) {
        for (auto mod_xe2_cand : {mod_xe2_128, mod_xe2_256}) {
            if (!mod_xe2_cand) continue;
            sparse_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_sparse_penalties_f32");
            mask_ = rt_.try_get_kernel(mod_xe2_cand, "xe2_logit_bitmask_f32");
            if (sparse_ && mask_) break;
        }
        if (!sparse_ || !mask_ || vocab_ <= 0) return;
        const size_t bytes = 12u * (GpuLogitFilterPlan::kMaxSparseItems + 1) + 4u * (1 + (vocab_ - 1) / 32);
        host_ = static_cast<std::byte*>(rt_.alloc_host(bytes));
        device_ = static_cast<std::byte*>(rt_.alloc_device(bytes));
    }
    GpuLogitFilterDevice(const GpuLogitFilterDevice&) = delete;
    GpuLogitFilterDevice& operator=(const GpuLogitFilterDevice&) = delete;
    bool available() const { return device_ != nullptr; }
    // Only after the caller's normal immediate-list sync, e.g. for top-k readback.
    void after_sync() { pending_ = false; }
    bool apply(void* logits, int row_stride, int row, const GpuLogitFilterPlan& plan, GrammarGpuMaskView mask = {}) {
        if (!available() || pending_ || !logits || row < 0 || row_stride < vocab_ ||
            rt_.active_cl_ != rt_.cmdlist_ || !gpu_filter_compatible(plan, vocab_, mask)) return false;
        const bool bits = mask.kind != GrammarGpuMaskView::Kind::Passthrough;
        const int veto = mask.suppressed_token_id >= 0 ? mask.suppressed_token_id : plan.suppressed_token_id();
        const int n = static_cast<int>(plan.items().size());
        auto* ids = reinterpret_cast<int32_t*>(host_);
        auto* adds = reinterpret_cast<float*>(host_ + 4 * n);
        auto* reps = reinterpret_cast<float*>(host_ + 8 * n);
        bool counted = false;
        for (int i = 0; i < n; ++i) {
            const auto& t = plan.items()[i];
            ids[i] = t.id;
            adds[i] = t.add_bias;
            reps[i] = t.count ? -static_cast<float>(t.count) : t.rep_penalty;
            counted |= t.count != 0;
        }
        if (counted) {
            // Negative rep lanes carry -count; only counted rows need the three shared scalars.
            reps[n] = plan.repetition_penalty();
            reps[n + 1] = plan.presence_penalty();
            reps[n + 2] = plan.frequency_penalty();
        }
        const size_t offset = 12u * (n + counted);
        const size_t mask_bytes = bits ? 4u * mask.num_words : 0;
        if (bits) std::memcpy(host_ + offset, mask.bitmask_words, mask_bytes);
        if (offset + mask_bytes) {
            pending_ = true;
            rt_.h2d(device_, host_, offset + mask_bytes);
        }
        if (n) rt_.launch(sparse_, (n + 127) / 128, 1, 1, 128, 1, 1,
                         logits, device_, device_ + 8 * n, device_ + 4 * n, n, vocab_, row_stride, row);
        if (bits || (veto >= 0 && veto < vocab_))
            rt_.launch(mask_, bits ? (uint32_t(vocab_) + 127) / 128 : 1u, 1, 1, 128, 1, 1,
                       logits, bits ? device_ + offset : device_, vocab_, veto, int(bits), row_stride, row);
        return true;
    }
};

} // namespace xe2
