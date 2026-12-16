// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host RAM expert-tier residency policy for glm5_next (host only: the CPU suite exercises the same
// decisions the engine makes, tests/test_glm5_warroom_cpu.cpp).
//
// Auto (default, XE_GLM5_INCLUSIVE_HOST=auto): uses inclusive mode only when the configured host RAM
// budget can hold all routed experts for the stage (VRAM union RAM stays 100% with zero NVMe spills
// and zero VRAM->RAM D2H demotions). On tighter RAM hosts (e.g. 60 GiB where VRAM + RAM == total),
// auto selects exclusive mode so VRAM experts are not duplicated in RAM and NVMe stays at zero reads.
// Explicit 1 forces inclusive; explicit 0 forces exclusive.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace xe2 {

enum class Glm5HostTierMode {
    Auto = 0,
    Exclusive = 1,
    Inclusive = 2,
};

inline Glm5HostTierMode glm5_parse_inclusive_host_mode(const char* v) {
    if (v == nullptr || v[0] == '\0') return Glm5HostTierMode::Auto;
    const std::string s(v);
    if (s == "auto") return Glm5HostTierMode::Auto;
    if (s == "1") return Glm5HostTierMode::Inclusive;
    if (s == "0") return Glm5HostTierMode::Exclusive;
    throw std::runtime_error("Fail-closed: XE_GLM5_INCLUSIVE_HOST must be auto, 0 or 1 (got '" + s + "')");
}

inline bool glm5_resolve_inclusive_host(Glm5HostTierMode mode, uint64_t host_budget_slots,
                                        uint64_t total_stage_experts) {
    if (mode == Glm5HostTierMode::Inclusive) return true;
    if (mode == Glm5HostTierMode::Exclusive) return false;
    return total_stage_experts > 0 && host_budget_slots >= total_stage_experts;
}

inline int glm5_host_need_slots(bool inclusive, int total_stage_experts, int vram_slots) {
    if (inclusive) return std::max(0, total_stage_experts);
    return std::max(0, total_stage_experts - vram_slots);
}

struct Glm5HostTierPolicy {
    bool inclusive = false;

    explicit Glm5HostTierPolicy(bool inc = false) : inclusive(inc) {}

    // Inclusive promotion leaves the host slot mapped and occupied.
    bool erase_host_on_promote() const { return !inclusive; }

    // A VRAM eviction needs a D2H demotion only when the victim has no host copy yet.
    bool demote_on_evict(bool victim_has_host_copy) const { return !victim_has_host_copy; }
};

} // namespace xe2
