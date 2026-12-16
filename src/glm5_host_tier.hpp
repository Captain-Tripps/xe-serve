// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Host RAM expert-tier residency policy for glm5_next (host only: the CPU suite exercises the same
// decisions the engine makes, tests/test_glm5_warroom_cpu.cpp).
//
// Inclusive (default, XE_GLM5_INCLUSIVE_HOST=1): a promoted host expert keeps its host copy, so the host
// tier is a superset of VRAM. Evicting a VRAM victim that already has a host copy needs no D2H transfer;
// only a VRAM-only victim (no host copy) is demoted over BCS. Exclusive (XE_GLM5_INCLUSIVE_HOST=0) keeps
// the legacy behavior: promotion erases the host entry and every later eviction pays a D2H demotion.
#include <stdexcept>
#include <string>

namespace xe2 {

inline bool glm5_parse_inclusive_host(const char* v) {
    if (v == nullptr || v[0] == '\0') return true;
    const std::string s(v);
    if (s == "1") return true;
    if (s == "0") return false;
    throw std::runtime_error("Fail-closed: XE_GLM5_INCLUSIVE_HOST must be 0 or 1 (got '" + s + "')");
}

struct Glm5HostTierPolicy {
    bool inclusive = true;

    explicit Glm5HostTierPolicy(bool inc = true) : inclusive(inc) {}

    // Inclusive promotion leaves the host slot mapped and occupied.
    bool erase_host_on_promote() const { return !inclusive; }

    // A VRAM eviction needs a D2H demotion only when the victim has no host copy yet.
    bool demote_on_evict(bool victim_has_host_copy) const { return !victim_has_host_copy; }
};

} // namespace xe2
