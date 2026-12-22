// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once

#include <fstream>
#include <string>

namespace xe2 {

inline std::string l0_select_spv_path(const std::string& kernel_dir, const std::string& stem,
                                      const std::string& arch_tag) {
    if (arch_tag == "acm_g10") {
        const std::string arch_spv = kernel_dir + "/" + stem + "_" + arch_tag + ".spv";
        if (std::ifstream(arch_spv, std::ios::binary).good()) return arch_spv;
    }
    return kernel_dir + "/" + stem + ".spv";
}

} // namespace xe2
