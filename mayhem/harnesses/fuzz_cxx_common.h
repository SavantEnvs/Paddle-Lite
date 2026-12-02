// Shared by the CxxConfig (full API) harnesses: load a protobuf Paddle model (program + combined
// params) from memory, let the optimizer pick x86/host kernels, and run it once.
#pragma once
#include <cstdint>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#include "paddle_api.h"

namespace mayhem_fuzz {
using namespace paddle::lite_api;  // NOLINT

inline void RunCxx(const std::string& model, const std::string& params) {
  CxxConfig cfg;
  cfg.set_model_buffer(model.data(), model.size(), params.data(), params.size());
  cfg.set_valid_places({Place{TARGET(kX86), PRECISION(kFloat)},
                        Place{TARGET(kHost), PRECISION(kFloat)}});
  cfg.set_threads(1);
  try {
    auto pred = CreatePaddlePredictor<CxxConfig>(cfg);
    if (!pred) return;
    auto names = pred->GetInputNames();
    for (size_t i = 0; i < names.size() && i < 4; ++i) {
      auto t = pred->GetInput(static_cast<int>(i));
      t->Resize({1, 4});
      float* p = t->mutable_data<float>();
      for (int k = 0; k < 4; ++k) p[k] = static_cast<float>(k + 1);
    }
    pred->Run();
  } catch (const std::exception&) {
  }
}
}  // namespace mayhem_fuzz
