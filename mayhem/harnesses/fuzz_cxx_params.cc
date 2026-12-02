// Fuzz the combined-params deserializer (LoadCombinedParamsPb / TensorFromStream) behind a fixed,
// valid program: y = elementwise_add(x, w) with persistable w[4]. The whole input is the params
// buffer, so every input gets past ProgramDesc parsing.
#include "fuzz_cxx_common.h"
#include "tiny_model.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  static const std::string model = mayhem_fuzz::TinyAddProgram();
  mayhem_fuzz::RunCxx(model, std::string(reinterpret_cast<const char*>(data), size));
  return 0;
}
