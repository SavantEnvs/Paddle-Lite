// Fuzz the full API's protobuf model path: input = u32 little-endian length L, then L bytes of
// __model__ (ProgramDesc protobuf), then the rest as the combined params buffer.
#include "fuzz_cxx_common.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 4) return -1;
  uint32_t l;
  std::memcpy(&l, data, 4);
  data += 4;
  size -= 4;
  if (l > size) l = static_cast<uint32_t>(size);
  std::string model(reinterpret_cast<const char*>(data), l);
  std::string params(reinterpret_cast<const char*>(data) + l, size - l);
  mayhem_fuzz::RunCxx(model, params);
  return 0;
}
