// Fuzz the light API's model loader: an optimized .nb model (naive-buffer header + flatbuffers
// ProgramDesc + params) loaded with MobileConfig::set_model_from_file, then predictor
// construction (program build, op attach / InferShape) and one Run().
//
// Why the file API and not set_model_from_buffer: the in-memory loader reads through
// CharBufferReader::Read (lite/core/model/base/io.cc:72), which has no bounds check, so every
// input shorter than the 26-byte .nb header is a heap-buffer-overflow. libFuzzer stops on that
// before it can explore anything. The file loader (BinaryFileReader::Read, io.cc:52) checks each
// fread and throws, and then runs the same LoadModelFbs* program/params parsing. .nb files are
// how models are normally shipped, so this is the main untrusted-input path.
//
// Malformed models are rejected by Paddle-Lite with a PaddleLiteException (LITE_WITH_EXCEPTION=ON,
// LITE_WITH_LOG=OFF), which is the library's documented error path, so it is caught here.
// State: the model file is a fresh mkstemp() file in $TMPDIR per input, removed afterwards.
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#include "paddle_api.h"

using namespace paddle::lite_api;  // NOLINT

static void RunModelFile(const std::string& path) {
  MobileConfig cfg;
  cfg.set_model_from_file(path);
  cfg.set_threads(1);
  try {
    auto pred = CreatePaddlePredictor<MobileConfig>(cfg);
    if (!pred) return;
    // Give every input a small tensor so Run() executes the kernels.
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

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  const char* tmp = getenv("TMPDIR");
  std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/fuzz_light_model.XXXXXX";
  std::vector<char> tmpl(path.begin(), path.end());
  tmpl.push_back('\0');
  int fd = mkstemp(tmpl.data());
  if (fd < 0) abort();
  size_t off = 0;
  while (off < size) {
    ssize_t n = write(fd, data + off, size - off);
    if (n <= 0) abort();
    off += static_cast<size_t>(n);
  }
  close(fd);
  RunModelFile(tmpl.data());
  unlink(tmpl.data());
  return 0;
}
