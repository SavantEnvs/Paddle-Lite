// Known-answer oracle for Paddle-Lite's model loaders and x86 kernels.
//   1. full API: protobuf program y = x + w (w = [10,20,30,40]) from memory, x = [1,2,3,4] -> y = [11,22,33,44]
//   2. SaveOptimizedModel to naive buffer (.nb), reload with the light API from memory, same answer
//   3. same .nb from a file via MobileConfig::set_model_from_file
// Prints one "PASS <name>" / "FAIL <name>: why" line per check. Optional argv[1]: directory to
// also write the generated model files into (used to make fuzz seeds).
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include "../harnesses/tiny_model.h"
#include "paddle_api.h"

using namespace paddle::lite_api;  // NOLINT

static int fails = 0;
static void Report(const std::string& name, bool ok, const std::string& why = "") {
  std::cout << (ok ? "PASS " : "FAIL ") << name << (ok ? "" : ": " + why) << std::endl;
  if (!ok) ++fails;
}

template <typename P>
static std::string CheckRun(P pred) {
  auto in = pred->GetInput(0);
  in->Resize({1, 4});
  float* x = in->template mutable_data<float>();
  for (int i = 0; i < 4; ++i) x[i] = static_cast<float>(i + 1);
  pred->Run();
  auto out = pred->GetOutput(0);
  auto shape = out->shape();
  if (shape.size() != 2 || shape[0] != 1 || shape[1] != 4) return "bad output shape";
  const float* y = out->template data<float>();
  std::ostringstream got;
  bool ok = true;
  for (int i = 0; i < 4; ++i) {
    float want = static_cast<float>((i + 1) * 11);
    got << y[i] << " ";
    if (std::fabs(y[i] - want) > 1e-5f) ok = false;
  }
  return ok ? "" : "got " + got.str();
}

static std::string ReadFile(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int main(int argc, char** argv) {
  const std::string tmp = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
  const std::string prog = mayhem_fuzz::TinyAddProgram();
  const std::string params = mayhem_fuzz::FloatParam({10, 20, 30, 40});
  std::string nb_path = tmp + "/mayhem_paddle_roundtrip_" + std::to_string(getpid());
  std::string nb;

  try {
    CxxConfig cfg;
    cfg.set_model_buffer(prog.data(), prog.size(), params.data(), params.size());
    cfg.set_valid_places({Place{TARGET(kX86), PRECISION(kFloat)}, Place{TARGET(kHost), PRECISION(kFloat)}});
    auto pred = CreatePaddlePredictor<CxxConfig>(cfg);
    std::string why = CheckRun(pred);
    Report("cxx_protobuf_add", why.empty(), why);
    pred->SaveOptimizedModel(nb_path, LiteModelType::kNaiveBuffer);
    nb = ReadFile(nb_path + ".nb");
    Report("save_naive_buffer", nb.size() > 32, "empty .nb");
  } catch (const std::exception& e) {
    Report("cxx_protobuf_add", false, e.what());
  }

  try {
    MobileConfig mc;
    mc.set_model_from_buffer(nb.data(), nb.size());
    std::string why = CheckRun(CreatePaddlePredictor<MobileConfig>(mc));
    Report("light_nb_from_buffer", why.empty(), why);
  } catch (const std::exception& e) {
    Report("light_nb_from_buffer", false, e.what());
  }

  try {
    MobileConfig mc;
    mc.set_model_from_file(nb_path + ".nb");
    std::string why = CheckRun(CreatePaddlePredictor<MobileConfig>(mc));
    Report("light_nb_from_file", why.empty(), why);
  } catch (const std::exception& e) {
    Report("light_nb_from_file", false, e.what());
  }


  if (argc > 1) {
    std::string d = argv[1];
    std::ofstream(d + "/model.nb", std::ios::binary) << nb;
    uint32_t l = prog.size();
    std::string cat(reinterpret_cast<const char*>(&l), 4);
    std::ofstream(d + "/model_params.bin", std::ios::binary) << cat << prog << params;
    std::ofstream(d + "/params.bin", std::ios::binary) << params;
  }
  std::remove((nb_path + ".nb").c_str());
  std::cout << "SUMMARY failed=" << fails << std::endl;
  return fails ? 1 : 0;
}
