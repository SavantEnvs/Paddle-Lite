// A tiny, valid Paddle protobuf model built by hand (no generated protobuf code needed):
//   y = elementwise_add(x, w),  x: float[-1,4] fed at col 0,  w: persistable float[4],  y fetched.
// Shared by the fuzz_cxx_params harness (fixed program) and the mayhem/tests oracle.
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace mayhem_fuzz {
namespace pbw {
inline void Varint(std::string* o, uint64_t v) {
  while (v >= 0x80) { o->push_back(static_cast<char>((v & 0x7f) | 0x80)); v >>= 7; }
  o->push_back(static_cast<char>(v));
}
inline void Key(std::string* o, int field, int wt) { Varint(o, (static_cast<uint64_t>(field) << 3) | wt); }
inline void Int(std::string* o, int field, int64_t v) { Key(o, field, 0); Varint(o, static_cast<uint64_t>(v)); }
inline void Bytes(std::string* o, int field, const std::string& s) {
  Key(o, field, 2); Varint(o, s.size()); o->append(s);
}
}  // namespace pbw

inline std::string TensorDesc(int dtype, const std::vector<int64_t>& dims) {
  std::string t;
  pbw::Int(&t, 1, dtype);
  for (int64_t d : dims) pbw::Int(&t, 2, d);
  return t;
}

inline std::string Var(const std::string& name, int type, bool persistable,
                       const std::vector<int64_t>& dims = {}) {
  std::string vt;
  pbw::Int(&vt, 1, type);
  if (type == 7) {  // DENSE_TENSOR
    std::string dt;
    pbw::Bytes(&dt, 1, TensorDesc(5 /*FP32*/, dims));
    pbw::Int(&dt, 2, 0);
    pbw::Bytes(&vt, 3, dt);
  }
  std::string v;
  pbw::Bytes(&v, 1, name);
  pbw::Bytes(&v, 2, vt);
  pbw::Int(&v, 3, persistable ? 1 : 0);
  return v;
}

inline std::string OpVar(const std::string& param, const std::string& arg) {
  std::string v;
  pbw::Bytes(&v, 1, param);
  pbw::Bytes(&v, 2, arg);
  return v;
}

inline std::string IntAttr(const std::string& name, int64_t i) {
  std::string a;
  pbw::Bytes(&a, 1, name);
  pbw::Int(&a, 2, 0 /*INT*/);
  pbw::Int(&a, 3, static_cast<int32_t>(i));
  return a;
}

inline std::string Op(const std::string& type,
                      const std::vector<std::pair<std::string, std::string>>& in,
                      const std::vector<std::pair<std::string, std::string>>& out,
                      const std::vector<std::string>& attrs) {
  std::string o;
  for (auto& p : in) pbw::Bytes(&o, 1, OpVar(p.first, p.second));
  for (auto& p : out) pbw::Bytes(&o, 2, OpVar(p.first, p.second));
  pbw::Bytes(&o, 3, type);
  for (auto& a : attrs) pbw::Bytes(&o, 4, a);
  return o;
}

inline std::string TinyAddProgram() {
  std::string b;
  pbw::Int(&b, 1, 0);   // idx
  pbw::Int(&b, 2, -1);  // parent_idx
  pbw::Bytes(&b, 3, Var("feed", 9 /*FEED_MINIBATCH*/, true));
  pbw::Bytes(&b, 3, Var("fetch", 10 /*FETCH_LIST*/, true));
  pbw::Bytes(&b, 3, Var("x", 7, false, {-1, 4}));
  pbw::Bytes(&b, 3, Var("w", 7, true, {4}));
  pbw::Bytes(&b, 3, Var("y", 7, false, {-1, 4}));
  pbw::Bytes(&b, 4, Op("feed", {{"X", "feed"}}, {{"Out", "x"}}, {IntAttr("col", 0)}));
  pbw::Bytes(&b, 4, Op("elementwise_add", {{"X", "x"}, {"Y", "w"}}, {{"Out", "y"}},
                       {IntAttr("axis", -1)}));
  pbw::Bytes(&b, 4, Op("fetch", {{"X", "y"}}, {{"Out", "fetch"}}, {IntAttr("col", 0)}));
  std::string p;
  pbw::Bytes(&p, 1, b);
  std::string ver;
  pbw::Int(&ver, 1, 0);
  pbw::Bytes(&p, 4, ver);
  return p;
}

// Paddle's combined-params stream for one float tensor: u32 version, u64 lod_level count (0),
// u32 tensor version, i32 desc size, TensorDesc protobuf, raw data.
inline std::string FloatParam(const std::vector<float>& vals) {
  std::string s;
  uint32_t v0 = 0;
  uint64_t lod = 0;
  s.append(reinterpret_cast<const char*>(&v0), 4);
  s.append(reinterpret_cast<const char*>(&lod), 8);
  s.append(reinterpret_cast<const char*>(&v0), 4);
  std::string desc = TensorDesc(5, {static_cast<int64_t>(vals.size())});
  int32_t ds = static_cast<int32_t>(desc.size());
  s.append(reinterpret_cast<const char*>(&ds), 4);
  s.append(desc);
  s.append(reinterpret_cast<const char*>(vals.data()), vals.size() * sizeof(float));
  return s;
}
}  // namespace mayhem_fuzz
