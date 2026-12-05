// dsw_fold_mxfp4: losslessly fold power-of-2 NVFP4 routed-expert scales (Layout::L4 F8_E4M3 +
// F32 weight_scale_2) in an existing .dsw rank file into native MXFP4 scales (Layout::L3 F8_E8M0).
//
//   dsw_fold_mxfp4 --in rankR.dsw --out rankR.mxfp4.dsw
//
// Fails loudly if ANY single scale block has a non-zero ue4m3 mantissa, unequal consecutive
// 16-element pair (s[2i] != s[2i+1]), zero scale, non-power-of-2 weight_scale_2, or out-of-range
// ue8m0 exponent. When it succeeds, every dequantized expert weight is 100% mathematically
// identical to the NVFP4 source, while shrinking the rank file by ~3.96 GiB and enabling the
// engine's native 1-bit scale_code MXFP4 decode/prefill fast path.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "common/check.h"
#include "weights/dsw.h"
#include "weights/io.h"

using namespace dsw;

namespace {

bool ends_with(const std::string& s, const char* suf) {
  size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

void write_aligned(int fd, AlignedBuf& buf, uint64_t bytes, uint64_t off) {
  const uint64_t padded = align_up(bytes);
  if (padded > bytes) std::memset(buf.p + bytes, 0, padded - bytes);
  pwrite_all(fd, buf.p, padded, off);
}

}  // namespace

int main(int argc, char** argv) {
  std::string in_path, out_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--in" && i + 1 < argc) in_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else die("usage: dsw_fold_mxfp4 --in IN.dsw --out OUT.dsw");
  }
  if (in_path.empty() || out_path.empty()) die("usage: dsw_fold_mxfp4 --in IN.dsw --out OUT.dsw");

  const double t0 = now_s();
  const int in_fd = open_or_die(in_path, O_RDONLY | O_DIRECT);
  const uint64_t in_fsize = file_size_of(in_fd);

  AlignedBuf scratch(64ull << 20);
  Header hdr{};
  direct_read(in_fd, in_fsize, 0, sizeof(Header), reinterpret_cast<uint8_t*>(&hdr), scratch);
  if (std::memcmp(hdr.magic, kMagic, 8) != 0) die("%s: bad magic", in_path.c_str());
  if (hdr.version != kVersion || hdr.toc_entry_bytes != sizeof(TocEntry))
    die("%s: unsupported version %u (toc_entry_bytes %u)", in_path.c_str(), hdr.version, hdr.toc_entry_bytes);

  std::vector<TocEntry> in_toc(hdr.n_tensors);
  direct_read(in_fd, in_fsize, hdr.toc_offset, in_toc.size() * sizeof(TocEntry),
              reinterpret_cast<uint8_t*>(in_toc.data()), scratch);
  const uint32_t tcrc = crc32c(in_toc.data(), in_toc.size() * sizeof(TocEntry));
  if (tcrc != hdr.toc_crc32c) die("%s: TOC CRC mismatch", in_path.c_str());

  // 1. Load and validate every F32 weight_scale_2 tensor.
  std::map<std::string, std::vector<int>> ws2_exp;  // key = corresponding .weight_scale tensor name
  for (const auto& e : in_toc) {
    std::string name(e.name);
    if (!ends_with(name, ".weight_scale_2")) continue;
    if (e.dtype != uint32_t(DType::F32) || e.ndim != 1)
      die("%s: unexpected weight_scale_2 dtype/ndim", name.c_str());
    const size_t n = size_t(e.shape[0]);
    std::vector<float> vals(n);
    direct_read(in_fd, in_fsize, e.offset, e.bytes, reinterpret_cast<uint8_t*>(vals.data()), scratch);
    if (crc32c(vals.data(), e.bytes) != e.crc32c) die("%s: input CRC mismatch", name.c_str());
    std::vector<int> exps(n);
    for (size_t i = 0; i < n; ++i) {
      int e_p1 = 0;
      float mf = std::frexp(vals[i], &e_p1);
      if (vals[i] <= 0.f || mf != 0.5f)
        die("%s[%zu]: weight_scale_2=%g is not an exact power of 2; cannot losslessly fold to MXFP4",
            name.c_str(), i, vals[i]);
      exps[i] = e_p1 - 1;
    }
    ws2_exp[name.substr(0, name.size() - 2)] = std::move(exps);
  }

  // 2. Build output TOC.
  struct Task {
    const TocEntry* src;
    size_t out_idx;
    bool fold_l4;
    std::string src_name;
  };
  std::vector<TocEntry> out_toc;
  std::vector<Task> tasks;
  out_toc.reserve(in_toc.size());
  tasks.reserve(in_toc.size());

  int n_folded = 0;
  for (const auto& e : in_toc) {
    std::string name(e.name);
    if (ends_with(name, ".weight_scale_2")) continue;
    TocEntry o = e;
    bool fold = false;
    if (e.layout == uint32_t(Layout::L4)) {
      if (!ends_with(name, ".weight_scale") || e.dtype != uint32_t(DType::F8_E4M3) || e.ndim != 3)
        die("%s: unexpected L4 tensor metadata", name.c_str());
      if (!ws2_exp.count(name)) die("%s: missing matching weight_scale_2", name.c_str());
      if (e.shape[2] % 2 != 0 || e.bytes % 2 != 0) die("%s: odd L4 width", name.c_str());
      std::string new_name = name.substr(0, name.size() - std::strlen(".weight_scale")) + ".scale";
      std::memset(o.name, 0, sizeof(o.name));
      std::snprintf(o.name, sizeof(o.name), "%s", new_name.c_str());
      o.dtype = uint32_t(DType::F8_E8M0);
      o.layout = uint32_t(Layout::L3);
      o.shape[2] /= 2;
      if (o.src_ndim > 0) o.src_shape[o.src_ndim - 1] /= 2;
      o.bytes /= 2;
      fold = true;
      n_folded++;
    }
    tasks.push_back({&e, out_toc.size(), fold, name});
    out_toc.push_back(o);
  }
  if (n_folded == 0) die("%s: no Layout::L4 tensors found to fold", in_path.c_str());

  const uint64_t toc_offset = sizeof(Header);
  const uint64_t data_offset = align_up(toc_offset + out_toc.size() * sizeof(TocEntry));
  uint64_t cur = data_offset;
  for (auto& o : out_toc) {
    o.offset = cur;
    cur += align_up(o.bytes);
  }
  const uint64_t out_fsize = cur;

  std::printf("fold_mxfp4 rank %u/%u: %zu -> %zu tensors (%d L4->L3 folded), %.2f -> %.2f GiB\n",
              hdr.rank, hdr.world, in_toc.size(), out_toc.size(), n_folded,
              in_fsize / 1073741824.0, out_fsize / 1073741824.0);

  const std::string tmp_path = out_path + ".tmp";
  const int out_fd = open_or_die(tmp_path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
  if (posix_fallocate(out_fd, 0, off_t(out_fsize)) != 0) {
    // Non-fatal fallback on filesystems without fallocate; pwrite will extend.
  }

  AlignedBuf io_in(128ull << 20), io_out(128ull << 20);
  uint64_t total_folded_blocks = 0;
  uint64_t hist[256] = {};

  for (size_t ti = 0; ti < tasks.size(); ++ti) {
    const TocEntry& src = *tasks[ti].src;
    TocEntry& dst = out_toc[tasks[ti].out_idx];

    if (!tasks[ti].fold_l4) {
      // Stream copy in 64 MiB aligned chunks while verifying input CRC32C.
      uint32_t crc = 0;
      uint64_t rem = src.bytes, off_rel = 0;
      const uint64_t kChunk = 64ull << 20;
      while (rem > 0) {
        const uint64_t take = std::min(rem, kChunk);
        const uint64_t padded = align_up(take);
        io_in.reserve(padded);
        direct_read(in_fd, in_fsize, src.offset + off_rel, take, io_in.p, scratch, kChunk);
        crc = crc32c(io_in.p, take, crc);
        write_aligned(out_fd, io_in, take, dst.offset + off_rel);
        off_rel += padded;
        rem -= take;
      }
      if (crc != src.crc32c) die("%s: input CRC32C mismatch during copy", src.name);
      dst.crc32c = crc;
    } else {
      // Read whole L4 scale tensor (~67 MiB), verify CRC, losslessly fold L4 -> L3.
      io_in.reserve(src.bytes);
      io_out.reserve(dst.bytes);
      direct_read(in_fd, in_fsize, src.offset, src.bytes, io_in.p, scratch);
      if (crc32c(io_in.p, src.bytes) != src.crc32c)
        die("%s: input CRC32C mismatch before fold", src.name);

      const auto& exps = ws2_exp.at(tasks[ti].src_name);
      const size_t E = size_t(src.shape[0]);
      if (exps.size() != E) die("%s: weight_scale_2 len %zu != E %zu", src.name, exps.size(), E);
      if (src.bytes % E != 0) die("%s: bytes not divisible by E", src.name);
      const size_t in_stride = size_t(src.bytes / E);
      const size_t out_stride = in_stride / 2;
      if (in_stride % 8 != 0) die("%s: L4 expert stride %zu not divisible by 8", src.name, in_stride);
      const size_t n_groups = in_stride / 8;

      for (size_t e = 0; e < E; ++e) {
        const int bias = exps[e] + 120;  // -7 + e2 + 127
        const uint8_t* sp = io_in.p + e * in_stride;
        uint8_t* dp = io_out.p + e * out_stride;
        for (size_t g = 0; g < n_groups; ++g) {
          const uint8_t* b = sp + 8 * g;
          uint8_t* o = dp + 4 * g;
          if (b[0] != b[1] || b[2] != b[3] || b[4] != b[5] || b[6] != b[7])
            die("%s expert %zu group %zu: unequal 16-elem pair (%02x,%02x %02x,%02x %02x,%02x %02x,%02x)",
                src.name, e, g, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
          for (int j = 0; j < 4; ++j) {
            const uint8_t a = b[2 * j];
            if (a == 0 || (a & 7) != 0)
              die("%s expert %zu group %zu[%d]: non-pow2/zero ue4m3 byte 0x%02x", src.name, e, g, j, a);
            const int u = int(a >> 3) + bias;
            if (u < 0 || u > 254)
              die("%s expert %zu group %zu[%d]: folded ue8m0 %d out of [0,254]", src.name, e, g, j, u);
            o[j] = uint8_t(u);
            hist[u]++;
          }
        }
      }
      total_folded_blocks += uint64_t(E) * n_groups * 4;
      dst.crc32c = crc32c(io_out.p, dst.bytes);
      write_aligned(out_fd, io_out, dst.bytes, dst.offset);
    }

    if ((ti + 1) % 300 == 0 || ti + 1 == tasks.size()) {
      std::printf("  %zu/%zu tensors (%.1f s)\n", ti + 1, tasks.size(), now_s() - t0);
    }
  }

  // 3. Write Header + TOC.
  Header out_hdr = hdr;
  out_hdr.n_tensors = uint32_t(out_toc.size());
  out_hdr.toc_offset = toc_offset;
  out_hdr.data_offset = data_offset;
  out_hdr.data_bytes = out_fsize - data_offset;
  out_hdr.file_bytes = out_fsize;
  out_hdr.toc_crc32c = crc32c(out_toc.data(), out_toc.size() * sizeof(TocEntry));

  AlignedBuf meta(data_offset);
  std::memset(meta.p, 0, data_offset);
  std::memcpy(meta.p, &out_hdr, sizeof(Header));
  std::memcpy(meta.p + toc_offset, out_toc.data(), out_toc.size() * sizeof(TocEntry));
  pwrite_all(out_fd, meta.p, data_offset, 0);

  if (fsync(out_fd) != 0) die("fsync %s: %s", tmp_path.c_str(), std::strerror(errno));
  close(out_fd);
  close(in_fd);
  if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0)
    die("rename %s -> %s: %s", tmp_path.c_str(), out_path.c_str(), std::strerror(errno));

  const double c120_121 = (hist[120] + hist[121]) * 100.0 / double(total_folded_blocks);
  std::printf("wrote %s: %.2f GiB in %.1f s (folded %llu blocks, ue8m0 {120,121}=%.3f%%)\n",
              out_path.c_str(), out_fsize / 1073741824.0, now_s() - t0,
              (unsigned long long)total_folded_blocks, c120_121);
  return 0;
}
