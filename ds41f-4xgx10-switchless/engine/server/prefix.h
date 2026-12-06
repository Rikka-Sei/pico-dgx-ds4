// Span-aware common prefix length for multimodal sessions (serve.cpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "common/frontend_protocol.h"

namespace srv {

// Clamps `token_lcp` so that every ImageSpan overlapping [0, p) in either `a` or `b` has identical
// (start, rows, hash) in both, and `p` never splits an image span mid-way.
inline int span_lcp(int token_lcp, const std::vector<fe::ImageSpan>& a, const std::vector<fe::ImageSpan>& b) {
  int p = token_lcp;
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    const int sa = i < a.size() ? (int)a[i].start : p;
    const int sb = j < b.size() ? (int)b[j].start : p;
    if (std::min(sa, sb) >= p) break;
    if (i < a.size() && j < b.size() && a[i].start == b[j].start && a[i].rows == b[j].rows && a[i].hash == b[j].hash) {
      const int end = (int)(a[i].start + a[i].rows);
      if (end > p) {
        p = (int)a[i].start;
        break;
      }
      ++i, ++j;
      continue;
    }
    p = std::min({p, sa, sb});
    break;
  }
  return p;
}

}  // namespace srv
