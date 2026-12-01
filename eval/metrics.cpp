#include <algorithm>
#include "eval/metrics.h"

#include <random>

#include "text/unicode.h"

namespace binnocr {
namespace {
std::vector<std::u32string> words(const std::u32string& s) {
  std::vector<std::u32string> v;
  std::u32string w;
  for (char32_t c : s) {
    if (c != U' ') { w.push_back(c); continue; }
    v.push_back(w);
    w.clear();
  }
  if (!w.empty()) v.push_back(w);
  return v;
}
}  // namespace

TextCounts& TextCounts::operator+=(const TextCounts& o) {
  char_err += o.char_err; chars += o.chars; word_err += o.word_err; words += o.words;
  clus_err += o.clus_err; clus += o.clus; exact += o.exact; lines += o.lines;
  return *this;
}

TextCounts compare_text(const std::string& ref8, const std::string& hyp8) {
  const std::u32string r = squeeze_space(nfc(decode_utf8(ref8)));
  const std::u32string h = squeeze_space(nfc(decode_utf8(hyp8)));
  const auto rw = words(r), hw = words(h), rc = clusters(r), hc = clusters(h);
  TextCounts t;
  t.char_err = edit_distance(r, h);
  t.chars = r.size();
  t.word_err = edit_distance(rw, hw);
  t.words = rw.size();
  t.clus_err = edit_distance(rc, hc);
  t.clus = rc.size();
  t.exact = r == h;
  t.lines = 1;
  return t;
}

F1 link_f1(const std::set<Link>& ref, const std::set<Link>& hyp) {
  size_t tp = 0;
  for (const Link& l : hyp) tp += ref.count(l);
  const double p = hyp.empty() ? double(ref.empty()) : double(tp) / hyp.size();
  const double r = ref.empty() ? double(hyp.empty()) : double(tp) / ref.size();
  return {p, r, p + r > 0 ? 2 * p * r / (p + r) : 0};
}

std::pair<double, double> bootstrap_cer(const std::vector<TextCounts>& docs, int n, uint64_t seed) {
  if (docs.empty()) return {0, 0};
  std::mt19937_64 rng(seed);
  std::vector<double> v;
  for (int i = 0; i < n; ++i) {
    TextCounts t;
    for (size_t k = 0; k < docs.size(); ++k) t += docs[rng() % docs.size()];
    v.push_back(t.cer());
  }
  std::sort(v.begin(), v.end());
  return {v[size_t(0.025 * (n - 1))], v[size_t(0.975 * (n - 1))]};
}

}  // namespace binnocr
