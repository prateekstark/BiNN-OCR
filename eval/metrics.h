#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace binnocr {

// Levenshtein distance over any sequence with operator==.
template <class Seq>
size_t edit_distance(const Seq& a, const Seq& b) {
  std::vector<size_t> row(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) row[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t diag = row[0];
    row[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t up = row[j];
      const size_t sub = diag + !(a[i - 1] == b[j - 1]);
      row[j] = std::min(sub, std::min(up, row[j - 1]) + 1);
      diag = up;
    }
  }
  return row[b.size()];
}

// Additive counts: sum them, then divide, so long lines weigh by length (micro average).
struct TextCounts {
  size_t char_err = 0, chars = 0, word_err = 0, words = 0, clus_err = 0, clus = 0, exact = 0, lines = 0;
  TextCounts& operator+=(const TextCounts& o);
  double cer() const { return chars ? double(char_err) / chars : 0; }
  double wer() const { return words ? double(word_err) / words : 0; }
  double cluster_er() const { return clus ? double(clus_err) / clus : 0; }
  double line_acc() const { return lines ? double(exact) / lines : 0; }
};

// Both strings are NFC-normalized with whitespace collapsed. Joiners (ZWJ/ZWNJ) are kept.
TextCounts compare_text(const std::string& ref_utf8, const std::string& hyp_utf8);

using Link = std::pair<std::string, std::string>;
struct F1 { double precision, recall, f1; };
F1 link_f1(const std::set<Link>& ref, const std::set<Link>& hyp);

// 95% percentile interval of CER, resampling documents with replacement.
std::pair<double, double> bootstrap_cer(const std::vector<TextCounts>& docs, int n = 2000, uint64_t seed = 0);

}  // namespace binnocr
