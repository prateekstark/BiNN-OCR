// binnocr-eval text REF.tsv HYP.tsv    rows: line_id <TAB> doc_id <TAB> group <TAB> text ; HYP: line_id <TAB> text
// binnocr-eval links REF.tsv HYP.tsv   rows: from_id <TAB> to_id <TAB> relation [<TAB> separator, ignored]
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "eval/metrics.h"
using namespace binnocr;

static std::vector<std::vector<std::string>> read_tsv(const char* path, size_t min_cols, size_t max_cols) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { std::cerr << "cannot open " << path << "\n"; std::exit(2); }
  std::vector<std::vector<std::string>> rows;
  for (std::string line; std::getline(f, line);) {
    if (line.empty()) continue;
    std::vector<std::string> c;
    size_t p = 0;
    for (size_t q; c.size() + 1 < max_cols && (q = line.find('\t', p)) != std::string::npos; p = q + 1)
      c.push_back(line.substr(p, q - p));
    c.push_back(line.substr(p));
    if (c.size() < min_cols) { std::cerr << path << ": row " << rows.size() + 1 << " too short\n"; std::exit(2); }
    rows.push_back(std::move(c));
  }
  return rows;
}

int main(int argc, char** argv) {
  const std::string mode = argc == 4 ? argv[1] : "";
  if (mode == "text") {
    std::map<std::string, std::string> hyp;
    for (auto& r : read_tsv(argv[3], 2, 2)) hyp[r[0]] = r[1];
    std::map<std::string, std::map<std::string, TextCounts>> g;  // group -> doc -> counts
    size_t missing = 0;
    for (auto& r : read_tsv(argv[2], 4, 4)) {
      auto it = hyp.find(r[0]);
      missing += it == hyp.end();  // a missing line scores as empty output
      const TextCounts t = compare_text(r[3], it == hyp.end() ? "" : it->second);
      g[r[2]][r[1]] += t;
      g["ALL"][r[1]] += t;
    }
    std::printf("group\tlines\tCER\tlo95\thi95\tWER\tclusterER\tline_acc\n");
    for (auto& [name, docs] : g) {
      TextCounts t;
      std::vector<TextCounts> v;
      for (auto& [d, c] : docs) { t += c; v.push_back(c); }
      const auto [lo, hi] = bootstrap_cer(v);
      std::printf("%s\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n", name.c_str(), t.lines, t.cer(), lo, hi,
                  t.wer(), t.cluster_er(), t.line_acc());
    }
    if (missing) std::fprintf(stderr, "%zu reference lines missing from hypothesis\n", missing);
    return 0;
  }
  if (mode == "links") {
    std::map<std::string, std::set<Link>> ref, hyp;
    for (int k = 2; k < 4; ++k)
      for (auto& r : read_tsv(argv[k], 3, 4))
        for (const std::string& key : {r[2], std::string("ANY")}) (k == 2 ? ref : hyp)[key].insert({r[0], r[1]});
    std::printf("relation\tP\tR\tF1\n");
    for (auto& [rel, l] : ref) {
      const F1 f = link_f1(l, hyp[rel]);
      std::printf("%s\t%.4f\t%.4f\t%.4f\n", rel.c_str(), f.precision, f.recall, f.f1);
    }
    return 0;
  }
  std::cerr << "usage: binnocr-eval text|links REF.tsv HYP.tsv\n";
  return 2;
}
