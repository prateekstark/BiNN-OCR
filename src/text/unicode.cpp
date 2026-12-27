#include "text/unicode.h"

#include <fstream>
#include <utility>
#include <cctype>
#include <algorithm>
#include <cstdint>
#include <iterator>

namespace binnocr {
namespace {

struct Decomp { uint32_t cp, a, b; int composable; };
struct Ccc { uint32_t cp; int ccc; };
struct Range { uint32_t lo, hi; };
#include "text/nfc_tables.inc"

const Decomp* find_decomp(uint32_t c) {
  auto it = std::lower_bound(std::begin(kDecomp), std::end(kDecomp), c,
                             [](const Decomp& d, uint32_t v) { return d.cp < v; });
  return it != std::end(kDecomp) && it->cp == c ? it : nullptr;
}

int ccc(uint32_t c) {
  auto it = std::lower_bound(std::begin(kCcc), std::end(kCcc), c,
                             [](const Ccc& d, uint32_t v) { return d.cp < v; });
  return it != std::end(kCcc) && it->cp == c ? it->ccc : 0;
}

bool is_mark(uint32_t c) {
  auto it = std::upper_bound(std::begin(kMarks), std::end(kMarks), c,
                             [](uint32_t v, const Range& r) { return v < r.lo; });
  return it != std::begin(kMarks) && c <= std::prev(it)->hi;
}

void decompose(uint32_t c, std::u32string& out) {
  if (const Decomp* d = find_decomp(c)) {
    decompose(d->a, out);
    if (d->b) decompose(d->b, out);
  } else {
    out.push_back(c);
  }
}

// Sorted (a, b) -> composed table, built once.
struct Pair { uint32_t a, b, cp; };
const std::vector<Pair>& pairs() {
  static const std::vector<Pair> v = [] {
    std::vector<Pair> p;
    for (const Decomp& d : kDecomp)
      if (d.composable) p.push_back({d.a, d.b, d.cp});
    std::sort(p.begin(), p.end(),
              [](const Pair& x, const Pair& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    return p;
  }();
  return v;
}

uint32_t compose(uint32_t a, uint32_t b) {
  const auto& p = pairs();
  auto it = std::lower_bound(p.begin(), p.end(), Pair{a, b, 0},
                             [](const Pair& x, const Pair& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
  return it != p.end() && it->a == a && it->b == b ? it->cp : 0;
}

bool is_virama(uint32_t c) {
  switch (c) {
    case 0x94D: case 0x9CD: case 0xA4D: case 0xACD: case 0xB4D:
    case 0xC4D: case 0xCCD: case 0xD4D: return true;  // Tamil pulli (0xBCD) does not stack
    default: return false;
  }
}

bool is_indic_letter(uint32_t c) { return c >= 0x900 && c <= 0xDFF && !is_mark(c); }
bool is_space(uint32_t c) { return c == ' ' || (c >= 9 && c <= 13) || c == 0xA0; }

}  // namespace

std::u32string decode_utf8(std::string_view s) {
  std::u32string out;
  for (size_t i = 0; i < s.size();) {
    const auto b = static_cast<unsigned char>(s[i]);
    const int n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
    bool ok = n > 0 && i + n <= s.size();
    uint32_t c = n <= 1 ? b : b & (0xFFu >> (n + 1));
    for (int k = 1; ok && k < n; ++k) {
      const auto x = static_cast<unsigned char>(s[i + k]);
      ok = (x >> 6) == 2;
      c = (c << 6) | (x & 0x3F);
    }
    static constexpr uint32_t kMin[] = {0, 0, 0x80, 0x800, 0x10000};
    ok = ok && c >= kMin[n] && c <= 0x10FFFF && !(c >= 0xD800 && c <= 0xDFFF);
    out.push_back(ok ? c : 0xFFFD);
    i += ok ? n : 1;
  }
  return out;
}

std::string encode_utf8(std::u32string_view s) {
  std::string o;
  for (uint32_t c : s) {
    if (c < 0x80) {
      o += char(c);
    } else if (c < 0x800) {
      o += char(0xC0 | c >> 6); o += char(0x80 | (c & 63));
    } else if (c < 0x10000) {
      o += char(0xE0 | c >> 12); o += char(0x80 | (c >> 6 & 63)); o += char(0x80 | (c & 63));
    } else {
      o += char(0xF0 | c >> 18); o += char(0x80 | (c >> 12 & 63));
      o += char(0x80 | (c >> 6 & 63)); o += char(0x80 | (c & 63));
    }
  }
  return o;
}

std::u32string nfc(std::u32string_view s) {
  std::u32string d;
  for (uint32_t c : s) decompose(c, d);
  for (size_t i = 0; i < d.size();) {  // canonical ordering
    if (!ccc(d[i])) { ++i; continue; }
    size_t j = i;
    while (j < d.size() && ccc(d[j])) ++j;
    std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t a, uint32_t b) { return ccc(a) < ccc(b); });
    i = j;
  }
  std::u32string out;
  size_t starter = SIZE_MAX;
  int last = 0;
  for (uint32_t c : d) {
    const int k = ccc(c);
    if (starter != SIZE_MAX) {
      const bool adjacent = out.size() == starter + 1;
      const bool blocked = !adjacent && (last >= k);
      if (!blocked)
        if (uint32_t m = compose(out[starter], c)) { out[starter] = m; continue; }
    }
    if (k == 0) starter = out.size();
    last = k;
    out.push_back(c);
  }
  return out;
}

char32_t base_letter(char32_t c) {
  switch (c) {
    case 0x131: return U'i';
    case 0x142: return U'l';
    case 0x141: return U'L';
    case 0xF8: return U'o';
    case 0xD8: return U'O';
    case 0x111: return U'd';
    case 0x110: return U'D';
    default: break;
  }
  std::u32string d;
  decompose(c, d);
  return d.empty() ? c : d[0];
}

std::u32string squeeze_space(std::u32string_view s) {
  std::u32string o;
  for (uint32_t c : s) {
    if (!is_space(c)) o.push_back(c);
    else if (!o.empty() && o.back() != ' ') o.push_back(' ');
  }
  if (!o.empty() && o.back() == ' ') o.pop_back();
  return o;
}

std::vector<std::u32string> clusters(std::u32string_view s) {
  std::vector<std::u32string> v;
  for (uint32_t c : s) {
    bool join = false;
    if (!v.empty()) {
      const std::u32string& p = v.back();
      const bool joiner = c == 0x200C || c == 0x200D;
      uint32_t last = p.back();
      if (last == 0x200D && p.size() > 1) last = p[p.size() - 2];  // virama + ZWJ still joins
      join = !is_space(p.back()) && (is_mark(c) || joiner || (is_virama(last) && is_indic_letter(c)));
    }
    if (join) v.back().push_back(c); else v.emplace_back(1, c);
  }
  return v;
}

namespace {
bool rtl_letter(char32_t c) { return (c >= 0x590 && c < 0x8FF) || (c >= 0xFB1D && c < 0xFDFE) || (c >= 0xFE70 && c < 0xFEFD); }
bool rtl_mark(char32_t c) { return (c >= 0x591 && c <= 0x5C7 && c != 0x5BE && c != 0x5C0 && c != 0x5C3) || (c >= 0x610 && c <= 0x61A) || (c >= 0x64B && c <= 0x65F) || c == 0x670 || (c >= 0x6D6 && c <= 0x6ED); }
bool rtl_text(std::u32string_view s) {
    size_t r = 0, l = 0;
    for (char32_t c : s) { r += rtl_letter(c); l += (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c < 0x590); }
    return r > l;
}
}  // namespace

std::string rtl_word(const std::string& seen) {
    const std::u32string s = decode_utf8(seen);
    if (!rtl_text(s)) return seen;
    std::u32string o;
    for (size_t i = s.size(); i > 0;) {
        // Digits inside the word keep their order; marks stay behind their letter.
        size_t a = i - 1;
        if ((s[a] >= '0' && s[a] <= '9') || (s[a] >= 0x660 && s[a] <= 0x669)) while (a > 0 && ((s[a - 1] >= '0' && s[a - 1] <= '9') || (s[a - 1] >= 0x660 && s[a - 1] <= 0x669))) --a;
        else while (a > 0 && rtl_mark(s[a]) && i - a < 5) --a;
        o.append(s, a, i - a);
        i = a;
    }
    // The ligature lam-alef is stored in reading order already, so it came out turned round. After the article it is certain.
    for (size_t i = 0; i + 2 < o.size(); ++i)
        if (o[i] == 0x627 && (o[i + 1] == 0x627 || o[i + 1] == 0x623 || o[i + 1] == 0x625 || o[i + 1] == 0x622) && o[i + 2] == 0x644) std::swap(o[i + 1], o[i + 2]);
    return encode_utf8(o);
}

std::string rtl_line(const std::string& words) {
    if (!rtl_text(decode_utf8(words))) return words;
    std::vector<std::string> t;
    for (size_t a = 0; a <= words.size();) {
        size_t b = words.find(' ', a);
        if (b == std::string::npos) b = words.size();
        if (b > a) t.push_back(words.substr(a, b - a));
        a = b + 1;
    }
    std::string o;
    for (size_t i = t.size(); i > 0;) {
        size_t a = i - 1;
        auto latin = [&](size_t k) { for (unsigned char c : t[k]) if (c < 0x80 && std::isalpha(c)) return true; return false; };
        if (latin(a)) while (a > 0 && latin(a - 1)) --a;  // a run of Latin words reads left to right
        for (size_t k = a; k < i; ++k) o += (o.empty() ? "" : " ") + t[k];
        i = a;
    }
    return o;
}

namespace {
std::string& word_list_folder() {
    static std::string folder;
    return folder;
}
}  // namespace

void set_word_list_folder(const std::string& folder) { word_list_folder() = folder; }

std::vector<std::string> english_words() {
    std::vector<std::string> out;
    for (const std::string& path : {word_list_folder() + "en_lexicon.txt", std::string("models/en_lexicon.txt"), std::string("../models/en_lexicon.txt")}) {
        std::ifstream in(path);
        for (std::string w; std::getline(in, w);) {
            if (!w.empty() && w.back() == '\r') w.pop_back();
            out.push_back(std::move(w));
        }
        if (!out.empty()) break;
    }
    return out;
}

}  // namespace binnocr
