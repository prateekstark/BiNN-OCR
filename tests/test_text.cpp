#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>

#include "eval/metrics.h"
#include "text/unicode.h"
using namespace binnocr;

static int fails = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); ++fails; } } while (0)

int main(int argc, char** argv) {
  CHECK(decode_utf8("a\xE0\xA4\x95") == U"aक");
  CHECK(decode_utf8("\xC0\xAF\xED\xA0\x80z").size() == 6);  // overlong and surrogate rejected byte by byte
  CHECK(decode_utf8("\xE0\xA4") == U"��");
  CHECK(nfc(U"é") == U"é");
  CHECK(nfc(U"क़") == U"क़");  // composition exclusion
  CHECK(nfc(U"ொ") == U"ொ");  // Tamil O sign
  CHECK(squeeze_space(U"  a \t b ") == U"a b");
  CHECK(clusters(U"क्षि").size() == 1);   // kssi
  CHECK(clusters(U"க்க").size() == 2);         // Tamil k + ka
  CHECK(clusters(U"ക്‍ക").size() == 1);
  CHECK(clusters(U"a b").size() == 3);
  auto t = compare_text("kitten abc", "sitting abc");
  CHECK(t.char_err == 3 && t.chars == 10 && t.word_err == 1 && t.words == 2 && !t.exact);
  CHECK(compare_text("\xC3\xA9", "e\xCC\x81").exact);
  CHECK(compare_text("ab", "").cer() == 1.0);
  CHECK(link_f1({{"a", "b"}, {"b", "c"}}, {{"a", "b"}}).recall == 0.5);
  CHECK(link_f1({}, {}).f1 == 1.0);
  auto ci = bootstrap_cer({t, t, t});
  CHECK(ci.first == t.cer() && ci.second == t.cer());
  // Cross-check against Python unicodedata: file rows are "raw <TAB> nfc".
  size_t n = 0;
  if (argc > 1) {
    std::ifstream f(argv[1]);
    for (std::string l; std::getline(f, l); ++n) {
      const size_t p = l.find('\t');
      const bool ok = encode_utf8(nfc(decode_utf8(l.substr(0, p)))) == l.substr(p + 1);
      if (!ok && fails < 5) std::printf("NFC mismatch row %zu: %s\n", n + 1, l.c_str());
      fails += !ok;
    }
    CHECK(n > 0);
  }
  std::printf("%s (%zu NFC rows, %d failures)\n", fails ? "FAILED" : "OK", n, fails);
  return fails != 0;
}
