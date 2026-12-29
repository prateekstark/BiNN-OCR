// Pure C++20 multi-core streaming HTTP server & frontend host for BiNN-OCR.
// Zero external HTTP dependencies; handles arbitrarily large PDF books with bounded RAM.
// Usage: binnocr-server [--port 8080] [--models-dir models] [--web-dir web] [--threads N]
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <spawn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <numeric>
#include <array>
#include <cmath>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "emit/emitters.h"
#include "emit/ir.h"
#include "core/parallel.h"
#include "input/glyph_math.h"
#include "input/text_style.h"
#include "structure/chart_read.h"
#include "structure/rule_table.h"
#include "structure/table_net.h"
#include "text/unicode.h"
#include "vision/image_rules.h"
#include "input/pdf_bbox.h"
#include "structure/reading_order.h"
#include "structure/table_detect.h"
#include "vision/line_detect.h"
#include "vision/orient.h"
#include "vision/photo.h"
#include "vision/formula_find.h"
#include "vision/math_rec.h"
#include "vision/page_net.h"
#include "vision/picture_find.h"
#include "vision/label_read.h"
#include "vision/margin_notes.h"
#include "vision/recognizer.h"

namespace fs = std::filesystem;
using namespace binnocr;

namespace {

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return 10 + c - 'a';
                if (c >= 'A' && c <= 'F') return 10 + c - 'A';
                return -1;
            };
            int h1 = hex(s[i + 1]), h2 = hex(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out.push_back(static_cast<char>((h1 << 4) | h2));
                i += 2;
                continue;
            }
            out.push_back(s[i]);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::map<std::string, std::string> parse_query(std::string_view qs) {
    std::map<std::string, std::string> m;
    size_t p = 0;
    while (p < qs.size()) {
        size_t amp = qs.find('&', p);
        if (amp == std::string_view::npos) amp = qs.size();
        auto kv = qs.substr(p, amp - p);
        size_t eq = kv.find('=');
        if (eq != std::string_view::npos) {
            m[url_decode(kv.substr(0, eq))] = url_decode(kv.substr(eq + 1));
        }
        p = amp + 1;
    }
    return m;
}

std::string read_file_str(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_http(int fd, int code, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    send_all(fd, h.data(), h.size());
    if (!body.empty()) send_all(fd, body.data(), body.size());
}

// Run a subprocess safely via fork+execvp and capture stdout.
bool run_exec_capture(const std::vector<std::string>& args, std::string& stdout_out) {
    int pipefd[2];
    if (::pipe2(pipefd, O_CLOEXEC) < 0) return false;
    std::vector<char*> argv;
    for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
    argv.push_back(nullptr);

    // posix_spawn, not fork: fork copies the page tables of the whole server, which costs more than the helper itself.
    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
    pid_t pid = -1;
    const int spawn_err = ::posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    ::posix_spawn_file_actions_destroy(&actions);
    if (spawn_err != 0) {
        ::close(pipefd[0]); ::close(pipefd[1]);
        return false;
    }
    ::close(pipefd[1]);
    stdout_out.clear();
    char buf[4096];
    for (ssize_t n; (n = ::read(pipefd[0], buf, sizeof(buf))) > 0;) {
        stdout_out.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    int status = 0;
    return ::waitpid(pid, &status, 0) >= 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int get_pdf_page_count(const std::string& pdf_path) {
    std::string out;
    if (!run_exec_capture({"pdfinfo", pdf_path}, out)) return 0;
    std::istringstream ss(out);
    for (std::string line; std::getline(ss, line);) {
        if (line.rfind("Pages:", 0) == 0) return std::atoi(line.c_str() + 6);
    }
    return 0;
}

std::string extract_pdf_bbox_xml(const std::string& pdf_path, int max_pages) {
    std::string out_xml = pdf_path + ".xml";
    std::vector<std::string> args = {"pdftotext", "-cropbox", "-bbox-layout"};
    if (max_pages > 0) {
        args.push_back("-f"); args.push_back("1");
        args.push_back("-l"); args.push_back(std::to_string(max_pages));
    }
    args.push_back(pdf_path);
    args.push_back(out_xml);
    std::string dummy;
    if (!run_exec_capture(args, dummy)) return "";
    return read_file_str(out_xml);
}

// Glyph dump of the text layer (binnocr-pdfglyphs next to this executable); empty when it is not installed.
std::string extract_pdf_glyphs(const std::string& pdf_path, int max_pages) {
    std::error_code ec;
    const fs::path tool = fs::read_symlink("/proc/self/exe", ec).parent_path() / "binnocr-pdfglyphs";
    if (ec || !fs::exists(tool, ec)) return "";
    std::string out;
    if (!run_exec_capture({tool.string(), pdf_path, std::to_string(std::max(0, max_pages))}, out)) return "";
    return out;
}

int size_dpi(float w, float h, int dpi, float max_px = 1900.f, float limit = 2600.f) {
    const float side = std::max(w, h) / 72.f;
    // Pocket-sized pages need more than the default resolution for the same reason.
    if (side * static_cast<float>(dpi) < 1000.f) return std::min(700, static_cast<int>(2400.f / side));
    // Legal paper and double pages (A3) hold print of the usual size; only posters are read coarsely.
    if (side <= 17.f && max_px >= 1900.f) return std::min(dpi, static_cast<int>(limit / side));
    return side * static_cast<float>(dpi) > limit ? std::max(20, static_cast<int>(max_px / side)) : dpi;
}

int page_dpi(const std::string& pdf_path, int page_num, int dpi, float max_px = 1900.f, float limit = 2600.f) {
    std::string out;
    const std::string n = std::to_string(page_num);
    if (!run_exec_capture({"pdfinfo", "-f", n, "-l", n, pdf_path}, out)) return dpi;
    const size_t p = out.find("size:");
    if (p == std::string::npos) return dpi;
    float w = 0.f, h = 0.f;
    if (std::sscanf(out.c_str() + p + 5, " %f x %f", &w, &h) != 2) return dpi;
    return size_dpi(w, h, dpi, max_px, limit);
}

// Rows with two or more entries, most of them short, as in a table. Lines of text beside each other hold more words.
int table_like_rows(std::vector<TWord> words) {
    std::sort(words.begin(), words.end(), [](const TWord& a, const TWord& b) { return a.y0 + a.y1 < b.y0 + b.y1; });
    int rows = 0;
    for (size_t i = 0, j = 0; i < words.size(); i = j) {
        const float h = words[i].y1 - words[i].y0;
        for (j = i + 1; j < words.size() && words[j].y0 + words[j].y1 - words[i].y0 - words[i].y1 < 0.8f * h;) ++j;
        std::sort(words.begin() + static_cast<long>(i), words.begin() + static_cast<long>(j), [](const TWord& a, const TWord& b) { return a.x0 < b.x0; });
        int cells = 1, brief = 0, n = 1;
        for (size_t k = i + 1; k <= j; ++k) {
            if (k < j && words[k].x0 - words[k - 1].x1 < 1.2f * h) { ++n; continue; }
            brief += n <= 3;
            if (k < j) ++cells, n = 1;
        }
        rows += cells >= 2 && brief * 3 >= cells * 2;
    }
    return rows;
}

// Renders to PGM: compressing a temporary PNG took longer than reading the page.
bool render_pdf_page(const std::string& pdf_path, int page_num, int dpi,
                         const std::string& prefix, std::string& out_path, bool colour = false) {
    std::vector<std::string> args = {
        "pdftoppm", "-cropbox", "-gray", "-r", std::to_string(std::clamp(dpi, 20, 700)),
        "-f", std::to_string(page_num), "-l", std::to_string(page_num),
        pdf_path, prefix
    };
    if (colour) args.erase(args.begin() + 2);  // see GlyphPage::profiled; the loader makes it gray
    std::string dummy;
    if (!run_exec_capture(args, dummy)) return false;
    // pdftoppm names output <prefix>-<padded_page>.pgm
    fs::path dir = fs::path(prefix).parent_path();
    std::string stem = fs::path(prefix).filename().string() + "-";
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string fn = e.path().filename().string();
        if (fn.rfind(stem, 0) == 0 && (e.path().extension() == ".pgm" || e.path().extension() == ".ppm")) {
            out_path = e.path().string();
            return true;
        }
    }
    return false;
}

// Resolution of the picture that is all there is on a page; 0 for pages with no picture or several.
int single_picture_ppi(const std::string& pdf_path, int page_num) {
    std::string out;
    const std::string n = std::to_string(page_num);
    if (!run_exec_capture({"pdfimages", "-list", "-f", n, "-l", n, pdf_path}, out)) return 0;
    std::istringstream in(out);
    std::string line;
    int ppi = 0, count = 0;
    for (int k = 0; std::getline(in, line); ++k) {
        if (k < 2) continue;  // two lines of headings
        std::istringstream fields(line);
        std::vector<std::string> f;
        for (std::string w; fields >> w;) f.push_back(w);
        if (f.size() < 14 || f[2] != "image") continue;
        ++count, ppi = std::atoi(f[12].c_str());
    }
    return count == 1 ? ppi : 0;
}

// Pictures of a page at screen resolution: letters of a few pixels. Enlarged smoothly and with full contrast they read much better.
bool enlarge_small_print(GrayImage& img, float* letter) {  // letter: height of the letters of a cut-out, 0 for a page
    if (img.w < 60 || img.h < 40 || std::max(img.w, img.h) > (*letter > 0.f ? 2000 : 1300)) return false;
    std::vector<float> hs;
    for (const auto& b : detect_printed_lines(img, 0, "s")) hs.push_back(b.y1 - b.y0);
    if (*letter > 0.f) hs.assign(3, 1.6f * *letter);
    if (hs.size() < 3) return false;
    std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
    const float h = hs[hs.size() / 2];
    if (h >= 16.f) return false;
    const float k = std::clamp(26.f / h, 1.5f, 3.f);
    // Lanczos filter over six pixels, first along the rows, then along the columns.
    auto stretch = [k](const std::vector<float>& from, int w, int rows, int& to_w) {
        to_w = static_cast<int>(static_cast<float>(w) * k);
        std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(to_w));  // turned: one row for every new column
        for (int x = 0; x < to_w; ++x) {
            const float at = (static_cast<float>(x) + 0.5f) / k - 0.5f;
            const int first = static_cast<int>(std::floor(at)) - 2;
            float f[6], sum = 0;
            for (int i = 0; i < 6; ++i) {
                const float d = std::numbers::pi_v<float> * (at - static_cast<float>(first + i));
                sum += f[i] = std::abs(d) < 1e-4f ? 1.f : 3.f * std::sin(d) * std::sin(d / 3.f) / (d * d);
            }
            for (int y = 0; y < rows; ++y) {
                float v = 0;
                for (int i = 0; i < 6; ++i) v += f[i] * from[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(std::clamp(first + i, 0, w - 1))];
                out[static_cast<size_t>(x) * static_cast<size_t>(rows) + static_cast<size_t>(y)] = v / sum;
            }
        }
        return out;
    };
    int w = 0, height = 0;
    std::vector<float> px(img.px.begin(), img.px.end());
    px = stretch(px, img.w, img.h, w);
    px = stretch(px, img.h, w, height);
    std::vector<float> order = px;
    auto part = [&](float q) { const auto at = order.begin() + static_cast<long>(q * static_cast<float>(order.size() - 1)); std::nth_element(order.begin(), at, order.end()); return *at; };
    const float lo = part(0.01f), hi = part(0.9f);
    const bool pale = hi > 128.f && hi - lo > 40.f;
    *letter *= k;
    img.w = w, img.h = height;
    img.px.resize(px.size());
    for (size_t i = 0; i < px.size(); ++i) img.px[i] = static_cast<uint8_t>(std::clamp(pale ? 255.f * std::pow(std::clamp((px[i] - lo) / (hi - lo), 0.f, 1.f), 1.8f) : px[i], 0.f, 255.f));
    return true;
}

struct ParseJob {
    std::string id;
    std::string filename;
    std::string format;
    std::string model_name;
    double model_kb = 0.0;
    int threads = 8;
    bool keep_furniture = false;  // running headers, footers and page numbers

    std::atomic<int> total_pages{0};
    std::atomic<int> pages_done{0};
    std::atomic<int> lines_done{0};
    std::chrono::steady_clock::time_point t_start;

    std::mutex mu;
    std::string status = "running";  // running, done, error
    std::string error;
    std::string output;
    std::string download_name;
    int blocks = 0;
    double total_ms = 0.0;
};

struct ServerState {
    std::string models_dir;
    std::string web_dir;
    std::string default_model;
    int threads = 8;
    std::mutex mu;
    std::map<std::string, std::shared_ptr<Recognizer>> cache;
    std::shared_ptr<MathRecognizer> math_rec;
    std::shared_ptr<PageNet> page_net;
    std::shared_ptr<TableNet> table_net;

    std::mutex job_mu;
    std::map<std::string, std::shared_ptr<ParseJob>> jobs;
    std::atomic<uint64_t> job_seq{1};

    std::vector<std::pair<std::string, double>> list_models() const {
        std::vector<std::pair<std::string, double>> out;
        if (!fs::exists(models_dir)) return out;
        for (const auto& entry : fs::directory_iterator(models_dir)) {
            if (!entry.is_regular_file()) continue;
            auto p = entry.path();
            const std::string fn = p.filename().string();
            if (p.extension() == ".binn" && fn.rfind("math_", 0) != 0 && fn.rfind("pagenet_", 0) != 0) {
                out.emplace_back(fn, static_cast<double>(entry.file_size()) / 1024.0);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    std::shared_ptr<Recognizer> get_model(const std::string& name, std::string& err) {
        if (name.empty() || name.find('/') != std::string::npos || name.find("..") != std::string::npos) {
            err = "invalid model name";
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(mu);
        auto it = cache.find(name);
        if (it != cache.end()) return it->second;
        auto rec = std::make_shared<Recognizer>();
        const std::string full = (fs::path(models_dir) / name).string();
        if (!rec->load(full, &err)) return nullptr;
        cache[name] = rec;
        return rec;
    }
};

std::string pick_best_model(const std::string& models_dir) {
    static const char* kPrefs[] = {
        "best.binn",
        "rec_retnet_13lang_40k.binn",
        "rec_retnet_13lang_38k.binn",
        "rec_retnet_13lang_36k.binn",
        "rec_retnet_13lang_26k.binn",
        "rec_retnet_w1a8_30k.binn",
    };
    for (const char* p : kPrefs) {
        if (fs::exists(fs::path(models_dir) / p)) return p;
    }
    if (fs::exists(models_dir)) {
        for (const auto& e : fs::directory_iterator(models_dir)) {
            if (e.path().extension() == ".binn") return e.path().filename().string();
        }
    }
    return "";
}

// Interleave extracted page tables into `blocks` at their true vertical y0 anchor while
// respecting multi-column flow (only pre-empting blocks that share x-overlap or span > 50% width).
void interleave_page_tables(std::vector<DocBlock>& blocks, std::vector<DocBlock>& tables,
                            const std::vector<float>& table_y0, float page_w) {
    if (tables.empty()) return;
    auto block_xrange = [](const DocBlock& b) -> std::pair<float, float> {
        if (b.x1 > b.x0) return {b.x0, b.x1};
        if (b.lines.empty()) return {0.f, 0.f};
        float x0 = b.lines[0].x0, x1 = b.lines[0].x1;
        for (const auto& l : b.lines) { x0 = std::min(x0, l.x0); x1 = std::max(x1, l.x1); }
        return {x0, x1};
    };
    // A paragraph that goes on in the next column has a part in each: the one beside the table decides.
    struct Part { float y0, x0, x1; };
    auto parts = [&](const DocBlock& b) {
        std::vector<Part> out;
        if (b.lines.empty()) { const auto [x0, x1] = block_xrange(b); return std::vector<Part>{{b.y0, x0, x1}}; }
        for (size_t i = 0; i < b.lines.size(); ++i) {
            const auto& l = b.lines[i];
            if (i == 0 || l.y1 < b.lines[i - 1].y0) out.push_back({l.y0, l.x0, l.x1});
            out.back().x0 = std::min(out.back().x0, l.x0), out.back().x1 = std::max(out.back().x1, l.x1);
        }
        return out;
    };
    for (size_t ti = 0; ti < tables.size(); ++ti) {
        const float ty0 = (ti < table_y0.size()) ? table_y0[ti] : 1e9f;
        auto [tx0, tx1] = block_xrange(tables[ti]);
        const bool twide = (page_w > 1.f) && ((tx1 - tx0) > 0.50f * page_w);
        size_t ins = blocks.size();
        for (size_t bi = 0; bi < blocks.size() && ins == blocks.size(); ++bi) {
            if (blocks[bi].lines.empty() && blocks[bi].x1 <= blocks[bi].x0) continue;
            const auto ps = parts(blocks[bi]);
            for (size_t k = 0; k < ps.size(); ++k) {
                const Part& q = ps[k];
                if (q.y0 <= ty0) continue;
                const bool beside = std::min(tx1, q.x1) > std::max(tx0, q.x0);
                if (k + 1 < ps.size() && !beside) continue;  // a later part may stand above the table
                if (twide || (page_w > 1.f && q.x1 - q.x0 > 0.50f * page_w) || beside) { ins = bi; break; }
            }
        }
        blocks.insert(blocks.begin() + static_cast<ptrdiff_t>(ins), std::move(tables[ti]));
    }
}

std::string fix_latin_confusions(const std::string& s);
std::string fix_dates(std::string s);
std::string modern_malayalam(const std::string& s);

// Share of equal characters between two readings of a line: 1 - edit distance / length, without spaces and case.
float text_similarity(const std::string& a, const std::string& b) {
    std::u32string x, y;
    for (char32_t c : decode_utf8(a)) if (c > 32) x.push_back(c < 128 ? static_cast<char32_t>(std::tolower(static_cast<int>(c))) : c);
    for (char32_t c : decode_utf8(b)) if (c > 32) y.push_back(c < 128 ? static_cast<char32_t>(std::tolower(static_cast<int>(c))) : c);
    if (x.empty() || y.empty()) return 0.f;
    std::vector<size_t> d(y.size() + 1);
    std::iota(d.begin(), d.end(), size_t{0});
    for (size_t i = 1; i <= x.size(); ++i) {
        size_t diag = d[0];
        d[0] = i;
        for (size_t j = 1; j <= y.size(); ++j) {
            const size_t up = d[j];
            d[j] = std::min({diag + (x[i - 1] != y[j - 1]), up + 1, d[j - 1] + 1});
            diag = up;
        }
    }
    return 1.f - static_cast<float>(d[y.size()]) / static_cast<float>(std::max(x.size(), y.size()));
}

// The table model sets the grid of every table without drawn columns, unless it is unsure.
void model_grid(const TableNet* net, BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules) {
    if (net && !ruled_grid(t, words, rules)) net->rebuild(t, words, rules);
}

// Share of the text that stands in words of four and more letters, in any script. Scattered signs have hardly any.
float word_share(const std::string& s) {
    size_t all = 0, in = 0, run = 0;
    auto close = [&] { in += run >= 4 ? run : 0; run = 0; };
    for (char32_t c : decode_utf8(s)) {
        if (c <= 32) { close(); continue; }
        ++all;
        if (c >= 0xC0 || std::isalpha(static_cast<int>(c))) ++run; else close();
    }
    close();
    return all ? static_cast<float>(in) / static_cast<float>(all) : 0.f;
}

// Text that may come from a font with a wrong character table: hardly any word is English. Other languages in Latin
// script also land here; the comparison with the page image then clears them. Text in other scripts is not doubted.
bool doubtful_text(const std::string& s) {
    size_t latin = 0, other = 0;
    for (char32_t c : decode_utf8(s)) { if (c > 32 && c < 0x250) ++latin; else if (c >= 0x250 && c < 0x2000) ++other; else if (c >= 0x3000) ++other; }
    return latin >= 16 && other * 4 < latin && english_ratio(s) < 0.2f;
}

// The hidden text of a scan has word boxes that do not quite fit, and wide word spaces cut its lines into pieces. Two pieces belong
// together when the rows around them have text where the gap is; a gutter between columns is there in every row.
void rejoin_lines(PdfBboxPage& page) {
    auto& v = page.lines;
    if (v.size() < 6 || v.size() > 2000) return;
    std::vector<char> gone(v.size(), 0);
    auto flat = [](const DocLine& l) { return l.x1 - l.x0 > l.y1 - l.y0 || l.text.size() <= 3; };
    for (size_t i = 0; i < v.size(); ++i) {
        for (bool more = !gone[i] && flat(v[i]) && v[i].text.compare(0, 2, "$$") != 0; more;) {
            more = false;
            DocLine& a = v[i];
            const float h = a.y1 - a.y0, cy = 0.5f * (a.y0 + a.y1);
            size_t next = v.size();
            for (size_t j = 0; j < v.size(); ++j) {
                const DocLine& b = v[j];
                if (j == i || gone[j] || !flat(b) || b.text.compare(0, 2, "$$") == 0) continue;
                const float gap = b.x0 - a.x1, hb = b.y1 - b.y0;
                if (gap < -0.2f * h || gap > 3.5f * h || std::abs(0.5f * (b.y0 + b.y1) - cy) > 0.4f * std::min(h, hb) || std::max(h, hb) > 1.7f * std::min(h, hb)) continue;
                if (next == v.size() || b.x0 < v[next].x0) next = j;
            }
            if (next == v.size()) break;
            const DocLine& b = v[next];
            const float xm = 0.5f * (a.x1 + b.x0);
            std::vector<std::pair<float, int>> rows;  // distance; 1: text on the left, 2: on the right, 4: at the gap
            for (size_t k = 0; k < v.size(); ++k) {
                if (gone[k] || k == i || k == next) continue;
                const float d = 0.5f * (v[k].y0 + v[k].y1) - cy;
                if (std::abs(d) < 0.7f * h || std::abs(d) > 9.f * h) continue;
                const int side = v[k].x0 < xm && v[k].x1 > xm ? 7 : v[k].x1 <= xm ? 1 : 2;
                auto it = std::find_if(rows.begin(), rows.end(), [&](const auto& r) { return std::abs(r.first - d) < 0.5f * h; });
                if (it == rows.end()) rows.push_back({d, side}); else it->second |= side;
            }
            const auto text = std::count_if(rows.begin(), rows.end(), [](const auto& r) { return r.second & 4; }), gutter = std::count_if(rows.begin(), rows.end(), [](const auto& r) { return r.second == 3; });
            // The first word of a line in a column whose other lines run across the gap.
            const bool first = a.text.find(' ') == std::string::npos && b.x0 - a.x1 < 1.6f * h
                && std::count_if(v.begin(), v.end(), [&](const DocLine& l) { return &l != &a && std::abs(l.x0 - a.x0) < 0.7f * h && l.x1 > b.x0 + 3.f * h; }) >= 2;
            if (!first && (b.x0 - a.x1 < 0.9f * h ? gutter >= 4 && gutter > 3 * text : text < 2 || text < 2 * gutter)) break;
            if (a.confidence >= 0.f && b.confidence >= 0.f && !a.text.empty() && !b.text.empty()) {
                const auto na = static_cast<float>(a.text.size()), nb = static_cast<float>(b.text.size());
                a.confidence = (a.confidence * na + b.confidence * nb) / (na + nb);
            }
            a.text += " " + b.text;
            a.x1 = std::max(a.x1, b.x1), a.y0 = std::min(a.y0, b.y0), a.y1 = std::max(a.y1, b.y1);
            for (auto& q : page.boxes) if (q.id == a.id) q.x1 = a.x1, q.y0 = a.y0, q.y1 = a.y1;
            std::erase_if(page.boxes, [&](const LineBox& q) { return q.id == b.id; });
            gone[next] = 1;
            more = true;
        }
    }
    std::vector<DocLine> keep;
    for (size_t i = 0; i < v.size(); ++i) if (!gone[i]) keep.push_back(std::move(v[i]));
    v = std::move(keep);
}

// The running head of a scanned page: a page number and a short title side by side in the top row, set apart from the text.
void mark_running_head(std::vector<DocLine>& lines, float page_h) {
    if (lines.size() < 7) return;
    const DocLine* top = nullptr;
    for (const auto& l : lines) if (!l.text.empty() && (!top || l.y0 < top->y0)) top = &l;
    if (!top || top->y0 > 0.2f * page_h) return;
    const float h = std::max(1.f, top->y1 - top->y0), cy = 0.5f * (top->y0 + top->y1);
    std::vector<DocLine*> row;
    for (auto& l : lines) if (std::abs(0.5f * (l.y0 + l.y1) - cy) < 0.7f * h && l.y1 - l.y0 < 2.f * h) row.push_back(&l);
    if (row.size() < 2 || row.size() > 4) return;
    std::sort(row.begin(), row.end(), [](const DocLine* a, const DocLine* b) { return a->x0 < b->x0; });
    auto page_number = [](const std::string& t) {
        size_t d = 0, other = 0;
        for (unsigned char c : t) if (std::isdigit(c)) ++d; else if (!std::strchr("[]()-. ", c)) ++other;
        return d >= 1 && d <= 4 && other == 0;
    };
    const DocLine* number = page_number(row.front()->text) ? row.front() : page_number(row.back()->text) ? row.back() : nullptr;
    size_t chars = 0;
    float bottom = 0.f, next = 1e9f;
    for (const DocLine* l : row) chars += l->text.size(), bottom = std::max(bottom, l->y1);
    if (!number || chars > 110) return;
    for (const auto& l : lines) {
        if (std::find(row.begin(), row.end(), &l) != row.end()) continue;
        next = std::min(next, l.y0);
        // In a table more numbers follow in the same column.
        if (page_number(l.text) && l.y0 < bottom + 8.f * h && l.x0 < number->x1 && l.x1 > number->x0) return;
    }
    if (next < bottom + 0.5f * h) return;
    for (DocLine* l : row) l->role = "header";
}

// Notes in the margin, line letters and line numbers stand beside the text, not in it: they follow at the end.
void take_margin_notes(std::vector<LineBox>& p_boxes, std::vector<DocLine>& p_lines, float width, std::vector<LineBox>& n_boxes, std::vector<DocLine>& n_lines) {
    std::vector<float> x0, x1;
    float widest = 0.f;
    for (const auto& b : p_boxes) widest = std::max(widest, b.x1 - b.x0);
    for (const auto& b : p_boxes) if (b.x1 - b.x0 > 0.85f * widest) x0.push_back(b.x0), x1.push_back(b.x1);
    if (p_boxes.size() == p_lines.size() && x0.size() >= 10 && widest > 0.45f * width) {
        std::sort(x0.begin(), x0.end());
        std::sort(x1.begin(), x1.end());
        const float left = x0[x0.size() / 2], right = x1[x1.size() / 2];
        auto beside = [&](const LineBox& b) {
            const float h = b.y1 - b.y0;
            if ((b.x0 < right - 0.3f * h && b.x1 > left + 0.3f * h) || b.x1 - b.x0 > 0.28f * width) return false;
            return std::any_of(p_boxes.begin(), p_boxes.end(), [&](const LineBox& o) { return o.x1 - o.x0 > 0.5f * widest && o.y0 < b.y1 && o.y1 > b.y0; });
        };
        std::vector<char> note(p_boxes.size(), 0);
        for (size_t i = 0; i < p_boxes.size(); ++i) note[i] = beside(p_boxes[i]);
        if (std::count(note.begin(), note.end(), 1) >= 2) {
            std::vector<LineBox> mb;
            std::vector<DocLine> ml;
            for (size_t i = 0; i < p_boxes.size(); ++i) {
                (note[i] ? n_boxes : mb).push_back(std::move(p_boxes[i]));
                (note[i] ? n_lines : ml).push_back(std::move(p_lines[i]));
            }
            p_boxes = std::move(mb), p_lines = std::move(ml);
        }
    }
}

// Marks that the note finder left because there was only one: a letter or digit alone, outside of the text.
void take_margin_letters(std::vector<LineBox>& p_boxes, std::vector<DocLine>& p_lines, float width, std::vector<LineBox>& n_boxes, std::vector<DocLine>& n_lines) {
    if (p_boxes.size() != p_lines.size()) return;
    const TextEdges e = find_text_edges(p_boxes, width);
    if (!e.found) return;
    size_t w = 0;
    for (size_t i = 0; i < p_boxes.size(); ++i) {
        const LineBox& b = p_boxes[i];
        if (p_lines[i].text.size() == 1 && std::isalnum(static_cast<unsigned char>(p_lines[i].text[0])) && (b.x1 < e.left(b.cy()) - 0.3f * e.h || b.x0 > e.right(b.cy()) + 0.3f * e.h)) {
            n_boxes.push_back(std::move(p_boxes[i])), n_lines.push_back(std::move(p_lines[i]));
            continue;
        }
        if (w != i) p_boxes[w] = std::move(p_boxes[i]), p_lines[w] = std::move(p_lines[i]);
        ++w;
    }
    p_boxes.resize(w), p_lines.resize(w);
}

// On an English page, accents inside of English words and single letters of other scripts are misreadings of worn print.
void clean_english_page(std::vector<DocLine>& lines) {
    std::string all;
    for (const auto& l : lines) if (l.text.compare(0, 2, "$$") != 0) all += l.text + "\n";
    if (all.size() < 300 || english_ratio(all) < 0.5f) return;
    size_t latin = 0, marked = 0;
    for (char32_t c : decode_utf8(all)) latin += c < 128 && std::isalpha(static_cast<int>(c)), marked += c >= 0xC0 && c < 0x250;
    if (marked * 50 > latin) return;  // some other language with English in it
    for (auto& l : lines) {
        if (l.text.compare(0, 2, "$$") == 0 || std::none_of(l.text.begin(), l.text.end(), [](char c) { return static_cast<unsigned char>(c) >= 0x80; })) continue;
        const std::u32string u = decode_utf8(l.text);
        size_t foreign = 0, letters = 0;
        for (char32_t c : u) foreign += c >= 0x900 && c < 0xD80, letters += c < 0x250 && (c >= 0xC0 || std::isalpha(static_cast<int>(c)));
        std::u32string o;
        for (size_t a = 0; a < u.size();) {
            if (u[a] == U' ') { o += u[a++]; continue; }
            size_t b = a;
            while (b < u.size() && u[b] != U' ') ++b;
            std::u32string t = u.substr(a, b - a);
            a = b;
            if (foreign * 4 < letters) std::erase_if(t, [](char32_t c) { return (c >= 0x900 && c < 0xD80) || c == 0x200C || c == 0x200D; });
            if (t.empty()) { if (!o.empty() && o.back() == U' ') o.pop_back(); continue; }
            for (size_t k = 0; k < t.size(); ++k) if (t[k] == 0x2030 && (t.size() == 1 || (k && t[k - 1] < 128 && std::isdigit(static_cast<int>(t[k - 1]))))) t[k] = U'%';
            if (std::any_of(t.begin(), t.end(), [](char32_t c) { return c >= 0xC0 && c < 0x250; })) {
                std::u32string plain;
                std::string word;
                for (char32_t c : t) {
                    const char32_t q = c >= 0xC0 && c < 0x250 ? base_letter(c) : c;
                    plain += q;
                    if (q < 128 && std::isalpha(static_cast<int>(q))) word += static_cast<char>(std::tolower(static_cast<int>(q)));
                }
                // Inside a French or German phrase the accent is right: the words beside it must be English as well.
                auto beside = [&](bool next) {
                    std::string w;
                    if (next) {
                        size_t k = a;
                        while (k < u.size() && u[k] == U' ') ++k;
                        for (; k < u.size() && u[k] != U' '; ++k) if (u[k] >= 0x80) return false; else if (std::isalpha(static_cast<int>(u[k]))) w += static_cast<char>(std::tolower(static_cast<int>(u[k])));
                    } else {
                        size_t k = o.size();
                        while (k > 0 && o[k - 1] == U' ') --k;
                        for (; k > 0 && o[k - 1] != U' '; --k) if (o[k - 1] >= 0x80) return false; else if (std::isalpha(static_cast<int>(o[k - 1]))) w.insert(w.begin(), static_cast<char>(std::tolower(static_cast<int>(o[k - 1]))));
                    }
                    return w.size() < 2 || english_word(w);
                };
                if ((word.size() >= 3 && english_word(word) && beside(false) && beside(true)) || t.size() == 1) t = plain;
            }
            o += t;
        }
        l.text = encode_utf8(o);
    }
}

// Pictures on a page image, in pixels: whole ones, and bar charts put together from their bars.
std::vector<PdfRule> pictures_on(const GrayImage& img, const std::vector<PictureBox>& text, const std::vector<PictureBox>& tables) {
    std::vector<PdfRule> out, bars, words;
    for (const auto& b : find_pictures(img, text, tables)) (b.bar ? bars : out).push_back({b.x0, b.y0, b.x1, b.y1});
    const float s = 300.f / static_cast<float>(img.w);  // so that a pixel of play in the feet of the bars is allowed
    for (auto& b : bars) b = {b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s};
    for (const auto& t : text) words.push_back({t.x0 * s, t.y0 * s, t.x1 * s, t.y1 * s});
    for (const auto& c : find_bar_charts(bars, words, 300.f, static_cast<float>(img.h) * s, true)) {
        const PdfRule r{c.x0 / s, c.y0 / s, c.x1 / s, c.y1 / s};
        std::erase_if(out, [&](const PdfRule& o) { return o.x0 > r.x0 - 4 && o.y0 > r.y0 - 4 && o.x1 < r.x1 + 4 && o.y1 < r.y1 + 4; });
        out.push_back(r);
    }
    return out;
}

// Scattered letters that a reader sees in a photograph: short pieces, formulas and words of no language.
bool photo_scrap(const DocLine& l, bool sure) {
    if (l.text.compare(0, 2, "$$") == 0) return true;
    size_t letters = 0, signs = 0;
    for (char32_t c : decode_utf8(l.text)) (c > 0xBF || std::isalnum(static_cast<int>(c)) ? letters : signs) += c > 32;
    return letters <= 3 || signs * 2 > letters || (!sure && letters <= 8);
}
void drop_photo_scraps(std::vector<DocLine>& lines, const std::vector<PictureBox>& pictures, float page_area, float sx, float sy) {
    std::erase_if(lines, [&](const DocLine& l) {
        const float cx = 0.5f * (l.x0 + l.x1) * sx, cy = 0.5f * (l.y0 + l.y1) * sy;
        for (const auto& p : pictures)
            if (p.photo && (p.x1 - p.x0) * (p.y1 - p.y0) > 0.015f * page_area && cx > p.x0 && cx < p.x1 && cy > p.y0 && cy < p.y1) return photo_scrap(l, l.confidence >= 0.85f);
        return false;
    });
}

// Words and names at an angle out of drawn or painted letters.
void add_labels(const std::vector<ReadLabel>& found, std::vector<TWord>& words, std::vector<ChartLabel>& slanted) {
    for (const auto& l : found) {
        if (!l.level) { slanted.push_back({l.x, l.y, l.text, {}}); continue; }
        const float per = (l.x1 - l.x0) / static_cast<float>(l.text.size());
        for (size_t a = 0; a < l.text.size();) {
            size_t b = l.text.find(' ', a);
            if (b == std::string::npos) b = l.text.size();
            if (b > a) words.push_back({l.x0 + per * static_cast<float>(a), l.y0, std::min(l.x1, l.x0 + per * (static_cast<float>(b) + 0.4f)), l.y1, l.text.substr(a, b - a)});
            a = b + 1;
        }
    }
}

// Bar charts that a page holds as pictures: areas of even colour are the bars, the letters are read from the picture.
std::vector<ReadChart> picture_charts(const std::string& pdf, const GlyphPage& gp, const std::function<const GrayImage*()>& grey_page, const std::string& prefix, const Recognizer& rec, int threads) {
    std::vector<ReadChart> out;
    std::vector<PdfRule> pics;
    for (const auto& im : gp.images) {
        if (im.photo) continue;
        PdfRule r = im;
        r = {std::max(r.x0, 0.f), std::max(r.y0, 0.f), std::min(r.x1, gp.width), std::min(r.y1, gp.height)};
        if (r.x1 - r.x0 > 110.f && r.y1 - r.y0 > 70.f && (r.x1 - r.x0) * (r.y1 - r.y0) < 0.8f * gp.width * gp.height) pics.push_back(r);
    }
    // The page is already there in grey. Only a picture with even areas is worth its colours.
    if (pics.empty() || pics.size() > 6 || gp.width * gp.height > 2e6f) return out;
    if (const GrayImage* grey = grey_page()) {
        const GrayImage& seen = *grey;
        const float q = static_cast<float>(seen.w) / gp.width;
        std::erase_if(pics, [&](const PdfRule& r) {
            const int x0 = static_cast<int>(r.x0 * q), y0 = static_cast<int>(r.y0 * q), w = std::min(seen.w, static_cast<int>(r.x1 * q)) - x0, h = std::min(seen.h, static_cast<int>(r.y1 * q)) - y0;
            if (w < 80 || h < 60) return true;
            size_t flat = 0, all = 0;
            for (int y = 0; y < h; y += 3)
                for (int x = 2; x < w; x += 3) {
                    const uint8_t* p = seen.px.data() + static_cast<size_t>(y0 + y) * static_cast<size_t>(seen.w) + static_cast<size_t>(x0 + x);
                    ++all, flat += std::abs(p[0] - p[-2]) < 5;
                }
            return flat * 10 < all * 8;
        });
    }
    if (pics.empty()) return out;
    const std::string page = std::to_string(gp.page_idx + 1);
    std::string log;
    constexpr int kDpi = 250;
    if (!run_exec_capture({"pdftoppm", "-cropbox", "-r", std::to_string(kDpi), "-f", page, "-l", page, "-singlefile", pdf, prefix}, log)) return out;
    const std::string path = prefix + ".ppm", data = read_file_str(path);
    std::error_code ec;
    fs::remove(path, ec);
    int w = 0, h = 0, top = 0, at = 0;
    if (std::sscanf(data.c_str(), "P6 %d %d %d%n", &w, &h, &top, &at) != 3 || w <= 0 || h <= 0 || data.size() < static_cast<size_t>(at) + 1 + 3 * static_cast<size_t>(w) * static_cast<size_t>(h)) return out;
    const auto* rgb = reinterpret_cast<const uint8_t*>(data.data()) + at + 1;
    const float scale = static_cast<float>(w) / gp.width;
    for (const auto& r : pics) {
        const int x0 = static_cast<int>(r.x0 * scale), y0 = static_cast<int>(r.y0 * scale), cw = std::min(w, static_cast<int>(r.x1 * scale)) - x0, ch = std::min(h, static_cast<int>(r.y1 * scale)) - y0;
        if (cw < 100 || ch < 100) continue;
        std::vector<uint32_t> px(static_cast<size_t>(cw) * static_cast<size_t>(ch));
        GrayImage gray;
        gray.w = cw, gray.h = ch, gray.px.resize(px.size());
        size_t flat = 0;
        for (int y = 0; y < ch; ++y)
            for (int x = 0; x < cw; ++x) {
                const uint8_t* p = rgb + 3 * (static_cast<size_t>(y0 + y) * static_cast<size_t>(w) + static_cast<size_t>(x0 + x));
                const size_t k = static_cast<size_t>(y) * static_cast<size_t>(cw) + static_cast<size_t>(x);
                px[k] = static_cast<uint32_t>(p[0]) << 16 | static_cast<uint32_t>(p[1]) << 8 | p[2];
                gray.px[k] = static_cast<uint8_t>((299 * p[0] + 587 * p[1] + 114 * p[2]) / 1000);
                if (x > 1) { const uint8_t* q = p - 6; flat += std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2]) < 9; }
            }
        if (flat * 10 < px.size() * 8) continue;  // a photograph
        const auto shapes = painted_shapes(px, cw, ch, scale);
        if (std::count_if(shapes.begin(), shapes.end(), [](const ChartFill& f) { return f.box && std::max(f.x1 - f.x0, f.y1 - f.y0) > 8.f; }) < 3) continue;
        auto letters = letter_shapes(gray, scale);
        // Dark bars and legend patches are no letters.
        std::erase_if(letters, [&](const LetterShape& l) { return std::any_of(shapes.begin(), shapes.end(), [&](const ChartFill& f) { return f.box && std::min(f.x1 - f.x0, f.y1 - f.y0) > 2.5f && std::abs(f.x0 - l.x0) < 1 && std::abs(f.x1 - l.x1) < 1 && std::abs(f.y0 - l.y0) < 1 && std::abs(f.y1 - l.y1) < 1; }); });
        std::vector<TWord> words;
        std::vector<ChartLabel> slanted;
        add_labels(read_drawn_labels(letters, gray, scale, rec, threads), words, slanted);
        for (auto& c : read_charts(shapes, {}, words, static_cast<float>(cw) / scale, static_cast<float>(ch) / scale, slanted)) {
            c.x0 += r.x0, c.x1 += r.x0, c.y0 += r.y0, c.y1 += r.y0;
            c.used.clear();
            out.push_back(std::move(c));
        }
    }
    return out;
}

// Puts figure blocks at their places between the blocks of a page.
void add_figures(Document& doc, const std::vector<PdfRule>& found, int page, float width) {
    std::vector<DocBlock> figs;
    std::vector<float> fy;
    for (const auto& r : found) {
        // A chart that was read is reported once, with the larger of the two regions.
        bool read = false;
        for (auto& b : doc.blocks) {
            if (!b.chart) continue;
            const float in = std::max(0.f, std::min(b.x1, r.x1) - std::max(b.x0, r.x0)) * std::max(0.f, std::min(b.y1, r.y1) - std::max(b.y0, r.y0));
            if (in < 0.5f * std::min((b.x1 - b.x0) * (b.y1 - b.y0), (r.x1 - r.x0) * (r.y1 - r.y0))) continue;
            read = true;
            b.x0 = std::min(b.x0, r.x0), b.y0 = std::min(b.y0, r.y0), b.x1 = std::max(b.x1, r.x1), b.y1 = std::max(b.y1, r.y1);
            break;
        }
        if (read) continue;
        DocBlock b;
        b.role = "figure", b.page_idx = page;
        b.x0 = r.x0, b.y0 = r.y0, b.x1 = r.x1, b.y1 = r.y1;
        figs.push_back(std::move(b));
        fy.push_back(r.y0);
    }
    interleave_page_tables(doc.blocks, figs, fy, width);
}

// Share of the Indic words that no writer can have typed: they begin with a dependent vowel sign or carry two in a row. Fonts whose
// character table names the wrong letters give many. 0 when there are fewer than five such words.
float broken_indic(const std::string& s) {
    size_t words = 0, bad = 0;
    bool in = false, broken = false, sign = false;
    auto close = [&] { words += in; bad += in && broken; in = broken = sign = false; };
    for (char32_t c : decode_utf8(s)) {
        if (c < 0x900 || c >= 0xD80) { if (c != 0x200C && c != 0x200D) close(); continue; }
        const uint32_t k = (c - 0x900) % 0x80;
        const bool vowel = k >= 0x3E && k <= 0x4C;
        if (k == 0x64 || k == 0x65) { close(); continue; }
        if (vowel && (!in || (sign && k != 0x3E))) broken = true;  // e + aa is an o typed in two parts
        in = true, sign = vowel;
    }
    close();
    return bad >= 5 ? static_cast<float>(bad) / static_cast<float>(words) : 0.f;
}

// Lines of neighbouring text columns read as table rows: sentences run on from one row to the next.
bool newspaper_columns(const std::vector<std::vector<std::string>>& rows) {
    size_t longc = 0, runs_on = 0;
    for (size_t r = 1; r < rows.size(); ++r)
        for (size_t c = 0; c < std::min(rows[r].size(), rows[r - 1].size()); ++c) {
            const std::string &up = rows[r - 1][c], &t = rows[r][c];
            if (t.empty() || std::count(t.begin(), t.end(), ' ') < 4) continue;
            ++longc;
            runs_on += !up.empty() && std::islower(static_cast<unsigned char>(t[0])) && !std::strchr(".:;!?", up.back());
        }
    return longc >= 8 && runs_on * 3 >= longc;
}

// The text layer reports the full height of the font, with the empty space above the capitals. The box of a line
// should enclose what is visible: from the top of the tallest kind of letter in it to the baseline or the descenders.
void fit_to_ink(DocLine& l, const GlyphPage& page) {
    const std::string text = styles_removed(l.text);
    if (text.empty() || std::any_of(text.begin(), text.end(), [](unsigned char c) { return c > 0xC9; })) return;  // Latin only
    float top = 1e9f, bottom = -1e9f;
    for (const auto& g : page.glyphs) {
        if (g.base <= l.y0 || g.base > l.y1 + 0.5f || g.x < l.x0 - 1.f || g.x > l.x1 + 1.f || g.uni <= 32) continue;
        const bool tall = g.uni > 127 || std::isupper(static_cast<int>(g.uni)) || std::isdigit(static_cast<int>(g.uni)) || std::strchr("bdfhijklt()[]{}/|\"'!?&%$#@*", static_cast<int>(g.uni));
        const bool deep = g.uni < 128 && std::strchr("gjpqyQ()[]{}|,;/@$", static_cast<int>(g.uni));
        top = std::min(top, g.base - (tall ? 0.73f : 0.52f) * g.size);
        bottom = std::max(bottom, g.base + (deep ? 0.21f : 0.01f) * g.size);
    }
    if (top > bottom) return;
    l.y0 = std::clamp(top, l.y0, l.y1);
    l.y1 = std::clamp(bottom, l.y0, l.y1);
}

// Drawings, maps and photographs also contain straight lines. A real table is mostly filled, with readable cells.
bool legible(const std::vector<std::vector<std::string>>& rows) {
    size_t cells = 0, filled = 0, good = 0;
    for (const auto& r : rows)
        for (const auto& c : r) {
            ++cells;
            if (c.empty()) continue;
            ++filled;
            if (c == "$" || c == "-" || c == "\xE2\x82\xAC" || c == "\xC2\xA3" || c == "\xE2\x80\x93" || c == "\xE2\x80\x94" || c == "%") { ++good; continue; }  // a column of signs
            size_t alnum = 0, other = 0;
            for (unsigned char ch : c) { alnum += std::isalnum(ch) != 0; other += ch > ' ' && !std::isalnum(ch); }
            good += alnum >= 1 && alnum >= other && (alnum >= 2 || std::isdigit(static_cast<unsigned char>(c[0])));
        }
    return filled * 10 >= cells * 4 && good * 10 >= filled * 7;
}

// Scraps of handwriting or stains, read without confidence, that happen to stand in columns: hardly any number or English word.
// `sure`: mean confidence of the reading. Other languages are read with confidence when they are read at all.
bool scraps(const std::vector<std::vector<std::string>>& rows, float sure) {
    if (sure >= 0.9f) return false;
    static const std::unordered_set<std::string> known = [] { const auto w = english_words(); return std::unordered_set<std::string>(w.begin(), w.end()); }();
    size_t all = 0, good = 0;
    for (const auto& r : rows)
        for (const auto& c : r) {
            std::istringstream words(styles_removed(c));
            for (std::string w; words >> w;) {
                std::string letters;
                size_t digits = 0, foreign = 0;
                for (unsigned char ch : w) { if (std::isalpha(ch)) letters.push_back(static_cast<char>(std::tolower(ch))); digits += std::isdigit(ch) != 0, foreign += ch >= 0xE0 && ch < 0xE2; }
                ++all, good += foreign > 0 || (digits > 0 && digits >= letters.size()) || (letters.size() >= 3 && known.count(letters) > 0) || (letters.size() >= 5 && letters.size() * 10 >= w.size() * 8);  // pieces of writing are short in any language
            }
        }
    return all > 0 && good * 100 < all * 45;
}

// A line of running text: at least three words, which make up most of it.
bool running_text(const std::string& t) {
    int words = 0, run = 0, in_words = 0, n = 0;
    for (char32_t c : decode_utf8(t + " ")) {
        const bool alpha = c < 128 ? std::isalpha(static_cast<int>(c)) != 0 : (c >= 0xC0 && c < 0x250) || (c >= 0x900 && c < 0x1200);
        n += c > 32;
        if (alpha) { ++run; continue; }
        if (run >= 3) ++words, in_words += run;
        run = 0;
    }
    // Letters of a formula read as scraps ("y = dad t oyf + f"): next to an equals sign, words of three letters prove nothing.
    if (t.find('=') != std::string::npos && in_words * 10 < words * 37) return false;
    return words >= 3 && in_words * 10 >= n * 5;
}

// A line that is a formula by its reading alone: hardly any words, and an equals sign, brackets or operators.
bool formula_like(const std::string& t) {
    int words = 0, run = 0, ops = 0, eq = 0, digits = 0, letters = 0, n = 0;
    const int word = t.find('=') != std::string::npos ? 4 : 3;
    for (char32_t c : decode_utf8(t + " ")) {
        const bool alpha = c < 128 ? std::isalpha(static_cast<int>(c)) != 0 : (c >= 0xC0 && c < 0x250) || (c >= 0x900 && c < 0x1200);
        if (alpha) { ++run; ++letters; ++n; continue; }
        words += run >= word;
        run = 0;
        if (c <= 32) continue;
        ++n;
        if (c >= '0' && c <= '9') ++digits;
        else if (c == '=') ++eq;
        else if (c < 128 ? std::strchr("+<>/^|{}[]()", static_cast<int>(c)) != nullptr : (c >= 0x370 && c < 0x400) || (c >= 0x2190 && c < 0x2300) || c == 0x2014 || c == 0x2212 || c == 0xB1 || c == 0xD7) ++ops;
    }
    if (n < 4 || letters + digits < 2 || letters == 0) return false;
    // "(2) [1917] 2 K.B. 433." is a law report, not a formula.
    for (size_t i = 0; eq == 0 && i + 5 < t.size(); ++i)
        if ((t[i] == '[' || t[i] == '(') && (t[i + 5] == ']' || t[i + 5] == ')') && (t[i + 1] == '1' || t[i + 1] == '2') && std::all_of(t.begin() + static_cast<long>(i) + 1, t.begin() + static_cast<long>(i) + 5, [](char c) { return c >= '0' && c <= '9'; })
            && std::any_of(t.begin() + static_cast<long>(i) + 6, t.end(), [](char c) { return c >= 'A' && c <= 'Z'; })) return false;
    return words <= 1 && (eq >= 1 || ops * 5 >= n) && eq + ops >= 1 && !(eq == 0 && ops < 3);
}

// Tables on a page image. `lines` are the recognized lines of `boxes`, in pixels. Lines with wide gaps are read again
// cell by cell, turned into words, and given to the same table builder as the words of a PDF text layer.
// `taken` marks the lines that went into a table.
// "$$n=115$$" as plain text; empty when it is a real formula.
std::string plain_formula(std::string s) {
    std::erase(s, '$');
    static const std::pair<const char*, const char*> kSign[] = {{"\\pm", "\xC2\xB1"}, {"\\leq", "\xE2\x89\xA4"}, {"\\geq", "\xE2\x89\xA5"}, {"\\le", "\xE2\x89\xA4"}, {"\\ge", "\xE2\x89\xA5"}, {"\\times", "\xC3\x97"},
                                                               {"\\%", "%"}, {"\\,", " "}, {"\\ ", " "}, {"~", " "}, {"{,}", ","}, {"\\left", ""}, {"\\right", ""}, {"\\quad", " "}};
    for (const auto& [from, to] : kSign) for (size_t p; (p = s.find(from)) != std::string::npos;) s.replace(p, std::strlen(from), to);
    if (s.find_first_of("\\{}^_&") != std::string::npos) return "";
    s.erase(std::unique(s.begin(), s.end(), [](char a, char b) { return a == ' ' && b == ' '; }), s.end());
    if (!s.empty() && s.front() == ' ') s.erase(0, 1);
    if (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

// The table between rules of the same width: from the first such rule to the last one, or to the end of the table when nothing
// closes it. A heading above the first full rule of its columns and a part that was taken for a table of its own come in.
void grow_to_frames(std::vector<BuiltTable>& built, const std::vector<TWord>& words, const std::vector<TRule>& rules, bool whole, const TableNet* net) {
    if (words.empty()) return;
    std::vector<float> hs;
    for (const auto& w : words) hs.push_back(w.y1 - w.y0);
    std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
    const float h = hs[hs.size() / 2];
    // Pieces of rules at one height count as one rule.
    struct Wide { float y, x0, x1, ink; };
    std::vector<TRule> level;
    for (const auto& q : rules) if (q.x1 - q.x0 > 3 * (q.y1 - q.y0)) level.push_back(q);
    std::sort(level.begin(), level.end(), [](const TRule& a, const TRule& b) { return a.y0 + a.y1 < b.y0 + b.y1; });
    std::vector<Wide> wide;
    for (const auto& q : level) {
        const float y = 0.5f * (q.y0 + q.y1);
        if (!wide.empty() && y - wide.back().y < 0.25f * h) { auto& w = wide.back(); w.x0 = std::min(w.x0, q.x0), w.x1 = std::max(w.x1, q.x1), w.ink += q.x1 - q.x0; }
        else wide.push_back({y, q.x0, q.x1, q.x1 - q.x0});
    }
    // Lines of text without a gap across most of the width are prose, not rows.
    auto prose_between = [&](float x0, float x1, float y0, float y1) {
        std::vector<const TWord*> in;
        for (const auto& w : words) if (const float cy = 0.5f * (w.y0 + w.y1), cx = 0.5f * (w.x0 + w.x1); cy > y0 && cy < y1 && cx > x0 - h && cx < x1 + h) in.push_back(&w);
        int lines = 0;
        for (const auto* a : in) {
            if (std::any_of(in.begin(), in.end(), [&](const TWord* b) { return b->x0 < a->x0 && std::abs(b->y0 + b->y1 - a->y0 - a->y1) < h; })) continue;  // not the first of its line
            float end = a->x1;
            for (bool more = true; more;) {
                more = false;
                for (const auto* b : in) if (std::abs(b->y0 + b->y1 - a->y0 - a->y1) < h && b->x1 > end && b->x0 < end + 0.9f * h) end = b->x1, more = true;
            }
            lines += end - a->x0 > 0.75f * (x1 - x0);
        }
        return lines >= 2;
    };
    // A picture that holds rows of entries and no prose is one table, whatever pieces were found.
    if (whole) {
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (const auto& w : words) x0 = std::min(x0, w.x0), y0 = std::min(y0, w.y0), x1 = std::max(x1, w.x1), y1 = std::max(y1, w.y1);
        size_t most = 1;
        for (const auto& t : built) most = std::max(most, t.cuts.size());
        BuiltTable b;
        const int rows = table_like_rows(words);
        const bool prose = prose_between(x0, x1, y0 - 1, y1 + 1);
        const bool made = rows >= 3 && !prose && build_table_region(words, rules, x0 - 1, y0 - 1, x1 + 1, y1 + 1, b);
        if (made && b.cuts.size() + 1 >= most) { built.assign(1, std::move(b)); return; }
        if (!made && !prose && rows >= 4 && net) {  // the table model alone
            b = BuiltTable{};
            b.x0 = x0, b.y0 = y0, b.x1 = x1, b.y1 = y1, b.block.role = "table";
            if (net->rebuild(b, words, rules) && b.cuts.size() + 1 >= most) { built.assign(1, std::move(b)); return; }
        }
    }
    for (size_t i = 0; i < built.size(); ++i) {
        const BuiltTable t = built[i];
        float y0 = t.y0, y1 = t.y1, x0 = t.x0, x1 = t.x1;
        for (const auto& w : wide) {
            if (w.ink < 0.6f * (w.x1 - w.x0) || w.x0 > t.x0 + 2 * h || w.x1 < t.x1 - 2 * h || t.x1 - t.x0 < 0.55f * (w.x1 - w.x0)) continue;
            const float gap = w.y < t.y0 ? t.y0 - w.y : w.y - t.y1;
            if (gap <= 0 || gap > 14 * h || prose_between(w.x0, w.x1, std::min(w.y, t.y1), std::max(w.y, t.y0))) continue;
            y0 = std::min(y0, w.y), y1 = std::max(y1, w.y), x0 = std::min(x0, w.x0), x1 = std::max(x1, w.x1);
        }
        if (t.y0 - y0 < 0.8f * h && y1 - t.y1 < 0.8f * h) continue;
        BuiltTable b;
        if (!build_table_region(words, rules, x0 - 1, y0 - 1, x1 + 1, y1 + 1, b)) continue;
        if (b.y1 - b.y0 < t.y1 - t.y0 - h || b.cuts.size() * 2 < t.cuts.size()) continue;
        built[i] = std::move(b);
        for (size_t k = built.size(); k-- > 0;) {
            const float cx = 0.5f * (built[k].x0 + built[k].x1), cy = 0.5f * (built[k].y0 + built[k].y1);
            if (k != i && cx > x0 && cx < x1 && cy > y0 && cy < y1) { built.erase(built.begin() + static_cast<long>(k)); if (k < i) --i; }
        }
    }
}

std::vector<BuiltTable> image_tables(const GrayImage& img, const std::vector<LineBox>& boxes, const std::vector<DocLine>& lines,
                                     const Recognizer& rec, int workers, bool ruled_only, std::vector<char>& taken, const TableNet* net, bool whole = false) {
    taken.assign(lines.size(), 0);
    if (lines.size() < 3) return {};
    std::vector<float> hs;
    for (const auto& b : boxes) hs.push_back(b.y1 - b.y0);
    std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
    const float h = std::max(6.f, hs[hs.size() / 2]);
    auto rules = detect_image_rules(img);
    // Cells are too short to tell the script: use the one that most of the page is written in.
    std::map<std::string, size_t> script;
    size_t chars = 0;
    for (const auto& l : lines) { script[l.lang] += l.text.size(); chars += l.text.size(); }
    std::string main_lang;
    for (const auto& [l, n] : script) if (n * 10 >= chars * 6) main_lang = l;
    struct Cell { LineBox box; std::string text; bool read; std::string lang; float sure; };
    std::vector<Cell> cells;
    struct Split { size_t first, count, line; };  // the cells of a line
    std::vector<Split> split;
    size_t multi = 0;
    // Underlined words and links are no table rules: such a line begins or ends in the middle of running text.
    {
        auto under = [&](const TRule& r, bool part) {
            if (r.x1 - r.x0 < 4.f * (r.y1 - r.y0)) return false;
            // The border of a cell meets the lines at its sides; an underline ends in the open.
            const float ry = 0.5f * (r.y0 + r.y1);
            if (std::any_of(rules.begin(), rules.end(), [&](const TRule& v) { return v.y1 - v.y0 > 4.f * (v.x1 - v.x0) && v.x1 > r.x0 - 4 && v.x0 < r.x1 + 4 && v.y0 < ry + 4 && v.y1 > ry - 4; })) return false;
            for (size_t i = 0; i < boxes.size(); ++i) {
                const LineBox& b = boxes[i];
                const float y = 0.5f * (r.y0 + r.y1);
                if (y < b.y1 - 0.45f * h || y > b.y1 + 0.3f * h || r.x0 < b.x0 - h || r.x1 > b.x1 + h) continue;
                const bool inside = r.x0 > b.x0 + h || r.x1 < b.x1 - h;
                if (inside != part || split_line_cells(img, b, {}, 0.8f * h).size() > 1) continue;
                return true;
            }
            return false;
        };
        const size_t all = rules.size();
        std::vector<TRule> kept = rules;
        std::erase_if(kept, [&](const TRule& r) { return under(r, true); });
        if (all - kept.size() >= 2) std::erase_if(kept, [&](const TRule& r) { return under(r, false); });
        rules = std::move(kept);
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].text.empty()) continue;
        if (lines[i].text.compare(0, 2, "$$") == 0) {
            if (std::string t = plain_formula(lines[i].text); !t.empty()) cells.push_back({boxes[i], std::move(t), true, "en", lines[i].confidence});
            continue;
        }
        auto parts = split_line_cells(img, boxes[i], rules, 0.8f * h);
        multi += parts.size() >= 2;
        const std::string& lang = main_lang.empty() ? lines[i].lang : main_lang;
        if (parts.size() < 2) cells.push_back({boxes[i], lines[i].text, lang == lines[i].lang, lang, lines[i].confidence});
        else {
            split.push_back({cells.size(), parts.size(), i});
            for (auto& b : parts) cells.push_back({std::move(b), "", false, lang, 0.f});
        }
    }
    if (rules.size() < 2 && multi < 3 && !whole) return {};
    // Beside formulas, short rules are fraction bars, roots and brackets.
    const auto formulas = std::count_if(lines.begin(), lines.end(), [](const DocLine& l) { return l.text.compare(0, 2, "$$") == 0 && plain_formula(l.text).empty(); });
    const auto borders = formulas == 0 ? static_cast<long>(rules.size()) : std::count_if(rules.begin(), rules.end(), [&](const TRule& r) { return std::max(r.x1 - r.x0, r.y1 - r.y0) > 6.f * h; });
    // Without rules, the gaps of at least three rows must stand above each other. In prose they do not.
    if (borders < 4) {
        std::vector<std::pair<float, int>> ends;  // a gap opens or closes
        for (size_t c = 1; c < cells.size(); ++c)
            if (!cells[c].read && !cells[c - 1].read && std::abs(cells[c].box.y0 - cells[c - 1].box.y0) < 1.f && cells[c].box.x0 > cells[c - 1].box.x1) ends.push_back({cells[c - 1].box.x1, 1}), ends.push_back({cells[c].box.x0, -1});
        for (size_t i = 0; i < boxes.size(); ++i)  // entries that the line finder already set apart
            for (size_t j = 0; j < boxes.size(); ++j) {
                if (i == j || std::abs(boxes[i].y0 + boxes[i].y1 - boxes[j].y0 - boxes[j].y1) > 0.6f * h || boxes[j].x0 <= boxes[i].x1) continue;
                if (std::any_of(boxes.begin(), boxes.end(), [&](const LineBox& b) { return std::abs(b.y0 + b.y1 - boxes[i].y0 - boxes[i].y1) < 0.6f * h && b.x0 > boxes[i].x1 && b.x1 < boxes[j].x0; })) continue;
                ends.push_back({boxes[i].x1, 1}), ends.push_back({boxes[j].x0, -1});
            }
        std::sort(ends.begin(), ends.end());
        int open = 0, most = 0;
        for (const auto& [x, d] : ends) open += d, most = std::max(most, open);
        if (most < 3 && !whole) return {};
    }
    // The rows of formulas have wide spaces, too, but no ruling lines: nothing to look for, and every cell would be read again.
    if (borders < 4 && formulas >= 3) return {};
    // The builder works in points: scale the long side to a letter page.
    const float k = 792.f / static_cast<float>(std::max(img.w, img.h));
    const float W = static_cast<float>(img.w) * k, H = static_cast<float>(img.h) * k;
    std::vector<TRule> tr;
    for (const auto& q : rules) tr.push_back({q.x0 * k, q.y0 * k, q.x1 * k, q.y1 * k});
    auto add_words = [&](const LineBox& box, const std::string& t, std::vector<TWord>& to) {
        const float per = (box.x1 - box.x0) / static_cast<float>(std::max<size_t>(1, t.size()));
        for (size_t a = 0; a < t.size();) {
            if (t[a] == ' ') { ++a; continue; }
            size_t b = t.find(' ', a);
            if (b == std::string::npos) b = t.size();
            to.push_back({(box.x0 + per * static_cast<float>(a)) * k, box.y0 * k, (box.x0 + per * static_cast<float>(b)) * k, box.y1 * k, t.substr(a, b - a)});
            a = b;
        }
    };
    // Reading the cells is most of the work, and most scans have no table: try first with the words of the lines, dealt out to the
    // cells by width, and with a number in every cell. Without a table in either there is nothing to read. A few cells are always
    // read: on receipts the guess can miss a table, and they cost little.
    if (!whole && std::count_if(cells.begin(), cells.end(), [](const Cell& c) { return !c.read; }) > 40) {
        auto promising = [&](bool numbers) {
            std::vector<std::string> text;
            for (const auto& c : cells) text.push_back(c.text);
            for (const auto& s : split) {
                std::vector<std::string> w;
                size_t all = 0;
                std::istringstream in(lines[s.line].text);
                for (std::string t; in >> t;) all += t.size() + 1, w.push_back(std::move(t));
                float wide = 0.f, x = 0.f;
                for (size_t c = s.first; c < s.first + s.count; ++c) wide += cells[c].box.x1 - cells[c].box.x0;
                size_t next = 0, used = 0;
                for (size_t c = s.first; c < s.first + s.count; ++c) {
                    std::string& t = text[c];
                    t.clear(), x += cells[c].box.x1 - cells[c].box.x0;
                    for (; next < w.size() && (c + 1 == s.first + s.count || static_cast<float>(used) + 0.5f * static_cast<float>(w[next].size()) < x / wide * static_cast<float>(all)); ++next) t += (t.empty() ? "" : " ") + w[next], used += w[next].size() + 1;
                    if (numbers || t.empty()) t = "12.5";
                }
            }
            std::vector<TWord> words;
            for (size_t c = 0; c < cells.size(); ++c) add_words(cells[c].box, text[c], words);
            const auto ruled = build_ruled_tables(words, tr, W, H);
            return !ruled.empty() || (!ruled_only && !build_aligned_tables(words, tr, W, ruled).empty());
        };
        if (!promising(false) && !promising(true)) return {};
    }
    parallel_for(static_cast<int>(cells.size()), workers, [&](int k) {
        Cell& c = cells[static_cast<size_t>(k)];
        if (c.read) return;
        GrayImage cr = crop_line(img, c.box, 3);
        RecResult first = rec.recognize(cr.px.data(), cr.w, cr.h, c.lang);
        if (first.confidence < 0.9f) rec.second_look(cr.px.data(), cr.w, cr.h, first, c.lang);
        c.text = std::move(first.text), c.sure = first.confidence;
        if (c.lang == "en") c.text = fix_dates(fix_latin_confusions(c.text));
        if (c.lang == "ml") c.text = modern_malayalam(c.text);
    });
    for (auto& c : cells)
        if (c.text.size() > 3 && c.text.front() == '$' && c.text.back() == '$')
            if (std::string t = plain_formula(c.text); !t.empty()) c.text = std::move(t);
    for (auto& c : cells) {  // dot leaders
        const size_t n = c.text.find_last_not_of(". ") + 1;
        if (n > 0 && std::count(c.text.begin() + static_cast<long>(n), c.text.end(), '.') >= 4) c.text.resize(n);
    }
    // A dollar sign alone in its cell reads as "S".
    {
        std::vector<size_t> hit;
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i].text != "S" && cells[i].text != "s" && cells[i].text != "\xC2\xA7") continue;
            const LineBox& b = cells[i].box;
            const Cell* next = nullptr;
            for (const auto& c : cells) if (c.box.x0 > b.x1 - 1 && std::abs(c.box.y0 + c.box.y1 - b.y0 - b.y1) < b.y1 - b.y0 && (!next || c.box.x0 < next->box.x0)) next = &c;
            if (next && !next->text.empty() && (std::isdigit(static_cast<unsigned char>(next->text[0])) || next->text[0] == '(')) hit.push_back(i);
        }
        if (hit.size() >= 2) for (size_t i : hit) cells[i].text = "$";
    }
    std::vector<TWord> words;
    std::vector<float> sure;  // for every word
    for (const auto& c : cells) add_words(c.box, c.text, words), sure.resize(words.size(), c.sure);
    auto built = build_ruled_tables(words, tr, W, H);
    if (!ruled_only) for (auto& t : build_aligned_tables(words, tr, W, built)) built.push_back(std::move(t));
    std::erase_if(built, [](const BuiltTable& t) {
        size_t cols = 0;
        for (const auto& row : t.block.table_rows) cols = std::max(cols, row.size());
        return t.block.table_rows.size() < 2 || cols < 2 || prose_like(t.block.table_rows) || !legible(t.block.table_rows);
    });
    if (!ruled_only) grow_to_frames(built, words, tr, whole, net);
    std::erase_if(built, [&](const BuiltTable& t) {
        float sum = 0, count = 0;
        for (size_t i = 0; i < words.size(); ++i)
            if (const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1); cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) sum += sure[i] * static_cast<float>(words[i].text.size()), count += static_cast<float>(words[i].text.size());
        return count > 0 && !whole && !ruled_grid(t, words, tr) && scraps(t.block.table_rows, sum / count);
    });
    join_below(built, words);
    for (auto& t : built) model_grid(net, t, words, tr);
    add_headings(built, words, tr, true);
    for (auto& t : built) {
        for (size_t i = 0; i < words.size(); ++i)
            if (const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1); cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) t.block.read_words.emplace_back(words[i].text, sure[i]);
        t.x0 /= k, t.y0 /= k, t.x1 /= k, t.y1 /= k;
        t.block.x0 = t.x0, t.block.y0 = t.y0, t.block.x1 = t.x1, t.block.y1 = t.y1;
        for (size_t i = 0; i < lines.size(); ++i) {
            const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1), cy = 0.5f * (boxes[i].y0 + boxes[i].y1);
            if (cx > t.x0 - 2 && cx < t.x1 + 2 && cy > t.y0 - 2 && cy < t.y1 + 2) taken[i] = 1;
        }
    }
    return built;
}

// Greek capitals and letters that the multilingual recognizer confuses with Latin ones inside English words, and
// the pronoun "I" read as "l".
// Malayalam final consonants written the old way (letter, virama, joiner) as the single letters of today's Unicode text.
std::string modern_malayalam(const std::string& s) {
    static const std::pair<char32_t, char32_t> kFinal[] = {{0xD23, 0xD7A}, {0xD28, 0xD7B}, {0xD30, 0xD7C}, {0xD32, 0xD7D}, {0xD33, 0xD7E}, {0xD15, 0xD7F}};
    const std::u32string u = decode_utf8(s);
    std::u32string o;
    for (size_t i = 0; i < u.size(); ++i) {
        char32_t to = 0;
        for (const auto& [from, single] : kFinal) if (u[i] == from) to = single;
        const bool virama = i + 1 < u.size() && u[i + 1] == 0xD4D;
        const size_t j = i + 1 + virama;
        if (to && j < u.size() && u[j] == 0x200D) { o.push_back(to); i = j; continue; }
        // At the end of a word l and ll after a vowel are always this form; n and r can also carry the short half vowel.
        const bool last = virama && (j >= u.size() || !((u[j] >= 0xD00 && u[j] < 0xD80) || u[j] == 0x200C));
        if (last && (u[i] == 0xD32 || u[i] == 0xD33) && !o.empty() && o.back() >= 0xD05 && o.back() < 0xD4D) { o.push_back(to); ++i; continue; }
        o.push_back(u[i]);
    }
    return encode_utf8(o);
}

// Letters that only the language of the page tells apart. Assamese and Bengali share a script but for ra and wa; the visarga of
// Sanskrit looks like a colon. Measured on real pages: a quarter and more of the ra and wa are Assamese ones, or hardly any.
void settle_scripts(std::vector<DocLine>& lines) {
    size_t assamese = 0, bengali = 0, visarga = 0, colon = 0, sanskrit = 0, devanagari = 0;
    auto letter = [](char32_t c) { return c >= 0x905 && c <= 0x94D; };
    auto ends = [](const std::u32string& u, size_t i) { return i >= u.size() || u[i] == ' ' || u[i] == ',' || u[i] == '-' || u[i] == ')' || u[i] == 0x964 || u[i] == 0x965; };
    std::vector<std::u32string> text;
    for (const auto& l : lines) {
        text.push_back(decode_utf8(l.text));
        const auto& u = text.back();
        for (size_t i = 0; i < u.size(); ++i) {
            assamese += u[i] == 0x9F0 || u[i] == 0x9F1, bengali += u[i] == 0x9B0;
            devanagari += letter(u[i]), sanskrit += letter(u[i]) && l.lang == "sa";
            if (i && letter(u[i - 1]) && ends(u, i + 1)) visarga += u[i] == 0x903, colon += u[i] == ':';
        }
    }
    const bool ra = assamese > 0 && bengali > 0 && assamese + bengali >= 4, to_assamese = assamese * 4 >= assamese + bengali;
    const bool sa = colon > 0 && (visarga >= 2 ? visarga >= colon : sanskrit * 2 > devanagari);
    if (!ra && !sa) return;
    for (size_t k = 0; k < lines.size(); ++k) {
        auto& u = text[k];
        bool changed = false;
        for (size_t i = 0; i < u.size(); ++i) {
            char32_t c = u[i];
            if (ra && to_assamese && c == 0x9B0) c = 0x9F0;
            if (ra && !to_assamese && (c == 0x9F0 || c == 0x9F1)) c = c == 0x9F0 ? 0x9B0 : 0x9AC;
            if (sa && c == ':' && i && letter(u[i - 1]) && ends(u, i + 1)) c = 0x903;
            changed = changed || c != u[i], u[i] = c;
        }
        if (changed) lines[k].text = encode_utf8(u);
    }
}

// Dates with a letter for a digit: 06/O1/2018. Two equal separators, two or four places at the end, and mostly digits.
std::string fix_dates(std::string s) {
    auto place = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) || c == 'O' || c == 'o' || c == 'I' || c == 'l'; };
    for (size_t i = 0; i < s.size(); ++i) {
        if (!place(s[i]) || (i && std::isalnum(static_cast<unsigned char>(s[i - 1])))) continue;
        size_t at = i, digits = 0, letters = 0, len[3] = {};
        char sep = 0;
        bool ok = true;
        for (int k = 0; k < 3 && ok; ++k) {
            for (; at < s.size() && place(s[at]); ++at, ++len[k]) ++(std::isdigit(static_cast<unsigned char>(s[at])) ? digits : letters);
            if (k == 2) break;
            ok = at < s.size() && (s[at] == '/' || s[at] == '-') && (!sep || s[at] == sep);
            if (ok) sep = s[at++];
        }
        ok = ok && len[0] >= 1 && len[0] <= 2 && len[1] >= 1 && len[1] <= 2 && (len[2] == 2 || len[2] == 4) && (at >= s.size() || !std::isalnum(static_cast<unsigned char>(s[at])));
        if (!ok || !letters || digits < 4 || letters > 2) continue;
        for (size_t k = i; k < at; ++k) if (s[k] == 'O' || s[k] == 'o') s[k] = '0'; else if (s[k] == 'I' || s[k] == 'l') s[k] = '1';
        i = at;
    }
    return s;
}

std::string fix_latin_confusions(const std::string& s) {
    static const std::pair<const char*, char> kMap[] = {{"γ", 'y'}, {"Γ", 'T'}, {"Λ", 'A'}, {"ο", 'o'}, {"α", 'a'}, {"ν", 'v'}, {"ρ", 'p'}, {"Τ", 'T'}, {"Ι", 'I'}, {"Ο", 'O'}, {"Ν", 'N'}, {"Α", 'A'}, {"Ε", 'E'}};
    std::string o;
    for (size_t i = 0; i < s.size();) {
        bool done = false;
        if (static_cast<unsigned char>(s[i]) >= 0xCE && static_cast<unsigned char>(s[i]) <= 0xCF && i + 1 < s.size()) {
            const bool l = !o.empty() && std::isalpha(static_cast<unsigned char>(o.back()));
            const bool r = i + 2 < s.size() && std::isalpha(static_cast<unsigned char>(s[i + 2]));
            const bool r2 = i + 3 < s.size() && std::isalpha(static_cast<unsigned char>(s[i + 3]));
            if (l ? (r || i + 2 >= s.size() || !std::isalnum(static_cast<unsigned char>(s[i + 2]))) : (r && r2))
                for (const auto& [g, c] : kMap) if (s.compare(i, 2, g) == 0) { o.push_back(c); i += 2; done = true; break; }
        }
        if (!done) o.push_back(s[i++]);
    }
    // One Indian letter among Latin ones is a speck or a point.
    {
        size_t latin = 0, indic = 0, at = 0;
        for (size_t i = 0; i < o.size(); ++i) {
            const auto c = static_cast<unsigned char>(o[i]);
            latin += std::isalnum(c) != 0;
            if (c == 0xE0 && i + 2 < o.size() && static_cast<unsigned char>(o[i + 1]) >= 0xA4) ++indic, at = i;
        }
        if (indic == 1 && latin >= 2) {
            const bool point = at + 3 < o.size() && std::isdigit(static_cast<unsigned char>(o[at + 3])) && (at == 0 || o[at - 1] == ' ' || std::isdigit(static_cast<unsigned char>(o[at - 1])));
            o.replace(at, 3, point ? "." : "");
        }
    }
    // "n (‰)", "№ = 29": table headings of English text have per cent and the number of cases.
    for (const auto& [from, to] : {std::pair<const char*, const char*>{"(\xE2\x80\xB0)", "(%)"}, {"[\xE2\x80\xB0]", "[%]"}, {"\xE2\x84\x96 (%", "n (%"}, {"\xE2\x84\x96 = ", "N = "}, {"\xE2\x84\x96=", "N="}})
        for (size_t p; (p = o.find(from)) != std::string::npos;) o.replace(p, std::strlen(from), to);
    // "§500,000": the section sign has an amount behind it, never thousands or cents.
    for (size_t i = o.find("\xC2\xA7"); i != std::string::npos; i = o.find("\xC2\xA7", i + 1)) {
        size_t j = i + 2, digits = 0, since = 0;
        bool amount = false;
        while (j < o.size() && o[j] == ' ' && j < i + 3) ++j;
        for (; j < o.size() && (std::isdigit(static_cast<unsigned char>(o[j])) || o[j] == ',' || o[j] == '.'); ++j) {
            if (std::isdigit(static_cast<unsigned char>(o[j]))) ++digits, ++since, amount = amount || (since == 3 && digits > 3 && o[j - 3] == ',');
            else since = 0;
        }
        const bool cents = since == 2 && digits > 2 && o[j - 3] == '.' && (j == o.size() || !std::isdigit(static_cast<unsigned char>(o[j])));
        if (amount || cents || o.compare(j, 8, " million") == 0 || o.compare(j, 8, " billion") == 0) o.replace(i, 2, "$");
    }
    // "S7.1 billion", "S298,208": a dollar sign before an amount.
    for (size_t i = 0; i + 3 < o.size(); ++i) {
        if (o[i] != 'S' || (i > 0 && o[i - 1] != ' ' && o[i - 1] != '(')) continue;
        size_t j = i + 1, point = 0, comma = 0;
        for (; j < o.size() && (std::isdigit(static_cast<unsigned char>(o[j])) || ((o[j] == ',' || o[j] == '.') && j + 1 < o.size() && std::isdigit(static_cast<unsigned char>(o[j + 1])))); ++j) point += o[j] == '.', comma += o[j] == ',' && j + 3 < o.size();
        if (j == i + 1 || !std::isdigit(static_cast<unsigned char>(o[i + 1])) || point > 1) continue;
        const bool ends = j == o.size() || std::strchr(" ,.;:)", o[j]);
        const bool unit = o.compare(j, 8, " million") == 0 || o.compare(j, 8, " billion") == 0 || o.compare(j, 9, " trillion") == 0;
        if (ends && (comma || unit || (point && j - o.rfind('.', j - 1) == 3))) o[i] = '$';
    }
    // "12" July", "2"d Floor": the raised letters of an ordinal number read as a quotation mark.
    for (size_t i = 1; i < o.size(); ++i) {
        if (o[i] != '"' || !std::isdigit(static_cast<unsigned char>(o[i - 1]))) continue;
        size_t a = i, e = i + 1;
        while (a > 0 && std::isdigit(static_cast<unsigned char>(o[a - 1]))) --a;
        if (i - a > 3 || (a > 0 && o[a - 1] != ' ' && o[a - 1] != '(')) continue;
        while (e < o.size() && std::isalpha(static_cast<unsigned char>(o[e]))) ++e;
        const std::string tail = o.substr(i + 1, e - i - 1);
        if (tail.empty()) {
            static const std::unordered_set<std::string> kAfter = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "day", "of", "century", "floor",
                "street", "avenue", "edition", "district", "judicial", "anniversary", "congress", "session", "amendment", "circuit", "annual", "meeting", "grade", "inst", "ult"};
            std::string w;
            for (size_t k = e + 1; k < o.size() && std::isalpha(static_cast<unsigned char>(o[k])); ++k) w.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(o[k]))));
            if (e >= o.size() || o[e] != ' ' || !kAfter.count(w)) continue;
        } else if (tail != "d" && tail != "t" && tail != "h" && tail != "nd" && tail != "st" && tail != "rd" && tail != "th") continue;
        const int n = std::stoi(o.substr(a, i - a));
        const char* suffix = n / 10 % 10 == 1 ? "th" : n % 10 == 1 ? "st" : n % 10 == 2 ? "nd" : n % 10 == 3 ? "rd" : "th";
        o.replace(i, e - i, suffix);
    }
    for (size_t i = 0; i < o.size(); ++i)
        if (o[i] == 'l' && (i == 0 || o[i - 1] == ' ') && i + 2 < o.size() && o[i + 1] == ' ' && std::islower(static_cast<unsigned char>(o[i + 2]))) o[i] = 'I';
    return o;
}

std::string norm_hf_sig(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    bool prev_sp = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!prev_sp) { out.push_back(' '); prev_sp = true; }
        } else if (std::isdigit(c)) {
            out.push_back('#'); prev_sp = false;
        } else {
            out.push_back(static_cast<char>(std::tolower(c))); prev_sp = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

template <typename PageVec>
void tag_multipage_furniture(PageVec& pages) {
    if (pages.size() < 2) return;
    std::map<std::string, int> top_cnt, bot_cnt;
    for (const auto& pg : pages) {
        if (pg.height <= 1.f) continue;
        std::set<std::string> seen_t, seen_b;
        for (const auto& l : pg.lines) {
            if (l.text.size() > 110 || l.text.size() < 2) continue;
            std::string sig = norm_hf_sig(l.text);
            if (sig.size() < 2) continue;
            if (l.y1 < 0.16f * pg.height) seen_t.insert(sig);
            if (l.y0 > 0.84f * pg.height) seen_b.insert(sig);
        }
        for (const auto& k : seen_t) ++top_cnt[k];
        for (const auto& k : seen_b) ++bot_cnt[k];
    }
    for (auto& pg : pages) {
        if (pg.height <= 1.f) continue;
        for (size_t i = 0; i < pg.lines.size(); ++i) {
            auto& l = pg.lines[i];
            if (l.text.size() > 110 || l.text.size() < 2) continue;
            std::string sig = norm_hf_sig(l.text);
            if (l.y1 < 0.16f * pg.height && top_cnt[sig] >= 2) {
                l.role = "header";
                if (i < pg.boxes.size()) pg.boxes[i].role = "header";
            } else if (l.y0 > 0.84f * pg.height && bot_cnt[sig] >= 2) {
                l.role = "pagenum";
                if (i < pg.boxes.size()) pg.boxes[i].role = "pagenum";
            }
        }
    }
}

// Execute a streaming multi-core book parsing job. Cleans up tdir on completion.
void run_parse_job(std::shared_ptr<ParseJob> job, fs::path tdir, fs::path upload_path,
                   bool is_pdf, int max_pages, int dpi, std::string pdf_mode,
                   std::shared_ptr<Recognizer> rec,
                   std::shared_ptr<MathRecognizer> math_rec,
                   std::shared_ptr<PageNet> page_net, std::shared_ptr<TableNet> table_net) {
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{tdir};

    auto fail = [&](const std::string& msg) {
        std::lock_guard<std::mutex> lk(job->mu);
        job->status = "error";
        job->error = msg;
        job->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->t_start).count();
    };

    try {
        std::string stem = fs::path(job->filename).stem().string();
        if (stem.empty()) stem = "parsed";
        std::string ext = (job->format == "latex" || job->format == "tex") ? ".tex"
                        : (job->format == "json") ? ".json" : ".md";

        struct PageOut {
            float width = 0.f, height = 0.f;
            std::vector<LineBox> boxes;
            std::vector<DocLine> lines;
            std::vector<LineBox> note_boxes;   // in the margin, beside the text
            std::vector<DocLine> note_lines;
            std::vector<BuiltTable> tables;
            std::vector<PdfRule> pictures;  // only for JSON, which reports the layout
            bool mirrored = false;          // the scan showed the page from behind and was turned over
            float letter = 0;               // height of the letters of a cut-out image that was given margins
            bool leaning = false;           // a photo in which no sheet was found: the page may lean a lot
            std::string err;
        };
        std::vector<PageOut> page_outs;
        const int n_threads = std::max(1, job->threads);

        // Helper: process one page image (auto-rotate 90/270 -> deskew -> detect -> recognize). If line_workers > 1, parallelize lines!
        std::function<void(int, GrayImage&, int, bool)> process_page_image = [&](int pi, GrayImage& img, int line_workers, bool small_print) {  // small_print: a picture, not a page
            orient_page(img, *rec, line_workers);
            deskew_image(img, line_workers, page_outs[pi].leaning ? 20.f : 3.5f);
            // The page network waits for memory most of the time, so it runs beside the line finder and the first readings.
            const bool use_net = page_net && page_net->loaded() && page_net->num_channels() >= 8;
            std::future<PageMasks> masks;
            if (use_net) masks = std::async(line_workers > 1 ? std::launch::async : std::launch::deferred, [&] { return page_net->predict_masks(img, line_workers); });
            // Readings by exact crop geometry: the recognizer is deterministic, so a line is never read twice.
            auto crop_key = [](const LineBox& b) { return std::array<float, 7>{b.x0, b.y0, b.x1, b.y1, b.xref, b.slope, b.curve}; };
            std::map<std::array<float, 7>, RecResult> already_read;
            // Two line finders; the recognizer decides which one crops this page better.
            std::vector<LineBox> boxes;
            bool hand = false;  // a handwritten page
            auto printed = detect_printed_lines(img, pi, "p" + std::to_string(pi));
            if (printed.size() < 4) {
                boxes = detect_text_lines(img, pi, "p" + std::to_string(pi), page_outs[pi].letter);
            } else {
                // Read samples of the printed set, which is kept unless the other one reads better: a few lines of that one are
                // enough, and none when the printed set reads well. All readings are kept for the page itself.
                struct Sample { int set; LineBox box; RecResult read; };
                float conf[3] = {0.f, 0.f, 0.f}, len[3] = {1e-3f, 1e-3f, 1e-3f};
                auto sample = [&](std::vector<LineBox> c, int set, size_t parts) {
                    std::sort(c.begin(), c.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
                    if (c.size() > 40) c.resize(std::max<size_t>(40, c.size() / 2));
                    const size_t step = std::max<size_t>(1, c.size() / parts);
                    std::vector<Sample> samples;
                    for (size_t i = 0; i < c.size(); i += step) samples.push_back({set, c[i], {}});
                    parallel_for(static_cast<int>(samples.size()), line_workers, [&](int k) {
                        GrayImage cr = crop_line(img, samples[k].box, 3);
                        samples[k].read = rec->recognize(cr.px.data(), cr.w, cr.h);
                    });
                    for (auto& s : samples) {
                        const float n = static_cast<float>(std::min<size_t>(s.read.text.size(), 60));
                        conf[s.set] += s.read.confidence * n;
                        len[s.set] += n;
                        already_read.emplace(crop_key(s.box), std::move(s.read));
                    }
                };
                sample(printed, 1, 14);
                if (conf[1] < 0.9f * len[1]) {
                    boxes = detect_text_lines(img, pi, "p" + std::to_string(pi), page_outs[pi].letter);
                    sample(boxes, 0, 7);
                }
                const float q_old = boxes.empty() ? 0.f : conf[0] / len[0], q_new = conf[1] / len[1];
                if (q_new > q_old - 0.015f) boxes = std::move(printed);  // it keeps margin notes and columns apart
                std::fprintf(stderr, "[lines] printed %.3f vs strips %.3f\n", q_new, q_old);
                // Thin paper scanned from behind: hardly a line reads, but mirrored they do.
                if (std::max(q_old, q_new) < 0.85f && !page_outs[pi].mirrored && boxes.size() >= 5) {
                    std::vector<LineBox> longest = boxes;
                    std::sort(longest.begin(), longest.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
                    longest.resize(std::min<size_t>(longest.size(), 8));
                    std::vector<std::array<float, 2>> sure(longest.size());
                    parallel_for(static_cast<int>(longest.size()), line_workers, [&](int k) {
                        GrayImage cr = crop_line(img, longest[static_cast<size_t>(k)], 3);
                        const auto known = already_read.find(crop_key(longest[static_cast<size_t>(k)]));
                        sure[static_cast<size_t>(k)][0] = known != already_read.end() ? known->second.confidence : rec->recognize(cr.px.data(), cr.w, cr.h).confidence;
                        for (int y = 0; y < cr.h; ++y) std::reverse(cr.px.begin() + static_cast<long>(y) * cr.w, cr.px.begin() + static_cast<long>(y + 1) * cr.w);
                        sure[static_cast<size_t>(k)][1] = rec->recognize(cr.px.data(), cr.w, cr.h).confidence;
                    });
                    float plain = 0, turned = 0;
                    size_t better = 0;
                    for (const auto& q : sure) plain += q[0], turned += q[1], better += q[1] > q[0];
                    const auto n = static_cast<float>(sure.size());
                    if (turned / n > plain / n + 0.08f && better * 4 >= sure.size() * 3) {
                        if (masks.valid()) masks.wait();  // it reads the image
                        for (int y = 0; y < img.h; ++y) std::reverse(img.px.begin() + static_cast<long>(y) * img.w, img.px.begin() + static_cast<long>(y + 1) * img.w);
                        page_outs[pi].mirrored = true;
                        process_page_image(pi, img, line_workers, small_print);
                        return;
                    }
                }
                // Neither reads: it may be handwriting, which has a finder of its own.
                if (const float q = std::max(q_old, q_new); q < 0.82f) {
                    auto lines = detect_hand_lines(img, pi, "p" + std::to_string(pi));
                    if (lines.size() >= 3) {
                        sample(lines, 2, 10);
                        std::fprintf(stderr, "[lines] handwriting %.3f with %zu lines\n", conf[2] / len[2], lines.size());
                        if (conf[2] / len[2] > q + 0.02f) boxes = std::move(lines), hand = true;
                    }
                }
            }
            // Indian scripts: a few long lines tell.
            if (!hand && !boxes.empty()) {
                std::vector<LineBox> longest = boxes;
                std::sort(longest.begin(), longest.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
                longest.resize(std::min<size_t>(longest.size(), 6));
                std::vector<std::array<int, 2>> count(longest.size());
                std::vector<RecResult> fresh(longest.size());
                std::vector<char> is_fresh(longest.size(), 0);
                parallel_for(static_cast<int>(longest.size()), line_workers, [&](int k) {
                    const auto it = already_read.find(crop_key(longest[static_cast<size_t>(k)]));
                    if (it == already_read.end()) {
                        const GrayImage cr = crop_line(img, longest[static_cast<size_t>(k)], 3);
                        fresh[static_cast<size_t>(k)] = rec->recognize(cr.px.data(), cr.w, cr.h), is_fresh[static_cast<size_t>(k)] = 1;
                    }
                    const std::string& t = is_fresh[static_cast<size_t>(k)] ? fresh[static_cast<size_t>(k)].text : it->second.text;
                    for (size_t i = 0; i + 1 < t.size(); ++i) {
                        const auto a = static_cast<unsigned char>(t[i]), b = static_cast<unsigned char>(t[i + 1]);
                        count[static_cast<size_t>(k)][0] += a == 0xE0 && b >= 0xA4 && b <= 0xB5;  // U+0900 to U+0D7F
                        count[static_cast<size_t>(k)][1] += std::isalpha(a) != 0;
                    }
                });
                for (size_t k = 0; k < longest.size(); ++k) if (is_fresh[k]) already_read.emplace(crop_key(longest[k]), std::move(fresh[k]));
                int indic = 0, latin = 0;
                for (const auto& [i, l] : count) indic += i, latin += l;
                const bool cutout = page_outs[pi].letter > 0.f;
                if ((indic >= 4 && indic > latin) || cutout) {
                    // The line finders on the whole page, with the signs back at their lines. The set that reads the most text surely stays.
                    std::vector<LineBox> best;
                    float most = -1e9f;
                    auto read_set = [&](std::vector<LineBox>& set) {
                        std::vector<RecResult> read(set.size());
                        parallel_for(static_cast<int>(set.size()), line_workers, [&](int k) {
                            LineBox& b = set[static_cast<size_t>(k)];
                            RecResult& r = read[static_cast<size_t>(k)];
                            GrayImage cr = crop_line(img, b, 3);
                            r = rec->recognize(cr.px.data(), cr.w, cr.h);
                            if (b.grown_up + b.grown_down <= 0.f) return;
                            LineBox q = b;  // not when the signs were those of the next line
                            q.y0 += b.grown_up, q.y1 -= b.grown_down, q.grown_up = q.grown_down = 0.f, q.whole = false;
                            cr = crop_line(img, q, 3);
                            if (RecResult plain = rec->recognize(cr.px.data(), cr.w, cr.h); plain.confidence > r.confidence + 0.03f) r = std::move(plain), b = q;
                        });
                        return read;
                    };
                    auto keep_best = [&](std::vector<LineBox> set, std::vector<RecResult> read, const char* what) {
                        float sum = 0;
                        for (const auto& r : read) sum += static_cast<float>(std::count_if(r.text.begin(), r.text.end(), [](char c) { return c != ' ' && (c & 0xC0) != 0x80; })) * (r.confidence - 0.7f);
                        std::fprintf(stderr, "[lines] %s: %zu lines, %.1f\n", what, set.size(), sum);
                        for (size_t k = 0; k < set.size(); ++k) already_read.insert_or_assign(crop_key(set[k]), std::move(read[k]));
                        if (sum > most) most = sum, best = std::move(set);
                    };
                    for (int finder = 0; finder < (cutout ? 3 : 2); ++finder) {
                        const std::string id = "p" + std::to_string(pi);
                        std::vector<LineBox> set = finder == 1 ? detect_printed_lines(img, pi, id) : detect_text_lines(img, pi, id, finder ? 0.f : page_outs[pi].letter);
                        bool signs = indic >= 4 && indic > latin;
                        if (!signs) {
                            std::vector<LineBox> plain = set;
                            std::vector<RecResult> read = read_set(plain);
                            int in = 0, la = 0;
                            for (const auto& r : read) for (size_t i = 0; i + 1 < r.text.size(); ++i) {
                                const auto u = static_cast<unsigned char>(r.text[i]), v = static_cast<unsigned char>(r.text[i + 1]);
                                in += u == 0xE0 && v >= 0xA4 && v <= 0xB5, la += std::isalpha(u) != 0;
                            }
                            signs = in >= 3 && in > la;
                            keep_best(std::move(plain), std::move(read), "plain");
                        }
                        if (!signs) continue;
                        gather_signs(img, set);
                        std::vector<RecResult> read = read_set(set);
                        keep_best(std::move(set), std::move(read), finder == 1 ? "signs, printed" : "signs, strips");
                    }
                    if (!best.empty()) boxes = std::move(best);
                }
            }
            if (!hand && !small_print) {
                std::vector<LineBox> large = detect_headlines(img, boxes, pi, "p" + std::to_string(pi));
                std::sort(large.begin(), large.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
                large.resize(std::min<size_t>(large.size(), 12));
                std::vector<RecResult> read(large.size());
                parallel_for(static_cast<int>(large.size()), line_workers, [&](int k) {
                    GrayImage cr = crop_line(img, large[static_cast<size_t>(k)], 3);
                    read[static_cast<size_t>(k)] = rec->recognize(cr.px.data(), cr.w, cr.h);
                });
                for (size_t k = 0; k < large.size(); ++k) {
                    const LineBox& h = large[k];
                    auto letters = [](const RecResult& r) { return r.confidence < 0.88f ? 0 : std::count_if(r.text.begin(), r.text.end(), [](unsigned char c) { return std::isalpha(c) || c >= 0x80; }); };
                    const auto now = letters(read[k]);
                    if (now < 4) continue;
                    // The lines there now are often pieces of these letters; they stay when they read as much.
                    auto within = [&](const LineBox& b) {
                        const float in = std::max(0.f, std::min(b.x1, h.x1) - std::max(b.x0, h.x0)) * std::max(0.f, std::min(b.y1, h.y1) - std::max(b.y0, h.y0));
                        return in > 0.6f * (b.x1 - b.x0) * (b.y1 - b.y0);
                    };
                    long before = 0;
                    bool cuts = false;  // through a line that goes on beyond it
                    for (const LineBox& b : boxes) {
                        cuts = cuts || (b.x1 - b.x0 > 1.15f * (h.x1 - h.x0) && std::min(b.x1, h.x1) - std::max(b.x0, h.x0) > 0.8f * (h.x1 - h.x0) && std::min(b.y1, h.y1) - std::max(b.y0, h.y0) > 0.5f * (b.y1 - b.y0));
                        if (!within(b)) continue;
                        auto [it, fresh] = already_read.try_emplace(crop_key(b));
                        if (fresh) {
                            GrayImage cr = crop_line(img, b, 3);
                            it->second = rec->recognize(cr.px.data(), cr.w, cr.h);
                        }
                        before += letters(it->second);
                    }
                    if (cuts || before * 5 > now * 4) continue;
                    std::fprintf(stderr, "[lines] headline %s\n", read[k].text.c_str());
                    std::erase_if(boxes, within);
                    boxes.push_back(h);
                    already_read.emplace(crop_key(h), std::move(read[k]));
                }
            }
            // Notes in the margin keep out of what follows: they are no tables, formulas or headings.
            std::vector<LineBox> notes;
            if (!hand && !small_print) {
                mark_margin_notes(img, boxes);
                for (auto& b : boxes) if (b.role == "margin") notes.push_back(std::move(b));
                std::erase_if(boxes, [](const LineBox& b) { return b.role == "margin"; });
            }
            // 8-head BiPageUNet-Multi neural layout:
            //   ch 7 (gutter): split lines that accidentally bridged a column gutter
            //   ch 4+5 (tbl + tgrid): split table rows into clean cells & tag role="table"
            //   ch 6 (math), ch 3 (hf), ch 2 (head): semantic routing & tagging
            std::vector<bool> neural_math;
            std::vector<bool> neural_table;
            if (use_net && !boxes.empty() && !hand) {
                PageMasks pm = masks.get();
                // Columns of a line that hold ink; kept, because neighbouring lines ask for them again.
                std::map<std::array<float, 7>, std::vector<char>> ink_cache;
                auto ink_of = [&](const LineBox& b) -> const std::vector<char>& {
                    auto [it, fresh] = ink_cache.try_emplace(crop_key(b));
                    if (fresh) {
                        const GrayImage line = crop_line(img, b, 0);
                        it->second.assign(static_cast<size_t>(line.w), 0);
                        for (int x = 0; x < line.w; ++x)
                            for (int y = line.h / 8; y < line.h - line.h / 8; ++y) if (line.px[static_cast<size_t>(y) * line.w + x] < 140) { it->second[static_cast<size_t>(x)] = 1; break; }
                    }
                    return it->second;
                };
                auto split_by_mask_cols = [&](const LineBox& b, int ch, float min_vfrac, int min_gap_px) -> std::vector<LineBox> {
                    const int W1 = pm.w, H1 = pm.h;
                    const int mx0 = std::clamp(static_cast<int>(std::floor(b.x0 * W1 / img.w)), 0, W1 - 1);
                    const int mx1 = std::clamp(static_cast<int>(std::ceil(b.x1 * W1 / img.w)), mx0 + 1, W1);
                    const int my0 = std::clamp(static_cast<int>(std::floor(b.y0 * H1 / img.h)), 0, H1 - 1);
                    const int my1 = std::clamp(static_cast<int>(std::ceil(b.y1 * H1 / img.h)), my0 + 1, H1);
                    const int mh = std::max(1, my1 - my0);
                    const int mw = mx1 - mx0;
                    if (mw < 12) return {b};
                    const uint8_t* m = pm.masks.data() + static_cast<size_t>(ch) * W1 * H1;
                    std::vector<float> splits_x;
                    int run_start = -1;
                    for (int x = mx0 + 3; x < mx1 - 3; ++x) {
                        int hit = 0;
                        for (int y = my0; y < my1; ++y) hit += m[y * W1 + x];
                        bool is_sep = (static_cast<float>(hit) / static_cast<float>(mh) >= min_vfrac);
                        if (is_sep && run_start < 0) run_start = x;
                        else if (!is_sep && run_start >= 0) {
                            if (x - run_start >= min_gap_px) {
                                splits_x.push_back(0.5f * (run_start + x) * static_cast<float>(img.w) / static_cast<float>(W1));
                            }
                            run_start = -1;
                        }
                    }
                    // Only at a gap in the ink of this line, and only where the rows above and below leave the same gap:
                    // otherwise it is a word space, or even the inside of a word.
                    {
                        const float bh = b.y1 - b.y0;
                        const std::vector<char> ink = ink_of(b);
                        const int lx0 = std::clamp(static_cast<int>(std::floor(b.x0)), 0, img.w - 1), n = static_cast<int>(ink.size());
                        std::vector<float> ok;
                        for (float sx : splits_x) {
                            float best = 1e9f, at = 0.f, a0 = 0.f, a1 = 0.f;
                            for (int x = 0; x < n;) {
                                if (ink[static_cast<size_t>(x)]) { ++x; continue; }
                                const int s = x;
                                while (x < n && !ink[static_cast<size_t>(x)]) ++x;
                                if (s == 0 || x == n || static_cast<float>(x - s) < 0.3f * bh) continue;
                                const float g0 = static_cast<float>(lx0 + s), g1 = static_cast<float>(lx0 + x), d = sx < g0 ? g0 - sx : sx > g1 ? sx - g1 : 0.f;
                                if (d < best) best = d, a0 = g0, a1 = g1, at = d > 0.f || g1 - g0 < 2.f * bh ? 0.5f * (g0 + g1) : sx;
                            }
                            if (best > 0.8f * bh || (!ok.empty() && at <= ok.back() + 1.f)) continue;
                            int text = 0, gap = 0;
                            for (const auto& o : boxes) {
                                const float dy = std::abs(0.5f * (o.y0 + o.y1 - b.y0 - b.y1));
                                if (dy < 0.6f * bh || dy > 7.f * bh || o.x0 > a0 - 0.5f * bh || o.x1 < a1 + 0.5f * bh) continue;
                                const std::vector<char> other = ink_of(o);
                                const int ox = std::clamp(static_cast<int>(std::floor(o.x0)), 0, img.w - 1);
                                // Is there one free stripe that both lines share?
                                int run = 0, longest = 0;
                                for (int x = static_cast<int>(a0); x < static_cast<int>(a1); ++x) {
                                    const int k = x - ox;
                                    run = k >= 0 && k < static_cast<int>(other.size()) && !other[static_cast<size_t>(k)] ? run + 1 : 0;
                                    longest = std::max(longest, run);
                                }
                                ++(static_cast<float>(longest) >= 0.25f * bh ? gap : text);
                            }
                            if (text >= 2 && gap < 3 * text) continue;
                            ok.push_back(at);
                        }
                        splits_x = std::move(ok);
                    }
                    if (splits_x.empty()) return {b};
                    std::vector<LineBox> out;
                    float cur_x = b.x0;
                    int part = 0;
                    for (float sx : splits_x) {
                        if (sx - cur_x >= 16.f) {
                            LineBox nb = b;
                            nb.id = b.id + "_s" + std::to_string(part++);
                            nb.x0 = cur_x; nb.x1 = sx;
                            out.push_back(std::move(nb));
                        }
                        cur_x = sx;
                    }
                    if (b.x1 - cur_x >= 16.f) {
                        LineBox nb = b;
                        nb.id = b.id + "_s" + std::to_string(part++);
                        nb.x0 = cur_x; nb.x1 = b.x1;
                        out.push_back(std::move(nb));
                    }
                    return out.empty() ? std::vector<LineBox>{b} : out;
                };

                // Only allow ch=7 (column gutter) splitting on pages that actually have a page-spanning vertical gutter
                bool page_has_gutter = false;
                {
                    const int W1 = pm.w, H1 = pm.h;
                    const uint8_t* gm = pm.masks.data() + static_cast<size_t>(7) * W1 * H1;
                    for (int x = W1 / 5; x < (4 * W1) / 5; ++x) {
                        int col_hits = 0;
                        for (int y = 0; y < H1; ++y) col_hits += gm[y * W1 + x];
                        if (col_hits * 2 >= H1) { page_has_gutter = true; break; }
                    }
                }

                // High-res ds=1 line/cell detection inside genuine multi-column BiPageUNet ch=4 table ROIs
                // so compact scanned tables split cleanly without firing on normal prose/dictionary columns.
                auto raw_trois = page_net->extract_channel_boxes(
                    pm, 4, img.w, img.h, pi, "p" + std::to_string(pi) + "_tr", "table");
                std::vector<LineBox> tbl_cells;
                std::vector<bool> replaced_by_roi(boxes.size(), false);
                int tr_idx = 0;
                for (auto troi : raw_trois) {
                    if (troi.x1 - troi.x0 < 0.22f * img.w || troi.y1 - troi.y0 < 64.f) continue;
                    // Skip if wide full-page prose lines straddle outside troi vertically
                    int contained = 0, straddling = 0;
                    for (const auto& b : boxes) {
                        const float cy = 0.5f * (b.y0 + b.y1);
                        if (cy < troi.y0 || cy > troi.y1) continue;
                        if (b.x0 >= troi.x0 - 24.f && b.x1 <= troi.x1 + 24.f) ++contained;
                        else if (b.x1 - b.x0 > (troi.x1 - troi.x0) * 1.25f) ++straddling;
                    }
                    if (straddling > contained) continue;
                    // The lines whose middle lies in the region are replaced, so it must cover all of them: nothing is cut off.
                    {
                        float x0 = troi.x0, x1 = troi.x1;
                        for (const auto& b : boxes) {
                            const float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1);
                            if (cx >= troi.x0 && cx <= troi.x1 && cy >= troi.y0 && cy <= troi.y1) x0 = std::min(x0, b.x0), x1 = std::max(x1, b.x1);
                        }
                        troi.x0 = x0, troi.x1 = x1;
                    }

                    auto t_cells = detect_text_lines_table_roi(
                        img, troi, pi, "p" + std::to_string(pi) + "_t" + std::to_string(tr_idx++));
                    if (t_cells.size() < 4) continue;
                    std::vector<LineBox> split_cells;
                    split_cells.reserve(t_cells.size() + 8);
                    for (auto& tc : t_cells) {
                        if (tc.x1 - tc.x0 > 48.f) {
                            auto sub = split_by_mask_cols(tc, 5, 0.50f, 1);
                            for (auto& c : sub) split_cells.push_back(std::move(c));
                        } else {
                            split_cells.push_back(std::move(tc));
                        }
                    }
                    // Verify t_cells actually form >= 2 multi-cell rows before replacing coarse boxes
                    std::vector<std::pair<float, int>> rbands;
                    for (const auto& sc : split_cells) {
                        const float cy = 0.5f * (sc.y0 + sc.y1);
                        bool hit = false;
                        for (auto& rb : rbands) {
                            if (std::abs(cy - rb.first) <= 8.f) { ++rb.second; hit = true; break; }
                        }
                        if (!hit) rbands.push_back({cy, 1});
                    }
                    int multi_rows = 0;
                    for (const auto& rb : rbands) if (rb.second >= 2) ++multi_rows;
                    if (multi_rows < 2) continue;
                    // In a table the gaps between the cells line up. In justified prose the next rows have text there.
                    {
                        int crossed = 0, free = 0;
                        for (const auto& l : split_cells)
                            for (const auto& r : split_cells) {
                                const float ly = 0.5f * (l.y0 + l.y1), h = l.y1 - l.y0;
                                if (r.x0 <= l.x1 || std::abs(0.5f * (r.y0 + r.y1) - ly) > 0.4f * h) continue;
                                if (std::any_of(split_cells.begin(), split_cells.end(), [&](const LineBox& m) { return m.x0 > l.x1 && m.x1 < r.x0 && std::abs(0.5f * (m.y0 + m.y1) - ly) <= 0.4f * h; })) continue;
                                const float xm = 0.5f * (l.x1 + r.x0);
                                bool near = false, over = false;
                                for (const auto& m : split_cells) {
                                    const float d = std::abs(0.5f * (m.y0 + m.y1) - ly);
                                    if (d < 0.6f * h || d > 2.6f * h) continue;
                                    near = true;
                                    over = over || (m.x0 < xm - 0.2f * h && m.x1 > xm + 0.2f * h);
                                }
                                if (near) ++(over ? crossed : free);
                            }
                        if (crossed >= 4 && crossed > free) continue;
                    }

                    for (size_t i = 0; i < boxes.size(); ++i) {
                        const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1);
                        const float cy = 0.5f * (boxes[i].y0 + boxes[i].y1);
                        if (cx >= troi.x0 && cx <= troi.x1 && cy >= troi.y0 && cy <= troi.y1)
                            replaced_by_roi[i] = true;
                    }
                    for (auto& sc : split_cells) tbl_cells.push_back(std::move(sc));
                }

                std::vector<LineBox> refined;
                refined.reserve(boxes.size() + tbl_cells.size() + 16);
                for (size_t i = 0; i < boxes.size(); ++i) {
                    if (replaced_by_roi[i]) continue;
                    const auto& b = boxes[i];
                    const float tbl_cov = pm.box_coverage(4, b.x0, b.y0, b.x1, b.y1, img.w, img.h);
                    if (tbl_cov >= 0.45f) {
                        // Split table rows along neural tgrid vertical separators (ch=5)
                        auto cells = split_by_mask_cols(b, 5, 0.50f, 1);
                        for (auto& c : cells) refined.push_back(std::move(c));
                    } else if (page_has_gutter) {
                        // Split non-table lines that accidentally crossed a neural column gutter (ch=7)
                        auto cols = split_by_mask_cols(b, 7, 0.55f, 2);
                        for (auto& c : cols) refined.push_back(std::move(c));
                    } else {
                        refined.push_back(b);
                    }
                }
                for (auto& tc : tbl_cells) refined.push_back(std::move(tc));
                boxes = std::move(refined);

                // Extract full 2D display_math boxes from BiPageUNet ch=6; split tall stacked equation
                // blocks (e.g. Tables of Integrals) along horizontal whitespace valleys into 1-eq-per-crop!
                auto raw_mboxes = page_net->extract_channel_boxes(
                    pm, 6, img.w, img.h, pi, "p" + std::to_string(pi) + "_m", "body");
                std::vector<LineBox> mboxes;
                for (const auto& mb : raw_mboxes) {
                    const int x0 = std::clamp(static_cast<int>(mb.x0), 0, img.w - 1);
                    const int x1 = std::clamp(static_cast<int>(mb.x1), x0 + 1, img.w);
                    const int y0 = std::clamp(static_cast<int>(mb.y0), 0, img.h - 1);
                    const int y1 = std::clamp(static_cast<int>(mb.y1), y0 + 1, img.h);
                    const int ch = y1 - y0, cw = x1 - x0;
                    if (ch <= 96 || cw < 36) {
                        mboxes.push_back(mb);
                        continue;
                    }
                    // Estimate local paper background in this math block
                    int sum_b = 0, cnt_b = 0;
                    for (int y = y0; y < y1; y += 3)
                        for (int x = x0; x < x1; x += 6) { sum_b += img.px[static_cast<size_t>(y) * img.w + x]; ++cnt_b; }
                    const int bg_est = cnt_b > 0 ? sum_b / cnt_b : 230;
                    const int thr = std::max(18, bg_est / 9);
                    std::vector<int> r_ink(ch, 0);
                    for (int y = 0; y < ch; ++y) {
                        const uint8_t* row = img.px.data() + static_cast<size_t>(y0 + y) * img.w;
                        int cnt = 0;
                        for (int x = x0; x < x1; ++x) if (row[x] + thr < bg_est) ++cnt;
                        r_ink[y] = cnt;
                    }
                    int s_y = -1, sub_idx = 0;
                    for (int y = 0; y <= ch; ++y) {
                        bool active = (y < ch) && (r_ink[y] >= 2);
                        if (active && s_y < 0) s_y = y;
                        else if (!active && s_y >= 0) {
                            // Require >= 5px clean whitespace valley before splitting
                            int gap = 0;
                            while (y + gap < ch && r_ink[y + gap] < 2) ++gap;
                            if (gap >= 5 || y == ch) {
                                if (y - s_y >= 16) {
                                    LineBox sb = mb;
                                    sb.id = mb.id + "_e" + std::to_string(sub_idx++);
                                    sb.y0 = static_cast<float>(y0 + s_y);
                                    sb.y1 = static_cast<float>(y0 + y);
                                    mboxes.push_back(std::move(sb));
                                }
                                s_y = -1;
                                y += std::max(0, gap - 1);
                            }
                        }
                    }
                }
                // A line that reads as text of an Indian script is no formula, whatever the network takes it for.
                std::vector<char> indic_text(boxes.size(), 0);
                for (size_t i = 0; i < boxes.size(); ++i) {
                    const auto it = already_read.find(crop_key(boxes[i]));
                    if (it == already_read.end() || it->second.confidence < 0.6f) continue;
                    const std::string& t = it->second.text;
                    int letters = 0;
                    for (size_t k = 0; k + 1 < t.size(); ++k) letters += static_cast<unsigned char>(t[k]) == 0xE0 && static_cast<unsigned char>(t[k + 1]) >= 0xA4 && static_cast<unsigned char>(t[k + 1]) <= 0xB5;
                    indic_text[i] = letters >= 3;
                }
                std::vector<bool> absorbed(boxes.size(), false);
                std::vector<LineBox> merged_boxes;
                std::vector<bool> merged_math;
                merged_boxes.reserve(boxes.size() + mboxes.size());
                merged_math.reserve(boxes.size() + mboxes.size());

                for (const auto& mb : mboxes) {
                    const float mw = mb.x1 - mb.x0, mh = mb.y1 - mb.y0;
                    if (mw < 36.f || mh < 22.f || mh > 0.25f * img.h || mw > 14.0f * mh) continue;
                    // Numbers above each other in a table: every one has further entries beside it, on a row of its own.
                    {
                        std::vector<float> rows;
                        for (const auto& b : boxes) {
                            const float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1), bh = b.y1 - b.y0;
                            if (cx < mb.x0 - 8.f || cx > mb.x1 + 8.f || cy < mb.y0 - 8.f || cy > mb.y1 + 8.f) continue;
                            const auto beside = std::count_if(boxes.begin(), boxes.end(), [&](const LineBox& o) {
                                const float ox = 0.5f * (o.x0 + o.x1);
                                return (ox < mb.x0 - 8.f || ox > mb.x1 + 8.f) && std::abs(0.5f * (o.y0 + o.y1) - cy) < 0.35f * bh && o.y1 - o.y0 < 1.6f * bh && bh < 1.6f * (o.y1 - o.y0) && o.x1 - o.x0 < 14.f * bh;
                            });
                            if (beside >= 2 && std::none_of(rows.begin(), rows.end(), [&](float y) { return std::abs(y - cy) < 0.7f * bh; })) rows.push_back(cy);
                        }
                        if (rows.size() >= 2) continue;
                    }
                    bool words = false;
                    for (size_t i = 0; i < boxes.size(); ++i) {
                        const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1), cy = 0.5f * (boxes[i].y0 + boxes[i].y1);
                        words = words || (indic_text[i] && cx >= mb.x0 - 8.f && cx <= mb.x1 + 8.f && cy >= mb.y0 - 8.f && cy <= mb.y1 + 8.f);
                    }
                    if (words) continue;
                    LineBox u = mb;
                    int hits = 0;
                    for (size_t i = 0; i < boxes.size(); ++i) {
                        if (absorbed[i]) continue;
                        const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1);
                        const float cy = 0.5f * (boxes[i].y0 + boxes[i].y1);
                        if (cx >= mb.x0 - 8.f && cx <= mb.x1 + 8.f && cy >= mb.y0 - 8.f && cy <= mb.y1 + 8.f) {
                            u.x0 = std::min(u.x0, boxes[i].x0); u.y0 = std::min(u.y0, boxes[i].y0);
                            u.x1 = std::max(u.x1, boxes[i].x1); u.y1 = std::max(u.y1, boxes[i].y1);
                            absorbed[i] = true;
                            ++hits;
                        }
                    }
                    if (hits > 0) {
                        u.role = "body";
                        merged_boxes.push_back(std::move(u));
                        merged_math.push_back(true);
                    }
                }
                for (size_t i = 0; i < boxes.size(); ++i) {
                    if (absorbed[i]) continue;
                    auto b = boxes[i];
                    bool is_nm = false;
                    const float bw = b.x1 - b.x0, bh = std::max(1.f, b.y1 - b.y0);
                    if (!indic_text[i] && bw <= 14.0f * bh && pm.box_coverage(6, b.x0, b.y0, b.x1, b.y1, img.w, img.h) >= 0.55f) {
                        is_nm = true;
                        b.role = "body";
                    } else if (pm.box_coverage(3, b.x0, b.y0, b.x1, b.y1, img.w, img.h) >= 0.45f) {
                        b.role = "header";
                    } else if (pm.box_coverage(2, b.x0, b.y0, b.x1, b.y1, img.w, img.h) >= 0.45f) {
                        b.role = "heading";
                    }
                    merged_boxes.push_back(std::move(b));
                    merged_math.push_back(is_nm);
                }
                // Keep reading order sorted top-to-bottom after merging 2D equation boxes
                std::vector<size_t> ord(merged_boxes.size());
                for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
                std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
                    if (std::abs(merged_boxes[a].y0 - merged_boxes[b].y0) > 10.f)
                        return merged_boxes[a].y0 < merged_boxes[b].y0;
                    return merged_boxes[a].x0 < merged_boxes[b].x0;
                });
                boxes.clear(); neural_math.clear(); neural_table.clear();
                boxes.reserve(ord.size()); neural_math.reserve(ord.size()); neural_table.reserve(ord.size());
                for (size_t idx_o : ord) {
                    const auto& b_ref = merged_boxes[idx_o];
                    neural_table.push_back(!merged_math[idx_o] &&
                                           pm.box_coverage(4, b_ref.x0, b_ref.y0, b_ref.x1, b_ref.y1, img.w, img.h) >= 0.50f);
                    boxes.push_back(std::move(merged_boxes[idx_o]));
                    neural_math.push_back(merged_math[idx_o]);
                }
            } else {
                neural_math.assign(boxes.size(), false);
                neural_table.assign(boxes.size(), false);
            }
            if (!notes.empty()) {
                // The cells of a table region are found anew, and so the notes beside it.
                size_t w = 0;
                for (size_t i = 0; i < boxes.size(); ++i) {
                    const float cx = boxes[i].cx(), cy = boxes[i].cy();
                    if (std::any_of(notes.begin(), notes.end(), [&](const LineBox& n) { return cx > n.x0 && cx < n.x1 && cy > n.y0 && cy < n.y1; })) continue;
                    if (w != i) boxes[w] = std::move(boxes[i]), neural_math[w] = neural_math[i], neural_table[w] = neural_table[i];
                    ++w;
                }
                boxes.resize(w), neural_math.resize(w), neural_table.resize(w);
                for (auto& n : notes) boxes.push_back(std::move(n)), neural_math.push_back(false), neural_table.push_back(false);
            }
            size_t nl = boxes.size();
            std::vector<DocLine> dlines(nl);
            float med_h = 20.f;
            if (nl > 0) {
                std::vector<float> hs(nl);
                for (size_t i = 0; i < nl; ++i) hs[i] = std::max(1.f, boxes[i].y1 - boxes[i].y0);
                std::sort(hs.begin(), hs.end());
                med_h = hs[nl / 2];
            }

            // Read every line once before the formulas: how many lines look like formulas tells what kind of page this is.
            std::vector<char> formula(nl, 0);
            int formula_cnt = 0;
            bool is_math_page = false, is_prose_page = false, has_formulas = false;
            auto settle_page_kind = [&] {
                const auto neural_math_cnt = std::count(neural_math.begin(), neural_math.end(), true);
                is_math_page = formula_cnt >= 3 || (formula_cnt > 0 && neural_math_cnt >= 2);
                is_prose_page = neural_math_cnt == 0 && formula_cnt < 3 && nl >= 6;
            };

            auto collapse_spaces = [](std::string& s) {
                std::string out;
                out.reserve(s.size());
                bool prev_sp = false;
                for (char c : s) {
                    if (c == ' ') {
                        if (!prev_sp && !out.empty()) out.push_back(' ');
                        prev_sp = true;
                    } else {
                        out.push_back(c);
                        prev_sp = false;
                    }
                }
                if (!out.empty() && out.back() == ' ') out.pop_back();
                s = std::move(out);
            };

            auto read_formula = [&](const LineBox& b, int threads) {
                // Raw 2D grayscale crop directly from page image (no 1D vertical trimming!) so BiMathNet v2
                // sees full stacked fractions, integrals, sums, and matrices intact.
                const int x0 = std::clamp(static_cast<int>(std::floor(b.x0)) - 8, 0, img.w - 1);
                const int y0 = std::clamp(static_cast<int>(std::floor(b.y0)) - 8, 0, img.h - 1);
                const int x1 = std::clamp(static_cast<int>(std::ceil(b.x1)) + 8, x0 + 1, img.w);
                const int y1 = std::clamp(static_cast<int>(std::ceil(b.y1)) + 8, y0 + 1, img.h);
                const int cw = x1 - x0, ch = y1 - y0;
                std::vector<uint8_t> mpx(static_cast<size_t>(cw) * ch);
                for (int ry = 0; ry < ch; ++ry)
                    std::memcpy(mpx.data() + static_cast<size_t>(ry) * cw,
                                img.px.data() + static_cast<size_t>(y0 + ry) * img.w + x0, cw);
                MathResult mr = math_rec->recognize(mpx.data(), cw, ch, 140, threads);
                size_t n_brace = 0, n_acc = 0;
                for (char ch_c : mr.latex) if (ch_c == '{' || ch_c == '}') ++n_brace;
                for (const char* pat : {"\\tilde", "\\bar", "\\dot", "\\hat"}) {
                    size_t p = 0;
                    while ((p = mr.latex.find(pat, p)) != std::string::npos) { ++n_acc; p += 4; }
                }
                const bool spam_braces = (mr.latex.find("{{{") != std::string::npos) ||
                                         (mr.latex.find("{}{}") != std::string::npos) ||
                                         (mr.latex.find("{}&{}") != std::string::npos) ||
                                         (mr.latex.find("IIII") != std::string::npos) ||
                                         (n_acc >= 6) || (mr.tokens >= 115) ||
                                         (!mr.latex.empty() && n_brace * 2 > mr.latex.size());
                return std::make_pair(std::move(mr), spam_braces);
            };
            std::vector<RecResult> reading(nl);
            auto read_line = [&](size_t i) {
                const auto& b = boxes[i];
                RecResult& r = reading[i];
                if (auto it = already_read.find(crop_key(b)); it != already_read.end()) {
                    r = it->second;
                } else {
                    GrayImage crop = crop_line(img, b, 3);
                    r = rec->recognize(crop.px.data(), crop.w, crop.h);
                }
                collapse_spaces(r.text);
            };
            auto do_line = [&](size_t i) {
                const auto& b = boxes[i];
                RecResult r = std::move(reading[i]);
                const bool done = !has_formulas || b.role == "margin" || r.text.compare(0, 2, "$$") == 0;
                // Adaptive math gate on scanned pages:
                // - On math book pages (>=2 neural math boxes), catch medium-height equations (>=1.15*med_h)
                // - On plain prose/letter pages (0 neural math boxes), suppress spurious letterhead/signature triggers
                const bool text_is_math = is_likely_math_line(
                    r.text, static_cast<int>(b.x1 - b.x0), static_cast<int>(b.y1 - b.y0), med_h);
                const float h_gate = is_math_page ? 1.15f : (is_prose_page ? 1.85f : 1.65f);
                const bool on_math_page = is_math_page && formula[i];
                if (!done && math_rec && math_rec->loaded() && ((text_is_math && !neural_table[i] &&
                    (neural_math[i] || (b.y1 - b.y0) > h_gate * med_h)) || on_math_page)) {
                    const auto [mr, spam_braces] = read_formula(b, line_workers > 1 ? 1 : std::max(1, job->threads));
                    const float min_conf = neural_math[i] || on_math_page ? 0.62f : (is_prose_page ? 0.78f : 0.70f);
                    if (mr.tokens >= 3 && mr.avg_conf >= min_conf && !mr.latex.empty() && !spam_braces &&
                        (text_is_math || on_math_page || (b.y1 - b.y0) > 1.35f * med_h)) {
                        r.text = "$$" + mr.latex + "$$";
                    }
                }
                if (is_math_page && math_rec && math_rec->loaded() && r.text.compare(0, 2, "$$") != 0 && !neural_table[i] && running_text(r.text)) {
                    // Running text with equations: every part is read by its own model.
                    const auto spans = find_inline_formulas(img, b, med_h);
                    std::string out;
                    float at = b.x0;
                    auto text_part = [&](float x0, float x1) {
                        if (x1 - x0 < 0.3f * med_h) return;
                        LineBox q = b;
                        q.x0 = x0, q.x1 = x1;
                        GrayImage crop = crop_line(img, q, 3);
                        std::string t = rec->recognize(crop.px.data(), crop.w, crop.h, r.lang).text;
                        collapse_spaces(t);
                        if (!t.empty()) out += (out.empty() ? "" : " ") + t;
                    };
                    for (const auto& [x0, x1] : spans) {
                        LineBox q = b;
                        q.x0 = x0 + 5, q.x1 = x1 - 5;  // read_formula adds a margin of 8, which must not reach the next word
                        auto [mr, spam] = read_formula(q, 1);
                        std::string& t = mr.latex;
                        std::string tail;
                        while (!t.empty() && std::strchr(".,;: ", t.back())) tail.insert(tail.begin(), t.back()), t.pop_back();
                        if (spam || t.size() < 3 || mr.avg_conf < 0.55f || t.find('=') == std::string::npos || t.find('$') != std::string::npos) continue;
                        text_part(at, x0 - 1);
                        out += (out.empty() ? "$" : " $") + t + "$" + (tail.empty() ? "" : tail.substr(0, 1));
                        at = x1 + 1;
                    }
                    if (at > b.x0) {
                        text_part(at, b.x1);
                        r.text = std::move(out);
                    }
                }
                DocLine& dl = dlines[i];
                dl.id = b.id; dl.page_idx = b.page_idx; dl.role = b.role;
                dl.x0 = b.x0; dl.y0 = b.y0; dl.x1 = b.x1; dl.y1 = b.y1;
                dl.text = std::move(r.text); dl.lang = std::move(r.lang); dl.confidence = r.confidence;
                job->lines_done.fetch_add(1, std::memory_order_relaxed);
            };

            // Widest lines first, so that no worker starts a long line when the others are done.
            std::vector<int> line_order(nl);
            std::iota(line_order.begin(), line_order.end(), 0);
            std::stable_sort(line_order.begin(), line_order.end(), [&](int a, int b) { return boxes[a].x1 - boxes[a].x0 > boxes[b].x1 - boxes[b].x0; });
            parallel_for(static_cast<int>(nl), line_workers, [&](int k) { read_line(static_cast<size_t>(line_order[k])); });
            // Lines that the recognizer doubts get a second look, except on pages of formulas: those are read by the formula model.
            if (std::count_if(reading.begin(), reading.end(), [](const RecResult& q) { return formula_like(q.text); }) < 3) {
                std::vector<int> doubt;
                for (size_t i = 0; i < nl; ++i) if (reading[i].confidence < Recognizer::kSure && reading[i].text.size() >= 3 && !formula_like(reading[i].text)) doubt.push_back(static_cast<int>(i));
                // On a crowded page of small print nearly every line is in doubt: the forty worst, not the whole page twice.
                if (doubt.size() > 40) {
                    std::nth_element(doubt.begin(), doubt.begin() + 40, doubt.end(), [&](int a, int b) { return reading[static_cast<size_t>(a)].confidence < reading[static_cast<size_t>(b)].confidence; });
                    doubt.resize(40);
                }
                std::stable_sort(doubt.begin(), doubt.end(), [&](int a, int b) { return boxes[static_cast<size_t>(a)].x1 - boxes[static_cast<size_t>(a)].x0 > boxes[static_cast<size_t>(b)].x1 - boxes[static_cast<size_t>(b)].x0; });
                parallel_for(static_cast<int>(doubt.size()), line_workers, [&](int k) {
                    const auto i = static_cast<size_t>(doubt[static_cast<size_t>(k)]);
                    const GrayImage crop = crop_line(img, boxes[i], 3);
                    if (rec->second_look(crop.px.data(), crop.w, crop.h, reading[i])) collapse_spaces(reading[i].text);
                });
            }
            for (auto& b : boxes) b.y0 += b.grown_up, b.y1 -= b.grown_down, b.grown_up = b.grown_down = 0.f;  // the order of the lines goes by their letters
            // Black scanner borders and page edges read as "!", "|" or "I" between the lines of the text.
            {
                std::vector<float> left, right;
                for (size_t i = 0; i < nl; ++i)
                    if (reading[i].text.size() >= 20 && reading[i].confidence >= 0.7f) left.push_back(boxes[i].x0), right.push_back(boxes[i].x1);
                std::vector<char> speck(nl, 0);
                if (left.size() >= 8) {
                    std::sort(left.begin(), left.end());
                    std::sort(right.begin(), right.end());
                    const float bx0 = left[left.size() / 10], bx1 = right[right.size() - 1 - right.size() / 10];
                    for (size_t i = 0; i < nl; ++i) {
                        const auto cps = decode_utf8(reading[i].text);
                        const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1);
                        speck[i] = cps.size() <= 3 && (cx < std::min(bx0, 0.1f * img.w) || cx > std::max(bx1, 0.9f * img.w)) &&
                                   std::none_of(cps.begin(), cps.end(), [](char32_t c) { return c >= U'0' && c <= U'9'; });
                    }
                }
                if (std::count(speck.begin(), speck.end(), 1) < 3) std::fill(speck.begin(), speck.end(), 0);
                // Ornaments, stamps and dirt on a page of well-read text: short scraps that the recognizer doubts, or in another script.
                {
                    size_t good = 0, sure = 0, all = 0, latin = 0;
                    for (size_t i = 0; i < nl; ++i) {
                        const size_t n = reading[i].text.size();
                        all += n;
                        if (reading[i].confidence >= 0.8f && n >= 8) ++good, sure += n, latin += reading[i].lang == "en" ? n : 0;
                    }
                    if (good >= 8 && sure * 10 >= all * 7)
                        for (size_t i = 0; i < nl; ++i) {
                            const auto cps = decode_utf8(reading[i].text);
                            if (cps.size() > 5) continue;
                            const bool digit = std::any_of(cps.begin(), cps.end(), [](char32_t c) { return c >= U'0' && c <= U'9'; });
                            if (digit && neural_table[i]) continue;
                            const bool foreign = latin * 10 >= sure * 9 && std::all_of(cps.begin(), cps.end(), [](char32_t c) { return c >= 0x900 && c < 0xE00; });
                            if (reading[i].confidence < (digit ? 0.5f : 0.72f) || foreign) speck[i] = 1;
                        }
                }
                if (std::count(speck.begin(), speck.end(), 1) >= 1) {
                    size_t w = 0;
                    for (size_t i = 0; i < nl; ++i) {
                        if (speck[i]) continue;
                        if (w != i) boxes[w] = std::move(boxes[i]), reading[w] = std::move(reading[i]), neural_math[w] = neural_math[i], neural_table[w] = neural_table[i];
                        ++w;
                    }
                    nl = w;
                    boxes.resize(nl), reading.resize(nl), neural_math.resize(nl), neural_table.resize(nl), formula.resize(nl), dlines.resize(nl), line_order.resize(nl);
                    std::iota(line_order.begin(), line_order.end(), 0);
                }
            }
            for (size_t i = 0; i < nl; ++i) {
                formula[i] = formula_like(reading[i].text);
                formula_cnt += formula[i];
            }
            settle_page_kind();
            // Without a line that reads like a formula, tall lines are letterheads, signatures and large type: nothing for the
            // formula model, whatever the page network marked.
            has_formulas = formula_cnt > 0 && static_cast<size_t>(formula_cnt) * 50 >= nl;  // one odd line among 150 is no reason to search the page
            // On pages with formulas the line finder cuts rows at the wide spaces around operators: join them again.
            if (is_math_page && math_rec && math_rec->loaded()) {
                std::vector<char> prose(nl, 0), keep, grown;
                for (size_t i = 0; i < nl; ++i) prose[i] = running_text(reading[i].text) || neural_table[i] || boxes[i].role == "margin";
                merge_row_pieces(boxes, prose, med_h, keep, grown);
                size_t w = 0;
                for (size_t i = 0; i < nl; ++i) {
                    if (!keep[i]) continue;
                    if (w != i) boxes[w] = std::move(boxes[i]), reading[w] = std::move(reading[i]), neural_math[w] = neural_math[i], neural_table[w] = neural_table[i], grown[w] = grown[i], formula[w] = formula[i];
                    ++w;
                }
                nl = w;
                boxes.resize(nl), reading.resize(nl), neural_math.resize(nl), neural_table.resize(nl), formula.resize(nl), dlines.resize(nl), line_order.resize(nl);
                std::iota(line_order.begin(), line_order.end(), 0);
                parallel_for(static_cast<int>(nl), line_workers, [&](int k) { if (grown[static_cast<size_t>(k)]) read_line(static_cast<size_t>(k)); });
                formula_cnt = 0;
                for (size_t i = 0; i < nl; ++i) formula_cnt += formula[i] = formula_like(reading[i].text);
            }
            // Exercise lists: rows of a number and an expression ("12. a + [b - (a - b)]."). Found while the plain readings are
            // still there; read after everything else.
            struct Exercise { std::string label; LineBox num, expr; };
            std::vector<Exercise> exercises;
            if (math_rec && math_rec->loaded() && nl >= 4) {
                auto number_only = [](const std::string& s, std::string& label) {
                    size_t i = 0;
                    std::string d;
                    while (i < s.size() && !std::isdigit(static_cast<unsigned char>(s[i]))) if (++i > 3) return size_t{0};
                    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) d += s[i++];
                    if (d.empty() || d.size() > 3 || i >= s.size() || !std::strchr(".,:)", s[i])) return size_t{0};
                    label = d + (s[i] == ')' ? ")" : ".");
                    return i + 1;
                };
                for (size_t i = 0; i < nl; ++i) {
                    const LineBox& b = boxes[i];
                    const float h = b.y1 - b.y0;
                    Exercise e{"", b, b};
                    const size_t cut = number_only(reading[i].text, e.label);
                    if (!cut) continue;
                    std::string rest;
                    e.expr.x0 = b.x1;
                    if (reading[i].text.size() > cut + 1) {
                        rest = reading[i].text.substr(cut);
                        if (running_text(rest)) continue;
                        // Cut at the gap after the number, and make sure that it is the number that was cut off.
                        const GrayImage line = crop_line(img, b, 0);
                        int gaps = 0;
                        bool done = false;
                        for (int x = 2, s = -1; x < std::min(line.w, static_cast<int>(5 * h)) && gaps < 4 && !done; ++x) {
                            bool ink = false;
                            for (int y = line.h / 8; y < line.h && !ink; ++y) ink = line.px[static_cast<size_t>(y) * line.w + x] < 140;
                            if (!ink) { if (s < 0) s = x; continue; }
                            if (s > 2 && static_cast<float>(x - s) > 0.22f * h) {
                                ++gaps;
                                LineBox num = b;
                                num.x1 = b.x0 + static_cast<float>(s);
                                const GrayImage c = crop_line(img, num, 3);
                                std::string again;
                                const std::string got = rec->recognize(c.px.data(), c.w, c.h, "en").text;
                                if (const size_t m = number_only(got, again); m && m + 1 >= got.size() && again == e.label) e.num = num, e.expr.x0 = b.x0 + 0.5f * static_cast<float>(s + x), done = true;
                            }
                            s = -1;
                        }
                        if (!done) continue;
                    }
                    // The rest of the row, however many pieces the line finder made of it.
                    std::vector<size_t> row;
                    for (size_t j = 0; j < nl; ++j)
                        if (j != i && boxes[j].x0 > e.num.x1 - 2 && boxes[j].y0 < 0.5f * (b.y0 + b.y1) && boxes[j].y1 > 0.5f * (b.y0 + b.y1)) row.push_back(j);
                    std::sort(row.begin(), row.end(), [&](size_t p, size_t q) { return boxes[p].x0 < boxes[q].x0; });
                    for (size_t j : row) {
                        if (boxes[j].x0 - e.expr.x1 > 3.5f * h) break;
                        rest += " " + reading[j].text;
                        e.expr.x1 = std::max(e.expr.x1, boxes[j].x1), e.expr.y0 = std::min(e.expr.y0, boxes[j].y0), e.expr.y1 = std::max(e.expr.y1, boxes[j].y1);
                    }
                    if (e.expr.x1 - e.expr.x0 > h && formula_like(rest) && !running_text(rest)) exercises.push_back(std::move(e));
                }
                // A list has several numbers below each other.
                std::vector<char> listed(exercises.size(), 0);
                for (size_t i = 0; i < exercises.size(); ++i) {
                    int n = 0;
                    for (const auto& o : exercises) n += std::abs(o.num.x1 - exercises[i].num.x1) < 0.7f * (exercises[i].num.y1 - exercises[i].num.y0);
                    listed[i] = n >= 4;
                }
                size_t w = 0;
                for (size_t i = 0; i < exercises.size(); ++i) if (listed[i]) { if (w != i) exercises[w] = std::move(exercises[i]); ++w; }
                exercises.resize(w);
            }
            // Display formulas are cut into pieces by the line finder: find them again by their ink and read each as one.
            if (has_formulas && math_rec && math_rec->loaded() && nl >= 3) {
                std::vector<char> prose(nl, 0);
                for (size_t i = 0; i < nl; ++i) prose[i] = running_text(reading[i].text) || boxes[i].role == "margin";
                auto found = find_display_formulas(img, boxes, prose, med_h);
                for (auto& e : exercises)  // fractions reach above and below the line of the number
                    for (const auto& q : found) {
                        const float cy = 0.5f * (e.num.y0 + e.num.y1);
                        if (q.y0 > cy || q.y1 < cy || q.x1 < e.expr.x0 || q.x0 > e.expr.x1) continue;
                        if (std::count_if(exercises.begin(), exercises.end(), [&](const Exercise& o) { return 0.5f * (o.num.y0 + o.num.y1) > q.y0 && 0.5f * (o.num.y0 + o.num.y1) < q.y1; }) != 1) continue;
                        e.expr.y0 = std::min(e.expr.y0, q.y0), e.expr.y1 = std::max(e.expr.y1, q.y1), e.expr.x1 = std::max(e.expr.x1, q.x1);
                    }
                std::vector<std::string> latex(found.size());
                std::vector<int> longest(found.size());  // first, so that no worker starts a long formula when the others are done
                std::iota(longest.begin(), longest.end(), 0);
                std::sort(longest.begin(), longest.end(), [&](int a, int b) { return found[a].x1 - found[a].x0 > found[b].x1 - found[b].x0; });
                parallel_for(static_cast<int>(found.size()), line_workers, [&](int i) {
                    const int k = longest[static_cast<size_t>(i)];
                    const auto [mr, spam] = read_formula(found[static_cast<size_t>(k)], 1);
                    const std::string& t = mr.latex;
                    const bool sign = t.find('=') != std::string::npos || t.find('^') != std::string::npos || t.find('_') != std::string::npos || t.find("\\frac") != std::string::npos || t.find("\\int") != std::string::npos || t.find("\\sqrt") != std::string::npos || t.find("\\sum") != std::string::npos;
                    if (!spam && sign && mr.tokens >= 5 && mr.avg_conf >= 0.55f) latex[static_cast<size_t>(k)] = t;
                });
                std::vector<char> drop(nl, 0);
                for (size_t f = 0; f < found.size(); ++f) {
                    if (latex[f].empty()) continue;
                    LineBox& q = found[f];
                    for (size_t i = 0; i < nl; ++i) {
                        const float cx = 0.5f * (boxes[i].x0 + boxes[i].x1), cy = 0.5f * (boxes[i].y0 + boxes[i].y1);
                        if (!prose[i] && cx > q.x0 - 2 && cx < q.x1 + 2 && cy > q.y0 - 2 && cy < q.y1 + 2) drop[i] = 1;
                    }
                    q.id = "p" + std::to_string(pi) + "_f" + std::to_string(f);
                    q.page_idx = pi;
                }
                size_t w = 0;
                for (size_t i = 0; i < nl; ++i) {
                    if (drop[i]) continue;
                    if (w != i) boxes[w] = std::move(boxes[i]), reading[w] = std::move(reading[i]), neural_math[w] = neural_math[i], neural_table[w] = neural_table[i], formula[w] = formula[i];
                    ++w;
                }
                boxes.resize(w), reading.resize(w), neural_math.resize(w), neural_table.resize(w), formula.resize(w);
                for (size_t f = 0; f < found.size(); ++f) {
                    if (latex[f].empty()) continue;
                    size_t at = 0;
                    while (at < boxes.size() && boxes[at].y0 < found[f].y0) ++at;
                    RecResult q;
                    q.text = "$$" + latex[f] + "$$", q.lang = "en", q.confidence = 0.8f;
                    const auto o = static_cast<long>(at);
                    boxes.insert(boxes.begin() + o, found[f]);
                    reading.insert(reading.begin() + o, std::move(q));
                    neural_math.insert(neural_math.begin() + o, true);
                    neural_table.insert(neural_table.begin() + o, false);
                    formula.insert(formula.begin() + o, 1);
                    ++formula_cnt;
                }
                nl = boxes.size();
                dlines.resize(nl);
                line_order.resize(nl);
                std::iota(line_order.begin(), line_order.end(), 0);
            }
            settle_page_kind();
            parallel_for(static_cast<int>(nl), line_workers, [&](int k) { do_line(static_cast<size_t>(line_order[k])); });

            // Page-level majority-Latin cleanup: if >=70% of non-trivial lines on this scanned page are
            // English/Latin, re-decode stray Indic-misfired noisy lines under the "en" script mask.
            {
                int en_lines = 0, tot_lines = 0;
                for (const auto& dl : dlines) {
                    if (dl.text.size() < 4 || dl.text.rfind("$$", 0) == 0) continue;
                    ++tot_lines;
                    if (dl.lang == "en") ++en_lines;
                }
                if (en_lines >= 4 && en_lines * 10 >= tot_lines * 7) {
                    for (size_t i = 0; i < nl; ++i) {
                        if (dlines[i].lang != "en" && dlines[i].text.rfind("$$", 0) != 0 && !dlines[i].text.empty()) {
                            GrayImage crop = crop_line(img, boxes[i], 3);
                            RecResult r2 = rec->recognize_twice(crop.px.data(), crop.w, crop.h, "en");
                            collapse_spaces(r2.text);
                            dlines[i].text = std::move(r2.text);
                            dlines[i].lang = "en";
                            dlines[i].confidence = r2.confidence;
                        }
                    }
                }
            }
            for (auto& dl : dlines) if (dl.lang == "en" && dl.text.compare(0, 2, "$$") != 0) dl.text = fix_dates(fix_latin_confusions(dl.text));
            for (auto& dl : dlines) if (dl.lang == "ml") dl.text = modern_malayalam(dl.text);
            settle_scripts(dlines);
            clean_english_page(dlines);
            for (auto& dl : dlines) if (dl.lang == "en") dl.text = wrap_inline_equations(dl.text);
            if (!exercises.empty()) {
                // Some room for exponents, but never into the row above or below.
                for (auto& e : exercises) {
                    const float cy = 0.5f * (e.num.y0 + e.num.y1), h = e.num.y1 - e.num.y0;
                    float lo = -1e9f, hi = 1e9f;
                    for (const auto& o : exercises) {
                        const float oy = 0.5f * (o.num.y0 + o.num.y1);
                        if (oy < cy - 0.5f * h) lo = std::max(lo, 0.5f * (oy + cy) - 0.05f * h);
                        if (oy > cy + 0.5f * h) hi = std::min(hi, 0.5f * (oy + cy) + 0.05f * h);
                    }
                    // read_formula adds a margin of 8 pixels.
                    e.expr.y0 = std::max(e.expr.y0, lo + 8.f), e.expr.y1 = std::min(e.expr.y1, hi - 8.f);
                }
                // The same numbers inside of formulas that were read as a whole.
                for (auto& d : dlines) {
                    if (d.text.compare(0, 2, "$$") != 0) continue;
                    size_t i = 2;
                    while (i < d.text.size() && std::isdigit(static_cast<unsigned char>(d.text[i]))) ++i;
                    if (i < 4 || i > 5 || i >= d.text.size() || !std::strchr(".,", d.text[i])) continue;
                    const std::string label = d.text.substr(2, i - 2) + ".";
                    ++i;
                    for (bool more = true; more;) {
                        more = false;
                        for (const char* s : {"\\quad", "\\qquad", "\\ ", "\\,", "~", " "}) if (d.text.compare(i, std::strlen(s), s) == 0) i += std::strlen(s), more = true;
                    }
                    if (i + 4 >= d.text.size() || std::isdigit(static_cast<unsigned char>(d.text[i])) || d.text.compare(d.text.size() - 2, 2, "$$") != 0) continue;
                    d.text = label + " $" + d.text.substr(i, d.text.size() - 2 - i) + "$", d.item = true;
                }
                std::vector<std::string> latex(exercises.size());
                parallel_for(static_cast<int>(exercises.size()), line_workers, [&](int k) {
                    auto [mr, spam] = read_formula(exercises[static_cast<size_t>(k)].expr, 1);
                    std::string& s = mr.latex;
                    while (!s.empty() && std::strchr(".,;:~ ", s.back()) && !(s.size() > 1 && s[s.size() - 2] == '\\')) s.pop_back();
                    if (!spam && mr.tokens >= 3 && mr.avg_conf >= 0.5f && s.find('$') == std::string::npos) latex[static_cast<size_t>(k)] = s;
                });
                for (size_t k = 0; k < exercises.size(); ++k) {
                    if (latex[k].empty()) continue;
                    const auto& e = exercises[k];
                    LineBox row = e.num;
                    row.x1 = e.expr.x1, row.y0 = std::min(e.num.y0, e.expr.y0), row.y1 = std::max(e.num.y1, e.expr.y1);
                    size_t at = nl, m = 0;
                    std::vector<LineBox> kb;
                    std::vector<DocLine> kl;
                    for (size_t i = 0; i < nl; ++i) {  // whatever was read here before, also formulas that took in several rows
                        const float ov = std::min(boxes[i].y1, row.y1) - std::max(boxes[i].y0, row.y0), cx = 0.5f * (boxes[i].x0 + boxes[i].x1);
                        if (ov > 0.45f * std::min(boxes[i].y1 - boxes[i].y0, row.y1 - row.y0) && cx > row.x0 - 2 && cx < row.x1 + 2 && dlines[i].id.find("_x") == std::string::npos) { at = std::min(at, m); continue; }
                        kb.push_back(std::move(boxes[i])), kl.push_back(std::move(dlines[i])), ++m;
                    }
                    if (at > m) { at = 0; while (at < m && kb[at].y0 < row.y0) ++at; }
                    row.id = "p" + std::to_string(pi) + "_x" + std::to_string(k), row.page_idx = pi, row.role = "text";
                    DocLine d;
                    d.id = row.id, d.page_idx = pi, d.x0 = row.x0, d.y0 = row.y0, d.x1 = row.x1, d.y1 = row.y1;
                    d.text = e.label + " $" + latex[k] + "$", d.lang = "en", d.confidence = 0.8f, d.item = true;
                    kb.insert(kb.begin() + static_cast<long>(at), row), kl.insert(kl.begin() + static_cast<long>(at), d);
                    boxes = std::move(kb), dlines = std::move(kl);
                    nl = boxes.size();
                }
            }
            if (std::count_if(dlines.begin(), dlines.end(), [](const DocLine& l) { return photo_scrap(l, l.confidence >= 0.85f); }) >= 4) {
                std::vector<PictureBox> text;
                for (const auto& l : dlines) if (l.confidence >= 0.7f && l.text.size() >= 3) text.push_back({l.x0, l.y0, l.x1, l.y1});
                std::vector<DocLine> kept = dlines;
                drop_photo_scraps(kept, find_pictures(img, text, {}), static_cast<float>(img.w) * static_cast<float>(img.h), 1.f, 1.f);
                if (kept.size() < dlines.size()) {
                    std::vector<LineBox> kb;
                    for (size_t i = 0, k = 0; i < dlines.size() && k < kept.size(); ++i) if (dlines[i].id == kept[k].id) kb.push_back(std::move(boxes[i])), ++k;
                    boxes = std::move(kb), dlines = std::move(kept);
                    nl = boxes.size();
                }
            }
            page_outs[pi].width = static_cast<float>(img.w);
            page_outs[pi].height = static_cast<float>(img.h);
            // Notes in the margin are no part of tables or of the running text.
            if (std::any_of(boxes.begin(), boxes.end(), [](const LineBox& b) { return b.role == "margin"; })) {
                std::vector<LineBox> kb;
                std::vector<DocLine> kl;
                for (size_t i = 0; i < nl; ++i) {
                    const bool note = boxes[i].role == "margin";
                    if (note) dlines[i].role = "margin";
                    (note ? page_outs[pi].note_boxes : kb).push_back(std::move(boxes[i]));
                    (note ? page_outs[pi].note_lines : kl).push_back(std::move(dlines[i]));
                }
                boxes = std::move(kb), dlines = std::move(kl);
                nl = boxes.size();
            }
            {
                std::vector<char> taken;
                page_outs[pi].tables = image_tables(img, boxes, dlines, *rec, line_workers, false, taken, table_net.get(), small_print);
                std::vector<LineBox> kb;
                std::vector<DocLine> kl;
                for (size_t i = 0; i < nl; ++i)
                    if (!taken[i]) { kb.push_back(std::move(boxes[i])); kl.push_back(std::move(dlines[i])); }
                boxes = std::move(kb), dlines = std::move(kl);
            }
            if (job->format == "json") {
                std::vector<PictureBox> text, grids;
                // On a handwritten page the unsure lines are writing as well, not drawings.
                size_t sure = 0, chars = 1;
                for (const auto& l : dlines) chars += l.text.size(), sure += l.confidence >= 0.85f ? l.text.size() : 0;
                const float least = sure * 10 < chars * 6 ? 0.2f : 0.7f;
                for (const auto& l : dlines) if (l.confidence >= least && l.text.size() >= 3) text.push_back({l.x0, l.y0, l.x1, l.y1});
                for (const auto& t : page_outs[pi].tables) grids.push_back({t.x0, t.y0, t.x1, t.y1});
                page_outs[pi].pictures = pictures_on(img, text, grids);
            }
            mark_running_head(dlines, static_cast<float>(img.h));
            for (size_t i = 0; i < boxes.size() && i < dlines.size(); ++i) if (dlines[i].role == "header") boxes[i].role = "header";
            page_outs[pi].boxes = std::move(boxes);
            page_outs[pi].lines = std::move(dlines);
            job->pages_done.fetch_add(1, std::memory_order_relaxed);
        };

        // Turns the lines and tables of one read page image into document blocks.
        size_t total_lines_cnt = 0, total_tables_cnt = 0;
        auto append_image_page = [&](int pi, Document& doc) {
            total_lines_cnt += page_outs[pi].lines.size();
            auto split = extract_page_tables(page_outs[pi].lines, pi);
            for (size_t ti = split.tables.size(); ti-- > 0;) {
                auto& t = split.tables[ti];
                float sum = 0, count = 0;
                for (const auto& l : t.lines) sum += l.confidence * static_cast<float>(l.text.size()), count += static_cast<float>(l.text.size());
                if (count == 0 || !scraps(t.table_rows, sum / count)) continue;
                for (auto& l : t.lines) l.role = "text", split.non_table.push_back(std::move(l));
                split.tables.erase(split.tables.begin() + static_cast<long>(ti));
                split.table_y0.erase(split.table_y0.begin() + static_cast<long>(ti));
            }
            // On a page of unread handwriting, single letters and signs are pieces of writing.
            {
                size_t own = 0, foreign = 0;  // letters of longer lines, Latin and other
                for (const auto& l : split.non_table) if (const auto u = decode_utf8(l.text); u.size() >= 6) for (char32_t c : u) own += c < 0x250 && c > 64, foreign += c >= 0x900 && c < 0x1200;
                const bool spare = foreign * 5 > own;  // signs of other scripts are text on such a page
                auto piece = [spare](const DocLine& l) {
                    const auto n = decode_utf8(l.text).size();
                    return l.role == "text" && l.confidence < 0.95f && n <= 3 && std::none_of(l.text.begin(), l.text.end(), [](unsigned char c) { return std::isdigit(c) != 0; }) && (!spare || std::none_of(l.text.begin(), l.text.end(), [](unsigned char c) { return c >= 0xE0 && c < 0xE2; })) &&
                           (std::any_of(l.text.begin(), l.text.end(), [](unsigned char c) { return c >= 0xE0; }) || scraps({{l.text}}, 0.f));
                };
                const auto pieces = std::count_if(split.non_table.begin(), split.non_table.end(), piece);
                if (pieces >= 6 && pieces * 4 > static_cast<long>(split.non_table.size())) std::erase_if(split.non_table, piece);
            }
            for (auto& t : page_outs[pi].tables) {
                t.block.page_idx = pi;
                split.tables.push_back(std::move(t.block));
                split.table_y0.push_back(t.y0);
            }
            total_tables_cnt += split.tables.size();
            std::map<std::string, LineBox> box_map;
            for (auto& b : page_outs[pi].boxes) box_map[b.id] = std::move(b);
            std::vector<LineBox> p_boxes;
            std::vector<DocLine> p_lines;
            for (auto& l : split.non_table) {
                if (auto it = box_map.find(l.id); it != box_map.end()) p_boxes.push_back(std::move(it->second));
                p_lines.push_back(std::move(l));
            }
            std::vector<LineBox> n_boxes;
            std::vector<DocLine> n_lines;
            take_margin_notes(p_boxes, p_lines, page_outs[pi].width, n_boxes, n_lines);
            take_margin_letters(p_boxes, p_lines, page_outs[pi].width, n_boxes, n_lines);
            // Pieces of one line, cut at its wide word spaces, belong together. Only where the page is one column of justified text.
            if (p_boxes.size() == p_lines.size() && find_text_edges(p_boxes, page_outs[pi].width).found) {
                PdfBboxPage bp;
                bp.boxes = std::move(p_boxes), bp.lines = std::move(p_lines);
                rejoin_lines(bp);
                p_boxes = std::move(bp.boxes), p_lines = std::move(bp.lines);
            }
            for (auto& b : page_outs[pi].note_boxes) b.role = "text", n_boxes.push_back(std::move(b));  // the order is found for text only
            for (auto& l : page_outs[pi].note_lines) l.role = "text", n_lines.push_back(std::move(l));
            auto plinks = flow_link_order(p_boxes);
            Document pdoc = assemble_document(p_lines, plinks, 1);
            interleave_page_tables(pdoc.blocks, split.tables, split.table_y0, page_outs[pi].width);
            add_figures(pdoc, page_outs[pi].pictures, pi, page_outs[pi].width);
            if (!n_lines.empty()) {
                Document notes = assemble_document(n_lines, flow_link_order(n_boxes), 1);
                for (auto& blk : notes.blocks) blk.role = "margin", pdoc.blocks.push_back(std::move(blk));
            }
            if (job->keep_furniture) add_page_furniture(pdoc, p_lines);
            doc.page_sizes.emplace_back(page_outs[pi].width, page_outs[pi].height);
            for (auto& blk : pdoc.blocks) doc.blocks.push_back(std::move(blk));
        };

        // 1. Fast path for born-digital PDFs when pdf_mode == "auto":
        //    pdftotext -bbox-layout -> exact word/line boxes -> table_detect -> flow_link_order (99.99% F1!)
        std::set<int> profiled;  // pages that render faster in colour
        std::vector<std::pair<float, float>> page_sizes;  // in points, when the glyph dump has told them
        if (is_pdf && pdf_mode == "auto") {
            auto glyph_dump = std::async(std::launch::async, [&] { return extract_pdf_glyphs(upload_path.string(), max_pages); });
            std::string xml = extract_pdf_bbox_xml(upload_path.string(), max_pages);
            drop_double_words(xml);
            // Exact math from glyph names and positions, spliced in as $...$ / $$...$$ words.
            auto glyph_pages = parse_glyph_dump(glyph_dump.get());
            const bool has_glyphs = !glyph_pages.empty();
            for (const auto& g : glyph_pages) if (g.profiled) profiled.insert(g.page_idx);
            for (const auto& g : glyph_pages) page_sizes.emplace_back(g.width, g.height);
            if (has_glyphs) correct_page_frames(xml, glyph_pages);
            if (has_glyphs) restore_lost_letters(xml, glyph_pages);
            if (has_glyphs) join_split_words(xml, glyph_pages);
            if (has_glyphs) rotate_sideways_pages(xml, glyph_pages);
            if (has_glyphs) xml = splice_glyph_math(xml, glyph_pages);
            if (has_glyphs) set_stacked_scripts(xml);
            auto bpages = parse_pdftotext_bbox(xml, !has_glyphs);
            size_t total_chars = 0, valid_cps = 0, pua_cps = 0;
            for (const auto& bp : bpages) {
                for (const auto& l : bp.lines) {
                    total_chars += l.text.size();
                    const std::string& s = l.text;
                    for (size_t i = 0; i < s.size();) {
                        unsigned char c = static_cast<unsigned char>(s[i]);
                        uint32_t cp = c;
                        size_t len = 1;
                        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
                            len = 2;
                        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
                            len = 3;
                        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
                            len = 4;
                        }
                        if (cp > 0x20) {
                            ++valid_cps;
                            if ((cp >= 0xE000 && cp <= 0xF8FF) || cp == 0xFFFD) ++pua_cps;
                        }
                        i += len;
                    }
                }
            }
            const bool text_layer_ok = (total_chars >= 40) && (valid_cps > 0) && (pua_cps * 10 < valid_cps);
            if (text_layer_ok) {
                tag_multipage_furniture(bpages);
                Document doc;
                doc.num_pages = std::max(1, static_cast<int>(bpages.size()));
                int total_lines = 0;
                size_t total_tables = 0;
                page_outs.resize(bpages.size());
                // The page in grey at reading size; the last one is kept, because several steps look at it.
                GrayImage kept;
                int kept_page = -1;
                auto page_image = [&](int page, size_t bi) -> const GrayImage* {
                    if (kept_page == page) return &kept;
                    std::string path;
                    const std::string pdf = upload_path.string();
                    kept_page = -1;
                    const bool ok = render_pdf_page(pdf, page + 1, size_dpi(bpages[bi].width, bpages[bi].height, 200), (tdir / ("pg_" + std::to_string(bi))).string(), path, profiled.count(page) > 0) && load_gray_image(path, kept, nullptr);
                    if (!path.empty()) { std::error_code ec; fs::remove(path, ec); }
                    if (!ok) return nullptr;
                    kept_page = page;
                    return &kept;
                };
                // Pages whose text layer is missing, or says something else than the page shows, are read as images.
                auto read_as_image = [&](const PdfBboxPage& bp, size_t bi) {
                    const GlyphPage* gp = nullptr;
                    for (const auto& g : glyph_pages) if (g.page_idx == bp.page_idx) gp = &g;
                    if (!gp) return false;
                    float pic = 0.f;
                    for (const auto& im : gp->images) pic += std::max(0.f, std::min(im.x1, bp.width) - std::max(im.x0, 0.f)) * std::max(0.f, std::min(im.y1, bp.height) - std::max(im.y0, 0.f));
                    size_t chars = 0;
                    std::string all;
                    for (const auto& l : bp.lines) {
                        chars += l.text.size();
                        bool math = false;  // formulas are full of signs and say nothing about the text layer
                        for (char c : l.text) { if (c == '$') { math = !math; continue; } if (!math) all += c; }
                        all += '\n';
                    }
                    const bool drawn = gp->shapes.size() > 300;  // text drawn as outlines
                    const bool stamp = ((pic > 0.5f * bp.width * bp.height) || drawn) && chars < 260;  // a scan with a printed-on case number, or with hardly any text behind it
                    size_t letters = 0, signs = 0;
                    for (char32_t c : decode_utf8(all)) (c > 0xBF || std::isalnum(static_cast<int>(c)) ? letters : signs) += c > 32;
                    // Hardly any letters and no words: the ratio of words has nothing to count.
                    const float theirs = signs > 2 * letters && word_share(all) < 0.1f ? 0.f : english_ratio(all);  // a page of formulas is full of signs, but its words are words
                    const bool noise = theirs < 0.5f && signs > 20 && signs * 2 > letters && !stamp && std::count(all.begin(), all.end(), '.') * 3 < static_cast<long>(signs);  // not dot leaders
                    // Fonts without a Unicode table: the page shows letters that the text layer does not contain.
                    const size_t mute = static_cast<size_t>(std::count_if(gp->glyphs.begin(), gp->glyphs.end(), [](const PdfGlyph& g) { return !g.uni && g.name.empty(); }));
                    const bool silent = !stamp && mute > 40 && mute * 10 > gp->glyphs.size() * 3;
                    const bool odd = !stamp && !noise && !silent && doubtful_text(all);
                    // A scan with somebody else's reading behind it: ours replaces it if it has clearly more real words.
                    const bool weak = !stamp && !noise && !silent && !odd && is_scanned_page(*gp) && theirs < 0.85f && letters > 150;
                    // The hidden text of a scan never holds usable formulas: a page with several of them is read from its image.
                    const auto formulas = std::count_if(bp.lines.begin(), bp.lines.end(), [](const DocLine& l) { return formula_like(l.text) && !running_text(l.text); });
                    const bool mathy = !stamp && !noise && !silent && !odd && gp->hidden > 100 && is_scanned_page(*gp) && formulas >= 3 && math_rec && math_rec->loaded();
                    const float garbled = stamp || odd || noise || silent ? 0.f : broken_indic(all);
                    if (!stamp && !odd && !noise && !silent && !weak && !mathy && garbled < 0.05f) return false;
                    // Some of the lines are read and compared. Rendering the page takes time: a text layer whose long lines
                    // hold mostly real words cannot lose, so it is not checked.
                    std::vector<const DocLine*> pick;
                    if ((odd || weak) && !mathy) {
                        for (const auto& l : bp.lines) if (l.text.size() >= 12 && l.x1 - l.x0 > 4 * (l.y1 - l.y0)) pick.push_back(&l);
                        std::stable_sort(pick.begin(), pick.end(), [](const DocLine* a, const DocLine* b) { return a->text.size() > b->text.size(); });
                        if (pick.size() < 3) return false;
                        pick.resize(std::min<size_t>(pick.size(), weak ? 14 : 10));
                        if (weak) {
                            std::string a;
                            for (const DocLine* l : pick) a += l->text + "\n";
                            if (english_ratio(a) > 0.6f || word_share(a) > 0.75f) return false;
                        }
                    }
                    const GrayImage* shown = page_image(bp.page_idx, bi);
                    if (!shown) return false;
                    GrayImage img = *shown;
                    if ((odd || weak) && !mathy) {
                        // The text layer loses only against a clear, different reading.
                        const float sx = static_cast<float>(img.w) / bp.width, sy = static_cast<float>(img.h) / bp.height;
                        std::vector<char> differs(pick.size(), 0);
                        std::vector<std::string> ours(pick.size());
                        parallel_for(static_cast<int>(pick.size()), n_threads, [&](int k) {
                            LineBox b;
                            b.x0 = pick[k]->x0 * sx, b.x1 = pick[k]->x1 * sx, b.y0 = pick[k]->y0 * sy, b.y1 = pick[k]->y1 * sy;
                            GrayImage cr = crop_line(img, b, 3);
                            const RecResult t = rec->recognize(cr.px.data(), cr.w, cr.h);
                            ours[k] = t.text;
                            differs[k] = t.confidence >= (t.lang == "en" ? 0.80f : 0.70f) && t.text.size() >= 8 && (t.lang != "en" || !doubtful_text(t.text + " " + t.text)) && text_similarity(t.text, pick[k]->text) < 0.4f;
                        });
                        if (weak) {
                            std::string a, b;
                            for (size_t k = 0; k < pick.size(); ++k) a += pick[k]->text + "\n", b += ours[k] + "\n";
                            const float ra = english_ratio(a), rb = english_ratio(b);
                            // In a language that the word list does not know, whole words speak for a reading.
                            if (rb < ra + 0.10f && word_share(b) < word_share(a) + 0.15f) return false;
                        } else if (std::count(differs.begin(), differs.end(), 1) * 2 <= static_cast<long>(pick.size())) return false;
                    }
                    process_page_image(static_cast<int>(bi), img, n_threads, false);
                    size_t got = 0;
                    for (const auto& l : page_outs[bi].lines) got += l.confidence >= 0.6f && l.text.size() >= 5 ? l.text.size() : 0;  // a photo reads as scattered letters
                    for (const auto& t : page_outs[bi].tables) for (const auto& row : t.block.table_rows) for (const auto& c : row) got += c.size();
                    if (garbled >= 0.05f) {
                        std::string ours;
                        for (const auto& l : page_outs[bi].lines) ours += l.text + "\n";
                        for (const auto& t : page_outs[bi].tables) for (const auto& row : t.block.table_rows) for (const auto& c : row) ours += c + " ";
                        return got * 3 > chars * 2 && broken_indic(ours) < 0.4f * garbled;
                    }
                    if (mathy) {
                        std::string ours;
                        for (const auto& l : page_outs[bi].lines) if (l.text.compare(0, 2, "$$") != 0) ours += l.text + "\n";
                        return english_ratio(ours) > theirs - 0.10f;
                    }
                    if (noise) {
                        // Scrambled text can be longer than the page; real words decide.
                        std::string ours;
                        for (const auto& l : page_outs[bi].lines) ours += l.text + "\n";
                        for (const auto& t : page_outs[bi].tables) for (const auto& row : t.block.table_rows) for (const auto& c : row) ours += c + " ";
                        if ((got * 3 > chars && english_ratio(ours) > theirs + 0.3f) || (got * 5 > chars && got > 120 && word_share(ours) > word_share(all) + 0.3f)) return true;
                    }
                    return odd || got > (noise ? chars : silent ? chars * 6 / 10 : weak ? chars * 7 / 10 : 2 * chars + 80);
                };
                for (size_t bi = 0; bi < bpages.size(); ++bi) {
                    auto& bp = bpages[bi];
                    if (read_as_image(bp, bi)) {
                        const int before = static_cast<int>(total_lines_cnt);
                        append_image_page(static_cast<int>(bi), doc);
                        total_lines += static_cast<int>(total_lines_cnt) - before;
                        continue;
                    }
                    for (const auto& g : glyph_pages) if (g.page_idx == bp.page_idx && is_scanned_page(g) && (g.hidden > 100 || g.shapes.size() + g.rules.size() < 5)) {  // not a printed page with a background picture
                        rejoin_lines(bp);
                        mark_running_head(bp.lines, bp.height);
                        for (const auto& l : bp.lines) if (l.role == "header") for (auto& q : bp.boxes) if (q.id == l.id) q.role = "header";
                        // The text layer of a scan often holds "words" read in its photographs.
                        if (std::count_if(bp.lines.begin(), bp.lines.end(), [](const DocLine& l) { return photo_scrap(l, true); }) < 6) continue;
                        if (const GrayImage* full = page_image(bp.page_idx, bi)) {
                            // About 100 dots per inch are enough to tell photographs from print.
                            const int f = std::max(1, static_cast<int>(std::lround(static_cast<float>(full->w) * 72.f / bp.width / 110.f)));
                            GrayImage img;
                            img.w = full->w / f, img.h = full->h / f;
                            img.px.resize(static_cast<size_t>(img.w) * static_cast<size_t>(img.h));
                            for (int y = 0; y < img.h; ++y)
                                for (int x = 0; x < img.w; ++x) {
                                    int sum = 0;
                                    for (int k = 0; k < f * f; ++k) sum += full->px[static_cast<size_t>(y * f + k / f) * static_cast<size_t>(full->w) + static_cast<size_t>(x * f + k % f)];
                                    img.px[static_cast<size_t>(y) * static_cast<size_t>(img.w) + static_cast<size_t>(x)] = static_cast<uint8_t>(sum / (f * f));
                                }
                            const float sx = static_cast<float>(img.w) / bp.width, sy = static_cast<float>(img.h) / bp.height;
                            std::vector<PictureBox> text;
                            for (const auto& w : bp.words) if (w.text.size() >= 3) text.push_back({w.x0 * sx, w.y0 * sy, w.x1 * sx, w.y1 * sy});
                            drop_photo_scraps(bp.lines, find_pictures(img, text, {}), static_cast<float>(img.w) * static_cast<float>(img.h), sx, sy);
                        }
                    }
                    total_lines += static_cast<int>(bp.lines.size());
                    std::vector<DocLine> disp_math, rest;
                    for (auto& l : bp.lines) {
                        (l.text.compare(0, 2, "$$") == 0 ? disp_math : rest).push_back(std::move(l));
                    }
                    // Tables: ruled ones first, then white-space aligned bands, both rebuilt from single words.
                    std::vector<BuiltTable> built;
                    std::vector<TWord> twords;
                    std::vector<TRule> trules;
                    std::vector<BuiltTable> pic_tables;
                    const GlyphPage* gp = nullptr;
                    for (const auto& g : glyph_pages) if (g.page_idx == bp.page_idx) gp = &g;
                    if (gp) {
                        // Dot leaders guide the eye from a label to its number and are not part of either. Some are single dots with spaces.
                        std::vector<char> leader(bp.words.size(), 0);
                        for (size_t i = 0; i < bp.words.size();) {
                            size_t j = i;
                            while (j < bp.words.size() && bp.words[j].text == "." && (j == i || (std::abs(bp.words[j].y1 - bp.words[i].y1) < 1.f && bp.words[j].x0 > bp.words[j - 1].x0 && bp.words[j].x0 - bp.words[j - 1].x1 < 12.f))) ++j;
                            if (j >= i + 3) std::fill(leader.begin() + static_cast<long>(i), leader.begin() + static_cast<long>(j), 1);
                            i = std::max(j, i + 1);
                        }
                        for (size_t wi = 0; wi < bp.words.size(); ++wi) {
                            const auto& w = bp.words[wi];
                            if (leader[wi]) continue;
                            const size_t n = w.text.find_last_not_of('.') + 1, dots = w.text.size() - n;
                            if (dots >= 4 || (n == 0 && dots >= 3)) {
                                if (n) twords.push_back({w.x0, w.y0, w.x0 + (w.x1 - w.x0) * static_cast<float>(n) / (static_cast<float>(n) + 0.5f * static_cast<float>(dots)), w.y1, w.text.substr(0, n)});
                                continue;
                            }
                            // "FeCl" and its small, lowered "3" are one word.
                            if (!twords.empty() && !w.text.empty() && w.text.size() <= 4) {
                                auto& p = twords.back();
                                const float ph = p.y1 - p.y0, h = w.y1 - w.y0;
                                const bool letters = !p.text.empty() && std::isalpha(static_cast<unsigned char>(p.text.back())) && std::all_of(w.text.begin(), w.text.end(), [](unsigned char c) { return std::isalnum(c); });
                                if (letters && h < 0.86f * ph && h > 0.4f * ph && w.y0 > p.y0 + 0.25f * ph && w.y1 > p.y1 - 0.1f * ph && w.y1 < p.y1 + 0.4f * ph && w.x0 - p.x1 > -0.15f * ph && w.x0 - p.x1 < 0.1f * ph) {
                                    p.text += w.text, p.x1 = w.x1;
                                    continue;
                                }
                            }
                            twords.push_back({w.x0, w.y0, w.x1, w.y1, w.text});
                        }
                        for (const auto& q : gp->rules) trules.push_back({q.x0, q.y0, q.x1, q.y1});
                        // Lines and tables that exist only as pixels: scans with a text layer, and embedded pictures.
                        const bool whole = is_scanned_page(*gp);
                        std::vector<PdfRule> pics;
                        for (const auto& im : gp->images) {
                            PdfRule q{std::max(0.f, im.x0), std::max(0.f, im.y0), std::min(bp.width, im.x1), std::min(bp.height, im.y1)};
                            if (im.photo) continue;
                            if (whole || q.x1 - q.x0 < 0.2f * bp.width || (q.x1 - q.x0) * (q.y1 - q.y0) < 0.05f * bp.width * bp.height) continue;
                            size_t inside = 0;
                            for (const auto& w : twords) inside += w.x0 > q.x0 && w.x1 < q.x1 && w.y0 > q.y0 && w.y1 < q.y1;
                            if (inside < 8) pics.push_back(q);
                        }
                        static const GrayImage kNone;
                        // The rules of a scan matter only where words stand in rows of short entries.
                        const GrayImage* rendered = (whole && table_like_rows(twords) >= 3) || !pics.empty() ? page_image(bp.page_idx, bi) : nullptr;
                        const GrayImage& scan = rendered ? *rendered : kNone;
                        if (rendered) {
                            const float sx = bp.width / static_cast<float>(scan.w), sy = bp.height / static_cast<float>(scan.h);
                            if (whole) for (const auto& q : detect_image_rules(scan)) trules.push_back({q.x0 * sx, q.y0 * sy, q.x1 * sx, q.y1 * sy});
                            for (const auto& q : pics) {
                                GrayImage sub;
                                const int px0 = static_cast<int>(q.x0 / sx), py0 = static_cast<int>(q.y0 / sy);
                                sub.w = std::min(scan.w - px0, static_cast<int>((q.x1 - q.x0) / sx));
                                sub.h = std::min(scan.h - py0, static_cast<int>((q.y1 - q.y0) / sy));
                                if (sub.w < 100 || sub.h < 60) continue;
                                for (int y = 0; y < sub.h; ++y) sub.px.insert(sub.px.end(), scan.px.begin() + static_cast<long>(py0 + y) * scan.w + px0, scan.px.begin() + static_cast<long>(py0 + y) * scan.w + px0 + sub.w);
                                // A table stands on an even ground, and its entries form rows.
                                {
                                    std::array<size_t, 32> tone{};
                                    for (size_t k = 0; k < sub.px.size(); k += 7) ++tone[sub.px[k] >> 3];
                                    const auto most = static_cast<size_t>(std::max_element(tone.begin(), tone.end()) - tone.begin());
                                    const size_t ground = tone[most] + (most ? tone[most - 1] : 0) + (most < 31 ? tone[most + 1] : 0);
                                    if (ground * 7 * 100 < sub.px.size() * 35) continue;
                                }
                                auto boxes = detect_printed_lines(sub, bp.page_idx, "pic");
                                {
                                    int rows = 0;
                                    for (const auto& b : boxes) {
                                        const float cy = b.y0 + b.y1, bh = b.y1 - b.y0;
                                        const auto right = std::count_if(boxes.begin(), boxes.end(), [&](const LineBox& o) { return o.x0 > b.x1 && std::abs(o.y0 + o.y1 - cy) < 0.8f * bh; });
                                        const bool first = std::none_of(boxes.begin(), boxes.end(), [&](const LineBox& o) { return o.x1 < b.x0 && std::abs(o.y0 + o.y1 - cy) < 0.8f * bh; });
                                        rows += first && right >= 1;
                                    }
                                    if (boxes.size() < 6 || rows < 3) continue;
                                }
                                std::vector<DocLine> lines(boxes.size());
                                parallel_for(static_cast<int>(boxes.size()), job->threads, [&](int i) {
                                    GrayImage cr = crop_line(sub, boxes[i], 3);
                                    RecResult t = rec->recognize_twice(cr.px.data(), cr.w, cr.h);
                                    lines[i].text = std::move(t.text), lines[i].lang = std::move(t.lang), lines[i].confidence = t.confidence;
                                });
                                std::vector<char> taken;
                                for (auto& t : image_tables(sub, boxes, lines, *rec, job->threads, true, taken, table_net.get())) {
                                    if (t.block.table_rows.size() < 3 || !legible(t.block.table_rows)) continue;
                                    t.x0 = q.x0 + t.x0 * sx, t.x1 = q.x0 + t.x1 * sx, t.y0 = q.y0 + t.y0 * sy, t.y1 = q.y0 + t.y1 * sy;
                                    pic_tables.push_back(std::move(t));
                                }
                            }
                        }
                        // Charts drawn as shapes. They come first: a table around or across one is a mistake, and its other words stay text.
                        std::vector<ReadChart> drawn_charts;
                        if (!is_scanned_page(*gp) || gp->hidden < 20) {
                            std::vector<ChartFill> fills;
                            std::vector<ChartLine> strokes;
                            for (const auto& q : gp->fills) fills.push_back({q.x0, q.y0, q.x1, q.y1, q.rgb, q.box});
                            for (const auto& q : gp->lines) strokes.push_back({q.rgb, q.width, q.p});
                            std::vector<ChartLabel> slanted;
                            // Sideways text is taken out of the page's words when there is little of it: then charts get it from here.
                            size_t aside = 0, seen = 0;
                            for (const auto& g : gp->rotated) {
                                if (std::abs(g.dir_y) < 0.9f || g.text.empty() || g.text == " ") continue;
                                const float mx = g.x + g.dir_y * 0.35f * g.size, my = g.base + g.dir_y * 0.5f * g.adv;
                                ++aside, seen += std::any_of(twords.begin(), twords.end(), [&](const TWord& w) { return mx > w.x0 && mx < w.x1 && my > w.y0 && my < w.y1; });
                            }
                            for (const auto& q : slanted_text(*gp, false, gp->lost > 0 || seen * 4 < aside)) {
                                ChartLabel l{q.x, q.y, q.text, {}};
                                for (const auto& c : q.at) l.end = std::max(l.end, c.second + 0.3f * q.size);
                                for (size_t w = 0; w < twords.size(); ++w)
                                    if (std::any_of(q.at.begin(), q.at.end(), [&](const auto& c) { return c.first > twords[w].x0 && c.first < twords[w].x1 && c.second > twords[w].y0 && c.second < twords[w].y1; })) l.words.push_back(static_cast<int>(w));
                                slanted.push_back(std::move(l));
                            }
                            // Letters drawn as shapes.
                            std::vector<LetterShape> letters;
                            size_t curved = 0;
                            for (const auto& q : gp->fills) {
                                const float w = q.x1 - q.x0, h = q.y1 - q.y0;
                                if (w > 11.f || h > 12.f || std::max(w, h) < 1.2f || q.rgb == 0xFFFFFF) continue;
                                letters.push_back({q.x0, q.y0, q.x1, q.y1, q.rgb, q.box});
                                curved += !q.box && h > 2.f;
                            }
                            // They matter only on pages with bars, curves or rows of marks; reading them takes a large image of the page.
                            bool plotted = false;
                            if (curved >= 30 && letters.size() >= 20 && letters.size() < 8000) {
                                std::vector<PdfRule> bars;
                                for (const auto& f : gp->fills) if (f.box && f.rgb != 0xFFFFFF && f.x1 - f.x0 > 1.f && f.y1 - f.y0 > 0.5f) bars.push_back({f.x0, f.y0, f.x1, f.y1});
                                plotted = !find_bar_charts(bars, {}, bp.width, bp.height, true).empty();
                                for (const auto& l : gp->lines) {
                                    if (plotted || l.p.size() < 6) continue;
                                    const auto [xa, xb] = std::minmax_element(l.p.begin(), l.p.end());
                                    plotted = xb->first - xa->first > 80.f;
                                }
                                std::map<std::tuple<uint32_t, int, int>, int> marks;  // a row of equal round marks: a dot plot
                                for (const auto& f : gp->fills) if (const float w = f.x1 - f.x0, h = f.y1 - f.y0; !f.box && f.rgb != 0xFFFFFF && w > 2.5f && w < 9.f && std::abs(w - h) < 0.3f) plotted = plotted || ++marks[{f.rgb, static_cast<int>(w * 4), static_cast<int>(h * 4)}] >= 15;
                            }
                            if (plotted) {
                                std::string path;
                                GrayImage img;
                                const std::string pdf = upload_path.string();
                                if (render_pdf_page(pdf, bp.page_idx + 1, page_dpi(pdf, bp.page_idx + 1, 300, 3600.f, 4400.f), (tdir / ("lb_" + std::to_string(bi))).string(), path, profiled.count(bp.page_idx) > 0) && load_gray_image(path, img, nullptr)) {
                                    add_labels(read_drawn_labels(letters, img, static_cast<float>(img.w) / bp.width, *rec, n_threads), twords, slanted);
                                }
                                if (!path.empty()) { std::error_code ec; fs::remove(path, ec); }
                            }
                            std::vector<ChartArea> outlines;
                            for (auto& q : gp->areas) outlines.push_back({q.rgb, q.curve, q.p});
                            drawn_charts = read_charts(fills, strokes, twords, bp.width, bp.height, slanted, outlines);
                            for (auto& c : picture_charts(upload_path.string(), *gp, [&] { return page_image(bp.page_idx, bi); }, (tdir / ("pc_" + std::to_string(bi))).string(), *rec, n_threads)) drawn_charts.push_back(std::move(c));
                        }
                        auto on_chart = [&](const BuiltTable& t) {
                            return std::any_of(drawn_charts.begin(), drawn_charts.end(), [&](const ReadChart& c) {
                                const float in = std::max(0.f, std::min(t.x1, c.x1) - std::max(t.x0, c.x0)) * std::max(0.f, std::min(t.y1, c.y1) - std::max(t.y0, c.y0));
                                return in > 0.4f * std::min((c.x1 - c.x0) * (c.y1 - c.y0), (t.x1 - t.x0) * (t.y1 - t.y0));
                            });
                        };
                        built = build_ruled_tables(twords, trules, bp.width, bp.height);
                        std::erase_if(built, on_chart);
                        auto occupied = built;
                        for (const auto& c : drawn_charts) { occupied.emplace_back(); auto& t = occupied.back(); t.x0 = c.x0, t.y0 = c.y0, t.x1 = c.x1, t.y1 = c.y1; }
                        for (auto& t : build_aligned_tables(twords, trules, bp.width, occupied)) if (!on_chart(t)) built.push_back(std::move(t));
                        // On a scan, a line between two text columns looks like a table grid.
                        if (whole) std::erase_if(built, [](const BuiltTable& t) { return prose_like(t.block.table_rows); });
                        std::erase_if(built, [&](const BuiltTable& t) { return !ruled_grid(t, twords, trules) && ((newspaper_columns(t.block.table_rows) && !(t.drawn && t.cuts.size() >= 4)) || sentence_cells(t.block.table_rows) || (!t.drawn && flowing_cells(t.block.table_rows))); });
                        // The labels of a bar chart line up like a table.
                        {
                            std::vector<PdfRule> wr;
                            for (const auto& w : twords) wr.push_back({w.x0, w.y0, w.x1, w.y1});
                            const auto charts = find_bar_charts(gp->boxes, wr, bp.width, bp.height);
                            std::erase_if(built, [&](const BuiltTable& t) {
                                if (ruled_grid(t, twords, trules)) return false;  // shaded cells
                                float in = 0.f;
                                for (const auto& q : charts) in += std::max(0.f, std::min(t.x1, q.x1) - std::max(t.x0, q.x0)) * std::max(0.f, std::min(t.y1, q.y1) - std::max(t.y0, q.y0));
                                return in > 0.5f * (t.x1 - t.x0) * (t.y1 - t.y0);
                            });
                        }
                        join_beside(built, twords, trules);
                        join_below(built, twords);
                        part_tables(built, twords, trules);
                        for (auto& t : built) model_grid(table_net.get(), t, twords, trules);
                        add_headings(built, twords, trules);
                        for (auto& t : built) {
                            for (auto& row : t.block.table_rows) for (auto& c : row) c = rtl_line(c);
                            for (auto& row : t.block.table_cells) for (auto& c : row) c.text = rtl_line(c.text);
                        }
                        auto inside = [&](const DocLine& l) {
                            const float cx = 0.5f * (l.x0 + l.x1), cy = 0.5f * (l.y0 + l.y1);
                            for (const auto& t : built) if (cx > t.x0 - 2 && cx < t.x1 + 2 && cy > t.y0 - 1 && cy < t.y1 + 1) return true;
                            return false;
                        };
                        std::erase_if(rest, inside);
                        std::erase_if(disp_math, inside);
                        for (auto& t : pic_tables) built.push_back(std::move(t));
                        // The words of the axes and legends go with the charts.
                        {
                            for (auto& c : drawn_charts) {
                                std::erase_if(built, [&](const BuiltTable& t) { return !t.block.chart && on_chart(t); });
                                std::vector<char> in_chart(twords.size(), 0);
                                for (int w : c.used) in_chart[static_cast<size_t>(w)] = 1;
                                std::erase_if(rest, [&](const DocLine& l) {
                                    size_t n = 0, k = 0;
                                    for (size_t w = 0; w < twords.size(); ++w) {
                                        const float cx = 0.5f * (twords[w].x0 + twords[w].x1), cy = 0.5f * (twords[w].y0 + twords[w].y1);
                                        if (cx > l.x0 - 1 && cx < l.x1 + 1 && cy > l.y0 - 1 && cy < l.y1 + 1) ++n, k += in_chart[w];
                                    }
                                    return n > 0 && k * 2 > n;
                                });
                                BuiltTable t;
                                t.x0 = c.x0, t.y0 = c.y0, t.x1 = c.x1, t.y1 = c.y1;
                                t.block.role = "table", t.block.chart = true;
                                t.block.table_rows = std::move(c.rows);
                                built.push_back(std::move(t));
                            }
                        }
                    }
                    auto split = extract_page_tables(rest, bp.page_idx);
                    if (gp)
                        for (size_t ti = 0; ti < split.tables.size();) {
                            auto& t = split.tables[ti];
                            BuiltTable b;
                            bool text = prose_like(t.table_rows), rebuilt = false;
                            if (!text && !t.lines.empty()) {
                                float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
                                for (const auto& l : t.lines) { x0 = std::min(x0, l.x0); y0 = std::min(y0, l.y0); x1 = std::max(x1, l.x1); y1 = std::max(y1, l.y1); }
                                rebuilt = build_table_region(twords, trules, x0, y0, x1, y1, b);
                                text = sentence_cells(rebuilt ? b.block.table_rows : t.table_rows) || (!(rebuilt && b.drawn) && flowing_cells(rebuilt ? b.block.table_rows : t.table_rows));
                                text = text || !rebuilt || table_evidence(b, twords, trules, false) < 1;  // the builders above passed it over, so it needs reasons
                            }
                            if (text) {
                                for (auto& l : t.lines) split.non_table.push_back(std::move(l));
                                split.tables.erase(split.tables.begin() + static_cast<long>(ti));
                                split.table_y0.erase(split.table_y0.begin() + static_cast<long>(ti));
                                continue;
                            }
                            if (rebuilt) model_grid(table_net.get(), b, twords, trules);
                            if (rebuilt) t.table_rows = std::move(b.block.table_rows), t.table_cells = std::move(b.block.table_cells), t.grid = b.block.grid;
                            ++ti;
                        }
                    for (auto& b : built) {
                        b.block.page_idx = bp.page_idx;
                        b.block.x0 = b.x0, b.block.y0 = b.y0, b.block.x1 = b.x1, b.block.y1 = b.y1;
                        split.tables.push_back(std::move(b.block));
                        split.table_y0.push_back(b.y0);
                    }
                    for (auto& l : disp_math) split.non_table.push_back(std::move(l));
                    total_tables += split.tables.size();
                    std::map<std::string, LineBox> bmap;
                    for (auto& b : bp.boxes) bmap[b.id] = std::move(b);

                    // Optional BiMathNet routing for born-digital display math lines (e.g. arXiv PDFs)
                    const bool scanned = gp && is_scanned_page(*gp);
                    if ((!has_glyphs || scanned) && math_rec && math_rec->loaded() && !split.non_table.empty()) {
                        std::vector<float> hs;
                        hs.reserve(split.non_table.size());
                        for (const auto& l : split.non_table) hs.push_back(std::max(1.f, l.y1 - l.y0));
                        std::sort(hs.begin(), hs.end());
                        const float med_h = hs[hs.size() / 2];
                        auto is_eq_tag = [](const std::string& t) -> bool {
                            size_t a = 0, b = t.size();
                            while (a < b && t[a] == ' ') ++a;
                            while (b > a && t[b - 1] == ' ') --b;
                            if (b - a < 3 || b - a > 12 || t[a] != '(' || t[b - 1] != ')') return false;
                            bool has_dig = false;
                            for (size_t k = a + 1; k + 1 < b; ++k) {
                                unsigned char c = static_cast<unsigned char>(t[k]);
                                if (c >= '0' && c <= '9') has_dig = true;
                                else if (!std::isalpha(c) && c != '.' && c != '-') return false;
                            }
                            return has_dig;
                        };
                        auto has_math_op = [](const std::string& t) -> bool {
                            if (t.find('\\') != std::string::npos || t.find("_{") != std::string::npos ||
                                t.find("^{") != std::string::npos) return true;
                            for (unsigned char c : t) {
                                if (c == '=' || c == '+' || c == '-' || c == '/' ||
                                    c == '<' || c == '>' || c >= 0x80) return true;
                            }
                            return false;
                        };
                        auto count_prose_words = [](const std::string& t) -> int {
                            int words = 0, run = 0;
                            for (unsigned char c : t) {
                                if (std::isalpha(c)) ++run;
                                else { if (run >= 4) ++words; run = 0; }
                            }
                            if (run >= 4) ++words;
                            return words;
                        };
                        std::vector<bool> is_m(split.non_table.size(), false);
                        int m_count = 0;
                        for (size_t li = 0; li < split.non_table.size(); ++li) {
                            const auto& l = split.non_table[li];
                            if ((l.role == "header" || l.role == "pagenum") && !has_math_op(l.text)) continue;
                            if (l.role == "heading" && !has_math_op(l.text)) continue;
                            if (is_eq_tag(l.text)) continue;
                            if (is_likely_math_line(l.text, static_cast<int>(l.x1 - l.x0),
                                                    static_cast<int>(l.y1 - l.y0), med_h)) {
                                is_m[li] = true;
                                ++m_count;
                            }
                        }

                        if (m_count > 0) {
                            // Group vertically/horizontally adjacent display math lines (stacked fractions, limits)
                            std::vector<bool> used(split.non_table.size(), false);
                            struct MathGroup { size_t anchor; float x0, y0, x1, y1; std::vector<size_t> members; };
                            std::vector<MathGroup> groups;
                            for (size_t li = 0; li < split.non_table.size(); ++li) {
                                if (!is_m[li] || used[li]) continue;
                                MathGroup g{li, split.non_table[li].x0, split.non_table[li].y0,
                                            split.non_table[li].x1, split.non_table[li].y1, {li}};
                                used[li] = true;
                                bool grew = true;
                                while (grew) {
                                    grew = false;
                                    for (size_t lj = 0; lj < split.non_table.size(); ++lj) {
                                        if (used[lj]) continue;
                                        const auto& o = split.non_table[lj];
                                        if (((o.role == "header" || o.role == "pagenum") && !has_math_op(o.text)) ||
                                            is_eq_tag(o.text)) continue;
                                        // Only absorb other math lines OR short non-prose fraction/limit fragments
                                        bool short_frag = (o.text.size() <= 18 && o.x1 - o.x0 < 0.45f * bp.width &&
                                                           count_prose_words(o.text) <= 1);
                                        if (!is_m[lj] && !short_frag) continue;
                                        const float vgap = std::max(0.f, std::max(g.y0 - o.y1, o.y0 - g.y1));
                                        const float hgap = std::max(0.f, std::max(g.x0 - o.x1, o.x0 - g.x1));
                                        const float new_h = std::max(g.y1, o.y1) - std::min(g.y0, o.y0);
                                        if (vgap <= 0.85f * med_h && hgap <= 2.2f * med_h && new_h <= 4.5f * med_h) {
                                            g.x0 = std::min(g.x0, o.x0); g.y0 = std::min(g.y0, o.y0);
                                            g.x1 = std::max(g.x1, o.x1); g.y1 = std::max(g.y1, o.y1);
                                            g.members.push_back(lj);
                                            used[lj] = true;
                                            grew = true;
                                        }
                                    }
                                }
                                groups.push_back(std::move(g));
                            }
                            std::string page_path;
                            std::string pref = (tdir / ("m_" + std::to_string(bp.page_idx))).string();
                            GrayImage pimg;
                            const int math_dpi = page_dpi(upload_path.string(), bp.page_idx + 1, 200);
                            const bool same = kept_page == bp.page_idx && math_dpi == size_dpi(bp.width, bp.height, 200);  // still there from an earlier step
                            if (same) pimg = kept;
                            if (same || (render_pdf_page(upload_path.string(), bp.page_idx + 1, math_dpi, pref, page_path, profiled.count(bp.page_idx) > 0) && load_gray_image(page_path, pimg, nullptr))) {
                                const float sx = static_cast<float>(pimg.w) / std::max(1.f, bp.width);
                                const float sy = static_cast<float>(pimg.h) / std::max(1.f, bp.height);
                                auto is_clean_math = [](const MathResult& mr, float min_conf) {
                                    if (mr.tokens < 2 || mr.tokens >= 135 || mr.avg_conf < min_conf || mr.latex.empty()) return false;
                                    size_t n_brace = 0, n_acc = 0;
                                    for (char ch_c : mr.latex) if (ch_c == '{' || ch_c == '}') ++n_brace;
                                    for (size_t k = 0; k + 3 < mr.latex.size(); ++k) {
                                        if (mr.latex.compare(k, 4, "\\bar") == 0 ||
                                            mr.latex.compare(k, 4, "\\hat") == 0 ||
                                            mr.latex.compare(k, 4, "\\dot") == 0) ++n_acc;
                                    }
                                    if (n_brace > 34 || n_acc >= 5) return false;
                                    if (mr.latex.find("{{{") != std::string::npos ||
                                        mr.latex.find("{}{}") != std::string::npos ||
                                        mr.latex.find("IIII") != std::string::npos) return false;
                                    return true;
                                };
                                const int mw = std::min<int>(std::max(1, job->threads), static_cast<int>(groups.size()));
                                const int m_inner_th = std::max(1, job->threads / std::max(1, mw));
                                auto run_group = [&](size_t gi) {
                                    const auto& g = groups[gi];
                                    // Split stacked multi-line equations cleanly row-by-row only when >=2 full relation
                                    // lines (=, \leq, \geq, \approx, etc.) are stacked vertically, so single tall
                                    // fractions like "s = (m - x_2) / t(x_1 - x_2)" stay intact.
                                    std::vector<LineBox> rows_to_rec;
                                    auto is_rel_line = [](const std::string& t) -> bool {
                                        return t.find('=') != std::string::npos || t.find("\\leq") != std::string::npos ||
                                               t.find("\\geq") != std::string::npos || t.find("\\approx") != std::string::npos ||
                                               t.find("\\equiv") != std::string::npos || t.find("\\sim") != std::string::npos;
                                    };
                                    int eq_members = 0;
                                    for (size_t lj : g.members) if (is_rel_line(split.non_table[lj].text)) ++eq_members;
                                    if (eq_members >= 2 && (g.y1 - g.y0) > 2.2f * med_h) {
                                        std::vector<size_t> m_ids = g.members;
                                        std::sort(m_ids.begin(), m_ids.end(), [&](size_t a, size_t b) {
                                            return split.non_table[a].y0 < split.non_table[b].y0;
                                        });
                                        auto push_rbox = [&](float bx0, float by0, float bx1, float by1) {
                                            LineBox rb;
                                            rb.x0 = bx0 * sx; rb.y0 = by0 * sy;
                                            rb.x1 = bx1 * sx; rb.y1 = by1 * sy;
                                            rows_to_rec.push_back(rb);
                                        };
                                        float cy0 = split.non_table[m_ids[0]].y0, cy1 = split.non_table[m_ids[0]].y1;
                                        float cx0 = split.non_table[m_ids[0]].x0, cx1 = split.non_table[m_ids[0]].x1;
                                        for (size_t k = 1; k < m_ids.size(); ++k) {
                                            const auto& ml = split.non_table[m_ids[k]];
                                            if (ml.y0 - cy1 > 0.35f * med_h) {
                                                push_rbox(cx0, cy0, cx1, cy1);
                                                cx0 = ml.x0; cy0 = ml.y0; cx1 = ml.x1; cy1 = ml.y1;
                                            } else {
                                                cx0 = std::min(cx0, ml.x0); cy0 = std::min(cy0, ml.y0);
                                                cx1 = std::max(cx1, ml.x1); cy1 = std::max(cy1, ml.y1);
                                            }
                                        }
                                        push_rbox(cx0, cy0, cx1, cy1);
                                    }
                                    LineBox pxb;
                                    pxb.x0 = g.x0 * sx; pxb.y0 = g.y0 * sy;
                                    pxb.x1 = g.x1 * sx; pxb.y1 = g.y1 * sy;
                                    if ((pxb.x1 - pxb.x0) < 40.f) return;
                                    if (rows_to_rec.size() <= 1) {
                                        GrayImage crop = crop_line(pimg, pxb, 8);
                                        MathResult mr = math_rec->recognize(crop.px.data(), crop.w, crop.h, 140, m_inner_th);
                                        if (is_clean_math(mr, 0.55f)) {
                                            split.non_table[g.anchor].text = "$$" + mr.latex + "$$";
                                            for (size_t lj : g.members) {
                                                if (lj != g.anchor) split.non_table[lj].text.clear();
                                            }
                                        }
                                    } else {
                                        std::string combined;
                                        for (const auto& rbox : rows_to_rec) {
                                            if ((rbox.x1 - rbox.x0) < 40.f) continue;
                                            GrayImage crop = crop_line(pimg, rbox, 8);
                                            MathResult mr = math_rec->recognize(crop.px.data(), crop.w, crop.h, 140, m_inner_th);
                                            if (is_clean_math(mr, 0.55f)) {
                                                if (!combined.empty()) combined += "\n\n";
                                                combined += "$$" + mr.latex + "$$";
                                            }
                                        }
                                        if (!combined.empty()) {
                                            split.non_table[g.anchor].text = std::move(combined);
                                            for (size_t lj : g.members) {
                                                if (lj != g.anchor) split.non_table[lj].text.clear();
                                            }
                                        }
                                    }
                                };
                                parallel_for(static_cast<int>(groups.size()), mw, [&](int gi) { run_group(static_cast<size_t>(gi)); });
                            }
                            if (!page_path.empty()) { std::error_code ec; fs::remove(page_path, ec); }
                        }
                    }

                    if (scanned) for (auto& l : split.non_table) l.text = wrap_inline_equations(l.text);
                    if (gp && !scanned) {
                        std::vector<StyleWord> sw;
                        for (const auto& w : bp.words) sw.push_back({w.x0, w.y0, w.x1, w.y1, w.text, 0, 0.f});
                        sw = style_words(*gp, std::move(sw));
                        for (auto& l : split.non_table) style_line(l, sw);
                    }
                    if (scanned) for (auto& l : split.non_table) l.confidence = -1.f;  // the text layer of a scan: read by another program, how surely is not known
                    const auto merged = attach_list_markers(split.non_table);
                    std::vector<LineBox> p_boxes;
                    std::vector<DocLine> p_lines;
                    for (size_t li = 0; li < split.non_table.size(); ++li) {
                        auto& l = split.non_table[li];
                        if (merged[li] >= 0) continue;
                        if (auto it = bmap.find(l.id); it != bmap.end()) p_boxes.push_back(std::move(it->second));
                        p_lines.push_back(std::move(l));
                    }
                    std::vector<LineBox> n_boxes;
                    std::vector<DocLine> n_lines;
                    if (scanned && (gp->hidden > 100 || gp->shapes.size() + gp->rules.size() < 5)) take_margin_notes(p_boxes, p_lines, bp.width, n_boxes, n_lines);
                    auto plinks = flow_link_order(p_boxes);
                    Document pdoc = assemble_document(p_lines, plinks, 1);
                    interleave_page_tables(pdoc.blocks, split.tables, split.table_y0, bp.width);
                    if (!n_lines.empty()) {
                        Document notes = assemble_document(n_lines, flow_link_order(n_boxes), 1);
                        for (auto& blk : notes.blocks) pdoc.blocks.push_back(std::move(blk));
                    }
                    if (gp && !scanned) {
                        if (auto m = margin_notice(*gp); !m.text.empty() && gp->rotated.size() * 3 < gp->glyphs.size()) {
                            DocLine l;
                            l.id = "p" + std::to_string(bi) + "_margin", l.page_idx = bp.page_idx, l.text = m.text, l.confidence = 1.f;
                            l.x0 = m.x0, l.y0 = m.y0, l.x1 = m.x1, l.y1 = m.y1;
                            DocBlock b;
                            b.page_idx = bp.page_idx, b.x0 = m.x0, b.y0 = m.y0, b.x1 = m.x1, b.y1 = m.y1;
                            b.lines.push_back(std::move(l));
                            pdoc.blocks.push_back(std::move(b));
                        }
                    }
                    // A picture behind the whole page is a scan only if the page has no visible text of its own.
                    if (gp && job->format == "json" && (!is_scanned_page(*gp) || (gp->hidden < 20 && gp->glyphs.size() > 100))) {
                        std::vector<PdfRule> wr;
                        for (const auto& w : bp.words) wr.push_back({w.x0, w.y0, w.x1, w.y1});
                        add_figures(pdoc, find_figures(*gp, wr), bp.page_idx, bp.width);
                    }
                    else if (gp && job->format == "json" && is_scanned_page(*gp)) {
                        std::string path;
                        GrayImage img;
                        const std::string pdf = upload_path.string();
                        if (render_pdf_page(pdf, bp.page_idx + 1, 110, (tdir / ("fg_" + std::to_string(bi))).string(), path, profiled.count(bp.page_idx) > 0) && load_gray_image(path, img, nullptr)) {
                            const float sx = static_cast<float>(img.w) / bp.width, sy = static_cast<float>(img.h) / bp.height;
                            std::vector<PictureBox> text, grids;
                            for (const auto& w : bp.words) if (w.text.size() >= 3) text.push_back({w.x0 * sx, w.y0 * sy, w.x1 * sx, w.y1 * sy});
                            for (const auto& b : pdoc.blocks) if (b.role == "table") grids.push_back({b.x0 * sx, b.y0 * sy, b.x1 * sx, b.y1 * sy});
                            auto found = pictures_on(img, text, grids);
                            for (auto& r : found) r = {r.x0 / sx, r.y0 / sy, r.x1 / sx, r.y1 / sy};
                            add_figures(pdoc, found, bp.page_idx, bp.width);
                        }
                        if (!path.empty()) { std::error_code ec; fs::remove(path, ec); }
                    }
                    if (job->keep_furniture) add_page_furniture(pdoc, p_lines);
                    if (gp && job->format == "json") for (auto& b : pdoc.blocks) if (b.role != "table") for (auto& l : b.lines) fit_to_ink(l, *gp);
                    doc.page_sizes.emplace_back(bp.width, bp.height);
                    for (auto& blk : pdoc.blocks) doc.blocks.push_back(std::move(blk));
                }
                for (auto& b : doc.blocks) if (b.role == "table" && !b.chart) tidy_table(b);
                if (job->format != "json") hide_illegible(doc);
                std::string parsed = (job->format == "latex" || job->format == "tex") ? emit_latex(doc)
                                   : (job->format == "json") ? emit_json(doc) : emit_markdown(doc);
                job->total_pages = doc.num_pages;
                job->pages_done = doc.num_pages;
                job->lines_done = total_lines;
                std::lock_guard<std::mutex> lk(job->mu);
                job->model_name = "pdf-bbox + flow_link_order";
                job->model_kb = 0.0;
                job->blocks = static_cast<int>(doc.blocks.size());
                job->download_name = stem + ext;
                job->output = std::move(parsed);
                job->total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->t_start).count();
                job->status = "done";
                std::fprintf(stderr, "[binnocr-server] %s -> %d pages, %d lines, %zu tables, %.1f ms (pdf-bbox)\n",
                             job->filename.c_str(), doc.num_pages, total_lines, total_tables, job->total_ms);
                return;
            }
        }

        // 2. Determine page count
        int num_pages = 1;
        if (is_pdf) {
            num_pages = page_sizes.empty() ? get_pdf_page_count(upload_path.string()) : static_cast<int>(page_sizes.size());
            if (num_pages <= 0) { fail("could not read PDF page count (is this a valid PDF?)"); return; }
            if (max_pages > 0 && num_pages > max_pages) num_pages = max_pages;
        }
        job->total_pages = num_pages;

        page_outs.resize(static_cast<size_t>(num_pages));

        // 3. Adaptive two-level parallelism:
        //    - Multi-page books (num_pages >= 2): run up to `n_threads` concurrent page workers.
        //      Each worker renders 1 page -> OCRs it -> deletes its temp PNG immediately (bounded RAM!).
        //    - Small docs (num_pages < n_threads): split remaining cores across lines within each page.
        const int page_workers = std::min(n_threads, num_pages);
        const int line_workers_per_page = std::max(1, n_threads / page_workers);
        std::atomic<int> next_page{0};

        auto page_worker = [&]() {
            while (true) {
                const int pi = next_page.fetch_add(1, std::memory_order_relaxed);
                if (pi >= num_pages) break;
                std::string img_path;
                bool temp_image = false;
                if (is_pdf) {
                    std::string prefix = (tdir / ("pg_" + std::to_string(pi))).string();
                    int at_dpi = static_cast<size_t>(pi) < page_sizes.size() ? size_dpi(page_sizes[static_cast<size_t>(pi)].first, page_sizes[static_cast<size_t>(pi)].second, dpi) : page_dpi(upload_path.string(), pi + 1, dpi);
                    if (at_dpi > dpi)  // a small page
                        if (const int ppi = single_picture_ppi(upload_path.string(), pi + 1); ppi >= 40 && ppi * 9 < at_dpi * 5) at_dpi = ppi;
                    if (!render_pdf_page(upload_path.string(), pi + 1, at_dpi, prefix, img_path, profiled.count(pi) > 0)) {
                        page_outs[pi].err = "failed to render page " + std::to_string(pi + 1);
                        continue;
                    }
                    temp_image = true;
                } else {
                    img_path = upload_path.string();
                }
                GrayImage img;
                std::string derr;
                if (!load_gray_image(img_path, img, &derr)) {
                    page_outs[pi].err = "image decode failed on page " + std::to_string(pi + 1) + ": " + derr;
                } else {
                    const bool photo = straighten_sheet(img, line_workers_per_page);
                    page_outs[pi].leaning = !photo && !is_pdf;
                    turn_dark_areas(img, *rec, line_workers_per_page);
                    if (photo || !is_pdf) even_light(img, line_workers_per_page);
                    if (!photo && !is_pdf) page_outs[pi].letter = set_on_page(img).letter;
                    if (page_outs[pi].letter > 0.f) page_outs[pi].leaning = false;
                    const bool small_print = enlarge_small_print(img, &page_outs[pi].letter);
                    process_page_image(pi, img, line_workers_per_page, small_print);
                }
                // Free disk immediately so 1000-page books never fill /tmp
                if (temp_image) {
                    std::error_code ec;
                    fs::remove(img_path, ec);
                }
            }
        };

        if (page_workers <= 1) {
            page_worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(page_workers);
            for (int t = 0; t < page_workers; ++t) pool.emplace_back(page_worker);
            for (auto& th : pool) th.join();
        }

        // 4. Multi-page running header/footer deduplication + per-page table interleaving
        tag_multipage_furniture(page_outs);
        Document doc;
        doc.num_pages = num_pages;
        for (int pi = 0; pi < num_pages; ++pi) {
            if (!page_outs[pi].err.empty()) { fail(page_outs[pi].err); return; }
            append_image_page(pi, doc);
        }
        for (auto& b : doc.blocks) if (b.role == "table" && !b.chart) tidy_table(b);
        if (job->format != "json") hide_illegible(doc);
        std::string parsed = (job->format == "latex" || job->format == "tex") ? emit_latex(doc)
                           : (job->format == "json") ? emit_json(doc) : emit_markdown(doc);

        double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job->t_start).count();
        {
            std::lock_guard<std::mutex> lk(job->mu);
            job->blocks = static_cast<int>(doc.blocks.size());
            job->download_name = stem + ext;
            job->output = std::move(parsed);
            job->total_ms = total_ms;
            job->status = "done";
        }
        std::fprintf(stderr, "[binnocr-server] %s -> %d pages, %zu lines, %zu tables, %.1f ms (%.0f ms/pg, %d threads, %s)\n",
                     job->filename.c_str(), num_pages, total_lines_cnt, total_tables_cnt, total_ms,
                     total_ms / std::max(1, num_pages), n_threads, job->model_name.c_str());
    } catch (const std::exception& e) {
        fail(e.what());
    }
}

std::string job_to_json(const ParseJob& job, bool include_output) {
    std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(job.mu));
    double elapsed = (job.status == "running")
        ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job.t_start).count()
        : job.total_ms;
    std::ostringstream os;
    os << "{"
       << "\"job_id\":\"" << json_escape(job.id) << "\","
       << "\"status\":\"" << json_escape(job.status) << "\","
       << "\"model\":\"" << json_escape(job.model_name) << "\","
       << "\"model_kb\":" << job.model_kb << ","
       << "\"threads\":" << job.threads << ","
       << "\"total_pages\":" << job.total_pages.load() << ","
       << "\"pages_done\":" << job.pages_done.load() << ","
       << "\"pages\":" << job.total_pages.load() << ","
       << "\"lines\":" << job.lines_done.load() << ","
       << "\"blocks\":" << job.blocks << ","
       << "\"total_ms\":" << elapsed;
    if (!job.error.empty()) os << ",\"error\":\"" << json_escape(job.error) << "\"";
    if (job.status == "done" && include_output) {
        os << ",\"download_name\":\"" << json_escape(job.download_name) << "\""
           << ",\"output\":\"" << json_escape(job.output) << "\"";
    }
    os << "}";
    return os.str();
}

// Pages can need hundreds of megabytes for a moment: give them back, or a long-running server keeps them.
void run_job_and_trim(std::shared_ptr<ParseJob> job, fs::path tdir, fs::path upload_path, bool is_pdf, int max_pages, int dpi, std::string pdf_mode,
                      std::shared_ptr<Recognizer> rec, std::shared_ptr<MathRecognizer> math_rec, std::shared_ptr<PageNet> page_net,
                      std::shared_ptr<TableNet> table_net) {
    run_parse_job(std::move(job), std::move(tdir), std::move(upload_path), is_pdf, max_pages, dpi, std::move(pdf_mode), std::move(rec), std::move(math_rec), std::move(page_net), std::move(table_net));
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

void handle_client(int fd, ServerState* st) {
    struct timeval tv{300, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(8192);
    char buf[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos && raw.size() < 65536) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) { ::close(fd); return; }
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) {
        send_http(fd, 400, "Bad Request", "text/plain", "malformed headers");
        ::close(fd);
        return;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    std::string initial_body = raw.substr(hdr_end + 4);
    std::istringstream ls(hdrs);
    std::string method, target, ver;
    ls >> method >> target >> ver;

    size_t content_len = 0;
    for (std::string line; std::getline(ls, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string low = line;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low.rfind("content-length:", 0) == 0) content_len = std::strtoull(low.c_str() + 15, nullptr, 10);
    }

    std::string path = target, qs;
    if (auto q = target.find('?'); q != std::string::npos) {
        path = target.substr(0, q);
        qs = target.substr(q + 1);
    }

    if (method == "GET" && (path == "/" || path == "/index.html")) {
        std::string html = read_file_str((fs::path(st->web_dir) / "index.html").string());
        if (html.empty()) send_http(fd, 404, "Not Found", "text/plain", "web/index.html not found");
        else send_http(fd, 200, "OK", "text/html; charset=utf-8", html);
        ::close(fd);
        return;
    }

    if (method == "GET" && path == "/api/info") {
        std::string err;
        auto rec = st->get_model(st->default_model, err);
        auto models = st->list_models();
        std::ostringstream os;
        os << "{\"default_model\":\"" << json_escape(st->default_model) << "\","
           << "\"model_kb\":" << (rec ? rec->model_bytes() / 1024.0 : 0.0) << ","
           << "\"threads\":" << st->threads << ","
           << "\"langs\":[";
        if (rec) {
            const auto& lgs = rec->langs();
            for (size_t i = 0; i < lgs.size(); ++i) os << (i ? "," : "") << "\"" << json_escape(lgs[i]) << "\"";
        }
        os << "],\"models\":[";
        for (size_t i = 0; i < models.size(); ++i) {
            os << (i ? "," : "") << "{\"name\":\"" << json_escape(models[i].first)
               << "\",\"kb\":" << models[i].second << "}";
        }
        os << "]}";
        send_http(fd, 200, "OK", "application/json", os.str());
        ::close(fd);
        return;
    }

    // Poll async job status & result: GET /api/jobs/<id>
    if (method == "GET" && path.rfind("/api/jobs/", 0) == 0) {
        std::string jid = path.substr(10);
        std::shared_ptr<ParseJob> job;
        {
            std::lock_guard<std::mutex> lk(st->job_mu);
            auto it = st->jobs.find(jid);
            if (it != st->jobs.end()) job = it->second;
        }
        if (!job) {
            send_http(fd, 404, "Not Found", "application/json", "{\"error\":\"job not found\"}");
        } else {
            send_http(fd, 200, "OK", "application/json; charset=utf-8", job_to_json(*job, true));
        }
        ::close(fd);
        return;
    }

    // Upload & parse: POST /api/jobs (async with live progress) or POST /api/parse (sync)
    if (method == "POST" && (path == "/api/jobs" || path == "/api/parse")) {
        const bool is_async = (path == "/api/jobs");
        auto q = parse_query(qs);
        const std::string filename = q.count("filename") ? q["filename"] : "document.pdf";
        const std::string format = q.count("format") ? q["format"] : "md";
        const int max_pages = q.count("max_pages") ? std::atoi(q["max_pages"].c_str()) : 0;
        const int dpi = q.count("dpi") ? std::atoi(q["dpi"].c_str()) : 200;
        const std::string pdf_mode = q.count("pdf_mode") ? q["pdf_mode"] : "auto";
        const std::string model_name = (q.count("model") && !q["model"].empty()) ? q["model"] : st->default_model;

        std::string err;
        auto rec = st->get_model(model_name, err);
        if (!rec) {
            send_http(fd, 500, "Internal Server Error", "application/json",
                      "{\"error\":\"failed to load model: " + json_escape(err) + "\"}");
            ::close(fd);
            return;
        }

        char tmpl[] = "/tmp/binnocr_srv_XXXXXX";
        char* tdir_c = ::mkdtemp(tmpl);
        if (!tdir_c) {
            send_http(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"mkdtemp failed\"}");
            ::close(fd);
            return;
        }
        fs::path tdir(tdir_c);
        fs::path upload_path = tdir / "upload.bin";

        size_t total_received = 0;
        char magic4[4] = {0, 0, 0, 0};
        {
            std::ofstream uf(upload_path, std::ios::binary);
            if (!initial_body.empty()) {
                const size_t take = content_len ? std::min(initial_body.size(), content_len) : initial_body.size();
                uf.write(initial_body.data(), static_cast<std::streamsize>(take));
                std::memcpy(magic4, initial_body.data(), std::min<size_t>(4, take));
                total_received += take;
            }
            while (total_received < content_len) {
                const size_t want = std::min(sizeof(buf), content_len - total_received);
                ssize_t n = ::recv(fd, buf, want, 0);
                if (n <= 0) break;
                if (total_received < 4) {
                    const size_t cp = std::min<size_t>(4 - total_received, static_cast<size_t>(n));
                    std::memcpy(magic4 + total_received, buf, cp);
                }
                uf.write(buf, n);
                total_received += static_cast<size_t>(n);
            }
        }
        if (total_received == 0) {
            std::error_code ec; fs::remove_all(tdir, ec);
            send_http(fd, 400, "Bad Request", "application/json", "{\"error\":\"empty upload\"}");
            ::close(fd);
            return;
        }

        const bool is_pdf = (std::memcmp(magic4, "%PDF", 4) == 0) ||
                            (filename.size() >= 4 && (filename.substr(filename.size() - 4) == ".pdf" ||
                                                      filename.substr(filename.size() - 4) == ".PDF"));

        auto job = std::make_shared<ParseJob>();
        job->id = "j" + std::to_string(st->job_seq.fetch_add(1));
        job->filename = filename;
        job->format = format;
        job->model_name = model_name;
        job->model_kb = rec->model_bytes() / 1024.0;
        job->threads = st->threads;
        job->keep_furniture = q.count("headers") && q["headers"] == "keep";
        job->t_start = std::chrono::steady_clock::now();

        if (is_async) {
            {
                std::lock_guard<std::mutex> lk(st->job_mu);
                // Keep last 16 completed jobs to prevent unbounded memory growth
                if (st->jobs.size() > 16)  // the oldest: ids are "j1", "j2", ... "j10"
                    st->jobs.erase(std::min_element(st->jobs.begin(), st->jobs.end(), [](const auto& a, const auto& b) {
                        return a.first.size() != b.first.size() ? a.first.size() < b.first.size() : a.first < b.first; }));
                st->jobs[job->id] = job;
            }
            std::thread(run_job_and_trim, job, tdir, upload_path, is_pdf, max_pages, dpi, pdf_mode, rec, st->math_rec, st->page_net, st->table_net).detach();
            send_http(fd, 202, "Accepted", "application/json", job_to_json(*job, false));
        } else {
            run_job_and_trim(job, tdir, upload_path, is_pdf, max_pages, dpi, pdf_mode, rec, st->math_rec, st->page_net, st->table_net);
            int code = (job->status == "done") ? 200 : 400;
            send_http(fd, code, code == 200 ? "OK" : "Bad Request", "application/json; charset=utf-8",
                      job_to_json(*job, true));
        }
        ::close(fd);
        return;
    }

    send_http(fd, 404, "Not Found", "text/plain", "not found");
    ::close(fd);
}

}  // namespace

int main(int argc, char** argv) {
    ::setenv("OPJ_NUM_THREADS", "4", 0);  // for pdftoppm: OpenJPEG decodes the pictures of archive scans on several cores
    ::setenv("OPJ_NUM_THREADS", "4", 0);  // for pdftoppm: JPEG 2000 pages are half of the time of a scan
#if defined(__GLIBC__)
    // Keep freed memory for the next page: fetching the large feature maps from the system anew costs more than some layers.
    mallopt(M_MMAP_THRESHOLD, 1 << 28);
    mallopt(M_TRIM_THRESHOLD, 1 << 28);
#endif
#ifdef __GLIBC__
    mallopt(M_ARENA_MAX, 4);  // one heap per connection thread would keep the memory of large pages
#endif
    int port = 8080;
    ServerState st;
    st.models_dir = "models";
    st.web_dir = "web";
    // Use all available CPU cores by default for maximum parallel book throughput
    st.threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "-p" || a == "--port") && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--models-dir" && i + 1 < argc) st.models_dir = argv[++i];
        else if (a == "--web-dir" && i + 1 < argc) st.web_dir = argv[++i];
        else if ((a == "-j" || a == "--threads") && i + 1 < argc) st.threads = std::max(1, std::atoi(argv[++i]));
    }

    st.default_model = pick_best_model(st.models_dir);
    if (st.default_model.empty()) {
        std::cerr << "binnocr-server: no .binn models found in " << st.models_dir << "\n";
        return 2;
    }
    std::string err;
    auto rec = st.get_model(st.default_model, err);
    if (!rec) {
        std::cerr << "binnocr-server: failed to load default model " << st.default_model << ": " << err << "\n";
        return 2;
    }

    const fs::path math_path = fs::path(st.models_dir) / "math_1bit.binn";
    if (fs::exists(math_path)) {
        try {
            auto mrec = std::make_shared<MathRecognizer>();
            mrec->load(math_path.string());
            st.math_rec = std::move(mrec);
            std::printf("Math model loaded: math_1bit.binn (%.1f KB, vocab=%d)\n",
                        fs::file_size(math_path) / 1024.0, st.math_rec->vocab_size());
        } catch (const std::exception& e) {
            std::cerr << "binnocr-server: warning: failed to load math_1bit.binn: " << e.what() << "\n";
        }
    }

    const fs::path pnet_path = fs::path(st.models_dir) / "pagenet_multi_1bit.binn";
    if (fs::exists(pnet_path)) {
        auto pn = std::make_shared<PageNet>();
        std::string perr;
        if (pn->load(pnet_path.string(), &perr)) {
            st.page_net = std::move(pn);
            std::printf("PageNet-Multi loaded: pagenet_multi_1bit.binn (%.1f KB, %d heads)\n",
                        st.page_net->model_bytes() / 1024.0, st.page_net->num_channels());
        } else {
            std::cerr << "binnocr-server: warning: failed to load pagenet_multi_1bit.binn: " << perr << "\n";
        }
    }

    auto tnet = std::make_shared<TableNet>();
    if (tnet->load((fs::path(st.models_dir) / "table_1bit.bin").string())) {
        st.table_net = std::move(tnet);
        std::printf("Table model loaded: table_1bit.bin\n");
    }

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { std::perror("socket"); return 2; }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        ::close(srv);
        return 2;
    }
    if (::listen(srv, 16) < 0) {
        std::perror("listen");
        ::close(srv);
        return 2;
    }

    std::printf("BiNN-OCR C++20 Parallel Book Parser running at http://127.0.0.1:%d\n", port);
    std::printf("Default best model: %s (%.1f KB, %zu languages, %d CPU threads)\n",
                st.default_model.c_str(), rec->model_bytes() / 1024.0, rec->langs().size(), st.threads);
    std::fflush(stdout);

    while (true) {
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread(handle_client, cfd, &st).detach();
    }
    return 0;
}
