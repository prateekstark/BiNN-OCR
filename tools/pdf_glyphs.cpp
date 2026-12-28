// binnocr-pdfglyphs: dumps every glyph and rule line of a PDF text layer as plain text.
// A separate process on purpose: it links libpoppler (GPL), the MIT core only reads its output,
// exactly as it already does with pdftotext.
//
// Usage: binnocr-pdfglyphs FILE.pdf [MAX_PAGES]
// Output, tab separated, coordinates in points with y growing downwards:
//   P <page> <width> <height>
//   F <id> <font name>
//   C <x origin> <baseline y> <advance> <size> <font id> <dirx> <diry> <flags> <glyph name|-> <unicode hex,hex|->
//       flags: 1 = invisible text (OCR layer). Letters of composite fonts are followed by their character code: several
//       codes that all mean a space are letters with a wrong character table.
//   R <x0> <y0> <x1> <y1>      horizontal or vertical rule (thin filled box or stroked segment)
//   I <x0> <y0> <x1> <y1> [p]  raster image; p: a large photograph
//   V <x0> <y0> <x1> <y1> <k>  visible part of a drawn shape; k = c with curves, d with slanted lines, b filled box
//   B <x0> <y0> <x1> <y1> <rrggbb> <k>  the same with its colour, for filled shapes of any size: bars and legends of charts
//   L <rrggbb> <width> <x,y;x,y;...>  stroked line; curves are sampled
//   O <rrggbb> <k> <x,y;x,y;...>  outline of a filled shape that is no box: areas and the slices of pies; k = c with curves
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <poppler/GfxFont.h>
#include <poppler/GfxState.h>
#include <poppler/GlobalParams.h>
#include <poppler/OutputDev.h>
#include <poppler/PDFDoc.h>
#include <poppler/PDFDocFactory.h>

class GlyphDev : public OutputDev {
public:
    static void new_page() { outlines_ = 0; }
    bool upsideDown() override { return true; }
    bool useDrawChar() override { return true; }
    bool interpretType3Chars() override { return false; }
    bool needNonText() override { return true; }

    void drawChar(GfxState* st, double x, double y, double dx, double dy, double ox, double oy,
                  CharCode code, int, const Unicode* u, int ulen) override {
        const std::shared_ptr<GfxFont>& font = st->getFont();
        if (!font) return;
        double px, py, ax, ay;
        st->transform(x - ox, y - oy, &px, &py);
        st->transformDelta(dx, dy, &ax, &ay);
        const double adv = std::hypot(ax, ay);
        double dirx = 1, diry = 0;
        if (adv > 1e-6) { dirx = ax / adv; diry = ay / adv; }
        const char* nm = nullptr;
        if (!font->isCIDFont()) nm = static_cast<const Gfx8BitFont*>(font.get())->getCharName(code);
        std::string name = nm && *nm ? nm : "-";
        for (char& c : name) if (static_cast<unsigned char>(c) <= ' ') c = '_';
        std::printf("C\t%.2f\t%.2f\t%.2f\t%.2f\t%d\t%.2f\t%.2f\t%d\t%s\t", px, py, adv,
                    st->getTransformedFontSize(), font_id(*font), dirx, diry,
                    (st->getRender() & 3) == 3 ? 1 : 0, name.c_str());
        if (ulen <= 0) std::printf("-");
        for (int i = 0; i < ulen; ++i) std::printf("%s%x", i ? "," : "", static_cast<unsigned>(u[i]));
        if (ulen == 1 && font->isCIDFont()) std::printf("\t%x", static_cast<unsigned>(code));
        std::printf("\n");
    }

    void stroke(GfxState* st) override { path(st, true); }
    void fill(GfxState* st) override { path(st, false); }
    void eoFill(GfxState* st) override { path(st, false); }

    void drawImage(GfxState* st, Object*, Stream* str, int w, int h, GfxImageColorMap* map, bool, const int*, bool) override {
        // Large pictures with a colour profile: Poppler renders them in gray through the profile, pixel by pixel, which takes ten times as long.
        if (map && map->getColorSpace() && map->getColorSpace()->getMode() == csICCBased && map->getNumPixelComps() == 3 && static_cast<double>(w) * h > 3e6) std::printf("Q\n");
        // Large colour pictures with lossy compression are photographs, unless they compress as well as a drawing does.
        double bytes = 0;
        if (Dict* d = str ? str->getDict() : nullptr) {
            const Object kept = d->lookup("BinnLossy"), length = d->lookup("Length");
            if (kept.isInt()) bytes = kept.getInt();
            else if (length.isInt() && (str->getKind() == strDCT || str->getKind() == strJPX)) bytes = length.getInt();
        }
        const double area = static_cast<double>(w) * h;
        image(st, map && map->getNumPixelComps() >= 3 && area > 1.0e6 && bytes > 0.2 * area);
    }
    void drawImageMask(GfxState* st, Object*, Stream*, int, int, bool, bool, bool) override { image(st); }

private:
    std::map<std::string, int> fonts_;

    int font_id(const GfxFont& f) {
        std::string n = f.getName() ? *f.getName() : std::string("-");
        for (char& c : n) if (static_cast<unsigned char>(c) <= ' ') c = '_';
        const std::string key = n + "#" + std::to_string(f.getID()->num);
        auto it = fonts_.find(key);
        if (it != fonts_.end()) return it->second;
        const int id = static_cast<int>(fonts_.size());
        fonts_[key] = id;
        std::printf("F\t%d\t%s\n", id, n.c_str());
        return id;
    }

    static void rule(double x0, double y0, double x1, double y1) {
        if (x0 > x1) std::swap(x0, x1);
        if (y0 > y1) std::swap(y0, y1);
        const double w = x1 - x0, h = y1 - y0;
        if ((h <= 2.5 && w >= 2.0 && w > 2 * h) || (w <= 2.5 && h >= 2.0 && h > 2 * w))
            std::printf("R\t%.2f\t%.2f\t%.2f\t%.2f\n", x0, y0, x1, y1);
    }

    static void path(GfxState* st, bool stroked) {
        const GfxPath* p = st->getPath();
        if (!p) return;
        const double lw = stroked ? std::max(0.1, st->getTransformedLineWidth()) : 0.0;
        for (int i = 0; i < p->getNumSubpaths(); ++i) {
            const GfxSubpath* s = p->getSubpath(i);
            const int n = s->getNumPoints();
            if (n < 2) continue;
            shape(st, *s, stroked);
            if (stroked && n <= 6000) line(st, *s, lw);
            if (n > 64) continue;
            double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, px = 0, py = 0;
            bool curve = false;
            for (int k = 0; k < n; ++k) {
                double x, y;
                st->transform(s->getX(k), s->getY(k), &x, &y);
                curve = curve || s->getCurve(k);
                if (stroked && k > 0 && !s->getCurve(k)) {
                    if (std::abs(y - py) < 0.3) rule(std::min(x, px), y - lw / 2, std::max(x, px), y + lw / 2);
                    else if (std::abs(x - px) < 0.3) rule(x - lw / 2, std::min(y, py), x + lw / 2, std::max(y, py));
                }
                px = x; py = y;
                x0 = std::min(x0, x); x1 = std::max(x1, x);
                y0 = std::min(y0, y); y1 = std::max(y1, y);
            }
            if (!stroked && !curve) rule(x0, y0, x1, y1);
        }
    }

    static void shape(GfxState* st, const GfxSubpath& s, bool stroked) {
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9, px = 0, py = 0;
        bool curve = false, slant = false;
        for (int k = 0; k < s.getNumPoints(); ++k) {
            double x, y;
            st->transform(s.getX(k), s.getY(k), &x, &y);
            curve = curve || s.getCurve(k);
            slant = slant || (k > 0 && std::abs(x - px) > 1.0 && std::abs(y - py) > 1.0);
            px = x; py = y;
            x0 = std::min(x0, x); x1 = std::max(x1, x);
            y0 = std::min(y0, y); y1 = std::max(y1, y);
        }
        if (!curve && !slant && stroked) return;  // frames and rules are reported by rule()
        clip(st, x0, y0, x1, y1);
        if (!stroked && x1 - x0 > 0.3 && y1 - y0 > 0.05) {
            GfxRGB c;
            st->getFillRGB(&c);
            std::printf("B\t%.2f\t%.2f\t%.2f\t%.2f\t%02x%02x%02x\t%c\n", x0, y0, x1, y1, colToByte(c.r), colToByte(c.g), colToByte(c.b), curve ? 'c' : slant ? 'd' : 'b');
            if ((curve || slant) && std::max(x1 - x0, y1 - y0) > 14.0 && std::min(x1 - x0, y1 - y0) > 0.8) outline(st, s, curve);
        }
        if (x1 - x0 < 1.0 || y1 - y0 < 1.0 || (!curve && !slant && (x1 - x0 < 3.0 || y1 - y0 < 3.0))) return;
        std::printf("V\t%.2f\t%.2f\t%.2f\t%.2f\t%c\n", x0, y0, x1, y1, curve ? 'c' : slant ? 'd' : 'b');
    }

    // The points of a path; curves are sampled.
    static std::vector<std::pair<double, double>> sampled(GfxState* st, const GfxSubpath& s) {
        std::vector<std::pair<double, double>> p;
        double px = 0, py = 0;
        for (int k = 0; k < s.getNumPoints(); ++k) {
            double x, y;
            st->transform(s.getX(k), s.getY(k), &x, &y);
            if (s.getCurve(k) && k + 2 < s.getNumPoints()) {  // two control points and the end point
                double x2, y2, x3, y3;
                st->transform(s.getX(k + 1), s.getY(k + 1), &x2, &y2);
                st->transform(s.getX(k + 2), s.getY(k + 2), &x3, &y3);
                for (int q = 1; q <= 4; ++q) {
                    const double u = q / 4.0, v = 1 - u;
                    p.emplace_back(v * v * v * px + 3 * v * v * u * x + 3 * v * u * u * x2 + u * u * u * x3, v * v * v * py + 3 * v * v * u * y + 3 * v * u * u * y2 + u * u * u * y3);
                }
                k += 2;
                px = x3; py = y3;
                continue;
            }
            p.emplace_back(x, y);
            px = x; py = y;
        }
        return p;
    }

    static void outline(GfxState* st, const GfxSubpath& s, bool curve) {
        if (outlines_ > 4000 || s.getNumPoints() > 3000) return;
        GfxRGB c;
        st->getFillRGB(&c);
        const auto p = sampled(st, s);
        ++outlines_;
        std::printf("O\t%02x%02x%02x\t%c\t", colToByte(c.r), colToByte(c.g), colToByte(c.b), curve ? 'c' : 'd');
        for (size_t k = 0; k < p.size(); ++k) std::printf(k ? ";%.2f,%.2f" : "%.2f,%.2f", p[k].first, p[k].second);
        std::printf("\n");
    }

    static void line(GfxState* st, const GfxSubpath& s, double lw) {
        if (s.isClosed() && s.getNumPoints() <= 5) return;  // frames
        GfxRGB c;
        st->getStrokeRGB(&c);
        std::vector<std::pair<double, double>> p = sampled(st, s);
        // A chart that shows a part of its data hides the rest behind a clipping box: cut the line at its sides.
        double x0 = -1e9, y0 = -1e9, x1 = 1e9, y1 = 1e9;
        clip(st, x0, y0, x1, y1);
        if (std::any_of(p.begin(), p.end(), [&](const auto& q) { return q.first < x0 - 1 || q.first > x1 + 1; })) {
            std::vector<std::pair<double, double>> in;
            for (size_t k = 0; k < p.size(); ++k) {
                if (k)
                    for (const double side : p[k].first > p[k - 1].first ? std::array<double, 2>{x0, x1} : std::array<double, 2>{x1, x0}) {
                        const double a = p[k - 1].first, b = p[k].first;
                        if ((a - side) * (b - side) < 0) in.emplace_back(side, p[k - 1].second + (p[k].second - p[k - 1].second) * (side - a) / (b - a));
                    }
                if (p[k].first >= x0 && p[k].first <= x1) in.push_back(p[k]);
            }
            p = std::move(in);
        }
        if (p.empty()) return;
        std::printf("L\t%02x%02x%02x\t%.2f\t", colToByte(c.r), colToByte(c.g), colToByte(c.b), lw);
        for (size_t k = 0; k < p.size(); ++k) std::printf(k ? ";%.2f,%.2f" : "%.2f,%.2f", p[k].first, p[k].second);
        std::printf("\n");
    }

    static inline int outlines_ = 0;  // of this page: maps have thousands

    static void clip(GfxState* st, double& x0, double& y0, double& x1, double& y1) {
        double a, b, c, d;
        st->getClipBBox(&a, &b, &c, &d);
        x0 = std::max(x0, a); y0 = std::max(y0, b); x1 = std::min(x1, c); y1 = std::min(y1, d);
    }

    static void image(GfxState* st, bool photo = false) {
        double x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
        for (int k = 0; k < 4; ++k) {
            double x, y;
            st->transform(k & 1, k >> 1, &x, &y);
            x0 = std::min(x0, x); x1 = std::max(x1, x);
            y0 = std::min(y0, y); y1 = std::max(y1, y);
        }
        clip(st, x0, y0, x1, y1);
        if (x1 <= x0 || y1 <= y0) return;
        std::printf(photo ? "I\t%.2f\t%.2f\t%.2f\t%.2f\tp\n" : "I\t%.2f\t%.2f\t%.2f\t%.2f\n", x0, y0, x1, y1);
    }
};

template <class S>
static Object stream_object(S* str) {  // the constructor changed between versions of poppler
    if constexpr (std::is_constructible_v<Object, std::unique_ptr<S>>) return Object(std::unique_ptr<S>(str));
    else return Object(static_cast<Stream*>(str));
}

// Poppler decodes a JPEG 2000 image completely to learn its colours. Only its place on the page matters here, so an
// empty image of the same size stands in for it.
static void hide_jpx(PDFDoc& doc, Dict* res, std::set<int>& seen, int depth = 0) {
    if (!res || depth > 4) return;
    Object xo = res->lookup("XObject");
    if (!xo.isDict()) return;
    for (int i = 0; i < xo.getDict()->getLength(); ++i) {
        const Object& entry = xo.getDict()->getValNF(i);
        if (!entry.isRef() || !seen.insert(entry.getRef().num).second) continue;
        const Object ob = entry.fetch(doc.getXRef());
        if (!ob.isStream()) continue;
        Dict* d = ob.streamGetDict();
        const Object type = d->lookup("Subtype");
        if (type.isName("Form")) {
            const Object inner = d->lookup("Resources");
            if (inner.isDict()) hide_jpx(doc, inner.getDict(), seen, depth + 1);
            continue;
        }
        Object filter = d->lookup("Filter");
        if (filter.isArray() && filter.arrayGetLength() == 1) filter = filter.arrayGet(0);
        if (!type.isName("Image") || !filter.isName("JPXDecode") || !d->lookup("Width").isInt() || !d->lookup("Height").isInt()) continue;
        Dict* plain = d->copy(doc.getXRef());
        for (const char* k : {"Filter", "DecodeParms", "Decode", "SMaskInData"}) plain->remove(k);
        plain->set("BitsPerComponent", Object(8));
        if (!plain->hasKey("ColorSpace")) plain->set("ColorSpace", Object(objName, "DeviceRGB"));
        const Object length = d->lookup("Length");
        plain->set("BinnLossy", Object(length.isInt() ? length.getInt() : 0));
        plain->set("Length", Object(0));
        Object put = stream_object(new MemStream("", 0, 0, Object(plain)));
        doc.getXRef()->setModifiedObject(&put, entry.getRef());
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: binnocr-pdfglyphs FILE.pdf [MAX_PAGES]\n");
        return 2;
    }
    globalParams = std::make_unique<GlobalParams>();
    globalParams->setErrQuiet(true);
    GooString path(argv[1]);
    std::unique_ptr<PDFDoc> doc = PDFDocFactory().createPDFDoc(path);
    if (!doc || !doc->isOk()) {
        std::fprintf(stderr, "binnocr-pdfglyphs: cannot open %s\n", argv[1]);
        return 1;
    }
    int n = doc->getNumPages();
    if (argc > 2 && std::atoi(argv[2]) > 0) n = std::min(n, std::atoi(argv[2]));
    GlyphDev dev;
    std::set<int> seen;
    for (int p = 1; p <= n; ++p) {
        double w = doc->getPageCropWidth(p), h = doc->getPageCropHeight(p);
        if (doc->getPageRotate(p) % 180) std::swap(w, h);
        std::printf("P\t%d\t%.2f\t%.2f\n", p - 1, w, h);
        if (Page* page = doc->getPage(p)) hide_jpx(*doc, page->getResourceDict(), seen);
        GlyphDev::new_page();
        doc->displayPageSlice(&dev, p, 72, 72, 0, false, true, false, -1, -1, -1, -1);
    }
    return 0;
}
