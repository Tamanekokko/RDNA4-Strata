#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

extern "C" {
extern const uint8_t _binary_flash_next_start[];
extern const uint8_t _binary_flash_next_end[];
extern const uint8_t _binary_q4_lite_start[];
extern const uint8_t _binary_q4_lite_end[];
}

namespace {

enum class Geom { kUnknown, kFlashNext, kQ4Lite };

struct GgufReader {
    std::ifstream f;
    bool ok = false;
    explicit GgufReader(const std::string& path) : f(path, std::ios::binary) { ok = f.good(); }
    template <typename T>
    bool read(T& v) {
        return (bool) f.read(reinterpret_cast<char*>(&v), sizeof(T));
    }
    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || len > (1ull << 20)) return false;
        out.resize((size_t) len);
        return len == 0 || (bool) f.read(&out[0], (std::streamsize) len);
    }
    bool skip_val(uint32_t vtype);
    bool skip_arr() {
        uint32_t etype = 0;
        uint64_t count = 0;
        if (!read(etype) || !read(count) || count > (1ull << 24)) return false;
        static const size_t elem_sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (etype < sizeof(elem_sz) / sizeof(elem_sz[0]) && elem_sz[etype] > 0) {
            f.seekg((std::streamoff) (count * elem_sz[etype]), std::ios::cur);
            return f.good();
        }
        for (uint64_t i = 0; i < count; ++i)
            if (!skip_val(etype)) return false;
        return true;
    }
};

bool GgufReader::skip_val(uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: f.seekg(1, std::ios::cur); return f.good();
        case 2: case 3: f.seekg(2, std::ios::cur); return f.good();
        case 4: case 5: case 6: f.seekg(4, std::ios::cur); return f.good();
        case 10: case 11: case 12: f.seekg(8, std::ios::cur); return f.good();
        case 8: { std::string tmp; return read_str(tmp); }
        case 9: return skip_arr();
        default: return false;
    }
}

bool read_uint_val(GgufReader& r, uint32_t vtype, uint64_t& out) {
    if (vtype == 4) { uint32_t v; if (!r.read(v)) return false; out = v; return true; }
    if (vtype == 5) { int32_t v; if (!r.read(v)) return false; out = v > 0 ? (uint64_t) v : 0; return true; }
    if (vtype == 10) { return r.read(out); }
    if (vtype == 11) { int64_t v; if (!r.read(v)) return false; out = v > 0 ? (uint64_t) v : 0; return true; }
    return false;
}

Geom detect_from_gguf(const std::string& path, std::string& reason) {
    GgufReader r(path);
    if (!r.ok) return Geom::kUnknown;
    char magic[4] = {};
    if (!r.f.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) return Geom::kUnknown;
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(ver) || ver < 2 || ver > 4 || !r.read(n_tensors) || !r.read(n_kv)) return Geom::kUnknown;
    uint64_t n_embd = 0, n_expert = 0;
    std::string arch;
    for (uint64_t i = 0; i < n_kv && i < 4096; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key) || !r.read(vtype)) break;
        if (key == "general.architecture" && vtype == 8) {
            if (!r.read_str(arch)) break;
        } else if (key.size() > 17 && key.compare(key.size() - 17, 17, ".embedding_length") == 0) {
            if (!read_uint_val(r, vtype, n_embd)) { if (!r.skip_val(vtype)) break; }
        } else if (key.size() > 13 && key.compare(key.size() - 13, 13, ".expert_count") == 0) {
            if (!read_uint_val(r, vtype, n_expert)) { if (!r.skip_val(vtype)) break; }
        } else {
            if (!r.skip_val(vtype)) break;
        }
        if (n_embd > 0 && n_expert > 0) break;
    }
    if (n_embd == 2048 || n_expert == 256) {
        reason = "gguf(" + path + ": embd=" + std::to_string(n_embd) + ",exp=" + std::to_string(n_expert) + ")";
        return Geom::kQ4Lite;
    }
    if (n_embd == 2560 || n_embd == 4096 || n_expert == 512) {
        reason = "gguf(" + path + ": embd=" + std::to_string(n_embd) + ",exp=" + std::to_string(n_expert) + ")";
        return Geom::kFlashNext;
    }
    return Geom::kUnknown;
}

Geom detect_from_path(const std::string& path, std::string& reason) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return Geom::kUnknown;
    if (S_ISREG(st.st_mode)) {
        return detect_from_gguf(path, reason);
    }
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(path.c_str());
        if (!d) return Geom::kUnknown;
        std::vector<std::string> files;
        while (auto* ent = readdir(d)) {
            std::string name = ent->d_name;
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0 &&
                name.find("mmproj") == std::string::npos) {
                files.push_back(path + "/" + name);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
            Geom g = detect_from_gguf(f, reason);
            if (g != Geom::kUnknown) return g;
        }
    }
    return Geom::kUnknown;
}

std::string to_lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

Geom detect_geometry(int argc, char** argv, std::string& reason) {
    if (const char* env = std::getenv("STRATA_FORCE_GEOMETRY")) {
        std::string e = to_lower(env);
        if (e == "q4_lite" || e == "q4lite" || e == "qwen4") {
            reason = "STRATA_FORCE_GEOMETRY=q4_lite";
            return Geom::kQ4Lite;
        }
        if (e == "flash_next" || e == "flashnext" || e == "qwen3.8") {
            reason = "STRATA_FORCE_GEOMETRY=flash_next";
            return Geom::kFlashNext;
        }
    }
    std::vector<std::string> candidates;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--native" || a == "--native-dense-gguf" || a == "--ple-gguf" ||
             a == "--dense" || a == "--model" || a == "--gguf" || a == "--native-head" ||
             a == "--experts" || a == "--pack" || a == "-m") && i + 1 < argc) {
            candidates.push_back(argv[i + 1]);
        } else if (a.size() > 5 && a.compare(a.size() - 5, 5, ".gguf") == 0) {
            candidates.push_back(a);
        }
    }
    for (const auto& c : candidates) {
        Geom g = detect_from_path(c, reason);
        if (g != Geom::kUnknown) return g;
    }
    for (int i = 1; i < argc; ++i) {
        std::string low = to_lower(argv[i]);
        if (low.find("qwen4") != std::string::npos || low.find("q4_lite") != std::string::npos ||
            low.find("q4lite") != std::string::npos || low.find("35b-a3b") != std::string::npos) {
            reason = "argv-hint(" + std::string(argv[i]) + ")";
            return Geom::kQ4Lite;
        }
        if (low.find("qwen3.8") != std::string::npos || low.find("flash-next") != std::string::npos ||
            low.find("flash_next") != std::string::npos) {
            reason = "argv-hint(" + std::string(argv[i]) + ")";
            return Geom::kFlashNext;
        }
    }
    reason = "default";
    return Geom::kFlashNext;
}

int load_and_run(const char* name, const uint8_t* start, const uint8_t* end, int argc, char** argv) {
    const size_t sz = (size_t) (end - start);
    int fd = memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) {
        std::perror("strata x870-unified: memfd_create");
        return 1;
    }
    size_t off = 0;
    while (off < sz) {
        ssize_t w = write(fd, start + off, sz - off);
        if (w <= 0) {
            std::perror("strata x870-unified: write memfd");
            close(fd);
            return 1;
        }
        off += (size_t) w;
    }
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    close(fd);
    if (!handle) {
        std::fprintf(stderr, "strata x870-unified: dlopen(%s) failed: %s\n", name, dlerror());
        return 1;
    }
    using MainFn = int (*)(int, char**);
    auto fn = reinterpret_cast<MainFn>(dlsym(handle, "strata_engine_main"));
    if (!fn) {
        std::fprintf(stderr, "strata x870-unified: dlsym(strata_engine_main) failed: %s\n", dlerror());
        return 1;
    }
    return fn(argc, argv);
}

}  // namespace

int main(int argc, char** argv) {
    std::string reason;
    Geom g = detect_geometry(argc, argv, reason);
    bool quiet = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "--families") == 0 ||
            std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            quiet = true;
        }
    }
    if (g == Geom::kQ4Lite) {
        if (!quiet)
            std::fprintf(stderr, "strata x870-unified: geometry=q4_lite (%s, gfx1200)\n", reason.c_str());
        return load_and_run("libstrata_q4_lite.so", _binary_q4_lite_start, _binary_q4_lite_end, argc, argv);
    }
    if (!quiet)
        std::fprintf(stderr, "strata x870-unified: geometry=flash_next (%s, gfx1200)\n", reason.c_str());
    return load_and_run("libstrata_flash_next.so", _binary_flash_next_start, _binary_flash_next_end, argc, argv);
}
