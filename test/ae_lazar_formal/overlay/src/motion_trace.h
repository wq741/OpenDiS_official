#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ExaDiS {
// Single-process CPU diagnostic. Each writer closes before the next phase.
struct MotionTrace {
    std::FILE* file;
    MotionTrace() : file(nullptr) {
        const char* path = std::getenv("EXADIS_MOTION_TRACE");
        if (path && *path) {
            file = std::fopen(path, "a");
            if (!file) throw std::runtime_error("Cannot open EXADIS_MOTION_TRACE");
        }
    }
    void finish() {
        if (file) {
            bool failed = std::ferror(file);
            if (std::fclose(file) || failed)
                throw std::runtime_error("Incomplete EXADIS_MOTION_TRACE");
        }
    }
    static void event(const char* name, int ad, int ai, int bd, int bi) {
        MotionTrace out;
        if (out.file) std::fprintf(out.file, "event %s %d %d %d %d\n", name, ad, ai, bd, bi);
        out.finish();
    }
};
}
