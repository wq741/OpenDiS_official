#pragma once
// POSIX file/time adapters for building the unmodified ExaDiS I/O on MinGW.
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <direct.h>
#include <sys/stat.h>
inline int mkdir(const char* path, int) { return _mkdir(path); }
inline char* asctime_r(const std::tm* time, char* text) {
    return asctime_s(text, 26, time) ? nullptr : text;
}
inline ptrdiff_t getline(char** line, size_t* size, std::FILE* stream) {
    size_t count = 0;
    int c;
    while ((c = std::fgetc(stream)) != EOF) {
        if (count + 2 > *size || !*line) {
            size_t capacity = 2 * (count + 2);
            char* p = static_cast<char*>(std::realloc(*line, capacity));
            if (!p) return -1;
            *line = p;
            *size = capacity;
        }
        (*line)[count++] = static_cast<char>(c);
        if (c == '\n') break;
    }
    if (!count) return -1;
    (*line)[count] = 0;
    return count;
}
