#define NOMINMAX
#include <Windows.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct Matrix {
    int size = 0;
    std::vector<long long> values;

    Matrix() = default;

    explicit Matrix(int n) : size(n), values(static_cast<size_t>(n) * n, 0) {}

    long long& at(int row, int col) {
        return values[static_cast<size_t>(row) * size + col];
    }

    const long long& at(int row, int col) const {
        return values[static_cast<size_t>(row) * size + col];
    }
};

struct RunResult {
    int size = 0;
    int threads = 0;
    int cores = 0;
    long long elapsedMs = 0;
    long long taskVolume = 0;
    double speedup = 0.0;
    double efficiency = 0.0;
    std::string resultPath;
};

bool parseSizeFromAFileName(const std::string& filename, int& size) {
    if (filename.size() < 7) {
        return false;
    }
    if (filename[0] != 'A' || filename[1] != '_') {
        return false;
    }
    if (filename.substr(filename.size() - 4) != ".txt") {
        return false;
    }

    const std::string digits = filename.substr(2, filename.size() - 6);
    if (digits.empty()) {
        return false;
    }

    for (char ch : digits) {
        if (ch < '0' || ch > '9') {
            return false;
        }
    }

    size = std::stoi(digits);
    return true;
}

bool fileExists(const std::string& path) {
    std::ifstream input(path);
    return input.is_open();
}

std::vector<int> collectSizes(const std::string& dataDir) {
    std::vector<int> sizes;

    WIN32_FIND_DATAA findData;
    HANDLE handle = FindFirstFileA((dataDir + "A_*.txt").c_str(), &findData);
    if (handle == INVALID_HANDLE_VALUE) {
        return sizes;
    }

    do {
        int size = 0;
        if (parseSizeFromAFileName(findData.cFileName, size)) {
            sizes.push_back(size);
        }
    } while (FindNextFileA(handle, &findData));

    FindClose(handle);

    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

std::string findDataDirectory() {
    const std::string candidates[] = {
        "benchmark_data\\",
        "..\\benchmark_data\\",
        "..\\..\\benchmark_data\\",
        "..\\..\\..\\benchmark_data\\"
    };

    for (const std::string& candidate : candidates) {
        if (!collectSizes(candidate).empty()) {
            return candidate;
        }
    }

    return "";
}

Matrix readMatrix(const std::string& path, int size) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Cannot open file: " + path);
    }

    Matrix matrix(size);
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            if (!(input >> matrix.at(row, col))) {
                throw std::runtime_error("Not enough values in file: " + path);
            }
        }
    }

    long long extraValue = 0;
    if (input >> extraValue) {
        throw std::runtime_error("Too many values in file: " + path);
    }

    return matrix;
}

Matrix multiplyMatricesOpenMp(const Matrix& left, const Matrix& right, int threadCount) {
    if (left.size != right.size) {
        throw std::runtime_error("Matrix sizes do not match");
    }

    const int size = left.size;
    Matrix result(size);

    omp_set_dynamic(0);

#pragma omp parallel for num_threads(threadCount) schedule(static)
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            long long sum = 0;
            for (int pivot = 0; pivot < size; ++pivot) {
                sum += left.at(row, pivot) * right.at(pivot, col);
            }
            result.at(row, col) = sum;
        }
    }

    return result;
}

void saveMatrix(const std::string& path, const Matrix& matrix) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Cannot write file: " + path);
    }

    for (int row = 0; row < matrix.size; ++row) {
        for (int col = 0; col < matrix.size; ++col) {
            output << matrix.at(row, col);
            if (col + 1 < matrix.size) {
                output << ' ';
            }
        }
        output << '\n';
    }
}

void saveReport(const std::string& path, const std::vector<RunResult>& results) {
    std::ofstream output(path);
    if (!output.is_open()) {
        throw std::runtime_error("Cannot write report: " + path);
    }

    output << "n,threads,cores,time_ms,task_volume,speedup,efficiency,result_file\n";
    for (const RunResult& result : results) {
        output << result.size << ','
               << result.threads << ','
               << result.cores << ','
               << result.elapsedMs << ','
               << result.taskVolume << ','
               << result.speedup << ','
               << result.efficiency << ','
               << result.resultPath << '\n';
    }
}

std::vector<int> buildExperimentValues(int maxValue) {
    std::vector<int> values;
    int current = 1;
    while (current <= maxValue) {
        values.push_back(current);
        if (current > maxValue / 2) {
            break;
        }
        current *= 2;
    }

    if (values.empty()) {
        values.push_back(1);
    }

    if (values.back() != maxValue) {
        values.push_back(maxValue);
    }

    return values;
}

DWORD_PTR buildAffinityMask(int coreCount) {
    if (coreCount <= 0) {
        throw std::runtime_error("Invalid core count");
    }

    const int bitWidth = static_cast<int>(sizeof(DWORD_PTR) * 8);
    if (coreCount >= bitWidth) {
        return (std::numeric_limits<DWORD_PTR>::max)();
    }

    return (static_cast<DWORD_PTR>(1) << coreCount) - 1;
}

class AffinityGuard {
public:
    explicit AffinityGuard(int coreCount) : process_(GetCurrentProcess()) {
        DWORD_PTR processMask = 0;
        DWORD_PTR systemMask = 0;
        if (!GetProcessAffinityMask(process_, &processMask, &systemMask)) {
            throw std::runtime_error("GetProcessAffinityMask failed");
        }

        previousMask_ = processMask;
        const DWORD_PTR requestedMask = buildAffinityMask(coreCount);
        const DWORD_PTR allowedMask = requestedMask & systemMask;
        if (allowedMask == 0) {
            throw std::runtime_error("Requested affinity mask is not allowed by the system");
        }

        if (!SetProcessAffinityMask(process_, allowedMask)) {
            throw std::runtime_error("SetProcessAffinityMask failed");
        }
    }

    ~AffinityGuard() {
        if (previousMask_ != 0) {
            SetProcessAffinityMask(process_, previousMask_);
        }
    }

    AffinityGuard(const AffinityGuard&) = delete;
    AffinityGuard& operator=(const AffinityGuard&) = delete;

private:
    HANDLE process_ = nullptr;
    DWORD_PTR previousMask_ = 0;
};

int main() {
    try {
        const std::string dataDir = findDataDirectory();
        if (dataDir.empty()) {
            std::cerr << "Cannot find data directory with A_*.txt files\n";
            return 1;
        }

        const std::vector<int> sizes = collectSizes(dataDir);
        if (sizes.empty()) {
            std::cerr << "No input matrices were found in " << dataDir << '\n';
            return 1;
        }

        SYSTEM_INFO systemInfo{};
        GetSystemInfo(&systemInfo);
        const int availableProcessors = (std::max)(1, static_cast<int>(systemInfo.dwNumberOfProcessors));
        const std::vector<int> coreOptions = buildExperimentValues(availableProcessors);
        const std::vector<int> threadOptions = buildExperimentValues(availableProcessors);

        std::cout << "Data directory: " << dataDir << '\n';
        std::cout << "Detected processors: " << availableProcessors << '\n';
        std::cout << "OpenMP max threads: " << omp_get_max_threads() << '\n';

        std::vector<RunResult> results;
        for (int size : sizes) {
            const std::string aPath = dataDir + "A_" + std::to_string(size) + ".txt";
            const std::string bPath = dataDir + "B_" + std::to_string(size) + ".txt";

            if (!fileExists(aPath) || !fileExists(bPath)) {
                std::cout << "Skip n=" << size << " because one of the input files is missing\n";
                continue;
            }

            const Matrix left = readMatrix(aPath, size);
            const Matrix right = readMatrix(bPath, size);

            for (int cores : coreOptions) {
                long long baselineMs = 0;

                for (int threads : threadOptions) {
                    const std::string cPath = dataDir + "C_" + std::to_string(size) +
                                              "_t" + std::to_string(threads) +
                                              "_c" + std::to_string(cores) + ".txt";

                    AffinityGuard affinity(cores);

                    const auto startedAt = std::chrono::high_resolution_clock::now();
                    const Matrix result = multiplyMatricesOpenMp(left, right, threads);
                    const auto finishedAt = std::chrono::high_resolution_clock::now();

                    saveMatrix(cPath, result);

                    long long elapsedMs =
                        std::chrono::duration_cast<std::chrono::milliseconds>(finishedAt - startedAt).count();
                    if (elapsedMs == 0) {
                        elapsedMs = 1;
                    }

                    if (threads == 1) {
                        baselineMs = elapsedMs;
                    }

                    const long long taskVolume = 2LL * size * size * size;
                    const double speedup = baselineMs > 0
                        ? static_cast<double>(baselineMs) / static_cast<double>(elapsedMs)
                        : 0.0;
                    const double efficiency = threads > 0 ? speedup / static_cast<double>(threads) : 0.0;

                    results.push_back({size, threads, cores, elapsedMs, taskVolume, speedup, efficiency, cPath});

                    std::cout << "n=" << size
                              << " | threads=" << threads
                              << " | cores=" << cores
                              << " | time=" << elapsedMs << " ms"
                              << " | speedup=" << speedup
                              << " | efficiency=" << efficiency
                              << " | saved=" << cPath << '\n';
                }
            }
        }

        if (results.empty()) {
            std::cerr << "No matrix pairs were processed\n";
            return 1;
        }

        const std::string reportPath = dataDir + "performance_report.csv";
        saveReport(reportPath, results);
        std::cout << "Report saved to " << reportPath << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
