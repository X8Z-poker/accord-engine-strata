// SPDX-License-Identifier: MIT
// engine/src/accord/cli_caps.cpp - `--accord-capabilities`, `--accord-probe`, and CLI parser
// for `accord-engine-strata`.

#include "cli_caps.hpp"

#include "strata/core/geometry.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <thread>

#if defined(ACCORD_STRATA_HAVE_CUDA)
#include <cuda_runtime.h>
#elif defined(ACCORD_STRATA_HAVE_HIP)
#include <hip/hip_runtime.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif
#else
#include <unistd.h>
#endif

namespace strata::accord {
namespace {

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool parse_i64_strict(const std::string& s, int64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_u64_strict(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size()) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_f64_strict(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_bool_strict(const std::string& raw, bool& out) {
    size_t a = 0;
    while (a < raw.size() && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
    size_t b = raw.size();
    while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
    const std::string s = to_lower_ascii(raw.substr(a, b - a));
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        out = true;
        return true;
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        out = false;
        return true;
    }
    return false;
}

bool is_supported_strata_backend(const std::string& lo) {
    if (lo.empty() || lo == "auto") return true;
#if defined(ACCORD_STRATA_HAVE_CUDA)
    if (lo == "cuda") return true;
#endif
#if defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906)
    if (lo == "hip") return true;
#endif
#if !defined(ACCORD_STRATA_HAVE_CUDA) && !defined(ACCORD_STRATA_HAVE_HIP) && !defined(ACCORD_STRATA_HIP_GFX906)
    // Match capabilities_json() default in CPU-only unit-test builds (no GPU macro defined).
    if (lo == "cuda") return true;
#endif
    return false;
}

bool parse_csv_i32(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        if (!tok.empty()) {
            int64_t v = 0;
            if (!parse_i64_strict(tok, v) || v < 0 || v > std::numeric_limits<int32_t>::max()) {
                err = "invalid integer in list: '" + tok + "'";
                return false;
            }
            out.push_back(static_cast<int32_t>(v));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

bool parse_csv_u32(const std::string& s, std::vector<uint32_t>& out, std::string& err) {
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        if (!tok.empty()) {
            uint64_t v = 0;
            if (!parse_u64_strict(tok, v) || v > std::numeric_limits<uint32_t>::max()) {
                err = "invalid unsigned integer in list: '" + tok + "'";
                return false;
            }
            out.push_back(static_cast<uint32_t>(v));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

bool is_all_ascii_digits(const std::string& s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    return true;
}

bool parse_csv_devices_strict(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (s.empty()) {
        err = "empty device list";
        return false;
    }
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        if (!is_all_ascii_digits(tok)) {
            err = "invalid device index: '" + tok + "'";
            return false;
        }
        int64_t v = 0;
        if (!parse_i64_strict(tok, v) || v < 0 || v > 255) {
            err = "device index out of range (0..255): '" + tok + "'";
            return false;
        }
        const int32_t dev = static_cast<int32_t>(v);
        if (std::find(out.begin(), out.end(), dev) != out.end()) {
            err = "duplicate device index: " + tok;
            return false;
        }
        out.push_back(dev);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_csv_u64_strict(const std::string& s, std::vector<uint64_t>& out, std::string& err) {
    out.clear();
    if (s.empty()) {
        err = "empty list";
        return false;
    }
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        if (!is_all_ascii_digits(tok)) {
            err = "invalid unsigned integer: '" + tok + "'";
            return false;
        }
        uint64_t v = 0;
        if (!parse_u64_strict(tok, v)) {
            err = "unsigned integer out of range: '" + tok + "'";
            return false;
        }
        out.push_back(v);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_csv_splits_strict(const std::string& s, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (s.empty()) {
        err = "empty split list";
        return false;
    }
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        const std::string tok = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        if (!is_all_ascii_digits(tok)) {
            err = "invalid layer split boundary: '" + tok + "'";
            return false;
        }
        int64_t v = 0;
        if (!parse_i64_strict(tok, v) || v <= 0 || v > 4095) {
            err = "layer split boundary out of range (1..4095): '" + tok + "'";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

struct CpuProbe {
    std::string vendor = "unknown";
    std::string gen_id = "cpu_generic";
    std::string brand;
    size_t      logical_cores = 1;
    bool        has_avx2 = false;
    bool        has_avx512 = false;
    bool        has_sha_ni = false;
    uint64_t    page_bytes = 4096;
};

CpuProbe probe_cpu() {
    CpuProbe c;
    const unsigned hc = std::thread::hardware_concurrency();
    c.logical_cores = hc ? static_cast<size_t>(hc) : 1;
#ifdef _WIN32
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    c.page_bytes = si.dwPageSize ? static_cast<uint64_t>(si.dwPageSize) : 4096;
#if defined(_M_X64) || defined(_M_IX86)
    int regs[4] = {};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    char vend[13] = {};
    std::memcpy(vend + 0, &regs[1], 4);
    std::memcpy(vend + 4, &regs[3], 4);
    std::memcpy(vend + 8, &regs[2], 4);
    const std::string vs(vend);
    if (vs == "GenuineIntel") {
        c.vendor = "intel";
        c.gen_id = "intel_default";
    } else if (vs == "AuthenticAMD") {
        c.vendor = "amd";
        c.gen_id = "amd_default";
    }
    if (max_leaf >= 7) {
        int r7[4] = {};
        __cpuidex(r7, 7, 0);
        c.has_avx2   = (r7[1] & (1 << 5)) != 0;
        c.has_avx512 = (r7[1] & (1 << 16)) != 0;
        c.has_sha_ni = (r7[1] & (1 << 29)) != 0;
    }
    int ext[4] = {};
    __cpuid(ext, static_cast<int>(0x80000000u));
    if (static_cast<unsigned>(ext[0]) >= 0x80000004u) {
        char brand[49] = {};
        for (int i = 0; i < 3; ++i) {
            int b[4] = {};
            __cpuid(b, static_cast<int>(0x80000002u + static_cast<unsigned>(i)));
            std::memcpy(brand + i * 16, b, 16);
        }
        c.brand = brand;
        while (!c.brand.empty() && c.brand.front() == ' ') c.brand.erase(c.brand.begin());
        while (!c.brand.empty() && c.brand.back() == ' ') c.brand.pop_back();
    }
#endif
#else
    const long ps = sysconf(_SC_PAGESIZE);
    c.page_bytes = ps > 0 ? static_cast<uint64_t>(ps) : 4096;
#endif
    return c;
}

#if defined(ACCORD_STRATA_HAVE_CUDA)
const char* cuda_gen_id(int major, int minor) {
    if (major >= 12) return "nvidia_blackwell";
    if (major == 9) return "nvidia_hopper";
    if (major == 8 && minor == 9) return "nvidia_ada";
    if (major == 8) return "nvidia_ampere";
    if (major == 7 && minor >= 5) return "nvidia_turing";
    if (major == 7) return "nvidia_volta";
    if (major == 6) return "nvidia_pascal";
    return "nvidia_default";
}
#elif defined(ACCORD_STRATA_HAVE_HIP)
const char* hip_gen_id(const char* arch) {
    if (arch == nullptr) return "amd_default";
    if (std::strstr(arch, "gfx12") != nullptr) return "amd_rdna4";
    if (std::strstr(arch, "gfx11") != nullptr) return "amd_rdna3";
    if (std::strstr(arch, "gfx103") != nullptr) return "amd_rdna2";
    if (std::strstr(arch, "gfx101") != nullptr) return "amd_rdna1";
    if (std::strstr(arch, "gfx906") != nullptr) return "amd_vega20";
    return "amd_default";
}

bool hip_arch_has_dp4(const char* arch) {
    if (arch == nullptr) return false;
    if (std::strstr(arch, "gfx101") != nullptr) return false;
    return std::strstr(arch, "gfx103") != nullptr ||
           std::strstr(arch, "gfx11") != nullptr ||
           std::strstr(arch, "gfx12") != nullptr ||
           std::strstr(arch, "gfx906") != nullptr;
}
#endif

#if defined(ACCORD_STRATA_HAVE_CUDA) || defined(ACCORD_STRATA_HAVE_HIP)
std::string format_uuid(const unsigned char bytes[16]) {
    char buf[40];
    std::snprintf(
        buf, sizeof(buf),
        "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
    return buf;
}
#endif

} // namespace

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
    }
    return out;
}

bool parse_hex32(const std::string& hex, uint8_t out[32]) {
    if (hex.size() != 64) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nib(hex[2 * i]);
        const int lo = nib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

bool parse_role(const std::string& s, uint8_t& out_role) {
    const std::string l = to_lower_ascii(s);
    if (l == "head")  { out_role = kRoleHead;  return true; }
    if (l == "stage") { out_role = kRoleStage; return true; }
    if (l == "tail")  { out_role = kRoleTail;  return true; }
    return false;
}

bool parse_wire_quant(const std::string& s, uint8_t& out_quant) {
    const std::string l = to_lower_ascii(s);
    if (l == "f32" || l == "fp32") { out_quant = kDTypeF32;  return true; }
    if (l == "bf16")               { out_quant = kDTypeBF16; return true; }
    if (l == "f16" || l == "fp16") { out_quant = kDTypeF16;  return true; }
    if (l == "q8_0" || l == "q8")  { out_quant = kDTypeQ8_0; return true; }
    return false;
}

std::string capabilities_json() {
#if defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906)
    const char* backend_name = "hip";
    const char* multi_device_backends_json = "[]";
#else
    const char* backend_name = "cuda";
    const char* multi_device_backends_json = "[\"cuda\"]";
#endif
    std::string out;
    out.reserve(384);
    out += "{\n";
    out += "  \"plugin\": \"accord-engine-strata\",\n";
    out += "  \"protocol\": \"acrd-0.6\",\n";
    out += "  \"geometry\": \"";
    out += strata::core::kGeometryName;
    out += "\",\n";
    out += "  \"backends\": [\"";
    out += backend_name;
    out += "\"],\n";
    out += "  \"multi_device_backends\": ";
    out += multi_device_backends_json;
    out += ",\n";
    out += "  \"roles\": [\"head\", \"stage\", \"tail\"],\n";
    out += "  \"architectures\": [\"qwen4exp\"],\n";
    out += "  \"drafters\": [\"dflash2\", \"mtp\", \"none\"],\n";
    out += "  \"modalities\": [\"text\"],\n";
    out += "  \"virtual_slice\": true,\n";
    out += "  \"head_output\": true,\n";
    out += "  \"max_verify_rows\": 8\n";
    out += "}\n";
    return out;
}

uint64_t query_gpu_total_vram_bytes(int32_t device) {
#if defined(ACCORD_STRATA_HAVE_CUDA)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.totalGlobalMem > 0) {
        return static_cast<uint64_t>(prop.totalGlobalMem);
    }
    (void) cudaGetLastError();
#elif defined(ACCORD_STRATA_HAVE_HIP)
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) == hipSuccess && prop.totalGlobalMem > 0) {
        return static_cast<uint64_t>(prop.totalGlobalMem);
    }
    (void) hipGetLastError();
#else
    (void) device;
#endif
    return 0ull;
}

std::string probe_json() {
    const CpuProbe cpu = probe_cpu();
#ifdef _WIN32
    const char* os_str = "windows";
#elif defined(__APPLE__)
    const char* os_str = "macos";
#elif defined(__linux__)
    const char* os_str = "linux";
#else
    const char* os_str = "unknown";
#endif

    std::ostringstream oss;
    oss << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"os\": \"" << os_str << "\",\n"
        << "  \"os_page_bytes\": " << static_cast<unsigned long long>(cpu.page_bytes) << ",\n"
        << "  \"cpu\": {\n"
        << "    \"vendor\": \"" << cpu.vendor << "\",\n"
        << "    \"gen_id\": \"" << cpu.gen_id << "\",\n"
        << "    \"raw_brand\": \"" << json_escape(cpu.brand) << "\",\n"
        << "    \"logical_cores\": " << cpu.logical_cores << ",\n"
        << "    \"has_avx2\": " << (cpu.has_avx2 ? "true" : "false") << ",\n"
        << "    \"has_avx512\": " << (cpu.has_avx512 ? "true" : "false") << ",\n"
        << "    \"has_sha_ni\": " << (cpu.has_sha_ni ? "true" : "false") << "\n"
        << "  },\n"
        << "  \"devices\": [";

    bool first = true;
#if defined(ACCORD_STRATA_HAVE_CUDA)
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        (void) cudaGetLastError();
        count = 0;
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        size_t free_b = 0;
        size_t total_b = prop.totalGlobalMem;
        if (cudaSetDevice(i) == cudaSuccess) {
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                free_b = 0;
                total_b = prop.totalGlobalMem;
            }
        } else {
            (void) cudaGetLastError();
        }
        int mem_clk_khz = 0;
        (void) cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, i);
        (void) cudaGetLastError();
        const uint64_t est_bw_bps =
            (mem_clk_khz > 0 && prop.memoryBusWidth > 0)
                ? static_cast<uint64_t>(mem_clk_khz) * 1000ull *
                      static_cast<uint64_t>(prop.memoryBusWidth / 8) * 2ull
                : 0ull;
        char pci[32];
        std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.0",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        unsigned char uuid_bytes[16] = {};
        std::memcpy(uuid_bytes, prop.uuid.bytes, 16);

        if (!first) oss << ",";
        first = false;
        oss << "\n    {\n"
            << "      \"adapter_id\": \"cuda:" << i << "\",\n"
            << "      \"backend\": \"cuda\",\n"
            << "      \"device_index\": " << i << ",\n"
            << "      \"vendor\": \"nvidia\",\n"
            << "      \"gen_id\": \"" << cuda_gen_id(prop.major, prop.minor) << "\",\n"
            << "      \"name\": \"" << json_escape(prop.name) << "\",\n"
            << "      \"is_unified_memory\": " << (prop.integrated ? "true" : "false") << ",\n"
            << "      \"total_bytes\": " << static_cast<unsigned long long>(total_b) << ",\n"
            << "      \"free_bytes\": " << static_cast<unsigned long long>(free_b) << ",\n"
            << "      \"est_bw_bps\": " << static_cast<unsigned long long>(est_bw_bps) << ",\n"
            << "      \"has_dp4\": " << (prop.major >= 6 ? "true" : "false") << ",\n"
            << "      \"subgroup_size\": " << static_cast<unsigned>(prop.warpSize) << ",\n"
            << "      \"uuid\": \"" << format_uuid(uuid_bytes) << "\",\n"
            << "      \"pci_bus_id\": \"" << pci << "\"\n"
            << "    }";
    }
#elif defined(ACCORD_STRATA_HAVE_HIP)
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        (void) hipGetLastError();
        count = 0;
    }
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) {
            (void) hipGetLastError();
            continue;
        }
        size_t free_b = 0;
        size_t total_b = prop.totalGlobalMem;
        if (hipSetDevice(i) == hipSuccess) {
            if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
                (void) hipGetLastError();
                free_b = 0;
                total_b = prop.totalGlobalMem;
            }
        } else {
            (void) hipGetLastError();
        }
        int mem_clk_khz = 0;
        (void) hipDeviceGetAttribute(&mem_clk_khz, hipDeviceAttributeMemoryClockRate, i);
        (void) hipGetLastError();
        const uint64_t est_bw_bps =
            (mem_clk_khz > 0 && prop.memoryBusWidth > 0)
                ? static_cast<uint64_t>(mem_clk_khz) * 1000ull *
                      static_cast<uint64_t>(prop.memoryBusWidth / 8) * 2ull
                : 0ull;
        char pci[32];
        std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.0",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        unsigned char uuid_bytes[16] = {};
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
        std::memcpy(uuid_bytes, prop.uuid.bytes, 16);
#endif
        if (!first) oss << ",";
        first = false;
        oss << "\n    {\n"
            << "      \"adapter_id\": \"hip:" << i << "\",\n"
            << "      \"backend\": \"hip\",\n"
            << "      \"device_index\": " << i << ",\n"
            << "      \"vendor\": \"amd\",\n"
            << "      \"gen_id\": \"" << hip_gen_id(prop.gcnArchName) << "\",\n"
            << "      \"name\": \"" << json_escape(prop.name) << "\",\n"
            << "      \"is_unified_memory\": " << (prop.integrated ? "true" : "false") << ",\n"
            << "      \"total_bytes\": " << static_cast<unsigned long long>(total_b) << ",\n"
            << "      \"free_bytes\": " << static_cast<unsigned long long>(free_b) << ",\n"
            << "      \"est_bw_bps\": " << static_cast<unsigned long long>(est_bw_bps) << ",\n"
            << "      \"has_dp4\": " << (hip_arch_has_dp4(prop.gcnArchName) ? "true" : "false") << ",\n"
            << "      \"subgroup_size\": " << static_cast<unsigned>(prop.warpSize) << ",\n"
            << "      \"uuid\": \"" << format_uuid(uuid_bytes) << "\",\n"
            << "      \"pci_bus_id\": \"" << pci << "\"\n"
            << "    }";
    }
#endif
    oss << (first ? "]\n}\n" : "\n  ]\n}\n");
    return oss.str();
}

int print_capabilities() {
    const std::string s = capabilities_json();
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
    return 0;
}

int print_probe() {
    const std::string s = probe_json();
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
    return 0;
}

void print_usage() {
    std::fputs(
        "Usage:\n"
        "  accord-engine-strata --accord-capabilities\n"
        "  accord-engine-strata --accord-probe\n"
        "  accord-engine-strata [accord-worker] --listen tcp://HOST:PORT --model MODEL.gguf \\\n"
        "      --stage-id ID --role head|stage|tail --first-layer LO --end-layer HI [options]\n",
        stderr);
}

uint64_t compute_stage_capabilities(
    bool is_first_stage,
    bool is_final_stage,
    bool has_native_drafter,
    bool has_tokenizer,
    bool head_output) {
    uint64_t caps = kCapNoHiddenOut | kCapVirtualSlice;
    if (is_first_stage) {
        caps |= kCapInPlaceHeadEmbed;
    }
    const bool owns_output = is_final_stage || (head_output && is_first_stage);
    if (owns_output) {
        caps |= kCapOutputHead | kCapStageOutputStep;
        if (has_native_drafter) {
            caps |= kCapNativeDraft;
        }
    }
    if (has_tokenizer) {
        caps |= kCapTokenizer;
    }
    return caps;
}

bool resolve_draft_conf(
    bool cli_set,
    double cli_val,
    const char* env_val,
    double& out_val,
    std::string& err) {
    if (cli_set) {
        if (!std::isfinite(cli_val) || cli_val < 0.0 || cli_val > 1.0) {
            err = "invalid --draft-conf value (expected [0.0, 1.0])";
            return false;
        }
        out_val = cli_val;
        return true;
    }
    if (env_val != nullptr && env_val[0] != '\0') {
        double v = 0.0;
        if (!parse_f64_strict(env_val, v) || v < 0.0 || v > 1.0) {
            err = std::string("invalid STRATA_DRAFT_CONF: '") + env_val + "' (expected [0.0, 1.0])";
            return false;
        }
        out_val = v;
        return true;
    }
    out_val = cli_val;
    return true;
}

std::string format_im_thinking_suffix(
    int enable_thinking,
    bool has_think_template,
    bool has_think_tok,
    bool has_end_think_tok) {
    if (!has_think_template) return {};
    if (enable_thinking <= 0 && has_think_tok && has_end_think_tok) {
        return "<think>\n\n</think>\n\n";
    }
    if (enable_thinking == 1 && has_think_tok) {
        return "<think>\n";
    }
    return {};
}

double resolve_effective_resident_budget_gib(
    bool ssd_experts,
    double resident_budget_gib,
    uint64_t memory_cap_bytes) {
    if (ssd_experts) return 0.0;
    if (resident_budget_gib >= 0.0) return resident_budget_gib;
    if (memory_cap_bytes > 0) {
        return static_cast<double>(memory_cap_bytes) / 1073741824.0;
    }
    return resident_budget_gib;
}

namespace {

bool is_forbidden_raw_flag(const std::string& flag) {
    static const char* const kForbidden[] = {
        "--listen", "--bind", "--worker-id", "--island", "--edge-kind",
        "--allowed-initiator-id", "--allowed-initiator-roles", "--secret-file",
        "--stage-id", "--role", "--first-layer", "--end-layer", "--head-output",
        "--model", "--slice", "--manifest-id", "--slice-sha256",
        "--virtual-slice", "--plan-epoch", "--wire-quant",
        "--tap-layers", "--draft-sha256",
        "--devices", "--device-vram-budgets", "--device-splits",
    };
    for (const char* f : kForbidden) {
        if (flag == f) return true;
    }
    return false;
}

bool parse_cpu_cores_spec(const std::string& raw, int32_t& out_threads, std::string& err) {
    auto trim = [](const std::string& s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
    };
    const std::string s = trim(raw);
    if (s.empty()) {
        err = "empty --cpu-cores specification";
        return false;
    }
    uint64_t simple = 0;
    if (parse_u64_strict(s, simple)) {
        if (simple == 0 || simple > 1024u) {
            err = "invalid --cpu-cores count: '" + raw + "'";
            return false;
        }
        out_threads = static_cast<int32_t>(simple);
        return true;
    }
    uint64_t total = 0;
    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string part = trim(
            comma == std::string::npos ? s.substr(start) : s.substr(start, comma - start));
        if (part.empty()) {
            err = "invalid --cpu-cores entry in '" + raw + "'";
            return false;
        }
        size_t dash = part.find('-');
        if (dash != std::string::npos) {
            uint64_t lo = 0, hi = 0;
            if (!parse_u64_strict(trim(part.substr(0, dash)), lo) ||
                !parse_u64_strict(trim(part.substr(dash + 1)), hi) || hi < lo) {
                err = "invalid --cpu-cores range in '" + raw + "'";
                return false;
            }
            total += (hi - lo + 1);
        } else {
            uint64_t idx = 0;
            if (!parse_u64_strict(part, idx)) {
                err = "invalid --cpu-cores index in '" + raw + "'";
                return false;
            }
            total += 1;
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (total == 0 || total > 1024u) {
        err = "invalid --cpu-cores total in '" + raw + "'";
        return false;
    }
    out_threads = static_cast<int32_t>(total);
    return true;
}

bool is_supported_strata_kv(const std::string& lo) {
#if defined(STRATA_KV_FP8)
    if (lo == "fp8") return true;
#endif
    return lo.empty() || lo == "auto" || lo == "f16" || lo == "fp16" ||
           lo == "q8" || lo == "q8_0" || lo == "int8" ||
           lo == "k8v4" || lo == "q4" || lo == "q4_0";
}

bool is_valid_draft_tap(const std::string& lo) {
    return lo == "auto" || lo == "output" || lo == "block-input" ||
           lo == "block_input" || lo == "block";
}

void record_override(
    std::vector<OverrideNotice>& list,
    const std::string& field,
    const std::string& accord_val,
    const std::string& engine_val,
    const std::string& note = {}) {
    for (auto& n : list) {
        if (n.field == field) {
            n.engine_arg_value = engine_val;
            n.note = note;
            return;
        }
    }
    list.push_back(OverrideNotice{field, accord_val, engine_val, note});
}

} // namespace

std::vector<int32_t> effective_gpu_devices(const WorkerCliOptions& opt) {
    if (!opt.gpu_devices.empty()) return opt.gpu_devices;
    return {opt.gpu_device};
}

bool parse_worker_cli(
    int argc,
    const char* const* argv,
    WorkerCliOptions& out,
    std::string& err) {
    out = WorkerCliOptions{};
    err.clear();

    if (argc < 2) {
        out.action = CliAction::kPrintHelp;
        return true;
    }

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (!a) continue;
        if (std::strcmp(a, "--") == 0) break;
        if (std::strcmp(a, "--accord-capabilities") == 0) {
            out.action = CliAction::kPrintCapabilities;
            return true;
        }
        if (std::strcmp(a, "--accord-probe") == 0) {
            out.action = CliAction::kPrintProbe;
            return true;
        }
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            out.action = CliAction::kPrintHelp;
            return true;
        }
    }

    int argi = 1;
    if (argi < argc && argv[argi] && std::strcmp(argv[argi], "accord-worker") == 0) {
        ++argi;
    }

    std::vector<std::string> raw_engine_args;
    bool in_raw = false;
    bool accord_vram_set = false;
    double accord_vram_mib = 0.0;
    bool accord_ram_keep_set = false;
    double accord_ram_keep_gib = 0.0;
    bool accord_ram_budget_set = false;
    double accord_ram_budget_gib = -1.0;
    bool accord_threads_set = false;
    int32_t accord_threads = 0;
    bool accord_max_chunk_set = false;
    uint32_t accord_max_chunk = 0;
    bool accord_max_window_set = false;
    uint32_t accord_max_window = 0;
    bool accord_ctx_set = false;
    int32_t accord_ctx = out.max_context;
    bool accord_kv_set = false;
    std::string accord_kv;
    bool accord_kv_resident_set = false;
    int64_t accord_kv_resident = 0;
    int32_t accord_device = out.gpu_device;
    bool accord_drafter_set = false;
    std::string accord_drafter = out.drafter;
    bool dflash2_flag_set = false;
    bool mtp_q4_set = false;
    bool mtp_max_t_set = false;
    bool draft_disabled_explicit = false;
    bool devices_explicit = false;
    bool device_vram_budgets_set = false;
    bool device_splits_set = false;
    bool worker_id_explicit = false;

    auto is_valid_drafter = [](const std::string& lo) {
        return lo == "auto" || lo == "dflash2" || lo == "mtp" || lo == "none" || lo == "off";
    };
    auto is_valid_mtp_q4 = [](const std::string& lo) {
        return lo == "none" || lo == "proj" || lo == "head" || lo == "all";
    };

    for (int i = argi; i < argc; ++i) {
        std::string raw = argv[i] ? argv[i] : "";
        if (in_raw) {
            raw_engine_args.push_back(std::move(raw));
            continue;
        }
        if (raw == "--") {
            in_raw = true;
            continue;
        }
        std::string flag = raw;
        bool has_inline_val = false;
        std::string inline_val;
        const size_t eq = raw.find('=');
        if (eq != std::string::npos && raw.rfind("--", 0) == 0) {
            flag = raw.substr(0, eq);
            inline_val = raw.substr(eq + 1);
            has_inline_val = true;
        }

        auto need_val = [&](std::string& val_out) -> bool {
            if (has_inline_val) {
                val_out = inline_val;
                return true;
            }
            if (i + 1 >= argc || !argv[i + 1]) {
                err = "missing value for " + flag;
                return false;
            }
            val_out = argv[++i];
            return true;
        };

        std::string val;
        if (flag == "--listen" || flag == "--bind") {
            if (!need_val(val)) return false;
            if (val.rfind("tcp://", 0) == 0) val = val.substr(6);
            if (val.empty()) {
                err = "--listen address must not be empty";
                return false;
            }
            out.listen_addr = std::move(val);
        } else if (flag == "--worker-id") {
            if (!need_val(val)) return false;
            if (val.empty()) {
                err = "--worker-id must not be empty";
                return false;
            }
            out.worker_id = std::move(val);
            worker_id_explicit = true;
        } else if (flag == "--island") {
            if (!need_val(val)) return false;
            if (!worker_id_explicit && !val.empty()) {
                out.worker_id = std::move(val);
            }
        } else if (flag == "--allowed-initiator-id") {
            if (!need_val(val)) return false;
            out.allowed_initiator_id = std::move(val);
        } else if (flag == "--secret-file") {
            if (!need_val(val)) return false;
            out.secret_file_path = std::move(val);
        } else if (flag == "--edge-kind" || flag == "--allowed-initiator-roles") {
            if (!need_val(val)) return false;
        } else if (flag == "--stage-id") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v > 65535u) {
                err = "invalid --stage-id: '" + val + "'";
                return false;
            }
            out.stage_id = static_cast<uint16_t>(v);
        } else if (flag == "--role") {
            if (!need_val(val)) return false;
            if (!parse_role(val, out.role)) {
                err = "invalid --role: '" + val + "' (expected head|stage|tail)";
                return false;
            }
            out.role_set = true;
        } else if (flag == "--model" || flag == "--slice") {
            if (!need_val(val)) return false;
            out.model_path = std::move(val);
        } else if (flag == "--first-layer") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 4096) {
                err = "invalid --first-layer: '" + val + "'";
                return false;
            }
            out.first_layer = static_cast<int32_t>(v);
        } else if (flag == "--end-layer") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v <= 0 || v > 4096) {
                err = "invalid --end-layer: '" + val + "'";
                return false;
            }
            out.end_layer = static_cast<int32_t>(v);
            out.end_layer_set = true;
        } else if (flag == "--max-context" || flag == "--ctx") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 64 || v > (1 << 24)) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            out.max_context = static_cast<int32_t>(v);
            accord_ctx = out.max_context;
            accord_ctx_set = true;
        } else if (flag == "--max-chunk") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v < 1 || v > (1u << 20)) {
                err = "invalid --max-chunk: '" + val + "'";
                return false;
            }
            out.max_chunk = static_cast<uint32_t>(v);
            accord_max_chunk = out.max_chunk;
            accord_max_chunk_set = true;
        } else if (flag == "--max-window") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v < 1 || v > 64) {
                err = "invalid --max-window: '" + val + "'";
                return false;
            }
            out.max_window = static_cast<uint32_t>(v);
            accord_max_window = out.max_window;
            accord_max_window_set = true;
        } else if (flag == "--wire-quant") {
            if (!need_val(val)) return false;
            if (!parse_wire_quant(val, out.wire_quant)) {
                err = "invalid --wire-quant: '" + val + "' (expected f32|bf16|f16|q8_0)";
                return false;
            }
        } else if (flag == "--plan-epoch") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid --plan-epoch: '" + val + "'";
                return false;
            }
            out.plan_epoch = v;
        } else if (flag == "--manifest-id") {
            if (!need_val(val)) return false;
            uint8_t dummy[32];
            if (!parse_hex32(val, dummy)) {
                err = "invalid --manifest-id (expected 64 hex chars)";
                return false;
            }
            out.manifest_id_hex = std::move(val);
        } else if (flag == "--slice-sha256") {
            if (!need_val(val)) return false;
            if (to_lower_ascii(val) == "virtual") {
                out.virtual_slice = true;
                out.slice_sha256_hex.clear();
            } else {
                uint8_t dummy[32];
                if (!parse_hex32(val, dummy)) {
                    err = "invalid --slice-sha256 (expected 64 hex chars)";
                    return false;
                }
                out.slice_sha256_hex = std::move(val);
            }
        } else if (flag == "--virtual-slice") {
            if (has_inline_val) {
                bool b = false;
                if (!parse_bool_strict(inline_val, b)) {
                    err = "invalid --virtual-slice: '" + inline_val + "'";
                    return false;
                }
                out.virtual_slice = b;
            } else {
                out.virtual_slice = true;
            }
        } else if (flag == "--head-output") {
            if (has_inline_val) {
                bool b = false;
                if (!parse_bool_strict(inline_val, b)) {
                    err = "invalid --head-output: '" + inline_val + "'";
                    return false;
                }
                out.head_output = b;
            } else {
                out.head_output = true;
            }
        } else if (flag == "--threads") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 1024) {
                err = "invalid --threads: '" + val + "'";
                return false;
            }
            out.threads = static_cast<int32_t>(v);
            accord_threads = out.threads;
            accord_threads_set = true;
        } else if (flag == "--cpu-cores") {
            if (!need_val(val)) return false;
            int32_t t = 0;
            if (!parse_cpu_cores_spec(val, t, err)) return false;
            out.cpu_cores_spec = val;
            out.threads = t;
            accord_threads = t;
            accord_threads_set = true;
        } else if (flag == "--vram-reserve-mib" || flag == "--vram-margin" || flag == "--vram-margin-mb") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < 0.0) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            out.vram_margin_mib = v;
            accord_vram_mib = v;
            accord_vram_set = true;
        } else if (flag == "--vram-budget-bytes") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid --vram-budget-bytes: '" + val + "'";
                return false;
            }
            out.vram_budget_bytes = v;
            out.vram_budget_set = true;
        } else if (flag == "--gpu-device" || flag == "--device") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 255) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            if (!devices_explicit) {
                out.gpu_device = static_cast<int32_t>(v);
                accord_device = out.gpu_device;
            }
        } else if (flag == "--devices") {
            if (!need_val(val)) return false;
            if (!parse_csv_devices_strict(val, out.gpu_devices, err)) {
                err = "--devices: " + err;
                return false;
            }
            devices_explicit = true;
            out.gpu_device = out.gpu_devices.front();
            accord_device = out.gpu_device;
        } else if (flag == "--device-vram-budgets") {
            if (!need_val(val)) return false;
            if (!parse_csv_u64_strict(val, out.device_vram_budgets, err)) {
                err = "--device-vram-budgets: " + err;
                return false;
            }
            device_vram_budgets_set = true;
        } else if (flag == "--device-splits") {
            if (!need_val(val)) return false;
            if (!parse_csv_splits_strict(val, out.device_splits, err)) {
                err = "--device-splits: " + err;
                return false;
            }
            device_splits_set = true;
        } else if (flag == "--draft-model" || flag == "--dflash2") {
            if (!need_val(val)) return false;
            out.draft_model_path = std::move(val);
            if (flag == "--dflash2") dflash2_flag_set = true;
        } else if (flag == "--draft-vocab" || flag == "--mtp-draft-vocab") {
            if (!need_val(val)) return false;
            out.draft_vocab_path = std::move(val);
        } else if (flag == "--mtp") {
            if (!need_val(val)) return false;
            if (val.empty()) {
                err = "--mtp directory must not be empty";
                return false;
            }
            out.mtp_dir = std::move(val);
        } else if (flag == "--mtp-q4") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_mtp_q4(lo)) {
                err = "invalid --mtp-q4: '" + val + "' (expected none|proj|head|all)";
                return false;
            }
            out.mtp_q4 = std::move(lo);
            mtp_q4_set = true;
        } else if (flag == "--mtp-max-t") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || (v != 0 && (v < 2 || v > 8))) {
                err = "invalid --mtp-max-t: '" + val + "' (expected 0 or 2..8)";
                return false;
            }
            out.mtp_max_t = static_cast<int32_t>(v);
            mtp_max_t_set = true;
        } else if (flag == "--draft-conf") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < 0.0 || v > 1.0) {
                err = "invalid --draft-conf: '" + val + "' (expected [0.0, 1.0])";
                return false;
            }
            out.draft_conf = v;
            out.draft_conf_set = true;
        } else if (flag == "--max-drafts") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 63) {
                err = "invalid --max-drafts: '" + val + "'";
                return false;
            }
            out.max_drafts = static_cast<int32_t>(v);
            out.max_drafts_set = true;
            if (v == 0) {
                out.enable_dflash2 = false;
                out.enable_mtp = false;
                draft_disabled_explicit = true;
            }
        } else if (flag == "--pack") {
            if (!need_val(val)) return false;
            out.pack_dir = std::move(val);
        } else if (flag == "--ple-gguf") {
            if (!need_val(val)) return false;
            if (val.empty()) {
                err = "--ple-gguf path must not be empty";
                return false;
            }
            out.ple_gguf = std::move(val);
        } else if (flag == "--draft-tap") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_draft_tap(lo)) {
                err = "invalid --draft-tap: '" + val + "' (expected auto|output|block-input)";
                return false;
            }
            out.draft_tap = std::move(lo);
        } else if (flag == "--cache-root") {
            if (!need_val(val)) return false;
            out.cache_root = std::move(val);
        } else if (flag == "--ram-keep-gib") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < 0.0) {
                err = "invalid --ram-keep-gib: '" + val + "'";
                return false;
            }
            out.ram_keep_gib = v;
            accord_ram_keep_gib = v;
            accord_ram_keep_set = true;
        } else if (flag == "--ram-keep-mib") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid --ram-keep-mib: '" + val + "'";
                return false;
            }
            out.ram_keep_gib = static_cast<double>(v) / 1024.0;
            accord_ram_keep_gib = out.ram_keep_gib;
            accord_ram_keep_set = true;
        } else if (flag == "--resident-budget-gib") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < -1.0) {
                err = "invalid --resident-budget-gib: '" + val + "'";
                return false;
            }
            out.resident_budget_gib = v;
            out.ssd_experts = (v == 0.0);
            out.memory_cap_bytes = 0;
            accord_ram_budget_gib = v;
            accord_ram_budget_set = true;
        } else if (flag == "--ram-budget-bytes" || flag == "--memory-cap-bytes") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            out.memory_cap_bytes = v;
            out.ram_budget_set = true;
            if (v == 0) {
                out.ssd_experts = true;
                out.resident_budget_gib = 0.0;
                accord_ram_budget_gib = 0.0;
            } else {
                accord_ram_budget_gib = static_cast<double>(v) / 1073741824.0;
            }
            accord_ram_budget_set = true;
        } else if (flag == "--spill-budget-bytes") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid --spill-budget-bytes: '" + val + "'";
                return false;
            }
            out.spill_budget_bytes = v;
            out.spill_budget_set = true;
        } else if (flag == "--mmap-experts") {
            out.mmap_experts = true;
        } else if (flag == "--no-mmap-experts") {
            out.mmap_experts = false;
        } else if (flag == "--ssd-experts") {
            out.ssd_experts = true;
            out.resident_budget_gib = 0.0;
            accord_ram_budget_gib = 0.0;
            accord_ram_budget_set = true;
        } else if (flag == "--no-dflash2") {
            out.enable_dflash2 = false;
        } else if (flag == "--no-draft") {
            out.enable_dflash2 = false;
            out.enable_mtp = false;
            draft_disabled_explicit = true;
        } else if (flag == "--stop-eos") {
            out.stop_eos = true;
        } else if (flag == "--no-stop-eos") {
            out.stop_eos = false;
        } else if (flag == "--eos-ids") {
            if (!need_val(val)) return false;
            if (!parse_csv_i32(val, out.eos_ids, err)) {
                err = "--eos-ids: " + err;
                return false;
            }
            out.stop_eos = true;
        } else if (flag == "--io-timeout-secs") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v > 86400u) {
                err = "invalid --io-timeout-secs: '" + val + "'";
                return false;
            }
            out.io_timeout_secs = static_cast<uint32_t>(v);
        } else if (flag == "--tap-layers") {
            if (!need_val(val)) return false;
            out.tap_layers.clear();
            if (!parse_csv_u32(val, out.tap_layers, err)) {
                err = "--tap-layers: " + err;
                return false;
            }
        } else if (flag == "--drafter") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_drafter(lo)) {
                err = "invalid --drafter: '" + val + "' (expected auto|dflash2|mtp|none|off)";
                return false;
            }
            out.drafter = lo;
            accord_drafter = lo;
            accord_drafter_set = true;
            if (lo == "none" || lo == "off") {
                out.enable_dflash2 = false;
                out.enable_mtp = false;
                draft_disabled_explicit = true;
            } else if (lo == "mtp") {
                out.enable_dflash2 = false;
                out.enable_mtp = true;
                draft_disabled_explicit = false;
            } else if (lo == "dflash2") {
                out.enable_dflash2 = true;
                out.enable_mtp = false;
                draft_disabled_explicit = false;
            }
        } else if (flag == "--draft-sha256") {
            if (!need_val(val)) return false;
            out.draft_sha256_hex = std::move(val);
        } else if (flag == "--backend") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_supported_strata_backend(lo)) {
#if defined(ACCORD_STRATA_HAVE_CUDA) && (defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906))
                err = "unsupported --backend '" + val +
                      "' for accord-engine-strata (supported: auto, cuda, hip)";
#elif defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906)
                err = "unsupported --backend '" + val +
                      "' for accord-engine-strata (supported: auto, hip)";
#else
                err = "unsupported --backend '" + val +
                      "' for accord-engine-strata (supported: auto, cuda)";
#endif
                return false;
            }
            out.backend = std::move(lo);
        } else if (flag == "--kv" || flag == "--kv-cache") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_supported_strata_kv(lo)) {
#if defined(STRATA_KV_FP8)
                err = "unsupported --kv format '" + val +
                      "' for accord-engine-strata (supported: f16, fp16, q8, q8_0, int8, fp8, k8v4, q4, q4_0, auto)";
#else
                err = "unsupported --kv format '" + val +
                      "' for accord-engine-strata (supported: f16, fp16, q8, q8_0, int8, k8v4, q4, q4_0, auto)";
#endif
                return false;
            }
            out.kv_cache = std::move(lo);
            accord_kv = out.kv_cache;
            accord_kv_set = true;
        } else if (flag == "--kv-resident") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0) {
                err = "invalid --kv-resident: '" + val + "' (expected >= 0)";
                return false;
            }
            out.kv_resident = v;
            accord_kv_resident = v;
            accord_kv_resident_set = true;
        } else if (flag == "--kv-grow") {
            out.kv_grow = true;
        } else if (flag == "--no-kv-grow") {
            out.kv_grow = false;
        } else if (flag == "--dflash-block") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 1 || v > 64) {
                err = "invalid --dflash-block: '" + val + "'";
                return false;
            }
            if (!out.max_drafts_set) {
                out.max_drafts = static_cast<int32_t>(std::clamp<int64_t>(v - 1, 1, 7));
            }
        } else if (flag == "--trace-stage") {
            if (has_inline_val) {
                bool b = false;
                if (!parse_bool_strict(inline_val, b)) {
                    err = "invalid --trace-stage: '" + inline_val + "'";
                    return false;
                }
                out.trace_stage = b;
            } else {
                out.trace_stage = true;
            }
        } else if (flag == "--trace-stage-log") {
            if (!need_val(val)) return false;
            out.trace_stage_log = std::move(val);
        } else {
            out.unknown_args.push_back(raw);
        }
    }

    // Step 1: Reject forbidden ACRD boundary flags inside raw engine_args (`-- ...`).
    for (const std::string& tok : raw_engine_args) {
        const size_t eq = tok.find('=');
        const std::string f = (eq != std::string::npos) ? tok.substr(0, eq) : tok;
        if (is_forbidden_raw_flag(f)) {
            err = "engine_args cannot override Accord-managed boundary flag '" + f + "'";
            return false;
        }
    }

    // Step 3: Apply trailing raw engine_args last-wins in Strata's own vocabulary.
    for (size_t i = 0; i < raw_engine_args.size(); ++i) {
        const std::string& raw = raw_engine_args[i];
        std::string flag = raw;
        bool has_inline_val = false;
        std::string inline_val;
        const size_t eq = raw.find('=');
        if (eq != std::string::npos && raw.rfind("--", 0) == 0) {
            flag = raw.substr(0, eq);
            inline_val = raw.substr(eq + 1);
            has_inline_val = true;
        }
        auto need_val = [&](std::string& val_out) -> bool {
            if (has_inline_val) {
                val_out = inline_val;
                return true;
            }
            if (i + 1 >= raw_engine_args.size()) {
                err = "missing value for engine arg " + flag;
                return false;
            }
            val_out = raw_engine_args[++i];
            return true;
        };

        std::string val;
        if (flag == "--vram-margin" || flag == "--vram-margin-mb" || flag == "--vram-reserve-mib") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < 0.0) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            if (accord_vram_set && std::abs(accord_vram_mib - v) > 1e-6) {
                record_override(out.overrides, "vram_margin_mib",
                                std::to_string(static_cast<int64_t>(accord_vram_mib)) + " MiB",
                                std::to_string(static_cast<int64_t>(v)) + " MiB");
            }
            out.vram_margin_mib = v;
        } else if (flag == "--ram-keep-gib" || flag == "--ram-keep-mib") {
            if (!need_val(val)) return false;
            double gib = 0.0;
            if (!parse_f64_strict(val, gib) || gib < 0.0) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            if (flag == "--ram-keep-mib") gib /= 1024.0;
            if (accord_ram_keep_set && std::abs(accord_ram_keep_gib - gib) > 1e-6) {
                record_override(out.overrides, "ram_keep_gib",
                                std::to_string(accord_ram_keep_gib) + " GiB",
                                std::to_string(gib) + " GiB");
            }
            out.ram_keep_gib = gib;
        } else if (flag == "--resident-budget-gib") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < -1.0) {
                err = "invalid --resident-budget-gib: '" + val + "'";
                return false;
            }
            if (accord_ram_budget_set && std::abs(accord_ram_budget_gib - v) > 1e-6) {
                record_override(out.overrides, "resident_budget_gib",
                                std::to_string(accord_ram_budget_gib) + " GiB",
                                std::to_string(v) + " GiB");
            }
            out.resident_budget_gib = v;
            out.ssd_experts = (v == 0.0);
            out.memory_cap_bytes = 0;
        } else if (flag == "--ram-budget-bytes" || flag == "--memory-cap-bytes") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v)) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            const double gib = static_cast<double>(v) / 1073741824.0;
            if (accord_ram_budget_set && std::abs(accord_ram_budget_gib - gib) > 1e-6) {
                record_override(out.overrides, "resident_budget_gib",
                                std::to_string(accord_ram_budget_gib) + " GiB",
                                std::to_string(gib) + " GiB");
            }
            out.memory_cap_bytes = v;
            out.ram_budget_set = true;
            out.ssd_experts = (v == 0);
            out.resident_budget_gib = (v == 0) ? 0.0 : gib;
        } else if (flag == "--ssd-experts") {
            if (accord_ram_budget_set && accord_ram_budget_gib != 0.0) {
                record_override(out.overrides, "resident_budget_gib",
                                std::to_string(accord_ram_budget_gib) + " GiB",
                                "0 GiB (ssd-experts)");
            }
            out.ssd_experts = true;
            out.resident_budget_gib = 0.0;
        } else if (flag == "--threads" || flag == "--cpu-threads" || flag == "--cpu-cores") {
            if (!need_val(val)) return false;
            int32_t t = 0;
            if (!parse_cpu_cores_spec(val, t, err)) return false;
            if (accord_threads_set && accord_threads != t) {
                record_override(out.overrides, "threads",
                                std::to_string(accord_threads), std::to_string(t));
            }
            out.threads = t;
        } else if (flag == "--kv" || flag == "--kv-cache") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_supported_strata_kv(lo)) {
#if defined(STRATA_KV_FP8)
                err = "unsupported --kv format '" + val +
                      "' for accord-engine-strata (supported: f16, fp16, q8, q8_0, int8, fp8, k8v4, q4, q4_0, auto)";
#else
                err = "unsupported --kv format '" + val +
                      "' for accord-engine-strata (supported: f16, fp16, q8, q8_0, int8, k8v4, q4, q4_0, auto)";
#endif
                return false;
            }
            if (accord_kv_set && accord_kv != lo) {
                record_override(out.overrides, "kv", accord_kv, lo);
            }
            out.kv_cache = std::move(lo);
        } else if (flag == "--kv-resident") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0) {
                err = "invalid --kv-resident: '" + val + "' (expected >= 0)";
                return false;
            }
            if (accord_kv_resident_set && accord_kv_resident != v) {
                record_override(out.overrides, "kv_resident",
                                std::to_string(accord_kv_resident), std::to_string(v));
            }
            out.kv_resident = v;
        } else if (flag == "--kv-grow") {
            out.kv_grow = true;
        } else if (flag == "--no-kv-grow") {
            out.kv_grow = false;
        } else if (flag == "--max-chunk") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v < 1 || v > (1u << 20)) {
                err = "invalid --max-chunk: '" + val + "'";
                return false;
            }
            if (accord_max_chunk_set && accord_max_chunk != static_cast<uint32_t>(v)) {
                record_override(out.overrides, "max_chunk",
                                std::to_string(accord_max_chunk), std::to_string(v));
            }
            out.max_chunk = static_cast<uint32_t>(v);
        } else if (flag == "--max-window") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v < 1 || v > 64) {
                err = "invalid --max-window: '" + val + "'";
                return false;
            }
            if (accord_max_window_set && accord_max_window != static_cast<uint32_t>(v)) {
                record_override(out.overrides, "max_window",
                                std::to_string(accord_max_window), std::to_string(v));
            }
            out.max_window = static_cast<uint32_t>(v);
        } else if (flag == "--max-context" || flag == "--ctx") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 64 || v > (1 << 24)) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            if (accord_ctx_set && accord_ctx != static_cast<int32_t>(v)) {
                record_override(out.overrides, "ctx",
                                std::to_string(accord_ctx), std::to_string(v),
                                "Gateway --ctx may differ");
            }
            out.max_context = static_cast<int32_t>(v);
        } else if (flag == "--gpu-device" || flag == "--device" || flag == "--gpu") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 255) {
                err = "invalid " + flag + ": '" + val + "'";
                return false;
            }
            if (out.gpu_devices.size() > 1) {
                err = "engine_args cannot override " + flag + " when multi-device --devices is active";
                return false;
            }
            if (accord_device != static_cast<int32_t>(v)) {
                record_override(out.overrides, "device",
                                std::to_string(accord_device), std::to_string(v));
            }
            out.gpu_device = static_cast<int32_t>(v);
            if (!out.gpu_devices.empty()) {
                out.gpu_devices[0] = out.gpu_device;
            }
        } else if (flag == "--pack") {
            if (!need_val(val)) return false;
            out.pack_dir = std::move(val);
        } else if (flag == "--ple-gguf") {
            if (!need_val(val)) return false;
            if (val.empty()) {
                err = "--ple-gguf path must not be empty";
                return false;
            }
            out.ple_gguf = std::move(val);
        } else if (flag == "--draft-tap") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_draft_tap(lo)) {
                err = "invalid --draft-tap: '" + val + "' (expected auto|output|block-input)";
                return false;
            }
            out.draft_tap = std::move(lo);
        } else if (flag == "--cache-root") {
            if (!need_val(val)) return false;
            out.cache_root = std::move(val);
        } else if (flag == "--draft-model" || flag == "--dflash2") {
            if (!need_val(val)) return false;
            out.draft_model_path = std::move(val);
            if (flag == "--dflash2") dflash2_flag_set = true;
        } else if (flag == "--draft-vocab" || flag == "--mtp-draft-vocab") {
            if (!need_val(val)) return false;
            out.draft_vocab_path = std::move(val);
        } else if (flag == "--mtp") {
            if (!need_val(val)) return false;
            if (val.empty()) {
                err = "--mtp directory must not be empty";
                return false;
            }
            out.mtp_dir = std::move(val);
        } else if (flag == "--mtp-q4") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_mtp_q4(lo)) {
                err = "invalid --mtp-q4: '" + val + "' (expected none|proj|head|all)";
                return false;
            }
            out.mtp_q4 = std::move(lo);
            mtp_q4_set = true;
        } else if (flag == "--mtp-max-t") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || (v != 0 && (v < 2 || v > 8))) {
                err = "invalid --mtp-max-t: '" + val + "' (expected 0 or 2..8)";
                return false;
            }
            out.mtp_max_t = static_cast<int32_t>(v);
            mtp_max_t_set = true;
        } else if (flag == "--draft-conf") {
            if (!need_val(val)) return false;
            double v = 0.0;
            if (!parse_f64_strict(val, v) || v < 0.0 || v > 1.0) {
                err = "invalid --draft-conf: '" + val + "' (expected [0.0, 1.0])";
                return false;
            }
            out.draft_conf = v;
            out.draft_conf_set = true;
        } else if (flag == "--max-drafts") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 0 || v > 63) {
                err = "invalid --max-drafts: '" + val + "'";
                return false;
            }
            out.max_drafts = static_cast<int32_t>(v);
            out.max_drafts_set = true;
            if (v == 0) {
                out.enable_dflash2 = false;
                out.enable_mtp = false;
                draft_disabled_explicit = true;
            }
        } else if (flag == "--dflash-block") {
            if (!need_val(val)) return false;
            int64_t v = 0;
            if (!parse_i64_strict(val, v) || v < 1 || v > 64) {
                err = "invalid --dflash-block: '" + val + "'";
                return false;
            }
            if (!out.max_drafts_set) {
                out.max_drafts = static_cast<int32_t>(std::clamp<int64_t>(v - 1, 1, 7));
            }
        } else if (flag == "--drafter") {
            if (!need_val(val)) return false;
            std::string lo = to_lower_ascii(val);
            if (!is_valid_drafter(lo)) {
                err = "invalid --drafter: '" + val + "' (expected auto|dflash2|mtp|none|off)";
                return false;
            }
            if (accord_drafter_set && accord_drafter != lo) {
                record_override(out.overrides, "drafter", accord_drafter, lo);
            }
            out.drafter = lo;
            if (lo == "none" || lo == "off") {
                out.enable_dflash2 = false;
                out.enable_mtp = false;
                draft_disabled_explicit = true;
            } else if (lo == "mtp") {
                out.enable_dflash2 = false;
                out.enable_mtp = true;
                dflash2_flag_set = false;
                draft_disabled_explicit = false;
            } else if (lo == "dflash2") {
                out.enable_dflash2 = true;
                out.enable_mtp = false;
                draft_disabled_explicit = false;
            }
        } else if (flag == "--no-dflash2") {
            out.enable_dflash2 = false;
        } else if (flag == "--no-draft") {
            out.enable_dflash2 = false;
            out.enable_mtp = false;
            draft_disabled_explicit = true;
        } else if (flag == "--mmap-experts") {
            out.mmap_experts = true;
        } else if (flag == "--no-mmap-experts") {
            out.mmap_experts = false;
        } else if (flag == "--stop-eos") {
            out.stop_eos = true;
        } else if (flag == "--no-stop-eos") {
            out.stop_eos = false;
        } else if (flag == "--eos-ids") {
            if (!need_val(val)) return false;
            if (!parse_csv_i32(val, out.eos_ids, err)) {
                err = "--eos-ids: " + err;
                return false;
            }
            out.stop_eos = true;
        } else if (flag == "--io-timeout-secs") {
            if (!need_val(val)) return false;
            uint64_t v = 0;
            if (!parse_u64_strict(val, v) || v > 86400u) {
                err = "invalid --io-timeout-secs: '" + val + "'";
                return false;
            }
            out.io_timeout_secs = static_cast<uint32_t>(v);
        } else if (flag == "--trace-stage") {
            if (has_inline_val) {
                bool b = false;
                if (!parse_bool_strict(inline_val, b)) {
                    err = "invalid --trace-stage: '" + inline_val + "'";
                    return false;
                }
                out.trace_stage = b;
            } else {
                out.trace_stage = true;
            }
        } else if (flag == "--trace-stage-log") {
            if (!need_val(val)) return false;
            out.trace_stage_log = std::move(val);
        } else {
            err = "unknown accord-engine-strata argument '" + raw + "' in engine_args";
            return false;
        }
    }

    if (!resolve_draft_conf(out.draft_conf_set, out.draft_conf,
                            std::getenv("STRATA_DRAFT_CONF"), out.draft_conf, err)) {
        return false;
    }

    // Drafter mutual-exclusion & option validation.
    if (out.drafter == "mtp") {
        if (draft_disabled_explicit) {
            out.enable_mtp = false;
            out.enable_dflash2 = false;
        } else {
            out.enable_mtp = true;
            out.enable_dflash2 = false;
            if (dflash2_flag_set) {
                err = "--dflash2 cannot be combined with --drafter mtp";
                return false;
            }
            if (out.mtp_dir.empty() && out.draft_model_path.empty() &&
                strata::core::kCompiledGeometry.n_mtp_layers <= 0) {
                err = "--drafter mtp requires --mtp <rt_dir> (or --draft-model <mtp.gguf>)";
                return false;
            }
        }
    } else if (out.drafter == "dflash2") {
        out.enable_mtp = false;
        if (!out.mtp_dir.empty()) {
            err = "--mtp cannot be combined with --drafter dflash2";
            return false;
        }
        if ((mtp_q4_set && out.mtp_q4 != "none") || (mtp_max_t_set && out.mtp_max_t > 0)) {
            err = "--mtp-q4 / --mtp-max-t cannot be combined with --drafter dflash2";
            return false;
        }
    } else if (out.drafter == "none" || out.drafter == "off") {
        out.enable_dflash2 = false;
        out.enable_mtp = false;
    } else {
        // drafter == "auto"
        if (!out.mtp_dir.empty() && !out.draft_model_path.empty()) {
            err = "cannot combine --mtp and --dflash2/--draft-model when --drafter=auto; "
                  "specify --drafter mtp or --drafter dflash2";
            return false;
        }
        if (!out.mtp_dir.empty() && !draft_disabled_explicit) {
            out.enable_mtp = true;
            out.enable_dflash2 = false;
        } else if (((mtp_q4_set && out.mtp_q4 != "none") || (mtp_max_t_set && out.mtp_max_t > 0)) &&
                   out.mtp_dir.empty()) {
            err = "--mtp-q4 / --mtp-max-t require --mtp <rt_dir>";
            return false;
        }
    }

    if (out.end_layer_set && out.end_layer <= out.first_layer) {
        err = "--end-layer (" + std::to_string(out.end_layer) +
              ") must be greater than --first-layer (" + std::to_string(out.first_layer) + ")";
        return false;
    }
    if (out.head_output) {
        if (out.first_layer != 0) {
            err = "--head-output requires --first-layer 0 (got " + std::to_string(out.first_layer) + ")";
            return false;
        }
        if (out.role_set && out.role != kRoleHead) {
            err = "--head-output requires --role head (rejected on middle/tail stages)";
            return false;
        }
    }

    const size_t n_dev = out.gpu_devices.empty() ? 1u : out.gpu_devices.size();
    if (device_vram_budgets_set && out.device_vram_budgets.size() != n_dev) {
        err = "--device-vram-budgets count (" + std::to_string(out.device_vram_budgets.size()) +
              ") must match device count (" + std::to_string(n_dev) + ")";
        return false;
    }
    if (device_splits_set) {
        if (n_dev < 2 || out.device_splits.size() != n_dev - 1) {
            err = "--device-splits count (" + std::to_string(out.device_splits.size()) +
                  ") must equal devices.size() - 1 for multi-device runs (devices=" +
                  std::to_string(n_dev) + ")";
            return false;
        }
        for (size_t i = 1; i < out.device_splits.size(); ++i) {
            if (out.device_splits[i] <= out.device_splits[i - 1]) {
                err = "--device-splits must be strictly increasing (" +
                      std::to_string(out.device_splits[i - 1]) + " >= " +
                      std::to_string(out.device_splits[i]) + ")";
                return false;
            }
        }
        if (out.device_splits.front() <= out.first_layer) {
            err = "--device-splits first boundary (" + std::to_string(out.device_splits.front()) +
                  ") must be greater than --first-layer (" + std::to_string(out.first_layer) + ")";
            return false;
        }
        if (out.end_layer_set && out.device_splits.back() >= out.end_layer) {
            err = "--device-splits last boundary (" + std::to_string(out.device_splits.back()) +
                  ") must be less than --end-layer (" + std::to_string(out.end_layer) + ")";
            return false;
        }
    }
    if (out.end_layer_set && n_dev > static_cast<size_t>(out.end_layer - out.first_layer)) {
        err = "device count (" + std::to_string(n_dev) + ") exceeds stage layer count (" +
              std::to_string(out.end_layer - out.first_layer) + ")";
        return false;
    }

    const double eff_res = resolve_effective_resident_budget_gib(
        out.ssd_experts, out.resident_budget_gib, out.memory_cap_bytes);
    std::ostringstream oss;
    oss << "[accord-wrapper:strata] box=(vram_reserve="
        << (accord_vram_set ? (std::to_string(static_cast<int64_t>(accord_vram_mib)) + "MiB") : "auto")
        << ", ram_budget="
        << (out.ram_budget_set ? (std::to_string(out.memory_cap_bytes) + "B") : "auto")
        << ", ram_keep="
        << (accord_ram_keep_set ? (std::to_string(accord_ram_keep_gib) + "GiB") : "auto")
        << ", spill="
        << (out.spill_budget_set ? (std::to_string(out.spill_budget_bytes) + "B") : "auto")
        << ", cpu_cores="
        << (!out.cpu_cores_spec.empty() ? out.cpu_cores_spec : "auto")
        << ") overrides=" << out.overrides.size()
        << " -> effective=(";
    if (out.gpu_devices.size() > 1) {
        oss << "devs=";
        for (size_t i = 0; i < out.gpu_devices.size(); ++i) {
            if (i > 0) oss << ",";
            oss << out.gpu_devices[i];
        }
        oss << ", splits=";
        if (out.device_splits.empty()) {
            oss << "auto";
        } else {
            for (size_t i = 0; i < out.device_splits.size(); ++i) {
                if (i > 0) oss << ",";
                oss << out.device_splits[i];
            }
        }
    } else {
        oss << "dev=" << out.gpu_device;
    }
    oss << ", vram_margin=" << static_cast<int64_t>(out.vram_margin_mib) << "MiB"
        << ", ram_keep=" << out.ram_keep_gib << "GiB"
        << ", resident_budget=" << eff_res << "GiB"
        << ", threads=" << out.threads
        << ", kv=" << (out.kv_cache.empty() ? "default" : out.kv_cache);
    if (out.kv_resident > 0) {
        oss << ", kv_resident=" << out.kv_resident;
    }
    if (out.kv_grow) {
        oss << ", kv_grow=on";
    }
    oss << ", ctx=" << out.max_context
        << ", max_chunk=" << out.max_chunk
        << ", max_window=" << out.max_window
        << ", dflash2=" << (out.enable_dflash2 ? "on" : "off");
    if (out.enable_mtp) {
        oss << ", mtp=on(q4=" << out.mtp_q4 << ",max_t="
            << (out.mtp_max_t > 0 ? std::to_string(out.mtp_max_t) : std::string("auto")) << ")";
    }
    if (out.head_output) {
        oss << ", head_output=on";
    }
    oss << ")";
    out.summary_line = oss.str();

    return true;
}

} // namespace strata::accord

#ifdef ACCORD_STRATA_CLI_CAPS_TEST_MAIN
#include <iostream>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_capabilities_json() {
    const std::string j = strata::accord::capabilities_json();
    CHECK(j.find("\"plugin\": \"accord-engine-strata\"") != std::string::npos);
    CHECK(j.find("\"protocol\": \"acrd-0.6\"") != std::string::npos);
    CHECK(j.find(std::string("\"geometry\": \"") + strata::core::kGeometryName + "\"") != std::string::npos);
    CHECK(j.find("\"backends\": [") != std::string::npos);
#if defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906)
    CHECK(j.find("\"multi_device_backends\": []") != std::string::npos);
#else
    CHECK(j.find("\"multi_device_backends\": [\"cuda\"]") != std::string::npos);
#endif
    CHECK(j.find("\"roles\": [\"head\", \"stage\", \"tail\"]") != std::string::npos);
    CHECK(j.find("\"architectures\": [\"qwen4exp\"]") != std::string::npos);
    CHECK(j.find("\"drafters\": [\"dflash2\", \"mtp\", \"none\"]") != std::string::npos);
    CHECK(j.find("\"modalities\": [\"text\"]") != std::string::npos);
    CHECK(j.find("\"virtual_slice\": true") != std::string::npos);
    CHECK(j.find("\"head_output\": true") != std::string::npos);
}

void test_probe_json() {
    const std::string j = strata::accord::probe_json();
    CHECK(j.find("\"schema_version\": 1") != std::string::npos);
    CHECK(j.find("\"os\": \"") != std::string::npos);
    CHECK(j.find("\"cpu\": {") != std::string::npos);
    CHECK(j.find("\"devices\": [") != std::string::npos);
}

void test_capability_bitmasks() {
    using namespace strata::accord;
    // Single-stage [0..48) with DFlash2 + tokenizer
    const uint64_t single_df2 = compute_stage_capabilities(true, true, true, true);
    CHECK((single_df2 & kCapVirtualSlice) != 0);
    CHECK((single_df2 & kCapNoHiddenOut) != 0);
    CHECK((single_df2 & kCapInPlaceHeadEmbed) != 0);
    CHECK((single_df2 & kCapOutputHead) != 0);
    CHECK((single_df2 & kCapStageOutputStep) != 0);
    CHECK((single_df2 & kCapNativeDraft) != 0);
    CHECK((single_df2 & kCapTokenizer) != 0);

    // Head [0..8) even if has_dflash2=true must NEVER advertise OUTPUT_HEAD/STAGE_OUTPUT_STEP/NATIVE_DRAFT
    const uint64_t head = compute_stage_capabilities(true, false, true, true);
    CHECK((head & kCapInPlaceHeadEmbed) != 0);
    CHECK((head & kCapOutputHead) == 0);
    CHECK((head & kCapStageOutputStep) == 0);
    CHECK((head & kCapNativeDraft) == 0);
    CHECK((head & kCapVirtualSlice) != 0);

    // Middle stage [8..24)
    const uint64_t mid = compute_stage_capabilities(false, false, false, false);
    CHECK(mid == (kCapVirtualSlice | kCapNoHiddenOut));

    // Tail [8..48) without DFlash2 must NOT advertise NATIVE_DRAFT
    const uint64_t tail_no_df2 = compute_stage_capabilities(false, true, false, true);
    CHECK((tail_no_df2 & kCapInPlaceHeadEmbed) == 0);
    CHECK((tail_no_df2 & kCapOutputHead) != 0);
    CHECK((tail_no_df2 & kCapStageOutputStep) != 0);
    CHECK((tail_no_df2 & kCapNativeDraft) == 0);
    CHECK((tail_no_df2 & kCapTokenizer) != 0);

    // Tail [8..48) with DFlash2
    const uint64_t tail_df2 = compute_stage_capabilities(false, true, true, true);
    CHECK((tail_df2 & kCapInPlaceHeadEmbed) == 0);
    CHECK((tail_df2 & kCapNativeDraft) != 0);

    // HeadOutput Stage 0 [0..16) with drafter advertises BOTH head embed and output/step/draft caps
    const uint64_t ho_df2 = compute_stage_capabilities(true, false, true, true, true);
    CHECK((ho_df2 & kCapInPlaceHeadEmbed) != 0);
    CHECK((ho_df2 & kCapOutputHead) != 0);
    CHECK((ho_df2 & kCapStageOutputStep) != 0);
    CHECK((ho_df2 & kCapNativeDraft) != 0);
    CHECK((ho_df2 & kCapTokenizer) != 0);
    CHECK((ho_df2 & kCapNoHiddenOut) != 0);
    CHECK((ho_df2 & kCapVirtualSlice) != 0);

    // HeadOutput Stage 0 [0..16) without drafter must NOT advertise NATIVE_DRAFT
    const uint64_t ho_nodraft = compute_stage_capabilities(true, false, false, true, true);
    CHECK((ho_nodraft & kCapInPlaceHeadEmbed) != 0);
    CHECK((ho_nodraft & kCapOutputHead) != 0);
    CHECK((ho_nodraft & kCapStageOutputStep) != 0);
    CHECK((ho_nodraft & kCapNativeDraft) == 0);

    // Non-first stage ignores head_output=true and stays non-output
    const uint64_t mid_ho = compute_stage_capabilities(false, false, true, false, true);
    CHECK(mid_ho == (kCapVirtualSlice | kCapNoHiddenOut));
}

void test_cli_parsing() {
    using namespace strata::accord;
    const std::string hex_a(64, 'a');
    const std::string hex_b(64, 'f');

    // Full `accord up` + strata flags
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--listen", "tcp://127.0.0.1:41234",
            "--worker-id", "host_main.stage_1",
            "--stage-id", "1",
            "--role", "tail",
            "--slice", "models/qwen38.gguf",
            "--first-layer", "8",
            "--end-layer", "48",
            "--ctx", "32768",
            "--max-chunk", "1024",
            "--max-window", "8",
            "--wire-quant", "bf16",
            "--plan-epoch", "42",
            "--manifest-id", hex_a.c_str(),
            "--slice-sha256", hex_b.c_str(),
            "--threads", "18",
            "--vram-margin", "2048",
            "--gpu-device", "0",
            "--dflash2", "models/dflash2.gguf",
            "--draft-conf", "0.40",
            "--max-drafts", "6",
            "--pack", "packs/qwen38",
            "--ram-keep-gib", "14.5",
            "--resident-budget-gib", "24.0",
            "--no-mmap-experts",
            "--stop-eos",
            "--eos-ids", "248044,248046",
            "--tap-layers", "15,25,35,45",
            "--io-timeout-secs", "900",
            "--backend", "cuda",
            "--kv", "q8_0",
            "--trace-stage",
            "--unknown-future-flag",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.action == CliAction::kRunWorker);
        CHECK(opt.listen_addr == "127.0.0.1:41234");
        CHECK(opt.worker_id == "host_main.stage_1");
        CHECK(opt.stage_id == 1);
        CHECK(opt.role == kRoleTail);
        CHECK(opt.role_set);
        CHECK(opt.model_path == "models/qwen38.gguf");
        CHECK(opt.first_layer == 8);
        CHECK(opt.end_layer == 48);
        CHECK(opt.end_layer_set);
        CHECK(opt.max_context == 32768);
        CHECK(opt.max_chunk == 1024);
        CHECK(opt.max_window == 8);
        CHECK(opt.wire_quant == kDTypeBF16);
        CHECK(opt.plan_epoch == 42);
        CHECK(opt.manifest_id_hex == hex_a);
        CHECK(opt.slice_sha256_hex == hex_b);
        CHECK(opt.threads == 18);
        CHECK(std::abs(opt.vram_margin_mib - 2048.0) < 1e-6);
        CHECK(opt.gpu_device == 0);
        CHECK(opt.draft_model_path == "models/dflash2.gguf");
        CHECK(std::abs(opt.draft_conf - 0.40) < 1e-6);
        CHECK(opt.max_drafts == 6);
        CHECK(opt.pack_dir == "packs/qwen38");
        CHECK(std::abs(opt.ram_keep_gib - 14.5) < 1e-6);
        CHECK(std::abs(opt.resident_budget_gib - 24.0) < 1e-6);
        CHECK(!opt.mmap_experts);
        CHECK(!opt.ssd_experts);
        CHECK(opt.enable_dflash2);
        CHECK(opt.stop_eos);
        CHECK(opt.eos_ids.size() == 2 && opt.eos_ids[0] == 248044 && opt.eos_ids[1] == 248046);
        CHECK(opt.tap_layers.size() == 4 && opt.tap_layers[0] == 15 && opt.tap_layers[3] == 45);
        CHECK(opt.io_timeout_secs == 900);
        CHECK(opt.trace_stage);
        CHECK(opt.unknown_args.size() == 1 && opt.unknown_args[0] == "--unknown-future-flag");
    }

    // --ssd-experts, --no-dflash2, --mmap-experts, --flag=value syntax
    {
        const char* argv[] = {
            "accord-engine-strata",
            "--model=m.gguf",
            "--max-context=8192",
            "--ssd-experts",
            "--mmap-experts",
            "--no-dflash2",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.model_path == "m.gguf");
        CHECK(opt.max_context == 8192);
        CHECK(opt.ssd_experts);
        CHECK(opt.resident_budget_gib == 0.0);
        CHECK(opt.mmap_experts);
        CHECK(!opt.enable_dflash2);
    }

    // --accord-capabilities short-circuit
    {
        const char* argv[] = {"accord-engine-strata", "--accord-capabilities"};
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(2, argv, opt, err));
        CHECK(opt.action == CliAction::kPrintCapabilities);
    }

    // Invalid end-layer <= first-layer rejected
    {
        const char* argv[] = {
            "accord-engine-strata", "--model", "m.gguf", "--first-layer", "16", "--end-layer", "8"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }

    // Invalid manifest-id hex rejected
    {
        const char* argv[] = {
            "accord-engine-strata", "--model", "m.gguf", "--manifest-id", "not-hex"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }

    // Unified ResourceBox + trailing `-- <engine_args...>` override + virtual slice + pure VRAM 0
    {
        const char* argv[] = {
            "accord-engine-strata",
            "accord-worker",
            "--model", "m.gguf",
            "--slice-sha256", "virtual",
            "--first-layer", "8",
            "--end-layer", "48",
            "--ctx", "16384",
            "--kv", "q8",
            "--vram-reserve-mib", "1728",
            "--ram-keep-mib", "10240",
            "--ram-budget-bytes", "0",
            "--spill-budget-bytes", "0",
            "--cpu-cores", "0-15",
            "--",
            "--vram-margin", "2048",
            "--draft-conf", "0.75",
            "--threads", "12",
            "--ctx", "32768",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.virtual_slice);
        CHECK(opt.slice_sha256_hex.empty());
        CHECK(opt.ssd_experts);
        CHECK(opt.resident_budget_gib == 0.0);
        CHECK(std::abs(opt.ram_keep_gib - 10.0) < 1e-6);
        CHECK(std::abs(opt.vram_margin_mib - 2048.0) < 1e-6);
        CHECK(opt.threads == 12);
        CHECK(opt.max_context == 32768);
        CHECK(std::abs(opt.draft_conf - 0.75) < 1e-6);
        CHECK(opt.overrides.size() == 3);
        CHECK(opt.summary_line.find("[accord-wrapper:strata]") != std::string::npos);
    }

    // Raw `--resident-budget-gib` overriding `--ram-budget-bytes 0` (pure VRAM -> 16 GiB) and restoring auto (-1)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--ram-budget-bytes", "0", "--", "--resident-budget-gib", "16.0"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!opt.ssd_experts);
        CHECK(std::abs(resolve_effective_resident_budget_gib(
                  opt.ssd_experts, opt.resident_budget_gib, opt.memory_cap_bytes) - 16.0) < 1e-6);
        CHECK(opt.overrides.size() == 1);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--ram-budget-bytes", "25769803776", "--", "--resident-budget-gib", "-1"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!opt.ssd_experts);
        CHECK(resolve_effective_resident_budget_gib(
                  opt.ssd_experts, opt.resident_budget_gib, opt.memory_cap_bytes) < 0.0);
        CHECK(opt.overrides.size() == 1);
    }

    // Forbidden boundary flag inside `-- <engine_args...>` rejected
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--", "--first-layer", "2"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("cannot override Accord-managed boundary flag") != std::string::npos);
    }

    // Unknown flag inside `-- <engine_args...>` rejected (typo protection)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--", "--typo-flag", "1"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("unknown accord-engine-strata argument") != std::string::npos);
    }

    // --ple-gguf, --draft-tap, and --kv fp8 (gated by STRATA_KV_FP8)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--ple-gguf", "models/ple.gguf",
            "--draft-tap", "block-input",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.ple_gguf == "models/ple.gguf");
        CHECK(opt.draft_tap == "block-input");
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf", "--", "--ple-gguf", "models/ple2.gguf", "--draft-tap", "output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.ple_gguf == "models/ple2.gguf");
        CHECK(opt.draft_tap == "output");
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--ple-gguf", ""
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--draft-tap", "bogus"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--kv", "fp8"
        };
        WorkerCliOptions opt;
        std::string err;
        const bool ok = parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err);
#if defined(STRATA_KV_FP8)
        CHECK(ok);
        CHECK(opt.kv_cache == "fp8");
#else
        CHECK(!ok);
        CHECK(!err.empty());
#endif
    }

    // --kv k8v4 / q4 / q4_0, --kv-resident, --kv-grow / --no-kv-grow
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv", "k8v4", "--kv-resident", "24576",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.kv_cache == "k8v4");
        CHECK(opt.kv_resident == 24576);
        CHECK(!opt.kv_grow);
        CHECK(opt.summary_line.find("kv=k8v4") != std::string::npos);
        CHECK(opt.summary_line.find("kv_resident=24576") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv", "q4", "--kv-resident", "20480", "--",
            "--kv", "q4_0", "--kv-resident", "32768", "--kv-grow",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.kv_cache == "q4_0");
        CHECK(opt.kv_resident == 32768);
        CHECK(opt.kv_grow);
        CHECK(opt.overrides.size() == 2);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv-grow", "--", "--no-kv-grow",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!opt.kv_grow);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv-resident", "-1",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--kv", "k4v8",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }

    // --head-output valid on Stage 0 [0..16)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "head", "--first-layer", "0", "--end-layer", "16", "--head-output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.head_output);
        CHECK(opt.summary_line.find("head_output=on") != std::string::npos);
    }

    // --role stage on final layers [20..48) in HeadOutput mode parses cleanly with head_output=false
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "stage", "--first-layer", "20", "--end-layer", "48",
            "--tap-layers", "25,35,45",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.role_set && opt.role == kRoleStage);
        CHECK(!opt.head_output);
        CHECK(opt.first_layer == 20 && opt.end_layer == 48);
        CHECK((opt.tap_layers == std::vector<uint32_t>{25, 35, 45}));
    }

    // --head-output rejected on non-zero first_layer, middle/tail roles, and raw `--` overrides
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--first-layer", "8", "--end-layer", "48", "--head-output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("--head-output") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "tail", "--first-layer", "0", "--end-layer", "16", "--head-output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("--head-output") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "stage", "--first-layer", "0", "--end-layer", "16", "--head-output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("--head-output") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--", "--head-output",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("cannot override Accord-managed boundary flag") != std::string::npos);
    }
}

void test_multi_device_cli() {
    using namespace strata::accord;

    // 1. Valid 2-GPU coalesced args with auto-split (no --device-splits)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "0",
            "--end-layer", "48",
            "--device", "0",
            "--devices", "0,1",
            "--device-vram-budgets", "12884901888,16106127360",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.empty());
        CHECK(opt.gpu_device == 0);
        CHECK((opt.gpu_devices == std::vector<int32_t>{0, 1}));
        CHECK((effective_gpu_devices(opt) == std::vector<int32_t>{0, 1}));
        CHECK((opt.device_vram_budgets == std::vector<uint64_t>{12884901888ull, 16106127360ull}));
        CHECK(opt.device_splits.empty());
        CHECK(opt.summary_line.find("devs=0,1") != std::string::npos);
        CHECK(opt.summary_line.find("splits=auto") != std::string::npos);
    }

    // 2. Valid 2-GPU coalesced args with non-ascending device IDs (ascending layer order: dev 1 then dev 0) + manual split
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "48",
            "--device", "1",
            "--devices", "1,0",
            "--device-vram-budgets", "12000000000,16000000000",
            "--device-splits", "22",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.gpu_device == 1);
        CHECK((opt.gpu_devices == std::vector<int32_t>{1, 0}));
        CHECK((opt.device_splits == std::vector<int32_t>{22}));
        CHECK(opt.summary_line.find("devs=1,0") != std::string::npos);
        CHECK(opt.summary_line.find("splits=22") != std::string::npos);
    }

    // 3. Valid 3-GPU coalesced args with 2 manual splits
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--first-layer", "8",
            "--end-layer", "48",
            "--devices", "2,0,1",
            "--device-vram-budgets", "8000000000,12000000000,16000000000",
            "--device-splits", "18,32",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK((opt.gpu_devices == std::vector<int32_t>{2, 0, 1}));
        CHECK((opt.device_splits == std::vector<int32_t>{18, 32}));
    }

    // 4. Single device via --devices 1 + single budget stays single-device compatible
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker",
            "--model", "m.gguf",
            "--devices", "1",
            "--device-vram-budgets", "14000000000",
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.gpu_device == 1);
        CHECK((effective_gpu_devices(opt) == std::vector<int32_t>{1}));
        CHECK(opt.summary_line.find("dev=1") != std::string::npos);
    }

    // 5. Reject malformed / duplicate --devices
    const char* bad_devices[] = {"", "0,", ",1", "0,,1", "-1,0", "0,abc", "0,256", "0, 1", "0,0", "1,0,1"};
    for (const char* bd : bad_devices) {
        const char* argv[] = {"accord-engine-strata", "accord-worker", "--model", "m.gguf", "--devices", bd};
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }

    // 6. Reject mismatched --device-vram-budgets count or malformed entries
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--device-vram-budgets", "12000000000"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--device-vram-budgets", "12000000000,16000000000,8000000000"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--device", "0", "--device-vram-budgets", "12000000000,16000000000"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--device-vram-budgets", "12000000000,-1"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }

    // 7. Reject invalid --device-splits (wrong count, single device, unsorted, duplicate, out-of-range)
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--device", "0", "--first-layer", "0", "--end-layer", "48", "--device-splits", "24"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--first-layer", "0", "--end-layer", "48", "--device-splits", "16,32"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1,2", "--first-layer", "0", "--end-layer", "48", "--device-splits", "24,24"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1,2", "--first-layer", "0", "--end-layer", "48", "--device-splits", "30,20"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--first-layer", "8", "--end-layer", "48", "--device-splits", "8"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--first-layer", "0", "--end-layer", "48", "--device-splits", "48"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1,2", "--first-layer", "0", "--end-layer", "2"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }

    // 8. Reject forbidden multi-device boundary flags in raw `-- <engine_args...>`
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf", "--", "--devices", "0,1"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("cannot override Accord-managed boundary flag") != std::string::npos);
    }
    {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--devices", "0,1", "--", "--device", "0"
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
}

void test_hex32() {
    uint8_t out[32] = {};
    CHECK(strata::accord::parse_hex32(
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", out));
    CHECK(out[0] == 0x00 && out[15] == 0x0f && out[31] == 0x1f);
    CHECK(!strata::accord::parse_hex32("short", out));
    CHECK(!strata::accord::parse_hex32(std::string(64, 'g'), out));
}

void test_thinking_suffix_and_budget() {
    using namespace strata::accord;
    // unset/null (-1) and off (0) both emit a closed empty think block
    CHECK(format_im_thinking_suffix(-1, true, true, true) == "<think>\n\n</think>\n\n");
    CHECK(format_im_thinking_suffix(0, true, true, true) == "<think>\n\n</think>\n\n");
    // Explicit enable_thinking=true (1) opens <think>\n
    CHECK(format_im_thinking_suffix(1, true, true, true) == "<think>\n");
    // Without think template or think tokens -> empty suffix
    CHECK(format_im_thinking_suffix(-1, false, true, true).empty());
    CHECK(format_im_thinking_suffix(0, true, true, false).empty());
    CHECK(format_im_thinking_suffix(1, true, false, true).empty());

    // --memory-cap-bytes forwarding and precedence
    CHECK(resolve_effective_resident_budget_gib(true, -1.0, 24ull << 30) == 0.0);
    CHECK(std::abs(resolve_effective_resident_budget_gib(false, 16.0, 24ull << 30) - 16.0) < 1e-9);
    CHECK(std::abs(resolve_effective_resident_budget_gib(false, -1.0, 24ull << 30) - 24.0) < 1e-9);
    CHECK(resolve_effective_resident_budget_gib(false, -1.0, 0) < 0.0);
}

void test_inline_bool_and_backend_validation() {
    using namespace strata::accord;

    // 1. Strict inline bool parsing for --virtual-slice, --head-output, and --trace-stage (outer & inner).
    for (const char* tval : {"true", "1", "on", "yes", "TRUE", "Yes"}) {
        const std::string vs = std::string("--virtual-slice=") + tval;
        const std::string ho = std::string("--head-output=") + tval;
        const std::string ts = std::string("--trace-stage=") + tval;
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "head", "--first-layer", "0", "--end-layer", "16",
            vs.c_str(), ho.c_str(), ts.c_str(),
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(opt.virtual_slice && opt.head_output && opt.trace_stage);
    }
    for (const char* fval : {"false", "0", "off", "no", "FALSE", "Off"}) {
        const std::string vs = std::string("--virtual-slice=") + fval;
        const std::string ho = std::string("--head-output=") + fval;
        const std::string ts = std::string("--trace-stage=") + fval;
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--role", "tail", "--first-layer", "16", "--end-layer", "48",
            vs.c_str(), ho.c_str(), "--trace-stage", "--", ts.c_str(),
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!opt.virtual_slice && !opt.head_output && !opt.trace_stage);
    }
    for (const char* bad_flag : {
             "--virtual-slice=maybe", "--virtual-slice=",
             "--head-output=2", "--head-output=bogus",
             "--trace-stage=nope", "--trace-stage=",
         }) {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            bad_flag,
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }
    for (const char* bad_inner : {"--trace-stage=maybe", "--trace-stage=2"}) {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--", bad_inner,
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(!err.empty());
    }

    // 2. --backend validation accepts "", "auto", and compiled backend(s); rejects unsupported backends.
    for (const char* ok_be : {
             "", "auto", "AUTO",
#if defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906)
             "hip", "HIP",
#endif
#if defined(ACCORD_STRATA_HAVE_CUDA) || (!defined(ACCORD_STRATA_HAVE_HIP) && !defined(ACCORD_STRATA_HIP_GFX906))
             "cuda", "CUDA",
#endif
         }) {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--backend", ok_be,
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
    }
    for (const char* bad_be : {
             "cpu", "vulkan", "metal", "opencl", "hexagon", "bogus",
#if !defined(ACCORD_STRATA_HAVE_HIP) && !defined(ACCORD_STRATA_HIP_GFX906)
             "hip",
#endif
#if !defined(ACCORD_STRATA_HAVE_CUDA) && (defined(ACCORD_STRATA_HAVE_HIP) || defined(ACCORD_STRATA_HIP_GFX906))
             "cuda",
#endif
         }) {
        const char* argv[] = {
            "accord-engine-strata", "accord-worker", "--model", "m.gguf",
            "--backend", bad_be,
        };
        WorkerCliOptions opt;
        std::string err;
        CHECK(!parse_worker_cli(static_cast<int>(std::size(argv)), argv, opt, err));
        CHECK(err.find("unsupported --backend") != std::string::npos);
    }
}

} // namespace

int main() {
    test_capabilities_json();
    test_probe_json();
    test_capability_bitmasks();
    test_cli_parsing();
    test_multi_device_cli();
    test_hex32();
    test_thinking_suffix_and_budget();
    test_inline_bool_and_backend_validation();
    if (g_failures > 0) {
        std::fprintf(stderr, "accord_strata_unit_tests: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "accord_strata_unit_tests: all tests passed\n");
    return 0;
}
#endif
