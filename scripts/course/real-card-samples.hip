// 新手村、浅层副本和几处缓存延迟的真卡对照（用法和说明见 real-card-samples.py）。每行输出一条 JSON：{"group","name","ms":[...],...}
#include <hip/hip_runtime.h>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>
using std::vector; using std::string;
typedef unsigned int u32;
#define OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(1); } } while (0)
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ── kernel：写法照关卡页 ──
__global__ void burn(float* o) { float x = threadIdx.x, y = 1.0001f; for (int i = 0; i < 20000; i++) { x = x * y + 0.5f; y = y * 0.9999f + 1e-5f; } if (x == 1.2345f) o[0] = x; }
__global__ void nothing() {}
__global__ void add(const float* a, const float* b, float* c, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] + b[i]; }
__global__ void hist_direct(const int* a, int* hist, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) atomicAdd(&hist[a[i]], 1); }
__global__ void hist_all(const int* a, int* hist, int n) {
    __shared__ int box[8]; int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    if (t < 8) box[t] = 0; __syncthreads(); if (i < n) atomicAdd(&box[a[i]], 1); __syncthreads(); if (t < 8) atomicAdd(&hist[t], box[t]); }
__global__ void hist_some(const int* a, int* hist, int n) {
    __shared__ int box[8]; int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    if (t < 8) box[t] = 0; __syncthreads(); if (i < n) atomicAdd(&box[a[i]], 1); __syncthreads(); if (t < 8 && box[t] > 0) atomicAdd(&hist[t], box[t]); }
// before：取之前等；after：取完、放之前等。reps 遍都从同样的输入算起，只在最后写显存
template <bool BEFORE, bool AFTER> __global__ void scan(const float* a, float* out, int reps) {
    __shared__ float box[256]; int t = threadIdx.x, g = blockIdx.x * blockDim.x + t; float x = a[g];
    for (int k = 0; k < reps; k++) {
        box[t] = x; __syncthreads();
        int s = 1;
        while (s < blockDim.x) { float v = 0; if (BEFORE) __syncthreads(); if (t >= s) v = box[t - s]; if (AFTER) __syncthreads(); box[t] += v; __syncthreads(); s = s * 2; }
    }
    out[g] = box[t]; }
__global__ void transpose_read(const float* a, float* b, int R, int C) { int g = blockIdx.x * blockDim.x + threadIdx.x, r = g / C, c = g % C; if (g < R * C) b[c * R + r] = a[r * C + c]; }
__global__ void transpose_write(const float* a, float* b, int R, int C) { int g = blockIdx.x * blockDim.x + threadIdx.x, r = g % R, c = g / R; if (g < R * C) b[c * R + r] = a[r * C + c]; }
__global__ void tune_add(const float* a, const float* b, float* c, int n, int stride) {
    int first = (blockIdx.x * blockDim.x + threadIdx.x) * stride; for (int k = 0; k < stride; k++) { int i = first + k; if (i < n) c[i] = a[i] + b[i]; } }
__global__ void oob_before(const float* a, const float* b, float* c, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i <= n) c[i] = a[i] + b[i]; }
__global__ void jobs_before(const float* a, const float* b, float* c, float* d, int n) {
    int half = blockDim.x / 2, k = blockIdx.x * half + threadIdx.x % half; if (threadIdx.x < half) c[k] = a[k] + b[k]; else d[k] = a[k] - b[k]; }
__global__ void jobs_after(const float* a, const float* b, float* c, float* d, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % n; if (t < n) c[k] = a[k] + b[k]; else d[k] = a[k] - b[k]; }
// 同样两张活，换成算得多、几乎不碰显存：看发散本身的代价
__device__ float work(float x, float y) { for (int i = 0; i < 2000; i++) x = x * y + 0.5f; return x; }
__global__ void heavy_before(float* c, float* d, int n) {
    int half = blockDim.x / 2, k = blockIdx.x * half + threadIdx.x % half; if (threadIdx.x < half) c[k] = work(k, 0.75f); else d[k] = work(k, 0.25f) - 1.0f; }
__global__ void heavy_after(float* c, float* d, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t % n; if (t < n) c[k] = work(k, 0.75f); else d[k] = work(k, 0.25f) - 1.0f; }
__global__ void stride_before(const float* a, const float* b, float* c, int n) { int i = threadIdx.x * gridDim.x + blockIdx.x; if (i < n) c[i] = a[i] + b[i]; }
__global__ void chain_set(u32* p, u32 step, u32 n) { u32 i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) p[i] = i + step < n ? i + step : (i + step) - n; }
__global__ void chase(const u32* p, u32* out, u32 start, int hops) { u32 i = start; for (int k = 0; k < hops; k++) i = p[i]; out[0] = i; }
__global__ void chase_lds(const u32* p, u32* out, int n, int hops) {
    __shared__ u32 box[4096]; for (int k = 0; k < n; k++) box[k] = p[k]; u32 i = 0; for (int k = 0; k < hops; k++) i = box[i]; out[0] = i; }
__global__ void chain_fma(float* out, float a, float b, int loops) { float x = a; for (int k = 0; k < loops; k++) {
#define F4 x = __builtin_fmaf(x, a, b); x = __builtin_fmaf(x, a, b); x = __builtin_fmaf(x, a, b); x = __builtin_fmaf(x, a, b);
#define F16 F4 F4 F4 F4
    F16 F16 F16 F16 } out[0] = x; }
__global__ void rows8(const int* col, const float* val, const float* x, float* y, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x; if (r < rows) { float s = 0; for (int k = 0; k < 8; k++) s += val[k * rows + r] * x[col[k * rows + r]]; y[r] = s; } }

static hipEvent_t E0, E1; static float *SPIN, *SA, *SB; static int REPEAT = 21; static bool MEMORY = true;  // 预热时读不读写显存
static void spin(double ms) { double t = now_us(); while (now_us() - t < ms * 1e3) { burn<<<256, 256>>>(SPIN); for (int i = 0; i < (MEMORY ? 4 : 0); i++) add<<<1 << 16, 256>>>(SA, SA, SB, 1 << 24); OK(hipDeviceSynchronize()); } }  // 又算又读写显存：核心和显存的频率都升上去
template <class F> static double once(F f) { OK(hipEventRecord(E0)); f(); OK(hipEventRecord(E1)); OK(hipEventSynchronize(E1)); float ms; OK(hipEventElapsedTime(&ms, E0, E1)); return ms; }
static void out(const char* g, const string& name, const vector<double>& v, const string& more = "") {
    printf("{\"group\":\"%s\",\"name\":\"%s\"%s,\"ms\":[", g, name.c_str(), more.c_str()); for (size_t i = 0; i < v.size(); i++) printf("%s%.7g", i ? "," : "", v[i]); printf("]}\n"); fflush(stdout); }
template <class F> static void bench(const char* g, const string& name, F f, const string& more = "", int repeat = 0) {
    spin(g[0] == 't' || g[0] == 's' ? 120 : 250); for (int i = 0; i < (MEMORY ? 10 : 80); i++) once(f); vector<double> v; for (int i = 0; i < (repeat ? repeat : REPEAT); i++) v.push_back(once(f)); out(g, name, v, more); }
template <class T> static T* dev(size_t n) { T* p; OK(hipMalloc((void**)&p, n * sizeof(T))); OK(hipMemset(p, 0, n * sizeof(T))); return p; }
template <class T> static T* up(const vector<T>& v) { T* p = dev<T>(v.size()); OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> static vector<T> down(const T* p, size_t n) { vector<T> v(n); OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
static void need(bool ok, const char* what) { if (!ok) { fprintf(stderr, "结果不对：%s\n", what); exit(2); } }
static string kv(const char* k, double v) { char s[80]; snprintf(s, 80, ",\"%s\":%.12g", k, v); return s; }

static void first() {  // 新进程里第一次启动：什么都不预热
    double t0 = now_us(); int d; OK(hipGetDeviceCount(&d)); OK(hipSetDevice(0)); float *a, *b, *c; int n = 1024;
    OK(hipMalloc(&a, n * 4)); OK(hipMalloc(&b, n * 4)); OK(hipMalloc(&c, n * 4)); double t1 = now_us();
    vector<double> call, all; for (int i = 0; i < 12; i++) { double x = now_us(); add<<<4, 256>>>(a, b, c, n); double y = now_us(); OK(hipDeviceSynchronize()); double z = now_us(); call.push_back((y - x) / 1e3); all.push_back((z - x) / 1e3); }
    out("first", "call", call, kv("init_ms", (t1 - t0) / 1e3)); out("first", "round_trip", all); }

int main(int argc, char** argv) {
    string mode = argc > 1 ? argv[1] : "all"; if (mode == "first") { first(); return 0; }
    OK(hipEventCreate(&E0)); OK(hipEventCreate(&E1)); SPIN = dev<float>(1); SA = dev<float>(1 << 24); SB = dev<float>(1 << 24); auto on = [&](const char* m) { return mode == m; };
    const int N = 1 << 24; spin(1200);
    vector<float> ha(N + 64), hb(N + 64); for (int i = 0; i < N + 64; i++) { ha[i] = i % 1021; hb[i] = i % 509; }
    if (on("launch")) {
        float *a = up(ha), *b = up(hb), *c = dev<float>(N);
        for (int w = 0; w < 2; w++) { vector<double> call, all; for (int i = 0; i < 2000; i++) { double x = now_us(); if (w) add<<<4, 256>>>(a, b, c, 1024); else nothing<<<1, 1>>>(); double y = now_us(); OK(hipDeviceSynchronize()); double z = now_us(); call.push_back((y - x) / 1e3); all.push_back((z - x) / 1e3); }
            for (auto* v : {&call, &all}) { std::sort(v->begin(), v->end()); vector<double> q; for (int p = 0; p <= 20; p++) q.push_back((*v)[std::min<size_t>(1999, p * 100)]); out("launch", string(w ? "add1024" : "empty") + (v == &call ? "_call" : "_round_trip"), q, ",\"quantiles\":true"); } }
        bench("launch", "add_2^24", [&] { add<<<N / 256, 256>>>(a, b, c, N); }, kv("bytes", 12.0 * N));
    }
    if (on("hist")) for (int kind = 0; kind < 2; kind++) {
        std::mt19937 g(1); vector<int> h(N); for (int i = 0; i < N; i++) h[i] = kind ? (int)((i / 64) % 7 + (g() & 1)) : (int)(g() % 8);  // 0：每个数随机 8 档；1：每组只有相邻两档
        vector<int> want(8); for (int v : h) want[v]++; int *a = up(h), *hist = dev<int>(8);
        void (*ks[3])(const int*, int*, int) = {hist_direct, hist_all, hist_some}; const char* nm[3] = {"direct", "merge_all", "merge_some"};
        for (int k = 0; k < 3; k++) { OK(hipMemset(hist, 0, 32)); once([&] { ks[k]<<<N / 64, 64>>>(a, hist, N); }); need(down(hist, 8) == want, "hist");
            bench("hist", nm[k], [&] { ks[k]<<<N / 64, 64>>>(a, hist, N); }, kv("n", N) + (kind ? ",\"data\":\"two_levels\"" : ",\"data\":\"random\"")); }
        OK(hipFree(a)); }
    if (on("scan")) { const int R = 2000; vector<float> bit(N); for (int i = 0; i < N; i++) bit[i] = (i * 7 % 5) < 3; float *a = up(bit), *o = dev<float>(N);
        auto check = [&](int B, int G) { auto v = down(o, (size_t)B * G); for (int g = 0; g < G; g++) { float s = 0; for (int t = 0; t < B; t++) { s += bit[g * B + t]; if (v[g * B + t] != s) return false; } } return true; };
        for (int B : {64, 128, 256}) for (int G : {1, 512}) for (int w = 0; w < 2; w++) { auto f = [&] { if (w) scan<true, true><<<G, B>>>(a, o, R); else scan<false, true><<<G, B>>>(a, o, R); }; once(f); need(check(B, G), "scan");
            bench("scan", w ? "both" : "after", f, kv("block", B) + kv("grid", G) + kv("reps", R)); }
        for (int B : {64, 256}) { int bad = 0, G = 65536 * 64 / B; for (int i = 0; i < 100; i++) { scan<true, false><<<G, B>>>(a, o, 1 + i % 3); OK(hipDeviceSynchronize());
            auto v = down(o, (size_t)B * G); for (int g = 0; g < G; g++) { float s = 0; bool w = false; for (int t = 0; t < B; t++) { s += bit[g * B + t]; w |= v[g * B + t] != s; } bad += w; } }
            printf("{\"group\":\"scan\",\"name\":\"before_only\",\"block\":%d,\"groups\":%d,\"wrong_groups\":%d,\"ms\":[]}\n", B, G * 100, bad); } }
    std::mt19937 pg(11); const int PLACES = 6; auto pad = [&] { return dev<char>((size_t)(1 + pg() % 64) << 20 | (size_t)(pg() % 16) << 16); };
    if (on("transpose")) for (int place = 0; place < PLACES; place++, MEMORY = place < PLACES / 2) for (auto rc : vector<std::pair<int, int>>{{9, 1 << 20}, {4096, 4096}, {4000, 4000}, {1 << 20, 9}}) { int R = rc.first, C = rc.second;
        char* p1 = pad(); float* a = up(vector<float>(ha.begin(), ha.begin() + (size_t)R * C)); char* p2 = pad(); float* b = dev<float>((size_t)R * C); int g = (R * C + 63) / 64;
        for (int w = 0; w < 2; w++) { auto f = [&] { if (w) transpose_write<<<g, 64>>>(a, b, R, C); else transpose_read<<<g, 64>>>(a, b, R, C); }; once(f);
            auto v = down(b, (size_t)R * C); bool ok = true; for (int i = 0; i < R * C; i += 97) ok &= v[(size_t)(i % C) * R + i / C] == ha[i]; need(ok, "transpose");
            bench("transpose", w ? "along_b" : "along_a", f, kv("rows", R) + kv("cols", C) + kv("place", place) + (MEMORY ? ",\"before\":\"memory\"" : ",\"before\":\"alu\""), 11); }
        OK(hipFree(a)); OK(hipFree(b)); OK(hipFree(p1)); OK(hipFree(p2)); }
    if (on("agent")) { float *a = up(ha), *b = up(hb), *c = dev<float>(N);
        for (int n : {1000, N}) for (int B : {16, 32, 48, 64, 100, 128, 256}) for (int s : {1, 2, 4, 8}) { int g = ((n + s - 1) / s + B - 1) / B; bench("agent", "add", [&] { tune_add<<<g, B>>>(a, b, c, n, s); }, kv("n", n) + kv("block", B) + kv("stride", s), 15); } }
    if (on("boss")) for (int big = 0; big < 2; big++) { float *a = up(ha), *b = up(hb), *c = dev<float>(N + 64), *d = dev<float>(N + 64);
        int n1 = big ? N - 1 : 63, n2 = big ? N : 64, n3 = big ? N : 128;  // 数组都多留 64 个数：越界的那一格落在自己申请的显存里
        bench("boss", "oob_before", [&] { oob_before<<<(n1 + 1) / 32, 32>>>(a, b, c, n1); }, kv("n", n1)); bench("boss", "oob_after", [&] { add<<<(n1 + 1) / 32, 32>>>(a, b, c, n1); }, kv("n", n1));
        bench("boss", "fork_before", [&] { jobs_before<<<n2 / 16, 32>>>(a, b, c, d, n2); }, kv("n", n2)); bench("boss", "fork_after", [&] { jobs_after<<<n2 / 16, 32>>>(a, b, c, d, n2); }, kv("n", n2));
        if (big) { int m = 1 << 20; bench("boss", "heavy_before", [&] { heavy_before<<<m / 16, 32>>>(c, d, m); }, kv("n", m)); auto h1 = down(d, m); bench("boss", "heavy_after", [&] { heavy_after<<<m / 16, 32>>>(c, d, m); }, kv("n", m)); need(h1 == down(d, m), "heavy"); }
        bench("boss", "stride_before", [&] { stride_before<<<n3 / 32, 32>>>(a, b, c, n3); }, kv("n", n3)); bench("boss", "stride_after", [&] { add<<<n3 / 32, 32>>>(a, b, c, n3); }, kv("n", n3)); }
    if (on("latency")) { u32* o = dev<u32>(1); const int H = 40000; std::mt19937 g(7);
        bench("latency", "fma", [&] { chain_fma<<<1, 1>>>(SPIN, 0.5f, 0.25f, 20000); }, kv("hops", 64.0 * 20000), 7);
        { vector<u32> q(4096), p(4096); std::iota(q.begin(), q.end(), 0); std::shuffle(q.begin() + 1, q.end(), g); for (int i = 0; i < 4096; i++) p[q[i]] = q[(i + 1) % 4096]; u32* x = up(p); bench("latency", "lds", [&] { chase_lds<<<1, 1>>>(x, o, 4096, 2000000); }, kv("hops", 2e6), 7); }
        for (size_t kb : {8, 16, 24, 48, 128, 512, 2048, 4096, 6144, 16384, 32768, 49152, 131072, 262144, 524288}) {  // 每 256 字节一个结点，随机连成一圈
            size_t m = kb * 4; vector<u32> q(m), p(m * 64); std::iota(q.begin(), q.end(), 0); std::shuffle(q.begin() + 1, q.end(), g); for (size_t i = 0; i < m; i++) p[q[i] * 64ul] = q[(i + 1) % m] * 64; u32* x = up(p);
             vector<double> v; for (int i = 0; i < 11; i++) { u32 s = q[g() % m] * 64; spin(40); if (kb <= 65536) once([&] { chase<<<1, 1>>>(x, o, 0, (int)m); }); v.push_back(once([&] { chase<<<1, 1>>>(x, o, s, H); })); } out("latency", "memory", v, kv("kb", kb) + kv("hops", H)); OK(hipFree(x)); } }
    if (on("line")) { u32* o = dev<u32>(1); const int H = 40000;
        for (size_t mb : {1, 512}) { u32 n = mb << 18; u32* p = dev<u32>(n); for (u32 s = 4; s <= 1024; s *= 2) { chain_set<<<(n + 255) / 256, 256>>>(p, s / 4, n); OK(hipDeviceSynchronize());  vector<double> v; u32 at = 0; for (int i = 0; i < 11; i++) { u32 b = at; spin(40); if (mb == 1) once([&] { chase<<<1, 1>>>(p, o, 0, n / (s / 4)); }); v.push_back(once([&] { chase<<<1, 1>>>(p, o, b, H); })); at = mb == 1 ? 0 : (u32)((at + (size_t)H * (s / 4)) % n) / 256 * 256; }
            out("line", mb == 1 ? "in_l2" : "in_vram", v, kv("stride", s) + kv("hops", H)); } OK(hipFree(p)); } }
    if (on("spmv")) for (int place = 0; place < PLACES; place++, MEMORY = place < PLACES / 2) { const int rows = 1 << 20; std::mt19937 g(3); vector<float> val(rows * 8, 1.0f); char* p1 = pad(); float* v = up(val); char* p2 = pad(); float *x = up(vector<float>(ha.begin(), ha.begin() + rows)), *y = dev<float>(rows);
        for (int w = 0; w < 2; w++) { vector<int> col(rows * 8); for (int r = 0; r < rows; r++) for (int k = 0; k < 8; k++) col[(size_t)k * rows + r] = w ? (int)(g() % rows) : std::min(rows - 1, std::max(0, r + k - 4)); int* c = up(col); auto f = [&] { rows8<<<rows / 64, 64>>>(c, v, x, y, rows); }; once(f);
            auto h = down(y, rows); bool ok = true; for (int r = 0; r < rows; r += 101) { float s = 0; for (int k = 0; k < 8; k++) s += ha[col[(size_t)k * rows + r]]; ok &= h[r] == s; } need(ok, "spmv"); bench("spmv", w ? "random" : "near", f, kv("rows", rows) + kv("place", place) + (MEMORY ? ",\"before\":\"memory\"" : ",\"before\":\"alu\""), 11); OK(hipFree(c)); } for (void* q : {(void*)p1, (void*)p2, (void*)v, (void*)x, (void*)y}) OK(hipFree(q)); }
    return 0;
}
