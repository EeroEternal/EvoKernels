// SPDX-License-Identifier: MIT
// Compare chain verification and rollback snapshots to repeated one-token decode.
// Build with nvcc -O3 -arch=sm_120 -I src/evokernels/sm120/csrc verification/gdn/check.cu -o check
#include "qwen35_ops_kernels.cu"
#include <cstdio>
#include <cstring>
#include <random>

using BF = __nv_bfloat16;
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> struct Buffer {
    T *p;
    explicit Buffer(int n) { checked(cudaMallocManaged(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

template <class T> int different(const T *a, const T *b, int count) {
    int mismatches = 0;
    for (int i = 0; i < count; ++i)
        mismatches += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return mismatches;
}

template <class State> int run(int width, int gate, int start) {
    constexpr int C = 1024 * 3, S = 4 * 128 * 128;
    Buffer<BF> x(width * 1544), weights(4096), bias(4), conv(C), ref_conv(C), snapshots(width * C),
        out(width * 512), ref_out(width * 512);
    Buffer<State> state(S), ref_state(S), history(width * S);
    Buffer<float> norm(128), a(4);
    Buffer<int> qsl(2), slots(width), pos(width), saves(width);
    std::mt19937 rng(19073 + start + gate);
    auto fill = [&](auto *p, int n, float scale, float offset = 0.f) {
        for (int i = 0; i < n; ++i)
            p[i] = offset + scale * (float(int(rng() % 2049) - 1024) / 1024.f);
    };
    fill(conv.p, C, .5f);
    fill(state.p, S, .25f);
    std::memcpy(ref_conv.p, conv.p, C * sizeof(BF));
    std::memcpy(ref_state.p, state.p, S * sizeof(State));
    fill(weights.p, 4096, .5f);
    fill(a.p, 4, 1.f);
    fill(bias.p, 4, .5f);
    fill(norm.p, 128, .25f, 1.f);
    fill(x.p, width * 1544, 1.f);
    qsl.p[0] = 0;
    qsl.p[1] = width;
    for (int t = 0; t < width; ++t) {
        slots.p[t] = 0;
        pos.p[t] = start + t;
        saves.p[t] = t;
    }
    gdn_verify_mtp_vk_cuda_kernel<State><<<dim3(1, 16), 256>>>(
        x.p, conv.p, weights.p, a.p, bias.p, state.p, norm.p, qsl.p, pos.p, slots.p, out.p,
        snapshots.p, history.p, nullptr, saves.p, 1544, C, C, S, S, S / 4, width * C, C, width * S,
        S, S / 4, 512, width, 1e-6f, gate, -1);
    checked(cudaGetLastError());
    checked(cudaDeviceSynchronize());
    int errors = 0;
    for (int t = 0; t < width; ++t) {
        gdn_decode_fused_cluster2_512_vk_kernel<State><<<dim3(4, 1), 512>>>(
            x.p + 1544 * t, ref_conv.p, weights.p, a.p, bias.p, ref_state.p, norm.p, pos.p + t,
            slots.p + t, ref_out.p + t * 512, 1544, C, C, S, S, S / 4, 512, 1, 1e-6f, gate);
        checked(cudaGetLastError());
        checked(cudaDeviceSynchronize());
        int o = different(out.p + t * 512, ref_out.p + t * 512, 512);
        int c = different(snapshots.p + t * C, ref_conv.p, C);
        int s = different(history.p + t * S, ref_state.p, S);
        if (o + c + s)
            std::printf("bits=%zu width=%d gate=%d start=%d t=%d out=%d conv=%d ssm=%d\n",
                        sizeof(State) * 8, width, gate, start, t, o, c, s);
        errors += o + c + s;
    }
    return errors + different(state.p, ref_state.p, S) + different(conv.p, ref_conv.p, C);
}

int main() {
    int errors = 0;
    for (int width : {1, 2, 4, 8, 16})
        for (int gate : {0, 1})
            for (int start : {0, 37}) {
                errors += run<float>(width, gate, start);
                errors += run<BF>(width, gate, start);
            }
    std::printf("40 cases, 248 token rows, mismatched elements including final states=%d\n",
                errors);
    return errors != 0;
}
