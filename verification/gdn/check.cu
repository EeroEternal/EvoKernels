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

template <class State> int run(int width, int gate, int start, bool grouped) {
    constexpr int C = 1024 * 3, S = 4 * 128 * 128;
    const int groups = grouped ? 4 : 1;
    const int batch = grouped ? 2 : 1;
    const int slots = grouped ? 4 : 1;
    const int rows = grouped ? width + 2 : width;
    const int cached = grouped ? rows + 1 : rows;
    const int input = 1544 * groups, output = 512 * groups;
    const int live = groups * slots;
    Buffer<BF> x(rows * input), weights(groups * 4096), bias(groups * 4), conv(live * C),
        ref_conv(live * C), snapshots(groups * cached * C), out(rows * output),
        ref_out(rows * output);
    Buffer<State> state(live * S), ref_state(live * S), history(groups * cached * S);
    Buffer<float> norm(128), a(groups * 4);
    Buffer<int> qsl(batch + 1), ids(rows), pos(rows), saves(rows), restores(batch);
    std::mt19937 rng(19073 + start + gate);
    auto fill = [&](auto *p, int n, float scale, float offset = 0.f) {
        for (int i = 0; i < n; ++i)
            p[i] = offset + scale * (float(int(rng() % 2049) - 1024) / 1024.f);
    };
    fill(conv.p, live * C, .5f);
    fill(state.p, live * S, .25f);
    std::memcpy(ref_conv.p, conv.p, live * C * sizeof(BF));
    std::memcpy(ref_state.p, state.p, live * S * sizeof(State));
    fill(weights.p, groups * 4096, .5f);
    fill(a.p, groups * 4, 1.f);
    fill(bias.p, groups * 4, .5f);
    fill(norm.p, 128, .25f, 1.f);
    fill(x.p, rows * input, 1.f);
    qsl.p[0] = 0;
    qsl.p[1] = width;
    restores.p[0] = -1;
    if (grouped) {
        qsl.p[2] = rows;
        restores.p[1] = rows;
        for (int g = 0; g < groups; g++) {
            int src = g * cached + rows;
            int dst = g * slots + 1;
            fill(snapshots.p + src * C, C, .5f);
            fill(history.p + src * S, S, .25f);
            std::memcpy(ref_conv.p + dst * C, snapshots.p + src * C, C * sizeof(BF));
            std::memcpy(ref_state.p + dst * S, history.p + src * S, S * sizeof(State));
        }
    }
    for (int t = 0; t < rows; t++) {
        ids.p[t] = grouped ? (t < width ? 3 : 1) : 0;
        pos.p[t] = t < width ? start + t : 53 + t - width;
        saves.p[t] = rows - 1 - t;
    }
    gdn_verify_mtp_vk_cuda_kernel<State><<<dim3(batch, 16, groups), 256>>>(
        x.p, conv.p, weights.p, a.p, bias.p, state.p, norm.p, qsl.p, pos.p, ids.p, out.p,
        snapshots.p, history.p, grouped ? restores.p : nullptr, saves.p, input, slots * C, C,
        slots * S, S, S / 4, cached * C, C, cached * S, S, S / 4, output, cached, 1e-6f, gate, -1);
    checked(cudaGetLastError());
    checked(cudaDeviceSynchronize());
    int errors = 0;
    for (int t = 0; t < rows; t++) {
        gdn_decode_fused_cluster2_512_vk_kernel<State><<<dim3(4, 1, groups), 512>>>(
            x.p + input * t, ref_conv.p, weights.p, a.p, bias.p, ref_state.p, norm.p, pos.p + t,
            ids.p + t, ref_out.p + t * output, input, slots * C, C, slots * S, S, S / 4, output, 1,
            1e-6f, gate);
        checked(cudaGetLastError());
        checked(cudaDeviceSynchronize());
        int o = different(out.p + t * output, ref_out.p + t * output, output);
        int c = 0, s = 0;
        for (int g = 0; g < groups; g++) {
            int checkpoint = g * cached + saves.p[t], current = g * slots + ids.p[t];
            c += different(snapshots.p + checkpoint * C, ref_conv.p + current * C, C);
            s += different(history.p + checkpoint * S, ref_state.p + current * S, S);
        }
        if (o + c + s)
            std::printf("bits=%zu groups=%d width=%d gate=%d start=%d t=%d out=%d conv=%d ssm=%d\n",
                        sizeof(State) * 8, groups, width, gate, start, t, o, c, s);
        errors += o + c + s;
    }
    return errors + different(state.p, ref_state.p, live * S) +
           different(conv.p, ref_conv.p, live * C);
}
int main() {
    int errors = 0, cases = 0, rows = 0;
    for (int width : {1, 2, 4, 8, 16})
        for (int gate : {0, 1})
            for (int start : {0, 37})
                for (bool grouped : {false, true}) {
                    errors += run<float>(width, gate, start, grouped);
                    errors += run<BF>(width, gate, start, grouped);
                    cases += 2;
                    rows += 2 * (width + (grouped ? 2 : 0));
                }
    std::printf("%d cases, %d token rows, mismatched elements including final states=%d\n", cases,
                rows, errors);
    return errors != 0;
}
