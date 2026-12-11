// Single-thread, batch-one FP32 inference. We keep the GIL while using model-local scratch space.
#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Size = std::size_t;

struct Layer {
    Size inputs, outputs;
    std::vector<float> transposed, bias;
};

// Select positive values in expected linear time. A second scan resolves ties by original index.
static bool activate(float* x, Size n, Size k, float* scratch) {
    Size positives = 0;
    for (Size i = 0; i < n; ++i) {
        x[i] = x[i] > 0 ? x[i] : 0;
        if (x[i] > 0) scratch[positives++] = x[i];
    }
    if (positives <= k) return false;
    std::nth_element(scratch, scratch + k - 1, scratch + positives, std::greater<float>());
    const float cutoff = scratch[k - 1];
    Size ties = k;
    for (Size i = 0; i < n; ++i) ties -= (x[i] > cutoff);
    float best_rejected = 0;
    for (Size i = 0; i < n; ++i) {
        if (x[i] > cutoff) continue;
        if (x[i] == cutoff && ties) {
            --ties;
        } else {
            best_rejected = std::max(best_rejected, x[i]);
            x[i] = 0;
        }
    }
    // Different GEMV reduction orders can swap almost-equal boundary values.
    return cutoff - best_rejected <= 0.00005f * std::max(1.0f, cutoff);
}

class Network {
    std::vector<Layer> layers;
    std::vector<Size> keep;
    std::vector<float> a, b, scratch;
    std::vector<Size> active;
    bool skip_hidden, skip_input;
    float background;

public:
    bool ambiguous = false;
    Network(const std::vector<std::pair<Array, Array>>& params, const std::vector<Size>& counts,
            bool hidden, bool input, float offset)
        : keep(counts), skip_hidden(hidden), skip_input(input), background(offset) {
        if (params.empty() || counts.size() + 1 != params.size() || !std::isfinite(offset))
            throw std::invalid_argument("Expected one keep count per hidden layer and a finite offset");
        Size biggest = 0;
        for (const auto& [wt, bias] : params) {
            if (wt.ndim() != 2 || bias.ndim() != 1 || wt.shape(1) != bias.size() ||
                wt.shape(0) < 1 || wt.shape(1) < 1)
                throw std::invalid_argument("Invalid transposed weights or bias");
            const Size ins = wt.shape(0), outs = wt.shape(1), index = layers.size();
            if (index && ins != layers.back().outputs)
                throw std::invalid_argument("Adjacent layer sizes differ");
            if (index < counts.size() && (counts[index] == 0 || counts[index] > outs))
                throw std::invalid_argument("Keep count outside the hidden width");
            layers.push_back({ins, outs, {wt.data(), wt.data() + wt.size()},
                              {bias.data(), bias.data() + bias.size()}});
            biggest = std::max({biggest, ins, outs});
        }
        a.resize(biggest);
        b.resize(biggest);
        scratch.resize(biggest);
        active.resize(biggest);
        if (skip_input) {
            auto& first = layers.front();
            for (Size j = 0; j < first.outputs; ++j) {
                double sum = 0;
                for (Size i = 0; i < first.inputs; ++i)
                    sum += first.transposed[i * first.outputs + j];
                first.bias[j] = static_cast<float>(first.bias[j] + background * sum);
            }
        }
    }

    Array forward(const Array& x) {
        if (x.ndim() != 1 || static_cast<Size>(x.size()) != layers.front().inputs)
            throw std::invalid_argument("Expected one image with the configured input width");
        const float* h = x.data();
        ambiguous = false;
        for (Size index = 0; index < layers.size(); ++index) {
            const auto& layer = layers[index];
            float* z = index % 2 ? b.data() : a.data();
            std::copy(layer.bias.begin(), layer.bias.end(), z);
            const bool skip = index == 0 ? skip_input : skip_hidden;
            const float offset = (index == 0 && skip_input) ? background : 0;
            Size count = 0;
            for (Size i = 0; i < layer.inputs; ++i) {
                if (!skip || h[i] != offset) active[count++] = i;
            }
            const Size width = layer.outputs;
            const float* wt = layer.transposed.data();
            Size i = 0;
            // Reuse the output vector for four rows before writing it back.
            for (; i + 3 < count; i += 4) {
                const Size p = active[i], q = active[i+1], r = active[i+2], s = active[i+3];
                const float v0 = h[p] - offset, v1 = h[q] - offset;
                const float v2 = h[r] - offset, v3 = h[s] - offset;
                const float *w0 = wt + p * width, *w1 = wt + q * width;
                const float *w2 = wt + r * width, *w3 = wt + s * width;
                for (Size j = 0; j < width; ++j) {
                    z[j] += (v0 * w0[j] + v1 * w1[j]) + (v2 * w2[j] + v3 * w3[j]);
                }
            }
            for (; i < count; ++i) {
                const float value = h[active[i]] - offset;
                const float* row = wt + active[i] * width;
                for (Size j = 0; j < width; ++j) z[j] += value * row[j];
            }
            if (index < keep.size()) ambiguous |= activate(z, width, keep[index], scratch.data());
            h = z;
        }
        Array result(layers.back().outputs);
        std::copy_n(h, layers.back().outputs, result.mutable_data());
        return result;
    }
};

PYBIND11_MODULE(sparsity_lab_native, m) {
    m.attr("source_sha256") = SOURCE_HASH;
    m.attr("compiler") = __VERSION__;
    m.attr("kernel_flags") = KERNEL_FLAGS;
    py::class_<Network>(m, "Network")
        .def(py::init<const std::vector<std::pair<Array, Array>>&, const std::vector<Size>&,
                      bool, bool, float>())
        .def("__call__", &Network::forward)
        .def_readonly("ambiguous", &Network::ambiguous);
    m.def("noop", []() {});
}
