// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixer.hpp"

#include "amped/device/parallel.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace amped {

namespace {

using Coefficients = Vector<Complex<double>>;
using History = Table<Complex<double>>;

MixingOptions checked(MixingOptions options) {
    if (options.history < 1) {
        throw std::invalid_argument("DensityMixer: the history must hold an iteration");
    }
    if (!(options.step > 0)) {
        throw std::invalid_argument("DensityMixer: the step must be positive");
    }
    if (options.pulay_period < 1) {
        throw std::invalid_argument("DensityMixer: the period must be positive");
    }
    if (options.method == MixingMethod::linear) options.history = 1;
    return options;
}

/// inputs(slot) = input and residuals(slot) = output - input
void store(const Coefficients& input, const Coefficients& output, int slot, const History& inputs,
           const History& residuals) {
    for_each(
        "store_iteration", extents(input.extent(0)), AMPED_KERNEL(int i) {
            inputs(slot, i) = input(i);
            residuals(slot, i) = output(i) - input(i);
        });
}

/// The electrostatic product <R_i | R_j> of two residuals, up to a constant factor.
double overlap(const Vector<double>& g_squared, const History& residuals, int i, int j) {
    return sum_over<double>(
        "residual_overlap", extents(g_squared.extent(0)), AMPED_KERNEL(int g, double& sum) {
            // Input and output hold the same number of electrons: R(0) = 0.
            if (g_squared(g) == 0) return;
            const Complex<double> a = residuals(i, g);
            const Complex<double> b = residuals(j, g);
            sum += (a.real() * b.real() + a.imag() * b.imag()) / g_squared(g);
        });
}

/// sum <- keep * sum + weight * history(slot)
void accumulate(double keep, double weight, const History& history, int slot,
                const Coefficients& sum) {
    for_each(
        "accumulate", extents(sum.extent(0)),
        AMPED_KERNEL(int g) { sum(g) = keep * sum(g) + weight * history(slot, g); });
}

/// y <- y + factor * x
void add(double factor, const Coefficients& x, const Coefficients& y) {
    for_each("add_step", extents(x.extent(0)), AMPED_KERNEL(int g) { y(g) += factor * x(g); });
}

}  // namespace

DensityMixer::DensityMixer(const DensityGrid& grid, const MixingOptions& options)
    : options_(checked(options)),
      half_(grid),
      damping_(half_, options.damping, options.kerker_wave_vector),
      inputs_("amped::DensityMixer::inputs", options_.history, half_.size()),
      residuals_("amped::DensityMixer::residuals", options_.history, half_.size()),
      overlaps_(static_cast<std::size_t>(options_.history) * options_.history),
      best_input_("amped::DensityMixer::best_input", half_.size()),
      best_residual_("amped::DensityMixer::best_residual", half_.size()) {}

void DensityMixer::reset() {
    stored_ = 0;
    oldest_ = 0;
    mixed_ = 0;
}

void DensityMixer::mix(const Vector<double>& input, const Vector<double>& output) {
    remember(input, output);
    std::vector<double> c = weights();
    if (c.empty()) {
        // The history says nothing new. Start over from the newest iteration alone.
        oldest_ = slot(stored_ - 1);
        stored_ = 1;
        c = {1.0};
    }
    for (int age = 0; age < stored_; ++age) {
        const double keep = age == 0 ? 0 : 1;
        accumulate(keep, c[age], inputs_, slot(age), best_input_);
        accumulate(keep, c[age], residuals_, slot(age), best_residual_);
    }
    damping_.apply(input, best_residual_, input);
    add(options_.step, best_residual_, best_input_);
    half_.to_real(best_input_, input);
}

void DensityMixer::remember(const Vector<double>& input, const Vector<double>& output) {
    if (stored_ == options_.history) {
        oldest_ = slot(1);  // the newest iteration takes the place of the oldest
    } else {
        ++stored_;
    }
    ++mixed_;
    const int newest = slot(stored_ - 1);
    half_.to_reciprocal(input, best_input_);
    half_.to_reciprocal(output, best_residual_);
    store(best_input_, best_residual_, newest, inputs_, residuals_);

    if (options_.method == MixingMethod::linear) return;
    for (int age = 0; age < stored_; ++age) {
        const int other = slot(age);
        const double value = overlap(half_.g_squared(), residuals_, newest, other);
        overlaps_[newest * options_.history + other] = value;
        overlaps_[other * options_.history + newest] = value;
    }
}

std::vector<double> DensityMixer::weights() const {
    std::vector<double> newest_alone(stored_, 0.0);
    newest_alone.back() = 1;
    if (options_.method == MixingMethod::linear) return newest_alone;
    if (options_.method == MixingMethod::periodic_pulay && mixed_ % options_.pulay_period != 0) {
        return newest_alone;
    }

    ResidualOverlaps overlaps{.count = stored_, .values = {}};
    for (int i = 0; i < stored_; ++i) {
        for (int j = 0; j < stored_; ++j) {
            overlaps.values.push_back(overlaps_[slot(i) * options_.history + slot(j)]);
        }
    }
    return options_.method == MixingMethod::broyden ? broyden_weights(overlaps)
                                                    : pulay_weights(overlaps);
}

}  // namespace amped
