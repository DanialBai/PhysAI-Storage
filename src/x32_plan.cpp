// E11's scalar-slope specialisation of xladder.plan. Checked against that function before scoring.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int T = 16, S = 4, P = 6, M = 5;
constexpr int keep = -2, retire = -1;
constexpr double crf = 0.1128;
constexpr std::array<double, P> prices{100, 200, 300, 400, 600, 900};

int first_action(const double* quote, const double* capacity, double level, double slope,
                 int length, int held, int age, double price) {
    // A purchased unit, the currently held unit, and an empty site have the same transitions as xladder.
    double value[S][T + 1]{};
    double retained[2 * T + 1];
    for (int a = 0; a <= age + length; ++a)
        retained[a] = 1.0 - std::clamp(level + slope * a, -1.0, 1.0);
    double empty = 0.0, owned = 0.0;
    for (int k = length - 1; k >= 0; --k) {
        const int remaining_payments = std::min(10, length - k);
        double best = empty;
        int action = retire;
        if (k == 0 && held >= 0) {
            const double keep_value = std::max(0.0, quote[held] * retained[age]) + owned;
            if (keep_value >= best) { best = keep_value; action = keep; }
        }
        for (int s = 0; s < S; ++s) {
            const double buy = std::max(0.0, quote[s] * retained[0])
                             - price * crf * capacity[s] * remaining_payments + value[s][1];
            if (buy > best) { best = buy; action = s; }
        }
        if (k == 0) return action;
        if (held >= 0)
            owned = std::max(std::max(0.0, quote[held] * retained[age + k]) + owned, best);
        for (int s = 0; s < S; ++s)
            for (int a = 0; a <= k; ++a)
                value[s][a] = std::max(std::max(0.0, quote[s] * retained[a]) + value[s][a + 1], best);
        empty = best;
    }
    return retire;
}
}

extern "C" int e11_plan(const double* quote, const double* cap, double level, double slope,
                       int length, int held, int age, double price) {
    return first_action(quote, cap, level, slope, length, held, age, price);
}

extern "C" void e11_score(int homes, int rules, const int* install, const int* initial,
                         const double* cap, const double* quotes, const double* truth,
                         const double* oracle_assets, const double* oracle_empty,
                         const double* levels, const double* slopes, double* output) {
    for (int h = 0; h < homes; ++h) {
        const int first = install[h] + 1;
        const double* real = truth + h * T * S * T;
        for (int p = 0; p < P; ++p) {
            const double* assets = oracle_assets + (h * P + p) * (T + 1) * S * (T + 1);
            const double* empty = oracle_empty + (h * P + p) * (T + 1);
            auto value = [assets](int t, int b, int a) { return assets[(t * S + b) * (T + 1) + a]; };
            for (int r = 0; r < rules; ++r) {
                int b = initial[h], bought = install[h];
                double* result = output + ((h * P + p) * rules + r) * M;
                std::fill(result, result + M, 0.0);
                const double start = value(first, b, 1);
                const double* beta = slopes + (h * rules + r) * T;
                for (int t = first; t < T; ++t) {
                    const int age = b >= 0 ? t - bought : 0;
                    const int act = first_action(quotes + (h * T + t - 1) * S, cap, levels[t], beta[t],
                                                 T - t, b, age, prices[p]);
                    if (act >= 0) {
                        const double cost = prices[p] * crf * cap[act] * std::min(10, T - t);
                        const double buy_value = real[(t * S + act) * T] - cost + value(t + 1, act, 1);
                        if (b >= 0 && real[(t * S + b) * T + age] + value(t + 1, b, age + 1) > buy_value + 1e-6)
                            result[3] += 1.0;
                        result[1] += cost;
                        result[2] += 1.0;
                        b = act; bought = t;
                    } else if (act == retire) {
                        b = -1;
                    }
                    if (b >= 0) result[0] += real[(t * S + b) * T + t - bought];
                    if (t == 3) {
                        const double continuation = b >= 0 ? value(t + 1, b, t + 1 - bought) : empty[t + 1];
                        result[4] = result[0] - result[1] + continuation - start;
                    }
                }
            }
        }
    }
}
