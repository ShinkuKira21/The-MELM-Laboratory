#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace melm {

inline constexpr std::size_t trace_limit = 14 * 1024 * 1024;
inline constexpr std::size_t dense_positions_per_case = 8;

inline void require(bool valid, const std::string & problem) {
    if (!valid) {
        throw std::runtime_error(problem);
    }
}

struct Row {
    int token;
    std::size_t position;
    bool output;
};

struct Call {
    bool prefill;
    std::vector<Row> rows;
};

inline std::vector<int> tokens(const std::string & path, std::size_t count) {
    std::ifstream input(path);
    require(input.is_open(), "cannot open token input: " + path);
    std::vector<int> result;
    std::string field;
    while (input >> field) {
        int token = -1;
        const auto parsed = std::from_chars(field.data(), field.data() + field.size(), token);
        require(parsed.ec == std::errc{} && parsed.ptr == field.data() + field.size() && token >= 0,
                "invalid token ID in " + path);
        require(result.size() < count, "too many token IDs in " + path);
        result.push_back(token);
    }
    require(input.eof() && result.size() == count, "unexpected token count in " + path);
    return result;
}

inline std::vector<Call> make_calls(const std::vector<int> & prefill,
                                    const std::vector<int> & decode) {
    require((prefill.size() == 17 || prefill.size() == 129) && decode.size() == 16,
            "unsupported smoke case");
    const std::vector<std::size_t> sizes = prefill.size() == 17
        ? std::vector<std::size_t>{17} : std::vector<std::size_t>{64, 48, 17};
    std::vector<Call> calls;
    std::size_t position = 0;
    for (const auto size : sizes) {
        Call call{true, {}};
        for (std::size_t index = 0; index < size; ++index, ++position) {
            call.rows.push_back({prefill[position], position, index + 1 == size});
        }
        calls.push_back(std::move(call));
    }
    for (const auto token : decode) {
        calls.push_back({false, {{token, position++, true}}});
    }
    return calls;
}

inline std::vector<std::size_t> executed_indices(const Call & call, bool final_layer) {
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < call.rows.size(); ++i) {
        if (!final_layer || call.rows[i].output) {
            indices.push_back(i);
        }
    }
    return indices;
}

inline bool dense_position(std::size_t position, std::size_t prompt_count) {
    return position == 0 || (position >= prompt_count - 1
                            && position < prompt_count + dense_positions_per_case - 2);
}

inline void validate_ids(const std::vector<int32_t> & ids, std::size_t top_k, int expert_count) {
    std::set<int32_t> unique;
    require(ids.size() == top_k, "wrong native top-k");
    for (const auto id : ids) {
        require(id >= 0 && id < expert_count && unique.insert(id).second,
                "invalid or duplicate original expert ID");
    }
}

struct PleHash {
    int eos;
    std::vector<std::uint64_t> multipliers;
    std::vector<std::uint64_t> offsets;
    std::vector<std::uint64_t> vocab_sizes;

    std::vector<int32_t> rows(const std::vector<int> & tokens, std::size_t position) const {
        require(position < tokens.size() && multipliers.size() == 3 &&
                    offsets.size() == 16 && vocab_sizes.size() == 16,
                "unsupported Qwen4 PLE geometry");
        std::uint64_t hash = std::uint64_t(tokens[position]) * multipliers[0];
        bool reset = false;
        std::vector<int32_t> result;
        for (std::size_t distance = 1; distance <= 2; ++distance) {
            const int previous = position < distance ? eos : tokens[position - distance];
            reset = reset || previous == eos;
            hash ^= std::uint64_t(reset ? eos : previous) * multipliers[distance];
            for (std::size_t head = (distance - 1) * 8; head < distance * 8; ++head) {
                require(vocab_sizes[head] > 0 && offsets[head] <= INT32_MAX &&
                            vocab_sizes[head] - 1 <= std::uint64_t(INT32_MAX) - offsets[head],
                        "invalid PLE bucket range");
                result.push_back(int32_t(offsets[head] + hash % vocab_sizes[head]));
            }
        }
        return result;
    }
};

struct Difference {
    double abs_max = 0;
    std::size_t argmax_a = 0;
    std::size_t argmax_b = 0;
};

inline Difference compare(const std::vector<float> & a, const std::vector<float> & b) {
    require(!a.empty() && a.size() == b.size(), "comparison shape mismatch");
    Difference result;
    for (std::size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "nonfinite capture value");
        result.abs_max = std::max(result.abs_max, std::abs(double(a[i]) - b[i]));
        if (a[i] > a[result.argmax_a]) {
            result.argmax_a = i;
        }
        if (b[i] > b[result.argmax_b]) {
            result.argmax_b = i;
        }
    }
    return result;
}

inline void check_parity(Difference observed, double tolerance, bool check_argmax) {
    require(observed.abs_max <= tolerance &&
                (!check_argmax || observed.argmax_a == observed.argmax_b),
            "parity divergence");
}

class Writer {
public:
    explicit Writer(const std::string & path, std::size_t cap = trace_limit)
        : output(path, std::ios::binary | std::ios::out), cap(cap) {
        require(output.is_open(), "cannot open trace");
    }

    void line(const std::string & value) {
        require(value.size() < cap - used, "trace byte cap reached");
        output << value << '\n';
        output.flush();
        require(output.good(), "trace write failed");
        used += value.size() + 1;
    }

private:
    std::ofstream output;
    std::size_t cap;
    std::size_t used = 0;
};

template<class Range>
void json_array(std::ostream & out, const Range & items) {
    const char * delimiter = "";
    out << '[';
    for (const auto & item : items) {
        out << delimiter << item;
        delimiter = ",";
    }
    out << ']';
}

}  // namespace melm
