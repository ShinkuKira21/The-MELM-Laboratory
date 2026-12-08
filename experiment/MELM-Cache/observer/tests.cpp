#include "core.hpp"

#include <filesystem>
#include <iostream>

using melm::require;

template<class Test>
void rejects(Test test) {
    try {
        test();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid input was accepted");
}

int main(int argc, char ** argv) {
    require(argc == 2, "expected a scratch path");
    const std::filesystem::path scratch(argv[1]);
    const auto calls = melm::make_calls(std::vector<int>(129, 42), std::vector<int>(16, 83));
    require(calls.size() == 19 && calls[0].rows.size() == 64 && calls[2].rows.size() == 17,
            "prefill chunking");
    require(melm::executed_indices(calls[2], true) == std::vector<std::size_t>{16},
            "final-layer crop alignment");
    require(melm::executed_indices(calls[2], false).size() == 17 &&
                calls[3].rows.front().position == 129 && calls[3].rows.front().token == 83,
            "uncropped route and decode alignment");
    require(melm::make_calls(std::vector<int>(17), std::vector<int>(16)).size() == 17,
            "short profile");
    rejects([] { melm::make_calls({1}, {2}); });
    std::size_t sampled = 0;
    for (std::size_t pos = 0; pos < 145; ++pos) {
        sampled += melm::dense_position(pos, 129);
    }
    require(sampled == 8, "dense sampling budget");
    const melm::PleHash hash{9, {1, 2, 4}, std::vector<std::uint64_t>(16, 100),
                             std::vector<std::uint64_t>(16, 97)};
    auto rows = hash.rows({4, 9, 6}, 2);
    require(rows[0] == 120 && rows[8] == 148 && rows.size() == 16, "PLE EOS reset and head order");
    require(hash.rows({6}, 0) == rows, "missing predecessor reset");
    require(hash.rows({4, 9, 6, 2}, 2) == rows, "future token changes no bucket");
    melm::validate_ids({7, 4}, 2, 8);
    rejects([] { melm::validate_ids({7, 7}, 2, 8); });
    rejects([] { melm::validate_ids({8}, 1, 8); });
    rejects([] { melm::validate_ids({1}, 2, 8); });
    const auto diff = melm::compare({1, 2}, {1, 2.125});
    require(diff.abs_max == 0.125 && diff.argmax_a == diff.argmax_b, "logit parity measurement");
    melm::check_parity(diff, 0.125, true);
    rejects([&] { melm::check_parity(diff, 0.1, true); });
    rejects([] { melm::check_parity(melm::compare({1, 2}, {3, 2}), 3, true); });
    rejects([] { melm::compare({1}, {std::numeric_limits<float>::infinity()}); });

    const auto input = scratch / "tokens.txt";
    std::ofstream(input) << "12 42\n";
    require(melm::tokens(input.string(), 2) == std::vector<int>{12, 42}, "valid token file");
    rejects([&] { melm::tokens(input.string(), 1); });
    std::ofstream(input) << "12 -1\n";
    rejects([&] { melm::tokens(input.string(), 2); });
    const auto output = scratch / "capped.jsonl";
    melm::Writer writer(output.string(), 4);
    writer.line("{}");
    rejects([&] { writer.line("{}"); });
    require(std::filesystem::file_size(output) == 3, "trace cap prevents partial writes");
    std::cout << "Observer CPU core checks passed\n";
}
