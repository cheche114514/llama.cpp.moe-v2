#include "llama-moe-static.h"

#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition) {
    if (!condition) {
        std::abort();
    }
}

void require_throws(const std::function<void()> & function) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw);
}

void test_identity() {
    const auto table = llama_moe_static_page_table::identity(4);
    require(table.n_expert() == 4);
    require(table.n_slots() == 4);
    for (uint32_t expert = 0; expert < 4; ++expert) {
        require(table.slot(expert) == (int32_t) expert);
        require(table.slot_to_logical()[expert] == expert);
        require(table.logical_to_slot()[expert] == (int32_t) expert);
    }
}

void test_permutation_and_absent() {
    const llama_moe_static_page_table table(4, {2, 0, 3}, false);
    require(table.slot(0) == 1);
    require(table.slot(2) == 0);
    require(table.slot(3) == 2);
    require(table.logical_to_slot()[1] == -1);
    require_throws([&] { table.slot(1); });
    require_throws([&] { table.slot(4); });
}

void test_invalid_tables() {
    require_throws([] { llama_moe_static_page_table(0, {}, false); });
    require_throws([] { llama_moe_static_page_table(4, {}, false); });
    require_throws([] { llama_moe_static_page_table(4, {0, 0}, false); });
    require_throws([] { llama_moe_static_page_table(4, {4}, false); });
    require_throws([] { llama_moe_static_page_table(4, {0, 1, 2}, true); });
}

} // namespace

int main() {
    test_identity();
    test_permutation_and_absent();
    test_invalid_tables();
    return 0;
}
