#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace luce::common {
// Compressed token radix tree. Edges own only the unmatched suffix; shared
// conversation heads occur once. Terminal values identify cache entries, not
// parents: removing an ancestor never removes its descendants.
class PrefixTokenTrie {
    struct Node {
        std::vector<int32_t> edge;
        uint64_t value = 0;
        std::map<int32_t, std::unique_ptr<Node>> children;
    };
    Node root_;
    static void insert_at(Node &parent, const std::vector<int32_t> &key, size_t at,
                          uint64_t value) {
        if (at == key.size()) {
            parent.value = value;
            return;
        }
        auto &slot = parent.children[key[at]];
        if (!slot) {
            slot = std::make_unique<Node>();
            slot->edge.assign(key.begin() + at, key.end());
            slot->value = value;
            return;
        }
        Node *node = slot.get();
        size_t common = 0;
        while (common < node->edge.size() && at + common < key.size() &&
               node->edge[common] == key[at + common])
            ++common;
        if (common == node->edge.size()) {
            insert_at(*node, key, at + common, value);
            return;
        }
        auto branch = std::make_unique<Node>();
        branch->edge.assign(node->edge.begin(), node->edge.begin() + common);
        node->edge.erase(node->edge.begin(), node->edge.begin() + common);
        auto old = std::move(slot);
        branch->children.emplace(old->edge.front(), std::move(old));
        slot = std::move(branch);
        insert_at(*slot, key, at + common, value);
    }
    static bool erase_at(Node &node, uint64_t value) {
        bool found = false;
        if (node.value == value) {
            node.value = 0;
            found = true;
        }
        for (auto it = node.children.begin(); it != node.children.end();) {
            if (!found)
                found = erase_at(*it->second, value);
            Node &child = *it->second;
            if (!child.value && child.children.empty())
                it = node.children.erase(it);
            else {
                if (!child.value && child.children.size() == 1) {
                    auto next = std::move(child.children.begin()->second);
                    child.edge.insert(child.edge.end(), next->edge.begin(), next->edge.end());
                    child.value = next->value;
                    child.children = std::move(next->children);
                }
                ++it;
            }
        }
        return found;
    }

  public:
    void insert(const std::vector<int32_t> &key, uint64_t value) {
        insert_at(root_, key, 0, value);
    }
    bool erase(uint64_t value) { return value && erase_at(root_, value); }
    // Returns terminal IDs shallowest first. Lookup follows a single path;
    // neither unrelated conversations nor all historical lengths are scanned.
    std::vector<uint64_t> prefixes(const std::vector<int32_t> &key) const {
        std::vector<uint64_t> result;
        const Node *node = &root_;
        size_t at = 0;
        if (node->value)
            result.push_back(node->value);
        while (at < key.size()) {
            auto found = node->children.find(key[at]);
            if (found == node->children.end())
                break;
            node = found->second.get();
            if (node->edge.size() > key.size() - at ||
                !std::equal(node->edge.begin(), node->edge.end(), key.begin() + at))
                break;
            at += node->edge.size();
            if (node->value)
                result.push_back(node->value);
        }
        return result;
    }
};
} // namespace luce::common
