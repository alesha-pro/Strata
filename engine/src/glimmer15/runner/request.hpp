#pragma once
#include <string>
#include <vector>

namespace glimmer {
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens);
}
