#include "request.hpp"
#include <nlohmann/json.hpp>

namespace glimmer {
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens) {
    using json=nlohmann::json;
    if(line.size()>size_t(capacity)*16+256) return false;
    auto j=json::parse(line,nullptr,false);
    if(!j.is_object() || j.size()!=2 || !j.contains("ids") || !j.contains("max_tokens"))
        return false;
    auto& input=j.at("ids");
    auto& limit=j.at("max_tokens");
    if(!input.is_array() || input.empty() || !limit.is_number_unsigned() ||
       limit.get<uint64_t>()<1 || limit.get<uint64_t>()>16384) return false;
    tokens=limit.get<int>();
    if(input.size()+tokens+16>size_t(capacity)) return false;
    ids.clear();
    for(auto& id:input){
        if(!id.is_number_unsigned() || id.get<uint64_t>()>=uint64_t(vocab)) return false;
        ids.push_back(id.get<int>());
    }
    return true;
}
}
