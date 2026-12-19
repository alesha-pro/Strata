#include "runner/request.hpp"
#include "runner/control.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>

int main() try {
    std::vector<int> ids;
    int tokens=0;
    glimmer::Options options;
    auto parse=[&](const char* s){
        return glimmer::parse_request(s,32,202048,ids,tokens,&options);
    };
    if(!parse(R"({"ids":[0,202047],"max_tokens":14})") ||
       tokens!=14 || ids!=std::vector<int>{0,202047} || options.cvec_scale.has_value())
        throw std::runtime_error("valid request");
    if(!parse(R"({"ids":[0,1],"max_tokens":4,"cvec_scale":0})") ||
       !options.cvec_scale.has_value() || *options.cvec_scale!=0.f)
        throw std::runtime_error("valid cvec_scale=0");
    if(!parse(R"({"ids":[0,1],"max_tokens":4,"cvec_scale":0.75})") ||
       !options.cvec_scale.has_value() || *options.cvec_scale!=0.75f)
        throw std::runtime_error("valid cvec_scale=0.75");
    if(!parse(R"({"ids":[0,1],"max_tokens":4,"cvec_scale":false})") ||
       !options.cvec_scale.has_value() || *options.cvec_scale!=0.f)
        throw std::runtime_error("valid cvec_scale=false");
    if(!parse(R"({"ids":[0,1],"max_tokens":4,"cvec_scale":true})") ||
       options.cvec_scale.has_value())
        throw std::runtime_error("valid cvec_scale=true");
    if(!parse(R"({"ids":[0,1],"max_tokens":4,"stream":true,"reuse":true,"cvec_scale":0.5})") ||
       !options.stream || !options.reuse || !options.cvec_scale.has_value() || *options.cvec_scale!=0.5f)
        throw std::runtime_error("cvec_scale combined with stream/reuse");
    for(auto s:{"", "[]", "null", R"({"ids":[0]})",
                R"({"ids":[0,1],"max_tokens":15})", R"({"ids":[],"max_tokens":1})",
                R"({"ids":[202048],"max_tokens":1})", R"({"ids":[-1],"max_tokens":1})",
                R"({"ids":[0],"max_tokens":0})", R"({"ids":[0],"max_tokens":1.25})",
                R"({"ids":[0],"max_tokens":18446744073709551615})",
                R"({"ids":[0],"max_tokens":1,"cvec_scale":"on"})",
                R"({"ids":[0],"max_tokens":1,"unknown":1})"})
        if(parse(s)) throw std::runtime_error("invalid request accepted");
    if(!parse(R"({"ids":[0],"max_tokens":1})") || tokens!=1 || ids.size()!=1 || options.cvec_scale.has_value())
        throw std::runtime_error("state after invalid input");

    if(!glimmer::parse_request(R"({"ids":[3,200092,200092],"image_rows":2,"max_tokens":1})",
                               32,202048,ids,tokens,&options) || ids!=std::vector<int>{3,-1,-2})
        throw std::runtime_error("image row indexing");
    for(auto rows:{"2","0.5","-1","8193"})
        if(glimmer::parse_request(std::string(R"({"ids":[200092],"max_tokens":1,"image_rows":)")+rows+"}",
                                  32,202048,ids,tokens,&options))
            throw std::runtime_error("invalid image rows accepted");
    auto opts=[&](std::string fields){
        return glimmer::parse_request(R"({"ids":[1],"max_tokens":1,)"+fields+"}",32,4,ids,tokens,&options);
    };
    for(auto s:{R"("stream":1)", R"("feedback":true)", R"("temperature":-1)",
                R"("top_k":5)", R"("top_k":-1)", R"("seed":2.5)", R"("min_p":1.1)",
                R"("reuse":0)", R"("top_p":0)", R"("unknown":false)"}){
        if(opts(s))throw std::runtime_error("invalid option accepted");
    }
    if(!opts(R"("stream":true,"feedback":true,"reuse":false,"temperature":1,"seed":-1,"top_k":1)")
       || !options.feedback || options.reuse || options.sample({1,2,5,4})!=2)
        throw std::runtime_error("stream or top-k");
    for(auto s:{R"("temperature":1,"min_p":0.9)",R"("temperature":1,"top_p":0.1)"}) {
        if(!opts(s)||options.top_k||options.stream||!options.reuse)
            throw std::runtime_error("options reset");
        for(int i=0;i<32;i++)
            if(options.sample({1,2,5,4})!=2)throw std::runtime_error("sample filter");
    }

    glimmer::Control v;
    v.load("","0.25","51:51");
    if(v.first!=51 || v.last!=51 || v.scale!=0.25f || !v.directions.empty())
        throw std::runtime_error("control settings");
    for(auto range:{"0:1","51:52","2:1","1","1:1:1","1:"}){
        try { v.load("","1",range); }
        catch(const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid layer range accepted");
    }
    std::cout<<"request tests passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
