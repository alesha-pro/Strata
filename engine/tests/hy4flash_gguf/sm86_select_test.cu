// SPDX-License-Identifier: MIT
// Standalone TU, so both private selector specializations can be measured
// using identical input, without adding a public testing entry point.
#include "indexer.cu"
#include <random>
#include <vector>
#include <numeric>
#include <cstdio>
#include <cstring>

using namespace strata::hy4_flash;
static void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
static void test(int n,int rows,bool adversarial) {
    constexpr int K=511, P=4, width=(K+1)*P;
    int stride=n/4+1;
    std::vector<float> score(rows*stride);
    std::mt19937 gen(915);
    for(float& x:score)x=float(int(gen()%100000)-40000)/15000.f;
    std::vector<int> pos(rows),base(rows*width),fast(rows*width),expected(rows*width,-1);
    for(int i=0;i<rows;++i) {
        int p=pos[i]=std::max(0,n-1-i%15);
        int count=p/P;
        float* a=score.data()+i*stride;
        if(adversarial) {
            for(int j=0;j<count;++j) {
                switch(i%6) {
                    case 0: a[j]=0;break;
                    case 1: a[j]=j%32==0?1:0;break;
                    case 2: a[j]=float(j%17);break;
                    case 3: a[j]=j%2?-0.f:0.f;break;
                    case 4: a[j]=float(j);break;
                    case 5: a[j]=j%8==0?0.5f:a[j];break;
                }
            }
        }
        std::vector<int> ids(count);
        std::iota(ids.begin(),ids.end(),0);
        auto key=[](float f) {
            unsigned u;memcpy(&u,&f,4);
            return u>>31?~u:u|0x80000000u;
        };
        int k=std::min(count,K);
        std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](int l,int r){
            return key(a[l])==key(a[r])?l<r:key(a[l])>key(a[r]);
        });
        std::sort(ids.begin(),ids.begin()+k);
        for(int j=0;j<k*P;++j)expected[i*width+j]=ids[j/P]*P+j%P;
        for(int j=0;j<=p%P;++j)expected[i*width+K*P+j]=count*P+j;
    }
    float* src; int *q,*out;
    check(cudaMalloc(&src,4*score.size())); check(cudaMalloc(&q,4*rows)); check(cudaMalloc(&out,4*fast.size()));
    check(cudaMemcpy(src,score.data(),4*score.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(q,pos.data(),4*rows,cudaMemcpyHostToDevice));
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    auto run=[&](bool sample,std::vector<int>& dst) {
        auto fn=sample?select_radix_k<true>:select_radix_k<false>;
        int reps=adversarial?1:30;
        check(cudaMemset(out,0xab,4*fast.size()));
        for(int i=0;i<=reps;++i) {
            if(i==1)check(cudaEventRecord(a));
            fn<<<rows,512>>>(src,out,stride,width,P,K,q,true);
        }
        check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
        float ms; check(cudaEventElapsedTime(&ms,a,b));
        check(cudaMemcpy(dst.data(),out,4*dst.size(),cudaMemcpyDeviceToHost));
        return ms*1000/reps;
    };
    float old=run(false,base), now=run(true,fast);
    int errors=0;
    for(size_t i=0;i<base.size();++i) errors+=base[i]!=fast[i]||fast[i]!=expected[i];
    printf("N=%d rows=%d adversarial=%d index_diffs=%d base_us=%.2f sampled_us=%.2f speedup=%.2f\n",
           n,rows,adversarial,errors,old,now,old/now);
    if(errors) throw std::runtime_error("selection mismatch");
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    check(cudaFree(q));check(cudaFree(out));check(cudaFree(src));
}
__global__ void compare_scores(const float* a, const float* b, int count, int* errors) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x)
        if (__float_as_uint(a[i])!=__float_as_uint(b[i])) atomicAdd(errors,1);
}

static void fused(int n, int rows, bool device_count) {
    const int stride=n/4+1;
    std::vector<float> iq(rows*16*128),w(rows*16);
    std::vector<__half> pooled(stride*128);
    std::mt19937 g(159);
    for(auto& x:iq)x=int(g()%1000)*.002f-1;
    for(auto& x:w)x=int(g()%1000)*.002f-1;
    for(auto& x:pooled)x=__float2half(int(g()%1000)*.002f-1);
    std::vector<int> pos(rows),a(rows*2048),b(rows*2048);
    std::iota(pos.begin(),pos.end(),n-rows);
    auto put=[](auto& data) {
        auto p=data.data();
        auto bytes=data.size()*sizeof(*p);
        check(cudaMalloc(&p,bytes));check(cudaMemcpy(p,data.data(),bytes,cudaMemcpyHostToDevice));
        return p;
    };
    std::vector<int> counters={(n-rows)%4,(n-rows)/4};
    auto cnt=put(counters);
    auto q=put(iq), wt=put(w);
    auto keys=put(pooled);
    auto positions=put(pos), out=put(a);
    const size_t bytes=size_t(rows)*stride*sizeof(float);
    float *scores, *ref;
    int* diffs;
    check(cudaMalloc(&scores,bytes));
    check(cudaMalloc(&ref,bytes));
    check(cudaMalloc(&diffs,sizeof(int)));
    cudaEvent_t t0,t1;
    check(cudaEventCreate(&t0));check(cudaEventCreate(&t1));
    const int sms=idx_sm_count();
    const int blocks=std::max(1,std::min((stride+63)/64,(4*sms+rows-1)/rows));
    auto run=[&](int mode,std::vector<int>& dst) {
        check(cudaMemset(scores,0x99,bytes));
        check(cudaMemset(out,0xab,4*a.size()));
        for(int i=0;i<5;++i) {
            if(i==1)check(cudaEventRecord(t0));
            if(mode==1) {
                fused_select_k<kIdxF16><<<dim3(1,rows),512>>>(q,wt,keys,scores,out,stride,2048,4,511,positions,true);
            } else if (mode==2) {
                score_f16(q,wt,keys,scores,stride,rows,4,device_count ? cnt : nullptr,
                          device_count ? 0 : n/4,dim3(blocks,rows),sms,nullptr);
                select_rows(scores,out,stride,2048,4,511,positions,true,rows,nullptr);
            } else {
                score_tc_16x128_k<kIdxF16><<<dim3(blocks,rows),256>>>(q,wt,keys,scores,stride,rows,4,nullptr,n/4);
                select_radix_k<false><<<rows,512>>>(scores,out,stride,2048,4,511,positions,true);
            }
        }
        check(cudaEventRecord(t1));check(cudaEventSynchronize(t1));
        float ms;check(cudaEventElapsedTime(&ms,t0,t1));
        check(cudaMemcpy(dst.data(),out,4*a.size(),cudaMemcpyDeviceToHost));
        return ms*250;
    };
    float old=run(0,a);
    check(cudaMemcpy(ref,scores,bytes,cudaMemcpyDeviceToDevice));
    if (rows==256) {
        run(1,b);
        if (a!=b) throw std::runtime_error("fused mismatch");
    }
    float now=run(2,b);
    // The initialized extra pool also catches a write past the live tail.
    check(cudaMemset(diffs,0,sizeof(int)));
    compare_scores<<<512,256>>>(scores,ref,rows*stride,diffs);
    int raw;
    check(cudaMemcpy(&raw,diffs,sizeof(int),cudaMemcpyDeviceToHost));
    int errors=0;
    for(int i=0;i<rows*2048;++i)errors+=a[i]!=b[i];
    printf("N=%d rows=%d counters=%d score_diffs=%d index_diffs=%d base_us=%.2f new_us=%.2f\n",
           n,rows,device_count,raw,errors,old,now);
    if(raw || errors)throw std::runtime_error("score or selection mismatch");
    check(cudaEventDestroy(t0));check(cudaEventDestroy(t1));
    check(cudaFree(ref));check(cudaFree(diffs));check(cudaFree(cnt));
    check(cudaFree(scores));check(cudaFree(positions));check(cudaFree(q));check(cudaFree(wt));check(cudaFree(keys));check(cudaFree(out));
}
int main(int argc,char** argv) {
    setenv("STRATA_HY41_SAMPLED_TOPK","1",1);
    if (argc>1 && std::strcmp(argv[1],"bench")==0) {
        for(int n:{65536,262144})for(int rows:{8,512,1024,2048})
            fused(n,rows,true);
        return 0;
    }
    for(int n:{8192,32768,65536,262144})fused(n,256,false);
    fused(66143,257,true);
    for(int n:{16,129,2048,2052,4096,4136,8192,8196,32768,65536,262144,262145}) {
        test(n,18,true);
        if(argc==1)for(int rows:{1,8,256})test(n,rows,false);
    }
}
