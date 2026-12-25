// SPDX-License-Identifier: MIT
// Standalone TU, so both private selector specializations can be measured
// using identical input, without adding a public testing entry point.
#include "indexer.cu"
#include <random>
#include <vector>
#include <numeric>
#include <cstdio>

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
static void fused(int n) {
    const int rows=256, stride=n/4+1;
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
    auto q=put(iq), wt=put(w);
    auto keys=put(pooled);
    auto positions=put(pos), out=put(a);
    float* scores;check(cudaMalloc(&scores,rows*stride*4));
    cudaEvent_t t0,t1;
    check(cudaEventCreate(&t0));check(cudaEventCreate(&t1));
    auto run=[&](bool combine,std::vector<int>& dst) {
        check(cudaMemset(out,0xab,4*a.size()));
        for(int i=0;i<5;++i) {
            if(i==1)check(cudaEventRecord(t0));
            if(combine) {
                fused_select_k<kIdxF16><<<dim3(1,rows),512>>>(q,wt,keys,scores,out,stride,2048,4,511,positions,true);
            } else {
                score_tc_16x128_k<kIdxF16><<<dim3(2,rows),256>>>(q,wt,keys,scores,stride,rows,4,nullptr,n/4);
                select_radix_k<false><<<rows,512>>>(scores,out,stride,2048,4,511,positions,true);
            }
        }
        check(cudaEventRecord(t1));check(cudaEventSynchronize(t1));
        float ms;check(cudaEventElapsedTime(&ms,t0,t1));
        check(cudaMemcpy(dst.data(),out,4*a.size(),cudaMemcpyDeviceToHost));
        return ms*250;
    };
    float old=run(false,a), now=run(true,b);
    int errors=0;
    for(int i=0;i<rows*2048;++i)errors+=a[i]!=b[i];
    printf("fused N=%d rows=256 index_diffs=%d base_us=%.2f new_us=%.2f\n",n,errors,old,now);
    if(errors)throw std::runtime_error("fused mismatch");
    check(cudaEventDestroy(t0));check(cudaEventDestroy(t1));
    check(cudaFree(scores));check(cudaFree(positions));check(cudaFree(q));check(cudaFree(wt));check(cudaFree(keys));check(cudaFree(out));
}
int main(int argc,char**) {
    for(int n:{8192,32768,65536,262144})fused(n);
    for(int n:{16,129,4096,4136,32768,65536,262144}) {
        test(n,18,true);
        if(argc==1)for(int rows:{1,8,256})test(n,rows,false);
    }
}
