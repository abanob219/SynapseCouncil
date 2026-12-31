#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>
int main(){
    // Rank a bounded matrix of five agent scores by a learned weight vector.
    std::size_t n; if(!(std::cin>>n)||n==0||n>10000) return 2;
    std::vector<double>w(5); for(auto &x:w) if(!(std::cin>>x)||!std::isfinite(x)||x<0) return 2;
    std::vector<double>s(n);
    for(auto &v:s){for(auto x:w){double f; if(!(std::cin>>f)||!std::isfinite(f)||f<0||f>1.0000001)return 2;v+=x*f;}}
    std::vector<std::size_t>ids(n); std::iota(ids.begin(),ids.end(),0);
    std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){return s[a]>s[b];});
    for(auto i:ids)std::cout<<i<<" "<<s[i]<<"\n";
}
