#include "nano.h"
#include <cassert>
#include <cmath>
#include <cstdio>
int main(){
 float a[Nano::V],b[Nano::V]; Nano::reset();assert(!Nano::forward(286,a));assert(Nano::position()==0);
 assert(Nano::forward(Nano::BOS,a));Nano::reset();assert(Nano::forward(Nano::BOS,b));for(int i=0;i<Nano::V;i++){assert(std::isfinite(a[i]));assert(a[i]==b[i]);}
 for(int i=1;i<Nano::T;i++)assert(Nano::forward(uint16_t(i%283),a));
 assert(!Nano::forward(0,a));assert(Nano::position()==256);for(float v:a)assert(std::isfinite(v));
 printf("workspace=%zu; context=%d; fixture=%d\n",Nano::workspace_bytes(),Nano::position(),Nano::fixture());
}
