#pragma once
#include <stdint.h>
#include <stddef.h>
namespace Nano {
constexpr int D=96,V=286,L=4,H=4,T=256,F=256,BOS=283,EOS=284,PAD=285;
void reset();
bool forward(uint16_t token,float* logits);
int position();
size_t workspace_bytes();
bool fixture();
const char* model_sha();
}
