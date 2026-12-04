#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <fstream>
#include <vector>
#include <iostream>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <thread>
#include <chrono>
#ifndef ELEMENTS
#define ELEMENTS 1024
#endif
int main(int argc, char **argv) {
  if(argc!=4) {std::cerr<<"Usage: host op impl repeat\n";return 2;}
  int selected_op=std::stoi(argv[1]),selected_impl=std::stoi(argv[2]),selected_rep=std::stoi(argv[3]);
  xrt::device device(0);
  auto uuid = device.register_xclbin(xrt::xclbin("final.xclbin"));
  xrt::hw_context ctx(device,uuid);
  xrt::kernel kernel(ctx,"MLIR_AIE");
  std::ifstream f("insts.bin",std::ios::binary);
  std::vector<char> ins((std::istreambuf_iterator<char>(f)),{});
  xrt::bo ib(device,ins.size(),XCL_BO_FLAGS_CACHEABLE,kernel.group_id(1));
  xrt::bo mb(device,512,XRT_BO_FLAGS_HOST_ONLY,kernel.group_id(3));
  xrt::bo xb(device,128*ELEMENTS,XRT_BO_FLAGS_HOST_ONLY,kernel.group_id(4));
  xrt::bo yb(device,256*ELEMENTS,XRT_BO_FLAGS_HOST_ONLY,kernel.group_id(5));
  xrt::bo tmp(device,4,XRT_BO_FLAGS_HOST_ONLY,kernel.group_id(6));
  xrt::bo trace(device,8192,XRT_BO_FLAGS_HOST_ONLY,kernel.group_id(7));
  std::memcpy(ib.map<void*>(),ins.data(),ins.size());
  ib.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  float vals[]={.125f,.25f,.5f,.75f,1,1.25f,1.5f,2};
  for(int i=0;i<64*ELEMENTS;i++) { uint32_t b; std::memcpy(&b,&vals[i%8],4); xb.map<uint16_t*>()[i]=b>>16; }
  xb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::cout<<"op,impl,repeat,sample,lane,input,output,expected,bf16_ulp\n";
  for(int op=0;op<3;op++) for(int impl=0;impl<4;impl++) {
    if(op!=selected_op || impl!=selected_impl) continue;
    if(op==1 && impl==2) continue;
    auto m=mb.map<int32_t*>(); for(int i=0;i<64;i++){m[2*i]=op;m[2*i+1]=impl;}
    mb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    for(int rep=0;rep<10;rep++) {
      if(rep!=selected_rep)continue;
      std::memset(trace.map<void*>(),0,8192);
      trace.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      std::cerr<<"Running op="<<op<<" impl="<<impl<<" repeat="<<rep<<'\n';
      auto run=kernel(3,ib,ins.size()/4,mb,xb,yb,tmp,trace);
      run.wait(); yb.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      trace.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::ofstream tf("trace_"+std::to_string(op)+"_"+std::to_string(impl)+"_"+std::to_string(rep)+".txt");
      for(int i=0;i<2048;i++) tf<<std::hex<<std::setfill('0')<<std::setw(8)<<trace.map<uint32_t*>()[i]<<'\n';
      for(int sample=0;sample<64;sample++) {
      auto out=yb.map<uint32_t*>()+sample*ELEMENTS;
      for(int lane=0;lane<ELEMENTS;lane++) {
        uint16_t raw=((uint16_t*)out)[lane]; uint32_t b=(uint32_t)raw<<16; float y; std::memcpy(&y,&b,4);
        float v=vals[lane%8]; float expected=impl==0?v:op==0?1/v:op==1?std::log2(v):std::exp(v);
        uint32_t eb; std::memcpy(&eb,&expected,4); eb+=0x7fff+((eb>>16)&1);
        int eraw=eb>>16;
        auto ordered=[](int r){return (r&0x8000)?0x8000-(r&0x7fff):0x8000+r;};
        int ulp=std::abs(ordered(raw)-ordered(eraw));
        std::cout<<op<<','<<impl<<','<<rep<<','<<sample<<','<<lane<<','<<v<<','<<y<<','<<expected<<','<<ulp<<'\n';
      }
      }
    }
  }
}
