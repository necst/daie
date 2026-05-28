// ==============================================================
// Vitis HLS - High-Level Synthesis from C, C++ and OpenCL v2023.1.2 (64-bit)
// Tool Version Limit: 2023.08
// Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
// Copyright 2022-2023 Advanced Micro Devices, Inc. All Rights Reserved.
// 
// ==============================================================
/***************************** Include Files *********************************/
#include "xclock_counter.h"

/************************** Function Implementation *************************/
#ifndef __linux__
int XClock_counter_CfgInitialize(XClock_counter *InstancePtr, XClock_counter_Config *ConfigPtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(ConfigPtr != NULL);

    InstancePtr->Control_BaseAddress = ConfigPtr->Control_BaseAddress;
    InstancePtr->IsReady = XIL_COMPONENT_IS_READY;

    return XST_SUCCESS;
}
#endif

void XClock_counter_Start(XClock_counter *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL) & 0x80;
    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL, Data | 0x01);
}

u32 XClock_counter_IsDone(XClock_counter *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL);
    return (Data >> 1) & 0x1;
}

u32 XClock_counter_IsIdle(XClock_counter *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL);
    return (Data >> 2) & 0x1;
}

u32 XClock_counter_IsReady(XClock_counter *InstancePtr) {
    u32 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL);
    // check ap_start to see if the pcore is ready for next input
    return !(Data & 0x1);
}

void XClock_counter_Continue(XClock_counter *InstancePtr) {
    u32 Data;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL) & 0x80;
    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL, Data | 0x10);
}

void XClock_counter_EnableAutoRestart(XClock_counter *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL, 0x80);
}

void XClock_counter_DisableAutoRestart(XClock_counter *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_AP_CTRL, 0);
}

void XClock_counter_Set_cycles(XClock_counter *InstancePtr, u64 Data) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_CYCLES_DATA, (u32)(Data));
    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_CYCLES_DATA + 4, (u32)(Data >> 32));
}

u64 XClock_counter_Get_cycles(XClock_counter *InstancePtr) {
    u64 Data;

    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Data = XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_CYCLES_DATA);
    Data += (u64)XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_CYCLES_DATA + 4) << 32;
    return Data;
}

void XClock_counter_InterruptGlobalEnable(XClock_counter *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_GIE, 1);
}

void XClock_counter_InterruptGlobalDisable(XClock_counter *InstancePtr) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_GIE, 0);
}

void XClock_counter_InterruptEnable(XClock_counter *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_IER);
    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_IER, Register | Mask);
}

void XClock_counter_InterruptDisable(XClock_counter *InstancePtr, u32 Mask) {
    u32 Register;

    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    Register =  XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_IER);
    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_IER, Register & (~Mask));
}

void XClock_counter_InterruptClear(XClock_counter *InstancePtr, u32 Mask) {
    Xil_AssertVoid(InstancePtr != NULL);
    Xil_AssertVoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    XClock_counter_WriteReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_ISR, Mask);
}

u32 XClock_counter_InterruptGetEnabled(XClock_counter *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_IER);
}

u32 XClock_counter_InterruptGetStatus(XClock_counter *InstancePtr) {
    Xil_AssertNonvoid(InstancePtr != NULL);
    Xil_AssertNonvoid(InstancePtr->IsReady == XIL_COMPONENT_IS_READY);

    return XClock_counter_ReadReg(InstancePtr->Control_BaseAddress, XCLOCK_COUNTER_CONTROL_ADDR_ISR);
}

