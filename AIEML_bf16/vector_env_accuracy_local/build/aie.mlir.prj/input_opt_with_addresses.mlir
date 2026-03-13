module attributes {llvm.target_triple = "aie2"} {
  llvm.mlir.global external @inA_split1_cons_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split1_cons_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_cons_buff_1() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @inA_cons_buff_0() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @inA_split0_cons_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split0_cons_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split2_cons_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split2_cons_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split3_cons_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split3_cons_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join1_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join1_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join0_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join0_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join2_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join2_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join3_buff_1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join3_buff_0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_buff_1() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @outC_buff_0() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.func @debug_i32(i32) attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.put.ms(i32, i32) attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.get.ss() -> !llvm.struct<(i32, i32)> attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.mcd.write.vec(vector<16xi32>, i32) attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.scd.read.vec(i32) -> vector<16xi32> attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.acquire(i32, i32) attributes {sym_visibility = "private"}
  llvm.func @llvm.aie2.release(i32, i32) attributes {sym_visibility = "private"}
  llvm.mlir.global external @outC_cons() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @outC() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @outC_join3_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join3() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join2_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join2() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join0_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join1_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @outC_join1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split3_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split3() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split2_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split2() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split0_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split0() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_cons() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @inA() {addr_space = 0 : i32} : !llvm.array<4096 x bf16>
  llvm.mlir.global external @inA_split1_cons() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.mlir.global external @inA_split1() {addr_space = 0 : i32} : !llvm.array<1024 x bf16>
  llvm.func @log2_bf16_1024(!llvm.ptr, !llvm.ptr) attributes {sym_visibility = "private"}
  llvm.func @core_0_5() {
    %0 = llvm.mlir.addressof @inA_split3_cons_buff_1 : !llvm.ptr
    %1 = llvm.mlir.addressof @outC_join3_buff_1 : !llvm.ptr
    %2 = llvm.mlir.addressof @inA_split3_cons_buff_0 : !llvm.ptr
    %3 = llvm.mlir.addressof @outC_join3_buff_0 : !llvm.ptr
    %4 = llvm.mlir.constant(51 : i32) : i32
    %5 = llvm.mlir.constant(48 : i32) : i32
    %6 = llvm.mlir.constant(49 : i32) : i32
    %7 = llvm.mlir.constant(50 : i32) : i32
    %8 = llvm.mlir.constant(1 : i32) : i32
    %9 = llvm.mlir.constant(-1 : i32) : i32
    %10 = llvm.mlir.constant(16 : index) : i64
    %11 = llvm.mlir.constant(2 : index) : i64
    %12 = llvm.mlir.constant(0 : index) : i64
    %13 = llvm.mlir.constant(1 : index) : i64
    %14 = llvm.mlir.constant(9223372036854775807 : index) : i64
    llvm.br ^bb1(%12 : i64)
  ^bb1(%15: i64):  // 2 preds: ^bb0, ^bb4
    %16 = llvm.icmp "slt" %15, %14 : i64
    llvm.cond_br %16, ^bb2(%12 : i64), ^bb5
  ^bb2(%17: i64):  // 2 preds: ^bb1, ^bb3
    %18 = llvm.icmp "slt" %17, %10 : i64
    llvm.cond_br %18, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %19 = llvm.getelementptr %3[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %20 = llvm.getelementptr %2[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%20, %19) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %21 = llvm.getelementptr %1[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %22 = llvm.getelementptr %0[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%22, %21) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    %23 = llvm.add %17, %11 : i64
    llvm.br ^bb2(%23 : i64)
  ^bb4:  // pred: ^bb2
    %24 = llvm.add %15, %13 : i64
    llvm.br ^bb1(%24 : i64)
  ^bb5:  // pred: ^bb1
    llvm.return
  }
  llvm.func @core_0_4() {
    %0 = llvm.mlir.addressof @inA_split2_cons_buff_1 : !llvm.ptr
    %1 = llvm.mlir.addressof @outC_join2_buff_1 : !llvm.ptr
    %2 = llvm.mlir.addressof @inA_split2_cons_buff_0 : !llvm.ptr
    %3 = llvm.mlir.addressof @outC_join2_buff_0 : !llvm.ptr
    %4 = llvm.mlir.constant(51 : i32) : i32
    %5 = llvm.mlir.constant(48 : i32) : i32
    %6 = llvm.mlir.constant(49 : i32) : i32
    %7 = llvm.mlir.constant(50 : i32) : i32
    %8 = llvm.mlir.constant(1 : i32) : i32
    %9 = llvm.mlir.constant(-1 : i32) : i32
    %10 = llvm.mlir.constant(16 : index) : i64
    %11 = llvm.mlir.constant(2 : index) : i64
    %12 = llvm.mlir.constant(0 : index) : i64
    %13 = llvm.mlir.constant(1 : index) : i64
    %14 = llvm.mlir.constant(9223372036854775807 : index) : i64
    llvm.br ^bb1(%12 : i64)
  ^bb1(%15: i64):  // 2 preds: ^bb0, ^bb4
    %16 = llvm.icmp "slt" %15, %14 : i64
    llvm.cond_br %16, ^bb2(%12 : i64), ^bb5
  ^bb2(%17: i64):  // 2 preds: ^bb1, ^bb3
    %18 = llvm.icmp "slt" %17, %10 : i64
    llvm.cond_br %18, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %19 = llvm.getelementptr %3[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %20 = llvm.getelementptr %2[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%20, %19) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %21 = llvm.getelementptr %1[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %22 = llvm.getelementptr %0[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%22, %21) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    %23 = llvm.add %17, %11 : i64
    llvm.br ^bb2(%23 : i64)
  ^bb4:  // pred: ^bb2
    %24 = llvm.add %15, %13 : i64
    llvm.br ^bb1(%24 : i64)
  ^bb5:  // pred: ^bb1
    llvm.return
  }
  llvm.func @core_0_3() {
    %0 = llvm.mlir.addressof @inA_split1_cons_buff_1 : !llvm.ptr
    %1 = llvm.mlir.addressof @outC_join1_buff_1 : !llvm.ptr
    %2 = llvm.mlir.addressof @inA_split1_cons_buff_0 : !llvm.ptr
    %3 = llvm.mlir.addressof @outC_join1_buff_0 : !llvm.ptr
    %4 = llvm.mlir.constant(51 : i32) : i32
    %5 = llvm.mlir.constant(48 : i32) : i32
    %6 = llvm.mlir.constant(49 : i32) : i32
    %7 = llvm.mlir.constant(50 : i32) : i32
    %8 = llvm.mlir.constant(1 : i32) : i32
    %9 = llvm.mlir.constant(-1 : i32) : i32
    %10 = llvm.mlir.constant(16 : index) : i64
    %11 = llvm.mlir.constant(2 : index) : i64
    %12 = llvm.mlir.constant(0 : index) : i64
    %13 = llvm.mlir.constant(1 : index) : i64
    %14 = llvm.mlir.constant(9223372036854775807 : index) : i64
    llvm.br ^bb1(%12 : i64)
  ^bb1(%15: i64):  // 2 preds: ^bb0, ^bb4
    %16 = llvm.icmp "slt" %15, %14 : i64
    llvm.cond_br %16, ^bb2(%12 : i64), ^bb5
  ^bb2(%17: i64):  // 2 preds: ^bb1, ^bb3
    %18 = llvm.icmp "slt" %17, %10 : i64
    llvm.cond_br %18, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %19 = llvm.getelementptr %3[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %20 = llvm.getelementptr %2[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%20, %19) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %21 = llvm.getelementptr %1[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %22 = llvm.getelementptr %0[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%22, %21) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    %23 = llvm.add %17, %11 : i64
    llvm.br ^bb2(%23 : i64)
  ^bb4:  // pred: ^bb2
    %24 = llvm.add %15, %13 : i64
    llvm.br ^bb1(%24 : i64)
  ^bb5:  // pred: ^bb1
    llvm.return
  }
  llvm.func @core_0_2() {
    %0 = llvm.mlir.addressof @inA_split0_cons_buff_1 : !llvm.ptr
    %1 = llvm.mlir.addressof @outC_join0_buff_1 : !llvm.ptr
    %2 = llvm.mlir.addressof @inA_split0_cons_buff_0 : !llvm.ptr
    %3 = llvm.mlir.addressof @outC_join0_buff_0 : !llvm.ptr
    %4 = llvm.mlir.constant(51 : i32) : i32
    %5 = llvm.mlir.constant(48 : i32) : i32
    %6 = llvm.mlir.constant(49 : i32) : i32
    %7 = llvm.mlir.constant(50 : i32) : i32
    %8 = llvm.mlir.constant(1 : i32) : i32
    %9 = llvm.mlir.constant(-1 : i32) : i32
    %10 = llvm.mlir.constant(2 : index) : i64
    %11 = llvm.mlir.constant(16 : index) : i64
    %12 = llvm.mlir.constant(0 : index) : i64
    %13 = llvm.mlir.constant(9223372036854775807 : index) : i64
    %14 = llvm.mlir.constant(1 : index) : i64
    llvm.br ^bb1(%12 : i64)
  ^bb1(%15: i64):  // 2 preds: ^bb0, ^bb4
    %16 = llvm.icmp "slt" %15, %13 : i64
    llvm.cond_br %16, ^bb2(%12 : i64), ^bb5
  ^bb2(%17: i64):  // 2 preds: ^bb1, ^bb3
    %18 = llvm.icmp "slt" %17, %11 : i64
    llvm.cond_br %18, ^bb3, ^bb4
  ^bb3:  // pred: ^bb2
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %19 = llvm.getelementptr %3[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %20 = llvm.getelementptr %2[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%20, %19) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%7, %9) : (i32, i32) -> ()
    llvm.call @llvm.aie2.acquire(%6, %9) : (i32, i32) -> ()
    %21 = llvm.getelementptr %1[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    %22 = llvm.getelementptr %0[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<1024 x bf16>
    llvm.call @log2_bf16_1024(%22, %21) : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.call @llvm.aie2.release(%5, %8) : (i32, i32) -> ()
    llvm.call @llvm.aie2.release(%4, %8) : (i32, i32) -> ()
    %23 = llvm.add %17, %10 : i64
    llvm.br ^bb2(%23 : i64)
  ^bb4:  // pred: ^bb2
    %24 = llvm.add %15, %14 : i64
    llvm.br ^bb1(%24 : i64)
  ^bb5:  // pred: ^bb1
    llvm.return
  }
}

