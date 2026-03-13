; ModuleID = 'LLVMDialectModule'
source_filename = "LLVMDialectModule"
target triple = "aie2"

@inA_split1_cons_buff_1 = external global [1024 x bfloat]
@inA_split1_cons_buff_0 = external global [1024 x bfloat]
@inA_cons_buff_1 = external global [4096 x bfloat]
@inA_cons_buff_0 = external global [4096 x bfloat]
@inA_split0_cons_buff_1 = external global [1024 x bfloat]
@inA_split0_cons_buff_0 = external global [1024 x bfloat]
@inA_split2_cons_buff_1 = external global [1024 x bfloat]
@inA_split2_cons_buff_0 = external global [1024 x bfloat]
@inA_split3_cons_buff_1 = external global [1024 x bfloat]
@inA_split3_cons_buff_0 = external global [1024 x bfloat]
@outC_join1_buff_1 = external global [1024 x bfloat]
@outC_join1_buff_0 = external global [1024 x bfloat]
@outC_join0_buff_1 = external global [1024 x bfloat]
@outC_join0_buff_0 = external global [1024 x bfloat]
@outC_join2_buff_1 = external global [1024 x bfloat]
@outC_join2_buff_0 = external global [1024 x bfloat]
@outC_join3_buff_1 = external global [1024 x bfloat]
@outC_join3_buff_0 = external global [1024 x bfloat]
@outC_buff_1 = external global [4096 x bfloat]
@outC_buff_0 = external global [4096 x bfloat]
@outC_cons = external global [4096 x bfloat]
@outC = external global [4096 x bfloat]
@outC_join3_cons = external global [1024 x bfloat]
@outC_join3 = external global [1024 x bfloat]
@outC_join2_cons = external global [1024 x bfloat]
@outC_join2 = external global [1024 x bfloat]
@outC_join0_cons = external global [1024 x bfloat]
@outC_join0 = external global [1024 x bfloat]
@outC_join1_cons = external global [1024 x bfloat]
@outC_join1 = external global [1024 x bfloat]
@inA_split3_cons = external global [1024 x bfloat]
@inA_split3 = external global [1024 x bfloat]
@inA_split2_cons = external global [1024 x bfloat]
@inA_split2 = external global [1024 x bfloat]
@inA_split0_cons = external global [1024 x bfloat]
@inA_split0 = external global [1024 x bfloat]
@inA_cons = external global [4096 x bfloat]
@inA = external global [4096 x bfloat]
@inA_split1_cons = external global [1024 x bfloat]
@inA_split1 = external global [1024 x bfloat]

declare void @debug_i32(i32)

declare void @llvm.aie2.put.ms(i32, i32)

declare { i32, i32 } @llvm.aie2.get.ss()

declare void @llvm.aie2.mcd.write.vec(<16 x i32>, i32)

declare <16 x i32> @llvm.aie2.scd.read.vec(i32)

declare void @llvm.aie2.acquire(i32, i32)

declare void @llvm.aie2.release(i32, i32)

declare void @log2_bf16_1024(ptr, ptr)

define void @core_0_5() {
  br label %1

1:                                                ; preds = %9, %0
  %2 = phi i64 [ %10, %9 ], [ 0, %0 ]
  %3 = icmp slt i64 %2, 9223372036854775807
  br i1 %3, label %4, label %11

4:                                                ; preds = %7, %1
  %5 = phi i64 [ %8, %7 ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 16
  br i1 %6, label %7, label %9

7:                                                ; preds = %4
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split3_cons_buff_0, ptr @outC_join3_buff_0)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split3_cons_buff_1, ptr @outC_join3_buff_1)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  %8 = add i64 %5, 2
  br label %4

9:                                                ; preds = %4
  %10 = add i64 %2, 1
  br label %1

11:                                               ; preds = %1
  ret void
}

define void @core_0_4() {
  br label %1

1:                                                ; preds = %9, %0
  %2 = phi i64 [ %10, %9 ], [ 0, %0 ]
  %3 = icmp slt i64 %2, 9223372036854775807
  br i1 %3, label %4, label %11

4:                                                ; preds = %7, %1
  %5 = phi i64 [ %8, %7 ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 16
  br i1 %6, label %7, label %9

7:                                                ; preds = %4
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split2_cons_buff_0, ptr @outC_join2_buff_0)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split2_cons_buff_1, ptr @outC_join2_buff_1)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  %8 = add i64 %5, 2
  br label %4

9:                                                ; preds = %4
  %10 = add i64 %2, 1
  br label %1

11:                                               ; preds = %1
  ret void
}

define void @core_0_3() {
  br label %1

1:                                                ; preds = %9, %0
  %2 = phi i64 [ %10, %9 ], [ 0, %0 ]
  %3 = icmp slt i64 %2, 9223372036854775807
  br i1 %3, label %4, label %11

4:                                                ; preds = %7, %1
  %5 = phi i64 [ %8, %7 ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 16
  br i1 %6, label %7, label %9

7:                                                ; preds = %4
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split1_cons_buff_0, ptr @outC_join1_buff_0)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split1_cons_buff_1, ptr @outC_join1_buff_1)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  %8 = add i64 %5, 2
  br label %4

9:                                                ; preds = %4
  %10 = add i64 %2, 1
  br label %1

11:                                               ; preds = %1
  ret void
}

define void @core_0_2() {
  br label %1

1:                                                ; preds = %9, %0
  %2 = phi i64 [ %10, %9 ], [ 0, %0 ]
  %3 = icmp slt i64 %2, 9223372036854775807
  br i1 %3, label %4, label %11

4:                                                ; preds = %7, %1
  %5 = phi i64 [ %8, %7 ], [ 0, %1 ]
  %6 = icmp slt i64 %5, 16
  br i1 %6, label %7, label %9

7:                                                ; preds = %4
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split0_cons_buff_0, ptr @outC_join0_buff_0)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  call void @llvm.aie2.acquire(i32 50, i32 -1)
  call void @llvm.aie2.acquire(i32 49, i32 -1)
  call void @log2_bf16_1024(ptr @inA_split0_cons_buff_1, ptr @outC_join0_buff_1)
  call void @llvm.aie2.release(i32 48, i32 1)
  call void @llvm.aie2.release(i32 51, i32 1)
  %8 = add i64 %5, 2
  br label %4

9:                                                ; preds = %4
  %10 = add i64 %2, 1
  br label %1

11:                                               ; preds = %1
  ret void
}

!llvm.module.flags = !{!0}

!0 = !{i32 2, !"Debug Info Version", i32 3}
