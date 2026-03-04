for size in 512 1024 2048 4096 8192; do
    for threads in 1 2 4 8 16 32 64 128; do
        ./similarity_omp $size $size $threads
    done
done