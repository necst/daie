# Prebuilt VCK5000 hardware images

These gzip-compressed tar archives contain the existing hardware images collected from arch-shared-students. The accuracy and Hephaestus paths come from Hpps24-fpga2aie/Versal. The hybrid paths come from the seven configuration directories under ~/xclbins. The archive preserves directory names because many configurations share the filename overlay_hw.xclbin.

| Archive | Images | Contents |
| --- | ---: | --- |
| accuracy-daie.tar.gz | 8 | Seven DAIE FP32 primitives and the vendor reciprocal baseline, in the two original accuracy bundle layouts. |
| accuracy-scalar.tar.gz | 6 | Final scalar log, log2, log10, exp, exp2 and exp10 hardware images. |
| hephaestus.tar.gz | 5 | BRAM, URAM, URAM v2, scalar 1+1 ablation and the separately named scalar-libm project. |
| hybrid.tar.gz | 7 | Hybrid 1+1, 1+8, 1+8-B, 1+16, 1+32-16-2, 1+32-32-1 and 1+32-8-4 configurations. |

From this directory, unpack and verify the individual images on Linux:

~~~bash
mkdir vck5000-runtime
for archive in accuracy-daie.tar.gz accuracy-scalar.tar.gz hephaestus.tar.gz hybrid.tar.gz; do
  tar -xzf "$archive" -C vck5000-runtime
done
(cd vck5000-runtime && sha256sum -c ../SHA256SUMS)
~~~

Build the bundled XRT hosts using the instructions in [AE.md](../../AE.md#vck5000-hardware-images-accuracy-and-mutual-information). The accuracy bundles target xilinx_vck5000_gen4x8_qdma_2_202220_1. The original four DAIE/vendor images use 16,777,216 FP32 inputs per launch and the four updated DAIE images use 1,048,576. The checksums identify the collected binaries. Attribution of individual case-study images to plotted points still requires the corresponding run records.
