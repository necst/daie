# VCK5000 Table VIII evidence

Follow the [image extraction and offline inspection instructions](../../AE.md#vck5000-hardware-images-accuracy-and-mutual-information). The inspection was run on all 26 SHA-256-verified images from the `ae/vck5000-images` branch using XRT 2023.2 (`xclbinutil` 2.16.0).

| Paper configuration | Image preset | AIE compute tiles | Packaged DATA_CLK (MHz) | Achieved PL clock (MHz) | Full Vivado report |
| --- | --- | ---: | ---: | ---: | --- |
| HEPHAESTUS B-25 | `bram` | 0 | 210 | 210.8 | [bram.rpt](bram.rpt) |
| HEPHAESTUS U-25 | `uram` | 0 | 217 | 217.6 | [uram.rpt](uram.rpt) |
| HEPHAESTUS U-32 | `uram_v2` | 0 | 215 | 215 | [uram_v2.rpt](uram_v2.rpt) |
| AIE-EPE scalar | `scalar_1plus1` | 3 | 326 | 326.2 | [scalar_1plus1.rpt](scalar_1plus1.rpt) |
| AIE-EPE (1,1) | `1+1` | 3 | 326 | 326.2 | Unavailable |
| AIE-EPE (4,2) | `1+8` | 12 | 323 | 323.6 | [1+8.rpt](1+8.rpt) |
| AIE-EPE (8,2) | `1+16` | 24 | 316 | 316 | [1+16.rpt](1+16.rpt) |
| AIE-EPE (8,4) | `1+32-8-4` | 40 | 320 | 320.7 | [1+32-8-4.rpt](1+32-8-4.rpt) |
| AIE-EPE (16,2) | `1+32-16-2` | 48 | 324 | 324.4 | [1+32-16-2.rpt](1+32-16-2.rpt) |

The eight available reports for Table VIII reproduce the printed REG, LUT, BRAM, URAM and DSP percentages, and their AIE tile counts agree with the image metadata. The ninth archived report is for the separately packaged `scalar-libm` image. The [manifest](manifest.csv) records the SHA-256 of each build's `hw/overlay_hw.xclbin` and its source project under `Hpps24-fpga2aie/Versal/`. The reports are the corresponding `hw/_x/reports/link/imp/impl_1_full_util_routed.rpt` files. The DAIE `1+1` and both scalar images agree on embedded routed PL compute-unit counts, AIE tile count, and clocks. Whole-design utilization for DAIE `1+1` still needs its own matched report.

Table VIII lists 215 MHz for B-25 and 218 MHz for U-25. The archived B-25 image reports 210.8 MHz achieved and 210 MHz in the packaged clock topology. The U-25 image reports 217.6 MHz achieved, which rounds to 218 MHz, and 217 MHz in the packaged topology. The other printed clocks agree with packaged `DATA_CLK`.

`MEM_TOPOLOGY` and `CONNECTIVITY` describe addressable banks and kernel bindings. For physical BRAM and URAM used by the complete design, including platform and interconnect logic, read the Vivado report rows. For example, preset `1+8` exposes `MC_NOC0` as its used DDR bank, while its routed design uses 49 BRAM tiles and 268 URAM blocks. `SYSTEM_METADATA` also records routed counts for individual compute units. Empty fields in those records are preserved as empty. Runtime power from `xbutil` requires board telemetry during the workload. The images and utilization reports do not carry those measurements.
