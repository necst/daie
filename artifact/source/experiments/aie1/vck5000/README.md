# VCK5000 image presets

Run `python3 build.py list` for every preset and its exact path inside the image archives. `python3 build.py prepare PRESET NEW_DIRECTORY` creates a standalone editable hardware project with a build.sh script. The family base files are shared. presets.json records each preset's upstream project, file substitutions, build settings and image path.

## Accuracy

| Preset | Function selector | FP32 inputs per launch |
| --- | --- | ---: |
| daie-inv, vendor-inv | inv, using DAIE or vendor aie::inv | 16,777,216 |
| daie-log2, daie-exp2 | log2, exp2 | 16,777,216 |
| daie-log, daie-log10, daie-exp, daie-exp10 | log, log10, exp, exp10 | 1,048,576 |
| scalar-log, scalar-log2, scalar-log10, scalar-exp, scalar-exp2, scalar-exp10 | FUNCTION_ID 0 through 5 in the listed order | 1,048,576 |

DAIE presets set `DAIE_ACCURACY_EVAL_FUNC` and `DAIE_ACCURACY_EVAL_COUNT`. Scalar presets set the make target and `EVALUATION_COUNT`. Use `--count N` on prepare or build to change the launch count for an exploratory build. Use a multiple of eight. The packaged sweep drivers assume the paper counts. A custom-count host launch must send and receive the compiled count.

## Mutual information

The image dimensions passed to the host are runtime parameters. The paper uses square images of side 512, 1024, 2048 and 4096. All archived movers process 512²-pixel blocks.

The following are compile-time definitions from the selected project. After prepare, edit `common/constants.h` for the hybrid graph selection and its active `KERNEL_ROWS`, `KERNEL_COLUMNS`, and `REDUCERS` block. The histogram and entropy definitions are in `data_movers/mutualInfo/mutual_info.hpp` for hybrids and `data_movers/mutual_info.hpp` for PL-only designs. `DIMENSION` is the block side, `N_COUPLES_MAX` bounds the block count, and the two PE counts control histogram and entropy parallelism. `MIN_HIST_BITS` sets histogram width. Use a topology preset to change shape because graph connections, kernels and linker streams must agree. A custom block dimension also requires matching host padding and block-count calculations.

| Preset | GRAPH | DIMENSION | N_COUPLES_MAX | HIST_PE | ENTROPY_PE | MIN_HIST_BITS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1+1 | ONE_JOINT_ONE_MARGINAL | 512 | 256 | 32 | 8 | 32 |
| 1+8 | FOUR_BY_TWO_SYS_ARR | 512 | 64 | 32 | 8 | 32 |
| 1+8-B | FOUR_BY_TWO_SYS_ARR | 512 | 64 | 16 | 8 | 25 |
| 1+16 | EIGHT_BY_TWO_SYS_ARR | 512 | 64 | 32 | 8 | 32 |
| 1+32-16-2 | SIXTEEN_BY_TWO_SYS_ARR | 512 | 64 | 32 | 8 | 32 |
| 1+32-32-1 | THIRTYTWO_BY_ONE_SYS_ARR | 512 | 64 | 32 | 8 | 32 |
| 1+32-8-4 | EIGHT_BY_FOUR_SYS_ARR | 512 | 64 | 32 | 8 | 32 |
| scalar_1plus1 | ONE_JOINT_ONE_MARGINAL | 512 | 256 | 32 | 8 | 32 |
| scalar-libm | ONE_JOINT_ONE_MARGINAL | 512 | 256 | 32 | 8 | 32 |
| bram | — | 512 | 64 | 16 | 16 | 25 |
| uram | — | 512 | 64 | 32 | 32 | 25 |
| uram_v2 | — | 512 | 64 | 32 | 32 | 32 |

## Source provenance

Sources were collected from the Versal development checkout of Hpps24-fpga2aie (parent revision 872de903e9a047c4d7e085b647c97ca45ec4aab9), including local experiment files. The 1+8-B source was recovered from that revision's Hpps24-fpga2aie-1+8-BRAM directory. The 1+1 and 1+8-B source associations follow their design labels. Their archived binaries could not be tied to a matching build output by checksum. The original image checksums are distributed with the archives.

See the [artifact instructions](../../../../AE.md#vck5000-hardware-images-accuracy-and-mutual-information) for the accuracy and MI host commands.
