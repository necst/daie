# vector_env_accuracy

Exhaustive BF16 vector inverse run over all `2**16` input bit patterns.

This example applies `inv_aie2_bf16` once per input value across a `65536`-element
buffer and reports timing plus a compact output summary. It does not perform
host-side accuracy verification.

## Usage

```sh
make
make run
```
