# Two AlexNet blocks on CPU, MPI and CUDA

This course project asks what happens when several processes share the work of a convolutional network. It runs a forward pass on a synthetic RGB image and stops at a **13 × 13 × 256 feature map**. There are no trained weights, training loop or class predictions.

![Two convolution, ReLU and max-pooling stages followed by local response normalization (LRN)](docs/network.svg)

## Run without a GPU

From the repository root on Ubuntu or Debian, run as a regular user.

```sh
sudo apt-get update
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev python3
python3 scripts/check_cpu.py
```

The check builds all three CPU programs from scratch. It feeds them the same seeded input and weights, then compares the shape and all 43,264 values against serial at 1, 2 and 4 MPI ranks (relative tolerance 1e-5, absolute 1e-6).

To run individually, use the commands below. The standalone demos use random data in V1 and constants in V2, so their printed samples differ.

```sh
(cd final_project/v1_serial && make && ./template)
(cd final_project/v2_mpi_only/2.1_broadcast_all && make && mpirun -np 2 ./template)
(cd final_project/v2_mpi_only/2.2_scatter_halo && make && mpirun -np 2 ./template)
```

## What changed between versions

The table shows **historical mean seconds per run** (`mean_s`, rounded to three decimals). The timings predate the V2.2 fix for misaligned rows. Inputs and timing boundaries also differ across versions, so these figures cannot establish a fair CPU–GPU speedup or verify GPU correctness.

| Version | How it works | 1 process | 2 | 4 | Source |
|---|---|---:|---:|---:|---|
| V1 Serial | One CPU process runs both blocks. | 0.824 | — | — | [project_run_statistics.csv][stats] |
| V2.1 BroadcastAll | Every rank receives the full image and repeats all the work. | 0.975 | 0.962 | 1.066 | [project_run_statistics.csv][stats] |
| V2.2 ScatterHalo | Ranks compute separate rows with overlapping input borders, then gather the result. | 0.778 | 0.539 | 0.335 | [project_run_statistics.csv][stats] |
| V3 CUDA | One GPU runs the layer kernels. | 0.435 | — | — | [project_run_statistics.csv][stats] |
| V4 MPI + CUDA | MPI distributes tiles through host memory. Each rank runs CUDA on its tile. | 0.532 | 0.502 | 0.407 | [project_run_statistics.csv][stats] |

[stats]: analysis_exports/project_run_statistics.csv

![Historical runtime, speedup and efficiency from project_run_statistics.csv. ScatterHalo time fell as ranks increased while BroadcastAll time stayed roughly flat.](docs/results.png)

Speedup divides each version’s one-process mean by its mean at the given process count. Efficiency divides speedup by that count. Regenerate with `python3 scripts/plot_results.py` (requires Matplotlib).

## GPU builds and unfinished work

V3 and V4 require an NVIDIA GPU and the CUDA toolkit (`nvcc`). V4 also needs Open MPI and a GPU visible to each rank. Replace the example `sm_80` with your GPU architecture. These builds are outside the CPU workflow.

```sh
(cd final_project/v3_cuda_only && make clean && make GPU_ARCH_FLAGS=-arch=sm_80 && ./template)
(cd final_project/v4_mpi_cuda && make clean && make GPU_ARCH_FLAGS=-arch=sm_80 && mpirun -np 2 ./template)
```

V4’s [problem log](final_project/PROBLEMS.txt) records a four-rank crash and open questions about tile boundaries. Its output remains unverified here. [V5](final_project/v5_cuda_aware_mpi/) was meant to send GPU buffers directly through CUDA-aware MPI. Only a Makefile exists.

[Original combined notes, archived unchanged](docs/combined.md)
