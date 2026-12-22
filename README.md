# Adaptive Cascade

Online distribution optimization and symbolic IR mutation built on top of the [Cascade](https://github.com/cascade-artifacts-designs/cascade-meta) RISC V fuzzer repository by [Flavien Solt](https://chocoresearch.com).

## Overview

Cascade builds entangled RISC V programs in two stages. It first generates symbolic basic blocks with placeholder producer and consumer instructions and deferred branch opcodes, and then runs a fast Spike pass to lock in control flow offsets and memory addresses. Mutating a resolved program breaks downstream register values and crashes entanglement, leaving only 3.3 percent to 8.0 percent of mutated programs valid on Rocket and VexRiscv.

This project adds pre resolution symbolic IR mutation on top of online saturation aware natural evolution strategies (SANES) without modifying RTL designs. High rarity seeds are stored in a compact frontier corpus and mutated at the symbolic IR level before re running Spike resolution, so all downstream control and memory offsets automatically re entangle with 100 percent program validity. Three symbolic operators are combined through an online bandit, prefix forking with suffix resynthesis, zero shift basic block splicing in free memory for CSR, privilege override load, FMA cancellation, and MulDiv paths, and in place pipeline hazard and boundary data perturbation.

## Findings

All experiments use paired seeds (101, 202, 303), identical worker counts, tmpfs ELF generation, and end to end wall clock timing inside the Cascade artifact container. Across 542 live mutated evaluations on all five cores and 170 standalone formal checks, symbolic IR mutation produced zero invalid programs (100 percent validity).

On PicoRV32 (188 muxes) symbolic IR mutation reaches the 156.0 mux ceiling 14.08x faster than Static Cascade. On Kronos (188 muxes) it reaches the 161.0 static ceiling 3.61x faster versus 3.44x for stateless SANES. On VexRiscv (636 muxes, 45s) Static Cascade plateaus at 504.7 muxes and SANES reaches 518.3, while IR mutation reaches 520.0 mean muxes (peaking at 523, up to 526 with block splicing) and reaches static final coverage 3.29x faster. On 64 bit Rocket (2268 muxes, 65s) Static Cascade reaches 973.7 muxes and SANES reaches 977.7, while IR mutation reaches 980.3 mean muxes (peaking at 986, winning all 3 seeds) and reaches static final coverage 2.49x faster. On out of order BOOM (7772 muxes, 140s) combining cross core Rocket transfer with surgical late stage block splicing reaches 5390.7 mean muxes (peaking at 5439) versus 5388.3 for transfer alone, 5383.7 for cold start SANES, and 5376.0 for Static Cascade.

![](figures/coverage.png)

Post resolution edits and single instruction insertions fail on 92 percent to 100 percent of trials, whereas pre resolution symbolic IR mutation maintains 100 percent validity and automatically ramps both privilege rate and mutation rate as shallow datapath muxes saturate.

![](figures/curriculum.png)

An ablation on 64 bit Rocket shows steady gains across operators, moving from 973.7 (Static Cascade) to 975.0 (zero shift splice only) to 976.7 (in place hazard only) to 977.7 (stateless SANES) to 980.3 (combined IR mutation). Guided solely by mux coverage, symbolic IR mutation also triggers compound hardware bugs more reliably, hitting Rocket R1 on 3 of 8 seeds in 29.2s mean hit time (2.04x faster than the single 59.6s static hit and ahead of 2 of 8 hits for SANES) and triggering Kronos K3 in 26.1s (unhit across all 13 seeds by both Static Cascade and stateless SANES).

![](figures/ablation.png)

Program generation, re entanglement, and RTL simulation dominate runtime while policy updates take less than 0.1 ms per test case, yielding consistent wall clock speedups across cores.

![](figures/runtime.png)

## Usage

Inside the Cascade artifact container, pass the target design, duration in seconds, and worker count to the runner script.

```
python3 run.py vexriscv 45 3
python3 run.py rocket 65 3
python3 run.py boom 140 2 transfermutate
```
