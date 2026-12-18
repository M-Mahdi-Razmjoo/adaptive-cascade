# Adaptive Cascade

Online distribution optimization and cross core transfer built on top of the [Cascade](https://github.com/cascade-artifacts-designs/cascade-meta) RISC V fuzzer repository by [Flavien Solt](https://chocoresearch.com).

## Overview

Cascade uses static instruction weights and fixed privilege probabilities across a fuzzing campaign. Early in execution, common datapath multiplexers saturate quickly, while privilege transitions, traps, CSR accesses, and pipeline flushes remain undersampled.

This project wraps the Cascade Python generator in a 12 dimensional parameter vector without modifying RTL designs or altering asymmetric ISA presimulation checks. An online natural evolution strategy coupled to empirical coverage saturation (SANES) adapts the generator distribution in under 0.06 ms per test case on CPU. Because the parameter space is shared across RV64GC cores, a post saturation distribution learned on fast Rocket runs can also warm start expensive out of order BOOM runs.

## Findings

All experiments use paired seeds (101, 202, 303), identical worker counts, tmpfs ELF generation, and end to end wall clock timing inside the Cascade artifact container.

On PicoRV32 (188 muxes) both methods reach the 156.0 mux ceiling. On Kronos (188 muxes) SANES reaches the 161 mux static ceiling 3.44x faster and unlocks 162 muxes. On VexRiscv (636 muxes) Static Cascade plateaus at 504.7 muxes while SANES reaches 517.7 mean muxes across all seeds and reaches the static final coverage 2.97x faster. On Rocket (2268 muxes) SANES reaches 979.0 mean muxes (peaking at 986 versus 974.0 static, winning all 3 seeds) and reaches the static final coverage 1.43x faster. On BOOM (7772 muxes, 140s runs) transferring the learned Rocket distribution reaches 5388.3 mean muxes (peaking at 5429) versus 5383.7 for cold start SANES and 5376.0 for Static Cascade while running 38 percent more test cases.

![](figures/coverage.png)

Once shallow datapath wires saturate, SANES automatically increases privilege unlock probability from 5 percent toward 42 percent and raises CSR, fence, and trap weights by 8x to 13x.

![](figures/curriculum.png)

An ablation on 64 bit Rocket confirms steady gains across components, progressing from 974.0 (default weights) to 975.3 (uniform random parameters) to 977.3 (SANES without rarity) to 979.0 (full SANES with bounded rarity). Guided solely by mux coverage, SANES also triggers compound bugs faster, hitting Rocket R1 in 25.9s mean time versus 59.9s static and Kronos K3 in 12.6s (unhit in static runs).

![](figures/ablation.png)

Optimizer updates take less than 0.06 ms per program (under 0.008 percent of total runtime), keeping execution purely bound by program generation and RTL simulation.

![](figures/runtime.png)

## Usage

Inside the Cascade artifact container, pass the target design, duration in seconds, and worker count to the runner script.

```
python3 run.py vexriscv 45 3
python3 run.py rocket 65 3
python3 run.py boom 140 2 transfer
```
