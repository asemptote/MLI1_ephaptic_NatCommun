# MLI1 ephaptic signalling: analysis and simulation code

Code for *Large-scale convergence allows synchronously firing molecular layer interneuron
networks to ephaptically control Purkinje cell spike timing* (Nature Communications).

| Figure | What | Script | Input |
|--------|------|--------|-------|
| 5k-n | In vivo MLI1-MLI1-PC triplets: selection (16 convergent triplets) and the 0.01 spk exclusion (8 kept, 16 MLI-PC measurements), synchronous vs asynchronous CCGs and paired t-tests | `triplets/invivo_bothinhib.py` (selection in `triplets/invivo_select.py`) | Neuropixels unit files (see "Triplet analysis") |
| 5g-j | Slice triplets: the same exclusion (7 of 10 triplets, 14 measurements) and averaged CCGs | `triplets/slice_drop2.py` | `triplets/results/slice_bothinhib_*.itx` (per-pair CCGs exported from Igor Pro) |
| 6c,d (top) | Network of electrically coupled MLI1s: firing rates, MLI1-MLI1 CCGs and coincident spikes per MLI1a spike | `simulation/sim_ephaptic.py`, then `simulation/fig6_export.py` | none (simulated) |
| 6b, 6d (bottom), 6f | Direct ephaptic signal, indirect signal (CCG convolved with the direct signal) and totals for N = 5, 15, 25 | `simulation/fig6_convolution.py` | `simulation/fig6_data/xcorr_post_Hz.csv` |

`simulation/fig6_data/` holds the exported results of the simulation batch used in the
paper (10 network seeds x 6 injected currents, 10 s each, first 1 s discarded), so Fig. 6b,d,f
can be regenerated without rerunning the network. In `rate_scatter.csv`,
`post_spikes_per_trigger_<I>` is the number of MLI1b spikes within +/-1 ms per MLI1a spike
and `pre_rate_Hz_<I>` is the MLI1a firing rate (Fig. 6c axes), for injected current `<I>` pA.

## Triplet analysis

The in vivo analysis reads two MATLAB (v7.3) files per Neuropixels recording, laid out as

    $EPHAPTIC_DATA/<recording>/units_<recording>.mat
    $EPHAPTIC_DATA/<recording>/unitCCGPairs_<recording>.mat

for the recordings `20250220_ephaptic_3606_g0`, `20250226_ephaptic_3606_g0`,
`20250320_ephaptic_3610_g0`, `20250612_ephaptic_3611_g0` and `20250613_ephaptic_3613_g0`.

    pip install -r triplets/requirements.txt
    export EPHAPTIC_DATA=/path/to/neuropixels/recordings
    cd triplets
    python invivo_bothinhib.py
    python slice_drop2.py

Each script writes a log of its results, and Igor text waves for plotting, to
`triplets/results/`.

## Network simulation (Fig. 6c,d)

Requires Linux or macOS with a C++ compiler (ANNarchy generates and compiles C++).

    pip install -r simulation/requirements.txt
    cd simulation
    python sim_ephaptic.py run_sim sim_name ephaptic str
    python fig6_export.py ../output/<date>_ephaptic
    python fig6_convolution.py ../output/<date>_ephaptic/fig6_data

`run_sim` compiles the network, calibrates each MLI1's leak potential to the 20 Hz
uncoupled target under background conductance noise, and then runs the 60 recordings. Off
a SLURM cluster these run locally, 16 at a time. Set `SIM_OUTPUT_DIR` and `SIM_RUN_DIR` to
change where outputs and compiled networks go (default `../output` and `../runs`). A
`sim_name` ending in `_test` runs only 2 recordings. On a SLURM cluster, set `local False bool`
to submit with `sbatch`. `fig6_export.py --cuda` computes the CCGs on a GPU (needs cupy).

Model parameters are in `simulation/net_model_base.toml` and Extended Data Table 1.
Because of differences in compiler and random-number streams, a rerun reproduces the
figure statistically rather than bit for bit.

## License

MIT
