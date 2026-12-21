# CLAUDE.md

This file gives guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Code for "Mitigating Side Effects in Multi-Agent Systems Using Blame Assignment" (P. Rustagi, S. Saisubramanian, ICRA 2025, arXiv 2405.04702). Robots with independent tasks share an environment; their *joint* states cause negative side effects (NSEs). The problem is a bi-objective lexicographic Dec-MDP. A metareasoner computes each agent's blame for the joint NSE penalty with counterfactuals (RECON), turns it into a per-agent penalty `R_blame`, and the selected agents recompute their policies with lexicographic value iteration (task reward first, then NSE, with slack). Generalized RECON fits a linear regression on (state features → blame) to extend the blame to unseen states, with or without counterfactual training data. Baselines: Naive (task-optimal), Difference Reward, Considerate Reward.

Pure Python: tabular value iteration, no neural networks, no ROS. The TurtleBot experiment (Table III) is not in the repository.

## Build / install

```bash
pip install -r requirements.txt     # pinned: numpy 1.26.4, scipy 1.14.1 (needs Python >= 3.10), scikit-learn 1.3.2, matplotlib 3.8.2, simple-colors
```

## Run

```bash
python main.py   # all three domains: Fig. 4 sim, Fig. 5 sim, plots; writes sim_results/<domain>/ and training_data/
```

Run time is dominated by overcooked (Table II: up to ~5 h per method for 100 agents); salp and warehouse take minutes to tens of minutes. Scripts use paths relative to the current directory. `read_grid.py` rewrites the grid file it reads (strips the trailing newline) and the sims overwrite the bundled `sim_results/` and `training_data/`, so run in a copy if the checkout must stay clean.

## Architecture

- `main.py` — loops over domains 0 salp, 1 overcooked, 2 warehouse; calls the three steps below.
- `varying_corrected_agent.py` — Fig. 4: 25 agents, 10–100 % of them (ranked by blame under the Naive policy) updated; writes `Vary_NSE_*.txt` (rows = %, columns = grid).
- `effect_of_generalization.py` — Fig. 5 and Table II: 10/20/50/75/100 agents, 50 % updated; writes `NSE_*_tracker.txt`, `Time_*_tracker.txt` (minutes).
- `get_plots.py`, `display.py` — Matplotlib figures into `sim_results/<domain>/Figures/` (call `plt.show()`; use `MPLBACKEND=Agg` headless).
- `salp_mdp.py`, `overcooked_mdp.py`, `warehouse_mdp.py` — per-domain Agent (state space, transitions, rewards, `generalize_Rblame_*`) and Environment (grid, joint NSE penalty `R_N`, log form of Eq. 4).
- `metareasoner.py` — joint NSE states along paths, blame breakdown, R_blame for RECON / DR / Considerate, counterfactual training data.
- `value_iteration.py` — `value_iteration` (Naive) and `LVI` (lexicographic VI) with mode strings `recon`, `gen_recon_wo_cf`, `gen_recon_w_cf`, `DR`, `considerate`.
- `compute_policy.py` — thin wrappers that compute a policy and roll it out.
- `grids/<domain>/test_grid{0..4}.txt` — the five test instances per domain; `sim_results/` — the authors' results behind Figs. 4–5 and Table II.

## Docker (replication)

Added for the OSRR replication (untracked files only): `Dockerfile`, `.dockerignore`, `docker/run_demo.py`, this file.

```bash
docker build -t osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_recon \
  osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo
```

The default command reruns the Fig. 4 experiment for salp and warehouse in a temporary working copy and compares the NSE penalties with the bundled `sim_results` (criterion in the `docker/run_demo.py` docstring), printing `[demo] RESULT: PASS|FAIL`. `-e DEMO_DOMAINS=salp,warehouse,overcooked` selects domains, `-e DEMO_OUT=/out` (with a mounted folder) keeps the outputs, `python3 /opt/recon/docker/run_demo.py --full` runs the upstream `main.py`. CPU only; runs as non-root user `recon`.
