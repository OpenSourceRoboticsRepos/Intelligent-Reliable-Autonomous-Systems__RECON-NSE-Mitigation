#### Headless, CPU-only demo image for RECON (ICRA 2025, "Mitigating Side Effects in
#### Multi-Agent Systems Using Blame Assignment").
####
#### Pure Python: tabular value iteration / lexicographic value iteration (LVI) on the
#### salp, overcooked and warehouse grid MDPs, plus scikit-learn linear regression for the
#### generalized RECON variants. No GPU, no ROS, no network training.
####
#### Build (from the repository root):
####   docker build -t osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo .
####
#### Run the default demo: the paper's Fig. 4 experiment ("varying % of agents undergoing
#### policy update", 25 agents, 5 test grids) for the salp and warehouse domains, then a
#### comparison of the recomputed NSE penalties with the authors' bundled sim_results
#### (the data behind Fig. 4); about 3.2 h on 3 CPUs. Prints "[demo] RESULT: PASS|FAIL" and exits 0|1:
####   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_recon \
####     osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo
####
#### Options (environment variables, see docker/run_demo.py):
####   -e DEMO_DOMAINS=salp,warehouse   comma list of salp|warehouse|overcooked
####                                     (overcooked is very slow: hours on 3 CPUs)
####   -e DEMO_OUT=/out                 output folder (default: a fresh tempfile directory);
####                                     mount a host folder there to keep results and figures
####
#### Quick check (Naive policy NSE per grid only, criterion (a); minutes instead of hours):
####   docker run ... osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo \
####     python3 /opt/recon/docker/run_demo.py --naive-only
####
#### Full upstream pipeline (all three domains, Fig. 4 + Fig. 5 + plots; many hours):
####   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_recon \
####     osrr/intelligent-reliable-autonomous-systems__recon-nse-mitigation:demo \
####     python3 /opt/recon/docker/run_demo.py --full
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MAKEFLAGS=-j3

WORKDIR /opt/recon
COPY requirements.txt /opt/recon/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /opt/recon

RUN useradd --create-home --uid 1000 recon
USER recon

CMD ["python3", "/opt/recon/docker/run_demo.py"]
