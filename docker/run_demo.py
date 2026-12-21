#!/usr/bin/env python3
"""Headless demo for RECON (ICRA 2025): reruns the paper's Fig. 4 experiment.

For each requested domain it runs ``varying_corrected_agent.run_varying_corrected_agents_sim``
(25 agents; 10/20/50/75/100 % of them, ranked by blame, update their policy) on the test
grids, in a working copy of the repository, so that the image's files are never modified
(``read_grid.py`` rewrites grid files and the simulation writes ``training_data/`` and
``sim_results/``). It then compares the recomputed NSE penalties with the authors' bundled
``sim_results/<domain>/Vary_NSE_*.txt`` (the data plotted in Fig. 4).

Pass criterion (fixed before the first run), for every domain:
  (a) Naive NSE penalty of every grid within 1 % of the bundled value;
  (b) with 100 % of the agents updated, mean NSE of RECON and of Generalized RECON w/ cf
      is below the mean Naive NSE (the paper's Fig. 4 claim);
  (c) mean NSE of RECON and of Generalized RECON w/ cf over all (%, grid) cells within
      10 % of the bundled mean.

``--naive-only`` recomputes only the Naive NSE per grid (criterion (a)), in minutes.
"""
import argparse
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOMAINS = {
    'salp': ('salp_mdp', 'SalpAgent', 'SalpEnvironment', 'SalpMetareasoner'),
    'overcooked': ('overcooked_mdp', 'OvercookedAgent', 'OvercookedEnvironment',
                   'OvercookedMetareasoner'),
    'warehouse': ('warehouse_mdp', 'WarehouseAgent', 'WarehouseEnvironment',
                  'WarehouseMetareasoner'),
}
METHODS = [('Naive', 'Vary_NSE_Naive.txt'), ('DR', 'Vary_NSE_DR.txt'),
           ('Considerate', 'Vary_NSE_CONSIDERATE.txt'), ('RECON', 'Vary_NSE_RECON.txt'),
           ('GenRECON_cf', 'Vary_NSE_GEN_RECON_with_cf.txt')]
PCT = [10, 20, 50, 75, 100]


def make_workdir(out):
    work = os.path.join(out, 'recon')
    ignore = shutil.ignore_patterns('.git', 'docker', '__pycache__', 'Figures')
    shutil.copytree(SRC, work, ignore=ignore)
    for dom in DOMAINS:
        os.makedirs(os.path.join(work, 'sim_results', dom, 'Figures'), exist_ok=True)
    return work


def load(path, n_grids):
    return np.atleast_2d(np.loadtxt(path, dtype=float))[:, :n_grids]


def load_naive(path, n_grids):
    """Naive NSE per grid. The code writes a 1 x grids row; the bundled files are a
    5 x 5 matrix with identical rows (overcooked, warehouse) or a column (salp)."""
    a = np.atleast_2d(np.loadtxt(path, dtype=float))
    if a.shape[0] > 1 and a.shape[1] > 1:
        a = a[0]
    return a.ravel()[:n_grids]


def naive_only(domain, n_grids):
    """Recompute only the Naive policy NSE per grid (the first step of Fig. 4)."""
    mod_name, agent_cls, env_cls, mr_cls = DOMAINS[domain]
    mdp = importlib.import_module(mod_name)
    meta = importlib.import_module('metareasoner')
    compute_policy = importlib.import_module('compute_policy')
    nse = []
    for i in range(n_grids):
        grid = getattr(mdp, env_cls)(25, (10, 15), 'grids/%s/test_grid%d.txt' % (domain, i))
        agents = [getattr(mdp, agent_cls)(k, grid) for k in range(25)]
        mr = getattr(meta, mr_cls)(agents, grid)
        agents = [a.reset() for a in agents]
        for a in agents:
            a.Pi = compute_policy.NaivePolicy(a)
        _, values = mr.get_jointstates_and_NSE_list(agents)
        _, value = mr.get_total_R_and_NSE_from_path(agents, values)
        nse.append(value)
    ref = load_naive(os.path.join(SRC, 'sim_results', domain, 'Vary_NSE_Naive.txt'), n_grids)
    print('[demo] %s Naive NSE per grid ours   : %s' % (domain, ' '.join('%.2f' % v for v in nse)))
    print('[demo] %s Naive NSE per grid bundled: %s' % (domain, ' '.join('%.1f' % v for v in ref)))
    return bool(np.all(np.abs(np.array(nse) - ref) <= 0.01 * np.abs(ref)))


def run_fig4(domain):
    mod_name, agent, env, mr = DOMAINS[domain]
    mdp = importlib.import_module(mod_name)
    meta = importlib.import_module('metareasoner')
    sim1 = importlib.import_module('varying_corrected_agent')
    sim1.run_varying_corrected_agents_sim(domain, getattr(mdp, agent), getattr(mdp, env),
                                          getattr(meta, mr))


def compare(domain, work, n_grids):
    ref_dir = os.path.join(SRC, 'sim_results', domain)
    new_dir = os.path.join(work, 'sim_results', domain)
    ref = {m: load(os.path.join(ref_dir, f), n_grids) for m, f in METHODS[1:]}
    new = {m: load(os.path.join(new_dir, f), n_grids) for m, f in METHODS[1:]}
    # Naive is computed once per grid; repeat it on every row for the table
    for d, base in ((ref, ref_dir), (new, new_dir)):
        naive = load_naive(os.path.join(base, METHODS[0][1]), n_grids)
        d['Naive'] = np.tile(naive, (len(PCT), 1))
    print('\n[demo] %s: mean NSE penalty over %d grid(s), ours / bundled' % (domain, n_grids))
    print('  %-13s' % '% updated' + ''.join('%17d' % p for p in PCT))
    for m, _ in METHODS:
        row = ''.join('%8.1f /%7.1f ' % (new[m][k].mean(), ref[m][k].mean())
                      for k in range(len(PCT)))
        print('  %-13s %s' % (m, row))
    naive_new, naive_ref = new['Naive'][0], ref['Naive'][0]
    print('  Naive per grid ours   :', ' '.join('%.1f' % v for v in naive_new))
    print('  Naive per grid bundled:', ' '.join('%.1f' % v for v in naive_ref))
    ok_a = bool(np.all(np.abs(naive_new - naive_ref) <= 0.01 * np.abs(naive_ref)))
    ok_b = all(new[m][-1].mean() < naive_new.mean() for m in ('RECON', 'GenRECON_cf'))
    rel = {m: abs(new[m].mean() - ref[m].mean()) / ref[m].mean()
           for m in ('RECON', 'GenRECON_cf')}
    ok_c = all(r <= 0.10 for r in rel.values())
    print('  (a) Naive per grid within 1%%: %s' % ok_a)
    print('  (b) 100%% updated: RECON %.1f, GenRECON_cf %.1f < Naive %.1f: %s'
          % (new['RECON'][-1].mean(), new['GenRECON_cf'][-1].mean(), naive_new.mean(), ok_b))
    print('  (c) overall mean vs bundled: RECON %+.1f%%, GenRECON_cf %+.1f%% (|.| <= 10%%): %s'
          % (100 * (new['RECON'].mean() / ref['RECON'].mean() - 1),
             100 * (new['GenRECON_cf'].mean() / ref['GenRECON_cf'].mean() - 1), ok_c))
    return ok_a and ok_b and ok_c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--full', action='store_true',
                    help='run the upstream main.py (all domains, Fig. 4 + Fig. 5 + plots)')
    ap.add_argument('--naive-only', action='store_true',
                    help='quick check: only the Naive policy NSE per grid vs the bundled values')
    args = ap.parse_args()

    out = os.environ.get('DEMO_OUT') or tempfile.mkdtemp(prefix='recon_demo_')
    os.makedirs(out, exist_ok=True)
    work = make_workdir(out)
    print('[demo] working copy: %s' % work)
    if args.full:
        rc = subprocess.call([sys.executable, 'main.py'], cwd=work)
        print('[demo] RESULT: %s (main.py exit code %d)' % ('PASS' if rc == 0 else 'FAIL', rc))
        return rc

    domains = [d.strip() for d in os.environ.get('DEMO_DOMAINS', 'salp,warehouse').split(',')
               if d.strip()]
    n_grids = 5
    os.chdir(work)
    sys.path.insert(0, work)
    results = {}
    for dom in domains:
        if dom not in DOMAINS:
            print('[demo] unknown domain %s' % dom)
            return 2
        t0 = time.time()
        if args.naive_only:
            results[dom] = naive_only(dom, n_grids)
            print('[demo] %s finished in %.1f min' % (dom, (time.time() - t0) / 60))
            continue
        print('[demo] === %s: Fig. 4 experiment (25 agents, %d grids) ===' % (dom, n_grids))
        run_fig4(dom)
        print('[demo] %s finished in %.1f min' % (dom, (time.time() - t0) / 60))
        results[dom] = compare(dom, work, n_grids)
    ok = all(results.values())
    summary = ', '.join('%s %s' % (d, 'ok' if r else 'fail') for d, r in results.items())
    print('\n[demo] results in %s' % os.path.join(work, 'sim_results'))
    print('[demo] RESULT: %s (%s)' % ('PASS' if ok else 'FAIL', summary))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
