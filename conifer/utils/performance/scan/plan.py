'''
Cost estimate for a scan, and LPT (longest-processing-time) grouping of points into balanced
shard files. `replan` restricts that to the points still outstanding after a run, so re-running
the last few percent spreads evenly over fresh workers instead of re-doing whole shards.
Costs come from a CostModel (DummyCostModel until one is trained), or, for `replan`, from the
measured wall_time_s in an existing results.csv.
'''
import json
import math
import os

import numpy as np

from conifer.utils.performance.scan.manifest import Manifest

RETRYABLE_OUTCOMES = ('error', 'oom', 'timeout')


class DummyCostModel:
  '''Placeholder: predicts the same (seconds, mem_gb, disk_bytes) for every point.'''
  def __init__(self, seconds=300.0, mem_gb=4.0, disk_bytes=5e7):
    self.seconds, self.mem_gb, self.disk_bytes = seconds, mem_gb, disk_bytes

  def predict(self, point):
    return self.seconds, self.mem_gb, self.disk_bytes


def _point_costs(manifest, cost_model):
  '''Return arrays of predicted (seconds, mem_gb, disk_bytes) for every point in the manifest.'''
  rows = [cost_model.predict(p) for p in manifest]
  secs, mem, disk = (np.array([r[i] for r in rows], dtype=float) for i in range(3))
  return secs, mem, disk


def _lpt_shards(points, secs, k):
  '''Split points into k lists, greedily adding the costliest point to the lightest list.'''
  shards = [[] for _ in range(k)]
  loads = np.zeros(k)
  for i in np.argsort(secs)[::-1]:
    b = int(np.argmin(loads))
    shards[b].append(points[i])
    loads[b] += secs[i]
  return shards, loads


def _write_shards(shards, shard_dir, prefix):
  '''Write one <prefix>_NN.jsonl per shard (empty allowed) and return the file paths.'''
  os.makedirs(shard_dir, exist_ok=True)
  files = []
  for b, pts in enumerate(shards):
    fp = os.path.join(shard_dir, f'{prefix}_{b:02d}.jsonl')
    with open(fp, 'w') as f:
      for p in pts:
        f.write(json.dumps(p.to_dict(), sort_keys=True) + '\n')
    files.append(fp)
  return files


def plan(scandir, cost_model=None):
  '''Print a cost summary for a scan and return a per-point DataFrame of predictions.'''
  import pandas as pd
  cost_model = cost_model or DummyCostModel()
  manifest = Manifest.load(scandir)
  secs, mem, disk = _point_costs(manifest, cost_model)
  df = pd.DataFrame({'point_id': [p.point_id for p in manifest],
                     'pred_time_s': secs, 'pred_mem_gb': mem, 'pred_disk_bytes': disk})
  q = np.quantile(secs, [0.5, 0.9, 1.0]) if len(secs) else [0, 0, 0]
  print(f'points            : {len(manifest)}')
  print(f'total CPU-hours    : {secs.sum() / 3600:.1f}  (1 core)')
  print(f'per-point seconds  : median {q[0]:.0f}  p90 {q[1]:.0f}  max {q[2]:.0f}')
  print(f'peak memory (GB)   : {mem.max() if len(mem) else 0:.1f}')
  print(f'total disk (GB)    : {disk.sum() / 1024 ** 3:.1f}  (before shrink)')
  if isinstance(cost_model, DummyCostModel):
    print('cost source        : placeholder DummyCostModel, no trained cost model yet')
  return df


def group_into_batches(scandir, n_batches=None, target_hours=None, cost_model=None):
  '''Balance the whole manifest across shards by predicted cost (LPT); write shards/shard_NN.jsonl.'''
  cost_model = cost_model or DummyCostModel()
  manifest = Manifest.load(scandir)
  secs, _, _ = _point_costs(manifest, cost_model)
  if n_batches is None:
    if not target_hours:
      raise ValueError('provide n_batches or target_hours')
    n_batches = max(1, math.ceil(secs.sum() / 3600 / target_hours))
  shards, loads = _lpt_shards(manifest.points, secs, n_batches)
  files = _write_shards(shards, os.path.join(scandir, 'shards'), 'shard')
  summary = {'n_batches': n_batches, 'batch_hours': [round(x / 3600, 2) for x in loads], 'shards': files}
  json.dump(summary, open(os.path.join(scandir, 'shards', 'plan.json'), 'w'), indent=2)
  print(f'{n_batches} shards, {min(loads) / 3600:.1f}-{max(loads) / 3600:.1f} h each -> {os.path.join(scandir, "shards")}')
  return summary


def outstanding_points(scandir, retry=RETRYABLE_OUTCOMES):
  '''Manifest points that still need work: no result.json, or a result whose outcome is retryable.'''
  from conifer.utils.performance.scan.gather import iter_results
  retry = set(retry)
  outcome = {r['point_id']: r.get('outcome') for r in iter_results(scandir)}
  return [p for p in Manifest.load(scandir).points
          if outcome.get(p.point_id) is None or outcome.get(p.point_id) in retry]


def _results_cost_fn(scandir):
  '''(max_depth, n_trees) -> mean wall_time_s from results.csv, for LPT during replan; None if absent.'''
  import pandas as pd
  path = os.path.join(scandir, 'results.csv')
  if not os.path.isfile(path):
    return None
  df = pd.read_csv(path)
  df = df[df.get('outcome') == 'ok']
  if not len(df) or 'wall_time_s' not in df or 'params.max_depth' not in df:
    return None
  by_dn = df.groupby(['params.max_depth', 'params.n_trees'])['wall_time_s'].mean().to_dict()
  by_d = df.groupby('params.max_depth')['wall_time_s'].mean().to_dict()
  overall = float(df['wall_time_s'].mean())
  return lambda params: (by_dn.get((params.get('max_depth'), params.get('n_trees')))
                         or by_d.get(params.get('max_depth')) or overall)


def replan(scandir, workers=16, retry=RETRYABLE_OUTCOMES):
  '''Redistribute the outstanding points evenly (LPT if results.csv exists) into shards/rerun_NN.jsonl.'''
  pts = outstanding_points(scandir, retry)
  workers = max(1, workers)
  cost = _results_cost_fn(scandir)
  secs = np.array([cost(p.params) if cost else 1.0 for p in pts], dtype=float)
  shards, loads = _lpt_shards(pts, secs, workers)
  files = _write_shards(shards, os.path.join(scandir, 'shards'), 'rerun')
  sizes = [len(s) for s in shards]
  msg = f'{len(pts)} outstanding (retry {",".join(retry)}) -> {workers} rerun shards, {min(sizes)}-{max(sizes)} points each'
  if cost is not None and len(pts):
    msg += f'  (~{min(loads) / 60:.0f}-{max(loads) / 60:.0f} min/shard from results.csv)'
  print(msg + f'  -> {os.path.join(scandir, "shards")}')
  return {'workers': workers, 'points': len(pts), 'sizes': sizes, 'shards': files}


def add_plan_arguments(parser):
  parser.add_argument('scandir')
  parser.add_argument('--batches', type=int, help='number of shards to write (LPT balanced)')
  parser.add_argument('--hours', type=float, help='target wall-clock hours per shard (sets --batches)')


def plan_from_args(args):
  plan(args.scandir)
  if args.batches or args.hours:
    group_into_batches(args.scandir, n_batches=args.batches, target_hours=args.hours)


def add_replan_arguments(parser):
  parser.add_argument('scandir')
  parser.add_argument('--workers', type=int, default=16, help='number of rerun shards to write')
  parser.add_argument('--retry', default=','.join(RETRYABLE_OUTCOMES),
                      help='comma-separated outcomes to re-run (default: error,oom,timeout)')


def replan_from_args(args):
  replan(args.scandir, workers=args.workers, retry=tuple(x for x in args.retry.split(',') if x))
