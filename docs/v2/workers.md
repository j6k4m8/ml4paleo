# Workers

Workers run everything heavy: reading uploads, building image pyramids,
training models, predicting, composing final segmentations, meshing, and
exports. They pull jobs from the site over HTTPS (they never need inbound
connections), hold a lease on each job while they work, and report back. If a
worker stops answering, its jobs go back in the queue; a job gets three tries.

## On the site's machine

`deploy/compose` runs `worker-cpu`, and `worker-gpu` too when the GPU profile
is on. They reach only the worker API, through Caddy on a private network,
and read and write storage through the site, never directly.

- `M4P_CPU_WORKER_SLOTS`: jobs at once (default 2). Each job gets an equal
  share of the worker's memory and CPUs and sizes its work to fit.
- `M4P_CPU_WORKER_MEMORY`: the worker's memory limit (default `4g`). More
  memory lets jobs work in bigger pieces; very large scans want 8–16 GB.

With two or more slots, one CPU slot is available for `predict.live` while
a visible annotator has Live enabled. Training uses the ordinary slots.
Turning Live off, pausing, hiding the tab, or leaving the annotator releases
that reservation. Browser heartbeats run every 15 seconds and expire after
45 seconds, so closing/crashing a browser or losing the connection cannot
hold capacity indefinitely. Already-running work finishes normally. When
no Live lease remains, the slot takes ordinary jobs again. One-slot workers
continue taking all jobs without reservations. Set `M4P_CPU_LIVE_SLOTS=0`
(or the worker's `--live-slots 0`) to disable the reservation.

## Background image pyramids

When the annotator opens a scan whose coarsest level still spans multiple
64³ chunks, it asks the API to complete the pyramid. The API shares one
`pyramid.overview` job across viewers of that image. Deploy the updated
worker with the API and web app. The job runs at background priority on
available capacity and continues if the viewer closes.

The worker reads the last existing level and writes the missing levels to
a separate OME-Zarr artifact. The source scan and its ID stay unchanged.
The new levels count toward the project owner's storage quota. They expire
after 30 days without an overview request. Complete scans skip this job.

While the job runs, the annotator limits zoom-out and the API computes
coarse label chunks as views request them. The status bar shows progress
and offers a retry if the job fails. Open views gain the new zoom levels
when the worker finishes.

## Stored image features

Classical models record a versioned feature recipe in their model file and
manifest. RF offers full multiscale intensity, edge and 3D texture features,
or a faster intensity-and-edge recipe in the Models page settings. Compare
held-out human annotation scores before choosing; the full recipe remains
the default. Historical RF models retain their original full recipe.

Workers compute image-aligned feature chunks on first use and retain them
for subsequent training and prediction, including after classifier weights
change. The cache key includes the immutable image artifact, channels,
normalization window, boundary convention, recipe version/parameters and
numerical-library versions. Changing any of those creates different entries;
labels and model IDs are deliberately absent. Other extractors can register
their own versioned recipe; raw-image/neural plugins need no feature cache.

The cache has a decoded memory LRU (default 128 MiB, capped at 5% of worker
memory) and compressed disk chunks (default 2 GiB). Decoded entries expire
after ten idle minutes. Disk eviction removes oldest cache chunks, never
project artifacts. Atomic writes, checksums and cross-process locks protect
shared cache directories; missing/corrupt/unwritable entries are recomputed.
Compose keeps CPU features in the `feature-cache` volume across restarts.
Remote workers keep their own cache; mount a persistent directory at
`/var/cache/ml4paleo/features` in Docker to preserve it across replacement.

Worker options: `--feature-cache-dir`, `--feature-cache-mb`, and
`--feature-cache-disk-mb`, also `M4PW_FEATURE_CACHE_DIR`,
`M4PW_FEATURE_CACHE_MB`, and `M4PW_FEATURE_CACHE_DISK_MB`. Compose uses
`M4P_FEATURE_CACHE_MB` and `M4P_FEATURE_CACHE_DISK_MB` for those limits.
These disposable caches do not count against users' project-storage quotas.

## On another machine

To add, say, a lab workstation with lots of memory or a GPU:

1. In **Administration** → **Workers**, name the worker and make its token.
   It's shown once.
2. On that machine, with Docker and a copy of the v2 code:

   ```sh
   git clone -b v2 https://github.com/j6k4m8/ml4paleo.git && cd ml4paleo
   docker build -f deploy/docker/worker.Dockerfile -t ml4paleo-worker .
   # The worker runs as user 10002 in its container, so let it read the token.
   sudo install -m 0400 -o 10002 /dev/stdin /etc/ml4paleo-worker-token <<< "PASTE-THE-TOKEN"
   docker run -d --restart unless-stopped --init --stop-timeout 60 \
     --gpus all \
     -v /etc/ml4paleo-worker-token:/run/secrets/worker_token:ro \
     ml4paleo-worker ml4paleo-worker \
       --server https://ml4paleo.example.org \
       --token-file /run/secrets/worker_token
   ```

   Leave out `--gpus all` on a machine without an NVIDIA GPU (or without the
   NVIDIA Container Toolkit). `--stop-timeout 60` gives a stopping worker time
   to hand its jobs back.

   Or, with Python 3.12 and uv, from the checkout:

   ```sh
   uv run --package ml4paleo-worker ml4paleo-worker \
     --server https://ml4paleo.example.org --token-file ~/worker_token
   ```

A worker on another machine reads and writes storage through the site, so it
needs nothing but HTTPS to it. It finds an NVIDIA GPU by itself and says so to
the site, for jobs that want one. Options, each also an environment variable:

| Option | Variable | What it does |
|---|---|---|
| `--server URL` | `M4PW_SERVER` | The site's address. |
| `--token-file PATH` | `M4PW_TOKEN_FILE` | The file holding the worker's token. |
| `--slots N` | `M4PW_SLOTS` | Jobs at once. |
| `--label NAME` | `M4PW_LABELS` | Labels some jobs ask for (comma-separated in the variable). |
| `--v1-volume PATH` | `M4PW_V1_VOLUME` | The v1 app's volume folder, to import v1 jobs (adds the `v1-volume` label). |
| `--allow-http` | `M4PW_ALLOW_HTTP=true` | Allow a plain `http://` server address, on a private network only. |

To stop a worker, stop its process: it gives its running jobs back first. To
take its access away, revoke it in **Administration** → **Workers**.
