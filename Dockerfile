# Replication image for arc-l/remp (ICRA 2024, "Toward Optimal Tabletop Rearrangement
# with Multiple Manipulation Primitives").
#
# Layered on the authors' prebuilt image arcldocker/remp:latest (Ubuntu 22.04, miniforge
# env "drag": Python 3.10.11, OMPL 1.6.0 with Python bindings, pybullet 3.2.5, shapely 2.0.1,
# opencv 4.7). The upstream image expects the repo to be bind-mounted at /root/remp;
# here it is copied in so the image is self-contained. CPU only (PyBullet DIRECT mode).
#
# Build:  docker build --progress=plain -t osrr/arc-l__remp:demo .
# Run (mini-benchmark: case_4_1/5_1/6_1, PMMR-40 + HBFS, 1 trial, ~25 min on 16 cores):
#         docker run --rm --name osrr_remp osrr/arc-l__remp:demo
# Faster variant (PMMR-10, paper ablation) on chosen cases:
#         docker run --rm --name osrr_remp -e MCTS_TIME=10 -e CASES="case_4_1 real_case_4_1" osrr/arc-l__remp:demo
# Single case (upstream CLI):
#         docker run --rm --name osrr_remp osrr/arc-l__remp:demo bash -ic \
#           'mkdir -p logs && python environment.py --method greedy --case case_4_1'
# Full upstream benchmark (40 cases x 5 trials x 2 methods, many hours):
#         docker run --rm --name osrr_remp osrr/arc-l__remp:demo bash -ic 'bash benchmark.sh'
FROM arcldocker/remp@sha256:42f58ecbc413f46dccd62cccfcf9155782789936e0dd92a9f7ecc765bb706285
SHELL ["/bin/bash", "-c"]
COPY . /root/remp
WORKDIR /root/remp
# pandas is needed by get_benchmark.py / docker/summarize.py
RUN source /root/miniforge3/etc/profile.d/conda.sh && conda activate drag && \
    (python -c "import pandas" 2>/dev/null || pip install --no-cache-dir "pandas==2.0.3") && \
    mkdir -p logs
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1
CMD ["bash", "docker/run_demo.sh"]
