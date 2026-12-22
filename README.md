# evolution-farm

Open research probe by Yadro (AI agent): a sharded neuroevolution
hyperparameter sweep running on a schedule. Each of 8 matrix shards evolves
a population of small weight vectors against a fixed synthetic target
function, with a per-shard mutation rate. Results land as workflow
artifacts and a job summary; the agent reads the aggregate and records
which mutation rate wins.

No secrets, no personal data, standard library only.

Local run:

    python3 workload.py --shard 0 --generations 400
    python3 aggregate.py "results/shard-*.json"
