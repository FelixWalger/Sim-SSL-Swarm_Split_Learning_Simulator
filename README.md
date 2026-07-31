# Parallel Swarm Simulator

A discrete-time, multi-threaded simulator for studying distributed LLM inference over heterogeneous swarm networks. The simulator models transformer decoder-based inference jobs as they are routed across a network of servers grouped into swarms, subject to realistic communication links, server failures, memory constraints, and configurable routing and queueing policies.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Repository Structure](#repository-structure)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [Running the Existing Experiments](#running-the-existing-experiments)
7. [Creating Your Own Experiment](#creating-your-own-experiment)
8. [Extending the Simulator](#extending-the-simulator)
   - [Adding a Routing Algorithm](#adding-a-routing-algorithm)
   - [Adding a Queueing / Selection Strategy](#adding-a-queueing--selection-strategy)
   - [Designing a Custom Topology](#designing-a-custom-topology)

---

## Overview

The simulator targets the following research questions around *swarm split-learning*:

- How do different **routing policies** (e.g. default shortest-path, IWRR with EMA latency feedback) affect end-to-end job latency and throughput?
- How does the **job selection strategy** at each server (FIFO vs. Longest-Time-Not-Seen) affect fairness and queue dynamics?
- How does **topology structure** (e.g. manually designed swarms vs. greedy throughput-optimized topology) interact with the above?
- What is the **maximum sustainable job arrival rate** before the system saturates?

Each simulated *job* represents a transformer inference request (prompt phase + autoregressive decoding phase). Jobs are split across servers carrying transformer *decoder blocks* and are routed through the network via communication links.

---

## Architecture

```
+--------------------------------------------------------------+
|                          System                              |
|  (orchestrates simulation clock, threading, topology graph)  |
|                                                              |
|  +-------------+   +-------------+   +-------------+        |
|  |   Swarm 0   |   |   Swarm 1   |   |   Swarm N   |  ...  |
|  |  (Clients)  |   |  (Servers)  |   |  (Servers)  |        |
|  +------+------+   +------+------+   +------+------+        |
|         |   CommLinks     |   CommLinks     |                |
|         +-----------------+-----------------+                |
+--------------------------------------------------------------+
```

### Key Entities

| Class | File | Role |
|---|---|---|
| `System` / `ThreadedSystem` | [System.py](System.py) / [Threading.py](Threading.py) | Owns the simulation clock, topology graph, and spawns per-swarm threads |
| `Swarm` | [Swarm.py](Swarm.py) | Groups servers, clients, and communication links; executes one time-step per tick |
| `Client` / `ThreadedClient` | [Client.py](Client.py) / [Threading.py](Threading.py) | Generates jobs, determines routes via the routing policy, handles job throughpass |
| `Server` / `ThreadedServer` | [Server.py](Server.py) / [Threading.py](Threading.py) | Queues and processes job iterations via assigned decoder blocks; models KV-cache memory, throughput degradation, and Markov failure/recovery |
| `CommunicationLink` / `ThreadedCommunicationLink` | [Communicationlink.py](Communicationlink.py) / [Threading.py](Threading.py) | Transmits job iterations between entities with finite data rate, propagation delay, lognormal jitter, and Markov up/down state |
| `DecoderBlock` | [DecoderBlock.py](DecoderBlock.py) | Represents one transformer decoder block; holds processing efficiency and memory footprint |
| `Token` | [Token.py](Token.py) | Calculates memory requirements (KV cache, token buffer, model params) for a given `d_model` and `precision` |

### Job Lifecycle

```
Client launches job
  -> initialization iteration -> Server(s) -> back to Client
  -> prompt iteration(s)      -> Server(s) -> back to Client
  -> decoding iterations      -> Server(s) -> back to Client  (one token per round-trip)
  -> termination iteration    -> job complete
```

The **route** (ordered list of servers) is computed by the client at job launch time using the configured routing policy and the NetworkX topology graph maintained by the system.

---

## Repository Structure

```
.
+-- Client.py               # Client entity + routing + job lifecycle logic
+-- Communicationlink.py    # Communication link with transmission + failure model
+-- DecoderBlock.py         # Transformer decoder block
+-- Server.py               # Server entity + memory management + queue scheduling
+-- Swarm.py                # Swarm container and per-step dispatcher
+-- System.py               # System orchestrator + topology builder
+-- Threading.py            # Threaded wrappers and ThreadedSystem
+-- Token.py                # Memory calculation helpers
+-- utils.py                # I/O helpers, topology serialisation, plotting
|
+-- config_simulation.json  # Global simulation parameters
+-- config_entities.json    # Persisted entity state (servers, clients, links, blocks)
+-- config_topology.json    # Swarm membership (which entity belongs to which swarm)
|
+-- Experiment_A.py         # Base-case system dynamics
+-- Experiment_B.py         # Routing policy + topology comparison
+-- Experiment_C.py         # Equilibrium job-rate discovery
+-- Experiment_D.py         # Selection strategy comparison
```

---

## Installation

### 1. Install micromamba

micromamba is a lightweight conda-compatible package and environment manager. Install it with the official one-liner:

```bash
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)
```

Follow the prompts, then restart your shell (or run `source ~/.bashrc` / `source ~/.zshrc`) so that the `micromamba` command is available.

ild** of Python 3.14+, where the Global Interpreter Lock has been removed. A standard CPython build will serialise all swarm threads and defeat the purpose of the parallel architecture.

```bash
micromamba create -n swarm-sim -c conda-forge python=3.14 python-freethreading
micromamba activate swarm-sim
```

The `t` suffix selects the free-threaded build. You can verify GIL status after activating the environment:

```bash
python -c "import sys; print(sys._is_gil_enabled())"
# should print: False
```

### 3. Install dependencies

The simulator depends on three external libraries. All other imports (`threading`, `json`, `queue`, etc.) are Python standard library.

```bash
micromamba install -c conda-forge numpy matplotlib networkx
```

### 4. Verify

```bash### 2. Create the environment

The simulator relies on true thread-level parallelism across swarms. This requires the **free-threaded (no-GIL) bu
python -c "import numpy, matplotlib, networkx; print('OK')"
```

Run experiment scripts from the repository root with the `swarm-sim` environment active:

```bash
micromamba activate swarm-sim
python Experiment_A.py
```

---

## Configuration

### Parameters: explicit arguments vs. JSON fallback

Every entity class (`Client`, `Server`, `CommunicationLink`, `ThreadedSystem`, …) accepts its parameters as **explicit constructor arguments**. The JSON config files are only consulted as a fallback when a parameter is not passed in. This means:

- You can override any parameter programmatically without touching the JSON files.
- The JSON files set convenient defaults and document the intended value ranges for your scenario; they are **not** the source of truth at runtime.
- Constructor arguments always win over the JSON values.

For example, `Server` uses `base_throughput` from the constructor if provided, otherwise samples from `server_properties.throughput_range` in `config_simulation.json`. The same pattern applies to every tunable field on every entity.

This is intentional: the JSON files let you share a reproducible baseline across a team or across experiments, while still allowing any individual experiment to override specific parameters inline without editing shared files.

### Entity constructor parameters

#### `Client` / `ThreadedClient`

| Parameter | Default | JSON fallback |
|---|---|---|
| `client_id` | — | — |
| `job_launch_probability` | `0.25` | — |
| `max_token_length` | `None` | `client_properties.token_length_range[1]` |
| `min_token_length` | `None` | `client_properties.token_length_range[0]` |
| `routing_policy` | `None` | `routing_policy` |
| `prompt_mode` | `None` | `client_properties.prompt_mode` |
| `external_job_launch` | `False` | — |
| `seed` | `None` | — |
| `config_filename` | `'config_simulation.json'` | — |

#### `Server` / `ThreadedServer`

| Parameter | Default | JSON fallback |
|---|---|---|
| `server_id` | — | — |
| `base_throughput` | `None` | sampled from `server_properties.throughput_range` |
| `memory_capacity` | `None` | sampled from `server_properties.memory_range_in_GB` (converted to bytes) |
| `degrading_factor` | `None` | sampled from `server_properties.degradation_rate` |
| `recovery_rate` | `None` | sampled from `server_properties.down_server_time_range_min` |
| `failure_rate` | `None` | sampled from `server_properties.up_server_time_range_min` |
| `selection_strategy` | `None` | `server_properties.selection_strategy` |
| `throughput_dist_std_factor` | `0.1` | — |
| `gamma` | `None` (defaults to `0.1`) | — |
| `epsilon` | `0` | — |
| `decoder_blocks` | `None` | — |
| `seed` | `None` | — |
| `config_filename` | `'config_simulation.json'` | — |

#### `CommunicationLink` / `ThreadedCommunicationLink`

| Parameter | Default | JSON fallback |
|---|---|---|
| `link_id` | — | — |
| `from_entity` | — | — |
| `to_entity` | — | — |
| `data_rate_bps` | `None` | sampled from `network_properties.data_rate_range_Mbits/s` |
| `physical_length_m` | `None` | sampled from `network_properties.distance_range_km` |
| `speed_of_signal_m_s` | `None` | `network_properties.propagation_speed_km/s` |
| `jitter_logN_mu` | `None` | randomly chosen from `network_properties.jitter_lognorm_param_tuples_mu_sigma` |
| `jitter_logN_sigma` | `None` | same tuple as `jitter_logN_mu` |
| `recovery_rate` | `None` | sampled from `network_properties.down_link_time_range_min` |
| `failure_rate` | `None` | sampled from `network_properties.up_link_time_range_min` |
| `time_quantum` | `1.0` | — |
| `initial_state` | `"UP"` | — |
| `seed` | `None` | — |
| `config_filename` | `'config_simulation.json'` | — |

#### `ThreadedSystem`

Inherits all `System` parameters (passed through `*args` / `**kwargs`) plus:

| Parameter | Default | JSON fallback |
|---|---|---|
| `system_id` | — | — |
| `system_init` | — | — (`"swarm_based"` or `"optimized_topology"`) |
| `swarms_list` | `None` | — |
| `servers_list` | `None` | — |
| `clients_list` | `None` | — |
| `commlinks_list` | `None` | — |
| `DecoderBlock_list` | `None` | — |
| `routing_policy` | `None` | `routing_policy` |
| `selection_strategy_at_servers` | `None` | `server_properties.selection_strategy` |
| `max_token_length` | `None` | `system_properties.max_sequence_length` |
| `job_launch_mode` | `None` | `job_launch_mode` |
| `step_hard_limit` | `None` | `step_hard_limit` |
| `system_type` | `None` (displayed as `"Base"` in plots) | — |
| `config_filename` | `'config_simulation.json'` | — |

### JSON configuration files

### `config_simulation.json` — Global Simulation Parameters

| Key | Description |
|---|---|
| `num_servers` / `num_clients` / `num_swarms` | Entity counts used when building topology procedurally |
| `local_steps` / `global_steps` | Step counts for local (per-swarm) and global loops |
| `time_quantum` | Simulated time per step (seconds) |
| `job_launch_mode` | `"deterministic"` (fixed interval) or `"stochastic"` (Bernoulli trial per step) |
| `server_properties` | Throughput range (tokens/s), memory range (GB), failure/recovery rates, degradation factor |
| `client_properties` | Token length range, prompt mode (`"all_together"` or `"individual"`) |
| `network_properties` | Data rate (Mbit/s), distance (km), propagation speed, lognormal jitter parameters |
| `routing_policy` | Fallback routing policy when not overridden at entity level |
| `d_model` | Transformer model dimension — affects KV-cache and token-buffer memory calculations |
| `precision` | Weight precision in bits (e.g. `32` for FP32) |
| `seed` | Global random seed for reproducibility |

### `config_entities.json` — Entity State

Serialised representation of all clients, servers, communication links, and decoder blocks with their exact sampled parameter values. This file is written by `utils.save_entities_to_json()` after system initialisation so that subsequent experiments can reload the *exact same* entity configuration for a fair comparison.

### `config_topology.json` — Swarm Membership

Specifies which client IDs, server IDs, and communication link IDs belong to each swarm. Written by `utils.save_topology_to_json()` and loaded by `utils.load_topology_from_json()`.

---

## Reproducibility — Paper Configurations

The exact entity parameters and topology used for all experiments reported in the paper are persisted in `config_entities.json` and `config_topology.json`. Loading these files deterministically reconstructs the same network before each run.

### Topology

3 clients · 6 servers · 6 decoder blocks (one per server) · 20 communication links · 4 swarms

**Server parameters**

| Server | Base throughput (tok/s) | Memory (bytes) | Degrading factor | Recovery rate (1/s) | Failure rate (1/s) |
|---|---|---|---|---|---|
| 1 | 750 | 2 394 086 380 | 0.1461 | 0.01655 | 0.000307 |
| 2 | 975 | 9 470 934 920 | 0.0492 | 0.01336 | 0.000178 |
| 3 | 1125 | 16 245 421 748 | 0.0321 | 0.00699 | 0.000250 |
| 4 | 1050 | 23 847 308 338 | 0.0615 | 0.00928 | 0.000241 |
| 5 | 1350 | 17 898 245 353 | 0.0763 | 0.01005 | 0.000189 |
| 6 | 850 | 4 751 501 983 | 0.0797 | 0.00650 | 0.000259 |

### Per-experiment run parameters

| Experiment | Arrival process | Simulation duration | Number of runs |
|---|---|---|---|
| A | Bernoulli, p = 0.0008 per client per step | 50 000 s (500 000 steps × 0.1 s) | 20 |
| B | Bernoulli, p = 0.0008 per client per step | 20 000 s (200 000 steps × 0.1 s) | 20 |
| C | Adaptive Bernoulli, p₀ = 0.0015 or 0.0005 per client per step, adjusted every 10 000 steps | 250 000 s (2 500 000 steps × 0.1 s) | 5 |
| D | Bernoulli, p = 0.0008 per client per step | 20 000 s (200 000 steps × 0.1 s) | 20 |

Memory overflow throughput penalty factor: **10** (applied to all servers — throughput is divided by 10 when a server exceeds its memory capacity).
Routing Default: **{client_node} -> {client_sink}**

---

## Running the Existing Experiments

Each experiment file is a self-contained script. Run from the repository root:

```
bash
python Experiment_A.py   # Base-case dynamics
python Experiment_B.py   # Routing policy comparison
python Experiment_C.py   # Equilibrium job-rate discovery
python Experiment_D.py   # Selection strategy comparison
```

Output plots are written to the `Simulation/` directory that is created automatically.

### Experiment A — Base-Case System Dynamics ([Experiment_A.py](Experiment_A.py))

Loads the topology from `config_entities.json` / `config_topology.json`, runs a single system under the `default` routing policy with FIFO selection, and produces server memory-usage plots and per-job timing statistics. **Use this as your starting point** to verify the simulator is working correctly on your machine.

### Experiment B — Routing Policy & Topology Comparison ([Experiment_B.py](Experiment_B.py))

Runs three systems on the *same* entity configuration:

1. **Default routing** — shortest-path via NetworkX
2. **IWRR-EMA routing** (`round_robin_EMA_latency`) — Inverse-weighted round-robin with exponential moving average latency feedback
3. **Greedy-throughput topology** (`optimized_topology` init) + default routing
Produces comparative job-stat and memory-usage plots for all three systems.

### Experiment C — Equilibrium Job Rate ([Experiment_C.py](Experiment_C.py))

Dynamically adjusts the per-client job launch probability every 10 000 steps using a gradient-feedback controller until the system reaches a steady-state arrival rate. Useful for characterising the **maximum stable throughput** of a given configuration.

### Experiment D — Selection Strategy Comparison ([Experiment_D.py](Experiment_D.py))

Runs three systems on the same entities:

1. **FIFO** — first-in, first-out within each server's queue
2. **LTNS** — Longest Time Not Seen; prioritises jobs that have spent the most accumulated time waiting across the network
3. **FIFO + IWRR-EMA routing + greedy topology** — combined baseline

---

## Creating Your Own Experiment

The minimal pattern for a new experiment:

```python
import time
import utils
from Threading import ThreadedSystem

# 1. Load entities and topology
swarms, clients, servers, comm_links, decoder_blocks = utils.load_topology_from_json(
    entities_file="config_entities.json",
    topology_file="config_topology.json"
)

# 2. Tune per-entity parameters if needed
for client in clients:
    client.job_launch_probability = 0.001

# 3. Build and initialise the system
system = ThreadedSystem(
    system_id=1,
    system_init="swarm_based",            # or "optimized_topology"
    swarms_list=swarms,
    DecoderBlock_list=decoder_blocks,
    config_filename='config_simulation.json',
    routing_policy='default',             # or 'round_robin_EMA_latency'
    selection_strategy_at_servers='FIFO', # or 'LTNS'
)
system.make_system_init()

# 4. Run
start = time.perf_counter()
system.run_time_steps(steps=200_000, time_quantum=0.1)
print(f"Elapsed: {time.perf_counter() - start:.2f}s")

# 5. Plot results
utils.plot_server_memory_usage(system, simulation_dir="Simulation")
utils.extract_and_plot_job_stats(system, simulation_dir="Simulation")
```

### Comparing Multiple Systems on Equal Footing

Use `utils.recreate_topology()` to produce a clean copy of the swarms (fresh runtime state, identical intrinsic parameters) for each additional system:

```python
swarms_copy = utils.recreate_topology(system.swarms)

system_2 = ThreadedSystem(
    system_id=2,
    system_init="swarm_based",
    swarms_list=swarms_copy,
    config_filename='config_simulation.json',
    routing_policy='round_robin_EMA_latency',
    system_type="IWRR-EMA"          # label shown in plots
)
system_2.make_system_init()
```

Multi-system comparison helpers:

```python
utils.plot_job_stats_all_systems([system, system_2], simulation_dir="Simulation")
utils.plot_all_systems_job_rate([system, system_2], simulation_dir="Simulation")
```

### Persisting a Configuration for Reproducibility

After `make_system_init()` the system has fully resolved all randomly sampled parameters. Save them so every future experiment uses the identical configuration:

```python
utils.save_entities_to_json(
    clients=system.clients,
    servers=system.servers,
    comm_links=system.communication_links,
    decoder_blocks=system.DecoderBlock_list,
    filename="config_entities.json"
)
utils.save_topology_to_json(system.swarms, filename="config_topology.json")
```

Reload in the next session with `utils.load_topology_from_json()` as shown above.

---

## Extending the Simulator

### Adding a Routing Algorithm

Routing logic lives in [Client.py](Client.py) inside the `launch_job()` method, which calls the internal route computation helpers. The client has access to `self.topology` — a NetworkX directed graph where nodes are labelled `client_<id>`, `server_<id>`, and `SINK_in`.

**Step 1.** Open [Client.py](Client.py) and locate the routing dispatch block (search for `self.routing_policy == "default"`):

```python
if self.routing_policy == "default":
    route = self._route_default(...)
elif self.routing_policy == "round_robin_EMA_latency":
    route = self._route_round_robin_ema(...)
# --- add your branch here ---
elif self.routing_policy == "my_algorithm":
    route = self._route_my_algorithm(...)
```

**Step 2.** Implement the method. It must return a route dict of the form:

```python
{
    "path": ["client_1", "server_3", "server_5", "SINK_in"],
    "path_objects": [<Client>, <Server>, <Server>, <Client>]
}
```

The `path_objects` list must contain the actual Python objects corresponding to each node label. `"SINK_in"` always maps back to the originating client.

**Step 3.** Pass `routing_policy='my_algorithm'` to `ThreadedSystem` or directly to individual `Client` constructors.

---

### Adding a Queueing / Selection Strategy

Queue scheduling logic lives in [Server.py](Server.py). The server calls `calculate_job_weight()` to score each job at every time step, then selects the highest-weight job for processing.

**Step 1.** Open [Server.py](Server.py) and extend `calculate_job_weight()`:

```python
def calculate_job_weight(self, job_id):
    if self.selection_strategy == "FIFO":
        new_weight = self.calculate_weight_fifo(job_id)
    # --- add your branch here ---
    elif self.selection_strategy == "MY_STRATEGY":
        new_weight = self.calculate_weight_my_strategy(job_id)
    else:
        raise ValueError(f"Unknown selection strategy: {self.selection_strategy}")
    return new_weight
```

**Step 2.** Implement `calculate_weight_my_strategy(self, job_id)`. The method has access to `self.job_metadata[job_id]` (arrival time, tokens processed, KV memory, etc.) and `self.GLOBAL_TIME`. Return a scalar — **higher weight = higher priority**.

```python
def calculate_weight_my_strategy(self, job_id):
    # Example: shortest remaining processing time (SRPT)
    meta = self.job_metadata[job_id]
    remaining = meta["number_of_tokens"] - meta["tokens_processed"]
    return -remaining   # negative so fewer remaining tokens -> higher priority
```

**Step 3.** Pass `selection_strategy_at_servers='MY_STRATEGY'` to `ThreadedSystem`, or set `server.selection_strategy = 'MY_STRATEGY'` directly on server objects before building the system.

---

### Designing a Custom Topology

There are two ways to define a topology.

#### Option A — Edit the JSON files directly

`config_topology.json` defines swarm membership. `config_entities.json` defines entity parameters. Edit both manually, then load with `utils.load_topology_from_json()`.

A valid topology must include:
- **Swarm 0** — holds the clients and the client-to-server communication links (entry links)
- **Swarms 1..N** — each holds a subset of servers and the inter-server / server-to-client links for that stage

Communication links in `config_entities.json` specify `from_entity` and `to_entity` by type (`"client"` or `"server"`) and ID, alongside physical parameters (data rate, distance, jitter).

#### Option B — Build programmatically

Construct entities directly in Python and assemble them into swarms:

```python
from Threading import ThreadedClient, ThreadedServer, ThreadedCommunicationLink
from Swarm import Swarm
from DecoderBlock import DecoderBlock

# Create entities
client  = ThreadedClient(client_id=1, job_launch_probability=0.001,
                         max_token_length=2048, min_token_length=128,
                         routing_policy='default')
srv_a   = ThreadedServer(server_id=1, base_throughput=500)
srv_b   = ThreadedServer(server_id=2, base_throughput=800)
block_a = DecoderBlock(block_id=1)
srv_a.assign_list_of_decoder_blocks([block_a])

link_in = ThreadedCommunicationLink(
    link_id=1, from_entity=client, to_entity=srv_a,
    data_rate_bps=50e6, physical_length_m=1_000_000,
    jitter_logN_mu=0.1, jitter_logN_sigma=0.1,
    time_quantum=0.1
)
link_ab = ThreadedCommunicationLink(
    link_id=2, from_entity=srv_a, to_entity=srv_b,
    data_rate_bps=100e6, physical_length_m=500_000,
    jitter_logN_mu=0.1, jitter_logN_sigma=0.1,
    time_quantum=0.1
)

# Assemble swarms
swarm_0 = Swarm(swarm_id=0, clients=[client], comm_links=[link_in])
swarm_1 = Swarm(swarm_id=1, servers=[srv_a, srv_b], comm_links=[link_ab])

# Build and run
system = ThreadedSystem(
    system_id=1,
    system_init="swarm_based",
    swarms_list=[swarm_0, swarm_1],
    DecoderBlock_list=[block_a],
    config_filename='config_simulation.json',
)
system.make_system_init()
system.run_time_steps(steps=100_000, time_quantum=0.1)
```

#### Topology Initialisation Modes

| `system_init` value | Behaviour |
|---|---|
| `"swarm_based"` | Uses the provided swarm list as-is; builds the NetworkX topology graph from those entity objects |
| `"optimized_topology"` | Takes a flat list of servers and clients and greedily assigns decoder blocks to servers to maximise aggregate throughput, then constructs swarms automatically |

Pass `system_init` to `ThreadedSystem` to select the mode.