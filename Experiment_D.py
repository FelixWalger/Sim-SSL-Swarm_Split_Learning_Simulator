from collections import defaultdict
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from DecoderBlock import DecoderBlock as DB 
from Threading import ThreadedClient, ThreadedCommunicationLink, ThreadedServer, ThreadedSystem
from Swarm import Swarm
import utils

"""
This experiment tests the influence of selection strategy and optimal
topology on the performance of a swarm-based system.
"""

NUM_STEPS = 200000
JOB_LAUNCH_PROBABILITY = 0.0008
TIME_QUANTUM = 0.1

def test_1():
    swarms, clients, servers, comm_links, decoder_blocks = utils.load_topology_from_json(
        entities_file="config_entities.json",
        topology_file="config_topology.json"
    )

    for client in clients:
        client.job_launch_probability = JOB_LAUNCH_PROBABILITY

    system_1 = ThreadedSystem(
        system_id=1,
        system_init="swarm_based",
        swarms_list=swarms,
        DecoderBlock_list=decoder_blocks,
        config_filename='config_simulation.json',
        routing_policy='default',
        selection_strategy_at_servers='FIFO'
        )
    system_1.make_system_init()

    utils.save_entities_to_json(
        system_1.clients,
        system_1.servers,
        system_1.communication_links,
        system_1.DecoderBlock_list
    )
    utils.save_topology_to_json(system_1.swarms, filename="config_topology.json")

    swarms_copy = utils.recreate_topology(system_1.swarms)
    for client in swarms_copy[0].clients:
        client.job_launch_probability = JOB_LAUNCH_PROBABILITY

    system_2 = ThreadedSystem(
        system_id=2,
        system_init="swarm_based",
        swarms_list=swarms_copy,
        config_filename='config_simulation.json',
        routing_policy='default',
        selection_strategy_at_servers='LTNS',
        system_type="LTNS Queueing"
    )
    system_2.make_system_init()

    start = time.perf_counter()
    system_1.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 1 = {(end - start):.3f}s")

    utils.plot_server_memory_usage(system_1, simulation_dir="Simulation")
    utils.extract_and_plot_job_stats(system_1, simulation_dir="Simulation")

    start = time.perf_counter()
    system_2.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 2 = {(end - start):.3f}s")

    utils.plot_server_memory_usage(system_2, simulation_dir="Simulation")
    utils.extract_and_plot_job_stats(system_2, simulation_dir="Simulation")

    servers_new, clients_new = utils.get_servers_and_clients_from_json(filename="config_entities.json")

    for client in clients_new:
        client.job_launch_probability = JOB_LAUNCH_PROBABILITY

    system_3 = ThreadedSystem(
        system_id=3,
        system_init="optimized_topology",
        servers_list=servers_new,
        clients_list=clients_new,
        config_filename='config_simulation.json',
        routing_policy='round_robin_EMA_latency',
        selection_strategy_at_servers='FIFO',
        system_type="Greedy Throughput + IWRR-EMA"
    )
    system_3.make_system_init()

    start = time.perf_counter()
    system_3.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 3 = {(end - start):.3f}s")

    swarms_copy = utils.recreate_topology(system_3.swarms)

    for client in swarms_copy[0].clients:
        client.job_launch_probability = JOB_LAUNCH_PROBABILITY

    system_4 = ThreadedSystem(
        system_id=4,
        system_init="swarm_based",
        swarms_list=swarms_copy,
        DecoderBlock_list=decoder_blocks,
        config_filename='config_simulation.json',
        routing_policy='round_robin_EMA_latency',
        selection_strategy_at_servers='LTNS',
        system_type="Greedy Throughput + IWRR-EMA + LTNS",
    )
    system_4.make_system_init()

    start = time.perf_counter()
    system_4.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 4 = {(end - start):.3f}s")

    utils.plot_server_memory_usage(system_4, simulation_dir="Simulation")
    utils.extract_and_plot_job_stats(system_4, simulation_dir="Simulation")

    utils.plot_job_stats_all_systems([system_1, system_2, system_3, system_4], simulation_dir="Simulation")


if __name__ == "__main__":
    test_1()
