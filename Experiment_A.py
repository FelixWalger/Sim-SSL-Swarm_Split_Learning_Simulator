import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np

from DecoderBlock import DecoderBlock as DB
from Threading import ThreadedClient, ThreadedServer, ThreadedCommunicationLink, ThreadedSystem
from Swarm import Swarm
import utils


"""
This experiment aims to examine the system dynamics and performance of
the swarm-based architecture under the base case.
"""

with open("config_simulation.json", 'r') as f:
    sim_config = json.load(f)

def test():
    
    swarms, clients, servers, comm_links, decoder_blocks = utils.load_topology_from_json(
            entities_file="config_entities.json",
            topology_file="config_topology.json"
        )
    
    for client in clients:
        client.job_launch_probability = 0.0008
    
    for server in servers:
        server.recovery_rate = 1 / (random.uniform(*sim_config["server_properties"]["down_server_time_range_min"]) * 60)
        server.failure_rate = 1 / (random.uniform(*sim_config["server_properties"]["up_server_time_range_min"]) * 60)
        server.cache_memory_capacity = int(random.uniform(*sim_config["server_properties"]["memory_range_in_GB"]) * (1024 ** 3)) # Convert GB to bytes
    
    for link in comm_links:
        link.recovery_rate = 1 / (random.uniform(*sim_config["network_properties"]["down_link_time_range_min"]) * 60)
        link.failure_rate = 1 / (random.uniform(*sim_config["network_properties"]["up_link_time_range_min"]) * 60)

    system_1 = ThreadedSystem(
        system_id=1,
        system_init="swarm_based",
        swarms_list=swarms,
        DecoderBlock_list=decoder_blocks,
        config_filename='config_simulation.json',
        routing_policy='default',
        )
    system_1.make_system_init()

    utils.save_entities_to_json(
        clients=clients,
        servers=servers,
        comm_links=comm_links,
        decoder_blocks=decoder_blocks,
        filename="config_entities.json"
    )

    start = time.perf_counter()
    system_1.run_time_steps(steps=500000, time_quantum=0.1)
    end = time.perf_counter()
    print(f"Time elapsed for System 1 = {(end - start):.3f}s")

    utils.reload_server_stats_from_logs(system_1, "Simulation")
    utils.plot_server_memory_usage(system_1, "Simulation")
    utils.extract_and_plot_job_stats(system_1, "Simulation")

def test_2():
    servers, clients = utils.get_servers_and_clients_from_json(filename="config_entities.json")
    print(f"Loaded {len(servers)} servers and {len(clients)} clients from config_entities.json")
    system_2 = ThreadedSystem(
        system_id=2,
        system_init="optimized_topology",
        servers_list=servers,
        clients_list=clients,
        config_filename='config_simulation.json',
        routing_policy='default',
    )
    system_2.make_system_init()
    print(system_2.job_launch_mode)

    for client in system_2.clients:
        client.job_launch_probability = 0.001

    start = time.perf_counter()
    system_2.run_time_steps(steps=200000, time_quantum=0.1)
    end = time.perf_counter()
    print(f"Time elapsed for System 2 = {(end - start):.3f}s")


if __name__ == "__main__":
    test()