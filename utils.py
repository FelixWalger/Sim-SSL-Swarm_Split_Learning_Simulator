import json
import os
from collections import defaultdict


import matplotlib.pyplot as plt
import numpy as np

from DecoderBlock import DecoderBlock as DB
from Threading import ThreadedClient, ThreadedServer, ThreadedCommunicationLink
from Swarm import Swarm


def load_entities_from_json(filename="config_entities.json"):
    with open(filename, 'r') as f:
        data = json.load(f)
    
    clients = []
    for client_data in data["clients"]:
        client = ThreadedClient(
            client_id=client_data["client_id"],
            job_launch_probability=client_data["job_launch_probability"],
            max_token_length=client_data["max_token_length"],
            min_token_length=client_data["min_token_length"],
            external_job_launch=client_data["external_job_launch"],
            routing_policy=client_data["routing_policy"],
            prompt_mode=client_data["prompt_mode"],
            config_filename=client_data["config_filename"]
        )
        clients.append(client)
    
    decoder_blocks = []
    for db_data in data["decoder_blocks"]:
        db = DB(
            block_id=db_data["block_id"],
            processing_efficiency=db_data["processing_efficiency"]
        )
        decoder_blocks.append(db)

    servers = []
    for server_data in data["servers"]:
        server = ThreadedServer(
            server_id=server_data["server_id"],
            base_throughput=server_data["base_throughput"],
            epsilon=server_data["epsilon"],
            memory_capacity=server_data["memory_capacity"],
            throughput_dist_std_factor=server_data["throughput_dist_std_factor"],
            degrading_factor=server_data["degrading_factor"],
            recovery_rate=server_data["recovery_rate"],
            failure_rate=server_data["failure_rate"],
            gamma=server_data["gamma"],
            selection_strategy=server_data["selection_strategy"],
            config_filename=server_data["config_filename"]
        )
        server.assign_list_of_decoder_blocks(
            [db for db in decoder_blocks if db.block_id in server_data["decoder_block_ids"]]
        )
        servers.append(server)
    
    comm_links = []
    for link_data in data["comm_links"]:
        if link_data["from_entity"]["type"] == "client":
            from_entity = next(c for c in clients if c.client_id == link_data["from_entity"]["id"])
        else:
            from_entity = next(s for s in servers if s.server_id == link_data["from_entity"]["id"])

        if link_data["to_entity"]["type"] == "client":
            to_entity = next(c for c in clients if c.client_id == link_data["to_entity"]["id"])
        else:
            to_entity = next(s for s in servers if s.server_id == link_data["to_entity"]["id"])

        comm_link = ThreadedCommunicationLink(
            link_id=link_data["link_id"],
            from_entity=from_entity,
            to_entity=to_entity,
            data_rate_bps=link_data["data_rate_bps"],
            speed_of_signal_m_s=link_data["speed_of_signal_m_s"],
            physical_length_m=link_data["physical_length_m"],
            jitter_logN_mu=link_data["jitter_logN_mu"],
            jitter_logN_sigma=link_data["jitter_logN_sigma"],
            recovery_rate=link_data["recovery_rate"],
            failure_rate=link_data["failure_rate"],
            time_quantum=link_data["time_quantum"]
        )
        comm_links.append(comm_link)

    return clients, servers, comm_links, decoder_blocks

def load_topology_from_json(
        entities_file="config_entities.json",
        topology_file="config_topology.json"
    ):
    clients, servers, comm_links, decoder_blocks = load_entities_from_json(entities_file)

    client_map = {c.client_id: c for c in clients}
    server_map = {s.server_id: s for s in servers}
    link_map   = {l.link_id:   l for l in comm_links}

    with open(topology_file, 'r') as f:
        topo = json.load(f)

    swarms = []
    for swarm_data in topo["swarms"]:
        swarm = Swarm(
            swarm_id=swarm_data["swarm_id"],
            clients=[client_map[cid] for cid in swarm_data["client_ids"]],
            servers=[server_map[sid] for sid in swarm_data["server_ids"]],
            comm_links=[link_map[lid] for lid in swarm_data["comm_link_ids"]],
        )
        swarms.append(swarm)

    return swarms, clients, servers, comm_links, decoder_blocks

def save_entities_to_json(
        clients = None,
        servers = None,
        comm_links = None,
        decoder_blocks = None,
        filename = "config_entities.json"
    ):
    data = {
        "clients": [],
        "servers": [],
        "comm_links": [],
        "decoder_blocks": [],
    }
    
    if clients:
        for client in clients:
            data["clients"].append({
                "client_id": client.client_id,
                "job_launch_probability": client.job_launch_probability,
                "max_token_length": client.max_token_length,
                "min_token_length": client.min_token_length,
                "external_job_launch": client.external_job_launch,
                "routing_policy": client.routing_policy,
                "prompt_mode": client.prompt_mode,
                "config_filename": client.config_filename,
            })

    if servers:
        for server in servers:
            data["servers"].append({
                "server_id": server.server_id,
                "base_throughput": server.base_throughput,
                "epsilon": server.epsilon,
                "memory_capacity": server.cache_memory_capacity,
                "throughput_dist_std_factor": server.throughput_dist_std_factor,
                "degrading_factor": server.degrading_factor,
                "recovery_rate": server.recovery_rate,
                "failure_rate": server.failure_rate,
                "gamma": server.gamma,
                "selection_strategy": server.selection_strategy,
                "config_filename": server.config_filename,
                "decoder_block_ids": [block.block_id for block in server.decoder_blocks.values()],
            })

    if comm_links:
        for link in comm_links:
            if isinstance(link.from_entity, ThreadedClient):
                from_entity = {"type": "client", "id": link.from_entity.client_id}
            else:
                from_entity = {"type": "server", "id": link.from_entity.server_id}

            if isinstance(link.to_entity, ThreadedClient):
                to_entity = {"type": "client", "id": link.to_entity.client_id}
            else:
                to_entity = {"type": "server", "id": link.to_entity.server_id}

            data["comm_links"].append({
                "link_id": link.link_id,
                "from_entity": from_entity,
                "to_entity": to_entity,
                "data_rate_bps": link.data_rate_bps,
                "speed_of_signal_m_s": link.speed_of_signal_m_s,
                "physical_length_m": link.physical_length_m,
                "jitter_logN_mu": link.jitter_logN_mu,
                "jitter_logN_sigma": link.jitter_logN_sigma,
                "recovery_rate": link.recovery_rate,
                "failure_rate": link.failure_rate,
                "time_quantum": link.time_quantum,
            })

    if decoder_blocks:
        for db in decoder_blocks:
            data["decoder_blocks"].append({
                "block_id": db.block_id,
                "processing_efficiency": db.processing_efficiency,
            })

    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)

def save_topology_to_json(swarms, filename="config_topology.json"):
    data = {"swarms": []}
    for swarm in sorted(swarms, key=lambda s: s.swarm_id):
        data["swarms"].append({
            "swarm_id": swarm.swarm_id,
            "client_ids": [c.client_id for c in swarm.clients],
            "server_ids": [s.server_id for s in swarm.servers],
            "comm_link_ids": [l.link_id for l in swarm.comm_links],
        })
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)

def get_servers_and_clients_from_json(filename="config_entities.json"):
    with open(filename, 'r') as f:
        data = json.load(f)
    servers = []
    clients = []

    for sd in data["servers"]:
        server = ThreadedServer(
            server_id=sd["server_id"],
            base_throughput=sd["base_throughput"],
            epsilon=sd["epsilon"],
            memory_capacity=sd["memory_capacity"],
            throughput_dist_std_factor=sd["throughput_dist_std_factor"],
            degrading_factor=sd["degrading_factor"],
            recovery_rate=sd["recovery_rate"],
            failure_rate=sd["failure_rate"],
            gamma=sd["gamma"],
            selection_strategy=sd["selection_strategy"],
            config_filename=sd["config_filename"]
        )
        servers.append(server)

    for cd in data["clients"]:
        client = ThreadedClient(
            client_id=cd["client_id"],
            job_launch_probability=cd["job_launch_probability"],
            max_token_length=cd["max_token_length"],
            min_token_length=cd["min_token_length"],
            external_job_launch=cd["external_job_launch"],
            routing_policy=cd["routing_policy"],
            prompt_mode=cd["prompt_mode"],
            config_filename=cd["config_filename"]
        )
        clients.append(client)

    return servers, clients

def recreate_topology(swarms):

    swarms = sorted(swarms, key=lambda s: s.swarm_id)

    # Build one clone per unique logical entity ID first.
    client_map = {}
    server_map = {}
    for swarm in swarms:
        for client in swarm.clients:
            if client.client_id not in client_map:
                client_map[client.client_id] = client.copy_client()
        for server in swarm.servers:
            if server.server_id not in server_map:
                server_map[server.server_id] = server.copy_server()

    # Rebuild links using the single clones from the maps.
    links_by_swarm_id = {swarm.swarm_id: [] for swarm in swarms}
    for swarm in swarms:
        for comm_link in swarm.comm_links:
            if isinstance(comm_link.from_entity, ThreadedClient):
                new_from_entity = client_map[comm_link.from_entity.client_id]
            else:
                new_from_entity = server_map[comm_link.from_entity.server_id]

            if isinstance(comm_link.to_entity, ThreadedClient):
                new_to_entity = client_map[comm_link.to_entity.client_id]
            else:
                new_to_entity = server_map[comm_link.to_entity.server_id]

            new_comm_link = comm_link.copy_comm_link(
                from_entity=new_from_entity,
                to_entity=new_to_entity
            )
            links_by_swarm_id[swarm.swarm_id].append(new_comm_link)

    # Rebuild swarms with the mapped clones.
    new_swarms = []
    for swarm in swarms:
        swarm_clients = [client_map[c.client_id] for c in swarm.clients]
        swarm_servers = [server_map[s.server_id] for s in swarm.servers]
        new_swarm = Swarm(
            swarm_id=swarm.swarm_id,
            servers=swarm_servers,
            clients=swarm_clients,
            comm_links=links_by_swarm_id[swarm.swarm_id]
        )
        new_swarms.append(new_swarm)

    # Give every cloned client the updated swarm references.
    for client in client_map.values():
        client.swarms = []
        client.add_swarms(new_swarms)

    return new_swarms

def reload_job_metadata_from_logs(system, simulation_dir):
    """
    For each system and each client, reloads job_metadata from the
    corresponding job log file. This is necessary because jobs are
    periodically flushed and must be reloaded to get complete
    metadata analysis.
    """
    job_logs_dir = os.path.join(
        simulation_dir, f"system_{system.system_id}", "client_logs"
    )
    for client in system.clients:
        client_log_path = os.path.join(
            job_logs_dir, f"client_{client.client_id}_jobs.jsonl"
        )
        if not os.path.exists(client_log_path):
            print(
                f"Log file not found for client {client.client_id} "
                f"in system {system.system_id}: {client_log_path}"
            )
            client.job_metadata = {}
            continue
        job_metadata = {}
        with open(client_log_path, "r") as f:
            for line in f:
                job = json.loads(line)
                job_id = job.get("job_id")
                if job_id is not None:
                    job_metadata[job_id] = job
        client.job_metadata = job_metadata

def reload_server_stats_from_logs(system, simulation_dir):
    """
    For each system and each server, reloads server_stats from the
    corresponding server log file. This is necessary because server
    statistics are periodically flushed and must be reloaded to get
    complete analysis.
    """
    server_logs_dir = os.path.join(
        simulation_dir, f"system_{system.system_id}", "server_logs"
    )
    for server in system.servers:
        server_log_path = os.path.join(
            server_logs_dir, f"server_{server.server_id}_stats.jsonl"
        )
        if not os.path.exists(server_log_path):
            print(
                f"Log file not found for server {server.server_id} "
                f"in system {system.system_id}: {server_log_path}"
            )
            server.memory_breakdown_tracking = {}
            continue
        with open(server_log_path, "r") as f:
            for line in f:
                stat_entry = json.loads(line)
                timestamp = stat_entry.get("current_time")
                if timestamp is not None:
                    server.memory_breakdown_tracking[timestamp] = stat_entry

def truncate_array(array, resolution):
    truncated_array = []
    num_chunks = len(array) // resolution
    for i in range(num_chunks):
        min_index = i * resolution
        max_index = min((i + 1) * resolution, len(array))
        chunk = array[min_index:max_index]
        truncated_array.append(np.mean(chunk))
    return np.array(truncated_array)

def plot_server_memory_usage(system, simulation_dir):
    """
    Plots the memory usage of each server in the system over time.
    """
    reload_server_stats_from_logs(system, simulation_dir)
    for server in system.servers:
        if not server.memory_breakdown_tracking:
            print(
                f"No memory breakdown data found for server {server.server_id} "
                f"in system {system.system_id}. Skipping plot."
            )
            continue

    for server in system.servers:
        if not server.memory_breakdown_tracking:
            continue

        timestamps = np.array(sorted(server.memory_breakdown_tracking.keys()))

        allocated_model_memory = [server.memory_breakdown_tracking[t]["model_param_mem_allocated"] // 8 for t in timestamps]
        used_model_memory = [server.memory_breakdown_tracking[t]["model_param_mem_used"] // 8 for t in timestamps]
        allocated_kv_memory = [server.memory_breakdown_tracking[t]["kv_mem_allocated"] // 8 for t in timestamps]
        used_kv_memory = [server.memory_breakdown_tracking[t]["kv_mem_used"] // 8 for t in timestamps]
        allocated_buffer_memory = [server.memory_breakdown_tracking[t]["token_buffer_allocated"] // 8 for t in timestamps]
        used_buffer_memory = [server.memory_breakdown_tracking[t]["token_buffer_used"] // 8 for t in timestamps]
        memory_overload = [server.memory_breakdown_tracking[t]["memory_overload"] // 8 for t in timestamps]

        width = 1000
        plt.figure(figsize=(10, 6))
        plt.bar(timestamps - (3 * width) / 2, allocated_model_memory, label="Allocated Model Memory", width=width, color='pink')
        plt.bar(timestamps - (3 * width) / 2, used_model_memory, label="Used Model Memory", width=width, color='purple')
        plt.bar(timestamps - width / 2, allocated_kv_memory, label="Allocated KV Memory", width=width, color='lightblue')
        plt.bar(timestamps - width / 2, used_kv_memory, label="Used KV Memory", width=width, color='blue')
        plt.bar(timestamps + width / 2, allocated_buffer_memory, label="Allocated Buffer Memory", width=width, color='lightgreen')
        plt.bar(timestamps + width / 2, used_buffer_memory, label="Used Buffer Memory", width=width, color='green')
        plt.bar(timestamps + (3 * width) / 2, memory_overload, label="Memory Overload", width=width, color='red')

        plt.title(f"Server {server.server_id} Memory Usage Over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Memory (bytes)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        plot_dir = os.path.join(simulation_dir, f"system_{system.system_id}", "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, f"server_{server.server_id}_memory_usage.png")
        plt.savefig(plot_path)
        plt.show()
    
def extract_and_plot_job_stats(system, simulation_dir):
    """
    Extracts job statistics from the system and plots relevant metrics.
    """
    reload_job_metadata_from_logs(system, simulation_dir)
    for client in system.clients:
        if not client.job_metadata:
            print(
                f"No job metadata found for client {client.client_id} "
                f"in system {system.system_id}. Skipping plot."
            )
            continue

        # Create a mapping to keep data organized
        token_length_range = range(128, 2049)
        valid_token_lengths = []

        incoming_queue_means = []
        incoming_queue_vars = []
        processing_means = []
        processing_vars = []
        outgoing_queue_means = []
        outgoing_queue_vars = []
        transmission_means = []
        transmission_vars = []
        propagation_means = []
        propagation_vars = []

        for token_length in token_length_range:
            filtered_jobs = [job for job in client.job_metadata.values() if job["total_tokens"] == token_length]

            # Only process lengths that actually contain data
            if filtered_jobs:
                valid_token_lengths.append(token_length)
                
                # Extract times
                times = {
                    "Incoming": [j["service_time_distribution"]["incoming_queue_time"] for j in filtered_jobs],
                    "Processing": [j["service_time_distribution"]["processing_time"] for j in filtered_jobs],
                    "Outgoing": [j["service_time_distribution"]["outgoing_queue_time"] for j in filtered_jobs],
                    "Transmission": [j["service_time_distribution"]["total_transmission_time"] for j in filtered_jobs],
                    "Propagation": [j["service_time_distribution"]["total_propagation_time"] for j in filtered_jobs]
                }
                
                # Calculate and store means and variances for each time category
                incoming_queue_means.append(np.mean(times["Incoming"]))
                incoming_queue_vars.append(np.std(times["Incoming"]))
                processing_means.append(np.mean(times["Processing"]))
                processing_vars.append(np.std(times["Processing"]))
                outgoing_queue_means.append(np.mean(times["Outgoing"]))
                outgoing_queue_vars.append(np.std(times["Outgoing"]))
                transmission_means.append(np.mean(times["Transmission"]))
                transmission_vars.append(np.std(times["Transmission"]))
                propagation_means.append(np.mean(times["Propagation"]))
                propagation_vars.append(np.std(times["Propagation"]))

        valid_token_lengths = truncate_array(valid_token_lengths, resolution=8)

        plt.figure(figsize=(12, 8))
        plt.plot(
            valid_token_lengths,
            truncate_array(incoming_queue_means, resolution=8),
            marker='o', label="Incoming Queue Time",
            color='blue'
        )
        plt.fill_between(
            valid_token_lengths,
            truncate_array(incoming_queue_means, resolution=8) + truncate_array(incoming_queue_vars, resolution=8),
            truncate_array(incoming_queue_means, resolution=8) - truncate_array(incoming_queue_vars, resolution=8),
            alpha=0.2,
            color='blue'
        )

        plt.plot(
            valid_token_lengths,
            truncate_array(processing_means, resolution=8),
            marker='o',
            label="Processing Time",
            color='orange'
        )
        plt.fill_between(
            valid_token_lengths,
            truncate_array(processing_means, resolution=8) + truncate_array(processing_vars, resolution=8),
            truncate_array(processing_means, resolution=8) - truncate_array(processing_vars, resolution=8),
            alpha=0.2,
            color='orange'
        )

        plt.plot(
            valid_token_lengths,
            truncate_array(outgoing_queue_means, resolution=8),
            marker='o',
            label="Outgoing Queue Time",
            color='red'
        )
        plt.fill_between(
            valid_token_lengths,
            truncate_array(outgoing_queue_means, resolution=8) + truncate_array(outgoing_queue_vars, resolution=8),
            truncate_array(outgoing_queue_means, resolution=8) - truncate_array(outgoing_queue_vars, resolution=8),
            alpha=0.2,
            color='red'
        )

        plt.plot(
            valid_token_lengths,
            truncate_array(transmission_means, resolution=8),
            marker='o',
            label="Transmission Time",
            color='green'
        )
        plt.fill_between(
            valid_token_lengths,
            truncate_array(transmission_means, resolution=8) + truncate_array(transmission_vars, resolution=8),
            truncate_array(transmission_means, resolution=8) - truncate_array(transmission_vars, resolution=8),
            alpha=0.2,
            color='green'
        )

        plt.plot(
            valid_token_lengths,
            truncate_array(propagation_means, resolution=8),
            marker='o',
            label="Propagation Time",
            color='purple'
        )
        plt.fill_between(
            valid_token_lengths,
            truncate_array(propagation_means, resolution=8) + truncate_array(propagation_vars, resolution=8),
            truncate_array(propagation_means, resolution=8) - truncate_array(propagation_vars, resolution=8),
            alpha=0.2,
            color='purple'
        )

        plt.legend(fontsize=18)
        plt.tick_params(axis='both', labelsize=16)
        plt.xlabel("Token Sequence Length", size=18)
        plt.ylabel("Time (s)", size=18)
        # plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        plot_dir = os.path.join(simulation_dir, f"system_{system.system_id}", "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, f"client_{client.client_id}_job_stats.png")
        plt.savefig(plot_path)
        plt.show()

def plot_job_stats_all_systems(systems, simulation_dir):
    plt.figure(figsize=(12, 8))
    

    # 2. Collect all total times per token length across all systems and clients
    for system in systems:
        token_time_dict = defaultdict(list)
        reload_job_metadata_from_logs(system, simulation_dir)
        for client in system.clients:
            if not client.job_metadata:
                print(
                    f"No job metadata found for client {client.client_id} "
                    f"in system {system.system_id}. Skipping plot."
                )
                continue

            # Optimize: Group jobs by total_tokens ONCE instead of scanning 1900+ times
            jobs_by_token = defaultdict(list)
            for job in client.job_metadata.values():
                token_len = job.get("total_tokens")
                if 128 <= token_len <= 2048:
                    jobs_by_token[token_len].append(job)

            # Calculate total times for each valid token length
            for token_length, filtered_jobs in jobs_by_token.items():
                # Vectorized sum of all 5 service components across jobs of this token length
                incoming = [j["service_time_distribution"]["incoming_queue_time"] for j in filtered_jobs]
                processing = [j["service_time_distribution"]["processing_time"] for j in filtered_jobs]
                outgoing = [j["service_time_distribution"]["outgoing_queue_time"] for j in filtered_jobs]
                transmission = [j["service_time_distribution"]["total_transmission_time"] for j in filtered_jobs]
                propagation = [j["service_time_distribution"]["total_propagation_time"] for j in filtered_jobs]

                # Compute total times per job, then record the mean total time for this client
                total_times = np.array(incoming) + np.array(processing) + np.array(outgoing) + np.array(transmission) + np.array(propagation)
                token_time_dict[token_length].append(np.mean(total_times))

        if not token_time_dict:
            print("No job data collected across any systems.")
            continue

        # 3. Aggregate results across ALL systems and clients
        valid_token_lengths = sorted(token_time_dict.keys())
        
        # Y-values (mean & spread) calculated directly per token length
        job_times_mean = np.array([np.mean(token_time_dict[i]) for i in valid_token_lengths])
        job_times_std = np.array([np.std(token_time_dict[i]) if len(token_time_dict[i]) > 1 else 0.0 for i in valid_token_lengths])

        # 4. Truncate / Downsample X and Y synchronously to guarantee equal dimensions
        valid_token_lengths_trunc = truncate_array(valid_token_lengths, resolution=8)
        job_times_mean_trunc = truncate_array(job_times_mean, resolution=8)
        job_times_std_trunc = truncate_array(job_times_std, resolution=8)

        # 5. Plotting
        plt.plot(
            valid_token_lengths_trunc,
            job_times_mean_trunc,
            marker='o',
            label=f"{system.system_type}",
        )
        plt.fill_between(
            valid_token_lengths_trunc,
            job_times_mean_trunc + job_times_std_trunc,
            job_times_mean_trunc - job_times_std_trunc,
            alpha=0.2,
        )
    plt.tick_params(axis='both', labelsize=16)

    plt.xlabel("Token Sequence Length", fontsize=18)
    plt.ylabel("Service Time (s)", fontsize=18)
    plt.legend(fontsize=18)
    plt.grid(True)
    plt.tight_layout()
    
    plot_path = os.path.join(simulation_dir, "all_systems_job_stats.png")
    plt.savefig(plot_path)
    plt.show()

def plot_system_job_rate(system, simulation_dir="Simulation"):
    timestamps = truncate_array(list(system.job_rate_dict.keys()), resolution=5000)
    job_launch_rates = truncate_array([system.job_rate_dict[t]["job_launch_rate"] for t in system.job_rate_dict], resolution=5000)
    num_jobs_in_system = truncate_array([system.job_rate_dict[t]["no_of_jobs_in_system"] for t in system.job_rate_dict], resolution=5000)

    # 1. Create the primary axis
    fig, ax1 = plt.subplots(figsize=(12, 8))

    # 2. Plot on the primary (left) y-axis
    color = 'tab:blue'
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Job Launch Rate", color=color)
    ax1.plot(
        timestamps,
        job_launch_rates,
        marker='o',
        color=color,
        label="Job Launch Rate",
    )
    ax1.tick_params(axis='y')

    # 3. Create the twin axis on the right side
    ax2 = ax1.twinx()

    # 4. Plot your secondary metric on the right y-axis
    color = 'tab:blue'
    ax2.set_ylabel("Number of Jobs in System (scaled)", color=color)  # Right y-axis label
    ax2.plot(
        timestamps,
        num_jobs_in_system,  # Scale the number of jobs for better visualization
        color=color,
        linestyle='--',
        label="Number of Jobs in System",
    )
    ax2.tick_params(axis='y')

    plt.xlabel("Timestamp")
    plt.ylabel("Job Launch Rate")
    plt.title("System Job Rate")
    plt.grid(True)
    plot_dir = os.path.join(simulation_dir, f"system_{system.system_id}", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"system_{system.system_id}_job_rate.png")
    plt.savefig(plot_path)
    plt.show()

def plot_all_systems_job_rate(systems, simulation_dir="Simulation"):
    # Create a single canvas for all systems
    fig, ax1 = plt.subplots(figsize=(14, 8))
    ax2 = ax1.twinx()  # Shared right y-axis

    # Color palette - grabs distinct colors for up to N systems
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(systems), 10)))

    # Store handles for a clean, grouped legend
    handles = []

    for idx, system in enumerate(systems):
        if not hasattr(system, "job_rate_dict") or not system.job_rate_dict:
            print(f"No job rate data found for system {getattr(system, 'system_id', 'unknown')}. Skipping.")
            continue

        timestamps = list(system.job_rate_dict.keys())
        job_launch_rates = [system.job_rate_dict[t]["job_launch_rate"] for t in timestamps]
        num_jobs = [system.job_rate_dict[t]["no_of_jobs_in_system"] for t in timestamps]

        timestamps = truncate_array(timestamps, resolution=5)
        job_launch_rates = truncate_array(job_launch_rates, resolution=5)
        num_jobs = truncate_array(num_jobs, resolution=5)

        system_color = colors[idx % 10]
        sys_id = getattr(system, "system_id", f"sys_{idx}")

        # 1. Left Y-Axis: Job Launch Rate (Solid Line)
        l1 = ax1.plot(
            timestamps,
            job_launch_rates,
            marker='o',
            linestyle='-',
            color=system_color,
            alpha=0.8,
            label=f"Sys {sys_id}: Launch Rate"
        )

        # 2. Right Y-Axis: Jobs in System (Dashed Line)
        l2 = ax2.plot(
            timestamps,
            num_jobs,
            marker='x',
            linestyle='--',
            color=system_color,
            alpha=0.8,
            label=f"Sys {sys_id}: Jobs in System"
        )

        handles.extend(l1 + l2)

    # Axis Labels & Styling
    ax1.set_xlabel("Time (s)", fontsize=18)
    ax1.set_ylabel("Job Launch Rate (Solid)", color='black', fontsize=18)
    ax2.set_ylabel("Number of Jobs in System (Dashed)", color='black', fontsize=18)
    ax1.tick_params(axis='both', labelsize=16)
    ax2.tick_params(axis='both', labelsize=16)
    plt.title("System Job Rates Comparison Across All Systems", fontsize=22)

    ax1.grid(True, linestyle=':', alpha=0.6)

    # Consolidated Legend placed outside/top-right so it doesn't cover data
    ax1.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.15, 1),
        borderaxespad=0., 
        fontsize=18
    )
    fig.tight_layout()

    # Save to the main simulation output directory
    plot_dir = os.path.join(simulation_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, "all_systems_job_rate_comparison.png")

    fig.savefig(plot_path, bbox_inches='tight')
    plt.show()
    plt.close(fig)