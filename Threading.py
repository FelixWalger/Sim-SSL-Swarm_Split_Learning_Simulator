import copy
import json
import os
import queue
import random
import sys
import threading
import time

import networkx as nx
import numpy as np

from Client import Client
from Communicationlink import CommunicationLink
from DecoderBlock import DecoderBlock
from Server import Server
from Swarm import Swarm
from System import System


class ThreadedCommunicationLink(CommunicationLink):
    """
    A subclass of CommunicationLink adjusted for multithreaded systems.
    Adds an outgoing queue to support multithreaded communication
    between entities in different swarm threads.
    """
    def __init__(self, link_id, from_entity, to_entity, queue=None, seed=None, *args, **kwargs):
        """
        :param queue: An optional queue for this communication link,
                      shared with the receiving entity in the next
                      swarm.
        """
        super().__init__(link_id, from_entity, to_entity, *args, **kwargs)
        self.outgoing_queue = queue
    
    def copy_comm_link(self, from_entity, to_entity):
        """
        Create a clean copy of the communication link with the same intrinsic
        properties (data_rate, latency params, failure model) but reset runtime
        state (active_transmissions, link_state, Markov clock). The from/to
        entities are replaced as specified.
        """
        new_link = ThreadedCommunicationLink(
            link_id=self.link_id,
            from_entity=from_entity,
            to_entity=to_entity,
            data_rate_bps=self.data_rate_bps,
            speed_of_signal_m_s=self.speed_of_signal_m_s,
            physical_length_m=self.physical_length_m,
            jitter_logN_mu=self.jitter_logN_mu,
            jitter_logN_sigma=self.jitter_logN_sigma,
            recovery_rate=self.recovery_rate,
            failure_rate=self.failure_rate,
            time_quantum=self.time_quantum,
            initial_state="UP",
            config_filename='config_simulation.json'
        )
        # Runtime state (active_transmissions, link_state, time_to_next_state_switch)
        # are automatically reset by parent __init__, and outgoing_queue is None
        # (to be set by add_outgoing_queue later)
        return new_link
    
    def add_outgoing_queue(self, queue):
        """
        Add an outgoing queue to the communication link.
        """
        self.outgoing_queue = queue
    
    def add_job_iteration(self, job_iteration, current_time):
        """
        Add a job iteration to the link's active transmissions and
        calculate its expected arrival time at the receiver.
        The job iteration is also added to the outgoing queue for
        the receiving entity to process.
        """
        super().add_job_iteration(job_iteration, current_time)
        
        job = job_iteration.job
        if self.from_entity and isinstance(self.from_entity, ThreadedClient):
            job.client_time += (current_time - job.location_timestamp)
            job.location_timestamp = current_time
        elif self.from_entity and isinstance(self.from_entity, ThreadedServer):
            job.server_time += (current_time - job.location_timestamp)
            job.location_timestamp = current_time

    def _deliver_completed_transmissions(self, current_time):

        """
        Adjusted deliver_completed_transmissions method for multithreaded
        system. Completed job iterations are passed through the queue after
        transmission completion, and the receiving entity gets job
        iterations from the queue for further processing.
        Optionally, batching of job iterations can be implemented to reduce
        threading overhead, but it's avoided here to maintain correctness of
        simulation.
        """
        completed = []
        # List of completed transmissions generated.
        for tx in self.active_transmissions:
            arr_t = tx["arrival_time_at_receiver"]
            if arr_t is not None and current_time >= arr_t:
                completed.append(tx)
        # Completed transmissions added one by one to the outgoing
        # queue.
        for tx in completed:
            job_iter = tx["job_iteration"]

            job = job_iter.job
            job.total_propagation_time += (current_time - job.event_timestamp)
            job.event_timestamp = current_time
            
            self.outgoing_queue.put(job_iter)
        # Active transmissions list updated to remove completed
        # transmissions.
        self.active_transmissions = [
            tx
            for tx in self.active_transmissions
            if tx not in completed
        ]


class ThreadedServer(Server):
    """
    A subclass of Server adjusted for multithreaded systems. Adds a list
    of incoming queues from communication links of the previous swarm.
    """
    def __init__(
            self,
            server_id,
            epsilon=0,
            memory_capacity=None,
            throughput_dist_std_factor=None,
            recovery_rate=None,
            failure_rate=None,
            base_throughput=None,
            degrading_factor=None,
            gamma=None,
            decoder_blocks=None,
            selection_strategy=None,
            seed=None,
            config_filename='config_simulation.json',
            queues=None
        ):
        """
        :param queues: List of queues corresponding to
                       communication links from the previous swarm.
        """
        super().__init__(
            server_id,
            epsilon=epsilon,
            memory_capacity=memory_capacity,
            throughput_dist_std_factor=throughput_dist_std_factor,
            recovery_rate=recovery_rate,
            failure_rate=failure_rate,
            base_throughput=base_throughput,
            degrading_factor=degrading_factor,
            gamma=gamma,
            decoder_blocks=decoder_blocks,
            selection_strategy=selection_strategy,
            seed=seed,
            config_filename=config_filename
        )
        self.arrival_queues = queues if queues is not None else []
    
    def copy_server(self):
        """
        Create a clean copy of the server with the same intrinsic properties
        (server_id, capacity, throughput model, decoder blocks, failure rates)
        but reset runtime state (queues, memory usage counters, job metadata,
        clock state). Threaded arrival_queues are initialized empty.
        """
        new_server = ThreadedServer(
            server_id=self.server_id,
            base_throughput=self.base_throughput,
            queues=[],  # Empty arrival_queues for threaded mode
            seed=None,
            epsilon=self.epsilon,
            memory_capacity=self.cache_memory_capacity,
            throughput_dist_std_factor=self.throughput_dist_std_factor,
            degrading_factor=self.degrading_factor,
            decoder_blocks=[block.copy() for block in self.decoder_blocks.values()],
            selection_strategy=self.selection_strategy,
            config_filename=self.config_filename
        )
        # Copy intrinsic failure/recovery model parameters
        new_server.recovery_rate = self.recovery_rate
        new_server.failure_rate = self.failure_rate
        new_server.gamma = self.gamma
        # Do NOT copy runtime state: is_dropped_out, GLOBAL_TIME,
        # next_failure_time, next_recovery_time, incoming_queues,
        # outgoing_queues, job_metadata, current_open_jobs,
        # memory usage counters - all start fresh.
        return new_server
    
    def copy_decoder_blocks(self):
        """
        Create copies of the decoder blocks associated with this server.
        Each decoder block is copied with the same intrinsic properties
        but reset runtime state.
        """
        new_blocks = []
        for block in self.decoder_blocks.values():
            new_block = DecoderBlock(
                block_id=block.block_id,
                processing_efficiency=block.processing_efficiency,
                config_filename="config_simulation.json"
            )
            new_blocks.append(new_block)
        return new_blocks

    def add_arrival_queue(self, queue):
        """
        Add an arrival queue to the list of queues.
        Architecture: The servers in the (n)th swarm share queues with
        (usually all) communication links from the (n-1)th swarm.
        """
        self.arrival_queues.append(queue)

    def run_time_step(self, time_quantum, current_time):
        """
        Extracts job iterations from arrival queues and performs
        queueing operations on them before calling the original
        run_time_step method.
        """
        # Iterate through all arrival queues and extract job iterations
        # if non empty.
        for q in self.arrival_queues:
            while not q.empty():
                try:
                    job_iter = q.get_nowait()
                    # Iteration handled differently based on job status
                    job = job_iter.job
                    job.commlink_time += (current_time - job.location_timestamp)
                    job.location_timestamp = current_time
                    if job_iter.job.status == "initialization":
                        self.start_job(job_iter)
                    else:
                        self.add_jobIteration_to_queue(job_iter, current_time)
                        job.server_residual_time += (current_time - job.event_timestamp)
                        job.event_timestamp = current_time
                except Exception as e:
                    print(f"Exception : {e}")
                    break
        # Call original
        super().run_time_step(time_quantum=time_quantum, current_time=current_time)


class ThreadedClient(Client):
    """
    A subclass of Client adjusted for multithreaded systems. Adds a
    list of incoming queues from communication links of the previous
    swarm.
    Adds arrival queues from previous swarm's communication links
    to the client initialization.
    """
    def __init__(self, client_id, max_token_length=None, min_token_length=None, seed=None,
                 job_launch_probability=0.01, external_job_launch=False, routing_policy=None,
                 prompt_mode=None, current_time=0.1, swarms=None,
                 config_filename='config_simulation.json', queues=None):
        """
        :param queues: List of queues corresponding to
                       communication links from the last swarm.
        """
        super().__init__(
            client_id,
            max_token_length=max_token_length,
            min_token_length=min_token_length,
            seed=seed,
            job_launch_probability=job_launch_probability,
            external_job_launch=external_job_launch,
            routing_policy=routing_policy,
            prompt_mode=prompt_mode,
            current_time=current_time,
            swarms=swarms,
            config_filename=config_filename
        )
        self.arrival_queues = queues if queues is not None else []
    
    def copy_client(self, new_client_id=None):
        """
        Create a clean copy of the client with the same intrinsic properties
        (token bounds, routing policy, job launch config, swarms, topology)
        but reset runtime state (queues, job metadata, counters, clock state).
        Threaded arrival_queues are initialized empty.
        
        :param new_client_id: Optional new ID for the cloned client.
                              If None, reuses self.client_id (may cause collisions).
        """
        new_client = ThreadedClient(
            client_id=new_client_id if new_client_id is not None else self.client_id,
            job_launch_probability=self.job_launch_probability,
            queues=[],  # Empty arrival_queues for threaded mode
            seed=None,
            max_token_length=self.max_token_length,
            min_token_length=self.min_token_length,
            external_job_launch=self.external_job_launch,
            routing_policy=self.routing_policy,
            prompt_mode=self.prompt_mode,
            current_time=0.1,
            swarms=self.swarms,
            config_filename=self.config_filename
        )
        # Copy topology reference
        if self.topology is not None:
            new_client.topology = self.topology
        # Do NOT copy runtime state: outgoing_job_iterations, incoming_job_iterations,
        # job_metadata, job_waiting_dict, counters (failed_routing_count, etc.),
        # clock state (current_time, time_quantum, launch_in_next_time_step, etc.)
        # - all start fresh.
        return new_client

    def add_arrival_queue(self, queue):
        """
        Add an arrival queue to the list of queues.
        Architecture: The clients in the (0)th swarm share queues with
        communication links from the (n)th swarm that are connected to
        them.
        """
        self.arrival_queues.append(queue)

    def process_time_step(self, time_quantum, current_time):
        """
        Extracts job iterations from arrival queues and performs
        queueing operations on them before calling the original
        process_time_step method.
        """
        # Iterate through all arrival queues and extract job iterations
        # if non empty.
        if self.arrival_queues:
            for q in self.arrival_queues:
                while not q.empty():
                    # Add all job iterations to the queue.
                    try:
                        job_iter = q.get_nowait()
                        self.add_jobIteration_to_queue(job_iter, current_time)
                    except Exception as e:
                        print(f"Exception : {e}")
                        break
        # Call original
        super().process_time_step(time_quantum=time_quantum, current_time=current_time)


class ThreadedSystem(System):
    """
    A subclass of System adjusted for multithreaded execution. Here,
    queue creation is handled based on topology of the system, and
    time steps are synchronized across all swarms. Periodic logging
    of completed jobs is also performed.
    Additionaly, the mode of job launching can be configured. Jobs
    are launched probabilistically by default, or deterministically
    at fixed intervals if specified.

    """
    def __init__(
            self,
            job_launch_mode = None,
            step_hard_limit = None,
            system_type=None,
            config_filename='config_simulation.json',
            *args,
            **kwargs
        ):
        """
        Here, the values necessary for multithreaded execution are
        declared but not initialized. These include the list of swarm
        threads, the global time of the system and the tick and
        tock barriers.
        :attr tick_barrier:        Barrier to synchronize the start of
                                    each time step across all swarm
                                    threads and the system thread.
        :attr tock_barrier:        Barrier to synchronize the end of
                                    each time step across all swarm
                                    threads and the system thread.
        :attr global_time:         The global time of the system,
                                    which is passed to swarm threads for
                                    processing their time steps.
        :attr lock:                A threading lock to synchronize
                                    access to shared variables like
                                    active_threads.
        :attr active_threads:      A counter to track the number of
                                    active swarm threads, used mainly to
                                    determine whether all threads have
                                    completed their work after the main
                                    loop of time steps.
        :param job_launch_mode:     Mode of job launching, either
                                    "probabilistic" or "deterministic".
        :param step_hard_limit:     If True, swarm threads will stop
                                    processing after the given number of
                                    steps, even if there are unfinished
                                    jobs.
                                    If False, swarm threads will
                                    continue processing until all jobs
                                    are finished, regardless of the
                                    number of steps initially run.
        """
        super().__init__(*args, **kwargs)
        self.tick_barrier = None
        self.tock_barrier = None
        self.global_time = 0.00
        self.lock = threading.Lock()
        self.active_threads = 0
        with open(config_filename, 'r') as config_file:
            config_simulation = json.load(config_file)
        self.job_launch_mode =(
            job_launch_mode if job_launch_mode is not None
            else config_simulation.get("job_launch_mode", "deterministic")
        )
        self.step_hard_limit =(
            step_hard_limit if step_hard_limit is not None
            else config_simulation.get("step_hard_limit", False)
        )
        self.job_launch_rate = 0.00
        self.no_of_jobs_in_system = 0
        self.steps_between_job_launches = 1e5
        self.job_rate_dict = {}
        self.num_jobs_history = []
        self.system_type = system_type if system_type is not None else "Base"
    
    def create_topology_from_swarms(self):
        """
        Create the communication links and queues between swarms based on
        the topology defined in the configuration. 
        """
        G = nx.DiGraph()
        for swarm in self.swarms_dict.values():
            for client in swarm.clients:
                G.add_node(f"client_{client.client_id}", object=client)
            for server in swarm.servers:
                G.add_node(f"server_{server.server_id}_in")
                G.add_node(f"server_{server.server_id}_out")
                G.add_edge(
                    f"server_{server.server_id}_in",
                    f"server_{server.server_id}_out",
                    cost=1.0 / server.actual_throughput,
                    object=server
                )
        
        for link in self.communication_links:
            latency = link.get_expected_latency_per_token(self.d_model * self.precision)
            if isinstance(link.from_entity, ThreadedClient):
                G.add_edge(
                    f"client_{link.from_entity.client_id}",
                    f"server_{link.to_entity.server_id}_in",
                    cost=latency,
                    object=link
                )
            elif isinstance(link.to_entity, ThreadedClient):
                G.add_edge(
                    f"server_{link.from_entity.server_id}_out",
                    f"client_{link.to_entity.client_id}_SINK",
                    cost=latency,
                    object=link
                )
            else:
                G.add_edge(
                    f"server_{link.from_entity.server_id}_out",
                    f"server_{link.to_entity.server_id}_in",
                    cost=latency,
                    object=link
                )
        return G
    
    def assign_topology_to_clients(self):
        for client in self.clients:
            client.add_swarms(self.swarms)
            G = nx.DiGraph()
            G = self.topology.copy()
            for cli in self.clients:
                if cli.client_id != client.client_id:
                    G.remove_node(f"client_{cli.client_id}")
                    G.remove_node(f"client_{cli.client_id}_SINK")
                else:
                    G = nx.relabel_nodes(G, {f"client_{cli.client_id}_SINK": "SINK_in"})
            client.add_topology(G)

    def init_arrival_queues(self):
        """
        For each communication link, a queue is established between the
        link and the entitiy in the next swarm (client or server). The
        link sends job iterations which is to be received by the entity
        through the queue.
        """
        for link in self.communication_links:
            q = queue.Queue()
            link.add_outgoing_queue(q)
            link.to_entity.add_arrival_queue(q)

    def make_system_init(self):
        """
        System initialization with creation of arrival queues and
        synchronization barriers.
        Here, the no. of threads for the barriers is set as (no. of
        swarms + 1) to account for the main system thread.
        """
        if self.system_init == "swarm_based":
            self._init_from_swarms()
        elif self.system_init == "optimized_topology":
            self.initialize_topology_heuristics(3, 3)
        self.topology = self.create_topology_from_swarms()
        self.assign_topology_to_clients()
        self.init_arrival_queues()
        self.set_routing_policy()
        # Swarms now exist; create barriers with correct no. of threads.
        self.tick_barrier = threading.Barrier(len(self.swarms) + 1)
        self.tock_barrier = threading.Barrier(len(self.swarms) + 1)

    def flush_terminated_jobs(self, client, system_log_dir):
        """
        Move terminated job metadata from memory to a JSONL file.
        Each line is a self-contained JSON object for one job, and each
        client has its own log file.
        """
        terminated_ids = [
            job_id for job_id, meta in client.job_metadata.items()
            if meta["terminated"]
        ]
        if not terminated_ids:
            return
        log_dir = os.path.join(system_log_dir, "client_logs")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"client_{client.client_id}_jobs.jsonl")
        with open(path, "a") as f:
            for job_id in terminated_ids:
                meta = client.job_metadata[job_id]
                record = {"job_id": job_id, **meta}
                f.write(json.dumps(record) + "\n")
                del client.job_metadata[job_id]
    
    def flush_server_stats(self, server, system_log_dir):
        """
        Flush server statistics to a JSONL file. Each line is a self-contained
        JSON object for one server, and each server has its own log file.
        """
        log_dir = os.path.join(system_log_dir, "server_logs")
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, f"server_{server.server_id}_stats.jsonl")
        with open(path, "a") as f:
            for key, value in server.memory_breakdown_tracking.items():
                f.write(json.dumps(value) + "\n")
        server.memory_breakdown_tracking.clear()
    
    def check_system_overload(self):
        """
        Check if any server is overloaded based on its memory usage.
        If a server's memory usage exceeds 90% of its capacity, it is
        considered overloaded. This method can be used to trigger
        adjustments in job creation rate or other system parameters.
        """
        with open('config_simulation.json', 'r') as config_file:
            config_simulation = json.load(config_file)
        token_range = config_simulation.get("token_length_range")
        average_token_length = sum(token_range) / 2 if token_range else 0
        average_job_size = (5 * average_token_length / 2) * self.d_model * self.precision
        for swarm in self.swarms:
            if swarm.swarm_id == 0:  # Check only the first swarm for overload
                continue
            if all(server.all_memory_allocated + average_job_size >= server.cache_memory_capacity for server in swarm.servers):
                return True
        return False

    def flush_all_clients(self, system_log_dir):
        """
        Flush terminated job metadata for all clients to disk.
        """
        for client in self.clients:
            self.flush_terminated_jobs(client, system_log_dir)
    
    def flush_all_servers(self, system_log_dir):
        """
        Flush server statistics for all servers to disk.
        """
        for server in self.servers:
            self.flush_server_stats(server, system_log_dir)
    
    def adjust_job_creation_rate(self):
        """
        Used to adjust the job creation rate of the system based on the number of jobs in the system.
        Used exclusively for Experiment C.
        """
        pass

    def initialize_topology_heuristics(self, num_swarms, num_decoder_blocks):
        """
        Initializes the system with a balanced-throughput based
        heuristic for swarm creation and decoder block assignment. 
        """
        self.swarms = []
        self.DecoderBlock_list = []
        swarm_servers = [[] for _ in range(num_swarms)]
        swarm_comm_links = [[] for _ in range(num_swarms)]
        servers = sorted(self.servers, key=lambda s: s.base_throughput, reverse=True)
        for i in range(1, len(swarm_servers) + 1):
            server = random.choice(servers)
            swarm_servers[i - 1].append(server)
            servers.remove(server)
        while servers:
            chosen_i = swarm_servers.index(min(swarm_servers, key=lambda x: sum(s.base_throughput for s in x)))
            server = servers.pop(0)
            swarm_servers[chosen_i].append(server)
        for i in range(len(swarm_servers)):
            decoder_block = DecoderBlock(
                block_id=i,
                processing_efficiency=1.0
                )
            self.DecoderBlock_list.append(decoder_block)
            num_decoder_blocks -= 1
            for server in swarm_servers[i]:
                db_copy = copy.deepcopy(decoder_block)
                server.assign_decoder_block(db_copy)
        while num_decoder_blocks > 0:
            chosen_i = swarm_servers.index(max(swarm_servers, key=lambda x: sum(s.base_throughput for s in x)))
            decoder_block = DecoderBlock(
                block_id=len(self.DecoderBlock_list),
                processing_efficiency=1.0
                )
            self.DecoderBlock_list.append(decoder_block)
            num_decoder_blocks -= 1
            for server in swarm_servers[chosen_i]:
                db_copy = copy.deepcopy(decoder_block)
                server.assign_decoder_block(db_copy)
        
        self.communication_links = []
        for i in range(num_swarms - 1):
            for server in swarm_servers[i]:
                for next_server in swarm_servers[i + 1]:
                    link_id = f"link_{server.server_id}_to_{next_server.server_id}"
                    link = ThreadedCommunicationLink(
                        link_id=link_id,
                        from_entity=server,
                        to_entity=next_server,
                        config_filename='config_simulation.json'
                    )
                    self.communication_links.append(link)
                    swarm_comm_links[i].append(link)

        links_from_clients = []
        links_to_clients = []
        for client in self.clients:
            for server in swarm_servers[0]:
                link_id = f"link_{client.client_id}_to_{server.server_id}"
                link = ThreadedCommunicationLink(
                    link_id=link_id,
                    from_entity=client,
                    to_entity=server,
                    config_filename='config_simulation.json'
                )
                self.communication_links.append(link)
                links_from_clients.append(link)
            for server in swarm_servers[-1]:
                link_id = f"link_{server.server_id}_to_{client.client_id}"
                link = ThreadedCommunicationLink(
                    link_id=link_id,
                    from_entity=server,
                    to_entity=client,
                    config_filename='config_simulation.json'
                )
                self.communication_links.append(link)
                links_to_clients.append(link)
        
        client_swarm = Swarm(
            swarm_id=0,
            clients=self.clients,
            comm_links=links_from_clients,
            )
        self.swarms.append(client_swarm)
        for i in range(1, num_swarms):
            swarm = Swarm(
                swarm_id=i,
                servers=swarm_servers[i - 1],
                comm_links=swarm_comm_links[i - 1],
            )
            self.swarms.append(swarm)
        last_swarm = Swarm(
            swarm_id=num_swarms,
            servers=swarm_servers[-1],
            comm_links=links_to_clients
            )
        self.swarms.append(last_swarm)

        self._init_from_swarms()
        
    def swarm_process_main(self, swarm, time_quantum, max_steps):
        """
        Carrier function which allows execution of the swarm time step
        in separate threads, allowing for concurrent execution of
        swarms.
        The tick barrier ensures that all swarm threads wait until the
        main thread advances time, whereas the tock barrier ensures that
        the main thread waits until all swarm threads finish processing.
        Together, they enforce stepwise execution across all swarms —
        one tick at a time, no thread runs ahead.
        """
        thr_active = True  # Flag to indicate whether this swarm thread is still active

        if self.job_launch_mode == "deterministic" and swarm.swarm_id == 0:
            # For deterministic job launch, we fix the no. of steps
            # between external launches.
            avg_job_launch_prob = np.mean(
                [client.job_launch_probability for client in swarm.clients]
            )
            self.steps_between_job_launches = int(1/avg_job_launch_prob)
            for client in swarm.clients:
                client.launch_job_stop()
                client.external_job_launch = True
            self.job_launch_rate = avg_job_launch_prob * len(self.clients)
        else:
            self.job_launch_rate = sum(
                client.job_launch_probability for client in self.clients
            )  # Store the average job launch probability for swarm logging

        # First loop to execute the given number of time steps
        for step in range(max_steps):
            self.tick_barrier.wait()   # wait for main thread to signal tick
            if (
                swarm.swarm_id == 0
                and self.job_launch_mode == "deterministic"
                and step % self.steps_between_job_launches == 0
            ): # Launch job externally for deterministic mode at fixed intervals.
                for client in swarm.clients:
                    client.start_new_job(current_time=self.global_time)
            swarm.process_time_step(
                time_quantum=time_quantum,
                current_time=self.global_time
            )
            self.tock_barrier.wait()   # signal main thread that this swarm is done

        # Second loop to allow system to complete unterminated jobs,
        # if the option is enabled.
        if not self.step_hard_limit:
            self.job_launch_rate = 0.0
            while self.active_threads > 1:
                self.tick_barrier.wait()   # wait for main thread to signal tick
                leftover_work = (
                    any(
                        not client.job_metadata[job_id]["terminated"]
                        for client in self.clients for job_id in client.job_metadata
                    ) or
                    any(
                        server.job_metadata for server in self.servers
                    )  # Different critera of "unfinished work" for client and server swarms
                )
                if thr_active:  # Check if the thread is active
                    if leftover_work:  # If there is leftover work, process the time step
                        swarm.process_time_step(
                            time_quantum=time_quantum,
                            current_time=self.global_time
                        )
                    else:  # No leftover work, mark thread as inactive
                        thr_active = False
                        with self.lock:
                            self.active_threads -= 1
                self.tock_barrier.wait()
        else:
            # If step hard limit is enabled, we simply mark the thread as inactive after max_steps
            thr_active = False
            with self.lock:
                self.active_threads = 1

    def run_time_steps(self, steps=1000, time_quantum=0.001, start_time=0.0):
        """
        Run the system for a given number of time steps, using the
        new swarm_process_main.
        """
        # Use simulation_dir from config if available
        simulation_dir = getattr(self, 'simulation_dir', None)
        if simulation_dir is None:
            if hasattr(self, 'config') and 'simulation_dir' in self.config:
                simulation_dir = os.path.abspath(self.config['simulation_dir'])
            else:
                simulation_dir = os.path.abspath('Simulation')
        system_log_dir = os.path.join(simulation_dir, f"system_{self.system_id}")
        # Create per-system log directory
        log_dir = os.path.join(system_log_dir, "client_logs")
        os.makedirs(log_dir, exist_ok=True)

        swarm_threads = []
        for swarm in self.swarms:
            t = threading.Thread(
                target=self.swarm_process_main,
                args=(swarm, time_quantum, steps)
            )
            swarm_threads.append(t)

        for t in swarm_threads:
            t.start()

        self.active_threads = len(swarm_threads) + 1
        self.global_time = start_time
        previous_time = start_time
        start = time.perf_counter()
        sys.stdout = open(os.devnull, 'w')  # Suppress print statements

        # Main loop to trigger time steps
        for _ in range(steps):
            self.global_time += time_quantum
            num_jobs_in_system = sum(len(client.job_metadata) for client in self.clients)
            self.tick_barrier.wait()   # release all swarm threads
            self.tock_barrier.wait()   # wait for all swarm threads to finish
            end = time.perf_counter()
            job_launch_rate = self.job_launch_rate if self.job_launch_mode == "probabilistic" else len(self.clients)/self.steps_between_job_launches
            if end - previous_time > 1.0:  # Log every 1 second of real time
                print(
                    f"Simulation time: {self.global_time:.2f}s, "
                    f"Real time elapsed: {end - start:.2f}s",
                    f"No. of jobs in system: {num_jobs_in_system}",
                    f"System job launch rate: {job_launch_rate:.7f} "
                    f"System overload status: {self.check_system_overload()}",
                    file=sys.__stdout__
                )
                previous_time = end
                self.flush_all_clients(system_log_dir)
                self.flush_all_servers(system_log_dir)

        for client in self.clients:
            client.launch_job_stop()
            client.external_job_launch = False

        while self.active_threads > 1:
            self.global_time += time_quantum
            num_jobs_in_system = sum(len(client.job_metadata) for client in self.clients)
            self.tick_barrier.wait()   # release all swarm threads
            self.tock_barrier.wait()   # wait for all swarm threads to finish
            end = time.perf_counter()
            if end - previous_time > 1.0:  # Log every 1 second of real time
                print(
                    f"Simulation time: {self.global_time:.2f}s, "
                    f"Real time elapsed: {end - start:.2f}s",
                    f"No. of jobs in system: {num_jobs_in_system}",
                    f"System job launch rate: {self.job_launch_rate:.7f}",
                    f"System overload status: {self.check_system_overload()}",
                    file=sys.__stdout__
                )
                previous_time = end
                self.flush_all_clients(system_log_dir)
                self.flush_all_servers(system_log_dir)

        # Wait for all swarm threads to finish
        for t in swarm_threads:
            t.join()

        # Final flush after all threads have completed
        self.flush_all_clients(system_log_dir)
        self.flush_all_servers(system_log_dir)

        sys.stdout = sys.__stdout__  # Restore original stdout
