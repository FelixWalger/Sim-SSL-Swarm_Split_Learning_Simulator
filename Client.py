import json
import os
import random

import networkx as nx
import numpy as np


class Client:
    """
    Client class designed to operate at every simulation time quantum.
    - Optionally launching new jobs, initializing their metadata.
    - Processing throughpass of jobs by updating job status and
      metadata, and launching new iterations based on the current
      state of the job. Throughpass is processed when a job iteration
      returns to the client (represented as the sink node in the route).
    - Sends outgoing job iterations to the corresponding server in the
      route determined by the routing policy.
    - Maintains metadata for each job, including timing, token counts,
      and other relevant information. This is used for later analysis
      of the simulation.
    - Determines job routes based on routing policy and the current
      state of the network. As such, the client knows the full topology.
    """
    def __init__(
            self,
            client_id,
            max_token_length=None,
            min_token_length=None,
            seed=None,
            job_launch_probability=0.25,
            external_job_launch=False,
            routing_policy=None,
            prompt_mode=None,
            current_time=0.1,
            swarms=None,
            config_filename='config_simulation.json'
    ):
        """
        :param client_id:              Unique identifier for the
                                         client.
        :param max_token_length:         Maximum number of tokens for
                                         random job generation.
        :param min_token_length:         Minimum number of tokens for
                                         random job generation.
        :param seed:                     Optional random seed for
                                         reproducibility.
        :param job_launch_probability:   Probability of launching a new
                                         job at each time step
        :param external_job_launch:      Flag to indicate if jobs should
                                         be launched externally.
        :param routing_policy:           e.g., "min_cost_flow",
                                         "throughput", or "random".
        :param config_filename:          Name of the JSON config file.
        """

        # 1) Load global simulation config (example usage)
        self.config_filename = config_filename
        config_path = os.path.join(os.path.dirname(__file__), config_filename)
        with open(config_path, 'r') as config_file:
            config_simulation = json.load(config_file)

        config_client_properties = config_simulation["client_properties"]

        # 2) Store basic parameters
        self.client_id = int(client_id)
        self.id = self.client_id
        self.topology = None
        self.job_launch_probability = job_launch_probability
        self.external_job_launch = external_job_launch
        self.routing_policy = (
            routing_policy
            if routing_policy is not None
            else config_simulation["routing_policy"]
        )
        self.prompt_mode = (
            prompt_mode
            if prompt_mode is not None
            else config_client_properties["prompt_mode"]
        )
        self.d_model = config_simulation["d_model"]
        self.precision = config_simulation["precision"]

        self.launch_in_next_time_step = False

        self.proc_count = 0

        self.is_dropped_out = False # Future purposes

        # 3) Determine token length bounds
        self.max_sequence_length = (
            config_simulation["system_properties"]["max_sequence_length"]
        )

        if (
            (max_token_length is not None)
            and (min_token_length is not None)
            and (min_token_length < max_token_length)
        ):
            self.max_token_length = max_token_length
            self.min_token_length = min_token_length
        else:
            # Fallback to config defaults
            self.max_token_length = config_client_properties["token_length_range"][1]
            self.min_token_length = config_client_properties["token_length_range"][0]

        # 4) Random seed control
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.swarms = swarms

        # 5) Misc. state variables
        self.failed_routing_count = 0
        self.relaunches = 0
        self.waiting_jobs = 0
        self.routing_trials = 0
        self.jobs_completed_2 = 0
        self.jobs_completed_1 = 0
        self.client_node_label = f"client_{self.id}"
        self.sink_node_label = "SINK_in"    # or whatever node label is your final sink
        self.outgoing_job_iterations = []
        self.job_metadata = {}
        self.job_time_stats = {}
        self.job_waiting_dict = {}
        self.round_robin_dict = {}
        self.incoming_job_iterations = []
        # A global iteration counter to keep iteration IDs unique
        self.global_iteration_counter = 0  # we'll use this in _get_next_iteration_id()

        # Possibly add edges from client to servers
        # (if that is how your scenario is structured)

        self.current_time = 0.1
        self.time_quantum = 0.0001

    @classmethod
    def from_existing_client(
        cls,
        existing_client,
        client_id=None,
        routing_policy=None
    ):
        """
        Alternative constructor to initialize a new Client based on an
        existing Client instance.

        :param existing_client: An existing Client instance to copy
                                parameters from.
        :param client_id:       Unique identifier for the new client
                                (optional).
        :param routing_policy:  New routing policy override (optional).
        :return:                A new Client instance.
        """
        return cls(
            client_id=client_id if client_id is not None else existing_client.id,
            max_token_length=existing_client.max_token_length,
            min_token_length=existing_client.min_token_length,
            seed=None,    # Optionally, you can choose to copy the seed or not
            job_launch_probability=existing_client.job_launch_probability,
            external_job_launch=existing_client.external_job_launch,
            routing_policy=(
                routing_policy
                if routing_policy is not None
                else existing_client.routing_policy
            ),
            config_filename='config_simulation.json' # Assuming same config file is used
        )

    def add_swarms(self, swarms):
        """
        Adds swarms to the client.
        """
        self.swarms = swarms

    def add_arrival_queue(self, queue):
        """
        Add a list of queues to the client.
        Method implemented in ThreadedClient for multithreading.

        :param queue: An arrival queue from a server of the last swarm.
        """
        pass

    def add_topology(self, topology):
        """
        Add a network topology to the client.

        :param topology: A NetworkX graph representing the network
                         topology, which includes the client as the
                         source node and the sink node
                         (simultaneously).
        """
        # Assign the topology to self.topology

        # 6) Ensure the client node is in the topology
        if self.client_node_label not in topology.nodes:
            raise ValueError(
                f"Client node {self.client_node_label} is not in the topology."
            )
        self.topology = topology

    def launch_job_stop(self):
        """
        Stop the client from launching new jobs in the future
        (by probability).
        """
        self.job_launch_probability = 0.0

    def process_time_step(
            self,
            current_time,
            time_quantum,
            default_token_buffer_alloc=512,
            default_KV_cache_alloc=512
    ):
        """
        At each discrete simulation time step, the client:
          1) Potentially launches a new job (unless external_job_launch
          is True).
          2) Handles re-occurring jobs from the sink (by creating new
          JobIterations).
          3) Places newly created iterations into
          'outgoing_job_iterations'.

        :param current_time:               The current simulation time
                                           (or discrete time step).
        :param time_quantum:               (Not used here, but included
                                           if needed).
        :param default_token_buffer_alloc: Default token buffer
                                           allocation if not otherwise
                                           specified.
        :param default_KV_cache_alloc:     Default KV cache allocation
                                           if not otherwise specified.
        """
        self.proc_count += 1
        if self.proc_count > 1000:
            print(
                f"Client {self.client_id}: Processing time step at time {current_time};"
                f" waiting jobs: {self.waiting_jobs}"
            )
            self.proc_count = 0
        self.current_time = current_time
        self.time_quantum = time_quantum
        # 1) Possibly launch a new job
        if (
            not self.external_job_launch
            and self.should_launch_new_job(current_time)
            and not self.launch_in_next_time_step
        ):
            # print(f"Client {self.client_id}:
            # Launching a new job at time {current_time}")
            self.start_new_job(
                current_time
            )

        get_longest_waiting_job = self.get_longest_waiting_job()
        if get_longest_waiting_job is not None:
            new_iter = self.start_new_job(
                current_time,
                new_job_id=get_longest_waiting_job,
                prompt_length=self.job_waiting_dict[get_longest_waiting_job]["prompt_length"],
                decoding_length=self.job_waiting_dict[get_longest_waiting_job]["decoding_length"]
            )
            if new_iter is not None:
                self.launch_in_next_time_step = False

        # 2) push outgoing job_iterations
        self.push_outgoing_jobs()

        # 3) Check the incoming queue for re-occurring jobs (e.g. from the sink).
        #    Typically, you'd remove them from 'incoming_jobs_from_sink',
        #    create a new iteration, and push that iteration out again.
        while self.incoming_job_iterations:
            next_job_iteration = self.process_throughpass_of_job(
                self.incoming_job_iterations.pop(0), current_time
            )    # remove one job
            # create a new iteration
            # push it to the outgoing queue
            if next_job_iteration is not None:
                self.outgoing_job_iterations.append(next_job_iteration)

    def process_throughpass_of_job(self, job_iteration, current_time):
        """
        Process a job iteration that has returned to the client.
        Update metadata, possibly update the job's status,
        and create a new iteration if the job is not yet completed.
        Finally, it synchronizes the iteration type with the job status.

        :param job_iteration: The incoming JobIteration that has just
                              reached the client.
        :param current_time:  The current simulation time.
        :return:
            A new JobIteration (if job is still ongoing),
            or None if the job has completed.
        """
        job = job_iteration.job
        job_id = job.job_id

        if job_id not in self.job_metadata:
            raise ValueError(
                f"Job ID {job_id} not found in client metadata. Check job completion."
            )

        if (
            job.status == "completed"
            and self.job_metadata[job_id]["end_time"] is not None
        ):
            self.jobs_completed_2 += 1
            self.job_metadata[job_id]["terminated"] = True
            job.initialization_time = (
                self.job_metadata[job_id]["iteration_end_times"][0]
                - self.job_metadata[job_id]["iteration_start_times"][0]
            )
            job.prompt_time = (
                self.job_metadata[job_id]["iteration_end_times"][1]
                - self.job_metadata[job_id]["iteration_start_times"][1]
            )
            job.decoding_time = (
                self.job_metadata[job_id]["iteration_end_times"][-2]
                - self.job_metadata[job_id]["iteration_start_times"][2]
            )
            job.termination_time = (
                self.job_metadata[job_id]["iteration_end_times"][-1]
                - self.job_metadata[job_id]["iteration_start_times"][-1]
            )
            self.log_job_service_time_distribution(job)
            self.job_metadata[job_id]["service_time_distribution"] = self.job_time_stats[job_id]
            return None

        self.job_metadata[job_id]["total_tokens"] += job_iteration.token_in_iteration

        if (
            len(self.job_metadata[job_id]["iteration_end_times"])
            >= len(self.job_metadata[job_id]["iteration_start_times"]) + 2
        ):
            print("weird")
        # 1) Mark the 'end' of this iteration in metadata
        self.job_metadata[job_id]["iteration_end_times"].append(current_time)

        # 2) Check if the job transitions from "prompt" to "decoding"
        #    or if it has completely finished ("completed").
        #    This logic assumes you track total tokens processed in
        #    self.job_metadata[job_id]["total_tokens"] and that
        #    job.token_prompt_length / job.token_final_length define the boundary.
        if job.status == "initialization":
            print(
                f"Client {self.client_id}: Job {job_id} "
                f"is transitioning from initialization to prompt."
            )
            self.job_metadata[job_id]["start_time"] = current_time
            job.status = "prompt"

        if (self.job_metadata[job_id]["total_tokens"] >= job.token_prompt_length and
            job.status == "prompt"):
            print(
                f"Client {self.client_id}: Job {job_id} "
                f"is transitioning from prompt to decoding."
            )
            job.status = "decoding"
            job.token_buffer_alloc = 1

        # If we've now processed (prompt + decoding) tokens, it’s
        # completed
        if (
            self.job_metadata[job_id]["total_tokens"]
            >= job.token_prompt_length + job.decoding_token_length
            and job.status != "completed"
        ):
            print(f"Client {self.client_id}: Job {job_id} has completed.")
            job.status = "completed"

        # 3) If the job is completed, do not launch a new iteration
        if job.status == "completed" and self.job_metadata[job_id]["end_time"] is None:
            new_iter_id = self._get_next_iteration_id()
            self.finalize_job(job_id, current_time)
            self.jobs_completed_1 += 1
            return JobIteration(job=job, iteration_id=new_iter_id, token_in_iteration=0)

        # 4) Otherwise, create a new iteration to continue the job
        new_iter_id = self._get_next_iteration_id()
        if job.status == "prompt" and self.prompt_mode == "all_together":
            # Allocate buffer tokens for the next iteration
            new_iter = JobIteration(
                job=job,
                iteration_id=new_iter_id,
                token_in_iteration=job.token_prompt_length
            )
        elif (
            (job.status == "prompt" and self.prompt_mode == "individual") or job.status == "decoding"
        ):
            new_iter = JobIteration(
                job=job, iteration_id=new_iter_id, token_in_iteration=1
            )
        elif job.status == "completed":
            new_iter = JobIteration(
                job=job, iteration_id=new_iter_id, token_in_iteration=0
            )
        else:
            new_iter = None

        # Record the 'start' time of this new iteration in metadata
        self.job_metadata[job_id]["iteration_start_times"].append(current_time)

        new_iter.synchron_iter_typ_with_job_status()
        return new_iter

    def finalize_job(self, job_id, current_time):
        """
        Finalize a job that has completed. Updates and prints metadata
        accordingly.

        :param job_id: The ID of the job to finalize.
        :param current_time: The current simulation time.
        """
        if self.job_metadata[job_id]["end_time"] is None:
            self.job_metadata[job_id]["end_time"] = current_time
        print("========================END=OF=JOB===================================")
        print(
            f"Client {self.client_id}: Job {job_id} completed at time {current_time} "
            f"with prompt tokens {self.job_metadata[job_id]['prompt_tokens']} "
            f"and total tokens {self.job_metadata[job_id]['total_tokens']}"
        )
        print(f"Route: {self.job_metadata[job_id]['route']}")
        print(f"Iteration start times: {self.job_metadata[job_id]['iteration_start_times']}")
        print(f"Iteration end times: {self.job_metadata[job_id]['iteration_end_times']}")
        print(f"Total time: {current_time - self.job_metadata[job_id]['start_time']}")
        print(
            f"total time for calc: "
            f"{self.job_metadata[job_id]['end_time'] - self.job_metadata[job_id]['start_time']}"
        )
        print("=====================================================================")

    def start_new_job(
            self,
            current_time,
            new_job_id=None,
            prompt_length=None,
            decoding_length=None
    ):
        """
        Creates a brand new Job and places the first JobIteration in
        self.outgoing_job_iterations.
        Returns the newly created JobIteration (so you can also place
        it into an external queue).
        :param current_time:    The time at which the job is being
                                launched.
        :param new_job_id:      Optional job ID. If None, a unique ID
                                will be generated.
        :param prompt_length:   Optional prompt length for the job. This
                                accounts for older jobs that haven't
                                successfully be launched.
        :param decoding_length: Optional decoding length for the job.
                                Also accounts for older jobs that
                                haven't successfully been launched.

        :return: First JobIteration of the newly created job.
        """
        if new_job_id is None:
            new_job_id = f"job_{self.id}_{int(current_time)}_{random.randint(1,9999)}"
            while new_job_id in self.job_metadata or new_job_id in self.job_waiting_dict:
                new_job_id = f"job_{self.id}_{int(current_time)}_{random.randint(1,9999)}"

        new_job = self.launch_job(
            job_id=new_job_id,
            prompt_length=prompt_length,
            decoding_length=decoding_length
        )
        if new_job.route is None:
            if new_job_id not in self.job_waiting_dict:
                self.job_waiting_dict[new_job_id] = {
                "start_to_wait_time": current_time,
                "end_to_wait_time": None,
                "prompt_length": new_job.token_prompt_length,
                "decoding_length": new_job.decoding_token_length,
                }
                self.waiting_jobs += 1
            del new_job
            return None

        first_iter_id = self._get_next_iteration_id()
        first_iter = JobIteration(job=new_job, iteration_id=first_iter_id)
        self.outgoing_job_iterations.append(first_iter)

        if new_job_id in self.job_waiting_dict:
            self.job_waiting_dict[new_job_id]["end_to_wait_time"] = current_time
            self.waiting_jobs -= 1

        # Initialize metadata for the new job
        self.job_metadata[new_job_id] = {
            "waiting_time": (
                self.job_waiting_dict[new_job_id]["end_to_wait_time"]
                - self.job_waiting_dict[new_job_id]["start_to_wait_time"]
            )
            if new_job_id in self.job_waiting_dict else 0,
            "start_time": current_time,
            "end_time": None,
            "prompt_tokens": new_job.token_prompt_length,
            "decoding_tokens": new_job.decoding_token_length,
            "total_tokens": 0,
            "iteration_start_times": [current_time],
            "iteration_end_times": [],
            "route": new_job.route["path"],
            "terminated": False,
            "service_time_distribution": None
        }
        if new_job_id in self.job_waiting_dict:
            del self.job_waiting_dict[new_job_id]
        
        new_job.waiting_time = self.job_metadata[new_job_id]["waiting_time"]
        return first_iter

    def get_longest_waiting_job(self):
        """
        Find the job that has been waiting the longest (if any).

        :return: The job_id of the longest waiting job.
        """
        open_jobs = {
            job_id: job_data["start_to_wait_time"]
            for job_id, job_data in self.job_waiting_dict.items()
            if job_data["end_to_wait_time"] is None    # Only consider open jobs
        }

        if not open_jobs:
            return None  # No open jobs

        # Find job with the lowest "start_to_wait_time" (waiting the longest)
        longest_waiting_job = min(open_jobs, key=open_jobs.get)
        return longest_waiting_job

    def should_launch_new_job(self, current_time):
        """
        Decide whether to launch a new job at this time step.
        Simple example: random with fixed probability.
        :param current_time: The current simulation time.
        :return: True if a new job should be launched, False otherwise.
        """
        return (random.random() < self.job_launch_probability)

    def launch_job(self, job_id, prompt_length=None, decoding_length=None):
        """
        Create a new random job, compute a route based on the routing
        policy, and return a Job object with routing_info set.

        :param job_id: A unique identifier for the new job.
        :return:       The newly created Job object with routing info.
        """
        # 1) Random prompt/decoding lengths
        if prompt_length is None or decoding_length is None:
            prompt_len, decoding_len = self._create_random_job_lengths()
        else:
            prompt_len = prompt_length
            decoding_len = decoding_length

        # 2) Create the Job
        new_job = Job(
            job_id=job_id,
            client_id=self.id,
            token_prompt_length=prompt_len,
            token_decoding_lengeth=decoding_len,
            token_buffer_alloc=prompt_len,
            KV_cache_alloc=prompt_len + decoding_len,
            start_time=self.current_time
        )

        self.routing_trials += 1
        # 3) Solve for route + cost
        if self.routing_policy == "default":
            # Very naive random path: pick any node or just store a
            # single-step.
            # (You probably want a real random path that leads to sink,
            # for real usage.)
            path, path_obj, cost = self.route_job(new_job)
        elif self.routing_policy == "round_robin_EMA_latency":
            path, path_obj, cost = self._route_job_via_interleaved_round_robin_EMA_latency(new_job)
        else:
            # Default fallback or error
            path = [self.client_node_label, self.sink_node_label]
            cost = float('inf')

        if cost == float('inf'):
            # print(f"Client {self.client_id}: Job {job_id} has been
            # dropped out.")
            self.launch_in_next_time_step = True
            self.failed_routing_count += 1
        # 4) Attach route info
        else:
            new_job.add_route({
                "path": path,
                "path_objects": path_obj,
                "cost": cost,
                "current_server_index": 0    # index of which server to visit next
            })
        return new_job

    def _create_random_job_lengths(self):
        """
        Randomly create (prompt_length, decoding_length) within configured bounds.

        :return: A tuple (prompt_length, decoding_length) for the new job.
        """
        # Example: force total tokens <= self.max_token_length
        prompt_len = random.randint(
            self.min_token_length, max(self.min_token_length, self.max_token_length // 2)
        )
        decoding_len = random.randint(1, max(0, self.max_token_length - prompt_len))
        return (prompt_len, decoding_len)
    
    def route_job(self, job):
        """
        The default routing algorithm, which generates a path by
        randomly selecting a server from each swarm (as long as
        it obeys memory constraints). Can be replaced by other
        routing policies.
        """
        path = [self.client_node_label]
        job_memory_usage = (
            (job.token_buffer_alloc + 2 * job.KV_cache_alloc)
            * self.d_model
            * (self.precision // 8)
        )
        for swarm in self.swarms:
            if swarm.swarm_id == 0:
                continue  # Skip the first swarm (client-side, no servers)
            available_servers = [
                server.server_id for server in swarm.servers
                if server.all_memory_used + job_memory_usage < server.cache_memory_capacity
            ]
            if not available_servers:
                fallback_path = [self.client_node_label, self.sink_node_label]
                full_route, path_obj = self.find_full_route(fallback_path)
                return full_route, path_obj, float('inf')
            selected_server_id = random.choice(available_servers)
            path.append(f"server_{selected_server_id}_in")
            path.append(f"server_{selected_server_id}_out")
        path, path_obj = self.find_full_route(path)
        return path, path_obj, 0
    
    def _route_job_via_interleaved_round_robin_EMA_latency(self, job):
        """
        Interleaved round-robin routing based on each server's expected
        throughput.
        1) Checks for active servers in each swarm and selects the one
           with the lowest queue latency EMA, as long as that EMA is not
           higher than 6 * (1 / throughput) * num_blocks.
        2) Constructs a path from the client to the sink through the
           selected servers and updates the cost.

        :returns: (full route, path objects, cost)
        """
        # --------------------------------------------------------
        # 1) Select servers based on the lowest EMA value in each swarm
        # --------------------------------------------------------
        selected_servers = []

        for swarm in self.swarms:
            # Skip the first swarm (swarm_0)
            if swarm.swarm_id == 0:
                continue

            # Filter out dropped out servers
            active_servers = [server for server in swarm.servers if not server.is_dropped_out]

            # Find the server with the lowest EMA value in the swarm
            if not active_servers:
                print(f"No active servers available in swarm {swarm.swarm_id}.")
                fallback_path = [self.client_node_label, self.sink_node_label]
                full_route, path_objects = self.find_full_route(fallback_path)
                return full_route, path_objects, float('inf')
            min_ema_server = min(active_servers, key=lambda server: server.EMA)

            job_memory_usage = (
                (job.token_buffer_alloc + 2 * job.KV_cache_alloc)
                * self.d_model
                * (self.precision // 8)
            )

            # Check if the min EMA is not higher than
            # 2 * (1 / server.calculate_actual_latency())
            if any(
                server.actual_throughput > 0
                and server.all_memory_allocated + job_memory_usage < server.cache_memory_capacity
                for server in active_servers
            ):
                selected_servers.append(min_ema_server.server_id)
            else:
                print(
                    f"Server {min_ema_server.server_id} has an EMA value too high to be selected."
                )
                fallback_path = [self.client_node_label, self.sink_node_label]
                full_route, path_objects = self.find_full_route(fallback_path)
                return full_route, path_objects, float('inf')

        # --------------------------------------------------------
        # 2) Construct a path: client -> [servers_in/out] -> sink
        # --------------------------------------------------------
        if not selected_servers:
            # If no servers were selected, fallback path with infinite
            # cost
            fallback_path = [self.client_node_label, self.sink_node_label]
            return self.find_full_route(fallback_path), float('inf')

        path = [self.client_node_label]
        for srv_id in selected_servers:
            path.append(f"server_{srv_id}_in")
            path.append(f"server_{srv_id}_out")
        path.append(self.sink_node_label)

        # --------------------------------------------------------
        # 3) Calculate cost as the sum of EMA values in the path
        # --------------------------------------------------------
        total_cost = 0

        # Expand path into actual route edges if needed
        full_route, path_objects = self.find_full_route(path)
        for path_object in path_objects.values():
            if path_object["type"] == "server":
                server = path_object["obj"]
                total_cost += server.EMA

        for path_object in path_objects.values():
            if path_object["type"] == "server":
                server = path_object["obj"]
                if server.all_memory_used > server.cache_memory_capacity:
                    total_cost = float('inf')
                    break

        assert full_route is not None, "Full route should not be None"
        assert path_objects is not None, "Path objects should not be None"
        assert total_cost is not None, "Total cost should not be None"

        return full_route, path_objects, total_cost

    def find_full_route(self, intermediate_nodes):
        """
        Given a list of intermediate nodes, find a full route from the
        client node to the sink node.

        :param intermediate_nodes: List of intermediate node labels to
        include in the route.
        :return: The tuple (full_route, path_objects)
        """
        full_route = [self.client_node_label]
        current_node = self.client_node_label

        for next_node in intermediate_nodes:
            if not nx.has_path(self.topology, current_node, next_node):
                raise ValueError(f"No path found from {current_node} to {next_node}")
            path_segment = nx.shortest_path(self.topology, current_node, next_node)
            full_route.extend(path_segment[1:])    # Skip the first node to avoid duplication
            current_node = next_node

        if not nx.has_path(self.topology, current_node, self.sink_node_label):
            raise ValueError(f"No path found from {current_node} to {self.sink_node_label}")
        path_segment = nx.shortest_path(self.topology, current_node, self.sink_node_label)
        full_route.extend(path_segment[1:])    # Skip the first node to avoid duplication

        path_objects = self.path_translate_to_objects(full_route)
        return full_route, path_objects

    def _extract_path_from_flow(self, flow_dict, source, sink):
        """
        From a flow_dict, extract a single path from `source` to `sink`
        where flow = 1. If multiple paths might carry flow, this only
        extracts one path that sees >0 flow.

        :param flow_dict: The flow dictionary output from min_cost_flow.
        :param source:    The source node label.
        :param sink:      The sink node label.
        :return:          Path labels [source, ... , sink]
        """
        visited = set()
        stack = [(source, [source])]  # (current_node, path_so_far)

        while stack:
            node, path_so_far = stack.pop()
            if node == sink:
                return path_so_far
            for neighbor, f_val in flow_dict[node].items():
            # If that edge carried flow and we haven't visited neighbor
            # yet, follow it
                if f_val > 0 and neighbor not in visited:
                    visited.add(neighbor)
                    stack.append((neighbor, path_so_far + [neighbor]))
        # If no path found, fallback
        return [source, sink]

    def extract_path_with_objects(self, flow_dict, source, sink):
        """
        From a flow_dict, extract a single path from `source` to `sink`
        where flow = 1, and also return the objects assigned to the
        graph edges on this path.

        :param flow_dict: The flow dictionary output from min_cost_flow.
        :param source:    The source node label.
        :param sink:      The sink node label.
        :return:          Tuple (path labels, path objects)
        """
        path = self._extract_path_from_flow(flow_dict, source, sink)
        path_objects = self.path_translate_to_objects(path)
        return path, path_objects

    def path_translate_to_objects(self, path):
        """
        Given a path (list of node labels), retrieve the 'object' from
        each edge in the path and store it in a dictionary with numeric
        keys.

        :param path: List of node labels representing the path.
        :return:     Dictionary of the form:
            {
                0: {"type": "server" or "comm_link"
                or "other", "id": <ID>, "obj": <the object>},
                1: {...},
                2: {...},
                ...
            }
        """
        route_objects = {}
        edges = list(zip(path, path[1:]))

        for i, (u, v) in enumerate(edges):
            if not self.topology.has_edge(u, v):
                # Edge does not exist in the graph
                route_objects[i] = {
                    "type": "unknown",
                    "id": f"{u}->{v}",
                    "obj": None
                }
                continue

            edge_data = self.topology[u][v]
            obj = edge_data.get("object", None)

            if obj is None:
                # No object assigned
                route_objects[i] = {
                    "type": "unknown",
                    "id": f"{u}->{v}",
                    "obj": None
                }
                continue

            # Distinguish by known attributes or classes
            if hasattr(obj, "server_id"):
                # It's likely a Server
                route_objects[i] = {
                    "type": "server",
                    "id": obj.server_id,
                    "obj": obj
                }
            elif hasattr(obj, "link_id"):
                # It's likely a CommunicationLink
                route_objects[i] = {
                    "type": "comm_link",
                    "id": obj.link_id,
                    "obj": obj
                }
            else:
                # Unknown or other object type
                route_objects[i] = {
                    "type": "other",
                    "id": f"{u}->{v}",
                    "obj": obj
                }

        route_objects[i+1] = {
            "type": "client",
            "id": self.id,
            "obj": self
        }
        return route_objects

    def _get_next_iteration_id(self):
        """
        Simple helper to generate a unique iteration ID by incrementing
        self.global_iteration_counter.
        """
        self.global_iteration_counter += 1
        return self.global_iteration_counter

    def external_launch_job(
            self,
            job_id,
            default_token_buffer_alloc=512,
            default_KV_cache_alloc=512
    ):
        """
        If jobs can be launched externally, create a new job and return
        it (so the external code can handle the next steps).

        :param job_id: Unique identifier for the new job.
        :return:       The newly created Job object with routing info.
        """
        new_job = self.launch_job(
            job_id=job_id
        )
        return new_job

    def add_jobIteration_to_queue(self, job_iteration, current_time=None):
        """
        Example method to push a job iteration to the incoming queue.

        :param job_iteration: The JobIteration object to be added to
                              the queue.
        :param current_time:  Unused; accepted for interface consistency
                              with Server.add_jobIteration_to_queue.
        """
        self.incoming_job_iterations.append(job_iteration)
        job = job_iteration.job
        time = current_time if current_time is not None else self.current_time
        job.commlink_time += (time - job.location_timestamp)
        job.location_timestamp = time

    def start_job(self, job_iteration):
        """
        Redirect this call to add_jobIteration_to_queue, so that any
        external call to start_job() behaves the same.
        """
        self.add_jobIteration_to_queue(job_iteration)

    def push_outgoing_jobs(self):
        """
        Push jobs from outgoing queues to the next server or communication link.
        Only push if the next server and communication link are available (not dropped out).
        """
        intermediate_job_iterations_failed_pushes = []
        while self.outgoing_job_iterations:
            job_iteration = self.outgoing_job_iterations.pop(0)
            job_id = job_iteration.job.job_id
            try:
                # Assume job contains routing info
                next_server = job_iteration.job.route["path_objects"][1]["obj"]
                # Assume job contains comm link info
                comm_link = job_iteration.job.route["path_objects"][0]["obj"]
            except AttributeError as e:
                raise SystemExit(f"Error processing job {job_id}: {e}")

            # assert isinstance(next_server, Server) or next_server is None,
            # f"Expected Server object, got {type(next_server)}"
            # assert isinstance(comm_link, CL) or comm_link is None,
            # f"Expected CL object, got {type(comm_link)}"
            # assert next_server.is_dropped_out is False,
            # f"Server {next_server.server_id} is dropped out"
            # assert comm_link.link_state == "UP",
            # f"Comm link {comm_link.link_id} is down"

            # Check if next server and comm link are available
            if (
                next_server and next_server.is_dropped_out is False
                and comm_link and comm_link.link_state == "UP"
            ):
                comm_link.add_job_iteration(job_iteration, self.current_time)    # Forward the job
            else:
            # If not available, requeue the job
                intermediate_job_iterations_failed_pushes.append(job_iteration)

        self.outgoing_job_iterations.extend(intermediate_job_iterations_failed_pushes)
    
    def log_job_service_time_distribution(self, job):
        """
        Logs the service time distribution for a completed job into

        :param: job: The Job for which to log the service time distribution.
        """
        self.job_time_stats[job.job_id] = {
            "waiting_time": job.waiting_time,
            "initialization_time": job.initialization_time,
            "prompt_time": job.prompt_time,
            "decoding_time": job.decoding_time,
            "termination_time": job.termination_time,
            "client_time": job.client_time,
            "server_time": job.server_time,
            "commlink_time": job.commlink_time,
            "incoming_queue_time": max(job.incoming_queue_time, 0),
            "processing_time": max(job.processing_time, 0),
            "outgoing_queue_time": max(job.outgoing_queue_time, 0),
            "server_failure_time": max(job.server_failure_time, 0),
            "commlink_failure_time": max(job.commlink_failure_time, 0),
            "total_transmission_time": max(job.total_transmission_time, 0),
            "total_propagation_time": max(job.total_propagation_time, 0)
        }


class Job:
    """
    Simple job class used to represent a job and its properties. In
    this setup, a job is to be seen as an LLM inference request within
    a swarm split-learning network.
    """
    def __init__(
            self,
            job_id,
            client_id,
            start_time,
            token_prompt_length,
            token_decoding_lengeth,
            token_buffer_alloc,
            KV_cache_alloc,
            route=None,
            status="initialization"
    ):
        """
        Initialize a job with the given properties.
        :param job_id:              Unique identifier for the job.
        :param client_id:           ID of the client launching the job.
        :param token_prompt_length: Length of the token prompt for the
                                    job.
        :param token_buffer_alloc:  Buffer allocation for the job.
        :param KV_cache_alloc:      KV cache allocation for the job.
        """
        self.job_id = job_id
        self.client_id = client_id
        self.token_prompt_length = token_prompt_length
        self.decoding_token_length = token_decoding_lengeth   # Completion - prompt

        self.route = route    #[{object1_id: object1},{object2_id: object2}]

        # Counters and status
        self.all_tokens_sum = 0
        self.status = status  # Initial status

        # Resource usage or allocations
        self.token_buffer_alloc = token_buffer_alloc
        self.KV_cache_alloc = KV_cache_alloc

        self.random_test = "random"

        self.current_index = 0

        # Job metrics for service time distribution:

        self.location_timestamp = start_time
        self.event_timestamp = start_time
        self.client_time = 0
        self.server_time = 0
        self.commlink_time = 0

        self.waiting_time = 0
        self.initialization_time = 0
        self.prompt_time = 0
        self.decoding_time = 0
        self.termination_time = 0

        self.total_transmission_time = 0
        self.total_propagation_time = 0
        self.commlink_failure_time = 0
        self.commlink_residual_time = 0

        self.incoming_queue_time = 0
        self.outgoing_queue_time = 0
        self.processing_time = 0
        self.server_failure_time = 0
        self.server_residual_time = 0

    def change_status(self, new_status):
        """
        Change the status of the job.

        :param new_status: New status to assign to the job.
        """
        self.status = new_status

    def add_route(self, routing_info):
        """
        Attach a route to the job.

        :param route: The route to attach to the job.
            new_job.add_route({
            "path": path,
            "path_objects": path_obj,
            "cost": cost,
            # index of which server to visit next
            "current_server_index": 0
        })
        path_obj = {
                    "type": "server",
                    "id": obj.server_id,
                    "obj": obj
                }
        """
        self.route = routing_info

    def change_random_test(self, new_random_test):
        """
        Change the random test attribute of the job.

        :param new_random_test: New value to assign to random_test.
        """
        self.random_test = new_random_test

    def get_next_commLink(self, current_server_id):
        """
        Get the next communication link in the route.

        :param current_server_id: The server ID that is currently
                                  processing the job.
        :return:                  The next communication link in the
                                  route.
        """
        if self.route["path_objects"][self.current_index]["id"] == current_server_id:
            return self.route["path_objects"][self.current_index+1]["obj"]
        else:
            raise ValueError(
                f"Current server ID {current_server_id} does not match the "
                f"expected server ID in the route."
            )

    def get_next_server(self, current_server_id):
        """
        Get the next server in the route for the job.
        :param current_server_id: The server ID that is currently
                                  processing the job.
        :return:                  The next server ID in the route,
                                  or None if the current server is the
                                  last one.
        """

        if self.route["path_objects"][self.current_index]["id"] == current_server_id:
            return self.route["path_objects"][self.current_index+2]["obj"]
        else:
            raise ValueError(
                f"Current server ID {current_server_id} "
                f"does not match the expected server ID in the route."
            )

    def __repr__(self):
        """
        String representation of the job for debugging and logging.
        """
        return (
            f"Job("
            f"id={self.job_id}, "
            f"client_id={self.client_id}, "
            f"token_prompt_length={self.token_prompt_length}, "
            f"status={self.status}, "
            f"token_buffer_alloc={self.token_buffer_alloc}, "
            f"KV_cache_alloc={self.KV_cache_alloc})"
            f"random_test={self.random_test}"
        )
    

class JobIteration:
    """
    Represents a single iteration that operates on a shared Job object.
    Multiple JobIteration instances can reference the same Job.
    """
    def __init__(self, job, iteration_id, token_in_iteration=0):
        """
        :param job: Reference to the shared Job object.
        :param iteration_id: Unique identifier for this iteration.
        """
        self.job = job
        self.iteration_id = iteration_id

        # Track iteration-specific usage
        self.token_in_iteration = token_in_iteration
        self.iter_type = "initialization"
        self.synchron_iter_typ_with_job_status()
        self.job.all_tokens_sum += token_in_iteration
        self.current_route_index = 0
        self.reset_index()
        

    def synchron_iter_typ_with_job_status(self):
        """
        Synchronize the iteration type with the job status.
        """
        self.iter_type = self.job.status

    def reset_index(self):
        """
        Reset the current route index to 0.
        """
        self.current_route_index = 0
        self.job.current_index = 0

    def change_jobs_random_test(self, new_random_test):
        """
        Change the random_test attribute of the job referenced by this
        iteration.

        :param new_random_test: New value to assign to the job's
                                random_test attribute.
        """
        self.job.change_random_test(new_random_test)

    def check_route_index(self, server_id):
        """
        Check the current route index for the given server ID.

        :param server_id: The server ID to check.
        :return: True if the server ID matches the current route index,
                 False otherwise.
        """
        success = False
        for index, server_dict in self.job.route["path_objects"].items():
            if server_dict["type"] == "comm_link":
                continue
            if server_dict["id"] == server_id:
                self.current_route_index = index
                self.job.current_index = index
                success = True
                break

        if not success:
            raise ValueError(f"Server ID {server_id} not found in the route.")

    def __repr__(self):
        """
        String representation of the job iteration for debugging and
        logging.
        """
        return (
            f"JobIteration("
            f"iteration_id={self.iteration_id}, "
            f"job_id={self.job.job_id}, "
            f"current_job_status={self.job.status} "
          # f"token_buffer_use={self.token_buffer_use}, " #Job property -  revision
          # f"KV_cache_growth={self.KV_cache_growth})" #Job property - revision
        )
