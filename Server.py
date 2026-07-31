import json
import math
import os
import random

import numpy as np

from Token import Token


class Server:
    """
    Server class designed to operate at every simulation time quantum.
    - Supports adaptive weighting for incoming job queues.
    - Maintains per-job incoming and outgoing queues.
    - Processes jobs with memory management (KV cache, token buffer,
      model parameters).
    - Tracks time-based metadata for jobs (arrival, processing start,
      and completion times).
    - Supports throughput updates based on Gaussian distribution and
      dropout logic.
    - Pushes completed jobs to the next server or communication link
      when available.
    - Synchronizes with global simulation time.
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
            config_filename='config_simulation.json'
    ):
        """
        Initialize the server.
        (Parameter documentation omitted for brevity.)
        """
        self.server_id = server_id
        self.config_filename = config_filename
        config_path = os.path.join(os.path.dirname(__file__), config_filename)
        with open(config_path, 'r') as config_file:
            config_simulation = json.load(config_file)
        server_properties = config_simulation["server_properties"]
        self.precision = config_simulation["precision"]
        self.d_model = config_simulation["d_model"]
        self.epsilon = epsilon
        self.memory = Token(precision=self.precision, d_model=self.d_model)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.throughput_dist_std_factor = (
            throughput_dist_std_factor
            if throughput_dist_std_factor is not None
            else 0.1
        )
        self.base_throughput = (
            base_throughput
            if base_throughput is not None
            else random.uniform(*server_properties["throughput_range"])
        )
        self.degrading_factor = (
            degrading_factor
            if degrading_factor is not None
            else random.uniform(*server_properties["degradation_rate"])
        )
        self.selection_strategy = (
            selection_strategy
            if selection_strategy is not None
            else server_properties["selection_strategy"]
        )
        self.cache_memory_capacity = (
            int(memory_capacity)
            if memory_capacity is not None
            # Convert GB to bytes
            else int(random.uniform(*server_properties["memory_range_in_GB"]) * 1024**3)
        )

        # Initialize decoder blocks.
        # (Assuming each decoder block has an attribute "block_id" and
        # a method get_model_memory_usage().)
        self.decoder_blocks = {}
        self.num_blocks = 0
        self.lowest_decoder_block_id = None

        # Memory tracking initialization.
        self.kv_mem_used = 0
        self.token_buffer_used = 0
        self.model_param_mem_used = 0
        self.kv_mem_allocated = 0
        self.token_buffer_allocated = 0
        self.model_param_mem_allocated = 0
        self.all_memory_used = 0
        self.all_memory_allocated = 0

        # ---------------------------
        # Dropout / Outage Model Setup
        # ---------------------------
        # Instead of using dropout_prob and dropout_length_dist_params,
        # we use a continuous-time Markov chain with exponential
        # holding times.

        # Sample a mean uptime from the configuration range
        # "down_server_time_range_min".
        # (Interpretation: while the server is UP, it remains UP for an
        # average of T_up seconds.)
        downtime = random.uniform(*server_properties["down_server_time_range_min"]) * 60
        self.recovery_rate = recovery_rate if recovery_rate is not None else 1.0 / downtime    # Rate at which the server fails (goes DOWN).

        # Similarly, sample a mean downtime from
        # "up_server_time_range_min".
        # (Interpretation: while the server is DOWN, it remains DOWN for
        # an average of T_down seconds.)
        uptime = random.uniform(*server_properties["up_server_time_range_min"]) * 60
        self.failure_rate = failure_rate if failure_rate is not None else 1.0 / uptime    # Rate at which the server recovers (goes UP).

        # Initialize the state: assume the server starts in the UP
        # state.
        self.is_dropped_out = False
        # Set a very small initial GLOBAL_TIME (or you can set it to 0).
        self.GLOBAL_TIME = 0.001
        self.GLOBAL_TIME_QUANTUM = 0.001
        self.previous_time = self.GLOBAL_TIME

        # Sample the next failure time using an exponential
        # distribution.
        self.next_failure_time = self.GLOBAL_TIME + np.random.exponential(1.0 / self.recovery_rate)
        self.next_recovery_time = None  # Will be set when the server goes DOWN.

        # ---------------------------
        # Job Queues and other initialization.
        # ---------------------------
        self.incoming_queues = {}    # {job_id[job_obj]:job_obj,  weight)}
        self.outgoing_queues = {}    # {job_id: [job_iteration_obj]}
        self.job_metadata = {}       # Metadata for each job (time tracking, weights, etc.)
        self.current_open_jobs = []
        self.memory_breakdown_tracking = {}

        if decoder_blocks:
            self.assign_list_of_decoder_blocks(decoder_blocks)

        self.actual_throughput = self.sample_actual_throughput()
        self.gamma = gamma if gamma is not None else 0.1
        self.EMA = 0

    @classmethod
    def from_existing_server(cls, existing_server, config_filename=None):
        """
        Alternative constructor to initialize a server based on an
        existing server instance, with an option to change the
        configuration file.
        Creates a clean copy with intrinsic properties copied, but runtime
        state (queues, memory usage, job metadata, clock state) reset to initial.
        """
        new_server = cls(
            server_id=existing_server.server_id,
            epsilon=existing_server.epsilon,
            memory_capacity=existing_server.cache_memory_capacity,
            throughput_dist_std_factor=existing_server.throughput_dist_std_factor,
            base_throughput=existing_server.base_throughput,
            degrading_factor=existing_server.degrading_factor,
            decoder_blocks=[block.copy() for block in existing_server.decoder_blocks.values()],
            selection_strategy=existing_server.selection_strategy,
            config_filename=(
                config_filename if config_filename else 'config_simulation.json'
            )
        )
        # Copy failure/recovery model parameters (these are intrinsic)
        new_server.recovery_rate = existing_server.recovery_rate
        new_server.failure_rate = existing_server.failure_rate
        new_server.gamma = existing_server.gamma
        # Clock and runtime state are left at their __init__ defaults (clock reset, clean state)
        # Do NOT copy: is_dropped_out, GLOBAL_TIME, next_failure_time, next_recovery_time,
        # incoming_queues, outgoing_queues, job_metadata, current_open_jobs,
        # memory usage counters (kv_mem_used, etc.) - these are all runtime/transient
        return new_server

    def add_arrival_queue(self, queue):
        """
        Add a list of queues to the server. Implemented in
        ThreadedServer.

        :param queue: The queue to be added to the server's list of
        incoming queues.
        """
        pass

    # ------------------------------------------------------------------
    #                            DECODER BLOCKS
    # ------------------------------------------------------------------
    def assign_list_of_decoder_blocks(self, decoder_blocks):
        """
        Assign a list of decoder blocks to the server.

        :param decoder_blocks: A list of DecoderBlock objects to be
                               assigned to the server.
        """
        for decoder_block in decoder_blocks:
            self.assign_decoder_block(decoder_block)

    def assign_decoder_block(self, decoder_block, allocation=True):
        """
        Assign a decoder block to the server.
        The memory usage for d_model and KV_cache is updated accordingly.

        :param decoder_block: The DecoderBlock object to be assigned.
        :param allocation:    Whether to allocate memory for the decoder
                              block.
        """
        self.decoder_blocks[decoder_block.block_id] = decoder_block
        self.num_blocks = len(self.decoder_blocks)
        # Example memory usage update. Adjust as needed:
        if allocation:
            # print("Here")
            print(self.allocate_model_memory(decoder_block.get_model_memory_usage()))
        print(self.use_model_memory(decoder_block.get_model_memory_usage()))
        self.lowest_decoder_block_id = (
            min(self.decoder_blocks.keys()) if self.decoder_blocks else None
        )

    def remove_decoder_block(self, decoder_block, release=True):
        """
        Remove a decoder block from the server.
        The memory usage for d_model is updated accordingly.

        :param decoder_block: The DecoderBlock object to be removed.
        :param release:       Whether to release allocated memory for
                              the decoder block.
        """
        del self.decoder_blocks[decoder_block.block_id]
        self.num_blocks = len(self.decoder_blocks)
        # Example memory usage update. Adjust as needed:
        if release:
            self.release_model_memory(decoder_block.get_model_memory_usage())
        self.free_model_memory(decoder_block.get_model_memory_usage())
        self.lowest_decoder_block_id = (
            min(self.decoder_blocks.keys()) if self.decoder_blocks else None
        )

    # ------------------------------------------------------------------
    #                   memory management
    # ------------------------------------------------------------------

    def allocate_model_memory(self, model_block_num_params, precision=None):
        """
        Reserve memory for the job's model parameters. This is intrinsic
        to the server.

        :param model_block_num_params: The number of parameters in the
                                       model block for which to allocate
                                       memory.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :return:                       The amount of memory allocated in
                                       bytes for the model parameters.
        """
        #print("model_block_num_params", model_block_num_params)
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        model_mem_alloc = self.memory.get_model_param_count() * precision_bytes
        self.model_param_mem_allocated += model_mem_alloc
        self.all_memory_allocated += model_mem_alloc
        return model_mem_alloc

    def allocate_kv_memory(self, num_tokens_kv_cache_request, precision=None, job_id=None):
        """
        Reserve memory for the job's KV cache. This is intrinsic to the
        job.

        :param num_tokens_kv_cache_request: The number of tokens for
                                            which to allocate KV cache
                                            memory.
        :param precision:                   Optional override for
                                            precision; if None, it
                                            defaults to the server's
                                            precision.
        :param job_id:                      Job identifier.
        :return:                            The amount of memory
                                            allocated in bytes.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        kv_mem_alloc = self.memory.kv_alloc(num_tokens_kv_cache_request) * precision_bytes * self.d_model
        self.kv_mem_allocated += kv_mem_alloc
        self.all_memory_allocated += kv_mem_alloc
        if job_id:
            self.job_metadata[job_id]["kv_mem_allocated"] += kv_mem_alloc
        return kv_mem_alloc


    def allocate_token_buffer_memory(
            self,
            num_token_buffer_request,
            precision=None,
            job_id=None
    ):
        """
        Reserve memory for the job's token buffer. This is intrinsic to the
        job.

        :param num_token_buffer_request: The number of tokens for which
                                         to allocate token buffer
                                         memory.
        :param precision:                Optional override for
                                         precision; if None, it defaults
                                         to the server's precision.
        :param job_id:                   Job identifier.
        :return:                         The amount of memory allocated
                                         in bytes.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        tok_buf_mem_alloc = self.memory.token_buffer_alloc(num_token_buffer_request) * precision_bytes * self.d_model
        self.token_buffer_allocated += tok_buf_mem_alloc
        self.all_memory_allocated += tok_buf_mem_alloc
        if job_id:
            self.job_metadata[job_id]["token_buffer_allocated"] += tok_buf_mem_alloc
        return tok_buf_mem_alloc

    def use_kv_memory(self, num_tokens_kv_cache_use, precision=None, job_id=None):
        """
        Represents the actual use of memory for the job's KV cache. This
        is intrinsic to the job.

        :param num_tokens_kv_cache_use: The no. of tokens under usage
                                        for KV cache memory.
        :param precision:               Optional override for precision;
                                        if None, it defaults to the
                                        server's precision.
        :param job_id:                  Job identifier for metadata
                                        tracking.
        :return:                        The amount of memory used in
                                        bytes for the KV cache.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        kv_mem = self.memory.kv_use(num_tokens_kv_cache_use) * precision_bytes * self.d_model
        self.kv_mem_used += kv_mem
        self.all_memory_used += kv_mem
        if job_id:
            self.job_metadata[job_id]["kv_mem_used"] += kv_mem
        return kv_mem

    def use_token_buffer_memory(self, num_token_buffer_use, precision=None, job_id=None):
        """
        Represents the actual use of memory for the job's token buffer.
        This is intrinsic to the job.
        :param num_token_buffer_use: The no. of tokens under usage for
                                     token buffer memory.
        :param precision:            Optional override for precision; if
                                     None, it defaults to the server's
                                     precision.
        :param job_id:               Job identifier for metadata
                                     logging.
        :return:                     The amount of memory used in bytes
                                     for the token buffer.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        token_buf_mem = self.memory.token_buffer_use(num_token_buffer_use) * precision_bytes * self.d_model
        self.token_buffer_used += token_buf_mem
        self.all_memory_used += token_buf_mem
        if job_id:
            self.job_metadata[job_id]["token_buffer_used"] += token_buf_mem
        return token_buf_mem

    def use_model_memory(self, model_block_num_params, precision=None):
        """
        Represents the actual use of memory for the job's model
        parameters. This is intrinsic to the server.

        :param model_block_num_params: The number of parameters in the
                                       model block for which to compute
                                       memory usage.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :return:                       The amount of memory used in
                                       bytes for the model parameters.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        model_mem = self.memory.get_model_param_count() * precision_bytes
        self.model_param_mem_used += model_mem
        self.all_memory_used += model_mem
        return model_mem

    def free_kv_memory(self, release_tokens_in_bytes, precision=None, job_id=None):
        """
        Free used memory for the job's KV cache.

        :param release_tokens_in_bytes: The no. of tokens to be released
                                        for KV cache memory.
        :param precision:               Optional override for precision;
                                        if None, it defaults to the
                                        server's precision.
        :param job_id:                  Job identifier for metadata
                                        tracking.
        :return:                        The amount of memory released
                                        in bytes for the KV cache.
        """
        if precision is None:
            precision = self.precision
        kv_mem = release_tokens_in_bytes
        self.kv_mem_used -= kv_mem
        if job_id:
            self.job_metadata[job_id]["kv_mem_used"] -= kv_mem
        self.all_memory_used -= kv_mem
        return kv_mem

    def free_token_buffer_memory(self, release_tokens_in_bytes, precision=None, job_id=None):
        """
        Free used memory for the job's token buffer.

        :param release_tokens_in_bytes: The no. of tokens to be released
                                        for token buffer memory.
        :param precision:               Optional override for precision;
                                        if None, it defaults to the
                                        server's precision.
        :param job_id:                  Job identifier for metadata
                                        tracking.
        :return:                        The amount of memory released
                                        in bytes for the token buffer.
        """
        if precision is None:
            precision = self.precision
        token_buf_mem = release_tokens_in_bytes
        self.token_buffer_used -= token_buf_mem
        if job_id:
            self.job_metadata[job_id]["token_buffer_used"] -= token_buf_mem
        self.all_memory_used -= token_buf_mem
        return token_buf_mem

    def free_model_memory(self, model_block_num_params, precision=None):
        """
        Free used memory for the job's model parameters.

        :param model_block_num_params: The number of parameters in the
                                       model block to be released.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :return:                       The amount of memory released in
                                       bytes from the released model
                                       parameters.
        """
        if precision is None:
            precision = self.precision
        precision_bytes = precision // 8
        model_mem = model_block_num_params * precision_bytes
        self.model_param_mem_used -= model_mem
        self.all_memory_used -= model_mem
        return model_mem

    def release_kv_memory(self, release_tokens_in_byte, precision=None, job_id=None):
        """
        Release allocated memory from the job's KV cache.

        :param release_tokens_in_byte: The no. of tokens (in bytes) to
                                       be released for KV cache memory.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :param job_id:                 Job identifier for metadata tracking.
        :return:                       The amount of memory released in
                                       bytes for the KV cache.

        """
        if precision is None:
            precision = self.precision
        kv_mem = release_tokens_in_byte
        self.kv_mem_allocated -= kv_mem
        if job_id:
            self.job_metadata[job_id]["kv_mem_allocated"] -= kv_mem
        self.all_memory_allocated -= kv_mem
        return kv_mem


    def release_token_buffer_memory(
            self,
            release_tokens_in_byte,
            precision=None,
            job_id=None
    ):
        """
        Release allocated memory for the job's token buffer.

        :param release_tokens_in_byte: The no. of tokens (in bytes) to
                                       be released for the token buffer.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :param job_id:                 Job identifier for metadata tracking.
        :return:                       The amount of memory released in
                                       bytes for the token buffer.
        """
        if precision is None:
            precision = self.precision
        token_buf_mem = release_tokens_in_byte
        self.token_buffer_allocated -= token_buf_mem
        self.all_memory_allocated -= token_buf_mem
        if job_id:
            self.job_metadata[job_id]["token_buffer_allocated"] -= token_buf_mem
        return token_buf_mem

    def release_model_memory(self, model_block_num_params, precision=None):
        """
        Release memory for the job's model parameters.

        :param model_block_num_params: The number of parameters in the
                                       model block to be released.
        :param precision:              Optional override for precision;
                                       if None, it defaults to the
                                       server's precision.
        :return:                       The amount of memory released in
                                       bytes for the model parameters.
        """
        if precision is None:
            precision = self.precision
        model_mem = model_block_num_params * precision // 8
        self.model_param_mem_allocated -= model_mem
        self.all_memory_allocated -= model_mem
        return model_mem

    def memory_use_alloc_sync(self):
        """
        Synchronize memeory usage and allocation by ensuring that the
        allocated memory is not less than the used memory.
        """
        self.kv_mem_allocated = max(
            self.kv_mem_allocated, self.kv_mem_used
        )
        self.token_buffer_allocated = max(
            self.token_buffer_allocated, self.token_buffer_used
        )
        self.model_param_mem_allocated = max(
            self.model_param_mem_allocated, self.model_param_mem_used
        )
        self.all_memory_allocated = max(
            self.all_memory_allocated, self.all_memory_used
        )

    def allocate_job_memory(self, job):
        """
        Allocate memory for the job, which includes KV cache and token
        buffer memory.

        :param job: The job for which to allocate memory.
        :return:    The tuple (kv memory, token buffer memory)
        """
        kv_mem = self.allocate_kv_memory(
            job.KV_cache_alloc,
            job_id=job.job_id
        )
        token_buf_mem = self.allocate_token_buffer_memory(
            job.token_buffer_alloc,
            job_id=job.job_id
        )
        return kv_mem, token_buf_mem

    def change_job_memory_allocation(self, job):
        """
        Change memory allocation for the job's KV cache and token
        buffer.

        :param job: The job for which to change memory allocation.
        :return:    The tuple (kv memory, token buffer memory), which
                    are both newly assigned.
        """
        kv_mem = job.KV_cache_alloc
        token_buf_mem = self.release_token_buffer_memory(
            self.job_metadata[job.job_id]["token_buffer_allocated"],
            job_id=job.job_id
        )
        token_buf_mem = self.allocate_token_buffer_memory(
            job.token_buffer_alloc,
            job_id=job.job_id
        )
        return kv_mem, token_buf_mem

    def free_job_memory(self, job_id):
        """
        Free used memory for the job's KV cache and token buffer.

        :param job_id: The job identifier for which to free memory.
        :return:       The released memory in bytes for both KV cache
                       and token buffer as a tuple.
        """
        kv_mem = self.free_kv_memory(
            self.job_metadata[job_id]["kv_mem_used"],
            job_id=job_id
        )
        token_buf_mem = self.free_token_buffer_memory(
            self.job_metadata[job_id]["token_buffer_used"],
            job_id=job_id
        )
        return kv_mem, token_buf_mem

    def release_job_memory(self, job_id):
        """
        Release allocated memory for the job's KV cache and token
        buffer.

        :param job_id: The job identifier for which to release memory.
        :return:       The released memory in bytes for both KV cache
                       and token buffer as a tuple.
        """
        kv_mem = self.release_kv_memory(
            self.job_metadata[job_id]["kv_mem_allocated"],
            job_id=job_id
        )
        token_buf_mem = self.release_token_buffer_memory(
            self.job_metadata[job_id]["token_buffer_allocated"],
            job_id=job_id
        )
        return kv_mem, token_buf_mem

    # ------------------------------------------------------------------
    #                             Throughput
    # ------------------------------------------------------------------
    def calculate_average_throughput(self, num_blocks=None):
        """
        Calculate average throughput based on assigned decoder blocks.
        avg_throughput =
            base_throughput / (1 + degrading_factor * num_blocks)

        :param num_blocks: Optional number of decoder blocks to consider
                           for throughput calculation. If None, uses the
                           current number of assigned decoder blocks.
        :return:           Average throughput.
        """
        penalty_factor = 1

        if self.num_blocks == 1 or num_blocks == 1:
            return self.base_throughput / penalty_factor
        elif num_blocks is None:
            return (
                (self.base_throughput - (self.degrading_factor * self.num_blocks)) / penalty_factor
            )
        elif num_blocks > 1:
            return (self.base_throughput - (self.degrading_factor * num_blocks)) / penalty_factor

    def sample_actual_throughput(self, overflow=False):
        """
        Sample the actual throughput using a normal distribution
        centered on avg_throughput, clamped to ±50% of avg_throughput.

        :param overflow: Whether the server is currently in an overflow
                         state. If yes, throughput is drastically
                         reduced as a punishment for memory overuse.
        :return:         The sampled actual throughput.
        """
        avg_thr = self.calculate_average_throughput()
        std = avg_thr * self.throughput_dist_std_factor
        thr = np.random.normal(loc=avg_thr, scale=std)
        thr = max(avg_thr / 2, min(avg_thr * 1.5, thr))

        if overflow:
            thr = thr / 10  # if memory is full, reduce throughput; punishement for memory overuse

        thr = self.GLOBAL_TIME_QUANTUM * math.floor(thr / self.GLOBAL_TIME_QUANTUM)
        return thr

    def get_actual_throughput_for_job(self):
        """
        Gets and returns the current actual throughput of the server.
        """
        return self.actual_throughput

    # ------------------------------------------------------------------
    #                 Updated Dropout / Outage Model Method
    # ------------------------------------------------------------------
    def check_for_dropout(self):
        """
        Update the server's dropout (outage) state using a
        continuous-time Markov chain model.

        - When the server is UP, it remains UP until GLOBAL_TIME
          reaches next_failure_time. At that moment, the server goes
          DOWN and a recovery time is sampled.
        - When the server is DOWN, it remains DOWN until GLOBAL_TIME
          reaches next_recovery_time. Then it goes UP and a new
          failure time is sampled.
        """
        if not self.is_dropped_out:
            # Server is UP. Check if it's time to fail.
            if self.GLOBAL_TIME >= self.next_failure_time:
                self.is_dropped_out = True
                # Sample recovery time:
                # time until recovery ~ Exponential(1/recovery_rate)
                self.next_recovery_time = (
                    self.GLOBAL_TIME + np.random.exponential(1.0 / self.recovery_rate)
                )
                print(
                    f"Server {self.server_id} FAILED at time {self.GLOBAL_TIME:.3f}; "
                    f"will recover at {self.next_recovery_time:.3f}"
                )
                for job_id in self.incoming_queues:
                    if self.incoming_queues[job_id]["in_queue"]:
                        job = self.incoming_queues[job_id]["in_queue"][0].job
                        job.incoming_queue_time += (self.GLOBAL_TIME - job.event_timestamp)
                        job.event_timestamp = self.GLOBAL_TIME
                for decoder_block in self.decoder_blocks.values():
                    job = decoder_block.current_job
                    if job:
                        job.processing_time += (self.GLOBAL_TIME - job.event_timestamp)
                        job.event_timestamp = self.GLOBAL_TIME
        else:
            # Server is DOWN. Check if it's time to recover.
            if self.GLOBAL_TIME >= self.next_recovery_time:
                self.is_dropped_out = False
                # Sample the next failure time:
                # time until next failure ~ Exponential(1/recovery_rate)
                self.next_failure_time = (
                    self.GLOBAL_TIME + np.random.exponential(1.0 / self.failure_rate)
                )
                print(
                    f"Server {self.server_id} RECOVERED at time {self.GLOBAL_TIME:.3f}; "
                    f"next failure at {self.next_failure_time:.3f}"
                )
                for job_id in self.incoming_queues:
                    if self.incoming_queues[job_id]["in_queue"]:
                        job = self.incoming_queues[job_id]["in_queue"][0].job
                        job.server_failure_time += (self.GLOBAL_TIME - job.event_timestamp)
                        job.event_timestamp = self.GLOBAL_TIME
                for decoder_block in self.decoder_blocks.values():
                    job = decoder_block.current_job
                    if job:
                        job.server_failure_time += (self.GLOBAL_TIME - job.event_timestamp)
                        job.event_timestamp = self.GLOBAL_TIME

    def get_throughput_info(self):
        """
        Returns throughput information (actual, max, average).
        """
        avg_thr = self.calculate_average_throughput()
        return {
            "actual": self.actual_throughput,
            "max": self.base_throughput,
            "average": avg_thr
        }

    def check_start_of_server_slot(self):
        """
        Checks if the GLOBAL_TIME value is a multiple of the length of
        the server time-slot.
        """
        slot_length = 1 / self.actual_throughput
        return abs(self.GLOBAL_TIME % slot_length) < self.GLOBAL_TIME_QUANTUM / 2
    # -----------------------------------------------------------------
    #                    Job Queue Management
    # -----------------------------------------------------------------
    def add_jobIteration_to_queue(self, job_iteration, current_time):
        """
        Add a new job iteration (part of the job) to the incoming queue
        with an initial weight.
        Possibly terminates job if it's already completed.
        """
        job = job_iteration.job
        job_iteration.check_route_index(self.server_id)
        self.change_job_memory_allocation(job)
        self.incoming_queues[job.job_id]["in_queue"].append(job_iteration)
        self.use_token_buffer_memory(job.token_buffer_alloc, job_id=job.job_id)
        self.job_metadata[job.job_id]["tokens_processed"] = 0
        self.job_metadata[job.job_id]["number_of_tokens"] = job_iteration.token_in_iteration
        self.job_metadata[job.job_id]["arrival_time"] = current_time
        self.job_metadata[job.job_id]["sum_tokens_over_all_time"] += (
            job_iteration.token_in_iteration
        )
        for i, decoder_block in enumerate(self.decoder_blocks.values()):
        #    print(f"decoder{i}_take: {decoder_block}")
            self.job_metadata[job.job_id][f"decoder{decoder_block.block_id}_take"] = 0
            self.job_metadata[job.job_id][f"decoder{decoder_block.block_id}_num_of_tok_completed"] = 0
        self.update_queue_weight(job.job_id)

        if job.status == "completed":
            self.terminate_job(job.job_id)
            self.job_metadata[job.job_id]["start_time"] = None
            job.incoming_queue_time += (self.GLOBAL_TIME - job.event_timestamp)
            job.event_timestamp = self.GLOBAL_TIME

    def create_queues_and_trackinDict_for_job(self, job):
        """
        Initializes incoming and outgoing queues and metadata for a new
        job, also updating its weight.

        :param job: The new job which is to be appended to the
                    server's incoming and outgoing queues.
        """
        self.incoming_queues[job.job_id] = {"in_queue": [], "weight": 0}
        self.outgoing_queues[job.job_id] = []
        self.job_metadata[job.job_id] = {
            "arrival_time": self.GLOBAL_TIME,    # Assume GLOBAL_TIME is provided by the System.
            "job_end": False,
            "start_time": None,
            "completion_time": self.GLOBAL_TIME,
            "number_of_tokens": 0,
            "tokens_processed": 0,
            "last_decoder_block_completion_time": 0,
            "kv_mem_allocated": 0,
            "token_buffer_allocated": 0,
            "kv_mem_used": 0,
            "token_buffer_used": 0,
            "sum_tokens_over_all_time": 0,
            "overflow_job": None
        }
        for i, decoder_block in enumerate(self.decoder_blocks.values()):
            # print(f"decoder{i}_take: {decoder_block}")
            self.job_metadata[job.job_id][f"decoder{decoder_block.block_id}_take"] = 0
            self.job_metadata[job.job_id][f"decoder{decoder_block.block_id}_num_of_tok_completed"] = 0
        self.update_queue_weight(job.job_id)

    def remove_job_from_queues(self, job_id):
        """
        Remove all references to a job from the job queues and metadata.
        """
        if job_id in self.incoming_queues:
            del self.incoming_queues[job_id]
        if job_id in self.outgoing_queues:
            del self.outgoing_queues[job_id]
        if job_id in self.job_metadata:
            del self.job_metadata[job_id]
        self.current_open_jobs = [job for job in self.current_open_jobs if job.job.job_id != job_id]

    def update_queue_weights(self):
        """
        Update the weights of all incoming job queues based on the
        throughput and job metadata.
        """
        for job_id, queue_info in list(self.incoming_queues.items()):
            if queue_info["in_queue"]:
                self.update_queue_weight(job_id)

    def update_queue_weight(self, job_id):
        """
        Update the weight of the incoming queue for the specified job.

        :param job_id: The ID of the job whose queue weight is being updated.
        :param new_weight: The new weight to assign to the queue.
        """
        new_weight = self.calculate_job_weight(job_id)
        self.incoming_queues[job_id]["weight"] = new_weight

    def calculate_job_weight(self, job_id):
        """
        Calculates the weight for a job based on the selection strategy.

        :param job_id: The ID of the job whose weight is being calculated.
        :return:       New weight of the job based on the selection
                       strategy.
        """
        new_weight = 0
        if self.selection_strategy == "FIFO":
            new_weight = self.calculate_weight_fifo(job_id)
        else:
            raise ValueError(f"Unknown selection strategy: {self.selection_strategy}")
        # new_normalized_weight =
        # 1-(new_weight / int(self.GLOBAL_TIME / self.GLOBAL_TIME_QUANTUM))
        return new_weight

    def calculate_weight_fifo(self, job_id):
        """
        Calculate the weight for a job based on the FIFO strategy.

        :param job_id: The ID of the job whose weight is being
                       calculated.
        :return:       The weight of the job based on how long it has
                       been in the queue, with older jobs having higher
                       weight.
        """
        time_since_arrival = self.GLOBAL_TIME - self.job_metadata[job_id]["arrival_time"]
        return int(time_since_arrival/self.GLOBAL_TIME_QUANTUM)

    def get_highest_weight_job(self):
        """
        Returns the job with the highest weight within the incoming
        queue.
        """
        selected_job_id = None
        highest_weight = float("-inf")

        for job_id, queue_info in self.incoming_queues.items():
            if queue_info["in_queue"]:
                weight = self.calculate_job_weight(job_id)
                queue_info["weight"] = weight
                if weight > highest_weight:
                    highest_weight = weight
                    selected_job_id = job_id

        if selected_job_id is not None:
            # Return the highest-weight job
            return self.incoming_queues[selected_job_id]["in_queue"].pop(0)
        return None

    # -----------------------------------------------------------------
    #                        Job Processing
    # -----------------------------------------------------------------
    def process_time_step_at_decoder(self):
        """
        Process a given number of tokens for a job at the corresponding
        decoder blocks. The speed of processing is determined by the
        server's actual throughput.
        After processing, check if the lowest-index decoder block is
        free, then assign it the next job iteration of the job of
        highest weight.
        Finally, check if any decoder block is free and assign it
        the next job iteration with the job of highest weight.
        """
        for decoder_block_id in sorted(self.decoder_blocks.keys()):
            decoder_block = self.decoder_blocks[decoder_block_id]
            if decoder_block.is_processing:
                actual_throughput = self.actual_throughput
                job_id, done, num_tokens = decoder_block.process_token(
                    actual_throughput,
                    quantum=self.GLOBAL_TIME_QUANTUM,
                    global_time=self.GLOBAL_TIME
                )
                if done:
                    self.job_metadata[job_id][
                        f"decoder{int(decoder_block_id)}_num_of_tok_completed"
                    ] += num_tokens
                    self.job_metadata[job_id][
                        "last_decoder_block_completion_time"
                    ] = self.GLOBAL_TIME
                    try:
                        self.job_metadata[job_id][
                            f"decoder{int(decoder_block_id+1)}_take"
                        ] += num_tokens
                    except KeyError:
                        pass

        if self.decoder_blocks[self.lowest_decoder_block_id].is_processing is False:
            job_id = self.request_open_job()

        earliest_job_iteration = None

        for decoder_block_id in sorted(self.decoder_blocks.keys()):
            decoder_block = self.decoder_blocks[decoder_block_id]
            if decoder_block.is_processing is False:
                earliest_job_iteration = None
                earliest_time = float('inf')
                for job_iteration in self.current_open_jobs:
                    if self.job_metadata[job_iteration.job.job_id][
                        f"decoder{decoder_block_id}_take"
                    ] > 0:
                        completion_time = self.job_metadata[job_iteration.job.job_id][
                            "last_decoder_block_completion_time"
                        ]
                        if completion_time < earliest_time:
                            earliest_time = completion_time
                            earliest_job_iteration = job_iteration

                if earliest_job_iteration is not None and earliest_job_iteration:
                    decoder_block.start_processing(earliest_job_iteration, self.GLOBAL_TIME)
                    self.use_kv_memory(
                        earliest_job_iteration.token_in_iteration,
                        job_id=earliest_job_iteration.job.job_id
                    )
                    self.job_metadata[earliest_job_iteration.job.job_id][
                        f"decoder{decoder_block_id}_take"
                    ] = 0

    def find_completed_jobs_iterations(self):
        """
        Find and remove all completed jobs from the current_open_jobs
        queue.
        A job is considered complete if the number of tokens processed
        by all decoder blocks is equal to the number of tokens in the
        iteration.
        """
        completed_jobs = []
        for job_iteration in self.current_open_jobs:
            job_id = job_iteration.job.job_id
            num_of_tok = job_iteration.token_in_iteration
            completed = all(
                self.job_metadata[job_id][f"decoder{decoder_block_id}_num_of_tok_completed"] == (
                num_of_tok
                )
            for decoder_block_id in self.decoder_blocks
            )
            if completed:
                completed_jobs.append(job_iteration)

        for job in completed_jobs:
            self.current_open_jobs.remove(job)

        return completed_jobs

    def request_open_job(self):
        """
        Returns a new (highest weight) job to be processed by the
        decoder block with the lowest index, and updates metadata
        accordingly.
        """
        highest_weight_job_iteration = self.get_highest_weight_job()
        if highest_weight_job_iteration:
            self.job_metadata[highest_weight_job_iteration.job.job_id]["start_time"] = (
                self.GLOBAL_TIME
            )
            self.job_metadata[highest_weight_job_iteration.job.job_id][
                f"decoder{self.lowest_decoder_block_id}_take"
            ] = highest_weight_job_iteration.token_in_iteration
            self.current_open_jobs.append(highest_weight_job_iteration)
            job = highest_weight_job_iteration.job

            job.incoming_queue_time += (self.GLOBAL_TIME - job.event_timestamp)
            job.event_timestamp = self.GLOBAL_TIME

            return job.job_id
        return None

    def finish_job_itertaion(self, job_iteration):
        """
        Finalize a job, log its metadata, and clean up its resources.
        The job iteration is then added to the outgoing queue.

        :param job_iteration: The job iteration that has completed
                              processing.
        """
        job = job_iteration.job
        job_id = job.job_id
        self.job_metadata[job_id]["completion_time"] = self.GLOBAL_TIME
        self.job_metadata[job_id]["processing_time"] = self.GLOBAL_TIME - (
                self.job_metadata[job_id]["start_time"]
                if self.job_metadata[job_id]["start_time"]
                else self.job_metadata[job_id]["arrival_time"]
            )
        self.outgoing_queues[job_id].append(job_iteration)    # Add to outgoing queue
        job.processing_time += (self.GLOBAL_TIME - job.event_timestamp)
        job.event_timestamp = self.GLOBAL_TIME

    def push_outgoing_jobs(self):
        """
        Push jobs from outgoing queues to the next server or
        communication link.
        Only push if the next server and communication link are
        available (not dropped out).
        """
        for job_id, queue in self.outgoing_queues.items():
            while queue:
                job_iteration = queue.pop(0)
                job = job_iteration.job
                if not job.job_id == job_id:
                    raise ValueError(
                        f"Job ID mismatch: {job.job_id} != {job_id}"
                    )
                try:
                    # Assume job contains routing info
                    next_server = job.get_next_server(self.server_id)
                    # Assume job contains comm link info
                    comm_link = job.get_next_commLink(self.server_id)
                except AttributeError as e:
                    raise SystemExit(f"Error processing job {job_id}: {e}")

                # Check if next server and comm link are available
                if (
                    next_server and next_server.is_dropped_out is False
                    and comm_link and comm_link.link_state == "UP"
                ):  # inconsistent between comm link and server
                    # Forward the job
                    comm_link.add_job_iteration(job_iteration, self.GLOBAL_TIME)
                    token_buf_mem = self.job_metadata[job_id]["token_buffer_used"]
                    self.free_token_buffer_memory(token_buf_mem, job_id=job_id)

                    job.outgoing_queue_time += (self.GLOBAL_TIME - job.event_timestamp)
                    job.event_timestamp = self.GLOBAL_TIME

                # self.EMA = self.gamma * (self.GLOBAL_TIME -
                # self.job_metadata[job_id]["arrival_time"] -
                # total_failure_duration) + (1 - self.gamma)
                # * self.EMA
                    if (
                        self.job_metadata[job_id]["start_time"]
                        and self.job_metadata[job_id]["arrival_time"]
                    ):
                        wait_in_queue = (
                            self.job_metadata[job_id]["start_time"]
                            - self.job_metadata[job_id]["arrival_time"]
                        )
                    else:
                        wait_in_queue = self.GLOBAL_TIME - self.job_metadata[job_id]["arrival_time"]

                    if (
                        self.job_metadata[job_id]["completion_time"]
                        and self.job_metadata[job_id]["start_time"]
                    ):
                        actual_proc_time = (
                            self.job_metadata[job_id]["completion_time"]
                            - self.job_metadata[job_id]["start_time"]
                        )
                        if job_iteration.token_in_iteration > 0:
                            normed_proc_time = actual_proc_time/job_iteration.token_in_iteration
                        else:
                            normed_proc_time = 0

                    else:
                        actual_proc_time = 0
                        normed_proc_time = 0

                # self.EMA = self.gamma*
                # (wait_in_queue+normed_proc_time-total_failure_duration)
                # + (1 - self.gamma) * self.EMA
                    ema = (
                        self.gamma * (wait_in_queue + normed_proc_time)
                        + (1 - self.gamma) * self.EMA
                    )
                    self.EMA = max(0, ema)  # Ensure EMA is non-negative
                    assert self.EMA >= 0, "EMA should not be negative"
                else:
                    # If not available, requeue the job
                    self.outgoing_queues[job_id].append(job_iteration)
                    break

    def check_and_end_jobs_iteration(self):
        """
        Check if any jobs have completed all stages and end them.
        """
        completed_job_iterations = self.find_completed_jobs_iterations()
        for job_iterations in completed_job_iterations:
            self.finish_job_itertaion(job_iterations)

    # ------------------------------------------------------------------
    #                        Server Step
    # ------------------------------------------------------------------
    def run_time_step(self, time_quantum, current_time):
        """
        Perform all operations for a single global time step.
        1. Check/update dropout status.
        2. Update throughput if not dropped out.
        3. Update job weights.
        4. Process ongoing job or select the highest-weight job from the
           queues.
        5. Push completed jobs to outgoing queues.

        :param time_quantum: The length of the time step to run.
        :param current_time: The current global time at which this step
                             is run.
        """
        # Assume GLOBAL_TIME is provided by the System.
        self.GLOBAL_TIME = current_time
        # Assume GLOBAL_TIME_QUANTUM is provided by the System.
        self.GLOBAL_TIME_QUANTUM = time_quantum

        # 1. Handle dropout
        self.check_for_dropout()

        self.track_memory_breakdown(tracking_interval=5000.00)

        # 2. Update throughput
        if not self.is_dropped_out:
            if (self.actual_throughput == 0) or self.check_start_of_server_slot():
                self.actual_throughput = (
                    self.sample_actual_throughput(
                        overflow=(self.cache_memory_capacity < self.all_memory_used)
                    )
                )
        else:
            self.actual_throughput = 0
            return

        # 3. Process ongoing job or select the highest-weight job
        if not self.is_dropped_out:
            self.process_time_step_at_decoder()

        # 4. Check and end jobs iteration
        self.check_and_end_jobs_iteration()

        #5. Push completed jobs to outgoing queues
        self.push_outgoing_jobs()

        # 6. Clean up jobs after completion
        self.clean_up_after_termination()

    def start_job(self, job_iteration):
        """
        Start processing a job:
          - Allocate memory for it
          - Mark its start time
          - create incoming and outgoing queues fot the job
          - start job_meta data for the job
          - forward the announcment message to next server in routing
            row

        :param job_iteration: The job iteration which starts processing.
        """
        job = job_iteration.job
        job_iteration.check_route_index(self.server_id)
        self.create_queues_and_trackinDict_for_job(job)
        self.allocate_job_memory(job)
        self.job_metadata[job.job_id]["overflow_job"] = (
            self.cache_memory_capacity < self.all_memory_allocated
        )

        if job.status == "completed":
            self.terminate_job(job.job_id)
        
        job.server_residual_time += (self.GLOBAL_TIME - job.location_timestamp)
        job.location_timestamp = self.GLOBAL_TIME

        self.outgoing_queues[job.job_id].append(job_iteration)

    def terminate_job(self, job_id):
        """
        Terminate a job:
          - Free its memory
          - Log its completion time
          - Update throughput
          - Update job queues

        :param job_id: The ID of the job to be terminated.
        """
        if job_id not in self.job_metadata:
            raise ValueError(f"Job {job_id} is not registered in metadata.")

        self.job_metadata[job_id]["job_end"] = True
        self.free_job_memory(job_id)
        self.release_job_memory(job_id)
        job = self.incoming_queues[job_id]["in_queue"].pop(0)
        self.outgoing_queues[job_id].append(job)

    def clean_up_after_termination(self):
        """
        Clean up after terminating a job:
          - Free memory
          - Update throughput
          - Update job queues
        """

        for job_id in list(self.job_metadata.keys()):
            if self.job_metadata[job_id]["job_end"] and not self.outgoing_queues[job_id]:
                self.remove_job_from_queues(job_id)

    # -----------------------------------------------------------------
    #                   memory service statistics
    # -----------------------------------------------------------------
    def rate_of_memory_usage(self):
        """
        Calculate the rate of memory usage.
        """
        return self.all_memory_used / self.all_memory_allocated

    def track_memory_breakdown(self, tracking_interval):
        """
        Optional function to track memory breakdown for the server.
        """
        num_jobs = len([job_id for job_id in self.incoming_queues if self.incoming_queues[job_id]["in_queue"]])
        if self.GLOBAL_TIME % tracking_interval < self.GLOBAL_TIME_QUANTUM:
            self.memory_breakdown_tracking[self.GLOBAL_TIME] = {
                "current_time": round(self.GLOBAL_TIME),
                "allocated_memory": self.all_memory_allocated,
                "used_memory": self.all_memory_used,
                "num_jobs": num_jobs,
                "memory_capacity": self.cache_memory_capacity,
                "model_param_mem_allocated": self.model_param_mem_allocated,
                "model_param_mem_used": self.model_param_mem_used,
                "kv_mem_allocated": self.kv_mem_allocated,
                "kv_mem_used": self.kv_mem_used,
                "token_buffer_allocated": self.token_buffer_allocated,
                "token_buffer_used": self.token_buffer_used,
                "memory_overload": max(0, self.all_memory_used - self.cache_memory_capacity)
            }
