import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from Threading import ThreadedClient, ThreadedCommunicationLink, ThreadedServer, ThreadedSystem
from Swarm import Swarm
from DecoderBlock import DecoderBlock as DB
import utils

NUM_STEPS = 2500000
JOB_LAUNCH_PROBABILITY = 0.0015
TIME_QUANTUM = 0.1

"""
This experiment aims to find the equilibrium job creation rate for a
given system configuration by dynamically adjusting the job creation
rate based on the number of jobs in the system and the number of
clients.
Note: Optimal job creation rate (per time step) is directly proportional
to the time quantum of the simulation.
"""

def adjust_job_creation_rate(self, num_steps, bias=0.001, alpha=0.5):
    """
    Adjust the job creation rate of the system.

    Args:
        system (ThreadedSystem): The system instance to adjust.
        new_rate (float): The new job creation rate.
        bias (float): Constant upward push applied every adjustment to
                      ensure the rate keeps climbing when the system is
                      below saturation and the queue gradient is zero.
                      Bias accounts for the instantaneous job arrivals,
                      otherwise the system reaches "false" equilibrium.
    """
    if self.job_launch_mode == "deterministic":
        return
    
    no_of_jobs_in_system = np.mean(self.num_jobs_history) if self.num_jobs_history else 0
    self.num_jobs_history = []  # Reset the history after calculating the mean
    
    if no_of_jobs_in_system == 0:
        return
    
    effective_job_rate = (
        (no_of_jobs_in_system - self.no_of_jobs_in_system)
        / (num_steps * len(self.clients))
    )
    self.no_of_jobs_in_system = no_of_jobs_in_system

    overload = self.check_system_overload()
    if overload:
        bias = -bias
        alpha = 0

    job_launch_rate = self.job_launch_rate - alpha * effective_job_rate + bias
    self.job_launch_rate = max(0.00, job_launch_rate)  # Ensure the job launch rate is non-negative
    self.job_rate_dict[self.global_time] = {"job_launch_rate": job_launch_rate, "no_of_jobs_in_system": self.no_of_jobs_in_system}

    for client in self.clients:
        client.job_launch_probability = self.job_launch_rate / len(self.clients)

ThreadedSystem.adjust_job_creation_rate = adjust_job_creation_rate

def swarm_process_main(self, swarm, time_quantum, max_steps):
    """
    Adjusted swarm_process_main function to include job launch rate adjustment.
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
        ): # Launch job externally for deterministic mode at fixed intervals.
            if step % 10000 == 0:
                self.adjust_job_creation_rate(num_steps=10000, bias=0.00001, alpha=0.35)
            if step % 500 == 0:
                num_jobs_in_system = sum(len(client.job_metadata) for client in self.clients)
                self.num_jobs_history.append(num_jobs_in_system)
            if (
                self.job_launch_mode == "deterministic"
                and step % self.steps_between_job_launches == 0
            ):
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
        self.job_launch_rate = 0.0  # Stop launching new jobs after max_steps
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

ThreadedSystem.swarm_process_main = swarm_process_main

def test():
    swarms, clients, servers, comm_links, decoder_blocks = utils.load_topology_from_json(
            entities_file="config_entities.json",
            topology_file="config_topology.json"
        )
    
    for server in servers:
        server.cache_memory_capacity = 20 * 1024**3
    
    for client in clients:
        client.job_launch_probability = JOB_LAUNCH_PROBABILITY

    system_1 = ThreadedSystem(
        system_id=5,
        system_init="swarm_based",
        swarms_list=swarms,
        DecoderBlock_list=decoder_blocks,
        config_filename='config_simulation.json',
        job_launch_mode='probabilistic',
        routing_policy='default',
        selection_strategy_at_servers='FCFS',
        step_hard_limit=True
        )
    system_1.make_system_init()

    start = time.perf_counter()
    system_1.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 1 = {(end - start):.3f}s")

    swarms_new = utils.recreate_topology(swarms)
    for client in swarms_new[0].clients:
        client.job_launch_probability = 0.0005

    system_2 = ThreadedSystem(
        system_id=6,
        system_init="swarm_based",
        swarms_list=swarms_new,
        DecoderBlock_list=decoder_blocks,
        config_filename='config_simulation.json',
        job_launch_mode='probabilistic',
        routing_policy='default',
        selection_strategy_at_servers='FCFS',
        step_hard_limit=True
    )
    system_2.make_system_init()

    start = time.perf_counter()
    system_2.run_time_steps(steps=NUM_STEPS, time_quantum=TIME_QUANTUM)
    end = time.perf_counter()
    print(f"Time elapsed for System 2 = {(end - start):.3f}s")

    utils.plot_all_systems_job_rate([system_1, system_2], simulation_dir="Simulation")

if __name__ == "__main__":
    test()

